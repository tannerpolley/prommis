#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Exercise the adsorption/IX ledger and the public material interfaces."""

import json
import subprocess
import sys
from dataclasses import replace
from importlib.resources import files
from math import nextafter, pi
from pathlib import Path
from textwrap import dedent

from pyomo.core.expr.visitor import identify_variables
from pyomo.environ import (
    ConcreteModel,
    Constraint,
    Expression,
    Param,
    SolverFactory,
    TransformationFactory,
    Var,
    assert_optimal_termination,
)
from pyomo.environ import units as u
from pyomo.environ import value

from idaes.core import FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.util.scaling import calculate_scaling_factors
from idaes.models.unit_models.flash import FlashData

import pytest

from prommis.produced_water import (
    MaterialApplicabilityError,
    attach_finishing,
    connect_liquor_to_carbonation,
)
from prommis.produced_water.extraction.adsorption_ix_bridge import (
    attach_ion_exchange_activities,
    ion_exchange_cycle_outputs,
)
from prommis.produced_water.extraction.adsorption_ix_route import (
    LITERATURE_ROUTES,
    TRANSFER_GAPS,
    AdsorptionIXRoute,
    build_integrated_duties,
)
from prommis.produced_water.extraction.adsorption_ledger import (
    BALANCE_TOL,
    REQUIRED_CUT,
    Cycle,
    DutyRecipe,
    Inventory,
    Stage,
    Stream,
)
from prommis.produced_water.extraction.hbta_topo_route import HBTATOPORoute
from prommis.produced_water.finishing.finishing import (
    LCE_PER_LI,
    failed_checks,
    finishing_controls,
    solve_model,
)
from prommis.produced_water.process import (
    cleanup_and_evaporation,
    costing,
    plant_duties,
    waters,
)
from prommis.produced_water.process.design import HCL_MOLAR_MASS_KG, case_assumptions
from prommis.produced_water.process.feeds import D2Route
from prommis.produced_water.process.preconcentration_screening import (
    CarbonateBasis,
    prepare_feed,
)
from prommis.produced_water.process.routes import Equipment, Purchase
from prommis.produced_water.process.strip_and_carbonation import (
    check_carbonation_domain,
)
from prommis.produced_water.produced_water_flowsheet import (
    build_upstream,
    screen_routes,
)
from prommis.produced_water.thermodynamics.aqueous_chloride_packet import (
    shared_parameter_path,
)

WATER = waters.WATER_MOLAR_MASS_KG
SYNTHETIC = "Synthetic chloride cycle, nominal material fixture only"
# Synthetic treatment account is priced per kg of rinse solvent on this fixture.
DUTIES = DutyRecipe(0.00015, 0.003, 0.00011, {"spent rinse treatment": 0.020})


def chloride_fixture(*, acid=0.01, hardness=True, collected_na=0.09, incoming_c=0.0):
    """Independent fixed cuts per raw litre with LiCl co-transfer and a restored bed."""
    analytes = REQUIRED_CUT
    aqueous_charges = waters.CHARGE.keys() & set(analytes)

    def ions(mol, water, volume, *, ph=None, final=False):
        declared = dict.fromkeys(analytes, 0.0) | mol
        return Inventory(
            declared if not final else {e: n for e, n in declared.items() if n > 0},
            SYNTHETIC,
            water_kg=water,
            solution_l=volume,
            absent=tuple(e for e, n in declared.items() if n == 0) if final else (),
            ionic_mol={e: declared[e] for e in aqueous_charges},
            ph=ph,
            temperature_k=298.15,
            pressure_pa=101325.0,
        )

    def chlorinated(mol):
        return mol | {"Cl": sum(waters.CHARGE.get(e, 0) * n for e, n in mol.items())}

    adsorbed = chlorinated(
        {"Li": 0.060, "Na": collected_na}
        | ({"Ca": 0.0002, "Mg": 0.0002, "Sr": 0.00005} if hardness else {})
    )
    pore = chlorinated({"Li": 0.005, "Na": 0.01})
    raw = chlorinated(
        {
            "Li": 0.075,
            "Na": collected_na + 0.03,
            "Ca": 0.002,
            "Mg": 0.001,
            "Sr": 0.0001,
            "C": incoming_c,
        }
    )
    feed = waters.BrineFeed(
        SYNTHETIC,
        {
            e: raw.get(e, 0.0) * waters.MOLAR_MASS[e] * 1000
            for e in waters.ANALYTES
            if e != "DIC"
        },
        water_kg_per_l=0.99,
        dic_mg_c_l=incoming_c * waters.MOLAR_MASS["C"] * 1000,
        temperature_c=25.0,
        ph=6.0,
        water_basis="Specified synthetic solvent mass",
    )
    empty_media = Inventory(
        dict.fromkeys(analytes, 0.0),
        "Restored synthetic sorbent inventory",
        0.0,
        solid_charge_eq=0.0,
    )
    loaded_media = replace(
        empty_media,
        mol=empty_media.mol | adsorbed,
        basis="Loaded neutral salts in synthetic sorbent",
    )
    empty = {"interstitial": ions({}, 0.0, 0.0), "sorbed": empty_media}
    loaded = {"interstitial": ions(pore, 0.02, 0.02), "sorbed": loaded_media}
    displaced = {"interstitial": ions({}, 0.02, 0.02), "sorbed": loaded_media}
    eluted = {"interstitial": ions({}, 0.02, 0.02), "sorbed": empty_media}
    raff = {e: n - adsorbed.get(e, 0.0) - pore.get(e, 0.0) for e, n in raw.items()}
    raff["C"] = 0.0
    acid_in = chlorinated({"H": acid})
    eluate = adsorbed | {"H": acid, "Cl": adsorbed["Cl"] + acid_in["Cl"]}
    loading_out = {
        "spent_brine": Stream(ions(raff, 0.97, 0.98), "synthetic brine disposal")
    }
    raw_inventory = ions(raw, 0.99, 1.0, ph=6.0)
    if incoming_c:
        raw_inventory = replace(
            raw_inventory,
            basis=f"{SYNTHETIC}; all feed DIC specified as dissolved CO2",
            ionic_mol=raw_inventory.ionic_mol | {"CO2": incoming_c},
        )
        gas = Inventory(
            dict.fromkeys(analytes, 0.0) | {"C": incoming_c},
            "Accounted neutral CO2 removal",
            0.0,
            solid_charge_eq=0.0,
        )
        loading_out["conditioning_co2"] = Stream(
            gas, "synthetic degassing outlet", phase="gas"
        )
    cycle = Cycle(
        (
            Stage(
                "loading",
                1.0,
                {"raw_feed": Stream(raw_inventory, "bed")},
                loading_out,
                empty,
                loaded,
            ),
            Stage(
                "displacement",
                0.25,
                {"di_rinse": Stream(ions({}, 0.02, 0.02), "bed")},
                {
                    "dirty_rinse": Stream(
                        ions(pore, 0.02, 0.02), "spent rinse treatment"
                    )
                },
                loaded,
                displaced,
            ),
            Stage(
                "elution",
                0.25,
                {"acid": Stream(ions(acid_in, 0.09, 0.09), "bed")},
                {
                    "eluate": Stream(
                        ions(eluate, 0.09, 0.09, final=True), "shared carbonate cleanup"
                    )
                },
                displaced,
                eluted,
            ),
            Stage(
                "regeneration",
                0.5,
                {"di_regeneration": Stream(ions({}, 0.09, 0.09), "bed")},
                {
                    "regeneration_waste": Stream(
                        ions({}, 0.11, 0.11), "synthetic aqueous waste treatment"
                    )
                },
                eluted,
                empty,
            ),
        ),
        1.0,
        analytes,
        SYNTHETIC,
        bed_l=0.5,
        sorbent_kg=0.3,
        periodic_evidence="Specified restored synthetic bed with 2 h complete cycle",
    )
    return (
        AdsorptionIXRoute(
            cycle=cycle,
            matched_feed=feed,
            duty_recipe=DUTIES,
            loading_evidence_ids=("synthetic-chloride/loading",),
            elution_transfer_evidence_ids=("synthetic-chloride/elution-transfer",),
            limitations=("Synthetic material verification only",),
        ),
        feed,
    )


def attach_case(
    *, raw_l_h=100_000.0, target=0.8, acid=0.01, hardness=True, collected_na=0.09
):
    route, feed = chloride_fixture(
        acid=acid, hardness=hardness, collected_na=collected_na
    )
    model = ConcreteModel()
    model.fs = FlowsheetBlock(dynamic=False)
    model.recovery = route.build(model, feed, raw_l_h=raw_l_h)
    model.ix_cycle = route.cycle
    settings = case_assumptions("base") | {"concentrate_li_mol_kg": target}
    cake = connect_liquor_to_carbonation(model.fs, model.recovery.liquor, settings)
    return model, cake, settings


def solve_carbonation(model):
    result = SolverFactory("ipopt").solve(model, options={"tol": 1e-10})
    assert_optimal_termination(result)
    check_carbonation_domain(model.fs)


def finish_material(model, cake):
    assert cake.gate_usd_t is None
    attach_finishing(model, cake=replace(cake, gate_usd_t=1200.0))
    row, _, diagnostics = solve_model(
        model, solver_options={"max_iter": 250, "tol": 1e-9}
    )
    failures = failed_checks(row, diagnostics)
    if failures:
        raise RuntimeError(f"Synthetic finishing acceptance failed: {failures}")
    return row, diagnostics


def priced_chloride_case():
    """Exploratory synthetic contract only. No field assay or commercial IX quote."""
    model, cake, settings = attach_case()
    solve_carbonation(model)
    fs, recovery = model.fs, model.recovery
    accounts = recovery.costing
    rates = recovery.applicability.details["rates"]
    acid = model.ix_cycle.stages[2].inlets["acid"].inventory
    # Prepared dilute acid includes its solvent. The cycle water duty covers
    # displacement and regeneration. Disposal is charged per cut volume.
    prices = {"spent rinse treatment": 0.02, "prepared acid": 0.01, "sorbent": 1.0}
    purchases = {
        k: replace(v, price=prices[k] * costing.usd_per(u.kg))
        for k, v in accounts.purchases.items()
    }
    acid_kg_h = rates["cycles_h"] * (
        acid.water_kg + acid.amount("H") * HCL_MOLAR_MASS_KG
    )
    purchases["prepared acid"] = Purchase(
        acid_kg_h * u.kg / u.hr, prices["prepared acid"] * costing.usd_per(u.kg)
    )
    for key in ("spent_brine", "regeneration_waste"):
        purchases[key] = Purchase(
            recovery.side_streams[key].volume_l_h / 1000 * u.m**3 / u.hr,
            0.5 * costing.usd_per(u.m**3),
            "waste",
        )
    # Water treatment tank and pump proxies at total bed volume and feed rate.
    volume = accounts.working_volumes_m3["sorbent_beds"]
    model.recovery = replace(
        recovery,
        costing=replace(
            accounts,
            purchases=purchases,
            first_fill={
                "sorbent": replace(
                    accounts.first_fill["sorbent"], price_usd_kg=prices["sorbent"]
                )
            },
            equipment={
                "beds": Equipment("11.1", volume * u.m**3),
                "feed_pump": Equipment("11.2", recovery.liquor.raw_l_h * u.L / u.hr),
            },
        ),
    )
    model.economic_basis = basis = costing.economic_basis(
        dict(
            capacity_m3_h=100,
            operating_hours=8500,
            reporting_year=2023,
            unit_prices=prices,
            concentration_equipment={"kind": "mvr"},
        )
    )
    costing.attach_levelized(model, basis | settings, crude_dryer=False)
    TransformationFactory("contrib.constraints_to_var_bounds").apply_to(
        fs.plant_costing
    )
    fs.water_credit_usd_y = Expression(expr=model.plant_inputs["water_credit_usd_y"])
    fs.crude_kg_h = Expression(expr=cake.dry_lce_kg_h)
    feed = (
        cake.dry_lce_kg_h
        + cake.entrained_water_kg_h * cake.mother_mol_kg["Li"] * LCE_PER_LI
    )
    gate = (fs.plant_costing.annual_cost_usd_y - fs.water_credit_usd_y) / (
        feed * basis["operating_hours"] / 1000
    )
    attach_finishing(model, cake=replace(cake, gate_usd_t=gate))
    model.operating_controls = finishing_controls(fs)
    row, _, diagnostics = solve_model(
        model, solver_options={"max_iter": 250, "tol": 1e-9}
    )
    assert not failed_checks(row, diagnostics)
    return model, row, diagnostics


def material_record(model, cake):
    """Independent cleanup and carbonation external balances from solved flows."""
    fs, liquor = model.fs, model.recovery.liquor
    raw = liquor.raw_l_h
    cleanup, carbon = fs.cleanup, fs.carbonation
    feed = {e: value(n) for e, n in liquor.species_mol_h.items()}
    concentrate = {
        e: value(n) * raw
        for e, n in fs.concentration.concentrate_state[0].flow_mol_comp.items()
    }
    cleanup_cake = {
        e: value(n) * raw for e, n in cleanup.filter.cake_state[0].flow_mol_comp.items()
    }
    purge = {e: value(n) for e, n in carbon.net_mother_mol_h.items()}
    wet_cake = {e: value(n) for e, n in carbon.cake_liquor_mol_h.items()}
    soda = value(carbon.carbonate_mol) * raw
    crystals = value(cake.dry_lce_kg_h) / costing.CARBONATE_KG_MOL
    caustic = value(cleanup.naoh_mol) * raw
    cleanup_soda = value(cleanup.na2co3_mol) * raw
    cleaned_input = {
        "Li": feed["Li"],
        "Na": feed["Na"] + caustic + 2 * cleanup_soda,
        "Cl": feed["Cl"],
    }
    vapor = value(cleanup.water["concentrator_vapor_kg"]) * raw
    trim = value(cleanup.water["concentrator_trim_water_kg"]) * raw
    wash = value(cleanup.water["fresh_wash_water_kg"]) * raw
    reaction = value(cleanup.water["neutralization_reaction_water_kg"]) * raw
    cleaned_input["H2O"] = value(liquor.water_mol_h) + (wash + reaction + trim) / WATER
    cleaned_output = {e: concentrate[e] + cleanup_cake[e] for e in cleaned_input}
    cleaned_output["H2O"] += vapor / WATER
    carbon_input = concentrate | {
        "Na": concentrate["Na"] + 2 * soda,
        "C": concentrate["C"] + soda,
    }
    carbon_output = {e: purge[e] + wet_cake[e] for e in carbon_input}
    carbon_output["Li"] += 2 * crystals
    carbon_output["C"] += crystals

    def residuals(incoming, outgoing):
        return {
            e: {
                "mol_h": n - outgoing[e],
                "relative": (n - outgoing[e]) / max(n, outgoing[e], 1e-15),
            }
            for e, n in incoming.items()
        }

    hard_solids = cleanup.precipitator.precipitate_state_block[0].flow_mol_comp
    solids = {e: value(hard_solids[e]) * raw for e in hard_solids}
    for s, e in cleanup_and_evaporation.SOLIDS.items():
        if s in solids:
            cleaned_input[e] = feed.get(e, 0.0)
            cleaned_output[e] = (
                cleanup_cake.get(e, 0.0) + solids[s] + concentrate.get(e, 0.0)
            )
    free_h = feed["Cl"] - sum(
        waters.CHARGE[e] * n
        for e, n in feed.items()
        if e in ("Li", "Na", "Mg", "Ca", "Sr")
    )
    inlet_charge = free_h - feed["H"]
    return {
        "inventory_mol_h": feed,
        "declared_absent": liquor.absent_species,
        "acid_residual": {
            "mol_per_raw_l": inlet_charge / raw,
            "relative": inlet_charge / feed["H"],
        },
        "caustic_mol_h": caustic,
        "cleanup_soda_mol_h": cleanup_soda,
        "hardness_solids_mol_h": solids,
        "vapor_kg_h": vapor,
        "concentrate_water_kg_h": concentrate["H2O"] * WATER,
        "concentrate_li_mol_kg": concentrate["Li"] / (concentrate["H2O"] * WATER),
        "salt_mol_kg": {
            c.basis: c.value
            for c in model.carbonation_applicability.checks
            if c.quantity == "nacl_equivalent"
        },
        "cake_crystal_kg_h": value(cake.dry_lce_kg_h),
        "cleanup_residuals": residuals(cleaned_input, cleaned_output),
        "carbonation_residuals": residuals(carbon_input, carbon_output),
    }


def change_outlet(route, name, change):
    stages = tuple(
        (
            replace(
                stage,
                outlets=stage.outlets
                | {
                    name: replace(
                        stage.outlets[name],
                        inventory=change(stage.outlets[name].inventory),
                    )
                },
            )
            if name in stage.outlets
            else stage
        )
        for stage in route.cycle.stages
    )
    return replace(route, cycle=replace(route.cycle, stages=stages))


def assert_refused(route, feed, disposition):
    assessment = route.screen(feed)
    assert assessment.disposition == disposition
    model = ConcreteModel()
    for operation in (
        lambda: route.project(feed),
        lambda: route.build(model, feed, raw_l_h=100_000),
    ):
        with pytest.raises(MaterialApplicabilityError) as error:
            operation()
        assert error.value.applicability == assessment
    assert not list(model.component_objects())
    return assessment


@pytest.mark.unit
def test_ledger_closes_and_flags_unbooked_rinse_lithium():
    route, feed = chloride_fixture()
    ledger = route.cycle.balance()
    assert ledger["status"] == "closed"
    for group in (
        ledger["cycle"],
        ledger["aqueous_charge"],
        *ledger["stages"].values(),
    ):
        assert max(abs(row["per_raw_l"]) for row in group.values()) <= BALANCE_TOL

    loading = route.cycle.stages[0]
    duplicate = replace(loading, outlets={"raw_feed": loading.outlets["spent_brine"]})
    with pytest.raises(ValueError, match="distinct stream names"):
        replace(route.cycle, stages=(duplicate, *route.cycle.stages[1:]))

    def adjust_lithium(amount):
        def change(inventory):
            changes = {
                "Li": inventory.mol["Li"] + amount,
                "Cl": inventory.mol["Cl"] + amount,
            }
            return replace(
                inventory,
                mol=inventory.mol | changes,
                ionic_mol=inventory.ionic_mol | changes,
            )

        return change

    loss = change_outlet(route, "eluate", adjust_lithium(-0.001))
    residual = loss.cycle.balance()
    assert residual["status"] == "failed"
    assert residual["cycle"]["Li"]["per_raw_l"] == pytest.approx(0.001)
    assert residual["stages"]["elution"]["Li"]["status"] == "failed"
    assert_refused(loss, feed, "outside_domain")
    with pytest.raises(ValueError, match="closed stage"):
        loss.cycle.scale(1)

    recovered = change_outlet(loss, "dirty_rinse", adjust_lithium(0.001))
    assert recovered.cycle.balance()["cycle"]["Li"]["status"] == "closed"
    assert recovered.cycle.balance()["status"] == "failed"
    # Reassign the extra rinse to elution, where the retained inventory was released.
    stages = list(loss.cycle.stages)
    dirty = stages[1].outlets["dirty_rinse"]
    rinse = replace(
        dirty.inventory,
        mol=dict.fromkeys(dirty.inventory.mol, 0.0) | {"Li": 0.001, "Cl": 0.001},
        ionic_mol=dict.fromkeys(dirty.inventory.ionic_mol, 0.0)
        | {"Li": 0.001, "Cl": 0.001},
        water_kg=0.001,
        solution_l=0.001,
    )
    elution = stages[2]
    product = elution.outlets["eluate"]
    cut = product.inventory
    stages[2] = replace(
        elution,
        outlets={
            "eluate": replace(
                product,
                inventory=replace(
                    cut,
                    water_kg=cut.water_kg - rinse.water_kg,
                    solution_l=cut.solution_l - rinse.solution_l,
                ),
            ),
            "elution_rinse": Stream(rinse, dirty.destination),
        },
    )
    recovered = replace(recovered, cycle=replace(recovered.cycle, stages=tuple(stages)))
    assert recovered.cycle.balance()["status"] == "closed"
    built = recovered.build(ConcreteModel(), feed, raw_l_h=100_000)
    assert built.side_streams["elution_rinse"].components["Li"] == pytest.approx(100.0)
    assert (
        built.applicability.details["side_stream_destinations"]["elution_rinse"]
        == "spent rinse treatment"
    )


@pytest.mark.unit
def test_contradictory_interstitial_ionic_assay_refuses_admission():
    route, feed = chloride_fixture()
    loading, displacement, *rest = route.cycle.stages
    pore = loading.end["interstitial"]
    contradictory = replace(
        pore,
        ionic_mol=pore.ionic_mol | {e: pore.ionic_mol[e] + 0.100 for e in ("Li", "Cl")},
    )
    stages = (
        replace(loading, end=loading.end | {"interstitial": contradictory}),
        replace(
            displacement, start=displacement.start | {"interstitial": contradictory}
        ),
        *rest,
    )
    route = replace(route, cycle=replace(route.cycle, stages=stages))
    ledger = route.cycle.balance()
    assert ledger["status"] == "failed"
    assessment = assert_refused(route, feed, "outside_domain")
    for name in ("loading/interstitial_end", "displacement/interstitial_start"):
        for species in ("Li", "Cl"):
            check = ledger["ionic_inventory"][name][species]
            assert check["status"] == "failed"
            assert check["per_raw_l"] == pytest.approx(0.100)
            assert (
                f"{name}: {species} ionic assay conflicts with material inventory"
                in assessment.reasons
            )


@pytest.mark.unit
def test_loading_feed_ph_requires_matching_recorded_values():
    route, feed = chloride_fixture()
    loading, *rest = route.cycle.stages
    raw_feed = loading.inlets["raw_feed"]
    for inlet_ph, feed_ph, reason in (
        (2.0, 6.0, "Cycle raw_feed loading pH 2.0 differs from reported feed pH 6.0"),
        (None, 6.0, "Cycle raw_feed loading pH is unquantified"),
        (6.0, None, "Raw assay pH is unquantified"),
    ):
        inlet = replace(raw_feed, inventory=replace(raw_feed.inventory, ph=inlet_ph))
        stage = replace(loading, inlets=loading.inlets | {"raw_feed": inlet})
        assay = replace(feed, ph=feed_ph)
        candidate = replace(
            route, cycle=replace(route.cycle, stages=(stage, *rest)), matched_feed=assay
        )
        assert reason in assert_refused(candidate, assay, "data_limited").reasons
    inlet = replace(
        raw_feed, inventory=replace(raw_feed.inventory, ph=6.000000000000001)
    )
    stage = replace(loading, inlets=loading.inlets | {"raw_feed": inlet})
    near_candidate = replace(
        route, cycle=replace(route.cycle, stages=(stage, *rest)), matched_feed=feed
    )
    assert near_candidate.screen(feed).disposition == "exploratory"


@pytest.mark.unit
def test_stream_matching_stage_inventory_label_still_checks_ionic_assay():
    route, feed = chloride_fixture()
    loading, *rest = route.cycle.stages
    spent = loading.outlets["spent_brine"]
    contradictory = replace(
        spent,
        inventory=replace(
            spent.inventory,
            ionic_mol=spent.inventory.ionic_mol
            | {e: spent.inventory.ionic_mol[e] + 0.100 for e in ("Li", "Cl")},
        ),
    )
    outlets = {
        ("loading/interstitial_end" if name == "spent_brine" else name): (
            contradictory if name == "spent_brine" else stream
        )
        for name, stream in loading.outlets.items()
    }
    candidate = replace(
        route,
        cycle=replace(route.cycle, stages=(replace(loading, outlets=outlets), *rest)),
    )
    balance = candidate.cycle.balance()
    assert balance["status"] == "failed"
    assert set(balance["ionic_inventory"]["loading/interstitial_end"]) == {"Li", "Cl"}
    assessment = assert_refused(candidate, feed, "outside_domain")
    assert (
        "loading/interstitial_end: Li ionic assay conflicts with material inventory"
        in assessment.reasons
    )


@pytest.mark.unit
def test_missing_physical_duty_recipe_refuses_admission():
    route, feed = chloride_fixture()
    assessment = assert_refused(replace(route, duty_recipe=None), feed, "data_limited")
    assert "Missing physical duty recipe" in assessment.reasons


@pytest.mark.unit
@pytest.mark.parametrize("coordinate", ["Cl", "water_kg", "SO4"])
def test_unquantified_cut_refuses_screen_and_build(coordinate):
    route, feed = chloride_fixture()

    def blank(inventory):
        if coordinate == "water_kg":
            return replace(inventory, water_kg=None)
        return replace(
            inventory,
            mol={e: n for e, n in inventory.mol.items() if e != coordinate},
            absent=tuple(e for e in inventory.absent if e != coordinate),
            ionic_mol={e: n for e, n in inventory.ionic_mol.items() if e != coordinate},
        )

    route = change_outlet(route, "eluate", blank)
    assert route.cycle.balance()["cycle"][coordinate]["status"] == "unquantified"
    assessment = assert_refused(route, feed, "data_limited")
    assert f"eluate: {coordinate} unquantified on {SYNTHETIC}" in assessment.reasons


@pytest.mark.unit
@pytest.mark.parametrize(("site", "lithium"), [("164", 117), ("115557", 30)])
def test_site_transfer_refused_with_retained_assay(site, lithium):
    feed = waters.BrineFeed.from_site(site)
    route = AdsorptionIXRoute()
    assessment = assert_refused(route, feed, "data_limited")
    assert assessment.details["raw_assay"]["ions_mg_l"]["Li"] == lithium
    if site == "164":
        assert assessment.details["raw_assay"]["ions_mg_l"]["Ba"] > 0
        assert assessment.details["analyte_states"]["K"] == "not_reported"
    else:
        assert all(
            assessment.details["raw_assay"]["ions_mg_l"][e] > 0 for e in ("SO4", "HCO3")
        )
    complete = replace(
        feed,
        ions_mg_l={e: feed.ions_mg_l.get(e, 0) for e in waters.ANALYTES if e != "DIC"},
        below_detection={},
        dic_mg_c_l=feed.dic_mg_c_l or 0,
        water_kg_per_l=feed.water_kg_per_l or 1,
    )
    assert set(TRANSFER_GAPS) <= set(
        assert_refused(route, complete, "data_limited").reasons
    )


# USGS PWGD v3 IDUSGS rows outside the packaged assay subset. Ion and TDS
# concentrations are in mg/L. Preserve missing reports, including all DIC.
_ADDITIONAL_ASSAYS = """IDUSGS,Li,Na,K,Ca,Mg,Sr,Ba,Cl,Br,SO4,HCO3,SG,TDS,PH,TEMP
20492,90.1,98647,7150,24400,1770,1820,,203814,770,260,,1.212,338868,5.16,213.8
1005,208,52800,270,25000,1890,7700,22400,146000,1070,,,1.166,258000,,
1568,93,20900,144,4360,293,1090,1340,43300,261,,,1.051,74600,7,
1570,202,41100,274,14800,875,3710,5070,102000,697,49.4,,1.11,169000,6.4,
103144,56,21404,1415,3868,195,112,,40816,60,1992,205,1.049,70255,6.6,80
45101,61,75370,8000,40980,1720,2561,9,203075,1878,177,,1.222,334629,2,80
115047,100.13,45341,818,10519,862,5640,1052,96624,1323,,,1.078,118048,,
"""


@pytest.mark.unit
@pytest.mark.parametrize(
    "site",
    (
        "45903",
        "17258",
        "BR-2",
        "MS-2",
        "164",
        "DM-5",
        "115557",
        "1005",
        "1570",
        "115047",
        "1568",
        "20492",
        "45101",
        "103144",
    ),
)
@pytest.mark.parametrize(
    "formulation", ("pan2024_al_ldh", "tian2022_hmo", "seip2021_hmo2", "jang2018_hto")
)
def test_site_formulation_requires_both_transfer_records(
    site, formulation, tmp_path, monkeypatch
):
    extra = tmp_path / "additional_assays.csv"
    extra.write_text(_ADDITIONAL_ASSAYS, encoding="utf-8")
    supplemental = (str(extra), *waters.TABLES[1][1:])
    monkeypatch.setattr(waters, "TABLES", (*waters.TABLES, supplemental))
    feed = waters.BrineFeed.from_site(site)
    result = assert_refused(
        AdsorptionIXRoute(formulation_id=formulation), feed, "data_limited"
    )
    assert result.details["formulation_id"] == formulation
    assert set(TRANSFER_GAPS) <= set(result.reasons)
    assert not result.details["loading_evidence_released"]
    assert not result.details["elution_transfer_evidence_released"]


@pytest.mark.unit
@pytest.mark.parametrize("loading", (False, True))
@pytest.mark.parametrize("elution", (False, True))
def test_separate_evidence_release_requires_matched_assay(loading, elution):
    route, feed = chloride_fixture()
    route = replace(
        route,
        loading_evidence_ids=route.loading_evidence_ids if loading else (),
        elution_transfer_evidence_ids=(
            route.elution_transfer_evidence_ids if elution else ()
        ),
    )
    result = route.screen(feed)
    assert result.details["loading_evidence_released"] is loading
    assert result.details["elution_transfer_evidence_released"] is elution
    assert result.disposition == (
        "exploratory" if loading and elution else "data_limited"
    )
    assert (TRANSFER_GAPS[0] in result.reasons) is not loading
    assert (TRANSFER_GAPS[1] in result.reasons) is not elution
    changed = route.screen(replace(feed, ph=5.0))
    assert set(TRANSFER_GAPS) <= set(changed.reasons)
    assert changed.disposition == "data_limited"


@pytest.mark.unit
def test_periodic_cycle_requires_hydraulics_and_displacement():
    route, feed = chloride_fixture()
    cycle = route.cycle
    for incomplete in (
        replace(cycle, bed_l=None),
        replace(cycle, sorbent_kg=None),
        replace(
            cycle,
            stages=tuple(
                replace(step, name="unknown") if step.name == "displacement" else step
                for step in cycle.stages
            ),
        ),
    ):
        assert_refused(replace(route, cycle=incomplete), feed, "data_limited")


@pytest.mark.unit
def test_literature_formulations_stay_in_the_public_comparison():
    feed = waters.BrineFeed.from_site("164")
    results = screen_routes(
        feed, routes=(D2Route(), HBTATOPORoute(), *LITERATURE_ROUTES)
    )
    assert len(results) == 6
    assert tuple(row.route for row in results[2:]) == (
        "Al-LDH",
        "HMO-2",
        "HTO",
        "TP207",
    )
    for route, result, reason in zip(
        LITERATURE_ROUTES,
        results[2:],
        (
            "sorbent/interstitial inventory",
            "second-cycle elution",
            "Ti-loss inventory",
            "high-salinity competing-ion breakthrough",
        ),
        strict=True,
    ):
        assert result == assert_refused(route, feed, "data_limited")
        assert any(reason in item for item in result.reasons)
    al, hmo, _, _ = results[2:]
    assert any(
        "BO3^3- at 0.87 and 0.10 g/L solution" in item for item in al.limitations
    )
    assert any(
        "BO3^3- printed mass" in item for item in al.details["outside_domain_reasons"]
    )
    assert set(("SO4", "Mn")) <= {
        reason.split(": ")[1].split()[0]
        for reason in hmo.details["outside_domain_reasons"]
    }


@pytest.mark.unit
def test_printed_boron_is_not_a_molar_or_charge_assay():
    route, feed = chloride_fixture()

    def unquantified_boron(cut):
        return replace(
            cut,
            absent=tuple(e for e in cut.absent if e != "B"),
            known_present={
                "B": "BO3^3- printed mass, unverified elemental/ionic basis"
            },
        )

    route = change_outlet(route, "eluate", unquantified_boron)
    ledger = route.cycle.balance()
    assert ledger["cycle"]["B"]["status"] == "unquantified"
    assert ledger["aqueous_charge"]["eluate"]["status"] == "closed"
    assessment = assert_refused(route, feed, "data_limited")
    assert assessment.details["known_present"]["B"].startswith("BO3^3- printed mass")
    assert any(
        "B requires accounted removal" in reason for reason in assessment.reasons
    )


@pytest.mark.unit
@pytest.mark.parametrize("species", ["C", "K", "SO4"])
def test_unsupported_species_keeps_any_missing_inventory_reason(species):
    route, feed = chloride_fixture()

    additions = {
        "C": {"C": 0.001},
        "K": {"K": 0.001, "Cl": 0.001},
        "SO4": {"SO4": 0.001, "Na": 0.002},
    }[species]

    def spiked(inventory):
        mol = inventory.mol | {
            e: (inventory.amount(e) or 0) + n for e, n in additions.items()
        }
        ionic_additions = (
            {"CO2": additions["C"]}
            if species == "C"
            else {e: mol[e] for e in additions}
        )
        return replace(
            inventory,
            mol=mol,
            ionic_mol=inventory.ionic_mol | ionic_additions,
            absent=tuple(e for e in inventory.absent if e not in additions),
        )

    route = change_outlet(route, "eluate", spiked)
    elution = route.cycle.stages[2]
    acid = elution.inlets["acid"]
    elution = replace(
        elution, inlets={"acid": replace(acid, inventory=spiked(acid.inventory))}
    )
    route = replace(
        route,
        cycle=replace(
            route.cycle,
            stages=(
                *route.cycle.stages[:2],
                elution,
                route.cycle.stages[3],
            ),
        ),
    )
    assert route.cycle.balance()["status"] == "closed"
    for blank, expected in ((False, "outside_domain"), (True, "data_limited")):
        outside = (
            change_outlet(
                route, "eluate", lambda inventory: replace(inventory, water_kg=None)
            )
            if blank
            else route
        )
        assessment = assert_refused(outside, feed, expected)
        assert (
            f"eluate: {species} requires evidence-backed fixed zero or removal"
            in assessment.reasons
        )
        assert (
            any(
                "eluate: water_kg unquantified" in reason
                for reason in assessment.reasons
            )
            == blank
        )


@pytest.mark.unit
def test_reported_carbon_requires_accounted_removal():
    route, feed = chloride_fixture(incoming_c=0.002)
    model = ConcreteModel()
    model.carbon = Var(initialize=0)
    built = route.build(model, feed, raw_l_h=100_000)
    assert built.side_streams["conditioning_co2"].components["C"] == pytest.approx(200)
    assert "C" in built.liquor.absent_species
    implicit = change_outlet(
        route,
        "eluate",
        lambda cut: replace(
            cut,
            absent=tuple(e for e in cut.absent if e != "C"),
        ),
    )
    assert (
        "eluate: C omitted without evidence of absence"
        in assert_refused(implicit, feed, "data_limited").reasons
    )
    explicit = change_outlet(
        implicit, "eluate", lambda cut: replace(cut, mol=cut.mol | {"C": model.carbon})
    )
    assert_refused(explicit, feed, "outside_domain")
    model.carbon.fix()
    assert (
        value(explicit.build(model, feed, raw_l_h=100_000).liquor.species_mol_h["C"])
        == 0
    )


@pytest.mark.unit
def test_receiver_free_acid_is_checked_independently_of_ledger_tolerance():
    route, feed = chloride_fixture()

    # This residual passes the per-raw-litre ledger but exceeds the receiver's
    # relative check on 0.01 mol HCl per raw litre.
    def added_h(inventory):
        changed = {"H": inventory.mol["H"] + 2e-10}
        return replace(
            inventory,
            mol=inventory.mol | changed,
            ionic_mol=inventory.ionic_mol | changed,
        )

    route = change_outlet(route, "eluate", added_h)
    stages = list(route.cycle.stages)
    elution = stages[2]
    acid = elution.inlets["acid"]
    stages[2] = replace(
        elution, inlets={"acid": replace(acid, inventory=added_h(acid.inventory))}
    )
    route = replace(route, cycle=replace(route.cycle, stages=tuple(stages)))
    assert route.cycle.balance()["status"] == "closed"
    assert (
        "free_H_disagrees_with_chloride_minus_metal_equivalents"
        in route.screen(feed).reasons
    )
    with pytest.raises(MaterialApplicabilityError, match="free_H_disagrees"):
        route.build(ConcreteModel(), feed, raw_l_h=100_000)


@pytest.mark.unit
def test_periodic_rates_require_timing_and_restoration():
    route, feed = chloride_fixture()
    for cycle in (
        replace(route.cycle, periodic_evidence=None),
        replace(
            route.cycle,
            stages=(
                replace(route.cycle.stages[0], elapsed_h=float("nan")),
                *route.cycle.stages[1:],
            ),
        ),
    ):
        assessment = assert_refused(replace(route, cycle=cycle), feed, "data_limited")
        assert (
            "Periodic rate requires recipe-matched cycle and timing evidence"
            in assessment.reasons
        )


@pytest.mark.unit
def test_delivery_projection_uses_original_raw_litres_and_retains_li_loss():
    route, assay = chloride_fixture()
    basis = CarbonateBasis("dic", assay.ph, "synthetic recipe")
    feed = prepare_feed(
        assay, 100_000, temperature_c=25, pressure_pa=101325, carbonate=basis
    )
    half = replace(
        feed.liquid,
        volume_l_h=50_000,
        mol_h={e: n / 2 for e, n in feed.liquid.mol_h.items()},
    )
    handoff = replace(feed, liquid=half)
    admission = route.admit(handoff)
    result = route.screen_delivery(feed, half)
    assert result == admission.applicability
    built = route.build(ConcreteModel(), admission)
    assert built.liquor.raw_l_h == 100_000
    assert built.liquor.species_mol_h["Li"] == pytest.approx(3000)
    assert built.duties["fresh_water"].quantity == pytest.approx(5.5)
    with pytest.raises(MaterialApplicabilityError, match="stale"):
        route.build(ConcreteModel(), replace(admission, evidence_ids=()))
    with pytest.raises(ValueError, match="already specifies"):
        route.build(ConcreteModel(), admission, raw_l_h=50_000)
    assert result.disposition == "exploratory"
    assert result.details["preconcentration_li_loss_mol_h"] == pytest.approx(3750)
    assert result.projection.feed_mol_l["Li"] == pytest.approx(0.075)
    assert result.projection.model_mol_l["Li"] == pytest.approx(0.0375)
    assert result.projection.conditioning["eluate"]["Li"] == pytest.approx(0.03)
    changed = replace(half, mol_h=half.mol_h | {"Li": 3700})
    refused = route.screen_delivery(feed, changed)
    assert refused.disposition == "data_limited"
    assert set(TRANSFER_GAPS) <= set(refused.reasons)


@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("epcsaft")
    if "phase_outlet_map" not in FlashData.CONFIG:
        pytest.importorskip("epcsaft_pse")
    if not SolverFactory("ipopt").available():
        pytest.skip("requires IPOPT")


@pytest.fixture(scope="module")
def live(engine):
    model, cake, settings = attach_case()
    solve_carbonation(model)
    return model, cake, settings


@pytest.mark.component
def test_public_material_attachment_and_finishing(live, record_property):
    model, cake, _ = live
    record = material_record(model, cake)
    assert record["inventory_mol_h"]["Li"] == pytest.approx(6000)
    assert model.recovery.applicability.projection.feed_mol_l["Li"] == pytest.approx(
        0.075
    )
    assert record["acid_residual"]["mol_per_raw_l"] == pytest.approx(0, abs=1e-12)
    assert abs(record["acid_residual"]["relative"]) < 1e-8
    assert record["caustic_mol_h"] == pytest.approx(1040)
    assert record["cleanup_soda_mol_h"] == pytest.approx(25)
    assert record["hardness_solids_mol_h"] == pytest.approx(
        {"CaCO3": 20, "Mg(OH)2": 20, "SrCO3": 5}
    )
    assert "K" in record["declared_absent"] and "K" not in cake.mother_mol_kg
    assert record["cake_crystal_kg_h"] == pytest.approx(174.49, rel=1e-4)
    for unit in ("cleanup", "carbonation"):
        residuals = record[unit + "_residuals"].values()
        assert max(abs(v["mol_h"]) for v in residuals) < 1e-7
        assert max(abs(v["relative"]) for v in residuals) < 1e-10
    more_acid, acid_cake, _ = attach_case(acid=0.02)
    solve_carbonation(more_acid)
    high = material_record(more_acid, acid_cake)
    assert high["caustic_mol_h"] - record["caustic_mol_h"] == pytest.approx(1000)
    row, diagnostics = finish_material(model, cake)
    assert row["dry_product_kg_h"] == pytest.approx(161.39, rel=1e-4)
    assert abs(row["whole_cake_li_closure_kg_h"]) < 1e-6
    assert max(map(abs, diagnostics["finishing_loop_mol_h"].values())) < 1e-5
    assert cake.gate_usd_t is None
    record_property("crude_kg_h", record["cake_crystal_kg_h"])
    for unit in ("cleanup", "carbonation"):
        record_property(
            f"{unit}_max_residual_mol_h",
            max(abs(r["mol_h"]) for r in record[unit + "_residuals"].values()),
        )
    record_property("finished_kg_h", row["dry_product_kg_h"])
    record_property(
        "free_h_residual_mol_per_raw_l", record["acid_residual"]["mol_per_raw_l"]
    )


@pytest.mark.component
def test_lithium_target_and_tenfold_scaling(live):
    model, cake, _ = live
    base = material_record(model, cake)
    large, large_cake, _ = attach_case(raw_l_h=1_000_000)
    solve_carbonation(large)
    scaled = material_record(large, large_cake)
    assert large.recovery.applicability.details["rates"]["equivalent_beds"] == 2_000_000
    assert scaled["inventory_mol_h"] == pytest.approx(
        {e: n * 10 for e, n in base["inventory_mol_h"].items()}
    )
    assert scaled["concentrate_li_mol_kg"] == pytest.approx(
        base["concentrate_li_mol_kg"]
    )
    assert scaled["salt_mol_kg"] == pytest.approx(base["salt_mol_kg"])
    assert scaled["cake_crystal_kg_h"] == pytest.approx(
        base["cake_crystal_kg_h"] * 10, rel=1e-4
    )
    assert scaled["vapor_kg_h"] == pytest.approx(base["vapor_kg_h"] * 10)
    expected = {
        "power": (15, u.kW),
        "heat": (300, u.MJ / u.hr),
        "fresh_water": (11, u.m**3 / u.hr),
    }
    assert set(large.recovery.duties) == set(model.recovery.duties) == set(expected)
    for name, (quantity, units) in expected.items():
        assert str(model.recovery.duties[name].units) == str(units)
        assert model.recovery.duties[name].quantity == pytest.approx(quantity)
        assert large.recovery.duties[name].quantity == pytest.approx(quantity * 10)
    stronger, stronger_cake, _ = attach_case(target=1.0)
    solve_carbonation(stronger)
    raised = material_record(stronger, stronger_cake)
    assert raised["concentrate_li_mol_kg"] == pytest.approx(1.0)
    assert raised["vapor_kg_h"] - base["vapor_kg_h"] == pytest.approx(
        base["concentrate_water_kg_h"] - raised["concentrate_water_kg_h"]
    )
    assert raised["vapor_kg_h"] > base["vapor_kg_h"] + 1400


@pytest.mark.component
def test_carbonation_salt_guard_at_both_states(engine):
    baseline, _, _ = attach_case(hardness=False)
    carbon_water = value(baseline.fs.carbonation.water_molar_mass_kg)
    concentrate_water_kg = (
        value(baseline.fs.concentration.concentrate_state[0].flow_mol_comp["H2O"])
        * carbon_water
    )
    model, _, _ = attach_case(
        hardness=False,
        collected_na=nextafter(6.0 * concentrate_water_kg - 0.07, 0.0),
    )
    checks = [
        c
        for c in model.carbonation_applicability.checks
        if c.quantity == "nacl_equivalent"
    ]
    assert {c.basis for c in checks} == {
        "evaporator concentrate",
        "reactor mixed inlet",
    }
    assert all(
        c.value == pytest.approx(6.0, rel=1e-12, abs=1e-12) and c.inside for c in checks
    )
    with pytest.raises(MaterialApplicabilityError) as error:
        attach_case(hardness=False, collected_na=6.1 * concentrate_water_kg - 0.07)
    assert error.value.applicability.checks[-1].basis == "evaporator concentrate"
    assert error.value.applicability.checks[-1].value == pytest.approx(6.1)
    mixed = model.fs.carbonation.mixer.mixed_state[0].flow_mol_comp
    mixed["Cl"].set_value(6.1 * value(mixed["H2O"]) * carbon_water)
    with pytest.raises(MaterialApplicabilityError) as error:
        check_carbonation_domain(model.fs)
    assert error.value.applicability.checks[-1].basis == "reactor mixed inlet"
    assert error.value.applicability.checks[-1].value == pytest.approx(6.1)


@pytest.mark.component
def test_incomplete_economics_refuses_public_integrated_build(engine):
    route, feed = chloride_fixture()
    model = ConcreteModel()
    with pytest.raises(
        ValueError,
        match="missing purchase price: spent rinse treatment.*missing first-fill price: sorbent",
    ):
        build_upstream(model, brine=feed, route=route, capacity_m3_h=100)
    assert model.fs.component("plant_sizing") is None
    assert model.fs.component("plant_costing") is None
    assert value(
        model.recovery.costing.purchases["spent rinse treatment"].rate
    ) == pytest.approx(2000)
    assert value(model.recovery.costing.first_fill["sorbent"].mass_kg) == pytest.approx(
        60_000
    )
    fields = model.recovery.costing
    priced = replace(
        fields,
        purchases={
            name: replace(purchase, price=1)
            for name, purchase in fields.purchases.items()
        },
    )
    with pytest.raises(
        ValueError, match="missing first-fill price: sorbent.*common operating-hour"
    ):
        build_integrated_duties(replace(model.recovery, costing=priced))
    fully_priced = replace(
        priced,
        first_fill={
            name: replace(entry, price_usd_kg=1)
            for name, entry in priced.first_fill.items()
        },
    )
    with pytest.raises(ValueError, match="^Integrated economics unavailable"):
        build_integrated_duties(replace(model.recovery, costing=fully_priced))


@pytest.mark.component
def test_priced_fixture_passes_live_rates_to_common_accounts(engine):
    model, _, settings = attach_case()
    recovery = model.recovery
    names = {
        "power": "purchased_power",
        "heat": "purchased_heat",
        "fresh_water": "purchased_water",
    }
    waste = "spent rinse treatment"
    accounts = {
        "purchased_power": (15, u.kW),
        "purchased_heat": (300, u.MJ / u.hr),
        "purchased_water": (11, u.m**3 / u.hr),
        waste: (2000, u.kg / u.hr),
    }
    model.fs.duty_multiplier = multiplier = Param(accounts, initialize=1, mutable=True)
    purchase = recovery.costing.purchases[waste]
    model.recovery = replace(
        recovery,
        duties={
            key: replace(duty, quantity=duty.quantity * multiplier[names[key]])
            for key, duty in recovery.duties.items()
        },
        costing=replace(
            recovery.costing,
            purchases={
                waste: replace(
                    purchase,
                    rate=purchase.rate * multiplier[waste],
                    price=0.02 * costing.usd_per(u.kg),
                )
            },
            first_fill={
                name: replace(fill, price_usd_kg=1)
                for name, fill in recovery.costing.first_fill.items()
            },
        ),
    )
    # Exercise the account balances with fixture prices. The public economics gate still refuses.
    scenario = settings | dict(
        capacity_m3_h=100,
        operating_hours=costing.INPUTS["operating_hours"],
        prices=costing.PRICES,
        staff_per_shift=costing.STAFF_PER_SHIFT,
        crf=costing.CRF,
        concentration_equipment="mvr",
    )
    record = plant_duties.build(model, scenario, crude_dryer=False)

    def hourly_rates():
        return {
            name: value(u.convert(record["purchases"][name][0], units))
            for name, (_, units) in accounts.items()
        }

    baseline = hourly_rates()
    for name, (increment, _) in accounts.items():
        multiplier[name] = 2
        assert hourly_rates() == pytest.approx(
            baseline | {name: baseline[name] + increment}
        )
        multiplier[name] = 1
    assert waste in record["waste"]


IX_SPECIES = {"H2O": "H2O", "Li_+": "Li", "Na_+": "Na", "Cl_-": "Cl"}
IX_MOLALITY = {"Li": 0.05, "Na": 0.30, "Cl": 0.35}


@pytest.fixture(scope="module")
def ix_model():
    get_solver = pytest.importorskip("watertap.core.solvers").get_solver
    mcas = pytest.importorskip("watertap.property_models.multicomp_aq_sol_prop_pack")

    from prommis.ion_exchange.ion_exchange_multicomponent import IonExchangeMultiComp

    if not SolverFactory("ipopt").available():
        pytest.skip("requires IPOPT")
    species = IX_SPECIES
    blocks = ConcreteModel()
    blocks.fs = FlowsheetBlock(dynamic=False)
    blocks.fs.properties = mcas.MCASParameterBlock(
        solute_list=list(species)[1:],
        mw_data={"H2O": 0.01801528}
        | {
            ion: waters.MOLAR_MASS[e] / 1000 for ion, e in species.items() if e != "H2O"
        },
        charge={ion: waters.CHARGE[e] for ion, e in species.items() if e != "H2O"},
        molar_volume_data={("Liq", ion): 2e-5 for ion in list(species)[1:]},
        diffus_calculation="HaydukLaudie",
    )
    data = files("prommis.ion_exchange") / "data"
    blocks.fs.ix = unit = IonExchangeMultiComp(
        property_package=blocks.fs.properties,
        regenerant="single_use",
        hazardous_waste=False,
        reactive_ions=["Li_+", "Na_+"],
        target_component="Li_+",
        number_of_trapezoids=30,
        minimum_concentration_trapezoids=1e-3,
        resin="S950",
        resin_data_path=str(data / "resin_data.json"),
    )
    state = unit.process_flow.properties_in[0]
    state.temperature.fix(298.15)
    state.pressure.fix(100_000)
    molality = IX_MOLALITY
    amounts = {"H2O": 1 / 0.01801528, **molality}
    water_kg_s = 1.67e-5
    for label, element in species.items():
        state.flow_mol_phase_comp["Liq", label].fix(amounts[element] * water_kg_s)

    for name in ("flow_vol_phase", "conc_mass_phase_comp"):
        getattr(state, name)
        getattr(unit.process_flow.properties_out[0], name)
    unit.bed_porosity.setub(1.0)
    for variable, lower in (
        (unit.number_columns, 0),
        (unit.bed_diameter, 0.01),
        (unit.bed_depth, 0.01),
        (unit.service_flow_rate, 1e-10),
        (unit.loading_rate, 1e-16),
        (state.visc_k_phase["Liq"], 1e-16),
        (state.flow_vol_phase["Liq"], 1e-16),
    ):
        variable.setlb(lower)
    for variable, amount in (
        (unit.resin_diam, 750e-6),
        (unit.resin_density, 1126.61),
        (unit.bed_depth, 1.0),
        (unit.bed_diameter, 0.015),
        (unit.bed_porosity, 0.8),
        (unit.number_columns, 1),
        (unit.number_columns_redundant, 1),
    ):
        variable.fix(amount)
    unit.loading_rate.set_value(9.43e-5)
    unit.ebct.set_value(pi * 0.0075**2 / (water_kg_s / 1000))
    # Upstream S4b fixture uses its resin's La and Dy fits solely to solve the host unit.
    fits = json.loads((data / "parmest_data.json").read_text())
    for ion, fit in (("Li_+", "La"), ("Na_+", "Dy")):
        unit.conc_comp_norm_trapezoids[ion, 0].fix(1e-12)
        unit.breakthrough_time_trapezoids[ion, 0].fix(1e-3)
        state.diffus_phase_comp["Liq", ion].setlb(1e-16)
        unit.bv_50[ion].setlb(1e-3)
        for trap in range(1, unit.number_of_trapezoids + 1):
            unit.conc_comp_norm_trapezoids[ion, trap].setlb(1e-16)
        for name in ("freundlich_n", "mass_transfer_coeff", "bv_50"):
            getattr(unit, name)[ion].fix(fits[name][fit])
        unit.conc_comp_norm_breakthrough[ion].fix(0.99)
    for ion in species:
        flow = value(state.flow_mol_phase_comp["Liq", ion])
        blocks.fs.properties.set_default_scaling(
            "flow_mol_phase_comp", 1 / flow, index=("Liq", ion)
        )
    calculate_scaling_factors(blocks)
    unit.initialize()
    assert_optimal_termination(get_solver().solve(blocks))

    return blocks


@pytest.mark.component
def test_ix_bridge_uses_host_geometry_timing_and_loading_integrals(ix_model):
    unit = ix_model.fs.ix
    reported = ion_exchange_cycle_outputs(unit)
    assert value(reported["bed_volume"]) == pytest.approx(pi * (0.015 / 2) ** 2)
    assert value(reported["column_volume"]) > value(reported["bed_volume"])
    assert value(reported["columns"]) == 1
    assert value(reported["installed_columns"]) == 2
    assert value(reported["cycle_time"]) == pytest.approx(
        value(reported["loading_time"] + unit.backwash_time)
    )
    inlet, outlet = (
        unit.process_flow.properties_in[0],
        unit.process_flow.properties_out[0],
    )
    for ion, amount in reported["removed_mol"].items():
        difference = (
            inlet.flow_mol_phase_comp["Liq", ion]
            - outlet.flow_mol_phase_comp["Liq", ion]
        )
        assert value(amount) > 0
        assert value(amount) == pytest.approx(
            value(difference * reported["loading_time"])
        )
    assert set(reported["pump_power"]) == {"loading", "backwash"}
    assert all(value(term) > 0 for term in reported["pump_power"].values())
    assert value(reported["solution_volume"]["backwash"]) > 0


@pytest.mark.component
def test_ix_activity_reporting_keeps_dof_residuals_and_standalone_values(
    ix_model, record_property
):
    engine = pytest.importorskip("epcsaft")
    adapter = pytest.importorskip("epcsaft_pse")
    unit = ix_model.fs.ix
    names = {
        "H2O": "water",
        "Li_+": "lithium-cation",
        "Na_+": "sodium-cation",
        "Cl_-": "chloride-anion",
    }
    document = json.loads(shared_parameter_path().read_text())
    mixture = engine.Mixture(
        engine.Parameters.from_mapping(document, components=list(names.values()))
    )
    keys = (
        ("activity", "Li_+"),
        ("activity", "Na_+"),
        ("activity", "Cl_-"),
        ("water_activity", None),
        ("ln_activity_ratio", ("Li_+", "Na_+")),
    )
    if not hasattr(adapter, "adapt_ion_exchange"):
        # epcsaft-pse 0.2 provides water activity only.
        keys = (("water_activity", None),)
    outputs = dict.fromkeys(keys)
    before = {
        c: value(c.body) for c in unit.component_data_objects(Constraint, active=True)
    }
    assert degrees_of_freedom(unit) == 0
    block = attach_ion_exchange_activities(
        unit,
        model=mixture,
        species=names,
        counter_ion="Cl_-",
        outputs=outputs,
    )
    state = unit.process_flow.properties_in[0]
    assert state.epcsaft_activity is block
    assert block.config.solvent == "H2O"
    assert degrees_of_freedom(unit) == 0
    residual_delta = max(abs(value(c.body) - before[c]) for c in before)
    assert residual_delta == 0
    assert block.derivatives == "exact"
    for key, row in block.output_constraints.items():
        assert list(identify_variables(row.body, include_fixed=False)) == [
            block.outputs[key]
        ]
        assert abs(value(row.body)) < 1e-14

    standalone = ConcreteModel()
    standalone.temperature = Var(initialize=298.15, units=u.K)
    standalone.temperature.fix()
    standalone.pressure = Var(initialize=100_000, units=u.Pa)
    standalone.pressure.fix()
    # Independently specify 1 kg on the same water and ionic mole basis as the inlet.
    standalone.amount = Var(
        names,
        initialize={"H2O": 1 / 0.01801528}
        | {ion: IX_MOLALITY[e] for ion, e in IX_SPECIES.items() if ion != "H2O"},
        units=u.mol,
    )
    standalone.amount.fix()
    standalone.activity = adapter.EpcsaftBlock(
        model=mixture,
        mode="property",
        derivatives="exact",
        state={"temperature": standalone.temperature, "pressure": standalone.pressure},
        composition=standalone.amount,
        solvent="H2O",
        species=names,
        counter_ion="Cl_-",
        outputs=outputs,
    )
    standalone.activity.initialize()
    parity = max(
        abs(value(block.outputs[k]) - value(standalone.activity.outputs[k]))
        for k in keys
    )
    assert parity < 1e-12
    record_property("ix_original_rows", len(before))
    record_property("ix_dof_before_after", "0, 0")
    record_property("ix_max_original_residual_change", residual_delta)
    record_property("ix_max_standalone_activity_difference", parity)


@pytest.mark.unit
def test_optional_dependencies_blocked(record_property):
    path = Path(__file__).resolve()
    script = dedent("""
        import importlib.abc
        import sys

        class BlockEpcsaft(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, *args):
                if fullname.split(".")[0] in {"epcsaft", "epcsaft_pse"}:
                    raise ModuleNotFoundError(f"blocked {fullname}", name=fullname)

        sys.meta_path.insert(0, BlockEpcsaft())
        import pytest
        result = pytest.main(sys.argv[1:])
        from prommis.produced_water.extraction.adsorption_ix_bridge import attach_ion_exchange_activities
        try:
            attach_ion_exchange_activities(None, model=None, species={}, counter_ion="Cl", outputs={})
        except ModuleNotFoundError as error:
            assert error.name == "epcsaft_pse"
            assert "IX activity reporting requires epcsaft and epcsaft_pse" in str(error)
        else:
            raise AssertionError("Optional activity reporting unexpectedly succeeded")
        sys.exit(result)
    """)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "-q",
            "-o",
            "addopts=--import-mode=importlib",
            "-m",
            "unit",
            "-k",
            "not test_optional_dependencies_blocked",
            str(path),
            str(path.with_name("test_route_screening.py")),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record_property("blocked_subprocess_result", result.stdout.splitlines()[-1])
