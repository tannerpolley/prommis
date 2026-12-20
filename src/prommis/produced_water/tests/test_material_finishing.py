#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Material-boundary checks on independent hourly cake and liquor inventories."""

import subprocess
import sys
from dataclasses import replace

import pyomo.environ as pe
from pyomo.network import Port
from pyomo.util.calc_var_value import calculate_variable_from_constraint
from pyomo.util.check_units import assert_units_consistent

from idaes.core import FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom

import pytest

from prommis.produced_water import (
    CrudeCakeState,
    FinishingSettings,
    LiquorState,
    MaterialApplicabilityError,
    ReturnDestination,
    attach_finishing,
    connect_liquor_to_carbonation,
    qualify_liquor,
)
from prommis.produced_water.finishing.finishing import failed_checks, solve_model
from prommis.produced_water.process.design import case_assumptions
from prommis.produced_water.process.routes import split_return
from prommis.produced_water.process.waters import WATER_MOLAR_MASS_KG

V = pe.value
WATER = WATER_MOLAR_MASS_KG
LCE = 0.07389


@pytest.fixture
def engine():
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    if not pe.SolverFactory("ipopt").available():
        pytest.skip("requires IPOPT")


def _liquor(na=9000, *, raw_l_h=100_000):
    return LiquorState(
        9000 / WATER,
        {"Li": 6000, "Na": na, "H": 1000, "Cl": 7000 + na},
        9,
        298.15,
        101325,
        raw_l_h,
        "nominal synthetic chloride eluate",
        ("Ca", "Mg", "Sr", "C", "K"),
    )


def _model():
    model = pe.ConcreteModel()
    model.fs = FlowsheetBlock(dynamic=False)
    return model


def _cake():
    return CrudeCakeState(
        100, 100 * 0.105 / 0.895, {"Na": 0.25, "Cl": 0.20, "Li": 0.5}, {}, 1200
    )


@pytest.mark.unit
@pytest.mark.parametrize("block_engine", [True, False])
def test_missing_equilibrium_dependencies_fail_at_build(block_engine):
    if not block_engine:
        pytest.importorskip("epcsaft")
    script = """
import runpy
import sys

sys.modules["epcsaft_pse"] = None
if sys.argv[2] == "True":
    sys.modules["epcsaft"] = None

from prommis.produced_water import attach_finishing

fixtures = runpy.run_path(sys.argv[1])
for build in (
    lambda: fixtures["_attach"](fixtures["_liquor"](), 0.8),
    lambda: attach_finishing(cake=fixtures["_cake"]()),
):
    try:
        build()
    except ModuleNotFoundError as error:
        assert "lithium tutorial environment" in str(error) or "epcsaft-pse" in str(error)
    else:
        raise AssertionError("The model accepted an unavailable equilibrium backend")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, __file__, str(block_engine)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _attach(liquor, target, *, model=None, equipment=None, **kwargs):
    if model is None:
        model = _model()
    settings = (
        case_assumptions("base") | {"concentrate_li_mol_kg": target} | (equipment or {})
    )
    cake = connect_liquor_to_carbonation(model.fs, liquor, settings, **kwargs)
    return model, cake


@pytest.mark.component
@pytest.mark.parametrize(
    ("target", "expected_crystals"), [(0.8, 2361.381870453), (1.0, 2522.128941467)]
)
def test_nonsx_liquor_to_cake(engine, target, expected_crystals):
    liquor = _liquor()
    m = _model()
    elements = ("H2O", "Li", "Na", "C", "Cl")
    m.fs.receiver_flow = pe.Var(
        m.fs.time, elements, initialize=0, units=pe.units.mol / pe.units.L
    )
    m.fs.receiver = Port(initialize={"flow_mol_comp": m.fs.receiver_flow})
    receiver_l_h = 50_000
    destination = ReturnDestination(
        "qualified receiver", m.fs.receiver, elements, "mol/raw L", raw_l_h=receiver_l_h
    )
    m, cake = _attach(
        liquor, target, model=m, mother_return=destination, mother_return_fraction=0.25
    )
    assert degrees_of_freedom(m) == 0
    pe.assert_optimal_termination(pe.SolverFactory("ipopt").solve(m))
    fs, raw = m.fs, liquor.raw_l_h
    c = fs.carbonation
    assert fs.component("strip") is None
    kg_water = 6000 / target
    assert V(fs.cleanup.water["concentrate_water_kg"]) * raw == pytest.approx(kg_water)
    assert V(c.water_molar_mass_kg) == pytest.approx(0.0180153, rel=1e-12)
    carbon_water_kg = kg_water * V(c.water_molar_mass_kg) / WATER
    assert V(c.nacl_mol_kg) == pytest.approx(16000 / carbon_water_kg)
    assert V(fs.cleanup.naoh_mol) * raw == pytest.approx(1000)
    assert V(
        fs.cleanup.water["neutralization_reaction_water_kg"]
    ) * raw == pytest.approx(1000 * WATER)
    assert V(fs.cleanup.water["concentrator_vapor_kg"]) * raw == pytest.approx(
        9000 + 1000 * WATER - kg_water
    )
    crystals = V(cake.dry_lce_kg_h) / LCE
    assert crystals == pytest.approx(expected_crystals, rel=1e-8)
    soda = V(c.carbonate_mol) * raw
    gross = {e: V(n) for e, n in c.gross_mother_mol_h.items()}
    assert gross["Li"] + 2 * crystals == pytest.approx(6000)
    assert gross["Na"] == pytest.approx(10000 + 2 * soda)
    assert gross["C"] + crystals == pytest.approx(soda)
    assert gross["Cl"] == pytest.approx(16000)
    assert gross["H2O"] * WATER == pytest.approx(kg_water)
    assert gross["Na"] + gross["Li"] - gross["Cl"] == pytest.approx(2 * gross["C"])
    assert cake.solid_impurity_kg_h == {}
    assert cake.mother_mol_kg.get("K", 0) == 0
    assert V(cake.mother_mol_kg["Li"]) == pytest.approx(gross["Li"] / kg_water)
    draw = V(cake.entrained_water_kg_h) / kg_water
    for e in elements:
        assert V(c.cake_liquor_mol_h[e]) == pytest.approx(draw * gross[e])
        assert V(fs.receiver_flow[0, e]) * receiver_l_h == pytest.approx(
            0.25 * (1 - draw) * gross[e]
        )
        assert V(m.carbonation_discharge["purged"].components[e]) == pytest.approx(
            0.75 * (1 - draw) * gross[e]
        )
    assert_units_consistent(fs.carbonation_mother_link)


@pytest.mark.component
def test_carbonation_seed_and_post_solve_branch_check(engine):
    # pylint: disable-next=import-error
    from epcsaft_pse import SaturationBranchError

    from prommis.produced_water.process import strip_and_carbonation as carbonation

    m, _ = _attach(_liquor(), 0.8)
    carbon = m.fs.carbonation
    if carbonation.FLASH:
        cv = carbon.reactor.control_volume
        states = (cv.properties_in[0], cv.properties_out[0])
    else:
        states = (carbon.equilibrium[0],)
    basis = V(states[0].flow_mol_comp["H2O"] * carbon.water_molar_mass_kg)

    def set_lithium(molality):
        for state in states:
            flows = state.flow_mol_comp
            flows["Li"].set_value(molality * basis)
            flows["C"].set_value((0.5 + molality / 2) * basis)

    set_lithium(0.10)
    carbonation.seed_equilibrium(m.fs)
    for state in states:
        assert not state.precipitating
        assert V(state.flow_mol_phase_comp["Sol", "C"]) == 0
        assert not state.equilibrium.active
    carbonation.check_carbonation_solution(m.fs)

    set_lithium(0.8)
    with pytest.raises(SaturationBranchError, match="Re-initialize"):
        carbonation.check_carbonation_solution(m.fs)
    carbonation.seed_equilibrium(m.fs)
    assert all(state.precipitating for state in states)
    carbonation.check_carbonation_solution(m.fs)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("receiver_units", "raw_l_h"),
    [
        (pe.units.mol / pe.units.L, 50_000),
        (pe.units.dimensionless, 50_000 * pe.units.L / pe.units.hr),
        (pe.units.dimensionless, 50 * pe.units.m**3 / pe.units.hr),
        (pe.units.mol / pe.units.L, 50 * pe.units.m**3 / pe.units.hr),
    ],
)
def test_normalized_return_links_hourly_moles_to_receiver_units(
    receiver_units, raw_l_h
):
    m = _model()
    fs = m.fs
    fs.receiver_flow = pe.Var(fs.time, ("Li",), units=receiver_units)
    fs.receiver = Port(initialize={"flow_mol_comp": fs.receiver_flow})
    return_to = ReturnDestination(
        "50 m3/h receiver", fs.receiver, ("Li",), "mol/raw L", raw_l_h=raw_l_h
    )
    split_return(fs, "mother_liquor_link", {"Li": 5000}, return_to, 1)
    assert V(fs.receiver_flow[0, "Li"]) == pytest.approx(0.10)
    assert_units_consistent(m)


@pytest.mark.component
def test_domain_check_is_independent_of_lithium_target(engine):
    m, _ = _attach(_liquor(36000), 0.8)
    assert V(m.fs.carbonation.nacl_mol_kg) == pytest.approx(
        43000 / (7500 * V(m.fs.carbonation.water_molar_mass_kg) / WATER)
    )
    with pytest.raises(MaterialApplicabilityError) as caught:
        _attach(_liquor(36000), 1.0)
    assert caught.value.applicability.reasons == ("carbonation_nacl_outside_domain",)
    check = caught.value.applicability.checks[-1]
    assert check.value == pytest.approx(
        43000 / (6000 * V(m.fs.carbonation.water_molar_mass_kg) / WATER)
    )
    assert check.upper == 6.0
    with pytest.raises(MaterialApplicabilityError) as liquid:
        _attach(_liquor(36000), 0.8, equipment={"mvr_configuration": (1, 2)})
    refusal = liquid.value.applicability
    assert refusal.reasons == ("mvr_equipment_rating",)
    check = refusal.checks[-1]
    assert check.quantity == "mvr_liquid_feed" and 0 < check.value < check.lower == 1
    with pytest.raises(MaterialApplicabilityError) as limited:
        _attach(_liquor(36000), 0.8, equipment={"mvr_vapor_rating_kg_h": 1000})
    assert limited.value.applicability.reasons == ("mvr_equipment_rating",)
    assert limited.value.applicability.checks[-1].value == pytest.approx(
        1500 + 1000 * WATER
    )
    with pytest.raises(ValueError, match="positive return fraction"):
        _attach(_liquor(), 0.8, mother_return_fraction=0.25)
    incompatible = _model()
    incompatible.fs.receiver = Port()
    with pytest.raises(ValueError, match="cannot receive components"):
        _attach(
            _liquor(),
            0.8,
            model=incompatible,
            mother_return_fraction=0.25,
            mother_return=ReturnDestination(
                "chloride-only", incompatible.fs.receiver, ("Cl",)
            ),
        )


@pytest.mark.unit
def test_liquor_qualification_evidence():
    q = _liquor()
    settings = case_assumptions("base")
    assert qualify_liquor(q, settings).disposition == "inside_domain"
    unknown = replace(q, absent_species=("Mg", "Sr", "C", "K"))
    assert qualify_liquor(unknown, settings).missing_analytes == ("Ca",)
    incompatible = replace(q, species_mol_h=dict(q.species_mol_h) | {"K": 1})
    assert qualify_liquor(incompatible, settings).disposition == "outside_domain"
    assert (
        qualify_liquor(
            q, settings, evidence={"unquantified": ("organics",)}
        ).disposition
        == "data_limited"
    )


@pytest.mark.component
@pytest.mark.parametrize("with_impurities", [False, True])
def test_cake_finishes_without_sx(engine, with_impurities):
    # pylint: disable-next=import-error
    from epcsaft.examples.li_bicarbonate.model import CL, GAS, NA, B, C, K, W

    cake = _cake()
    if with_impurities:
        cake = replace(
            cake,
            entrained_water_kg_h=cake.entrained_water_kg_h * 1.2,
            mother_mol_kg=dict(cake.mother_mol_kg) | {"K": 0.01},
            solid_impurity_kg_h={"Ca": 0.012, "Mg": 0.008},
        )
    settings = FinishingSettings(
        hot_cake_moisture=0.15 if with_impurities else 0.105,
        co2_capture=0 if with_impurities else 0.95,
        wash_ratio=0.3 if with_impurities else 0.25,
        ix_slip=0.02 if with_impurities else 0.01,
        displacement=0.8 if with_impurities else 0.9,
        bleed_fraction=0.2 if with_impurities else 0.16,
    )
    m = _model() if with_impurities else pe.ConcreteModel()
    destination = None
    fraction = 0.25 if with_impurities else 0
    if with_impurities:
        elements = ("H2O", "Li", "Na", "Cl", "K", "C")
        m.fs.receiver_flow = pe.Var(
            m.fs.time, elements, initialize=0, units=pe.units.mol / pe.units.hr
        )
        m.fs.receiver = Port(initialize={"flow_mol_comp": m.fs.receiver_flow})
        destination = ReturnDestination("hot liquor receiver", m.fs.receiver, elements)
    attach_finishing(
        m,
        cake=cake,
        settings=settings,
        bleed_return=destination,
        bleed_return_fraction=fraction,
        objective_inputs={
            "operating_hours": 4250,
            "discount_rate": 0,
            "finishing_operators": 2,
            "energy_factor": 2,
            "unit_prices": {"Resin": 9000, "GAC": 3},
        },
    )
    assert degrees_of_freedom(m) == 0
    with pytest.raises(ValueError, match="limited-memory"):
        solve_model(m, solver_options={"hessian_approximation": "exact"})
    fs = m.fs
    assert fs.component("strip") is None
    report = m.report_solution
    logs = []

    def record_report(log):
        logs.append(log)
        return report(log)

    m.report_solution = record_report
    row, costs, diagnostics = solve_model(m, solver_options={"max_iter": 250})
    plant = fs.finishing_costing
    ix = fs.ix_polishing
    assert V(plant.capacity_factor) == pytest.approx(4250 / 8766)
    assert V(plant.fixed_charge_factor) == 0.05
    assert V(plant.operators_per_shift["operator"]) == 2
    assert V(plant.purchases["Compression"][1]) == pytest.approx(0.1702)
    assert V(plant.purchases["Resin replacement"][1]) == 9000
    assert V(plant.purchases["GAC replacement"][1]) == 3
    assert V(
        pe.units.convert(plant.additional_chemicals_cost, pe.units.USD_2023)
    ) == pytest.approx(2 * V(ix.bed_m3) * 9000 + 500 * V(ix.carbon_m3) * 3)
    assert row["finished_t_y"] == pytest.approx(4250 * row["dry_product_kg_h"] / 1000)
    assert row["total_usd_t"] == pytest.approx(
        row["gate_usd_t"] * row["feed_t_y"] / row["finished_t_y"] + sum(costs.values()),
        rel=0,
        abs=1e-6,
    )
    assert not failed_checks(row, diagnostics)
    wash, ix, dryer = fs.hot_wash, fs.ix_polishing, fs.product_handling
    water = cake.entrained_water_kg_h
    displacement = settings.displacement
    wash_water = cake.dry_lce_kg_h * settings.wash_ratio
    dissolution = wash_water * 0.00783
    retained = water * (1 - displacement)
    assert V(wash.wash_water_kg_h[0]) == pytest.approx(wash_water)
    assert V(wash.reject_water_kg_h[0]) == pytest.approx(
        wash_water + water * displacement
    )
    assert row["wash_crystal_dissolution_kg_h"] == pytest.approx(dissolution)
    assert row["wash_displaced_lce_kg_h"] == pytest.approx(
        water * displacement * 0.5 * LCE / 2
    )
    assert V(wash.washed_lce_kg_h[0]) == pytest.approx(
        100 - dissolution + retained * 0.5 * LCE / 2
    )
    assert V(wash.impurity_kg_h[0, "Na"]) == pytest.approx(retained * 0.25 * 0.02299)
    assert V(ix.sodium_release_kg_h[0]) == pytest.approx(
        2
        * (1 - settings.ix_slip)
        * sum(
            n / molar_mass
            for e, molar_mass in (("Ca", 40.078), ("Mg", 24.305))
            if (n := cake.solid_impurity_kg_h.get(e, 0))
        )
        * 22.99,
        abs=1e-10,
    )
    for e in ("Ca", "Mg"):
        assert V(dryer.impurity_kg_h[0, e]) == pytest.approx(
            cake.solid_impurity_kg_h.get(e, 0) * settings.ix_slip, abs=1e-10
        )
    if with_impurities:
        for e, gross in fs.decarbonation.bleed_mol_h.items():
            assert V(fs.receiver_flow[0, e]) == pytest.approx(fraction * V(gross))
            assert diagnostics["finishing_bleed_mol_h"]["purged"][e] == pytest.approx(
                (1 - fraction) * V(gross)
            )
        assert row["K_ppm"] > 0
        assert row["co2_return_kg_h"] == pytest.approx(0, abs=1e-10)
        hot = fs.decarbonation
        hot_liquid = hot.liquid_mol_comp
        phase_carbon_mol = sum(V(hot_liquid[e]) for e in (B, C, GAS))
        bleed_ratio = V(hot.bleed_volume_m3_h / hot.liquid_volume_m3)
        gross_carbon = phase_carbon_mol * bleed_ratio
        streams = diagnostics["finishing_bleed_mol_h"]
        assert V(hot.bleed_excess_co2_mol_h) > 0
        assert V(fs.receiver_flow[0, "C"]) == pytest.approx(0.25 * gross_carbon)
        assert streams["purged"]["C"] == pytest.approx(0.75 * gross_carbon)
        assert streams["returned"]["C"] + streams["purged"]["C"] == pytest.approx(
            gross_carbon
        )
        assert row["effluent_costing_basis"] == "purged_bleed"
        accounting = fs.finishing_costing
        effluent = accounting.component("Aqueous effluent")
        effluent_at_25pct = V(effluent[0])
        fs.finishing_bleed_link.fraction.set_value(0)
        assert V(effluent[0]) - effluent_at_25pct == pytest.approx(
            0.25 * V(hot.bleed_volume_m3_h)
        )
        account = (0, "Aqueous effluent")
        charge = accounting.variable_operating_costs[account]
        equation = accounting.variable_cost_eq[account]
        calculate_variable_from_constraint(charge, equation)
        _, no_return_costs, _ = report(logs[0])
        fs.finishing_bleed_link.fraction.set_value(0.25)
        calculate_variable_from_constraint(charge, equation)
        assert no_return_costs["Aqueous effluent"] - costs[
            "Aqueous effluent"
        ] == pytest.approx(
            2 * 0.25 * V(hot.bleed_volume_m3_h) * 1000 / row["dry_product_kg_h"]
        )
    else:
        assert all(row[f"{e}_ppm"] == 0 for e in ("K", "Ca", "Mg"))
    evap = (
        V(dryer.crystal_kg_h[0])
        * settings.hot_cake_moisture
        / (1 - settings.hot_cake_moisture)
    )
    assert row["dryer_water_evaporated_kg_h"] == pytest.approx(evap)
    assert row["dryer_costing_water_kg_h"] == pytest.approx(evap)
    assert diagnostics["dryer_costing_basis"] == "entrained_water"
    assert V(fs.finishing_costing.dryer_duty_MJ_h) == pytest.approx(
        evap * (317.5 / 136.1) * 2.2565407482377573
    )
    hot = fs.decarbonation
    batches = 1000 * V(fs.bicarbonation.circulation)
    hot_volume = batches * V(hot.liquid_volume_m3)
    liquid_water = batches * V(hot.liquid_mol_comp[W])
    cake_fraction = evap / (liquid_water * V(fs.finishing_water_molar_mass_kg))
    leftover = 1 - cake_fraction
    assert V(dryer.entrained_liquor_m3_h[0]) == pytest.approx(
        cake_fraction * hot_volume
    )
    assert row["hot_recycle_m3_h"] == pytest.approx(
        (1 - settings.bleed_fraction) * leftover * hot_volume
    )
    assert V(hot.bleed_mol_h["H2O"]) == pytest.approx(
        settings.bleed_fraction * leftover * liquid_water
    )
    for element, ion, molar_mass in (
        ("Na", NA, 0.02299),
        ("K", K, 0.039098),
        ("Cl", CL, 0.035453),
    ):
        total = (
            batches * V(hot.liquid_mol_comp[ion]) if ion in hot.liquid_mol_comp else 0
        )
        deposited = V(dryer.impurity_kg_h[0, element]) / molar_mass
        assert deposited == pytest.approx(total * cake_fraction)
        recycle_mol_h = total / hot_volume * row["hot_recycle_m3_h"]
        assert deposited + recycle_mol_h + V(hot.bleed_mol_h[element]) == pytest.approx(
            total
        )
    assert abs(row["whole_cake_li_closure_kg_h"]) < 1e-6
    assay = diagnostics["grade_mg_kg_lce"]["Na"]
    assert row["grade_compliant"] is True
    dryer.max_Na_mg_kg.set_value(assay / 2)
    assert V(dryer.grade_constraint[0, "Na"].body) > V(
        dryer.grade_constraint[0, "Na"].upper
    )
    assert V(dryer.grade_margin_mg_kg_lce["Na"]) == pytest.approx(-assay / 2)
    assert report(logs[0])[0]["grade_compliant"] is False
    dryer.max_Na_mg_kg.set_value(settings.max_Na_mg_kg)
    assert report(logs[0])[0]["grade_compliant"] is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("na", "reason"),
    [(0, "zero_finishing_sodium_feed"), (1e-12, "sodium_lower_bound_conflict")],
)
def test_sodium_floor_is_checked_before_building_flash(na, reason):
    cake = replace(
        _cake(),
        dry_lce_kg_h=1000,
        entrained_water_kg_h=1000 * 0.105 / 0.895,
        mother_mol_kg={"Na": na},
    )

    def no_flash(*args):
        pytest.fail("Rejected cake reached the flash builder")

    with pytest.raises(MaterialApplicabilityError) as caught:
        attach_finishing(cake=cake, flash_builder=no_flash)
    applicability = caught.value.applicability
    assert applicability.disposition == "outside_domain"
    assert applicability.reasons == (reason,)
    assert applicability.details["retained_post_wash_Na_mol_h"] == pytest.approx(
        0.1 * na * cake.entrained_water_kg_h
    )


@pytest.mark.component
def test_full_displacement_removes_flash_k_and_cl(engine):
    cake = replace(
        _cake(),
        mother_mol_kg={"K": 0.01, "Cl": 0.2},
        solid_impurity_kg_h={"Ca": 0.012, "Mg": 0.008},
    )
    m = attach_finishing(cake=cake, settings=FinishingSettings(displacement=1))
    row, _, diag = solve_model(m)
    assert not failed_checks(row, diag)
    assert set(m.fs.bicarbonation.feed_mol_comp).isdisjoint(
        {"potassium-cation", "chloride-anion"}
    )
    assert row["K_ppm"] == row["Cl_ppm"] == 0
    wash = m.fs.hot_wash
    assert all(wash.impurity_eq[0, e].active for e in ("K", "Cl"))
    wash.displacement.set_value(0.9)
    with pytest.raises(ValueError, match=r"K, Cl.*Rebuild"):
        solve_model(m)


@pytest.mark.unit
@pytest.mark.parametrize(
    "missing", ["recovered_acid_water", "H", "Ca", "water", "volume"]
)
def test_incomplete_liquor_stops_before_cleanup(missing):
    liquor = _liquor()
    if missing == "H":
        liquor = replace(
            liquor,
            species_mol_h={e: n for e, n in liquor.species_mol_h.items() if e != "H"},
        )
    elif missing == "Ca":
        liquor = replace(liquor, absent_species=("Mg", "Sr", "C", "K"))
    elif missing in ("water", "volume"):
        liquor = replace(
            liquor, **{"water_mol_h" if missing == "water" else "volume_m3_h": None}
        )
    else:
        liquor = replace(liquor, unquantified=(missing,))
    model = _model()
    with pytest.raises(MaterialApplicabilityError) as caught:
        _attach(liquor, 0.8, model=model)
    assessment = caught.value.applicability
    assert assessment.disposition == "data_limited"
    assert assessment.missing_analytes == (missing,)
    assert assessment.partial_result is liquor
    assert model.fs.component("cleanup") is None


@pytest.mark.unit
def test_free_acid_on_raw_litre_basis():
    liquor = _liquor()
    for delta, expected in ((0.9e-5, "inside_domain"), (1.1e-5, "outside_domain")):
        changed = replace(
            liquor, species_mol_h=liquor.species_mol_h | {"H": 1000 + delta}
        )
        assert qualify_liquor(changed, case_assumptions("base")).disposition == expected


@pytest.mark.component
def test_carbonation_salt_boundary_and_recycle(engine):
    from math import nextafter

    from prommis.produced_water.process import carbonation, strip_and_carbonation

    for salt in (nextafter(6.0, 0.0), 6.0):
        assert carbonation.check_salt_domain(salt, None, "concentrate").inside
    with pytest.raises(MaterialApplicabilityError) as caught:
        carbonation.check_salt_domain(6.01, None, "concentrate")
    assessment = caught.value.applicability
    assert assessment.disposition == "outside_domain"
    assert assessment.actual == 6.01
    assert assessment.limit == (0, 6.0)

    model, _ = _attach(_liquor(), 0.8, equipment={"mother_recycle": 0.5})
    carbon = model.fs.carbonation
    for block, basis in (
        (model.fs.concentration.concentrate_state, "evaporator concentrate"),
        (carbon.mixer.mixed_state, "reactor mixed inlet"),
        (carbon.splitter.mixed_state, "mother liquor"),
        (carbon.splitter.purge_state, "mother liquor purge"),
        (carbon.splitter.recycle_state, "mother liquor recycle"),
        (carbon.mixer.recycle_state, "reactor recycle inlet"),
    ):
        flows = block[0].flow_mol_comp
        initial = V(flows["Cl"])
        flows["Cl"].set_value(6.01 * V(flows["H2O"] * carbon.water_molar_mass_kg))
        with pytest.raises(MaterialApplicabilityError) as caught:
            strip_and_carbonation.check_carbonation_solution(model.fs)
        assert caught.value.applicability.basis == basis
        flows["Cl"].set_value(initial)


@pytest.mark.unit
@pytest.mark.parametrize(
    "key, value",
    [("fit", "unqualified.json"), ("temperature_k", 298.15), ("pressure_pa", 2e5)],
)
def test_unqualified_carbonation_case_precedes_thermodynamics(key, value):
    with pytest.raises(MaterialApplicabilityError) as caught:
        _attach(_liquor(), 0.8, equipment={"carbonation_" + key: value})
    assert caught.value.applicability.actual == value
    assert caught.value.applicability.disposition == "outside_domain"


@pytest.mark.unit
@pytest.mark.parametrize("offset", [0.00799, 0.85001, float("nan")])
def test_hot_offset_bounds(offset):
    with pytest.raises(ValueError, match="hot_excess_bar"):
        attach_finishing(
            cake=_cake(),
            settings=FinishingSettings(hot_excess_bar=offset),
            saturation_model="eos",
        )


@pytest.mark.unit
def test_cyipopt_is_optional(monkeypatch):
    from prommis.produced_water import native_flowsheet
    from prommis.produced_water.process.routes import MissingDependency

    monkeypatch.setitem(sys.modules, "cyipopt", None)
    with pytest.raises(MissingDependency, match="cyipopt"):
        native_flowsheet.build(solver="cyipopt")
    with pytest.raises(MissingDependency, match="cyipopt"):
        solve_model(None, solver="cyipopt")


@pytest.mark.component
def test_measured_cake_eos_limited_memory(engine):
    pytest.importorskip("cyipopt")
    model = attach_finishing(cake=_cake(), saturation_model="eos")
    row, _, diag = solve_model(model, solver="cyipopt")
    assert not failed_checks(row, diag)
    assert diag["hessian_evaluations"] == 0
    assert row["hot_total_bar"] == pytest.approx(0.89948809235, abs=1e-10)


@pytest.mark.component
def test_eos_pressure_derivatives_and_mixed_orders(engine):
    pytest.importorskip("cyipopt")
    # pylint: disable=import-error
    from pyomo.core.expr.numeric_expr import ExternalFunctionExpression
    from pyomo.core.expr.visitor import identify_components

    from epcsaft.examples.li_bicarbonate.model import W
    from epcsaft.idaes import pure_saturation_pressure
    from epcsaft.idaes._saturation import saturation_parameters

    model = attach_finishing(cake=_cake(), derivatives="exact", saturation_model="eos")
    hot = model.fs.decarbonation
    params = model.fs.decarbonation_properties
    water, _ = saturation_parameters(params.config.model, W)
    (call,) = identify_components(hot.pressure_eq.body, {ExternalFunctionExpression})
    for temperature in (353.15, 363.15, 368.15):
        ref = pure_saturation_pressure(water, temperature, 2)
        pressure, gradient, hessian = hot.water_psat.evaluate_fgh(
            [temperature, *call.args[1:]]
        )
        assert pressure == pytest.approx(ref.pressure_pa, rel=1e-10)
        assert gradient[0] == pytest.approx(ref.first_derivative, rel=1e-10)
        assert hessian[0] == pytest.approx(ref.second_derivative, rel=1e-10)
    params.config.derivatives = "first_order"
    with pytest.raises(ValueError, match="Mixed derivative orders"):
        solve_model(model, solver="cyipopt")
