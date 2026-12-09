#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""D2EHDTPA/BuPhen extraction and carbonate finishing on one steady-state flowsheet."""

import csv
import math
from typing import Literal

import pyomo.environ as pe

from idaes.models.unit_models.flash import FlashData

import numpy as np

from prommis.produced_water.finishing.finishing import (
    LATENT,
    build_model,
    solve_model,
    water_saturation_bar,
)
from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process import design as candidate
from prommis.produced_water.process import strip_and_carbonation as mother_liquor_return
from prommis.produced_water.process import waters as brines
from prommis.produced_water.process.costing import attach_levelized as attach

HERE = REPO_ROOT / "mars_hill"


def build_upstream(model, *, feed, recovery, square, objective_inputs):
    """Attach the common crude carbonate plant to the selected recovery route."""
    from idaes.core import FlowsheetBlock

    raw = feed.to_raw_feed() if isinstance(feed, brines.BrineFeed) else feed
    raw_l_h = recovery.liquor.raw_l_h
    if not hasattr(model, "fs"):
        model.fs = FlowsheetBlock(dynamic=False)
    from prommis.produced_water.process import whole_process

    fs = model.fs
    assumptions = candidate.case_assumptions(recovery.process_case)
    whole_process.connect_cleanup(fs, recovery, assumptions)
    if recovery.initialize is not None:
        recovery.initialize()
    obj = (
        {"concentration_equipment": {"kind": "mvr"}, "topo": "advertised"}
        | dict(recovery.reference_equipment)
        | objective_inputs
    )
    obj["unit_prices"] = obj.get("unit_prices", {}) | dict(recovery.unit_prices)
    job = {"site": recovery.applicability.feed, "objective": obj}
    model.unified_candidate = job
    attach(model, obj | assumptions)
    if recovery.initialize_costing is not None:
        recovery.initialize_costing()
    for objective in model.component_data_objects(pe.Objective, active=True):
        objective.deactivate()
    pe.TransformationFactory("contrib.constraints_to_var_bounds").apply_to(
        fs.plant_costing
    )
    fs.crude_mol_h = pe.Expression(expr=fs.carbonation.product_mol * raw_l_h)
    fs.crude_kg_h = pe.Expression(expr=model.plant_inputs["dry_kg_h"])
    fs.raw_to_crude = pe.Expression(
        expr=2 * fs.carbonation.product_mol / raw["mol"]["Li"]
    )
    model._upstream_context = {
        "raw": raw,
        "job": job,
        "square": square,
        "replay": recovery.carbonation_start is not None,
    }
    model.route_applicability = recovery.applicability
    model.brine_window = recovery.applicability.details
    return model, dict(recovery.controls)


def add_finishing_package(
    model,
    *,
    bleed_return: Literal["none", "extraction", "carbonation"] = "none",
    bleed_return_fraction: float = 0.0,
    square=None,
    flash_builder=None,
    crude_cake_mother_mol_kg=None,
    crude_cake_hardness_kg_kg=None,
):
    """Attach the modular, extraction-agnostic battery-grade Li2CO3 finishing package onto ``model``.

    Connects cake wash, cold CO2 bicarbonation, IX polishing, hot thermal decarbonation with
    economizer, and drying/milling to the crude Li2CO3 stream produced upstream.
    """
    if bleed_return not in ("none", "extraction", "carbonation"):
        raise ValueError(f"Unknown finishing bleed destination: {bleed_return!r}")
    if not 0 <= bleed_return_fraction <= 1:
        raise ValueError("Finishing bleed return fraction must lie in [0, 1]")
    if bleed_return == "none" and bleed_return_fraction:
        raise ValueError(
            "A positive finishing bleed return fraction requires a destination"
        )
    ctx = getattr(model, "_upstream_context", None)
    if ctx is None:
        raise ValueError("Build the upstream flowsheet before attaching finishing")
    use_square = ctx["square"] if square is None else square
    fs = model.fs
    production = (
        fs.plant_production
        * fs.plant_costing.capacity_factor
        / (1000 * pe.units.kg / pe.units.a)
    )
    fs.finishing_feed_t_y = pe.Var(
        initialize=pe.value(production), domain=pe.PositiveReals
    )
    fs.crude_to_finishing = pe.Constraint(expr=fs.finishing_feed_t_y == production)
    raw = ctx["raw"]["mol"]
    mother_assay = crude_cake_mother_mol_kg or {}
    if mother_assay.keys() - {"K", "Cl"} or any(
        not math.isfinite(v) or v < 0 for v in mother_assay.values()
    ):
        raise ValueError("Crude-cake mother liquor accepts finite nonnegative K and Cl")
    potassium = mother_assay.get("K", 0.01 if raw.get("K", 0) > 0 else 0.0)
    mother = {
        "Na": fs.carbonation.mother["Na"] / fs.carbonation.water_kg,
        "K": potassium,
        "Cl": mother_assay.get("Cl", fs.carbonation.nacl_mol_kg + potassium),
    }
    hardness = {e: 0.0 for e in ("Ca", "Mg") if raw.get(e, 0) == 0} | (
        crude_cake_hardness_kg_kg or {}
    )
    finish_inputs = dict(
        hardness_kg_kg=hardness,
        unit_prices=ctx["job"]["objective"].get("unit_prices"),
        flash_builder=flash_builder,
    )
    if use_square or not ctx["replay"]:
        settings = dict(zip(FINISH, SQUARE_FINISH, strict=True))
    else:
        with (HERE / "results/five_water_battery_grade.csv").open() as stream:
            baseline = next(
                row
                for row in csv.DictReader(stream)
                if row["water"] == "MarsHill" and row["route"] == "D2"
            )
        baseline["hot_excess_bar"] = float(
            baseline["hot_total_bar"]
        ) - water_saturation_bar(float(baseline["hot_C"]))
        settings = {k: float(baseline[k]) for k in FINISH}
    fs.finishing_gate_usd_t = pe.Expression(
        expr=fs.plant_costing.cost_of_production
        * (1000 * pe.units.kg / pe.units.USD_2023)
    )
    build_model(
        fs.finishing_feed_t_y,
        fs.finishing_gate_usd_t,
        mother,
        model=model,
        derivatives="exact",
        **finish_inputs,
    )
    pe.TransformationFactory("contrib.constraints_to_var_bounds").apply_to(
        fs.finishing_costing
    )
    controls = dict(model.recovery.controls)
    finish_controls = finishing_controls(fs)
    if duplicates := controls.keys() & finish_controls.keys():
        raise ValueError(f"Duplicate operating controls: {sorted(duplicates)}")
    controls.update(finish_controls)
    for key in FINISH:
        controls[key].fix(settings[key])
    raw_l_h = ctx["job"]["objective"]["capacity_m3_h"] * 1000
    report_finishing = model.report_solution

    def report(log):
        row, costs, diagnostics = report_finishing(log)
        diagnostics["finishing_loop_mol_per_raw_l"] = {
            e: n / raw_l_h for e, n in diagnostics["finishing_loop_mol_h"].items()
        }
        diagnostics["finishing_loop_mass_g_per_raw_l"] = (
            diagnostics["finishing_loop_mass_g_h"] / raw_l_h
        )
        return row, costs, diagnostics

    model.report_solution = report
    if bleed_return == "extraction" and fs.component("feed_mixer") is None:
        raise ValueError("The recovery route has no compatible finishing bleed inlet")
    if bleed_return != "none":
        _connect_finishing_return(model, bleed_return, bleed_return_fraction)

    def initialize_finishing():
        """Seed the connected train from its fixed-control stand-alone solution."""
        # With no cake hardness or potassium, seed the native flashes at their
        # specified conditions before initializing the circulation.
        native_without_potassium = (
            isinstance(fs.bicarbonation, FlashData) and pe.value(mother["K"]) == 0
        )
        flash_start = (
            {
                key: pe.value(controls[key])
                for key in ("cold_C", "cold_total_bar", "hot_C", "hot_excess_bar")
            }
            if native_without_potassium
            and all(hardness.get(e) == 0 for e in ("Ca", "Mg"))
            else None
        )
        finish_seed = build_model(
            pe.value(production),
            pe.value(fs.finishing_gate_usd_t),
            {k: pe.value(v) for k, v in mother.items()},
            flash_start=flash_start,
            **finish_inputs,
        )
        for key, var in finishing_controls(finish_seed.fs).items():
            var.fix(pe.value(controls[key]))
        solve_model(finish_seed)
        for v in finish_seed.component_data_objects(pe.Var):
            target = model.find_component(v.name)
            if target is not None and not target.fixed and v.value is not None:
                target.set_value(v.value, skip_validation=True)
        # Prepare the equation-of-state records at the copied flash states.
        for flash in (fs.bicarbonation, fs.decarbonation):
            flash.seed_properties()

    model.initialize_finishing = initialize_finishing
    return model, controls


def build_unified(
    model=None,
    *,
    brine=None,
    site="MarsHill",
    solvent=None,
    stages=None,
    square=False,
    square_solver=None,
    objective_inputs=None,
    bleed_return: Literal["none", "extraction", "carbonation"] = "none",
    bleed_return_fraction: float = 0.0,
    physical_water=False,
    crude_cake_mother_mol_kg=None,
    crude_cake_hardness_kg_kg=None,
):
    """Build the coupled upstream and finishing plant onto ``model`` (creating one if omitted)."""
    from prommis.produced_water.produced_water_flowsheet import (
        build_upstream as upstream,
    )

    model = upstream(
        model,
        brine=brine,
        site=site,
        solvent=solvent,
        stages=stages,
        square_start=square,
        square_solver=square_solver,
        objective_inputs=objective_inputs,
        capacity_m3_h=(objective_inputs or {}).get("capacity_m3_h", 1000),
        physical_water=physical_water,
    )
    return add_finishing_package(
        model,
        bleed_return=bleed_return,
        bleed_return_fraction=bleed_return_fraction,
        square=square,
        crude_cake_mother_mol_kg=crude_cake_mother_mol_kg,
        crude_cake_hardness_kg_kg=crude_cake_hardness_kg_kg,
    )


# A conservative bleed keeps the fixed finishing specification attainable as cake assay changes.
FINISH = (
    "cold_C",
    "hot_C",
    "cold_total_bar",
    "hot_excess_bar",
    "bleed_fraction",
    "sensible_recovery",
)
SQUARE_FINISH = (25.0, 90.0, 2.0, 0.20, 0.16, 0.85)


def finishing_controls(fs):
    return dict(
        cold_C=fs.bicarbonation.tc,
        hot_C=fs.decarbonation.th,
        cold_total_bar=fs.bicarbonation.pc,
        hot_excess_bar=fs.decarbonation.excess,
        bleed_fraction=fs.decarbonation.bleed,
        sensible_recovery=fs.economizer.hx,
    )


def _connect_finishing_return(m, route, fraction):
    fs = m.fs
    fs.finishing_return = b = pe.Block()
    b.fraction = pe.Param(mutable=True, within=pe.UnitInterval, initialize=fraction)
    hot = fs.economizer.hot_feed
    split = fs.decarbonation.bleed
    q = 1000 * m.unified_candidate["objective"]["capacity_m3_h"]
    b.volume = pe.Expression(expr=b.fraction * hot.liquid_m3_h * split / (1 - split))
    liters = b.volume * 1000 / q
    counts = {
        e: liters * hot.vars[e.lower() + "_mol_l"] for e in ("Li", "Na", "Cl", "K")
    }
    # KCl is a passive salt on the upstream Li/Na/Cl basis.
    counts["Cl"] -= counts["K"]
    counts["C"] = (counts["Li"] + counts["Na"] - counts["Cl"]) / 2
    counts["H2O"] = liters * hot.water_equiv_mol_l
    b.stream = pe.Expression(counts, initialize=counts)
    b.degassed_co2 = pe.Expression(expr=liters * hot.excess_co2_mol_l)
    mother_liquor_return.return_bleed(fs, b, b.stream, route)
    # Cool the returned hot bleed to the upstream 25 C utility basis.
    b.cool_MJ_h = pe.Expression(expr=b.volume * 4.18 * (fs.decarbonation.th - 25))
    dry_kg_h = fs.decarbonation.cake.lce_kg_h
    # USD/GJ times MJ/h per kg/h equals USD/t.
    b.cool_cost = pe.Expression(expr=0.35 * b.cool_MJ_h / dry_kg_h)
    m.obj.set_value(m.obj.expr + b.cool_cost / 1000)
    report_finishing = m.report_solution

    def report(log):
        row, costs, diag = report_finishing(log)
        cooling = pe.value(b.cool_cost)
        costs["Finishing bleed return cooling"] = cooling
        row["train_usd_t"] += cooling
        row["total_usd_t"] += cooling
        if fs.component("mother_liquor_return") is not None:
            diag["finishing_return"] = _finishing_return_diagnostics(
                m, route, row, diag
            )
        return row, costs, diag

    m.report_solution = report


def _raffinate_tracer_fraction(fs, element, complex_id, entrained):
    """First pass of tagged aqueous feed, with isotopic mixing at each equilibrium contact."""
    from prommis.produced_water.thermodynamics.d2ehdtpa_buphen_species import ION

    aq = ION[element][0]
    aqueous = np.array([pe.value(fs.stage[k].outlet[aq]) for k in fs.stages])
    organic = np.array([pe.value(fs.stage[k].outlet[complex_id]) for k in fs.stages])
    into_previous = organic[1:].copy()
    into_previous[-1] -= pe.value(entrained[complex_id])
    balance = (
        np.diag(aqueous + organic)
        - np.diag(aqueous[:-1], -1)
        - np.diag(into_previous, 1)
    )
    feed = np.zeros(len(aqueous))
    feed[0] = 1
    tag = np.linalg.solve(balance, feed)
    exits = [
        aqueous[-1] * tag[-1],
        organic[0] * tag[0],
        (organic[-1] - into_previous[-1]) * tag[-1],
    ]
    assert np.isclose(sum(exits), 1) and min(exits) >= 0
    return exits[0]


def external_heat_terms(m, row):
    fs = m.fs
    hx = fs.economizer
    # Net utility heat across both plants. Condenser latent duty cancels hot-flash steam.
    upstream_heat = pe.value(m.plant_inputs["purchases"]["purchased_heat"][0])
    f = fs.finishing_costing
    supplied = (
        upstream_heat
        + row["steam_t_h"] * 1000 * LATENT
        - 1000 * pe.value(f.component("Cooling water service")[0])
    )
    primary = (
        pe.value(fs.plant_carbonation_heater.size)
        + pe.value(fs.crude_kg_h) * (1 / 0.895 - 1 / 0.995) * (317.5 / 136.1) * LATENT
    )
    delta_t = row["hot_C"] - row["cold_C"]
    net_sensible = (
        (row["circulation_m3_h"] - pe.value(hx.hot_feed.liquid_m3_h)) * 4.18 * delta_t
    )
    decomposition = (
        row["co2_return_kg_h"] / pe.value(fs.decarbonation.co2_capture) / 44.01 * 50
    )
    dry_heat = row["dry_product_kg_h"] * (0.105 / 0.895) * (317.5 / 136.1) * LATENT
    wash_heat = pe.value(fs.crude_kg_h) * 0.25 * 0.00418 * (70 - 25)
    return supplied, sum((primary, net_sensible, decomposition, dry_heat, wash_heat))


def _finishing_return_diagnostics(m, route, row, diag):
    from prommis.produced_water.thermodynamics.d2ehdtpa_buphen_reactions import (
        COMPLEX,
        ION,
    )

    fs, b = m.fs, m.fs.finishing_return
    c, loop = fs.carbonation, fs.mother_liquor_return
    q = m.unified_candidate["objective"]["capacity_m3_h"] * 1000
    finishing = diag["finishing_loop_mol_per_raw_l"]
    ret = {e: pe.value(n) for e, n in b.stream.items()}
    purge = c.splitter.purge_state[0].flow_mol_comp
    # Fresh boundary is captured before the D2 reporter synchronizes inlet states.
    aq = m.case.physical_feed["model_feed"]
    raff = fs.stage[len(fs.stages)].outlet
    recycle = fs.organic_recycle
    entrained = {
        key: n / q
        for key, n in m.recovery.side_streams[
            "raffinate_entrained_organic"
        ].components.items()
    }
    r = {}
    carry = fs.cleanup.solute_loss_fraction
    for e, complex_id in (("Li", COMPLEX["Li"]), ("Na", "naa")):
        cleanup = fs.strip.metals[e] + (
            fs.cleanup.naoh_mol + 2 * fs.cleanup.na2co3_mol if e == "Na" else 0
        )
        supply = aq[e] + (
            recycle.regeneration_naoh
            + fs.cleanup.naoh_mol
            + 2 * (fs.cleanup.na2co3_mol + c.carbonate_mol)
            if e == "Na"
            else 0
        )
        losses = (
            raff[ION[e][0]]
            + entrained[complex_id]
            + recycle.strip_loss[complex_id]
            + carry * cleanup
            + (1 - loop.fraction) * purge[e]
        )
        product = 2 * c.product_mol if e == "Li" else 0
        # Upstream uses inputs minus outputs. Finishing reports outputs minus inputs.
        r[e] = pe.value(supply + ret[e] - losses - product) - finishing[e]
    acid = 2 * (loop.returned["C"] + (ret["C"] if route == "extraction" else 0))
    r["Cl"] = pe.value(
        aq["Cl"]
        + fs.strip.acid_mol
        + acid
        + ret["Cl"]
        - raff["chloride-anion"]
        - fs.strip.acid_mol * carry
        - (1 - loop.fraction) * purge["Cl"]
    )
    r["Cl"] -= finishing["Cl"]
    water = fs.cleanup.water
    fresh_carbon = water["concentrate_water_kg"]
    mw = brines.WATER_MOLAR_MASS_KG
    w_carbon = pe.value(
        fresh_carbon
        + (ret["H2O"] * mw if route == "carbonation" else 0)
        - purge["H2O"] * mw
    )
    w_mix = pe.value(
        (fs.boundary["water"] - aq["water"] - loop.conditioning_load["H2O"]) * mw
    )
    w_clean = pe.value(
        water["combined_filtrate_water_kg"]
        + water["concentrator_trim_water_kg"]
        - water["concentrator_vapor_kg"]
        - fresh_carbon
    )
    supplied, uses = external_heat_terms(m, row)
    return_cooling = pe.value(b.cool_MJ_h)
    supplied -= return_cooling
    uses -= return_cooling
    prep = fs.strip.preparation
    conditioning_carrier = loop.conditioning_load["HCl31_kg"] * (
        1 - mother_liquor_return.flowsheet.hcl_stock_fraction()
    )
    # Physical raw-to-raffinate water uses the retained inlet projection, which
    # cancels between raw and raffinate. Include hydrogen equivalents of purge.
    w_external = pe.value(
        (
            aq["water"]
            - raff["water"]
            - (1 - loop.fraction) * purge["H2O"]
            + ret["H2O"]
            + acid / 2
        )
        * mw
        + prep["stock_water_kg"]
        + prep["fresh_dilution_water_kg"]
        + conditioning_carrier
        + water["neutralization_reaction_water_kg"]
        + water["fresh_wash_water_kg"]
        + water["concentrator_trim_water_kg"]
        - water["concentrator_vapor_kg"]
        - water["final_cake_water_kg"]
    )
    return dict(
        first_pass_raffinate_pct={
            e: 100 * _raffinate_tracer_fraction(fs, e, s, entrained)
            for e, s in (("Na", "naa"), ("Li", COMPLEX["Li"]))
        },
        balance_mol_raw_l=r,
        water_residual_kg_raw_l={
            "external": w_external - finishing["H"] * mw / 2,
            "carbonation": w_carbon,
            "extraction_mixer": w_mix,
            "concentrator": w_clean,
            "finishing": finishing["H"] * mw / 2,
        },
        heat_residual_MJ_h=supplied - uses,
        heat_net_MJ_h=supplied,
        return_mol_raw_l=ret,
        sx_li_transfer_pct=100
        * (1 - pe.value(raff[ION["Li"][0]] / fs.boundary[ION["Li"][0]])),
        raffinate_na_mol_raw_l=pe.value(raff[ION["Na"][0]]),
        sx_na_aqueous_out_to_in=pe.value(
            raff[ION["Na"][0]] / fs.boundary[ION["Na"][0]]
        ),
        raw_l_h=q,
        upstream_mother_na_mol_kg=pe.value(c.mother["Na"] / c.water_kg),
        upstream_mother_cl_mol_kg=pe.value(c.nacl_mol_kg),
        upstream_purge_to_extraction=pe.value(loop.fraction),
        inert_kcl_to_raffinate_mol_raw_l=ret["K"]
        * (1 if route == "extraction" else pe.value(loop.fraction)),
        inert_kcl_to_crude_bleed_mol_raw_l=ret["K"]
        * (0 if route == "extraction" else 1 - pe.value(loop.fraction)),
        return_cool_MJ_h=return_cooling,
        return_m3_h=pe.value(b.volume),
        excess_co2_vent_mol_h=pe.value(b.degassed_co2) * q,
    )
