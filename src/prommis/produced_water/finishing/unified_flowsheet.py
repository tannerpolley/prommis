#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""D2EHDTPA/BuPhen extraction and carbonate finishing on one steady-state flowsheet."""

import csv
import math
from dataclasses import replace
from typing import Literal

import pyomo.environ as pe

import numpy as np

from prommis.produced_water.finishing.finishing import FINISH, LATENT, LCE_PER_LI
from prommis.produced_water.finishing.finishing import SQUARE_FINISH as SQUARE_FINISH
from prommis.produced_water.finishing.finishing import (
    FinishingSettings,
    attach_finishing,
    check_finishing_salts,
    finishing_controls,
    solve_model,
    water_saturation_bar,
)
from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process import design as candidate
from prommis.produced_water.process import plant_duties
from prommis.produced_water.process import strip_and_carbonation as mother_liquor_return
from prommis.produced_water.process import waters as brines
from prommis.produced_water.process.costing import attach_levelized as attach
from prommis.produced_water.process.costing import economic_basis
from prommis.produced_water.process.routes import (
    MARS_HILL_CAKE_REPLAY,
    ReturnDestination,
    SideStream,
    require_optional,
    split_return,
)

__all__ = [
    "FINISH",
    "SQUARE_FINISH",
    "add_finishing_package",
    "build_unified",
    "build_upstream",
    "external_heat_terms",
    "finishing_controls",
]

HERE = REPO_ROOT / "mars_hill"


def build_upstream(model, *, feed, recovery, square, objective_inputs):
    """Attach the common crude carbonate plant to the selected recovery route."""
    from idaes.core import FlowsheetBlock

    raw = feed.to_raw_feed() if isinstance(feed, brines.BrineFeed) else feed
    raw_l_h = recovery.liquor.raw_l_h
    if hasattr(model, "economic_basis"):
        objective_inputs = model.economic_basis
    else:
        objective_inputs = economic_basis(
            {"capacity_m3_h": raw_l_h / 1000} | dict(objective_inputs or {})
        )
    if not hasattr(model, "fs"):
        model.fs = FlowsheetBlock(dynamic=False)
    from prommis.produced_water.process import whole_process

    fs = model.fs
    assumptions = candidate.case_assumptions(recovery.process_case)
    if not objective_inputs.get("frozen_plant"):
        for key in ("mvr_configuration", "mvr_vapor_rating_kg_h"):
            if key in objective_inputs:
                assumptions[key] = objective_inputs[key]
    cake = whole_process.connect_cleanup(fs, recovery, assumptions)
    if recovery.initialize is not None:
        recovery.initialize()
    obj = (
        {"concentration_equipment": {"kind": "mvr"}}
        | dict(recovery.reference_equipment)
        | objective_inputs
    )
    obj["unit_prices"] = obj.get("unit_prices", {}) | dict(recovery.unit_prices)
    model.economic_basis = obj
    job = {"site": recovery.applicability.feed, "objective": obj}
    model.unified_candidate = job
    replay = cake.source == MARS_HILL_CAKE_REPLAY
    attach(model, obj | assumptions, crude_dryer=replay)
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
        expr=(
            2 * fs.carbonation.product_mol
            + cake.entrained_water_kg_h * cake.mother_mol_kg.get("Li", 0) / raw_l_h
        )
        / raw["mol"]["Li"]
    )
    model.upstream_square = square
    model.raw_feed = raw
    dry_gate = (
        cake.dry_lce_kg_h
        + cake.entrained_water_kg_h * cake.mother_mol_kg.get("Li", 0) * LCE_PER_LI
    )
    fs.water_credit_usd_y = pe.Expression(expr=model.plant_inputs["water_credit_usd_y"])
    fs.upstream_cost_usd_y = pe.Expression(
        expr=fs.plant_costing.annual_cost_usd_y - fs.water_credit_usd_y
    )
    gate_t_y = (fs.crude_kg_h if replay else dry_gate) * obj["operating_hours"] / 1000
    fs.finishing_gate_usd_t = pe.Expression(expr=fs.upstream_cost_usd_y / gate_t_y)
    model.upstream_cake = replace(cake, gate_usd_t=fs.finishing_gate_usd_t)
    model.route_applicability = recovery.applicability
    model.brine_window = recovery.applicability.details
    return model, dict(recovery.controls)


def add_finishing_package(
    model,
    *,
    bleed_return: (
        Literal["none", "extraction", "carbonation"] | ReturnDestination
    ) = "none",
    bleed_return_fraction: float = 0.0,
    square=None,
    flash_builder=None,
    crude_cake_mother_mol_kg=None,
    crude_cake_hardness_kg_kg=None,
    saturation_model="antoine",
    pressure_mode="fixed_offset",
    solver="ipopt",
):
    """Attach the modular, extraction-agnostic battery-grade Li2CO3 finishing package onto ``model``.

    Connects cake wash, cold CO2 bicarbonation, IX polishing, hot thermal decarbonation with
    economizer, and drying/milling to the crude Li2CO3 stream produced upstream.
    """
    if pressure_mode not in ("fixed_offset", "matched_pressure"):
        raise ValueError(f"Unknown hot pressure mode: {pressure_mode}")
    if solver not in ("ipopt", "cyipopt"):
        raise ValueError(f"Unknown finishing solver: {solver}")
    if solver == "cyipopt":
        require_optional("cyipopt")
    model.finishing_solver = solver
    destination = bleed_return if isinstance(bleed_return, ReturnDestination) else None
    if destination is None and bleed_return not in (
        "none",
        "extraction",
        "carbonation",
    ):
        raise ValueError(f"Unknown finishing bleed destination: {bleed_return!r}")
    if not 0 <= bleed_return_fraction <= 1:
        raise ValueError("Finishing bleed return fraction must lie in [0, 1]")
    if bleed_return == "none" and bleed_return_fraction:
        raise ValueError(
            "A positive finishing bleed return fraction requires a destination"
        )
    if not hasattr(model, "upstream_cake"):
        raise ValueError("Build the upstream flowsheet before attaching finishing")
    use_square = model.upstream_square if square is None else square
    fs = model.fs
    cake = model.upstream_cake
    hours = model.economic_basis["operating_hours"]
    replay = cake.source == MARS_HILL_CAKE_REPLAY
    if replay:
        production = (
            fs.plant_production
            * fs.plant_costing.capacity_factor
            / (1000 * pe.units.kg / pe.units.a)
        )
        fs.finishing_feed_t_y = pe.Var(
            initialize=pe.value(production), domain=pe.PositiveReals
        )
        fs.crude_to_finishing = pe.Constraint(expr=fs.finishing_feed_t_y == production)
        dry_rate = fs.finishing_feed_t_y * 1000 / hours
        cake = replace(
            cake,
            dry_lce_kg_h=dry_rate,
            entrained_water_kg_h=dry_rate
            * fs.carbonation.cake_moisture
            / (1 - fs.carbonation.cake_moisture),
        )
    else:
        fs.finishing_feed_t_y = pe.Expression(expr=cake.dry_lce_kg_h * hours / 1000)
    mother_assay = crude_cake_mother_mol_kg or {}
    hardness_assay = crude_cake_hardness_kg_kg or {}
    if mother_assay.keys() - {"K", "Cl"} or any(
        not math.isfinite(v) or v < 0 for v in mother_assay.values()
    ):
        raise ValueError("Crude-cake mother liquor accepts finite nonnegative K and Cl")
    if hardness_assay.keys() - {"Ca", "Mg"} or any(
        not math.isfinite(v) or v < 0 for v in hardness_assay.values()
    ):
        raise ValueError("Crude-cake solids accept finite nonnegative Ca and Mg")
    if replay and "K" in mother_assay and "Cl" not in mother_assay:
        mother_assay = {
            "Cl": fs.carbonation.nacl_mol_kg + mother_assay["K"],
            **mother_assay,
        }
    cake = replace(
        cake,
        mother_mol_kg=dict(cake.mother_mol_kg) | mother_assay,
        solid_impurity_kg_h=dict(cake.solid_impurity_kg_h)
        | {e: n * cake.dry_lce_kg_h for e, n in hardness_assay.items()},
    )
    finish_inputs = dict(
        flash_builder=flash_builder,
        saturation_model=saturation_model,
    )
    settings = FinishingSettings()
    # With the Precipitator, the fixed historical return start exceeds the
    # live sodium limit. Initialize that circuit at the square finishing
    # recipe. Keep the established Flash warm start for the coupled release.
    use_square_return = bleed_return != "none" and not mother_liquor_return.FLASH
    if not use_square and replay and not use_square_return:
        with (HERE / "results/five_water_battery_grade.csv").open() as stream:
            baseline = next(
                row
                for row in csv.DictReader(stream)
                if row["water"] == "MarsHill" and row["route"] == "D2"
            )
        baseline["hot_excess_bar"] = float(
            baseline["hot_total_bar"]
        ) - water_saturation_bar(
            float(baseline["hot_C"]), saturation_model=saturation_model
        )
        settings = replace(settings, **{k: float(baseline[k]) for k in FINISH})
    elif pressure_mode == "matched_pressure" and saturation_model != "antoine":
        # Preserve the original square total pressure without clipping the offset.
        target = water_saturation_bar(settings.hot_C) + settings.hot_excess_bar
        settings = replace(
            settings,
            hot_excess_bar=target
            - water_saturation_bar(settings.hot_C, saturation_model=saturation_model),
        )
    attach_finishing(
        model,
        cake=cake,
        settings=settings,
        derivatives="exact",
        bleed_return=destination,
        bleed_return_fraction=bleed_return_fraction if destination is not None else 0,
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
    raw_l_h = model.recovery.liquor.raw_l_h
    report_finishing = model.report_solution

    def report(log):
        row, costs, diagnostics = report_finishing(log)
        diagnostics["finishing_loop_mol_per_raw_l"] = {
            e: n / raw_l_h for e, n in diagnostics["finishing_loop_mol_h"].items()
        }
        diagnostics["finishing_loop_mass_g_per_raw_l"] = (
            diagnostics["finishing_loop_mass_g_h"] / raw_l_h
        )
        if mother_assay or hardness_assay:
            diagnostics["crude_cake_assay_overrides"] = {
                "mother_mol_kg": {e: pe.value(n) for e, n in mother_assay.items()},
                "solids_kg_per_kg_crystal": hardness_assay,
            }
        row["water_credit_usd_y"] = pe.value(fs.water_credit_usd_y)
        row["crude_gate_costing_basis"] = model.plant_inputs["crude_gate_costing_basis"]
        return row, costs, diagnostics

    model.report_solution = report
    if bleed_return == "extraction" and fs.component("feed_mixer") is None:
        raise ValueError("The recovery route has no compatible finishing bleed inlet")
    if destination is None and bleed_return != "none":
        _connect_finishing_return(model, bleed_return, bleed_return_fraction)

    def initialize_finishing():
        """Seed the connected train from its fixed-control stand-alone solution."""
        check_finishing_salts(model)
        seed_settings = replace(
            settings,
            **{key: pe.value(var) for key, var in finish_controls.items()},
            wash_ratio=pe.value(fs.hot_wash.wash_ratio),
            displacement=pe.value(fs.hot_wash.displacement),
            ix_slip=pe.value(fs.ix_polishing.divalent_slip),
            co2_capture=pe.value(fs.decarbonation.co2_capture),
            hot_cake_moisture=pe.value(fs.product_handling.cake_moisture),
            min_purity=pe.value(fs.product_handling.min_purity),
            **{
                f"max_{e}_mg_kg": pe.value(
                    fs.product_handling.component(f"max_{e}_mg_kg")
                )
                for e in ("Na", "K", "Cl")
            },
        )
        seed_cake = replace(
            cake,
            dry_lce_kg_h=pe.value(cake.dry_lce_kg_h),
            entrained_water_kg_h=pe.value(cake.entrained_water_kg_h),
            mother_mol_kg={e: pe.value(n) for e, n in cake.mother_mol_kg.items()},
            solid_impurity_kg_h={
                e: pe.value(n) for e, n in cake.solid_impurity_kg_h.items()
            },
            gate_usd_t=pe.value(cake.gate_usd_t),
        )
        # Use first-order IPOPT for the cold start, then solve the coupled
        # flowsheet with the requested derivatives at the seeded flash states.
        seed = pe.ConcreteModel()
        seed.economic_basis = model.economic_basis
        finish_seed = attach_finishing(
            seed,
            cake=seed_cake,
            settings=seed_settings,
            derivatives="first_order",
            **finish_inputs,
        )
        solve_model(finish_seed, solver="ipopt")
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
    bleed_return: (
        Literal["none", "extraction", "carbonation"] | ReturnDestination
    ) = "none",
    bleed_return_fraction: float = 0.0,
    physical_water=False,
    crude_cake_mother_mol_kg=None,
    crude_cake_hardness_kg_kg=None,
    saturation_model="antoine",
    pressure_mode="fixed_offset",
    solver="ipopt",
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
        saturation_model=saturation_model,
        pressure_mode=pressure_mode,
        solver=solver,
    )


def _connect_finishing_return(m, route, fraction):
    fs = m.fs
    fs.finishing_return = b = pe.Block()
    # D2's chloride-only adapter conditions the returned liquor and books the
    # historical KCl projection explicitly on the named replay basis.
    hot = fs.decarbonation
    q = m.recovery.liquor.raw_l_h
    replay = m.finishing_cake.source == MARS_HILL_CAKE_REPLAY
    mixer = fs.feed_mixer if route == "extraction" else fs.carbonation.mixer
    components = tuple(hot.bleed_mol_h)
    if not replay and "potassium-cation" in hot.liquid_mol_comp:
        raise ValueError("A material K return needs an adapter that accounts for K")

    def connect_d2(sent, inlet):
        if inlet is not mixer.bleed_return:
            raise ValueError("Unexpected receiving port for finishing bleed")
        counts = {e: sent.components[e] / q for e in components}
        counts["Cl"] -= counts["K"]
        counts["C"] = (counts["Li"] + counts["Na"] - counts["Cl"]) / 2
        b.stream = pe.Expression(components, initialize=counts)
        mother_liquor_return.return_bleed(fs, b, b.stream, route)
        b.degassed_co2 = pe.Expression(
            expr=fs.finishing_bleed_link.fraction * hot.bleed_excess_co2_mol_h / q
        )
        return {
            "co2_released": SideStream(
                "vapor", {"C": b.degassed_co2 * q}, pe.units.mol / pe.units.hr
            ),
            "kcl_disposal": SideStream(
                "aqueous",
                {e: sent.components["K"] for e in ("K", "Cl")},
                pe.units.mol / pe.units.hr,
            ),
        }

    destination = ReturnDestination(
        route, mixer.bleed_return, components, connect=connect_d2
    )
    fs.del_component(fs.finishing_bleed_link)
    m.finishing_bleed = split_return(
        fs, "finishing_bleed_link", hot.bleed_mol_h, destination, fraction
    )
    object.__setattr__(b, "fraction", fs.finishing_bleed_link.fraction)
    b.volume = pe.Expression(expr=b.fraction * hot.bleed_volume_m3_h)
    if not replay:
        hot.effluent_bleed_m3_h.set_value(hot.bleed_volume_m3_h - b.volume)
    # Cool the returned hot bleed to the upstream 25 C utility basis.
    b.cool_MJ_h = pe.Expression(expr=b.volume * 4.18 * (fs.decarbonation.th - 25))
    basis = m.economic_basis
    plant = fs.finishing_costing
    plant.return_cooling_usd_y.set_value(
        basis["operating_hours"] * basis["cooling_price_usd_gj"] * b.cool_MJ_h / 1000
    )
    b.cool_cost = pe.Expression(expr=plant.return_cooling_usd_y / plant.finished_t_y)
    report_finishing = m.report_solution

    def report(log):
        row, costs, diag = report_finishing(log)
        costs["Finishing bleed return cooling"] = pe.value(b.cool_cost)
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
        + sum(
            pe.value(f.component(name)[0])
            for name in ("Wash steam", "Stripper steam", "Dryer steam")
        )
        * 1000
        * LATENT
        - 1000 * pe.value(f.component("Cooling water service")[0])
    )
    primary = pe.value(m.plant_inputs["recovery_heat_mj_h"])
    primary += pe.value(
        m.plant_inputs["carbonation_mass_kg_h"]
    ) * plant_duties.sensible_heat_mj_kg(
        pe.value(fs.cleanup.supplied_temperature_k),
        m.plant_inputs["carbonation_temperature_k"],
        m.plant_inputs["carbonation_pressure_pa"],
    )
    if dryer := m.plant_inputs["crude_dryer"]:
        primary += pe.value(dryer["evaporation_kg_h"]) * (317.5 / 136.1) * LATENT
    delta_t = row["hot_C"] - row["cold_C"]
    net_sensible = (
        (row["circulation_m3_h"] - pe.value(hx.hot_feed.liquid_m3_h)) * 4.18 * delta_t
    )
    loop = fs.component("finishing_return")
    if loop is not None:
        supplied -= pe.value(loop.cool_MJ_h)
        net_sensible -= (
            pe.value(loop.fraction * fs.decarbonation.bleed_volume_m3_h)
            * 4.18
            * (row["hot_C"] - 25)
        )
    decomposition = pe.value(fs.decarbonation.gross_co2_kg_h) / 44.01 * 50
    dry_heat = row["dryer_costing_water_kg_h"] * (317.5 / 136.1) * LATENT
    wash_heat = pe.value(fs.hot_wash.wash_water_kg_h[0]) * 0.00418 * (70 - 25)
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
