#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Regressions for the native upstream and complete produced-water plant."""

from collections import Counter

import pyomo.environ as pe
from pyomo.network import Arc

from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.unit_models.flash import FlashData
from idaes.models.unit_models.heat_exchanger import HeatExchangerData

import pytest

from prommis.produced_water import produced_water_flowsheet as pw
from prommis.produced_water.finishing import finishing
from prommis.produced_water.process import costing

pytest.importorskip("epcsaft")
properties = pytest.importorskip("epcsaft_pse.properties")

NATIVE_FLASH = "phase_outlet_map" in FlashData.CONFIG
requires_native_flash = pytest.mark.skipif(
    not NATIVE_FLASH, reason="requires configurable IDAES Flash outlets"
)


def assert_no_legacy_blocks(model):
    assert not [
        block.name
        for block in model.component_data_objects(pe.Block, descend_into=True)
        if not isinstance(
            block.parent_block(), properties.ConservedEquilibriumStateData
        )
        and any(cls.__name__.endswith("EpcsaftBlock") for cls in type(block).__mro__)
    ]


def solve_square(model):
    pw.set_operating_conditions(model)
    pw.set_scaling(model)
    pw.initialize_system(model)
    assert degrees_of_freedom(model) == 0
    row = pw.solve_system(model)
    assert row["total_usd_t"] == pytest.approx(26638.88, abs=0.05)
    pw.add_costing(model)
    return row


@pytest.mark.component
def test_feed_derived_stage_profile_for_feed_without_potassium():
    model = pw.build_upstream(site="Westmoreland")

    # The Westmoreland assay reports 117 mg/L lithium and no potassium.
    assert model.case.feeds[0]["lithium-cation"] == pytest.approx(0.117 / 6.941)
    assert "potassium-cation" not in model.fs.aqueous_properties.component_list


@pytest.mark.component
@requires_native_flash
def test_westmoreland_square_and_optimized():
    model = pw.build(site="Westmoreland")
    assert_no_legacy_blocks(model)
    assert len(pw.unit_inventory(model)) == 24
    assert len(list(model.component_data_objects(Arc))) == 28
    assert model.case.plant_inputs["mvr_configuration"] == (1, 1)
    assert model.case.plant_inputs["dryer_configuration"] is None
    assert model.case.plant_inputs["product_thickener_count"] == 2
    assert set(model.operating_controls) == {
        "O_A",
        "B",
        "S",
        "strip_aqueous_to_organic",
        "cold_C",
        "cold_total_bar",
        "hot_C",
        "hot_excess_bar",
        "bleed_fraction",
        "sensible_recovery",
    }
    assert model.operating_basis["O_A"] == pytest.approx(0.60683, abs=1e-5)

    pw.set_scaling(model)
    pw.initialize_system(model)
    square = pw.solve_system(model)
    pw.add_costing(model)
    optimum = pw.optimize_model(model)
    assert (square["dof"], optimum["dof"]) == (0, 10)
    assert optimum["crude_gate_costing_basis"] == "wet_cake_separation"
    assert optimum["total_usd_t"] == pytest.approx(38904.156866, abs=0.05)
    assert not optimum["internal_organic_recycle_assumed"]
    for row in (square, optimum):
        assert abs(row["li_closure_kg_h"]) < 1e-6
        assert row["purity_pct"] >= 99.5
        assert row["Na_ppm"] <= 100
        assert row["K_ppm"] == pytest.approx(0, abs=1e-12)
    sites = pe.value(
        model.fs.parameters["sites_total_mol"] / model.fs.design.organic_volume
    )
    assert 0.020 <= sites <= 0.060
    costs = pw.costing_summary(model, optimum)
    assert all(costs[k] > 0 for k in ("capex_usd_t", "fom_usd_t", "vom_usd_t"))


@pytest.mark.component
def test_capacity_sizing_and_absolute_finishing_closure():
    reference = None
    for capacity in (1000, 100):
        model = pw.build(capacity_m3_h=capacity, square_start=True)
        pw.set_scaling(model)
        pw.initialize_system(model)
        row = pw.solve_system(model)
        assert row["dof"] == 0
        fs, data = model.fs, model.plant_inputs
        assert model.recovery.liquor.raw_l_h == 1000 * capacity
        assert abs(row["li_closure_kg_h"]) < 1e-6
        assert all(
            c.active and c.lslack() >= -1e-6 and c.uslack() >= -1e-6
            for c in fs.plant_sizing.capacities.values()
        )
        intensive = {k: pe.value(v) for k, v in model.operating_controls.items()}
        intensive.update(
            {
                k: row[k]
                for k in ("purity_pct", "Na_ppm", "overall_pct", "hot_total_bar")
            }
        )
        duties = [
            model.feed_handoff.liquid.volume_l_h,
            capacity * fs.design.organic_volume,
            model.recovery.liquor.volume_m3_h,
            fs.carbonation.crystal_kg_h,
            fs.carbonation.cake_water_kg_h,
            data["mvr_feed_m3_h"],
            data["mvr_vapor_kg_h"],
            row["circulation_m3_h"],
            fs.ix_polishing.bed_m3,
            fs.ix_polishing.regeneration_m3_h,
            fs.economizer.recovered_MJ_h,
            row["steam_t_h"],
            row["dry_product_kg_h"],
            row["finished_t_y"],
            *(
                data["purchases"][k][0]
                for k in ("cleanup_NaOH", "cleanup_Na2CO3", "sludge", "purchased_heat")
            ),
            *(
                data["equipment"][k][1]
                for k in (
                    "extraction_stage",
                    "strip_stage",
                    "regeneration_stage",
                    "surge",
                    "cleanup_hydroxide_tank",
                    "product_conveyor",
                )
            ),
        ]
        rates = [pe.value(d) for d in duties]
        if reference is None:
            reference = intensive, rates
        else:
            assert intensive == pytest.approx(reference[0], rel=1e-6)
            assert rates == pytest.approx([0.1 * r for r in reference[1]], rel=1e-6)
        _check_absolute_closure(model, row, capacity)


def _check_absolute_closure(model, square, capacity_m3_h):
    if capacity_m3_h == 100:
        equipment = model.case.plant_inputs
        assert equipment["mvr_configuration"] == (1, 1)
        assert equipment["dryer_configuration"] == (1, 0)
        assert equipment["product_thickener_count"] == 1
        pw.add_costing(model)
        optimum = pw.optimize_model(model)
        assert optimum["dof"] == 10
        assert optimum["total_usd_t"] < square["total_usd_t"]
    log = (
        "Dual infeasibility: 0 0\n"
        "Constraint violation: 0 0\n"
        "Complementarity: 0 0\n"
        "Number of Iterations....: 0"
    )
    _, _, before = model.report_solution(log)
    assert abs(before["finishing_loop_mass_g_h"]) <= finishing.LOOP_MASS_TOL_G_H
    makeup = model.fs.bicarbonation.water_makeup_mol_h
    makeup.set_value(makeup.expr + 0.03)
    row, _, diagnostics = model.report_solution(log)
    assert diagnostics["finishing_loop_mol_h"]["H"] - before["finishing_loop_mol_h"][
        "H"
    ] == pytest.approx(-0.06, abs=1e-6)
    assert diagnostics["finishing_loop_mass_g_h"] - before[
        "finishing_loop_mass_g_h"
    ] == pytest.approx(-0.54045, abs=1e-5)
    assert diagnostics["finishing_loop_mol_per_raw_l"]["H"] - before[
        "finishing_loop_mol_per_raw_l"
    ]["H"] == pytest.approx(-0.06 / (1000 * capacity_m3_h), rel=1e-5, abs=0)
    assert set(finishing.failed_checks(row, diagnostics)) == {
        "finishing loop element balance",
        "finishing loop mass balance",
    }


@pytest.mark.component
def test_magnesium_free_feed_reaches_cleanup_as_zero():
    assay = pw.BrineFeed.from_site("MarsHill").ions_mg_l | {"Mg": 0}
    model = pw.build_upstream(brine=pw.BrineFeed("Mg-free", assay))
    state = model.fs.cleanup.mixer.strip_liquor_state[0].flow_mol_comp
    assert "Mg" not in model.fs.strip.metals
    assert pe.value(state["Mg"]) == pytest.approx(0, abs=1e-12)
    assert pe.value(state["Ca"]) > 0


@pytest.mark.component
@requires_native_flash
def test_hardness_free_feed_has_no_sludge_duty_or_cake_hardness():
    assay = pw.BrineFeed.from_site("MarsHill").ions_mg_l | dict(K=0, Mg=0, Ca=0, Sr=0)
    model = pw.build(brine=pw.BrineFeed("Hardness-free", assay))
    assert set(model.fs.strip.metals) == {"Li", "Na"}
    assert "cleanup_press" not in model.case.plant_inputs["equipment"]
    assert "cleanup_conveyor" not in model.case.plant_inputs["equipment"]
    pw.set_scaling(model)
    pw.initialize_system(model)
    row = pw.solve_system(model)
    assert pe.value(model.fs.cleanup.wet_sludge_kg) == pytest.approx(0, abs=1e-12)
    for element in ("K", "Ca", "Mg"):
        # Compare trace residues on the solver's kg/h balance basis.
        mass_kg_h = row[element + "_ppm"] * row["dry_product_kg_h"] / 1e6
        assert mass_kg_h == pytest.approx(0, abs=1e-10)
    assert pe.value(model.fs.ix_polishing.sodium_release_kg_h[0]) == pytest.approx(
        0, abs=1e-10
    )


def _record_hessian_options(monkeypatch, model):
    solver_class = type(pe.SolverFactory("ipopt"))
    solve = solver_class.solve
    hessian_options = []

    def record_options(solver, flowsheet, *args, **kwargs):
        if hasattr(flowsheet, "finishing_derivatives"):
            hessian_options.append(
                (flowsheet is model, kwargs["options"]["hessian_approximation"])
            )
        return solve(solver, flowsheet, *args, **kwargs)

    monkeypatch.setattr(solver_class, "solve", record_options)
    return hessian_options


@pytest.mark.component
@requires_native_flash
@pytest.mark.parametrize("mother_assay", [None, {"K": 0.01}])
def test_potassium_in_crude_cake_on_potassium_free_brine(mother_assay, monkeypatch):
    model = pw.build(site="Westmoreland", crude_cake_mother_mol_kg=mother_assay)
    hessian_options = _record_hessian_options(monkeypatch, model)
    pw.set_scaling(model)
    pw.initialize_system(model)
    row = pw.solve_system(model)
    assert hessian_options == [(False, "limited-memory"), (True, "exact")]
    if mother_assay is None:
        assert row["K_ppm"] == pytest.approx(0, abs=1e-12)
    else:
        assert row["K_ppm"] > 0


@pytest.mark.component
@requires_native_flash
def test_crude_cake_assay_and_naoh_purchase_override():
    price = 2 * costing.PRICES["NaOH"]
    model = pw.build(
        solvent=pw.SolventSystem(unit_prices={"NaOH": price}),
        crude_cake_mother_mol_kg={"K": 0, "Cl": 0},
        crude_cake_hardness_kg_kg={"Ca": 0.0002, "Mg": 0},
    )
    fs = model.fs
    units = pe.units
    inputs = model.case.plant_inputs
    for name in ("regeneration_NaOH", "cleanup_NaOH"):
        assert pe.value(inputs["purchases"][name][1]) == price
    assert pe.value(fs.plant_sizing.solvent_prices["NaOH"]) == price
    fill_cost = pe.value(inputs["first_fill_usd"])
    fs.plant_sizing.solvent_prices["NaOH"].set_value(price / 2)
    assert fill_cost - pe.value(inputs["first_fill_usd"]) == pytest.approx(
        price / 2 * pe.value(inputs["fill_mass_kg"]["NaOH"])
    )
    fs.plant_sizing.solvent_prices["NaOH"].set_value(price)
    pw.set_scaling(model)
    pw.initialize_system(model)
    row = pw.solve_system(model)
    ix = fs.ix_polishing
    assert pe.value(ix.hardness_load_kg_h[0, "Ca"] / fs.crude_kg_h) == pytest.approx(
        0.0002
    )
    assert row["Ca_ppm"] > 0
    assert row["Mg_ppm"] == pytest.approx(0, abs=1e-12)
    assert row["K_ppm"] == pytest.approx(0, abs=1e-12)
    assert row["Cl_ppm"] == pytest.approx(0, abs=1e-12)
    finish = fs.finishing_costing
    name = "NaOH regeneration"
    assert pe.value(
        units.convert(
            finish.variable_operating_costs[0, name] / finish.component(name)[0],
            to_units=units.USD_2023 / units.kg,
        )
    ) == pytest.approx(price)


@pytest.mark.component
@requires_native_flash
def test_wolfcamp_relaxed_design_range_and_caustic_bound():
    solvent = pw.SolventSystem(design_range={"sites_mol_l": (0.010, 0.060)})
    with pytest.warns(UserWarning, match="extends beyond the calibrated"):
        model = pw.build(site="115557", solvent=solvent, design_point={"S": 1.25})
    assert pe.value(model.operating_controls["S"]) == pytest.approx(1.25)
    assert model.fs.plant_sizing.regeneration_caustic_kg_h.lb > 0
    pw.set_scaling(model)
    pw.initialize_system(model)
    row = pw.solve_system(model)
    assert row["dof"] == 0
    assert row["design_range_extrapolated"]
    assert abs(row["li_closure_kg_h"]) < 1e-6


@pytest.mark.component
@requires_native_flash
def test_wolfcamp_native_square_and_optimum():
    recycle_warning = "Internal mixer-settler organic recycle"
    with pytest.warns(UserWarning, match=recycle_warning):
        model = pw.build(site="115557")
    ratio = model.operating_controls["O_A"]
    assert ratio.lb == 0.15
    assert len(pw.unit_inventory(model)) == 24
    assert len(list(model.component_data_objects(Arc))) == 28
    assert_no_legacy_blocks(model)
    pw.set_scaling(model)
    pw.initialize_system(model)
    with pytest.warns(UserWarning, match=recycle_warning):
        square = pw.solve_system(model)
    pw.add_costing(model)
    with pytest.warns(UserWarning, match=recycle_warning):
        optimum = pw.optimize_model(model)
    assert (square["dof"], optimum["dof"]) == (0, 10)
    assert optimum["total_usd_t"] < square["total_usd_t"]
    assert 0.15 <= pe.value(ratio) < 0.5
    for row in (square, optimum):
        assert row["internal_organic_recycle_assumed"] is True
        assert not row["design_range_extrapolated"]
        assert abs(row["li_closure_kg_h"]) < 1e-6
        assert row["purity_pct"] >= 99.5 and row["Na_ppm"] <= 100


@pytest.mark.component
@requires_native_flash
def test_zero_epcsaft_blocks_on_canonical_flowsheet(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model = pw.build()
    assert_no_legacy_blocks(model)
    fs = model.fs
    for k in range(1, 5):
        reaction = fs.extraction.mscontactor.heterogeneous_reactions[0, k]
        assert reaction.derivatives == "exact"
        assert hasattr(reaction, "equilibrium_amount")
        assert hasattr(reaction, "equilibrium_constraint")
        assert callable(reaction.seed_equilibrium)
    assert isinstance(fs.carbonation.reactor, FlashData)
    assert hasattr(fs.carbonation.reactor, "liq_outlet")
    assert hasattr(fs.carbonation.reactor, "sol_outlet")
    assert isinstance(fs.bicarbonation, FlashData)
    assert isinstance(fs.decarbonation, FlashData)
    assert isinstance(fs.economizer, HeatExchangerData)
    units = pw.unit_inventory(model)
    assert len(units) == 24
    assert Counter(unit["Library"] for unit in units) == {"IDAES": 17, "PrOMMiS": 7}
    assert Counter(
        unit["Class"]
        for unit in units
        if unit["Class"] in {"SolidWasher", "IonExchangePolisher", "SolidDryer"}
    ) == {"SolidWasher": 1, "IonExchangePolisher": 1, "SolidDryer": 1}


@pytest.mark.component
@requires_native_flash
def test_canonical_flowsheet_uses_conserved_equilibrium():
    model = pw.build(square_start=True)
    fs = model.fs
    for flash, params in (
        (fs.carbonation.reactor, fs.carbonation_properties),
        (fs.bicarbonation, fs.bicarbonation_properties),
        (fs.decarbonation, fs.decarbonation_properties),
    ):
        assert isinstance(params, properties.ConservedEquilibriumParameterBlock)
        assert params.config.enthalpy is None
        for state_block in (
            flash.control_volume.properties_in,
            flash.control_volume.properties_out,
        ):
            assert state_block[0].params is params
    solve_square(model)
    row = pw.optimize_model(model)
    assert degrees_of_freedom(model) == 10
    assert row["total_usd_t"] == pytest.approx(16052.72, abs=0.05)


@pytest.mark.component
@pytest.mark.skipif(NATIVE_FLASH, reason="requires released IDAES Flash fallback")
def test_carbonation_fallback_without_phase_outlet_map(monkeypatch):
    from prommis.precipitate.precipitator import PrecipitatorData

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model = pw.build_upstream(square_start=True)
    assert isinstance(model.fs.carbonation.reactor, PrecipitatorData)
    precipitate = model.fs.carbonation.reactor.precipitate_outlet
    assert (
        model.fs.carbonation.product_mol.expr is precipitate.flow_mol_comp[0, "Li2CO3"]
    )
    assert_no_legacy_blocks(model)
    assert isinstance(
        model.fs.carbonation.equilibrium[0].params,
        properties.ConservedEquilibriumParameterBlock,
    )
    from prommis.produced_water.unit_models import (
        ReactiveElectrolyteFlash,
        SensibleEconomizer,
    )

    pw.add_finishing_package(model, square_start=True)
    assert model.finishing_derivatives == "exact"
    assert isinstance(model.fs.bicarbonation, ReactiveElectrolyteFlash)
    assert isinstance(model.fs.decarbonation, ReactiveElectrolyteFlash)
    assert isinstance(model.fs.economizer, SensibleEconomizer)
    assert model.fs.bicarbonation.config.derivatives == "exact"
    for unit in (model.fs.bicarbonation, model.fs.decarbonation):
        assert isinstance(
            unit.properties[0].params, properties.ConservedEquilibriumParameterBlock
        )
    assert_no_legacy_blocks(model)
    hessian_options = _record_hessian_options(monkeypatch, model)
    row = solve_square(model)
    assert hessian_options == [(False, "limited-memory"), (True, "exact")]
    assert row["dof"] == 0
    assert abs(row["whole_cake_li_closure_kg_h"]) < 1e-6


@pytest.mark.component
@requires_native_flash
@pytest.mark.parametrize(
    ("route", "target"),
    [("none", 16052.72), ("carbonation", 15873.03), ("extraction", 15903.08)],
)
def test_native_upstream_benchmarks(route, target, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model, row = pw.main(
        bleed_return=route, bleed_return_fraction=float(route != "none")
    )
    assert degrees_of_freedom(model) == 10
    assert_no_legacy_blocks(model)
    assert row["total_usd_t"] == pytest.approx(target, abs=0.05)


@pytest.mark.component
@pytest.mark.parametrize(
    "specific",
    [None, "first_fill_NaOH", "regeneration_NaOH", "cleanup_NaOH", "NaOH regeneration"],
)
def test_inherited_caustic_price(specific):
    scenario = {"NaOH": 0.570} if specific is None else {specific: 0, "NaOH": 0.123}
    solvent = (
        None if specific is None else pw.SolventSystem(unit_prices={"NaOH": 0.570})
    )
    model = pw.build(
        square_start=True, solvent=solvent, objective_inputs={"unit_prices": scenario}
    )
    fs, data = model.fs, model.plant_inputs
    assert data["crude_gate_costing_basis"] == "historical_crude_dryer"
    charges = {
        "first_fill_NaOH": model.recovery.costing.first_fill["NaOH"].price_usd_kg,
        "regeneration_NaOH": data["purchases"]["regeneration_NaOH"][1],
        "cleanup_NaOH": data["purchases"]["cleanup_NaOH"][1],
        "NaOH regeneration": fs.finishing_costing.purchases["NaOH regeneration"][1],
    }
    before = pe.value(data["first_fill_usd"])
    parameter = fs.plant_sizing.solvent_prices["NaOH"]
    assert pe.value(parameter) == 0.570
    for price in (0.570, 0.285):
        parameter.set_value(price)
        for name, charge in charges.items():
            assert pe.value(charge) == (0 if name == specific else price)
    delta = (
        0
        if specific == "first_fill_NaOH"
        else 0.285 * pe.value(data["fill_mass_kg"]["NaOH"])
    )
    assert before - pe.value(data["first_fill_usd"]) == pytest.approx(delta)
