#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Tests for the mother-liquor return from carbonation to the extraction feed."""

from dataclasses import replace

import pyomo.environ as pe

from idaes.models.unit_models import Mixer, Separator, Translator

import pytest

from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.process.feeds import SPECIES_LABELS


def require_engine(monkeypatch):
    pytest.importorskip("epcsaft.examples.li_bicarbonate.model")
    pytest.importorskip("epcsaft_pse")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


def check_closure(model, bleed_return):
    from prommis.produced_water.process import (
        strip_and_carbonation as mother_liquor_return,
    )
    from prommis.produced_water.process.liquor_properties import LIQUOR

    fs = model.fs
    loop = fs.mother_liquor_return
    splitter, conditioner, mixer = loop.splitter, loop.conditioner, fs.feed_mixer
    fraction = pe.value(loop.fraction)
    purge = fs.carbonation.splitter.purge_state[0].flow_mol_comp
    inlet = splitter.mixed_state[0].flow_mol_comp
    for e in LIQUOR:
        scale = max(1.0, abs(pe.value(purge[e])))
        assert pe.value(inlet[e]) == pytest.approx(pe.value(purge[e]), abs=1e-9 * scale)
        returned = pe.value(splitter.returned_state[0].flow_mol_comp[e])
        waste = pe.value(splitter.waste_state[0].flow_mol_comp[e])
        assert returned + waste == pytest.approx(pe.value(inlet[e]), abs=1e-9 * scale)
        raw_l_h = model.recovery.liquor.raw_l_h
        ledger = model.carbonation_discharge
        assert pe.value(ledger["returned"].components[e]) == pytest.approx(
            returned * raw_l_h
        )
        assert pe.value(ledger["purged"].components[e]) == pytest.approx(
            waste * raw_l_h
        )
        assert returned == pytest.approx(
            fraction * pe.value(inlet[e]), abs=1e-9 * scale
        )
        assert pe.value(conditioner.properties_in[0].flow_mol_comp[e]) == (
            pytest.approx(returned, abs=1e-9 * scale)
        )
    # The conditioner acidifies only its own inlet, 2 mol HCl per mol carbonate.
    conditioned = mother_liquor_return.condition(
        {e: pe.value(n) for e, n in conditioner.properties_in[0].flow_mol_comp.items()}
    )
    bleed = dict.fromkeys(conditioned, 0.0)
    if bleed_return == "extraction":
        bleed = mother_liquor_return.condition(
            {e: pe.value(n) for e, n in fs.finishing_return.stream.items()}
        )
    feed = model.case.feeds[0]
    aqueous_inlet = fs.extraction.mscontactor.aqueous_inlet_state[0].flow_mol_comp
    for s in fs.aqueous_properties.component_list:
        e = {"water": "H2O"}.get(s, SPECIES_LABELS[s])
        scale = max(1.0, abs(conditioned.get(e, 0.0)), feed.get(s, 0.0))
        out = pe.value(conditioner.properties_out[0].flow_mol_comp[s])
        assert out == pytest.approx(conditioned.get(e, 0.0), abs=1e-9 * scale)
        raw = pe.value(mixer.raw_brine_state[0].flow_mol_comp[s])
        assert raw == feed.get(s, 0.0)
        returned = pe.value(mixer.conditioned_return_state[0].flow_mol_comp[s])
        assert returned == pytest.approx(out, abs=1e-9 * scale)
        recycled = pe.value(mixer.bleed_return_state[0].flow_mol_comp[s])
        assert recycled == pytest.approx(bleed.get(e, 0.0), abs=1e-9 * scale)
        mixed = pe.value(mixer.mixed_state[0].flow_mol_comp[s])
        assert mixed == pytest.approx(raw + returned + recycled, abs=1e-9 * scale)
        assert pe.value(aqueous_inlet[s]) == pytest.approx(mixed, abs=1e-9 * scale)
    # Conditioning acid covers the mother liquor and any bleed sent to extraction.
    assert pe.value(loop.conditioned["HCl31_kg"]) == pytest.approx(
        conditioned["HCl31_kg"], rel=1e-9
    )
    assert pe.value(loop.conditioning_load["HCl31_kg"]) == pytest.approx(
        conditioned["HCl31_kg"] + bleed["HCl31_kg"], rel=1e-9
    )
    # The soda mixer takes concentrate, soda ash, recycled mother liquor and any bleed.
    carbon = fs.carbonation.mixer
    for e in LIQUOR:
        sent = (
            pe.value(fs.finishing_return.stream[e])
            if bleed_return == "carbonation"
            else 0.0
        )
        recycled = pe.value(carbon.bleed_return_state[0].flow_mol_comp[e])
        assert recycled == pytest.approx(sent, abs=1e-10)
        total = sum(
            pe.value(getattr(carbon, f"{name}_state")[0].flow_mol_comp[e])
            for name in ("concentrate", "soda_ash", "recycle", "bleed_return")
        )
        mixed = pe.value(carbon.mixed_state[0].flow_mol_comp[e])
        assert mixed == pytest.approx(total, rel=1e-9, abs=1e-12)


@pytest.mark.component
def test_mother_liquor_return_units(monkeypatch):
    require_engine(monkeypatch)
    model = plant.build()
    fs = model.fs
    loop = fs.mother_liquor_return
    assert isinstance(loop.splitter, Separator)
    assert isinstance(loop.conditioner, Translator)
    assert isinstance(fs.feed_mixer, Mixer)
    assert loop.feed_mixer is fs.feed_mixer
    arcs = [
        (loop.purge, fs.carbonation.splitter.purge, loop.splitter.inlet),
        (loop.returned_liquor, loop.splitter.returned, loop.conditioner.inlet),
        (
            loop.conditioned_liquor,
            loop.conditioner.outlet,
            fs.feed_mixer.conditioned_return,
        ),
        (
            fs.mixed_feed,
            fs.feed_mixer.outlet,
            fs.extraction.mscontactor.aqueous_inlet,
        ),
    ]
    for arc, source, destination in arcs:
        assert arc.source is source and arc.destination is destination
        # Expanded Arcs are deactivated and carry their equalities in the expanded block.
        assert not arc.active and arc.expanded_block is not None
    assert loop.fraction.fixed and (loop.fraction.lb, loop.fraction.ub) == (0, 1)
    raw = fs.feed_mixer.raw_brine_state[0].flow_mol_comp
    assert all(raw[s].fixed for s in fs.aqueous_properties.component_list)
    # Without a finishing bleed both bleed-return inlets are closed at zero.
    for state in (
        fs.feed_mixer.bleed_return_state,
        fs.carbonation.mixer.bleed_return_state,
    ):
        assert all(v.fixed and v.value == 0 for v in state[0].flow_mol_comp.values())
    assert not any(fs.boundary[s].fixed for s in fs.aqueous_properties.component_list)


@pytest.mark.component
@pytest.mark.parametrize("fraction", [0.5, 0.0])
def test_return_fraction_sets_split(fraction, monkeypatch):
    require_engine(monkeypatch)
    model = plant.build_upstream()
    loop = model.fs.mother_liquor_return
    loop.fraction.fix(fraction)
    if fraction == 0:
        # During solver trials the translator inlet need not satisfy the split.
        assert pe.value(loop.conditioned["H2O"]) > 0
        assert all(pe.value(load) == 0 for load in loop.conditioning_load.values())
    # pylint: disable-next=protected-access
    pe.assert_optimal_termination(plant._square_solver().solve(model))
    splitter = loop.splitter
    assert pe.value(splitter.split_fraction[0, "returned"]) == pytest.approx(
        fraction, abs=1e-9
    )
    for e in ("H2O", "Li", "Na", "Cl"):
        inlet = pe.value(splitter.mixed_state[0].flow_mol_comp[e])
        returned = pe.value(splitter.returned_state[0].flow_mol_comp[e])
        waste = pe.value(splitter.waste_state[0].flow_mol_comp[e])
        assert inlet > 0
        # The split equations close to the 1e-9 solver tolerance.
        assert returned == pytest.approx(fraction * inlet, abs=1e-8 * inlet)
        assert waste == pytest.approx((1 - fraction) * inlet, abs=1e-8 * inlet)
    check_closure(model, "none")


def solve_square(model):
    plant.set_operating_conditions(model)
    plant.set_scaling(model)
    plant.initialize_system(model)
    return plant.solve_system(model)


@pytest.mark.component
def test_live_square_baseline(monkeypatch):
    require_engine(monkeypatch)
    model = plant.build(square_start=True)
    row = solve_square(model)
    assert row["dof"] == 0
    assert round(row["total_usd_t"], 2) == 26638.88
    assert round(row["purity_pct"], 3) == 99.993
    assert round(row["Na_ppm"], 1) == 26.3
    assert round(row["overall_pct"], 2) == 92.01
    assert row["dryer_costing_basis"] == "historical_finished_lce"
    assert row["crude_gate_costing_basis"] == "historical_crude_dryer"
    dryer = model.plant_inputs["crude_dryer"]
    assert pe.value(dryer["evaporation_kg_h"] / model.fs.crude_kg_h) == pytest.approx(
        1 / 0.895 - 1 / 0.995
    )
    assert all(
        pe.value(dryer[k]) > 0 for k in ("power_kw", "heat_mj_h", "installed_cost")
    )
    assert row["dryer_costing_water_kg_h"] == pytest.approx(
        row["dry_product_kg_h"] * 0.105 / 0.895
    )
    assert row["dryer_water_evaporated_kg_h"] != pytest.approx(
        row["dryer_costing_water_kg_h"]
    )
    check_closure(model, "none")
    optimum = plant.optimize_model(model)
    assert optimum["total_usd_t"] == pytest.approx(16052.72, abs=0.05)
    assert optimum["cold_C"] == pytest.approx(15.0, abs=0.01)


@pytest.mark.component
@pytest.mark.parametrize(
    ("bleed_return", "optimum"),
    [("none", 16052.72), ("extraction", 15903.08), ("carbonation", 15873.034883)],
)
def test_live_optimum(bleed_return, optimum, monkeypatch):
    require_engine(monkeypatch)
    model = plant.build(bleed_return=bleed_return)
    assert solve_square(model)["dof"] == 0
    check_closure(model, bleed_return)
    plant.add_costing(model)
    if bleed_return == "none":
        recovery, objective = model.recovery, model.obj.expr
        initial_cost = pe.value(objective)
        grade = model.fs.product_handling.max_Na_mg_kg
        initial_grade = pe.value(grade)

        def inspect_ceiling(plant_model, _solve):
            ceiling = plant_model.component("replay_cost_ceiling")
            return None if ceiling is None else pe.value(ceiling.upper)

        model.recovery = replace(recovery, optimize=inspect_ceiling)
        try:
            model.obj.set_value(objective + 0.5)
            assert plant.optimize_model(model) == pytest.approx(initial_cost + 0.5)
            assert pe.value(model.fs.product_handling.grade_mg_kg_lce["Na"]) > 27
            grade.set_value(27)
            assert plant.optimize_model(model) is None
        finally:
            grade.set_value(initial_grade)
            model.obj.set_value(objective)
            model.recovery = recovery
    else:
        fs = model.fs
        loop = fs.finishing_return
        loop.fraction.set_value(0.25)
        ledger = model.finishing_bleed
        carbon_returned = pe.value(ledger["returned"].components["C"])
        carbon_purged = pe.value(ledger["purged"].components["C"])
        carbon_after_conditioning = (
            pe.value(loop.stream["C"]) * model.recovery.liquor.raw_l_h
        )
        carbon_released = pe.value(
            ledger["conditioning"]["co2_released"].components["C"]
        )
        assert carbon_released > 0
        assert carbon_returned == pytest.approx(
            carbon_after_conditioning + carbon_released
        )
        assert carbon_purged == pytest.approx(3 * carbon_returned)
        assert pe.value(fs.decarbonation.effluent_bleed_m3_h) == pytest.approx(
            pe.value(fs.decarbonation.bleed_volume_m3_h)
        )
    row = plant.optimize_model(
        model, bleed_return_fraction=0 if bleed_return == "none" else 1
    )
    assert row["dof"] == 10
    assert row["total_usd_t"] == pytest.approx(optimum, abs=0.005, rel=0)
    if bleed_return == "carbonation":
        assert round(row["overall_pct"], 2) == 90.69
    else:
        assert round(row["total_usd_t"], 2) == optimum
    assert row["crude_gate_costing_basis"] == "historical_crude_dryer"
    assert row["effluent_costing_basis"] == "historical_gross_bleed"
    if bleed_return == "none":
        assert round(row["purity_pct"], 3) == 99.975
        assert round(row["Na_ppm"], 1) == 100.0
        assert round(row["overall_pct"], 2) == 89.34
        assert row["dryer_costing_water_kg_h"] == pytest.approx(
            row["dry_product_kg_h"] * 0.105 / 0.895
        )
    else:
        from prommis.produced_water.finishing.unified_flowsheet import (
            external_heat_terms,
        )

        cooling = pe.value(loop.volume) * 4.18 * (row["hot_C"] - 25)
        assert pe.value(fs.finishing_costing.return_cooling_usd_y) == pytest.approx(
            cooling * 8500 * 0.35 / 1000
        )
        assert row["finishing_accounts"][
            "Finishing bleed return cooling"
        ] == pytest.approx(cooling * 0.35 / row["dry_product_kg_h"])
        # Perturb only the utility ledger. The stream enthalpy calculation
        # must still detect the full discrepancy.
        supplied, used = external_heat_terms(model, row)
        original = loop.cool_MJ_h.expr
        loop.cool_MJ_h.set_value(original + 1)
        perturbed, unchanged = external_heat_terms(model, row)
        loop.cool_MJ_h.set_value(original)
        assert perturbed - supplied == pytest.approx(-1)
        assert unchanged == used
        port = {
            "extraction": model.fs.feed_mixer,
            "carbonation": model.fs.carbonation.mixer,
        }[bleed_return]
        li = "lithium-cation" if bleed_return == "extraction" else "Li"
        assert pe.value(port.bleed_return_state[0].flow_mol_comp[li]) > 0
    check_closure(model, bleed_return)
