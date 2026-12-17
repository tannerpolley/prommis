#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Scaling checks at specified bulk and equipment limiting states."""

from dataclasses import replace

import pytest

from prommis.produced_water.process.pitzer_scaling import (
    ScalingScreen,
    liquid_scaling_state,
    screen_stage,
)
from prommis.produced_water.process.preconcentration import Stage
from prommis.produced_water.process.preconcentration_screening import (
    CarbonateBasis,
    Liquid,
    prepare_feed,
)
from prommis.produced_water.process.waters import (
    MOLAR_MASS,
    WATER_MOLAR_MASS_KG,
    BrineFeed,
)


@pytest.fixture(scope="module")
def screen():
    pytest.importorskip("reaktoro")
    return ScalingScreen()


def state(name, water, ba, t, p, *, ca=0.001, sulfate=0.00010, carbon="closed_hco3"):
    mol = dict(H2O=water, Li=0.01, Na=1, Mg=0.001, SO4=sulfate, HCO3=0.001, Ba=ba)
    mol["Cl"] = 1.01 + 2 * (0.001 + (ca or 0) + ba) - 2 * sulfate - 0.001
    if ca is not None:
        mol["Ca"] = ca
    return Liquid(
        name,
        mol,
        1.0,
        "specified fixture volume",
        t,
        p,
        CarbonateBasis(carbon, 5.77, "imposed fixture pH"),
        "prescribed adapter state",
    )


@pytest.mark.parametrize(
    "technology,location,ba,t,p_feed,p_limit,si_feed,si_limit",
    [
        ("RO", "RO outlet interface", 30e-6, 30, 5e6, 4.8e6, -0.6331, 0.2349),
        ("MVR", "MVR limiting hot liquor", 60e-6, 60, 2e4, 2e4, -0.5734, 0.2274),
    ],
)
def test_bulk_and_limiting_state(
    screen, technology, location, ba, t, p_feed, p_limit, si_feed, si_limit
):
    feed = state("bulk", 55.5, ba, t, p_feed)
    limit = state(location, 13.875, ba, t, p_limit)
    forward = replace(feed, name="bulk outlet", pressure_pa=p_limit)
    side = replace(feed, name="side outlet", mol_h={}, volume_l_h=None)
    record = Stage(technology, feed, forward, side, {}, "fixture", {}, (limit,)).record(
        screen
    )
    assert record["closure"]["passed"]
    result = record["scaling"]
    evaluated_feed, _, evaluated_limit = result["states"]
    assert result["disposition"] == "blocked"
    assert evaluated_feed["pressure_pa"] == p_feed
    assert evaluated_feed["temperature_c"] == t
    assert evaluated_feed["phases"]["Barite"]["si"] == pytest.approx(
        si_feed, abs=0.00005
    )
    assert evaluated_limit["phases"]["Barite"]["si"] == pytest.approx(
        si_limit, abs=0.00005
    )
    assert evaluated_limit["pressure_pa"] == p_limit
    assert evaluated_limit["temperature_c"] == t
    assert evaluated_limit["mol"]["H2O"] == 13.875
    direct = screen._model(True).evaluate(
        {
            "H2O": 13.875,
            "Li+": 0.01,
            "Na+": 1,
            "Ca+2": 0.001,
            "Mg+2": 0.001,
            "SO4-2": 0.00010,
            "HCO3-": 0.001,
            "Ba+2": ba,
            "Cl-": limit.mol_h["Cl"],
        },
        5.77,
        t,
        p_limit,
    )
    assert evaluated_limit["phases"]["Barite"]["si"] == pytest.approx(
        direct["Barite"], abs=1e-9
    )
    assert "chloride_titrant_mol_per_raw_l" in evaluated_limit["diagnostics"]
    assert result["blocks"] == [
        {
            "location": location,
            "phase": "Barite",
            "si": pytest.approx(si_limit, abs=0.00005),
        }
    ]
    if p_limit == 4.8e6:
        atmospheric = screen.evaluate(
            liquid_scaling_state(location, replace(limit, pressure_pa=101325))
        )
        assert atmospheric["phases"]["Barite"]["si"] == pytest.approx(
            0.2657, abs=0.00005
        )
        assert atmospheric["phases"]["Barite"]["si"] - direct["Barite"] > 0.02


def test_phase_controls_and_missing_inventory(screen):
    control = state("control", 55.5, 0, 25, 101325)
    phases = screen.evaluate(liquid_scaling_state(control.name, control))["phases"]
    assert all(phases[phase]["si"] < 0 for phase in ("Gypsum", "Anhydrite", "Calcite"))
    enriched = state(
        "high calcium sulfate", 13.875, 0, 25, 101325, ca=0.1, sulfate=0.05
    )
    enriched = replace(enriched, carbonate=replace(enriched.carbonate, ph=8))
    phases = screen.evaluate(liquid_scaling_state(enriched.name, enriched))["phases"]
    assert all(phases[phase]["si"] > 0 for phase in ("Gypsum", "Anhydrite", "Calcite"))

    incomplete = state("missing calcium", 13.875, 30e-6, 30, 4.8e6, ca=None)
    result = screen.stage(
        bulk=(), limiting=(liquid_scaling_state(incomplete.name, incomplete),)
    )
    assert result["disposition"] == "blocked"
    assert [block["phase"] for block in result["blocks"]] == ["Barite"]
    assert {gap["phase"] for gap in result["unresolved"]} == {
        "Calcite",
        "Gypsum",
        "Anhydrite",
    }

    # A detection limit carries through the source ledger without inventing
    # a dissolved calcium amount for the local scaling evaluation.
    assay = BrineFeed(
        "censored calcium",
        {e: n * MOLAR_MASS[e] * 1000 for e, n in incomplete.mol_l.items()},
        water_kg_per_l=incomplete.mol_h["H2O"] * WATER_MOLAR_MASS_KG,
        below_detection={"Ca": 1.0},
    )
    feed = prepare_feed(
        assay,
        1,
        temperature_c=incomplete.temperature_c,
        pressure_pa=incomplete.pressure_pa,
        carbonate=incomplete.carbonate,
    )
    assert feed.source_record()["states"]["Ca"] == "below_detection"
    limited = screen.evaluate(liquid_scaling_state("censored calcium", feed.liquid))
    assert limited["phases"] == result["states"][0]["phases"]


@pytest.mark.parametrize("source_state", ["below_detection", "not_reported"])
def test_charge_closed_sulfate_does_not_resolve_sulfate_phases(screen, source_state):
    reference = state("sulfate closure", 55, 60e-6, 30, 4.8e6, sulfate=0)
    ions = {e: n * MOLAR_MASS[e] * 1000 for e, n in reference.mol_l.items()}
    del ions["SO4"]
    # A 15.34 meq/L chloride deficit gives about 737 mg/L of closure-only sulfate.
    ions["Cl"] -= 0.01534168 * MOLAR_MASS["Cl"] * 1000
    assay = BrineFeed(
        reference.name,
        ions,
        close_with="SO4",
        below_detection={"SO4": 1.0} if source_state == "below_detection" else {},
        water_kg_per_l=55 * WATER_MOLAR_MASS_KG,
    )
    feed = prepare_feed(
        assay,
        2,
        temperature_c=30,
        pressure_pa=4.8e6,
        carbonate=replace(reference.carbonate, ph=9),
    )
    assert feed.source_record()["states"]["SO4"] == source_state
    inlet = feed.inlet_record()["modeled_inlet"]
    assert inlet["mg_l"]["SO4"] == pytest.approx(736.9, abs=0.05)
    assert inlet["mol_h"]["SO4"] == pytest.approx(0.01534168)
    assert inlet["charge"]["eq_h"] == pytest.approx(0, abs=1e-12)

    result = screen.stage(
        bulk=(), limiting=(liquid_scaling_state("RO outlet interface", feed.liquid),)
    )
    local = result["states"][0]
    assert local["diagnostics"]["accepted"]
    assert local["diagnostics"]["Barite"] > 1.5
    sulfate_phases = {"Barite", "Gypsum", "Anhydrite"}
    assert {gap["phase"] for gap in result["unresolved"]} == sulfate_phases
    for phase in sulfate_phases:
        assert local["phases"][phase]["state"] == "data_limited"
        assert local["phases"][phase]["si"] is None
    assert result["disposition"] == "blocked"
    assert [block["phase"] for block in result["blocks"]] == ["Calcite"]


def test_ionic_strength_outside_coverage_preserves_diagnostic_si(screen):
    liquid = state("concentrated brine", 5.55, 300e-6, 30, 4.8e6)
    result = screen.evaluate(liquid_scaling_state(liquid.name, liquid))
    diagnostics = result["diagnostics"]
    assert diagnostics["accepted"]
    assert diagnostics["Barite"] > 0
    coverage = diagnostics["pitzer_applicability"]
    assert coverage["ionic_strength_mol_kg_water"] > 8
    assert coverage["max_ionic_strength_mol_kg_water"] == 8
    assert not coverage["within_ionic_strength_range"]
    assert result["phases"]["Barite"]["state"] == "data_limited"
    assert result["phases"]["Barite"]["si"] is None


@pytest.mark.parametrize(
    "status,si,expected",
    [
        ("resolved", -1e-14, "below_saturation"),
        ("resolved", 0, "blocked"),
        ("resolved", 1e-14, "blocked"),
        ("boundary_undecided", -0.01, "data_limited"),
        ("numerical_failure", 0.1, "data_limited"),
        ("zero_reactant", None, "below_saturation"),
    ],
)
def test_injected_screen_uses_unrounded_limiting_si(status, si, expected):
    class Alternative:
        def stage(self, *, bulk, limiting=()):
            assert [s["location"] for s in bulk] == ["feed", "reject"]
            assert limiting[0]["component_charge"]["H2O"] == 0
            return {
                "states": [
                    {
                        "location": s["location"],
                        "phases": {
                            "Barite": (
                                {"status": status, "si": si}
                                if s in limiting
                                else {"status": "resolved", "si": -1}
                            )
                        },
                    }
                    for s in (*bulk, *limiting)
                ],
                "blocks": [],
                "unresolved": [],
            }

    feed = state("feed", 55.5, 1e-5, 25, 101325)
    stage = Stage(
        "NF",
        feed,
        replace(feed, name="permeate"),
        replace(feed, name="reject", mol_h={}, volume_l_h=None),
        {},
        "supported",
        {},
        (replace(feed, name="interface"),),
    )
    assert stage.record(Alternative())["scaling"]["disposition"] == expected


def test_injected_screen_merges_diagnostics_by_location_and_phase():
    class Alternative:
        def stage(self, *, bulk, limiting):
            states = [*bulk, *limiting]
            return {
                "states": states,
                "unresolved": [
                    {
                        "location": s["location"],
                        "phase": "Gypsum",
                        "reason": "no reference",
                    }
                    for s in states
                ],
                "blocks": [
                    {
                        "location": "interface",
                        "phase": "Barite",
                        "si": 0.1,
                        "source": "screen",
                    }
                ],
            }

    phases = {
        "Gypsum": {"state": "data_limited", "si": None},
        "Calcite": {"state": "below_saturation", "si": None, "reason": "zero_reactant"},
    }
    bulk = [{"location": name, "phases": phases} for name in ("feed", "reject")]
    local = phases | {
        "Barite": {"state": "blocked", "si": 0.1},
        "Anhydrite": {"state": "below_saturation", "si": None},
    }
    result = screen_stage(
        Alternative(), bulk=bulk, limiting=[{"location": "interface", "phases": local}]
    )
    assert result["unresolved"] == [
        {"location": name, "phase": "Gypsum", "reason": "no reference"}
        for name in ("feed", "reject", "interface")
    ] + [{"location": "interface", "phase": "Anhydrite"}]
    assert all(s["phases"]["Calcite"] == phases["Calcite"] for s in result["states"])
    assert len(result["blocks"]) == 1
    assert result["blocks"][0]["source"] == "screen"
