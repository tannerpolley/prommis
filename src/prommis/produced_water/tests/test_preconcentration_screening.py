#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Regression checks for source and modeled receiver chemistry boundaries."""

import json
from dataclasses import replace

import pytest

from prommis.produced_water.process.preconcentration_screening import (
    MASS_G_MOL,
    CarbonateBasis,
    ChemistryCheck,
    SolidPhase,
    charge_record,
    prepare_feed,
    screen_receiver,
)
from prommis.produced_water.process.waters import BrineFeed

BASIS = CarbonateBasis("closed_hco3", 6.2, "imposed outlet pH")


def prepare(assay):
    return prepare_feed(
        assay, 1.0, temperature_c=25, pressure_pa=101325, carbonate=BASIS
    )


@pytest.mark.parametrize(
    "sulfate,solid,expected",
    [
        (0, 0.001, "outside_domain"),
        (9600, 0, "data_limited"),
        (9600, 0.001, "outside_domain"),
    ],
)
def test_d2_recipe_is_retained_but_chemistry_is_evaluated(sulfate, solid, expected):
    assay = BrineFeed(
        "synthetic D2 concentrate",
        {
            "Li": 380,
            "Na": 21607,
            "Ca": 960,
            "Mg": 140,
            "SO4": sulfate,
            "Ba": 0,
        },
        water_kg_per_l=0.95,
    )
    feed = prepare(assay)
    result = screen_receiver(
        feed, feed.liquid, solids=(SolidPhase("barite", solid, "imposed fixture"),)
    )
    assert result.native.disposition == "inside_domain"
    assert result.native.details["square_recipe"]
    assert result.native.details["fresh_li_mg_l"] == pytest.approx(380)
    assert result.disposition == expected
    if solid:
        assert any(
            check.quantity == "barite" and check.value == solid
            for check in result.checks
        )
    if sulfate:
        assert "SO4" in result.native.projection.omitted
        assert any(
            check.quantity == "SO4" and check.state == "data_limited"
            for check in result.checks
        )


@pytest.mark.parametrize(
    "value,units,expected",
    [
        (0, "mol/L", "data_limited"),
        (9600, "mol/L", "data_limited"),
        (9600, "mg/L", "inside_domain"),
        ((9500, 9700), "mg/L", "inside_domain"),
        ((0, 9500), "mg/L", "data_limited"),
    ],
)
def test_d2_sulfate_evidence_is_bound_to_delivered_concentration(
    value, units, expected
):
    feed = prepare(
        BrineFeed(
            "synthetic D2 concentrate",
            {
                "Li": 380,
                "Na": 21607,
                "Ca": 960,
                "Mg": 140,
                "SO4": 9600,
                "Ba": 0,
            },
            water_kg_per_l=0.95,
        )
    )
    outlet = feed.liquid.record()
    conditions = {
        "salinity": (outlet["represented_tds_mg_l"], "mg/L"),
        "temperature": (25, "degC"),
        "pressure": (101325, "Pa absolute"),
        "pH": (6.2, "pH"),
    } | {e: (n, "mol/L") for e, n in outlet["mol_l"].items()}
    conditions["SO4"] = value, units
    checks = tuple(
        ChemistryCheck(q, n, u, "pass", "fixture evidence", "receiver coverage")
        for q, (n, u) in conditions.items()
    )
    result = screen_receiver(feed, feed.liquid, chemistry_evidence=checks)
    assert result.native.disposition == "inside_domain"
    assert result.disposition == expected


@pytest.mark.parametrize("flow_l_h", [1.0, 23.0])
def test_d2_closed_range_endpoint_is_invariant_to_throughput_roundoff(flow_l_h):
    assay = BrineFeed(
        "synthetic D2 concentrate",
        {
            "Li": 380,
            "Na": 21607,
            "Ca": 960,
            "Mg": 140,
            "SO4": 9600,
            "Ba": 0,
        },
        water_kg_per_l=0.95,
    )
    feed = prepare_feed(
        assay, flow_l_h, temperature_c=25, pressure_pa=101325, carbonate=BASIS
    )
    outlet = feed.liquid.record()
    conditions = {
        "salinity": (outlet["represented_tds_mg_l"], "mg/L"),
        "temperature": (25, "degC"),
        "pressure": (101325, "Pa absolute"),
        "pH": (6.2, "pH"),
    } | {e: (n, "mol/L") for e, n in outlet["mol_l"].items()}
    conditions["SO4"] = (0, 9600), "mg/L"
    checks = tuple(
        ChemistryCheck(q, n, u, "pass", "fixture evidence", "receiver coverage")
        for q, (n, u) in conditions.items()
    )
    result = screen_receiver(feed, feed.liquid, chemistry_evidence=checks)
    assert result.native.disposition == "inside_domain"
    assert result.disposition == "inside_domain"


def test_source_and_modeled_records_are_separate():
    assay = BrineFeed.from_site("115557")
    feed = prepare(assay)
    outlet = replace(
        feed.liquid,
        name="synthetic Wolfcamp concentrate",
        volume_l_h=30 / 380,
        derivation="complete retention synthetic concentration",
        quantity_state="imposed_scenario",
    )
    result = screen_receiver(feed, outlet)
    assert result.feed.source is assay
    stored = json.loads(json.dumps(result.record(), allow_nan=False))
    assert stored["native"]["details"]["fresh_li_mg_l"] == pytest.approx(380)
    assert set(stored["native_input"]).isdisjoint({"assay", "measured_pH"})
    assert stored["outlet"]["carbonate"]["ph"] == 6.2
    assert stored["outlet"]["mg_l"]["SO4"] == pytest.approx(2280)
    assert stored["source"]["source"]["row"]["IDUSGS"] == "115557"
    assert stored["source"]["source"]["row"]["PH"] == "7.4"
    assert stored["source"]["source"]["row"] == assay.source.row
    assert stored["source"]["ph"] == 7.4
    assert stored["source"]["ions_mg_l"]["Li"] == 30
    assert stored["source"]["ions_mg_l"]["SO4"] == 180
    assert (
        stored["source"]["states"]["DIC"]
        == stored["source"]["states"]["Br"]
        == "not_reported"
    )
    assert stored["outlet"]["analyte_derivations"]["Li"]["state"] == "imposed_scenario"
    assert stored["native"]["projection"]["water_basis"] == "physical assay"
    carbonation = stored["other_receivers"]["carbonation"]
    assert "SO4" in carbonation["details"]["unsupported_species"]
    assert "H" in carbonation["missing_analytes"]
    assert stored["other_receivers"]["adsorption"]["disposition"] == "pending"

    source = replace(assay.source, row=assay.source.row | {"Br": "<0.25", "B": "0"})
    fixture = replace(
        assay,
        name="Wolfcamp-derived censored/zero fixture",
        below_detection={"Br": 0.25},
        ions_mg_l=assay.ions_mg_l | {"B": 0.0},
        source=source,
    )
    derived = prepare(fixture)
    retained = json.loads(
        json.dumps(screen_receiver(derived, derived.liquid).record(), allow_nan=False)
    )
    states = retained["source"]["states"]
    assert (states["Br"], states["B"], states["DIC"]) == (
        "below_detection",
        "measured",
        "not_reported",
    )
    assert retained["source"]["below_detection"]["Br"] == 0.25
    assert retained["source"]["source"]["row"]["Br"] == "<0.25"
    assert retained["outlet"]["mg_l"]["B"] == 0
    assert "Br" not in retained["outlet"]["mg_l"]


def test_unchecked_charge_cannot_enter_receiver():
    feed = prepare(BrineFeed.from_site("115557"))
    unbalanced = replace(feed.liquid, mol_h=feed.liquid.mol_h | {"Cl": 0.5})
    result = screen_receiver(feed, unbalanced)
    assert result.native is None and result.disposition == "data_limited"


def test_measured_bicarbonate_is_part_of_total_dic_once():
    assay = BrineFeed(
        "DIC and bicarbonate",
        {
            "Li": 380,
            "Na": 21607,
            "Ca": 960,
            "Mg": 140,
            "HCO3": MASS_G_MOL["HCO3"],
        },
        water_kg_per_l=0.95,
        dic_mg_c_l=2 * MASS_G_MOL["C"],
    )
    carbonate = CarbonateBasis("dic", 6.2, "imposed fixture")
    feed = prepare_feed(
        assay, 1.0, temperature_c=25, pressure_pa=101325, carbonate=carbonate
    )
    assert feed.closure.closed_mol_l["CO2"] == pytest.approx(0.002)
    assert feed.liquid.mol_l["CO2"] == pytest.approx(0.001)
    assert feed.liquid.mol_l["HCO3"] == pytest.approx(0.001)
    assert feed.liquid.record()["dic_mg_c_l"] == pytest.approx(assay.dic_mg_c_l)
    assert feed.inlet_record()["post_charge_closure_adjustments_mol_l"][
        "CO2"
    ] == pytest.approx(-0.001)


def test_component_charge_requires_declared_neutrals():
    feed = prepare(BrineFeed.from_site("MS2"))
    liquid = feed.liquid
    for e in ("H2O", "CO2", "B"):
        assert liquid.component_charge[e] == 0
        charges = dict(liquid.component_charge)
        del charges[e]
        with pytest.raises(ValueError, match=e):
            replace(liquid, component_charge=charges).record()
    with pytest.raises(ValueError, match="unknown"):
        charge_record({"unknown": 0.0})
