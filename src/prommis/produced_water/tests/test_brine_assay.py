#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Assay provenance and charge closure on the retained raw-litre basis."""

from dataclasses import replace

import pytest

from prommis.produced_water.process import waters
from prommis.produced_water.produced_water_flowsheet import BrineFeed

# Closed mol/L from the retained converter before separating assay and closure.
# The tables provide no Br or B measurement for Wolfcamp.
CLOSED = {
    "MarsHill": {
        "Li": 0.060942227344763004,
        "Na": 3.153572453870847,
        "K": 0.18159357312210503,
        "Ca": 0.7310379241516967,
        "Mg": 0.09228553795515326,
        "Sr": 0.025770372061173247,
        "Ba": 0.00035680477681497124,
        "Cl": 5.039267659063642,
        "Br": 0.05351421706047257,
        "SO4": 0.0011138280516386767,
    },
    "MS2": {
        "Li": 0.024204005186572543,
        "Na": 2.7881930247327076,
        "K": 0.058826087067724166,
        "Ca": 0.9206586826347305,
        "Mg": 0.13618596996502777,
        "Sr": 0.022141063684090388,
        "Ba": 6.109371586688997e-05,
        "Cl": 4.991695452599045,
        "Br": 0.033790548658390075,
        "SO4": 0.0019153678645001543,
        "B": 0.0150786308973173,
        "CO2": 0.001549400138205493,
    },
    "Westmoreland": {
        "Li": 0.01685636075493445,
        "Na": 0.7046603276235548,
        "Ca": 0.07435129740518963,
        "Mg": 0.00872248508537338,
        "Sr": 0.011869436201780416,
        "Ba": 0.008519624262724823,
        "Cl": 0.9258642805761708,
        "Br": 0.002578093712454946,
    },
    "115557": {
        "Li": 0.004322143783316525,
        "Na": 0.9398515863556882,
        "K": 0.0074683554016415025,
        "Ca": 0.023952095808383235,
        "Mg": 0.005760131660152232,
        "Sr": 0.004599406528189911,
        "Ba": 2.621422850069176e-05,
        "Cl": 1.0030483016260994,
        "SO4": 0.0018737294326631943,
        "HCO3": 0.013522021499672689,
    },
}


@pytest.mark.unit
@pytest.mark.parametrize(
    "alias,identity",
    [("MarsHill", "17258"), ("MS2", "MS-2"), ("BR2", "BR-2"), ("Westmoreland", "164")],
)
def test_alias_and_id(alias, identity):
    assay = BrineFeed.from_site(alias)
    by_id = BrineFeed.from_site(identity)
    assert replace(assay, name=identity) == by_id
    assert waters.charge_closure(assay) == waters.charge_closure(by_id)
    raw_alias, raw_id = waters.raw_feed(alias), waters.raw_feed(identity)
    assert raw_alias["mol"] == raw_id["mol"]
    assert raw_alias["labels"] == raw_id["labels"]
    assert raw_alias["source_locator"] == raw_id["source_locator"]


@pytest.mark.unit
@pytest.mark.parametrize("site,expected", CLOSED.items())
def test_full_closed_inventory(site, expected):
    raw = waters.raw_feed(site)
    ledger = raw["charge_closure"]
    assert raw["mol"] == pytest.approx(expected, rel=1e-12, abs=0)
    assert ledger.closed_mol_l == pytest.approx(expected, rel=1e-12, abs=0)
    assert ledger.cation_eq_l == pytest.approx(ledger.anion_eq_l, rel=1e-12, abs=0)


@pytest.mark.unit
def test_reported_assay_and_temperature_provenance():
    mars = BrineFeed.from_site()
    ledger = waters.charge_closure(mars)
    assert mars.ions_mg_l["Cl"] == 176679.0
    assert ledger.adjustment_mol_l == pytest.approx(0.055797, abs=5e-7)
    assert ledger.adjustment_percent_anion_eq == pytest.approx(1.107, abs=5e-4)
    assert mars.water_kg_per_l == pytest.approx(0.899109)
    assert mars.water_basis == "SG - TDS/1e6"
    assert mars.source.row["TEMP"] == "201.2"
    assert mars.source.units["TEMP"] == "degF"
    assert mars.source.temperature_basis == "database_reported_with_fallback"
    assert "TEMP, PHT, CONDT, RESIST" in mars.source.temperature_definition
    assert mars.temperature_c == 94.0
    assert waters.raw_feed("17258")["T_C"] == 94.0

    ms2 = BrineFeed.from_site("MS-2")
    assert ms2.dic_mg_c_l == 18.61
    assert ms2.ph == 5.77
    assert ms2.temperature_c == 61.67
    assert ms2.source.units["TEMP"] == "degC"
    assert ms2.source.temperature_basis == "field_brine"
    assert waters.raw_feed("MS-2")["T_C"] == 61.67

    west = BrineFeed.from_site("Westmoreland")
    assert west.temperature_c is None
    assert west.ions_mg_l["Ba"] == 1170.0
    assert west.state("K") == "not_reported"
    ledger = waters.charge_closure(west)
    assert "K" not in west.ions_mg_l and "K" not in ledger.closed_mol_l
    assert ledger.adjustment_percent_anion_eq == pytest.approx(13.15, abs=0.005)
    assert ledger.large

    wolf = BrineFeed.from_site("115557")
    assert wolf.ions_mg_l["HCO3"] == 825.109
    assert wolf.ions_mg_l["SO4"] == 180.0
    assert wolf.state("Br") == "not_reported"
    assert wolf.ph == 7.4


@pytest.mark.unit
def test_censoring_sentinel_and_measured_zero():
    assay = waters.site_assay("ST-1")
    ledger = waters.charge_closure(assay)
    assert assay.state("SO4") == "below_detection"
    assert assay.below_detection["SO4"] == 17.9
    assert ledger.excluded["SO4"] == "below_detection"
    assert "SO4" not in ledger.reported_mol_l and "SO4" not in ledger.closed_mol_l
    dm = waters.site_assay("DM-5-DUP")
    assert dm.source.row["TEMP"] == "-9999.0"
    assert float(dm.source.row["PHT"]) > 0
    assert dm.temperature_c is None
    assert "T_C" not in waters.raw_feed("DM-5-DUP")

    measured = BrineFeed(
        "Measured zero", {"Li": 15.0, "Na": 20.0, "Ca": 0.0, "Mg": 0.0, "K": 0.0}
    )
    raw = measured.to_raw_feed()
    assert raw["assay"] is measured
    assert measured.state("K") == "measured"
    assert raw["mol"]["K"] == 0.0
    assert "Cl" not in raw["charge_closure"].reported_mol_l
    assert not raw["charge_closure"].balancing_ion_reported
    with pytest.raises(ValueError, match="two states"):
        replace(measured, below_detection={"K": 1.0})


@pytest.mark.unit
def test_multivalent_charge_closure_uses_equivalents():
    # 0.118 eq/L Na+ vs 0.100 eq/L Cl- + 0.010 eq/L SO4^2- (0.110 eq/L anions).
    # Adding 0.004 mol/L SO4^2- supplies 0.008 eq/L, or 7.2727% of reported anions.
    assay = BrineFeed(
        "Multivalent closure",
        {
            "Li": 0.0,
            "Na": 0.118 * 1000.0 * waters.MOLAR_MASS["Na"],
            "Ca": 0.0,
            "Mg": 0.0,
            "Cl": 0.100 * 1000.0 * waters.MOLAR_MASS["Cl"],
            "SO4": 0.005 * 1000.0 * waters.MOLAR_MASS["SO4"],
        },
        close_with="SO4",
    )
    ledger = waters.charge_closure(assay)
    assert ledger.adjustment_mol_l == pytest.approx(0.004, rel=1e-12)
    assert ledger.adjustment_percent_anion_eq == pytest.approx(
        100.0 * 0.008 / 0.110, rel=1e-12
    )
    assert ledger.large
    assert "large charge-closure adjustment" in assay.to_raw_feed()["labels"]
