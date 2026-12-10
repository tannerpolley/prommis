#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Native HBTA/TOPO route screening and end-to-end MS-2 recovery checks."""

import math
import subprocess
import sys
from dataclasses import replace

from pyomo.environ import (
    ConcreteModel,
    SolverFactory,
    TransformationFactory,
    units,
    value,
)
from pyomo.network import Arc
from pyomo.util.calc_var_value import calculate_variable_from_constraint
from pyomo.util.check_units import assert_units_consistent

from idaes.models.unit_models import Translator

import pytest

from prommis.produced_water.extraction import hbta_topo_route as hbta
from prommis.produced_water.process.plant_duties import UTILITY_UNITS, value_unit
from prommis.produced_water.process.routes import MaterialApplicabilityError
from prommis.produced_water.process.waters import WATER_MOLAR_MASS_KG, BrineFeed
from prommis.produced_water.process.whole_process import qualify_liquor


@pytest.mark.unit
def test_screen_keeps_actual_and_nominal_water():
    feed = BrineFeed.from_site("MS2")
    route = hbta.HBTATOPORoute(replay=hbta.REPLAY)
    assessment = route.screen(feed)
    assert assessment.disposition == "exploratory"
    projection = route.project(feed)
    assert projection.feed_mol_l["Li"] == pytest.approx(168 / 6941)
    assert projection.feed_water_mol_l == pytest.approx(0.905 / WATER_MOLAR_MASS_KG)
    assert projection.conditioning["conditioned"]["Sr"] > 0
    assert "Sr" in projection.omitted
    assert (
        projection.conditioning["conditioned_actual_water"]["water"]
        != projection.model_mol_l["water"]
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", ("hardness", "water", "assay", "stages"))
def test_blockers_precede_equilibrium_and_conditioning(case, monkeypatch):
    feed = BrineFeed.from_site("MS2")
    recipe = hbta.REFERENCE_RECIPE
    if case == "hardness":
        feed = replace(
            feed, ions_mg_l={k: n for k, n in feed.ions_mg_l.items() if k != "Ca"}
        )
    elif case == "water":
        feed = replace(feed, specific_gravity=None, water_kg_per_l=None)
    elif case == "assay":
        feed = replace(feed, ions_mg_l=dict(feed.ions_mg_l, Li=169))
    else:
        recipe = replace(recipe, stages=4)
    route = hbta.HBTATOPORoute(replay=hbta.REPLAY, recipe=recipe)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Blocked feed reached optional dependencies")

    monkeypatch.setattr(hbta, "import_module", unexpected)
    result = route.screen(feed)
    assert result.disposition == (
        "data_limited" if case in ("water", "hardness") else "outside_domain"
    )
    assert result.details["reported_ions_mg_l"] == feed.ions_mg_l
    with pytest.raises(MaterialApplicabilityError) as error:
        route.build(ConcreteModel(), feed, raw_l_h=1234.5)
    assert error.value.applicability == result


@pytest.mark.unit
def test_unavailable_conditioning_record(tmp_path, monkeypatch):
    path = tmp_path / "conditioned.json"
    monkeypatch.setattr(hbta, "WASHED_RECORD", path)
    route = hbta.HBTATOPORoute(replay=hbta.REPLAY)
    feed = BrineFeed.from_site("MS2")
    for contents in (None, "[]", '{"feed_l": 1.01523}'):
        if contents is not None:
            path.write_text(contents, encoding="utf-8")
        assessment = route.screen(feed)
        assert assessment.disposition == "data_limited"
        assert assessment.projection is None


@pytest.mark.unit
def test_optional_packages_are_lazy():
    script = """
import sys

class BlockOptional:
    def find_spec(self, fullname, *_):
        if fullname.split(".")[0] in {"epcsaft", "epcsaft_pse", "reaktoro", "watertap"}:
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, BlockOptional())
from pyomo.environ import ConcreteModel
from prommis.produced_water.extraction.hbta_topo_route import HBTATOPORoute, REPLAY
from prommis.produced_water.process.waters import BrineFeed

route = HBTATOPORoute(replay=REPLAY)
feed = BrineFeed.from_site("MS2")
assert route.screen(feed).disposition == "exploratory"
model = ConcreteModel()
try:
    route.build(model, feed, raw_l_h=1)
except ModuleNotFoundError as error:
    assert error.name == "epcsaft"
    assert "requires ePC-SAFT" in str(error)
    assert not hasattr(model, "fs")
else:
    raise AssertionError("The unavailable equilibrium package was accepted")
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.component
@pytest.mark.parametrize("fraction", (0.0, 0.4))
def test_live_cascade_and_public_handoff(fraction):
    for package in ("epcsaft", "reaktoro", "watertap"):
        pytest.importorskip(package)
    if not SolverFactory("ipopt").available(exception_flag=False):
        pytest.skip("IPOPT is required for the fixed-recipe cascade")
    raw_l_h = 1234.5
    model = ConcreteModel()
    route = hbta.HBTATOPORoute(replay=hbta.REPLAY, service_fraction=fraction)
    qualification = {
        "passed": True,
        "receiving_use": "industrial reuse",
        "quality_evidence": "receiving-use assay",
    }
    recovery = route.build(
        model,
        BrineFeed.from_site("MS2"),
        raw_l_h=raw_l_h,
        unit_prices={"TOPO": 200.0, "softening_sludge": 0.10},
        **(
            dict(
                qualification=qualification,
                period_h=8.0,
                requested_offtake_m3=5.0,
                unit_value_usd_m3=2.50,
                host_paid=True,
            )
            if fraction
            else {}
        ),
    )
    if fraction:
        _assert_qualified_host_reuse(model.water_service, qualification)
    else:
        _assert_plant_accounts(recovery, model.water_service)
    assert_units_consistent(model)
    fs = model.fs.hbta_recovery
    assert value(fs.li_extraction_fraction) == pytest.approx(
        0.95761003, abs=1e-6, rel=0
    )
    assert value(fs.hbta_dissolved_loss_fraction) == pytest.approx(
        0.03760626, abs=1e-6, rel=0
    )
    assert max(model.hbta_stage_errors_mol_l.values()) <= 1e-9

    liquor = recovery.liquor
    assert liquor.raw_l_h == raw_l_h
    assert (liquor.temperature_k, liquor.pressure_pa) == (298.15, 101325.0)
    for e, expected in {
        "H": 0.02308,
        "Cl": 0.04605,
        "Li": 0.01840,
        "Na": 0.00456,
    }.items():
        hourly = value(liquor.species_mol_h[e])
        assert round(hourly / (raw_l_h * (1 - fraction)), 5) == expected
        gross = recovery.side_streams["strip_to_acid_recovery"].components
        recovered = recovery.side_streams["recovered_hcl"].components
        assert hourly == pytest.approx(
            value(gross[e] - recovered[e]), abs=raw_l_h * 1e-12, rel=0
        )
    ions = {e: value(n) / raw_l_h for e, n in liquor.species_mol_h.items()}
    assert abs(math.fsum([ions["Li"], ions["Na"], ions["H"], -ions["Cl"]])) <= 1e-12
    assert (
        round(
            value(liquor.water_mol_h)
            * WATER_MOLAR_MASS_KG
            / (raw_l_h * (1 - fraction)),
            5,
        )
        == 0.10152
    )
    assert fs.strip_liquid.feed.source is fs.acid_recovery.liquor
    strip = recovery.side_streams["strip_to_acid_recovery"].components
    acid = recovery.side_streams["recovered_hcl"].components
    assert value(acid["H"]) == pytest.approx(0.9 * value(strip["H"]), rel=1e-12)
    assert value(acid["Cl"]) == pytest.approx(value(acid["H"]), rel=1e-12)
    dissolved = value(recovery.side_streams["raffinate"].components["BTA"])
    entrained = value(recovery.side_streams["organic_entrainment"].components["HBTA"])
    purged = value(recovery.side_streams["organic_purge"].components["HBTA"])
    assert value(recovery.duties["HBTA_makeup"].quantity) == pytest.approx(
        (dissolved + entrained + purged) * 0.216157, rel=1e-12
    )
    scrub = recovery.side_streams["scrub_waste"].components
    regeneration = recovery.side_streams["regeneration_discharge"].components
    loaded_li = (
        value(model.fs.stage[1].outlet["lithium-carrier"])
        * raw_l_h
        * value(model.fs.washed_feed_l_per_raw_l)
    )
    assert loaded_li == pytest.approx(
        value(strip["Li"] + scrub["Li"] + regeneration["Li"]), rel=1e-12
    )
    result = qualify_liquor(liquor, {"concentrate_li_mol_kg": 1})
    assert result.disposition == "data_limited"
    assert result.missing_analytes == ("recovered_acid_water",)
    for e in ("Ca", "Mg", "Sr", "Ba"):
        assert value(
            recovery.side_streams["raffinate"].components[e]
        ) / raw_l_h == pytest.approx(
            model.water_allocation["sx"]["aqueous_mol"][e], rel=1e-15, abs=0
        )
    if fraction:
        assert not any(k.startswith("softening_") for k in recovery.costing.purchases)
        assert value(recovery.duties["sludge"].quantity) == pytest.approx(
            373.522, rel=1e-5
        )
        assert value(recovery.duties["fresh_water"].quantity) == pytest.approx(
            0.075198, rel=1e-5
        )
    _assert_strip_boundary(model.fs, recovery)


def _assert_qualified_host_reuse(service, qualification):
    # The retained washed volume is 1.01523 L/raw L, of which 40% goes to reuse.
    available_m3 = 1.01523 * 0.40 * 1234.5 * 8 / 1000
    assert service["period_h"] == 8
    assert service["receiving_use_qualification"] == qualification
    assert service["treatment_payer"] == "host"
    assert service["qualified_m3"] == pytest.approx(available_m3, abs=2e-5)
    assert service["requested_eligible_offtake_m3"] == 5
    assert service["credited_m3"] == pytest.approx(available_m3, abs=2e-5)
    assert service["credit_usd"] == pytest.approx(available_m3 * 2.50, abs=5e-5)
    assert service["gross_treatment_kg"]["sludge"] == pytest.approx(
        373.522 * 8, rel=1e-5
    )


def _assert_plant_accounts(recovery, service):
    purchases = recovery.costing.purchases
    assert purchases.keys() == {
        "HBTA",
        "TOPO",
        "diluent",
        "softening_NaOH",
        "softening_Na2CO3",
        "softening_HCl31",
        "softening_sludge",
        "scrub_HCl31",
        "strip_HCl31",
        "saponification_NaOH",
    }
    assert value(
        units.convert(purchases["HBTA"].rate, to_units=units.kg / units.hr)
    ) == pytest.approx(1.27951, rel=1e-5)
    sludge = purchases["softening_sludge"]
    assert sludge.classification == "waste"
    assert value(
        units.convert(sludge.rate, to_units=units.kg / units.hr)
    ) == pytest.approx(373.522, rel=1e-5)
    assert value(sludge.price) == 0.10
    assert (
        math.fsum(
            value(p.rate * p.price)
            for k, p in purchases.items()
            if k.startswith("softening_")
        )
        == service["gross_treatment_usd"]
    )
    assert purchases["HBTA"].price is None
    assert value(purchases["TOPO"].price) == 200.0
    fill = recovery.costing.first_fill
    assert fill.keys() == {"HBTA", "TOPO", "diluent"}
    assert value(fill["HBTA"].mass_kg) == pytest.approx(59.6149, rel=1e-5)
    assert fill["HBTA"].price_usd_kg is None
    assert fill["TOPO"].price_usd_kg == 200.0
    utilities = {
        k: value(value_unit(recovery.duties[k], unit))
        for k, unit in UTILITY_UNITS.items()
    }
    assert utilities["power"] == pytest.approx(
        sum(
            value(duty.quantity)
            for k, duty in recovery.duties.items()
            if k.endswith("_contact_power")
        )
    )
    assert utilities["power"] > 0
    assert utilities["heat"] == 0
    assert utilities["fresh_water"] == pytest.approx(
        1234.5 * (0.101523 + 10.748955329131519 * WATER_MOLAR_MASS_KG) / 1000,
        rel=1e-5,
    )


def _assert_strip_boundary(fs, recovery):
    outlet = fs.strip_liquid.outlet
    assert outlet is recovery.liquor_port
    assert outlet is fs.hbta_recovery.strip_liquid.outlet
    properties = fs.hbta_recovery.handoff_properties
    fs.receiver = Translator(
        inlet_property_package=properties, outlet_property_package=properties
    )
    fs.strip_handoff = Arc(source=outlet, destination=fs.receiver.inlet)
    TransformationFactory("network.expand_arcs").apply_to(fs)
    equalities = fs.strip_handoff.expanded_block.flow_mol_comp_equality
    liquor = recovery.liquor
    expected = dict(liquor.species_mol_h, H2O=liquor.water_mol_h)
    assert set(properties.component_list) == expected.keys()
    for species, hourly in expected.items():
        received = fs.receiver.inlet.flow_mol_comp[0, species]
        calculate_variable_from_constraint(received, equalities[0, species])
        assert value(received) == value(hourly)
