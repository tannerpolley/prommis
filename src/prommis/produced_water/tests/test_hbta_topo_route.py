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
from copy import deepcopy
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
from prommis.produced_water.process.plant_duties import (
    UTILITY_UNITS,
    conditioning_purchases,
    merge_purchases,
    value_unit,
)
from prommis.produced_water.process.routes import MaterialApplicabilityError
from prommis.produced_water.process.waters import WATER_MOLAR_MASS_KG, BrineFeed
from prommis.produced_water.process.whole_process import qualify_liquor
from prommis.produced_water.produced_water_flowsheet import build_upstream


@pytest.mark.unit
def test_screen_keeps_actual_and_nominal_water():
    feed = BrineFeed.from_site("MS2")
    assert hbta.HBTATOPORoute().screen(feed).disposition == "data_limited"
    route = hbta.HBTATOPORoute(replay=hbta.REPLAY)
    assessment = route.screen(feed)
    assert assessment.disposition == "exploratory"
    projection = route.project(feed)
    assert assessment.details["projection_basis"] == "retained washed reference"
    assert projection.feed_mol_l["Li"] == pytest.approx(168 / 6941)
    assert projection.feed_water_mol_l == pytest.approx(0.905 / WATER_MOLAR_MASS_KG)
    assert projection.conditioning["conditioned"]["Sr"] > 0
    assert "Sr" in projection.omitted
    assert (
        projection.conditioning["conditioned_actual_water"]["water"]
        != projection.model_mol_l["water"]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "case",
    (
        "hardness",
        "water",
        "assay",
        "stages",
        "moisture",
        "wash_volumes",
        "soda_multiple",
    ),
)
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
        recipe = replace(recipe, **{case: 4})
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


@pytest.mark.unit
@pytest.mark.parametrize("ratio", (0.719, 0.72, 0.721))
def test_post_solve_loading_limit(ratio):
    route = hbta.HBTATOPORoute(replay=hbta.REPLAY)
    assessment = route.screen(BrineFeed.from_site("MS2"))
    # TOPO limits the formulated pair. The loaded outlet alone would pass.
    stages = {1: 0.0212, 2: ratio * 0.1, 3: 0.012}
    if ratio > 0.72:
        with pytest.raises(MaterialApplicabilityError) as error:
            hbta.check_loading(assessment, stages, 0.2, 0.1)
        result = error.value.applicability
        assert result.disposition == "outside_domain"
        assert result.partial_result == stages
    else:
        result = hbta.check_loading(assessment, stages, 0.2, 0.1)
        assert result.disposition == "exploratory"
    assert result.details["controlling_stage"] == 2
    assert result.details["stage_li_per_pair"][2] == pytest.approx(ratio)
    assert result.checks[-1].upper == pytest.approx(0.072)


@pytest.mark.component
@pytest.mark.parametrize("fraction", (0.0, 0.4))
def test_live_cascade_and_public_handoff(fraction, record_property):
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
    feed = BrineFeed.from_site("MS2")
    prices = {"TOPO": 200.0, "softening_sludge": 0.10, "NaOH": 0.570}
    if fraction:
        with pytest.raises(MaterialApplicabilityError) as error:
            build_upstream(
                model,
                brine=feed,
                route=route,
                capacity_m3_h=raw_l_h / 1000,
                conditioning_options=dict(
                    qualification=qualification,
                    period_h=8.0,
                    requested_offtake_m3=5.0,
                    unit_value_usd_m3=2.50,
                    host_paid=True,
                ),
                objective_inputs={"unit_prices": prices},
            )
        assert error.value.applicability.disposition == "data_limited"
        assert error.value.applicability.missing_analytes == ("recovered_acid_water",)
        recovery = model.recovery
        handoff = model.feed_handoff
        _assert_qualified_host_reuse(model.water_service, qualification)
        assert conditioning_purchases(handoff) == ({}, 0.0)
    else:
        recovery = route.build(model, feed, raw_l_h=raw_l_h, unit_prices=prices)
        _assert_plant_accounts(recovery, model.feed_handoff)
        _assert_washed_admission(route, model.feed_handoff)
    assert value(recovery.costing.purchases["saponification_NaOH"].price) == 0.570
    assert model.water_service["treatment_prices_usd_kg"]["softening_NaOH"] == 0.570
    assert recovery.applicability.disposition == "exploratory"
    details = recovery.applicability.details
    assert details["solvent_makeup_economics"] == "data_limited"
    with pytest.raises(
        MaterialApplicabilityError, match="Incomplete solvent loss"
    ) as error:
        recovery.initialize()
    assert error.value.applicability.disposition == "data_limited"
    assert details["projection_basis"] == "live washed extraction feed"
    assert details["stage_li_per_pair"][1] == pytest.approx(0.212, abs=0.0005)
    assert abs(details["washed_charge_eq_per_raw_l"]) <= 1e-9
    assert abs(details["extraction_charge_change_eq_per_raw_l"]) <= 1e-12
    assert max(model.hbta_stage_balance_mol_per_raw_l.values()) <= 1e-9
    assert model.softening["wet_sludge_kg"] == pytest.approx(0.30257, abs=5e-6)
    assert not {"sludge", "softening_wash_water"} & recovery.duties.keys()
    assert not any(k.startswith("softening_") for k in recovery.costing.purchases)
    assert_units_consistent(model)
    fs = model.fs.hbta_recovery
    assert value(fs.li_extraction_fraction) == pytest.approx(
        0.95761003, abs=1e-6, rel=0
    )
    assert value(fs.hbta_dissolved_loss_fraction) == pytest.approx(
        0.03760626, abs=1e-6, rel=0
    )
    assert max(model.hbta_stage_errors_mol_l.values()) <= 1e-9

    for name, result in {
        "li_extraction_fraction": value(fs.li_extraction_fraction),
        "hbta_loss_fraction": value(fs.hbta_dissolved_loss_fraction),
        "stage_balance_mol_raw_l": model.hbta_stage_balance_mol_per_raw_l,
        "stage_species_error_mol_l": model.hbta_stage_errors_mol_l,
        "charge_change_eq_raw_l": details["extraction_charge_change_eq_per_raw_l"],
        "charge_eq_raw_l": details["washed_charge_eq_per_raw_l"],
        "li_per_pair": details["stage_li_per_pair"],
        "treatment_kg": model.water_service["gross_treatment_kg"],
        "treatment_usd": model.water_service["gross_treatment_usd"],
        "wash_water_mol": model.water_service["wash_water_mol"],
    }.items():
        record_property(name, result)
    liquor = recovery.liquor
    assert liquor.raw_l_h == raw_l_h
    assert liquor.unquantified == ("recovered_acid_water",)
    assert value(
        recovery.duties["strip_gross_hcl"].quantity
    ) / raw_l_h == pytest.approx(0.25381 * (1 - fraction), abs=5e-6)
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
    assert value(liquor.species_mol_h["Li"]) == pytest.approx(
        0.855 * loaded_li, rel=1e-12
    )
    saponified = value(recovery.duties["saponification_naoh"].quantity)
    assert saponified == pytest.approx(
        raw_l_h * (1 - fraction) * 1.0152302490599412 * 0.07
    )
    assert value(regeneration["reaction_water"]) == pytest.approx(saponified)
    assert loaded_li / raw_l_h == pytest.approx(
        (1 - fraction) * 0.022471770968697066 * 0.95761003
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


def _assert_washed_admission(route, handoff):
    liquid = handoff.liquid
    for e, expected in {
        "Ca": 8.386552325492568e-7,
        "Mg": 1.196393701725285e-6,
        "Li": 0.022471770968697066,
        "Na": 5.006572604204833,
    }.items():
        assert liquid.mol_h[e] / handoff.raw_l_h == pytest.approx(
            expected, abs=1e-9, rel=0
        )
    for changed in (
        replace(liquid, mol_h=liquid.mol_h | {"Ca": liquid.mol_h["Ca"] + 1e-5}),
        replace(liquid, component_charge=liquid.component_charge | {"C": 0}),
        replace(liquid, volume_l_h=liquid.volume_l_h + 0.01),
        replace(liquid, carbonate=replace(liquid.carbonate, ph=5.78)),
        replace(liquid, solvent_water_mol_h=liquid.solvent_water_mol_h + 0.1),
    ):
        with pytest.raises(MaterialApplicabilityError) as error:
            route.admit(replace(handoff, liquid=changed))
        assert error.value.applicability.disposition == "outside_domain"
    missing = replace(liquid, solvent_water_mol_h=None)
    with pytest.raises(MaterialApplicabilityError) as error:
        route.admit(replace(handoff, liquid=missing))
    assert error.value.applicability.disposition == "data_limited"
    changed = deepcopy(handoff)
    changed.treatment_accounts["washed"]["reagent_mol"]["Na2CO3"] += 1e-6
    with pytest.raises(MaterialApplicabilityError, match="Na2CO3"):
        route.admit(changed)
    admission = route.admit(handoff)
    with pytest.raises(MaterialApplicabilityError, match="stale"):
        route.build(ConcreteModel(), replace(admission, accepted_inputs={}))


def _assert_plant_accounts(recovery, handoff):
    service = handoff.treatment_accounts["water_service"]
    conditioning, wash = conditioning_purchases(handoff)
    assert wash == pytest.approx(
        1234.5 * 10.748955329131519 * WATER_MOLAR_MASS_KG / 1000
    )
    purchases = merge_purchases(conditioning, recovery.costing.purchases, {})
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
        1234.5 * 0.101523 / 1000,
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
