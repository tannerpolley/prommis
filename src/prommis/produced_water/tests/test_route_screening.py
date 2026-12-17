#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Recovery-route applicability and traceable D2EHDTPA/BuPhen model inputs."""

import subprocess
import sys
import warnings
from dataclasses import replace

import pytest

from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.process import feeds, waters

FIGIEL = "figiel-2025-chloride-activity-refit/2"
INTEGRATED = "lithium-extraction-aqueous-chlorides-option-1-primary/2"
DILUTE = {"Li": 10, "Na": 16200, "Ca": 2980, "Mg": 212}
RECYCLE = "Internal mixer-settler organic recycle"


@pytest.mark.unit
def test_water_and_chloride_equivalents():
    mars = plant.BrineFeed.from_site()
    nominal = feeds.D2Route().project(mars)
    measured = feeds.D2Route(physical_water=True).project(mars)
    held = feeds.D2Route(solvent="D2EHDTPA-Held").project(mars)

    assert nominal.water_basis == "nominal calibration"
    assert nominal.model_mol_l["water"] == 55.508
    assert nominal.feed_water_mol_l == pytest.approx(0.899109 / 0.018016)
    assert measured.water_basis == "physical assay"
    assert measured.model_mol_l["water"] == nominal.feed_water_mol_l
    assert nominal.adjustment_mol_l["water"] == pytest.approx(
        55.508 - 0.899109 / 0.018016
    )
    assert nominal.adjustment_mol_l["Cl"] == pytest.approx(
        4276 / 1000 / 79.904
        + 2 * (107 / 1000 / 96.06509715981777 - 49 / 1000 / 137.33),
        abs=1e-12,
    )
    sr = 2258 / 1000 / 87.62
    assert nominal.lumped == {"Sr": "Ca"}
    assert nominal.adjustment_mol_l["Sr"] == pytest.approx(-sr)
    assert nominal.adjustment_mol_l["Ca"] == pytest.approx(sr)
    assert held.lumped == {}
    assert held.model_mol_l["Sr"] == pytest.approx(sr)
    assert held.calibration["package"] == "held_explicit_sr"
    assert held.calibration["packet_id"] is None

    no_water = replace(mars, water_kg_per_l=None, water_basis=None)
    projection = feeds.D2Route().project(no_water)
    assert projection.feed_water_mol_l is None
    assert (
        "water" not in projection.feed_mol_l
        and "water" not in projection.adjustment_mol_l
    )
    with pytest.raises(ValueError, match="Physical extraction water requires"):
        feeds.D2Route(physical_water=True).project(no_water)
    rejected = feeds.D2Route(physical_water=True).screen(DILUTE)
    assert rejected.disposition == "outside_domain"
    assert rejected.projection is None
    assert any("water mass unavailable" in note for note in rejected.limitations)


@pytest.mark.unit
def test_projected_species_and_equilibrium_conditions():
    wolf = plant.BrineFeed.from_site("115557")
    changed = replace(wolf, ph=6.0, temperature_c=40.0)
    with pytest.warns(UserWarning, match=RECYCLE):
        (result,) = plant.screen_routes(wolf)
    with pytest.warns(UserWarning, match=RECYCLE):
        (changed_result,) = plant.screen_routes(changed)
    projection = result.projection
    assert changed.ph == 6.0 and changed.temperature_c == 40.0
    assert changed_result.projection == projection
    assert changed_result.details["square_recipe"] == result.details["square_recipe"]
    assert projection.calibration["temperature_K"] == 298.15
    assert projection.calibration["pressure_Pa"] == 101325.0
    assert projection.calibration["packet_id"] == INTEGRATED
    assert projection.calibration["packet_pressure_bounds_Pa"] == (100000.0, 100000.0)
    assert projection.calibration["packet_pressure_domain"] == "figiel-298-k-1-bar"
    assert projection.process_ph == 5.77
    assert "process assumption" in projection.process_ph_basis
    assert any(
        "101,325 Pa" in note and "100,000" in note for note in result.limitations
    )

    assert {"HCO3", "SO4"} <= set(projection.omitted)
    assert "Br" not in projection.omitted
    assert projection.adjustment_mol_l["Cl"] == pytest.approx(
        825.109 / 1000 / 61.01964857990889
        + 2 * (180 / 1000 / 96.06509715981777 - 3.6 / 1000 / 137.33),
        abs=1e-12,
    )
    ms2 = feeds.D2Route().project(plant.BrineFeed.from_site("MS2"))
    assert "CO2" in ms2.omitted
    west = feeds.D2Route().screen("164")
    assert "K" in west.projection.assumed_absent
    assert west.details["unrepresented_ions_mol_per_mol_li"]["Ba"] == pytest.approx(
        0.5054, abs=0.0001
    )


@pytest.mark.unit
def test_calibrated_lithium_floor_and_recycle_boundary():
    route = feeds.D2Route()
    with pytest.warns(UserWarning, match=RECYCLE):
        wolf = route.screen("115557")
    assert wolf.disposition == "inside_domain"
    assert wolf.assumptions["internal_organic_recycle_assumed"]
    options = wolf.details["adjustable"]
    assert options["inlet_mg_l"][0] == pytest.approx(13.882)
    assert options["fresh_mg_l"][0] == pytest.approx(11.56833, abs=5e-6)
    with pytest.warns(UserWarning, match=RECYCLE):
        floor = route.screen(DILUTE | {"Li": options["fresh_mg_l"][0]})
    assert floor.details["square_recipe"]["O_A"] == 0.15
    assert floor.details["square_recipe"]["S"] == 1.5
    below = route.screen(DILUTE | {"Li": 11.5})
    assert below.disposition == "outside_domain"
    assert below.details["square_recipe"] is None
    assert below.projection is not None

    once_through = replace(route, design_range={"bounds": {"O_A": (0.5, 2.0)}})
    limits = once_through.screen("Westmoreland").details["adjustable"]
    assert limits["inlet_mg_l"][0] == pytest.approx(46.27, abs=0.005)
    assert limits["fresh_mg_l"][0] == pytest.approx(38.56, abs=0.005)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        west = route.screen("Westmoreland")
        boundary = replace(route, design_point={"O_A": 0.5}).screen("Westmoreland")
    assert not any(RECYCLE in str(w.message) for w in caught)
    assert west.details["square_recipe"]["O_A"] == pytest.approx(0.6068, abs=0.00005)
    assert not west.assumptions["internal_organic_recycle_assumed"]
    assert not boundary.assumptions["internal_organic_recycle_assumed"]
    with pytest.warns(UserWarning, match=RECYCLE):
        below_boundary = replace(route, design_point={"O_A": 0.499}).screen(
            "Westmoreland"
        )
    assert below_boundary.assumptions["internal_organic_recycle_assumed"]
    with pytest.warns(UserWarning, match=RECYCLE):
        expanded = replace(route, design_range={"sites_mol_l": (0.010, 0.060)}).screen(
            DILUTE | {"Li": 8}
        )
    assert expanded.disposition == "exploratory"
    assert expanded.details["design_range_extrapolated"]


@pytest.mark.unit
def test_stage_admission_and_explicit_ranges():
    route = feeds.D2Route(stages=5)
    assert route.screen("MarsHill").disposition == "inside_domain"
    rejected = replace(route, stages=6).screen("MarsHill")
    stage = next(c for c in rejected.checks if c.quantity == "stages")
    assert rejected.disposition == "outside_domain"
    assert rejected.projection is not None
    assert (stage.value, stage.lower, stage.upper, stage.inside) == (6, 1, 5, False)
    expanded = replace(route, stages=6, design_range={"stages": (2, 4, 6)})
    (accepted,) = plant.screen_routes("MarsHill", (expanded,))
    admitted = next(c for c in accepted.checks if c.quantity == "permitted stages")
    assert admitted.permitted == (2, 4, 6)
    assert admitted.inside
    assert accepted.disposition == "exploratory"
    assert accepted.details["square_recipe"] is not None
    assert accepted.details["design_range_extrapolated"]
    assert (
        replace(expanded, stages=5).screen("MarsHill").disposition == "outside_domain"
    )

    for count in (6, 12):
        window = plant.operating_window(
            "MarsHill", solvent=plant.SolventSystem(stages=count)
        )
        assert window["square_recipe"]
        assert window["design_range_extrapolated"]
    assert not plant.operating_window("MarsHill")["design_range_extrapolated"]
    narrowed = plant.SolventSystem(stages=6, design_range={"stages": (3, 5)})
    assert plant.operating_window("MarsHill", solvent=narrowed)["square_recipe"] is None
    for override in (
        {"bounds": {"B": (0.2, 1.0)}},
        {"bounds": {"S": (0.8, 1.5)}},
        {"bounds": {"O_A": (0.14, 2.0)}},
        {"strip_aqueous_to_organic_bounds": (0.01, 2.0)},
    ):
        assert (
            replace(route, design_range=override).screen("MarsHill").disposition
            == "exploratory"
        )


@pytest.mark.unit
def test_legacy_molar_inventory_controls_screening():
    assay = plant.BrineFeed.from_site("Westmoreland")
    raw = assay.to_raw_feed()
    record = raw | {"mol": raw["mol"] | {"Li": 0.0}}
    result = feeds.D2Route().screen(record)
    assert result.disposition == "outside_domain"
    assert result.details["fresh_li_mg_l"] == 0.0
    assert result.closure is raw["charge_closure"]
    zero_raw = plant.BrineFeed(
        "zero-base", {"Li": 0.0, "Na": 2300.0, "Cl": 4000.0, "Ca": 0.0, "Mg": 0.0}
    ).to_raw_feed()
    override = zero_raw | {
        "mol": zero_raw["mol"] | {"Li": 0.025, "Cl": zero_raw["mol"]["Cl"] + 0.025}
    }
    admitted = feeds.D2Route().screen(override)
    assert admitted.disposition == "inside_domain"
    assert admitted.details["fresh_li_mg_l"] == pytest.approx(
        0.025 * 1000.0 * waters.MOLAR_MASS["Li"]
    )
    assert admitted.projection is not None
    assert feeds.D2Route().project(override).model_mol_l["Li"] == pytest.approx(0.025)
    missing = feeds.D2Route().screen(
        {"mol": {"Li": raw["mol"]["Li"], "Na": 0.0, "Ca": 0.0}}
    )
    assert missing.disposition == "data_limited"
    assert missing.missing_analytes == ("Mg",)
    assert missing.closure is None
    assert missing.details["fresh_li_mg_l"] == pytest.approx(117)
    (source_gap,) = plant.screen_routes("BR-4-DUP")
    assert source_gap.disposition == "data_limited"
    assert source_gap.missing_analytes == ("Li", "Na", "Ca", "Mg")
    with pytest.raises(ValueError, match="missing required analytes"):
        waters.raw_feed("BR-4-DUP")
    for amount in (-1, float("nan")):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            feeds.D2Route().screen({"mol": raw["mol"] | {"Mg": amount}})


@pytest.mark.unit
def test_screening_and_preflight_without_optional_dependencies():
    script = """
import sys
import warnings
optional = ("epcsaft", "epcsaft_pse", "reaktoro", "watertap", "cyipopt")
for package in optional:
    sys.modules[package] = None

import pyomo.environ as pe
from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.extraction.d2ehdtpa_buphen_accounts import OutsideDomain
from prommis.produced_water.process.feeds import D2Route
from prommis.produced_water.process.routes import require_optional

from idaes.core import FlowsheetBlock
from prommis.produced_water import (
    CrudeCakeState, LiquorState, attach_finishing, connect_liquor_to_carbonation,
    FinishingSettings, MaterialApplicabilityError, ReturnDestination, qualify_liquor,
)
from prommis.produced_water.process.design import case_assumptions
from dataclasses import replace

liquor = LiquorState(
    500_000, dict(Li=6000, Na=9000, H=1000, Cl=16000), 9, 298, 101325,
    100_000, "synthetic chloride", ("Ca", "Mg", "Sr", "C", "K"),
)
settings = case_assumptions("base")
assert qualify_liquor(liquor, settings).disposition == "inside_domain"
rejected = replace(liquor, absent_species=())
assessment = qualify_liquor(rejected, settings)
assert assessment.disposition == "data_limited"
m = pe.ConcreteModel()
m.fs = FlowsheetBlock(dynamic=False)
try:
    connect_liquor_to_carbonation(m.fs, rejected, settings)
except MaterialApplicabilityError as exc:
    assert exc.applicability == assessment
else:
    raise AssertionError("Expected material preflight refusal")
for construct in (
    lambda: connect_liquor_to_carbonation(m.fs, liquor, settings),
    lambda: attach_finishing(cake=CrudeCakeState(100, 11, {"Na": 0.25}, {}, 0)),
):
    try:
        construct()
    except ModuleNotFoundError as exc:
        assert "lithium_setup.md" in str(exc)
    else:
        raise AssertionError("Expected actionable missing dependency at EOS construction")

def fail_solver(*args, **kwargs):
    raise AssertionError("A rejected feed reached the solver")
pe.SolverFactory = fail_solver
route = D2Route()

def rejects(call, *texts):
    try:
        call()
    except OutsideDomain as exc:
        for text in texts:
            assert text in str(exc), str(exc)
    else:
        raise AssertionError("Expected preflight refusal")

def no_recycle(caught):
    assert not any("Internal mixer-settler organic recycle" in str(w.message) for w in caught)

for site in ("MarsHill", "MS2", "Westmoreland", "115557"):
    assay = plant.BrineFeed.from_site(site)
    assert route.project(assay).model_mol_l["Li"] > 0
    assert plant.screen_routes(assay) == plant.screen_routes(assay, (route,))
    assert plant.screen_routes(assay)[0].projection is not None

for package in optional:
    try:
        require_optional(package)
    except ModuleNotFoundError as exc:
        assert exc.name == package and exc.execution_reason == "missing_dependency"
        assert package in str(exc) and "lithium_setup.md" in str(exc)
    else:
        raise AssertionError(package)

model = pe.ConcreteModel()
try:
    route.build(model, plant.BrineFeed.from_site(), raw_l_h=1000)
except ModuleNotFoundError as exc:
    assert exc.name == "epcsaft" and "lithium_setup.md" in str(exc)
    assert not model.component_map()
else:
    raise AssertionError("D2 construction requires ePC-SAFT")

ions = dict(Li=10, Na=16200, Ca=2980, Mg=212)
cases = (
    (plant.BrineFeed("dilute", ions), "outside_domain", ("12.0", "13.9", "11.6")),
    (plant.BrineFeed("zero", ions | {"Li": 0}), "outside_domain", ("0.0", "13.9", "11.6")),
    (
        plant.BrineFeed(
            "zero-li-balanced",
            {"Li": 0.0, "Na": 2300.0, "Cl": 4000.0, "Ca": 0.0, "Mg": 0.0},
            close_with="Li",
        ),
        "outside_domain",
        ("0.0", "13.9", "11.6"),
    ),
    (plant.BrineFeed("missing Li", {k: v for k, v in ions.items() if k != "Li"}), "data_limited", ("Li (not reported)",)),
    (plant.BrineFeed("missing Mg", {k: v for k, v in ions.items() if k != "Mg"}), "data_limited", ("Mg (not reported)",)),
    (plant.BrineFeed("censored Mg", {k: v for k, v in ions.items() if k != "Mg"},
                     below_detection={"Mg": 1.0}), "data_limited", ("Mg (below detection)",)),
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for feed, disposition, diagnostic in cases:
        result = route.screen(feed)
        assert result.disposition == disposition
        assert result.details["square_recipe"] is None
        assert plant.operating_window(feed)["diagnostic"] == result.reasons[0]
        if disposition == "data_limited":
            assert result.closure is None and result.projection is None
            try:
                feed.to_raw_feed()
            except ValueError as exc:
                assert "missing required ions" in str(exc)
            else:
                raise AssertionError("Expected required-ion validation")
        if feed.name == "missing Li":
            assert result.details["fresh_li_mg_l"] is None
            assert result.details["estimated_inlet_li_mg_l"] is None
        if feed.name in ("zero", "zero-li-balanced"):
            assert result.projection is None
            assert result.closure.reported_mol_l["Li"] == 0
            if feed.name == "zero":
                assert result.closure.closed_mol_l["Li"] == 0
            else:
                assert result.closure.closed_mol_l["Li"] > 0
            assert result.details["fresh_li_mg_l"] == result.details["estimated_inlet_li_mg_l"] == 0
            assert result.details["ca_mg_li_mass_ratio"] is None
            assert result.details["unrepresented_ions_mol_per_mol_li"] == {}
            assert not result.details["internal_organic_recycle_assumed"]
            rejects(lambda: route.project(feed), "0.0")
            rejects(lambda: plant.build_extraction_cascade(brine=feed, B=1, S=1.2, O_A=0.5), "0.0")
        for builder in (plant.build, plant.build_upstream):
            rejects(lambda: builder(brine=feed), *diagnostic)
    rejects(lambda: plant.build_extraction_cascade(site="Westmoreland", B=1, S=1.2, O_A=0.1),
            "Outside D2EHDTPA/BuPhen design range")
    for count in (3.0, 0, True):
        system = plant.SolventSystem(stages=count, design_range={"stages": (0, 1, 2, 3, 4, 5)})
        for builder in (plant.build, plant.build_upstream, plant.build_extraction_cascade):
            rejects(lambda: builder(site="115557", solvent=system), "positive integer")
        assert "positive integer" in plant.operating_window("115557", solvent=system)["diagnostic"]
    for coefficient in (-1, float("nan"), float("inf")):
        for options in (
            dict(solvent=plant.SolventSystem(entrainment_l_per_l=coefficient)),
            dict(route=D2Route(entrainment_l_per_l=coefficient)),
        ):
            for builder in (plant.build_upstream, plant.build):
                model = pe.ConcreteModel()
                try:
                    builder(model, **options)
                except ValueError as exc:
                    assert "L organic/L aqueous must be finite and nonnegative" in str(exc)
                else:
                    raise AssertionError("Expected entrainment preflight refusal")
                assert not model.component_map()
    no_recycle(caught)

assert "prommis.produced_water.extraction.d2ehdtpa_buphen_route" not in sys.modules
assert "prommis.produced_water.extraction.d2ehdtpa_buphen_stage" not in sys.modules
assert "prommis.produced_water.finishing.unified_flowsheet" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.component
def test_integrated_six_stage_and_explicit_packet_handoff(monkeypatch):
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    from prommis.produced_water.extraction import d2ehdtpa_buphen_stage

    assay = plant.BrineFeed.from_site("MarsHill")
    original = d2ehdtpa_buphen_stage.build_flowsheet
    calls = []

    def build_stage(feed, **kwargs):
        calls.append(feed)
        assert kwargs["stages"] == 6
        assert kwargs["packet_id"] == FIGIEL
        assert feed["raw_brine"]["assay"] is assay
        assert (
            kwargs["scenario"]["ln_K_Li_Mg_Ca"]
            == feeds.extraction_chemistry("D2EHDTPA-Figiel", packet_id=FIGIEL)["ln_k"]
        )
        return original(feed, **kwargs)

    monkeypatch.setattr(d2ehdtpa_buphen_stage, "build_flowsheet", build_stage)
    with pytest.warns(UserWarning, match="plant estimates are exploratory"):
        model = plant.build_upstream(
            brine=assay, stages=6, solvent=plant.SolventSystem(packet_id=FIGIEL)
        )
    assert len(calls) == 1
    assert len(model.fs.stages) == 6
    assert model.route_applicability.disposition == "exploratory"
    assert model.brine_window is model.route_applicability.details
    feed = model.case.physical_feed
    assert feed["raw_brine"]["charge_closure"] == waters.charge_closure(assay)
    assert feed["route_projection"] is model.route_applicability.projection
    assert feed["route_projection"].calibration["packet_id"] == FIGIEL


@pytest.mark.component
def test_preprojected_stage_reconciles_packet_identity():
    pytest.importorskip("epcsaft")
    from prommis.produced_water.extraction import d2ehdtpa_buphen_stage as d2_stage

    raw = plant.BrineFeed.from_site("Westmoreland").to_raw_feed()
    feed = feeds.extraction_feed(raw, "D2EHDTPA-Figiel", packet_id=INTEGRATED)
    chemistry = feeds.extraction_chemistry("D2EHDTPA-Figiel", packet_id=INTEGRATED)
    scenario = {
        "B": 1.0,
        "S": 1.2,
        "O_A": 0.5,
        "Sr_decade": 0.0,
        "site_basis_li_mol_l": raw["mol"]["Li"],
        "ln_K_Li_Mg_Ca": chemistry["ln_k"],
    }
    inherited = d2_stage.build_flowsheet(
        feed, solvent="D2EHDTPA-Figiel", stages=3, scenario=scenario
    )
    assert inherited.case.packet_id == INTEGRATED
    assert (
        inherited.case.physical_feed["route_projection"].calibration["packet_id"]
        == INTEGRATED
    )

    scenario["ln_K_Li_Mg_Ca"] = feeds.extraction_chemistry(
        "D2EHDTPA-Figiel", packet_id=FIGIEL
    )["ln_k"]
    overridden = d2_stage.build_flowsheet(
        feed, solvent="D2EHDTPA-Figiel", stages=3, scenario=scenario, packet_id=FIGIEL
    )
    assert overridden.case.packet_id == FIGIEL
    assert (
        overridden.case.physical_feed["route_projection"].calibration["packet_id"]
        == FIGIEL
    )


@pytest.mark.unit
def test_optional_dependency_guard_preserves_import_failures(monkeypatch):
    from prommis.produced_water.process import routes

    def broken_import(package):
        raise ModuleNotFoundError("missing internal dependency", name="internal")

    monkeypatch.setattr(routes, "import_module", broken_import)
    with pytest.raises(ModuleNotFoundError) as caught:
        routes.require_optional("watertap")
    assert caught.value.name == "internal"
