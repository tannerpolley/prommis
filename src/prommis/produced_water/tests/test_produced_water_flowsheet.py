#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Tests for the produced-water lithium solvent-extraction flowsheet."""

import csv
import math
import os
from dataclasses import replace
from types import SimpleNamespace

import pyomo.environ as pe
from pyomo.util.check_units import assert_units_consistent

from idaes.core import FlowsheetBlock
from idaes.core.util.diagnostics_tools.diagnostics_toolbox import DiagnosticsToolbox
from idaes.core.util.model_statistics import degrees_of_freedom

import pytest

from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process import costing, strip_and_carbonation, waters
from prommis.produced_water.tests.test_adsorption_ix_route import (
    chloride_fixture,
    priced_chloride_case,
)
from prommis.produced_water.unit_models.carbonate_finishing_units import SolidDryer

HERE = REPO_ROOT / "mars_hill"


@pytest.mark.unit
def test_retained_full_chain_basis():
    with (HERE / "results/unified_mars_hill/summary.csv").open() as stream:
        cases = {row["case"]: row for row in csv.DictReader(stream)}
    assert int(cases["Square"]["dof"]) == 0
    assert int(cases["All controls"]["dof"]) == 10
    assert round(float(cases["All controls"]["total_usd_t"]), 2) == 16052.79
    assert round(float(cases["Square"]["total_usd_t"])) == 26639


@pytest.mark.unit
def test_operating_window_reports_assays_and_recipe():
    mars = plant.operating_window(plant.BrineFeed.from_site("MarsHill"))
    west = plant.operating_window(plant.BrineFeed.from_site("Westmoreland"))
    with pytest.warns(UserWarning, match="Internal mixer-settler organic recycle"):
        wolf = plant.operating_window(plant.BrineFeed.from_site("115557"))

    assert mars["fresh_li_mg_l"] == pytest.approx(423)
    assert mars["square_recipe"] == {
        "O_A": 1.50,
        "B": 1.0,
        "S": 1.20,
        "strip_aqueous_to_organic": 0.22,
    }
    assert west["fresh_li_mg_l"] == pytest.approx(117)
    assert west["tds_mg_l"] == pytest.approx(48200)
    assert west["square_recipe"]["O_A"] == pytest.approx(0.60683, abs=1e-5)
    assert west["estimated_sites_mol_l"] == pytest.approx(0.040)
    assert west["inside_experimental_sites"]
    assert not west["internal_organic_recycle_assumed"]
    assert west["unrepresented_ions_mol_per_mol_li"]["Ba"] == pytest.approx(
        0.5054, abs=1e-4
    )
    assert wolf["estimated_inlet_li_mg_l"] == pytest.approx(36)
    assert wolf["adjustable"]["inlet_mg_l"][0] == pytest.approx(13.882)
    assert wolf["adjustable"]["fresh_mg_l"][0] == pytest.approx(11.56833, abs=1e-5)
    fresh_floor = wolf["adjustable"]["fresh_mg_l"][0]
    with pytest.warns(UserWarning, match="Internal mixer-settler organic recycle"):
        floor_case = plant.operating_window(
            {"Li": fresh_floor, "Na": 16200, "Ca": 2980, "Mg": 212}
        )
    assert floor_case["square_recipe"]["O_A"] == 0.15
    assert floor_case["square_recipe"]["S"] == 1.50
    assert wolf["square_recipe"]["O_A"] == pytest.approx(0.1556, abs=1e-4)
    assert wolf["estimated_sites_mol_l"] == pytest.approx(0.040)
    assert wolf["internal_organic_recycle_assumed"] is True
    wolf_ions = wolf["unrepresented_ions_mol_per_mol_li"]
    assert {"HCO3", "SO4"} <= wolf_ions.keys()
    with pytest.warns(UserWarning, match="Internal mixer-settler organic recycle"):
        assert (
            plant.operating_window("115557")["unrepresented_ions_mol_per_mol_li"]
            == wolf_ions
        )


@pytest.mark.unit
@pytest.mark.parametrize("ratio", [-1, 2])
def test_operating_window_rejects_invalid_strip_ratio(ratio):
    from prommis.produced_water.extraction.d2ehdtpa_buphen_accounts import OutsideDomain

    settings = {"strip_aqueous_to_organic": ratio}
    window = plant.operating_window("MarsHill", design_point=settings)
    assert window["square_recipe"] is None
    assert "Strip A/O" in window["diagnostic"]
    with pytest.raises(OutsideDomain, match="Strip A/O"):
        plant.build_upstream(design_point=settings)


@pytest.mark.component
def test_wolfcamp_standalone_cascade_reports_internal_recycle():
    pytest.importorskip("epcsaft")
    with pytest.warns(UserWarning, match="Internal mixer-settler organic recycle"):
        model = plant.build_extraction_cascade(
            site="115557", solvent=plant.D2EHDTPA_BUPHEN
        )
    assert pe.value(model.case.decisions["O_A"]) == pytest.approx(0.15)
    assert model.internal_organic_recycle_assumed is True
    with pytest.warns(UserWarning, match="Internal mixer-settler organic recycle"):
        result = plant.solve_extraction_cascade(model)
    assert result["termination"] == "optimal"
    assert result["internal_organic_recycle_assumed"] is True


@pytest.mark.unit
def test_dilute_feed_rejected_before_ipopt(monkeypatch):
    from prommis.produced_water.extraction.d2ehdtpa_buphen_accounts import OutsideDomain

    def unexpected_solver(*_args, **_kw):
        pytest.fail("The outside-domain feed reached the solver")

    monkeypatch.setattr(pe, "SolverFactory", unexpected_solver)
    with pytest.raises(
        OutsideDomain, match=r"12\.0 mg/L.*13\.9.*11\.6 mg/L.*pre-concentrate"
    ):
        plant.build(brine={"Li": 10, "Na": 16200, "Ca": 2980, "Mg": 212})


@pytest.mark.unit
def test_operating_conditions_restore_retained_controls():
    model = pe.ConcreteModel()
    model.buphen = pe.Var(initialize=0.30)
    model.operating_controls = {"B": model.buphen}
    model.operating_basis = {"B": 0.40}
    plant.set_operating_conditions(model)
    assert model.buphen.fixed and pe.value(model.buphen) == 0.40


@pytest.mark.unit
def test_display_results_and_costing(capsys):
    row = {
        "purity_pct": 99.62,
        "Na_ppm": 42.5,
        "overall_pct": 78.4,
        "dof": 10,
        "total_usd_t": 16052.79,
    }
    plant.display_results(row)
    plant.display_costing(row)
    output = capsys.readouterr().out
    assert "99.620 wt% Li2CO3" in output
    assert "16,052.79 USD/t Li2CO3" in output


@pytest.mark.unit
@pytest.mark.parametrize("volume", [True, False])
def test_ix_boundary_rates(volume):
    route, feed = chloride_fixture()
    model = pe.ConcreteModel()
    model.recovery = route.build(model, feed, raw_l_h=100000)
    inventory = route.cycle.outlets["spent_brine"].inventory
    cycles_h = 100000 / route.cycle.raw_l
    if not volume:
        sides = dict(model.recovery.side_streams)
        sides["spent_brine"] = replace(sides["spent_brine"], volume_l_h=None)
        model.recovery = replace(model.recovery, side_streams=sides)
    compact = {r["Stream"]: r for r in plant.stream_table(model)}
    detail = plant.detailed_stream_table(model)
    assert compact["Raw brine feed"]["Volumetric flow (m³/h)"] == 100
    spent, column = compact["spent brine"], detail["spent brine"]
    for species in ("Li", "Na"):
        rate = inventory.amount(species) * cycles_h * waters.MOLAR_MASS[species] / 1000
        assert spent[f"{species} (kg/h)"] == pytest.approx(rate)
        assert column[f"{species} flow (kg/h)"] == pytest.approx(rate)
    flow, concentration = "Volumetric flow (m³/h)", "Li concentration (mg/L)"
    if volume:
        assert (
            spent[flow] == column[flow] == inventory.solution_l * cycles_h / 1000 == 98
        )
        assert (
            spent[concentration]
            == column[concentration]
            == pytest.approx(6.941 * 1000 / 98)
        )
    else:
        assert spent["Total flow"] == "unavailable"
        assert spent[flow] is spent[concentration] is None
        assert column[flow] == column[concentration] == "—"


@pytest.mark.unit
@pytest.mark.parametrize(
    "na,limit",
    [
        (100.0, 100.0),
        (100.04, 100.0),
        (100.01, 100.0),
        (100.004, 100.0),
        (math.nextafter(100.0, math.inf), 100.0),
        (100.004, 101.0),
    ],
)
def test_dryer_grade_views(na, limit, capsys):
    route, feed = chloride_fixture()
    model = pe.ConcreteModel()
    model.fs = FlowsheetBlock(dynamic=False)
    model.recovery = route.build(model, feed, raw_l_h=100000)
    model.fs.product_handling = dryer = SolidDryer(max_Na_mg_kg=limit)
    dryer.product_lce_kg_h[0].set_value(1e6)
    for j in dryer.impurities:
        dryer.impurity_kg_h[0, j].set_value({"Na": na, "carbonate": 1000}.get(j, 0))
    model.scenario_id = "custom dryer limits"
    register = {item["Input"]: item["Value"] for item in plant.input_register(model)}
    assert register["Scenario"] == "custom dryer limits"
    assert float(register["Max Na"]) == limit
    stale = {"Na_ppm": 0, "purity_pct": 100}
    compact = plant.stream_table(model, stale)[-1]
    detail = plant.detailed_stream_table(model, stale).iloc[:, -1]
    plant.display_results(stale, model)
    status = "off-spec" if na > limit else "on-spec"
    text = f"Na {na!r} mg/kg dry Li2CO3 (limit {limit!r}, {status})"
    assert all(
        text in view
        for view in (capsys.readouterr().out, compact["Notes"], detail["Grade"])
    )
    assert compact["Na (kg/h)"] == detail["Na⁺ (kg/h)"] == na
    assert detail["Na (mg/kg dry Li2CO3)"] == na
    assert detail["Na in product solids (ppm)"] < 100
    assert detail["Li₂CO₃ purity (wt%)"] == pytest.approx(1e8 / (1e6 + 1000 + na))
    dryer.impurity_kg_h[0, "K"].set_value(51)
    assert (
        "K 51.0 mg/kg dry Li2CO3 (limit 50.0, off-spec)"
        in plant.stream_table(model)[-1]["Notes"]
    )


@pytest.mark.component
def test_synthetic_ix_plant_accounts(capsys, record_property):
    """The synthetic chloride ledger exercises interfaces only, outside the site matrix."""
    _require_finishing_engine()
    model, row, diagnostics = priced_chloride_case()
    plant.add_costing(model)
    fs = model.fs
    point = plant.flowsheet_result(model, scenario_id="synthetic IX")
    assert point.disposition == "exploratory"
    assert point.raw_l_h == 100000
    assert point.streams["crude"].kg_h["Li2CO3"] == pytest.approx(174.49, rel=1e-4)
    assert point.product.lce_kg_h == pytest.approx(161.39, rel=1e-4)
    assert abs(row["whole_cake_li_closure_kg_h"]) < 1e-6
    residual = max(map(abs, diagnostics["finishing_loop_mol_h"].values()))
    assert residual < 1e-5
    dryer = fs.product_handling
    na = pe.value(dryer.entrained_liquor_m3_h[0] * dryer.conc_mol_l[0, "Na"]) * 22.99
    assert point.product.impurity_kg_h["Na"] == pytest.approx(na, rel=1e-6)
    compact = plant.stream_table(point)
    detail = plant.detailed_stream_table(point)
    assert compact[-1]["Na (kg/h)"] == pytest.approx(na, rel=1e-6)
    assert detail.at["Na⁺ (kg/h)", "Battery-grade Li2CO3"] == pytest.approx(
        na, rel=1e-6
    )
    assert "eluate" in detail and "spent brine" in detail
    assert {k: d["quantity"] for k, d in point.duties.items()} == pytest.approx(
        dict(power=15, heat=300, fresh_water=11)
    )
    assert pe.value(fs.plant_beds.size) == 100
    assert pe.value(fs.plant_feed_pump.size) == 100000
    register = {r["Input"]: r["Value"] for r in plant.input_register(model)}
    assert register["Operating hours"] == "8,500"
    assert register["collected_cut"] == "eluate"
    assert (
        not {"Extraction stages", "B", "O_A", "S", "strip_aqueous_to_organic", "BuPhen"}
        & register.keys()
    )
    summary = plant.costing_summary(point)
    assert not any(k.startswith("buphen") for k in summary)
    assert all(
        word not in str(detail.columns) for word in ("Strip", "organic", "Raffinate")
    )
    accounts = summary["accounts"]
    assert accounts["plant/first_fill_sorbent"].quantity == 60000
    assert accounts["plant/first_fill_sorbent"].price == 1
    assert accounts["plant/spent rinse treatment"].annual_usd == pytest.approx(
        2000 * 0.02 * 8500
    )
    assert accounts["plant/prepared acid"].annual_usd == pytest.approx(
        9036.461 * 0.01 * 8500
    )
    assert accounts["plant/spent_brine"].annual_usd == pytest.approx(98 * 0.5 * 8500)
    _check_annual_ledger(model, row)
    annual = math.fsum(a.annual_usd for a in accounts.values())
    usd_t = annual / (point.product.lce_kg_h * 8500 / 1000)
    assert (
        round(usd_t, 2)
        == round(pe.value(model.obj) * 1000, 2)
        == round(summary["total_usd_t"], 2)
    )
    plant.display_costing(point)
    output = capsys.readouterr().out
    assert "plant/first_fill_sorbent" in output and f"{usd_t:,.2f} USD/t" in output
    for name, val in (
        ("crude_kg_h", pe.value(fs.crude_kg_h)),
        ("finished_kg_h", point.product.lce_kg_h),
        ("closure_kg_h", row["whole_cake_li_closure_kg_h"]),
        ("loop_mol_h", residual),
        ("annual_usd", annual),
        ("usd_t", usd_t),
    ):
        record_property(name, val)
    del model.plant_inputs["purchases"]["spent rinse treatment"]
    incomplete = plant.costing_summary(model, row)
    assert (
        incomplete["total_usd_t"] is None
        and incomplete["withheld_reason"] == "incomplete accounts"
    )
    plant.display_costing(row, model)
    assert "Delivered cost withheld: incomplete accounts" in capsys.readouterr().out


@pytest.mark.unit
def test_initialize_system_hides_only_record_messages(capfd, monkeypatch):
    def engine_messages():
        os.write(2, b"epcsaft_equilibrium prepared record 3\nengine error\n")

    def nested_engine_messages():
        with plant.equilibrium_output():
            engine_messages()

    monkeypatch.setattr(
        strip_and_carbonation, "seed_equilibrium", lambda fs: engine_messages()
    )
    model = SimpleNamespace(
        fs=SimpleNamespace(),
        initialize_finishing=nested_engine_messages,
    )
    plant.initialize_system(model)
    assert capfd.readouterr().err.splitlines() == ["engine error", "engine error"]


@pytest.mark.unit
def test_brine_feed_and_solvent_system_api():
    mars_hill = plant.BrineFeed.from_site("MarsHill")
    assert mars_hill.ions_mg_l["Li"] == pytest.approx(423.0, rel=1e-2)
    custom = plant.BrineFeed(
        name="SyntheticSmackover",
        ions_mg_l={"Li": 380.0, "Na": 68000.0, "Ca": 34000.0, "Mg": 3500.0},
    )
    raw = custom.to_raw_feed()
    assert raw["site"] == "SyntheticSmackover"
    assert raw["mol"]["Li"] > 0 and raw["mol"]["Cl"] > 0
    assert plant.D2EHDTPA_BUPHEN.stages == 4
    with pytest.raises(ValueError, match="missing required ions"):
        plant.BrineFeed(name="Bad", ions_mg_l={"Li": 300.0}).to_raw_feed()


def _require_finishing_engine():
    pytest.importorskip("epcsaft.examples.li_bicarbonate.model")
    pytest.importorskip("epcsaft_pse")


@pytest.mark.component
def test_custom_brine_and_solvent_live_solve(monkeypatch):
    _require_finishing_engine()
    monkeypatch.setenv("OMP_NUM_THREADS", "1")

    base = plant.BrineFeed.from_site("MarsHill")
    custom_brine = plant.BrineFeed(
        name="CustomSite",
        ions_mg_l=base.ions_mg_l | {"Li": 380.0},
    )
    custom_solvent = replace(
        plant.D2EHDTPA_BUPHEN,
        unit_prices={"BuPhen": 35.0},
    )
    model = plant.build(brine=custom_brine, solvent=custom_solvent)
    plant.set_operating_conditions(model)
    plant.set_scaling(model)
    plant.initialize_system(model)
    plant.solve_system(model)
    plant.add_costing(model)
    row = plant.optimize_model(model)
    assert row["dof"] == 10
    assert row["purity_pct"] >= 99.5
    assert row["Na_ppm"] < 100
    assert row["total_usd_t"] > 0
    streams = plant.stream_table(model, row)
    assert streams[0]["Notes"] == "CustomSite"
    assert isinstance(streams[-1]["Na (kg/h)"], float)


@pytest.mark.component
def test_build_and_solve_extraction_cascade(monkeypatch):
    pytest.importorskip("epcsaft")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    cascade = plant.build_extraction_cascade(stages=3, O_A=1.8153, B=1.0, S=1.5)
    assert isinstance(cascade.fs, FlowsheetBlock)
    assert len(cascade.fs.stages) == 3
    physical = cascade.case.physical_feed
    source = physical["raw_brine"]
    assert source["assay"] == plant.BrineFeed.from_site("MS2")
    assert physical["physical_feed"]["CO2"] == pytest.approx(18.61 / 1000 / 12.0111)
    assert physical["physical_feed"]["water"] == pytest.approx(
        (1.21 - 0.305) / 0.018016
    )
    ledger = source["charge_closure"]
    assert ledger.closed_mol_l["Cl"] == pytest.approx(4.991695452599045)
    projection = physical["route_projection"]
    assert projection.calibration["packet_id"] == cascade.case.packet_id
    assert cascade.case.packet_id == "figiel-2025-chloride-activity-refit/2"
    assert projection.conditioning["softening"]["Mg"] == pytest.approx(
        -0.13618596996502777
    )
    assert projection.conditioning["softening"]["CO2"] == pytest.approx(
        -0.001549400138205493
    )
    acid = 10**-5.77
    assert projection.conditioning["acid"] == {"H": acid, "Cl": acid}
    conditioned = physical["conditioned_feed"]
    assert conditioned["K"] == pytest.approx(0.058826087067724166)
    assert conditioned["Cl"] == pytest.approx(
        0.024204005186572543 + 2.7881930247327076 + 0.058826087067724166 + acid
    )
    assert cascade.case.feeds[0] == pytest.approx(
        {
            "water": 55.508,
            "lithium-cation": 0.024204005186572543,
            "sodium-cation": 2.7881930247327076,
            "chloride-anion": 2.81239702991928,
        }
    )
    plant.solve_extraction_cascade(cascade)
    outlet = cascade.fs.stage[3].outlet
    assert pe.value(outlet["lithium-cation"]) > 0


@pytest.mark.component
@pytest.mark.parametrize("physical_water", [False, True])
def test_standalone_westmoreland_uses_assay_and_solvent_stage_count(physical_water):
    pytest.importorskip("epcsaft")
    brine = plant.BrineFeed.from_site("Westmoreland")
    model = plant.build_extraction_cascade(
        brine=brine,
        solvent=plant.SolventSystem(stages=4),
        physical_water=physical_water,
    )
    assert len(model.fs.stages) == 4
    assert "K" not in model.case.physical_feed["physical_feed"]
    record = model.case.physical_feed
    assert record["raw_brine"]["assay"] is brine
    assert record["raw_brine"]["charge_closure"].closed_mol_l["Cl"] == pytest.approx(
        0.9258642805761708, rel=1e-12, abs=0
    )
    projection = record["route_projection"]
    assert (
        projection.calibration["packet_id"]
        == model.case.packet_id
        == ("figiel-2025-chloride-activity-refit/2")
    )
    assert "potassium-cation" not in model.case.feeds[0]
    assert model.case.feeds[0]["magnesium-cation"] > 0
    water = brine.water_kg_per_l / 0.018016 if physical_water else 55.508
    assert model.case.feeds[0]["water"] == pytest.approx(water)
    window = plant.operating_window(brine, physical_water=physical_water)
    assert window["water_mol_l"] == pytest.approx(water)
    assert model.case.physical_feed["water_mass_basis"] == window["water_mass_basis"]
    assert plant.solve_extraction_cascade(model)["termination"] == "optimal"


@pytest.mark.component
def test_held_requires_its_own_fit():
    pytest.importorskip("epcsaft")
    solvent = plant.SolventSystem(name="D2EHDTPA-Held")
    for builder in (plant.build_extraction_cascade, plant.build_upstream):
        with pytest.raises(ValueError, match="No packaged fit for D2EHDTPA-Held"):
            builder(solvent=solvent)
    with pytest.raises(
        ValueError, match="Unsupported explicit packet .* for D2EHDTPA-Held"
    ):
        plant.build_upstream(
            solvent=plant.SolventSystem(
                name="D2EHDTPA-Held", packet_id="figiel-2025-chloride-activity-refit/2"
            )
        )


@pytest.mark.component
def test_structural_issues(monkeypatch):
    _require_finishing_engine()
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model = pe.ConcreteModel()
    plant.build_upstream(model)
    plant.add_finishing_package(model)
    plant.set_operating_conditions(model)
    assert isinstance(model.fs, FlowsheetBlock)
    dt = DiagnosticsToolbox(model)
    dt.assert_no_structural_warnings(ignore_evaluation_errors=True)


# Ports that expose a flash's equilibrium batch basis or restate a stream for
# reporting, so they carry no stream of their own.
_REPORTING_PORTS = {
    "fs.bicarbonation.inlet",
    "fs.bicarbonation.liq_outlet",
    "fs.bicarbonation.vap_outlet",
    "fs.bicarbonation.sol_outlet",
    "fs.bicarbonation.filtrate",
    "fs.bicarbonation.recycle_in",
    "fs.ix_polishing.feed",
    "fs.ix_polishing.outlet",
    "fs.economizer.hot_feed",
    "fs.decarbonation.inlet",
    "fs.decarbonation.liq_outlet",
    "fs.decarbonation.vap_outlet",
    "fs.decarbonation.sol_outlet",
    "fs.decarbonation.mother",
    "fs.decarbonation.cake",
}

# Boundary streams that the model carries without a unit port: (source, destination).
_PORTLESS_STREAMS = {
    "conditioner_acid": (None, "fs.mother_liquor_return.conditioner"),
    "conditioner_co2": ("fs.mother_liquor_return.conditioner", None),
    "cake_wash_water": (None, "fs.hot_wash"),
    "wash_filtrate": ("fs.hot_wash", None),
    "finishing_makeup": (None, "fs.bicarbonation"),
    "co2_vent": ("fs.decarbonation", None),
    "finishing_purge": ("fs.decarbonation", None),
    "dryer_vapor": ("fs.product_handling", None),
    "product": ("fs.product_handling", None),
}


# Finishing bleed-return inlets, closed at zero unless the plant is built with that bleed
# destination. The bleed diagram draws the carbonation route.
_BLEED_RETURN_PORTS = {
    "fs.feed_mixer.bleed_return": None,
    "fs.carbonation.mixer.bleed_return": "bleed_return",
}


def _port_data(port):
    return {
        id(data)
        for var in port.vars.values()
        for data in (var.values() if var.is_indexed() else [var])
    }


def _check_drawn_geometry(ax, streams):
    """Check that every drawn stream starts and ends on the units it connects."""
    tol = 0.04
    artists = [*ax.patches, *ax.lines]
    drawn = {}
    for key in streams:
        arrow = next(a for a in ax.patches if a.get_gid() == key)
        # pylint: disable-next=protected-access
        points = [tuple(p) for p in arrow._posA_posB]
        for line in (a for a in ax.lines if a.get_gid() == key):
            points = [tuple(p) for p in line.get_xydata()] + points[1:]
        drawn[key] = points

    def on_unit(point, path):
        patch = next(a for a in artists if a.get_gid() == path)
        box = patch.get_path().transformed(patch.get_patch_transform()).get_extents()
        x, y = point
        inside = box.x0 - tol <= x <= box.x1 + tol and box.y0 - tol <= y <= box.y1 + tol
        deep = box.x0 + tol < x < box.x1 - tol and box.y0 + tol < y < box.y1 - tol
        return inside and not deep

    def on_tee(point, key, end):
        # A branch may join, or leave, another stream of the same destination or source.
        x, y = point
        return any(
            min(a[0], b[0]) - tol <= x <= max(a[0], b[0]) + tol
            and min(a[1], b[1]) - tol <= y <= max(a[1], b[1]) + tol
            for other, points in drawn.items()
            if other != key
            and getattr(streams[other], end) == getattr(streams[key], end)
            for a, b in zip(points, points[1:])
        )

    for key, stream in streams.items():
        for end, point in (("src", drawn[key][0]), ("dst", drawn[key][-1])):
            path = getattr(stream, end)
            if path is not None:
                assert on_unit(point, path) or on_tee(point, key, end), (key, end)


@pytest.mark.component
@pytest.mark.parametrize(
    ("route", "bleed"), [("d2", False), ("d2", True), ("hbta", False)]
)
def test_pfd_unit_and_arc_parity(route, bleed):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from pyomo.network import Arc, Port

    import matplotlib.pyplot as plt

    from prommis.produced_water import native_flowsheet, plotting

    native = native_flowsheet.SUPPORTED
    registry, declarations = plotting.pfd_declarations(
        route, native=native, show_bleed_return=bleed
    )
    if route == "hbta":
        for package in ("epcsaft", "reaktoro", "watertap"):
            pytest.importorskip(package)
        if not pe.SolverFactory("ipopt").available(exception_flag=False):
            pytest.skip("IPOPT is required for the HBTA cascade")
        from prommis.produced_water.extraction import hbta_topo_route as hbta

        model = pe.ConcreteModel()
        hbta.HBTATOPORoute(replay=hbta.REPLAY).build(
            model,
            plant.BrineFeed.from_site("MS2"),
            raw_l_h=1234.5,
            unit_prices={"TOPO": 200.0, "softening_sludge": 0.10},
        )
        assert model.softening["wet_sludge_kg"] > 0
        assert set(registry) & set(plotting.PFD_UNIT_REGISTRY) == {"fs.extraction"}
        assert declarations["recovery_liquor"].ports == (
            model.fs.strip_liquid.outlet.name,
        )
        assert declarations["recovery_liquor"].dst is None
        reporting_ports = set()
        portless = {}
        closed = {}
        counts = (5, 3, 2)
    else:
        _require_finishing_engine()
        model = plant.build(bleed_return="carbonation" if bleed else "none")
        counts = (24, 28, 17 if native else 13)
        reporting_ports = _REPORTING_PORTS
        if not native:
            reporting_ports = reporting_ports | {
                "fs.bicarbonation.solid_outlet",
                "fs.bicarbonation.vapor_outlet",
                "fs.decarbonation.liquid_outlet",
                "fs.decarbonation.solid_outlet",
                "fs.decarbonation.vapor_outlet",
            }
        closed = dict(_BLEED_RETURN_PORTS)
        portless = dict(_PORTLESS_STREAMS)
        if bleed:
            closed.pop("fs.carbonation.mixer.bleed_return")
            assert declarations["bleed_return"].ports == (
                "fs.carbonation.mixer.bleed_return",
            )
            portless["bleed_co2"] = portless.pop("finishing_purge")

    def owning_unit(block):
        while block is not None and block.name not in registry:
            block = block.parent_block()
        return None if block is None else block.name

    # Each unit's class and library are read from the built model.
    units = {r["Unit model"]: r for r in plant.unit_inventory(model)}
    assert set(units) == set(registry)
    for name, unit in units.items():
        spec = registry[name]
        assert (unit["Class"], unit["Library"]) == (spec.cls, spec.library), name
        assert spec.new_unit == any(
            c.__module__.startswith("prommis.produced_water.unit_models.")
            for c in type(model.find_component(name)).__mro__
        ), name

    arcs = {
        a.name: a
        for a in model.fs.component_data_objects(Arc, descend_into=True, active=None)
    }
    streams = {k: s for k, s in declarations.items() if s.arc}
    assert (
        len(units),
        len(arcs),
        sum(u.library == "IDAES" for u in registry.values()),
    ) == counts
    assert set(arcs) == set(streams)
    for name, arc in arcs.items():
        for port, drawn in (
            (arc.source, streams[name].src),
            (arc.destination, streams[name].dst),
        ):
            owner = owning_unit(port.parent_block())
            if name == "fs.crude_feed" and port is arc.source:
                # The flowsheet port restates the carbonation precipitate.
                assert port is model.fs.crude_cake
                owner = "fs.carbonation.reactor"
            assert owner == drawn and drawn in registry, name

    # Every unit port that no Arc reaches is drawn as a boundary or linked stream.
    ports = {
        p.name: p
        for name in units
        for p in model.find_component(name).component_data_objects(
            Port, descend_into=False
        )
    }
    joined = [_port_data(p) for a in arcs.values() for p in (a.source, a.destination)]
    open_ports = {
        name
        for name, port in ports.items()
        if not any(_port_data(port) <= data for data in joined)
    }
    carried = {p: s for s in declarations.values() for p in s.ports}
    assert open_ports - reporting_ports == set(carried) | set(closed)
    for name in closed:
        port = ports[name]
        assert all(
            v.fixed and v.value == 0 for v in port.vars["flow_mol_comp"].values()
        )
        assert name not in carried
    for name, stream in carried.items():
        assert owning_unit(ports[name].parent_block()) in (stream.src, stream.dst), name
    assert {
        k: (s.src, s.dst) for k, s in declarations.items() if not s.arc and not s.ports
    } == portless

    fig, ax = plotting.plot_flowsheet(
        model=model if route == "hbta" else None,
        native=native,
        show_bleed_return=bleed,
        show=False,
    )
    drawn = {a.get_gid() for a in [*ax.patches, *ax.lines]} - {None}
    assert drawn == set(registry) | set(declarations)
    captions = {text.get_text() for text in ax.texts}
    assert {u.cls for u in registry.values()} <= captions
    _check_drawn_geometry(ax, declarations)
    plt.close(fig)


@pytest.mark.component
@pytest.mark.parametrize(
    ("destination", "fraction", "expected"),
    [("none", 0, 16052.72), ("carbonation", 1, 15873.034883)],
)
def test_live_full_chain(destination, fraction, expected, monkeypatch):
    _require_finishing_engine()
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model, row = plant.main(bleed_return=destination, bleed_return_fraction=fraction)
    assert row["dof"] == 10
    assert row["Na_ppm"] < 100
    assert row["purity_pct"] >= 99.5
    assert row["total_usd_t"] == pytest.approx(expected, abs=0.005)
    assert pe.value(
        model.fs.delivered_cost_usd_y / model.fs.finished_t_y
    ) == pytest.approx(expected, abs=0.005)
    _check_annual_ledger(model, row)
    summary = plant.costing_summary(model, row)
    assert summary["total_tpc_musd"] > 0
    assert (
        summary["capex_usd_t"] + summary["fom_usd_t"] + summary["vom_usd_t"]
    ) == pytest.approx(row["total_usd_t"], rel=1e-6)
    assert (summary["buphen_vom_usd_t"] + summary["other_vom_usd_t"]) == pytest.approx(
        summary["vom_usd_t"], rel=1e-6
    )
    assert summary["buphen_kg_per_t"] > 0
    streams = plant.stream_table(model, row)
    assert len(streams) == 5
    assert streams[0]["Stream"] == "Raw brine feed"
    assert streams[-1]["Stream"] == "Battery-grade Li2CO3"
    inputs = plant.input_register(model)
    assert len(inputs) >= 30
    assert any("O_A" in item["Input"] for item in inputs)
    assert any("BuPhen" in item["Input"] for item in inputs)
    check_detailed_stream_table(model, row, streams)


@pytest.mark.component
def test_screen_operating_controls(monkeypatch):
    _require_finishing_engine()
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model = plant.build(square_start=True)
    plant.set_operating_conditions(model)
    plant.set_scaling(model)
    plant.initialize_system(model)
    plant.solve_system(model)
    plant.add_costing(model)

    rows = plant.screen_operating_controls(model)
    assert [r["control"] for r in rows] == list(model.operating_controls)
    savings = {r["control"]: r["savings_usd_t"] for r in rows}
    for r in rows:
        point = r.result
        assert point.controls[r["control"]]["value"] == r["optimum"]
        assert not point.controls[r["control"]]["fixed"]
        assert round(r["base_usd_t"], 2) == 26638.88
        assert r["base"] == model.operating_basis[r["control"]]
        assert r["lower"] - 1e-8 <= r["optimum"] <= r["upper"] + 1e-8
        assert r["Na_ppm"] < 100 + 1e-6
    assert min(savings.values()) > 0
    assert max(savings, key=savings.get) == "B"
    assert round(savings["B"]) == 8295
    assert (
        round(next(r["opt_usd_t"] for r in rows if r["control"] == "B"), 2) == 18343.83
    )
    # No single control reaches the simultaneous ten-control optimum.
    assert min(r["opt_usd_t"] for r in rows) > 16052.72

    # The square recipe and solution are restored.
    assert degrees_of_freedom(model) == 0
    for name, var in model.operating_controls.items():
        assert var.fixed and pe.value(var) == model.operating_basis[name]
    assert round(plant.solve_system(model)["total_usd_t"], 2) == 26638.88
    controls = model.operating_controls
    controls["bleed_fraction"].unfix()
    dryer = model.fs.product_handling
    dryer.limit_K.deactivate()
    before = [(v, v.value, v.fixed) for v in model.component_data_objects(pe.Var)]
    points = plant.sweep_finishing_bleed(model, [0.16, 0.02])
    for point, bleed in zip(points, [0.16, 0.02]):
        snapshot = point.result
        assert snapshot.product.relaxed
        assert snapshot.controls["bleed_fraction"]["value"] == bleed
        assert snapshot.product.specification.limits["Na"] == 100
    assert points[0].result.product.compliant
    assert points[1].result.product.passes("Na") is False
    assert points[1].result.economics.usd_t is None
    assert points[1].result.economics.hypothetical_usd_t == points[1]["Cost (USD/t)"]
    # The tutorial formats every DataFrame column numerically.
    assert all(isinstance(n, float) for point in points for n in point.values())
    assert all((v.value, v.fixed) == (n, fixed) for v, n, fixed in before)
    assert dryer.limit_Na.active and not dryer.limit_K.active
    assert dryer.purity_constraint[0].active


def check_detailed_stream_table(model, row, streams):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = plant.detailed_stream_table(model, row)
    assert [name.split()[0] for name in table.columns] == [
        *(f"S{i}" for i in range(1, 13)),
        "S2o",
        "S5o",
    ]
    numbers = [
        v for v in table.drop(index=["Phase", "Grade"]).to_numpy().ravel() if v != "—"
    ]
    assert all(isinstance(v, float) and math.isfinite(v) for v in numbers)
    li = {name.split()[0]: kg for name, kg in table.loc["Li flow (kg/h)"].items()}
    li_per_lce = 2 * 6.941 / 73.891
    fs = model.fs
    # Lithium closes over extraction, strip, carbonation, and finishing.
    returned = pe.value(fs.mother_liquor_return.fraction)
    assert li["S1"] + returned * li["S8"] + li["S4"] == pytest.approx(
        li["S2"] + li["S2o"] + li["S3"], rel=1e-6
    )
    assert li["S3"] == pytest.approx(li["S4"] + li["S5"] + li["S5o"], rel=1e-6)
    assert li["S6"] == li["S7"]
    finishing_return = fs.component("finishing_return")
    bleed_li = 0.0
    if finishing_return is not None:
        capacity_l_h = model.unified_candidate["objective"]["capacity_m3_h"] * 1000
        bleed_li = pe.value(finishing_return.stream["Li"]) * capacity_l_h * 6.941e-3
    assert li["S7"] + bleed_li == pytest.approx(li["S8"] + li["S9"], rel=1e-4)
    wash_li = row["wash_loss_kg_h"] * li_per_lce
    assert li["S9"] == pytest.approx(li["S11"] + li["S12"] + wash_li, rel=1e-4)
    assert li["S11"] == pytest.approx(row["purge_loss_kg_h"] * li_per_lce, rel=1e-4)
    product = table["S12 Battery-grade Li2CO3"]
    # The dryer expression sums impurities before adding carbonate, while
    # the reporting ledger sums all dry masses at once.
    assert product["Li₂CO₃ purity (wt%)"] == pytest.approx(
        row["purity_pct"], rel=0, abs=2 * math.ulp(row["purity_pct"])
    )
    assert product["Li₂CO₃(s) (kg/h)"] == pytest.approx(row["dry_product_kg_h"])
    assert product["Total mass flow (kg/h)"] == pytest.approx(
        row["dry_product_kg_h"] / (row["purity_pct"] / 100), rel=1e-9
    )
    assert li["S1"] == pytest.approx(streams[0]["Li (kg/h)"], abs=0.01)
    assert table.loc["LiB2A (kg/h)", "S1 Raw brine"] == "—"

    fig, _ = plant.plot_flowsheet(model=model, row=row, title="Solved", show=False)
    texts = {t.get_text() for t in fig.axes[0].texts}
    assert {f"S{i}" for i in range(1, 13)} <= texts
    assert any(f"{row['Na_ppm']:.1f} ppm Na" in t for t in texts)
    plt.close(fig)


@pytest.mark.unit
def test_plotting_helpers_render_without_epcsaft():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = {
        "Baseline": {
            "capex_usd_t": 4000.0,
            "fom_usd_t": 1500.0,
            "vom_usd_t": 10500.0,
            "buphen_vom_usd_t": 6000.0,
            "other_vom_usd_t": 4500.0,
        }
    }
    fig1, _ = plant.plot_cost_breakdown(cases, show=False)
    fig2, _ = plant.plot_purge_tradeoff(
        [
            {"Bleed (%)": 2.0, "Cost (USD/t)": 15800.0, "Na (mg/kg carbonate)": 140.0},
            {"Bleed (%)": 6.0, "Cost (USD/t)": 16053.0, "Na (mg/kg carbonate)": 100.0},
        ],
        show=False,
    )
    fig3, _ = plant.plot_cost_uncertainty([14000.0, 16000.0, 18000.0], show=False)
    fig4, _ = plant.plot_flowsheet(
        highlight=("cold_bicarb", "hot_recryst", "bleed_return"),
        show=False,
    )
    fig5, _ = plant.plot_cost_sensitivity(show=False)
    fig6, _ = plant.plot_cost_waterfall(show=False)
    fig7, _ = plant.plot_buphen_sensitivity(
        {
            "buphen_price_usd_kg": 569.0,
            "buphen_kg_per_t": 13.7,
            "total_usd_t": 16053.0,
        },
        quote=200.0,
        show=False,
    )
    screened = [
        {
            "control": name,
            "base": 1.0,
            "optimum": optimum,
            "lower": 0.5,
            "upper": 2.0,
            "base_usd_t": 26639.0,
            "opt_usd_t": 26639.0 - saving,
            "savings_usd_t": saving,
            "overall_pct": 92.0,
            "Na_ppm": na,
        }
        for name, optimum, saving, na in (
            ("hot_C", 0.5, 100.0, 26.0),
            ("B", 0.6, 8295.0, 27.0),
            ("bleed_fraction", 0.04, 1527.0, 99.98),
        )
    ]
    fig8, ax8 = plant.plot_control_sensitivity(
        screened, simultaneous_usd_t=16053.0, show=False
    )
    ticks = [t.get_text() for t in ax8.get_yticklabels()]
    assert ticks[-1] == "BuPhen molarity (B)"  # largest saving drawn on top
    texts = {t.get_text() for t in ax8.texts}
    assert {"−$8,295/t", "1 → 0.5  (at bound)", "1 → 0.04  (Na limit)"} <= texts
    legend = [t.get_text() for t in fig8.legends[0].get_texts()]
    assert "All ten together: −$10,586/t ($16,053/t)" in legend
    for fig in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        plt.close(fig)


@pytest.mark.unit
def test_flowsheet_cards_follow_built_unit_class():
    from prommis.produced_water import plotting

    def built(name, module):
        return type(name, (), {"__module__": module})()

    spec = plotting.PFD_UNIT_REGISTRY["fs.bicarbonation"]
    # pylint: disable=protected-access
    native = plotting._as_built(spec, built("_ScalarFlash", "idaes.models.flash"))
    assert native == spec
    assert (spec.cls, spec.library, spec.new_unit) == ("Flash", "IDAES", False)
    reactive = plotting._as_built(
        spec,
        built(
            "_ScalarReactiveElectrolyteFlash",
            "prommis.produced_water.unit_models.reactive_electrolyte_flash",
        ),
    )
    assert (reactive.cls, reactive.library, reactive.new_unit) == (
        "ReactiveElectrolyteFlash",
        "PrOMMiS",
        True,
    )
    assert plotting._as_built(spec, None) == spec


@pytest.mark.component
@pytest.mark.parametrize("host_paid", [False, True])
def test_conditioning_precedes_admission_and_costing(monkeypatch, host_paid):
    _require_finishing_engine()
    pytest.importorskip("reaktoro")
    pytest.importorskip("watertap")
    from prommis.produced_water.process import softening
    from prommis.produced_water.tests.test_recovery_interface import SyntheticRecovery

    calls = []
    soften = softening.soften_water

    class AdmittedRecovery(SyntheticRecovery):
        def build(self, model, admission, **options):
            assert admission.handoff is model.feed_handoff
            assert admission.accepted_inputs["delivered_l_h"] == pytest.approx(
                model.softening["feed_l"] * 60000
            )
            return super().build(model, admission, **options)

    def counted(feed, **options):
        calls.append(feed)
        return soften(feed, **options)

    monkeypatch.setattr(softening, "soften_water", counted)
    feed = plant.BrineFeed.from_site("MS2")
    model = plant.build_upstream(
        brine=feed,
        route=AdmittedRecovery(),
        capacity_m3_h=100,
        conditioning="softening",
        conditioning_options={
            "service_fraction": 0.4,
            "period_h": 8,
            "host_paid": host_paid,
            "qualification": dict(
                passed=True, receiving_use="reuse", quality_evidence="assay"
            ),
            "requested_offtake_m3": 1000,
            "unit_value_usd_m3": 2,
            "unit_prices": {"softening_NaOH": 0.50},
        },
        objective_inputs={"operating_hours": 4250, "unit_prices": {"NaOH": 0.570}},
    )
    assert calls == [feed]
    handoff = model.feed_handoff
    assert (
        handoff.source is feed
        and handoff.raw_l_h == model.recovery.liquor.raw_l_h == 100000
    )
    assert handoff.liquid.volume_l_h == pytest.approx(model.softening["feed_l"] * 60000)
    assert model.water_service is handoff.treatment_accounts["water_service"]
    credit = handoff.side_streams["water_service"].volume_l_h / 1000 * 2 * 4250
    assert pe.value(model.fs.water_credit_usd_y) == pytest.approx(credit)
    assert pe.value(model.fs.upstream_cost_usd_y) == pytest.approx(
        pe.value(model.fs.plant_costing.annual_cost_usd_y) - credit, rel=0, abs=1e-6
    )
    purchases = model.plant_inputs["purchases"]
    assert pe.value(purchases["cleanup_NaOH"][1]) == 0.570
    if not host_paid:
        assert pe.value(purchases["softening_NaOH"][1]) == 0.50
    water = model.fs.cleanup.water
    downstream = (
        100
        * pe.value(water["fresh_wash_water_kg"] + water["concentrator_trim_water_kg"])
        + pe.value(model.fs.carbonation.cake_water_kg_h) / 1000
    )
    if host_paid:
        assert not any(k.startswith("softening_") for k in purchases)
        wash = 0
    else:
        assert pe.value(purchases["softening_sludge"][0]) == pytest.approx(
            model.softening["wet_sludge_kg"] * 100000
        )
        wash = model.softening["wash_water_mol"] * 0.018016 * 100
    assert pe.value(purchases["purchased_water"][0]) == pytest.approx(downstream + wash)
    assert pe.value(purchases["sludge"][0]) == pytest.approx(
        pe.value(model.fs.cleanup.wet_sludge_kg) * 100000
    )


@pytest.mark.unit
def test_screen_refusal_precedes_conditioning_and_imports(monkeypatch):
    from prommis.produced_water.process.routes import (
        MaterialApplicabilityError,
        RouteApplicability,
    )

    def unexpected(*args, **kwargs):
        pytest.fail("Rejected assay reached conditioning or dependency preflight")

    monkeypatch.setattr(plant, "condition_feed", unexpected)
    monkeypatch.setattr(plant, "require_optional", unexpected)
    route = SimpleNamespace(
        screen=lambda feed: RouteApplicability(
            "fixture", feed.name, "data_limited", ("missing evidence",)
        ),
        admit=unexpected,
    )
    with pytest.raises(MaterialApplicabilityError, match="missing evidence"):
        plant.build_upstream(route=route, conditioning="softening")


@pytest.mark.unit
def test_valid_economic_inputs():
    year = pe.value(pe.units.convert(pe.units.year, pe.units.hr))
    resolved = costing.economic_basis(dict(operating_hours=year, discount_rate=0))
    assert resolved["capacity_factor"] == 1
    assert resolved["crf"] == 1 / 20
    assert resolved["staff_per_shift"]["engineer"] == pytest.approx(4 * 2080 / year)
    for invalid in (
        {"operating_hours": 0},
        {"operating_hours": year + 1},
        {"operating_hours": math.nan},
        {"capacity_m3_h": 0},
        {"capacity_factor": 1},
        {"discount_rate": -0.1},
        {"operating_life": 0},
        {"reporting_year": 2100},
        {"energy_factor": -1},
        {"capital_factor": -1},
        {"finishing_operators": -1},
        {"operators": math.inf},
        {"unit_prices": {"NaOH": -1}},
        {"heat_price_usd_mj": math.nan},
    ):
        with pytest.raises(ValueError):
            costing.economic_basis(invalid)


def _check_annual_ledger(model, row):
    # Rebuild the two REE screens from equipment, physical rates and labor.
    fs, v, u = model.fs, pe.value, pe.units
    basis, data = model.economic_basis, model.plant_inputs
    hours = basis["operating_hours"]
    tonnes = hours * v(fs.product_handling.product_lce_kg_h[0]) / 1000
    year = v(u.convert(u.year, u.hr))
    rate, life = basis["discount_rate"], basis["operating_life"]
    crf = rate / (1 - (1 + rate) ** -life) if rate else 1 / life
    usd = getattr(u, f"USD_{basis['reporting_year']}")

    def dollars(amount):
        return v(u.convert(amount, usd))

    def annual(actual, expected):
        assert actual == pytest.approx(expected, abs=tonnes * 1e-6, rel=0)

    pc, fc = fs.plant_costing, fs.finishing_costing
    chemicals = {
        "CO2 makeup",
        "Resin replacement",
        "GAC replacement",
        "NaOH regeneration",
        "HCl regeneration",
        "Aqueous effluent",
        "Filter media and bags",
    }
    totals = []
    for block, entries in ((pc, data["purchases"]), (fc, fc.purchases)):
        assert v(block.capacity_factor) == pytest.approx(hours / year)
        assert v(block.fixed_charge_factor) == pytest.approx(crf)
        if block is pc:
            packages = dollars(data["installed_packages"])
            fill = math.fsum(
                v(item.mass_kg * item.price_usd_kg)
                for item in model.recovery.costing.first_fill.values()
            )
            classified = set(entries) - {
                "purchased_heat",
                "purchased_power",
                "purchased_water",
            }
        else:
            packages = math.fsum(
                dollars(e)
                for e in fs.component_objects(pe.Expression)
                if e.local_name == "installed_package"
            )
            fill = (
                2 * v(fs.ix_polishing.bed_m3) * 8500
                + 500 * v(fs.ix_polishing.carbon_m3) * 2.50
            )
            classified = chemicals
        capital = basis["capital_factor"] * (
            packages
            + v(block.Lang_factor) * math.fsum(dollars(e) for e in block.BEC_list)
        )
        annual(dollars(block.total_TPC), capital)
        annual(dollars(block.additional_chemicals_cost), fill)
        annual(dollars(block.annualized_cost), crf * (capital + fill))
        burden = 1 + v(u.convert(block.labor_burden, u.dimensionless))
        staff = {
            role: dollars(n * block.labor_rates[role] * u.year) * burden
            for role, n in block.operators_per_shift.items()
        }
        operating = math.fsum(
            staff[k]
            for k in ("operator", "supervisor", "skilled", "unskilled", "maintenance")
        )
        fixed = math.fsum(staff.values()) + 0.30 * operating + (0.0275 + 0.01) * capital
        annual(dollars(block.total_fixed_OM_cost * u.year), fixed)
        direct = {
            name: hours * dollars(flow * price * u.hr)
            for name, (flow, price) in entries.items()
        }
        overhead = 0.20 * (
            math.fsum(direct[k] for k in classified) + fixed * hours / year
        )
        annual(dollars(block.plant_overhead_cost[0] * u.year) * hours / year, overhead)
        variable = math.fsum(direct.values()) + overhead
        annual(
            dollars(block.total_variable_OM_cost[0] * u.year) * hours / year, variable
        )
        totals.append(math.fsum((crf * (capital + fill), fixed, variable)))
        annual(v(block.annual_cost_usd_y), totals[-1])
    cooling = 0
    if hasattr(fs, "finishing_return"):
        cooling = (
            hours
            * basis["cooling_price_usd_gj"]
            * v(fs.finishing_return.volume)
            * 4.18
            * (row["hot_C"] - 25)
            / 1000
        )
    credit = data["water_credit_usd_y"]
    annual(row["gate_usd_t"] * row["feed_t_y"], totals[0] - credit)
    annual(row["train_usd_t"] * tonnes, totals[1] + cooling)
    delivered = math.fsum((*totals, cooling, -credit))
    assert v(fs.finished_t_y) == pytest.approx(tonnes)
    annual(v(fs.delivered_cost_usd_y), delivered)
    summary = plant.costing_summary(model, row)
    for actual in (
        v(model.obj) * 1000,
        row["total_usd_t"],
        summary["total_usd_t"],
        math.fsum(summary[k] for k in ("capex_usd_t", "fom_usd_t", "vom_usd_t")),
        math.fsum(
            row[k]
            for k in (
                "gate_usd_t",
                "wash_loss_usd_t",
                "purge_loss_usd_t",
                "train_usd_t",
            )
        ),
    ):
        assert actual == pytest.approx(delivered / tonnes, abs=1e-6, rel=0)


@pytest.mark.component
@pytest.mark.parametrize("resolved", [False, True])
def test_direct_upstream_economic_basis(resolved):
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    from prommis.produced_water.finishing import unified_flowsheet
    from prommis.produced_water.process.feeds import D2Route

    model = pe.ConcreteModel()
    feed = plant.BrineFeed.from_site()
    route = D2Route(unit_prices={"NaOH": 0.57})
    admission = route.admit(route.prepare_handoff(feed, 100_000))
    model.recovery = route.build(model, admission)
    inputs = {"energy_factor": 2, "unit_prices": {"Na2CO3": 0.3}}
    if resolved:
        model.economic_basis = inputs = costing.economic_basis(
            inputs | {"capacity_m3_h": 100}
        )
    unified_flowsheet.build_upstream(
        model, feed=feed, recovery=model.recovery, square=False, objective_inputs=inputs
    )
    basis = model.economic_basis
    assert basis["capacity_m3_h"] == 100
    assert basis["electricity_price_usd_kwh"] == pytest.approx(2 * 0.0851)
    assert pe.value(basis["unit_prices"]["NaOH"]) == 0.57
    assert pe.value(basis["unit_prices"]["Na2CO3"]) == 0.3


@pytest.mark.component
def test_square_scenario_economics():
    _require_finishing_engine()
    heat = costing.USEFUL_HEAT_USD_MJ
    cases = (
        {},
        {"operating_hours": 4250},
        {"discount_rate": 0.10},
        {"electricity_price_usd_kwh": 0.1702},
        {"heat_price_usd_mj": 2 * heat},
        dict(
            operating_hours=4250,
            discount_rate=0,
            energy_factor=2,
            capital_factor=1.2,
            operators=7,
            finishing_operators=2,
            reporting_year=2022,
            water_price_usd_gal=0.01,
            di_polishing_usd_m3=1,
            cooling_price_usd_gj=0.70,
            unit_prices={"NaOH": 0.570},
        ),
    )
    for settings in cases:
        model = plant.build(square_start=True, objective_inputs=settings)
        plant.set_scaling(model)
        plant.initialize_system(model)
        row = plant.solve_system(model)
        plant.add_costing(model)
        _check_annual_ledger(model, row)
        fs, data = model.fs, model.plant_inputs
        pc, fc = fs.plant_costing, fs.finishing_costing
        assert_units_consistent(pc)
        assert_units_consistent(fc)
        v, u = pe.value, pe.units
        hours = settings.get("operating_hours", 8500)
        electricity = settings.get("electricity_price_usd_kwh", 0.0851) * settings.get(
            "energy_factor", 1
        )
        thermal = settings.get("heat_price_usd_mj", heat) * settings.get(
            "energy_factor", 1
        )
        assert data["crude_gate_costing_basis"] == "historical_crude_dryer"
        assert v(pc.operators_per_shift["operator"]) == settings.get("operators", 8)
        assert v(fc.operators_per_shift["operator"]) == settings.get(
            "finishing_operators", 1
        )
        assert v(fc.purchases["Water and DI polishing"][1]) == pytest.approx(
            settings.get("water_price_usd_gal", 0.00386) * 264.172
            + settings.get("di_polishing_usd_m3", 0.65)
        )
        assert v(fc.purchases["Cooling water service"][1]) == settings.get(
            "cooling_price_usd_gj", 0.35
        )
        assert (
            pc.config.CEPCI_year
            == fc.config.CEPCI_year
            == str(settings.get("reporting_year", 2023))
        )
        power = (
            "Compression",
            "Chilling",
            "Transfer pumps",
            "Milling",
            "Dryer fans",
            "Agitation and auxiliaries",
        )
        steam = ("Wash steam", "Stripper steam", "Dryer steam")
        loads = (
            v(fs.plant_rates.purchased_power[0])
            + math.fsum(v(fc.component(k)[0]) for k in power),
            v(fs.plant_rates.purchased_heat[0])
            + row["steam_t_h"] * 1000 * costing.WATER_LATENT_HEAT_MJ_KG,
        )
        expense = math.fsum(
            v(
                u.convert(
                    block.variable_operating_costs[0, k], block.base_currency / u.year
                )
                * block.capacity_factor
            )
            for block, names in (
                (pc, ("purchased_power", "purchased_heat")),
                (fc, power + steam),
            )
            for k in names
        )
        assert expense == pytest.approx(
            hours * (loads[0] * electricity + loads[1] * thermal), rel=0, abs=1e-3
        )
        fixed_recipe = [
            *loads,
            row["dry_product_kg_h"],
            v(fs.plant_extraction_stage.size),
            *(v(x) for x in model.operating_controls.values()),
            *(
                hours * v(fc.component(k)[0])
                for k in ("Resin replacement", "GAC replacement")
            ),
        ]
        if not settings:
            baseline = fixed_recipe
            annual_tonnes = row["finished_t_y"]
        else:
            assert fixed_recipe == pytest.approx(baseline, rel=1e-6)
            assert row["finished_t_y"] == pytest.approx(annual_tonnes * hours / 8500)
    register = {item["Input"]: item["Value"] for item in plant.input_register(model)}
    assert register["Operating hours"] == "4,250"
    assert register["Reporting year"] == "2022"
    assert register["Finishing operators"] == "2"


@pytest.mark.unit
def test_screen_operating_controls_restores_fixed_state_on_failure(monkeypatch):
    model = pe.ConcreteModel()
    model.a = pe.Var(initialize=1.0, bounds=(0.5, 2.0))
    model.b = pe.Var(initialize=2.0, bounds=(1.0, 3.0))
    model.a.fix(1.0)
    model.b.fix(2.0)
    model.operating_controls = {"a": model.a, "b": model.b}
    model.fs = pe.Block()
    model.fs.product_handling = pe.Block()
    model.fs.product_handling.grade_constraint = pe.Constraint(
        [0], rule=lambda _, i: model.a >= 0
    )
    model.fs.product_handling.purity_constraint = pe.Constraint(
        [0], rule=lambda _, i: model.b >= 0
    )
    model.replay_square_solved = True

    calls = {"count": 0}

    def fake_solve(_model):
        calls["count"] += 1
        if calls["count"] == 1:
            return {"total_usd_t": 100.0}
        _model.a.set_value(1.5)
        raise RuntimeError("solver failure")

    monkeypatch.setattr(plant, "solve_system", fake_solve)
    with pytest.raises(RuntimeError, match="solver failure"):
        plant.screen_operating_controls(model)

    assert model.a.fixed and pe.value(model.a) == pytest.approx(1.0)
    assert model.b.fixed and pe.value(model.b) == pytest.approx(2.0)
    assert model.replay_square_solved is True
