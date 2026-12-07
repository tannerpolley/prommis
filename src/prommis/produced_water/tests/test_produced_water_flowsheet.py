#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Tests for the produced-water lithium solvent-extraction flowsheet."""

import csv

import pyomo.environ as pe

from idaes.core import FlowsheetBlock
from idaes.core.util.diagnostics_tools.diagnostics_toolbox import DiagnosticsToolbox

import pytest

from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.paths import REPO_ROOT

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


@pytest.mark.component
def test_custom_brine_and_solvent_live_solve(monkeypatch):
    pytest.importorskip("epcsaft.examples.li_bicarbonate.model")
    pytest.importorskip("epcsaft_pse")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    from dataclasses import replace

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


@pytest.mark.component
def test_build_and_solve_extraction_cascade(monkeypatch):
    pytest.importorskip("epcsaft")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    cascade = plant.build_extraction_cascade(stages=3, O_A=1.8153, B=1.0, S=1.5)
    assert isinstance(cascade.fs, FlowsheetBlock)
    assert len(cascade.fs.stages) == 3
    plant.solve_extraction_cascade(cascade)
    outlet = cascade.fs.stage[3].outlet
    assert pe.value(outlet["lithium-cation"]) > 0


@pytest.mark.component
def test_structural_issues(monkeypatch):
    pytest.importorskip("epcsaft.examples.li_bicarbonate.model")
    pytest.importorskip("epcsaft_pse")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model = plant.build()
    plant.set_operating_conditions(model)
    assert isinstance(model.fs, FlowsheetBlock)
    dt = DiagnosticsToolbox(model)
    dt.assert_no_structural_warnings(ignore_evaluation_errors=True)


@pytest.mark.component
@pytest.mark.parametrize(
    ("destination", "fraction", "expected"),
    [("none", 0, 16052.79), ("carbonation", 1, 15873.10)],
)
def test_live_full_chain(destination, fraction, expected, monkeypatch):
    pytest.importorskip("epcsaft.examples.li_bicarbonate.model")
    pytest.importorskip("epcsaft_pse")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model, row = plant.main(bleed_return=destination, bleed_return_fraction=fraction)
    assert row["dof"] == 10
    assert row["Na_ppm"] < 100
    assert row["purity_pct"] >= 99.5
    assert round(row["total_usd_t"], 2) == expected
    assert pe.value(
        model.fs.delivered_cost_usd_y / model.fs.finished_t_y
    ) == pytest.approx(expected, abs=0.005)
    summary = plant.costing_summary(model, row)
    assert summary["total_tpc_musd"] > 0
    assert (
        summary["capex_usd_t"] + summary["fom_usd_t"] + summary["vom_usd_t"]
    ) == pytest.approx(row["total_usd_t"], rel=1e-6)
    streams = plant.stream_table(model, row)
    assert len(streams) == 5
    assert streams[0]["Stream"] == "Raw brine feed"
    assert streams[-1]["Stream"] == "Battery-grade Li2CO3"
