#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Regressions for the native upstream and complete produced-water plant."""

import os
import subprocess
import sys
from collections import Counter

import pyomo.environ as pe

from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.unit_models.flash import FlashData
from idaes.models.unit_models.heat_exchanger import HeatExchangerData

import pytest

pytest.importorskip("epcsaft")

from prommis.produced_water import produced_water_flowsheet as pw

NATIVE_FLASH = "phase_outlet_map" in FlashData.CONFIG
requires_native_flash = pytest.mark.skipif(
    not NATIVE_FLASH, reason="requires configurable IDAES Flash outlets"
)


def assert_no_legacy_blocks(model):
    assert not [
        block.name
        for block in model.component_data_objects(pe.Block, descend_into=True)
        if any(cls.__name__.endswith("EpcsaftBlock") for cls in type(block).__mro__)
    ]


def solve_square(model):
    pw.set_operating_conditions(model)
    pw.set_scaling(model)
    pw.initialize_system(model)
    assert degrees_of_freedom(model) == 0
    row = pw.solve_system(model)
    assert row["total_usd_t"] == pytest.approx(26638.94, abs=0.05)
    pw.add_costing(model)
    return row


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
def test_canonical_flowsheet_solves_without_epcsaft_pse():
    script = """
import importlib.abc
import sys

class BlockLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "epcsaft_pse" or fullname.startswith("epcsaft_pse."):
            raise ModuleNotFoundError("blocked legacy dependency: " + fullname)

sys.meta_path.insert(0, BlockLegacy())
import pyomo.environ as pe
from idaes.core.util.model_statistics import degrees_of_freedom
from prommis.produced_water import produced_water_flowsheet as pw

model = pw.build(square_start=True)
assert not [b.name for b in model.component_data_objects(pe.Block, descend_into=True)
            if any(c.__name__.endswith("EpcsaftBlock") for c in type(b).__mro__)]
pw.set_operating_conditions(model)
pw.set_scaling(model)
pw.initialize_system(model)
assert degrees_of_freedom(model) == 0
assert abs(pw.solve_system(model)["total_usd_t"] - 26638.94) <= 0.05
pw.add_costing(model)
row = pw.optimize_model(model)
assert degrees_of_freedom(model) == 10
assert abs(row["total_usd_t"] - 16052.79) <= 0.05
assert "epcsaft_pse" not in sys.modules
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.component
@pytest.mark.skipif(NATIVE_FLASH, reason="requires released IDAES Flash fallback")
def test_carbonation_fallback_without_phase_outlet_map(monkeypatch):
    from prommis.precipitate.precipitator import PrecipitatorData

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model = pw.build(square_start=True)
    assert isinstance(model.fs.carbonation.reactor, PrecipitatorData)
    assert model.fs.crude_feed.source is model.fs.carbonation.reactor.precipitate_outlet
    assert_no_legacy_blocks(model)
    solve_square(model)


@pytest.mark.component
@requires_native_flash
@pytest.mark.parametrize(
    ("route", "target"),
    [("none", 16052.79), ("carbonation", 15873.10), ("extraction", 15903.15)],
)
def test_native_upstream_benchmarks(route, target, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    model = pw.build(square_start=True, bleed_return=route)
    solve_square(model)
    if route == "none":
        model.operating_controls["B"].unfix()
        assert degrees_of_freedom(model) == 1
        assert pw.solve_system(model)["total_usd_t"] == pytest.approx(
            18343.90, abs=0.05
        )
        pw.set_operating_conditions(model)
        pw.solve_system(model)
    row = pw.optimize_model(model, bleed_return_fraction=float(route != "none"))
    assert degrees_of_freedom(model) == 10
    assert row["total_usd_t"] == pytest.approx(target, abs=0.05)
