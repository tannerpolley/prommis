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

from pyomo.environ import ConcreteModel, SolverFactory, value
from pyomo.util.check_units import assert_units_consistent

import pytest

from prommis.produced_water.extraction import hbta_topo_route as hbta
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
    recovery = route.build(model, BrineFeed.from_site("MS2"), raw_l_h=raw_l_h)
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
