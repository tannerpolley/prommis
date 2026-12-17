#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Structural and numerical checks for countercurrent zinc extraction."""

import ast
import subprocess
import sys
from pathlib import Path

from pyomo.environ import Block, SolverFactory
from pyomo.network import Arc

from idaes.core import UnitModelBlockData
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.unit_models import Feed, Product

import pytest

from prommis.solvent_extraction.solvent_extraction import SolventExtraction
from prommis.solvent_extraction.zn_d2ehpa import flowsheet


@pytest.mark.unit
def test_optional_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules.update(epcsaft=None, epcsaft_pse=None)
import prommis.solvent_extraction.zn_d2ehpa.flowsheet
""",
        ],
        check=True,
    )


@pytest.mark.unit
def test_shared_solver():
    tree = ast.parse(Path(flowsheet.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for name in names:
                assert {"produced_water", "lithium_extraction"}.isdisjoint(
                    name.split(".")
                )
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            assert node.name not in {
                "_ipopt",
                "_kkt",
                "_scaled_kkt",
                "SolventExtractionScaler",
                "configure_asl",
                "initialize",
                "solve",
            }


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    pytest.importorskip("epcsaft")
    if not SolverFactory("ipopt").available(False):
        pytest.skip("IPOPT required")
    results = {}
    for count, rate in ((1, 1), (3, 1), (3, 5)):
        model = flowsheet.build_flowsheet(
            count, aqueous_flow_l_h=rate, organic_flow_l_h=rate
        )
        flowsheet.solve_flowsheet(model, tmp_path_factory.mktemp("zinc"))
        results[count, rate] = model, flowsheet.certify_flowsheet(model)
    return results


@pytest.mark.component
@pytest.mark.parametrize("count", [1, 3])
def test_topology(cases, count):
    model, _ = cases[count, 1]
    fs = model.fs
    units = {
        b.local_name
        for b in fs.component_data_objects(Block, descend_into=False)
        if isinstance(b, UnitModelBlockData)
    }
    assert units == {
        "aqueous_feed",
        "organic_feed",
        "extraction",
        "raffinate",
        "loaded_organic",
    }
    assert isinstance(fs.extraction, SolventExtraction)
    assert isinstance(fs.aqueous_feed, Feed) and isinstance(fs.organic_feed, Feed)
    assert isinstance(fs.raffinate, Product) and isinstance(fs.loaded_organic, Product)
    arcs = list(fs.component_objects(Arc, descend_into=False))
    assert len(arcs) == 4
    for source, destination in (
        (fs.aqueous_feed.outlet, fs.extraction.aqueous_inlet),
        (fs.organic_feed.outlet, fs.extraction.organic_inlet),
        (fs.extraction.aqueous_outlet, fs.raffinate.inlet),
        (fs.extraction.organic_outlet, fs.loaded_organic.inlet),
    ):
        assert any(
            a.source is source
            and a.destination is destination
            and a.expanded_block is not None
            for a in arcs
        )
    assert degrees_of_freedom(model) == 0
    assert not any(
        cls.__name__ == "EpcsaftBlockData"
        for b in model.component_data_objects(Block)
        for cls in type(b).__mro__
    )
    assert not any(
        c.active for c in fs.extraction.distribution_extent_constraint.values()
    )
    for reaction in fs.extraction.mscontactor.heterogeneous_reactions.values():
        assert reaction.derivatives == "first_order"
        assert len(reaction.equilibrium_constraint) == 4
    for s in ("x", "a", "hso4", "znso4"):
        assert fs.boundary[s].fixed and fs.boundary[s].value == 0
    assert fs.organic_feed.flow_mol_comp[0, "x"].fixed


def _check_intensives(row, reference):
    for key in ("D_Zn", "D_eos", "E_Zn", "pH"):
        assert row[key] == pytest.approx(
            reference[key], abs=0.005 if key == "pH" else 0.0005
        )
    assert row["density"] == pytest.approx(reference["density"], abs=0.05)


@pytest.mark.component
@pytest.mark.parametrize("count, rate", [(1, 1), (3, 1), (3, 5)])
def test_certification(cases, count, rate):
    _, report = cases[count, rate]
    assert len(report["stages"]) == count
    solution = report["solution"]
    assert solution["termination"] == "optimal"
    assert solution["options"]["hessian_approximation"] == "limited-memory"
    for key in ("kkt", "scaled_kkt"):
        assert max(map(abs, solution[key].values())) < 1e-10
    for row in [report, *report["stages"]]:
        for key in ("closure", "relative_closure"):
            assert set(row[key]) == {"Z", "S", "L", "W_T", "I_T", "Q"}
            assert max(map(abs, row[key].values())) < 1e-11
    for row in report["stages"]:
        _check_intensives(row, row["direct"])
        assert row["max_outlet_difference"] < 1e-11 * rate
        assert max(map(abs, row["affinity"].values())) < 1e-10
    if count == 1:
        assert report["E_overall"] == pytest.approx(28.7, abs=0.05)
    else:
        assert report["E_overall"] > cases[1, 1][1]["E_overall"] + 15


@pytest.mark.component
def test_throughput(cases):
    nominal, scaled = (cases[3, q][1] for q in (1, 5))
    assert nominal["E_overall"] == pytest.approx(scaled["E_overall"], abs=0.05)
    for row, other in zip(nominal["stages"], scaled["stages"], strict=True):
        _check_intensives(row, other)
        assert other["amounts"] == pytest.approx(
            {s: 5 * v for s, v in row["amounts"].items()}, rel=1e-10
        )
    for name, stream in nominal["streams"].items():
        assert scaled["streams"][name] == pytest.approx(
            {s: 5 * v for s, v in stream.items()}, rel=1e-10
        )
