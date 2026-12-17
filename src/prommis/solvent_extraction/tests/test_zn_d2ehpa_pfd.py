#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Check the zinc extraction diagram against the native flowsheet."""

import ast
import subprocess
import sys
from pathlib import Path

from pyomo.environ import Block
from pyomo.network import Arc

from idaes.core import FlowDirection, UnitModelBlockData
from idaes.models.unit_models import Feed, Product

import pytest

from prommis.solvent_extraction.solvent_extraction import SolventExtraction
from prommis.solvent_extraction.zn_d2ehpa import plotting


@pytest.mark.unit
def test_optional_imports():
    # Load the renderer alone without site packages. The parent package
    # initializes Pyomo, which may itself import Matplotlib.
    subprocess.run([sys.executable, "-S", plotting.__file__], check=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules.update(epcsaft=None, epcsaft_pse=None)
from prommis.solvent_extraction.zn_d2ehpa import plotting
""",
        ],
        check=True,
    )


@pytest.mark.unit
def test_independent_diagram():
    tree = ast.parse(Path(plotting.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in [
                getattr(node, "module", None) or "",
                *(a.name for a in node.names),
            ]:
                assert {"produced_water", "lithium_extraction"}.isdisjoint(
                    name.split(".")
                )


@pytest.mark.unit
def test_tutorial_asset():
    root = Path(__file__).resolve().parents[4]
    asset = (
        root / "docs/tutorials/solvent_extraction/zn_d2ehpa/assets/zn_d2ehpa_pfd.png"
    )
    assert asset.stat().st_size > 0


@pytest.fixture
def diagram(stages):
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    ax = plotting.draw_pfd(stages)
    ax.figure.canvas.draw()
    yield ax
    plt.close(ax.figure)


@pytest.mark.unit
@pytest.mark.parametrize("stages", [1, 3])
def test_diagram(stages, diagram):
    assert len(plotting.PFD_UNIT_REGISTRY) == 5
    assert len(plotting.PFD_STREAM_REGISTRY) == 4
    labels = [item.get_text() for item in diagram.texts]
    for label in (
        "Aqueous feed",
        "Organic feed",
        "Extraction",
        "Raffinate",
        "Loaded organic",
        "Aqueous in",
        "Aqueous out",
        "Organic in",
        "Organic out",
    ):
        assert labels.count(label) == 1
    assert ("1 equilibrium stage" if stages == 1 else "3 equilibrium stages") in labels
    assert any("illustrative_limited" in label for label in labels)


@pytest.mark.component
@pytest.mark.parametrize("stages", [1, 3])
def test_pfd_unit_and_arc_parity(stages, diagram):
    pytest.importorskip("epcsaft")
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    from prommis.solvent_extraction.zn_d2ehpa import flowsheet

    fs = flowsheet.build_flowsheet(stages=stages).fs
    units = {
        b.local_name: b
        for b in fs.component_data_objects(Block, descend_into=False)
        if isinstance(b, UnitModelBlockData)
    }
    arcs = {a.local_name: a for a in fs.component_objects(Arc, descend_into=False)}
    symbols = {p.get_gid(): p for p in diagram.patches if isinstance(p, FancyBboxPatch)}
    arrows = {p.get_gid(): p for p in diagram.patches if isinstance(p, FancyArrowPatch)}
    assert len(diagram.patches) == 9
    assert units.keys() == symbols.keys() == plotting.PFD_UNIT_REGISTRY.keys()
    assert arcs.keys() == arrows.keys() == plotting.PFD_STREAM_REGISTRY.keys()
    assert len(units) == 5 and len(arcs) == 4
    config = fs.extraction.config
    assert config.number_of_finite_elements == stages
    assert config.aqueous_stream.flow_direction == FlowDirection.forward
    assert config.organic_stream.flow_direction == FlowDirection.backward
    classes = {Feed: "IDAES", Product: "IDAES", SolventExtraction: "PrOMMiS"}
    for name, unit in units.items():
        cls = next(c for c in classes if isinstance(unit, c))
        entry = plotting.PFD_UNIT_REGISTRY[name]
        assert (entry.model, entry.library) == (cls.__name__, classes[cls])
        labels = [
            t.get_text()
            for t in diagram.texts
            if symbols[name].get_bbox().contains(*t.get_position())
        ]
        assert entry.label in labels
        assert f"{entry.library} · {entry.model}" in labels
        if unit is fs.extraction:
            assert f"{stages} equilibrium stage{'s' if stages != 1 else ''}" in labels

    for name, arc in arcs.items():
        stream = plotting.PFD_STREAM_REGISTRY[name]
        assert arc.source is getattr(units[stream.source], stream.outlet)
        assert arc.destination is getattr(units[stream.destination], stream.inlet)
        assert name.startswith(stream.phase + "_")
        assert stream.label == name.replace("_", " ").capitalize()
        # Check the drawn shaft and arrowhead against the actual symbol edges.
        path = arrows[name].get_path()
        vertices = path.vertices[path.codes != path.CLOSEPOLY]
        x, y = vertices[0]
        direction = 1 if stream.phase == "aqueous" else -1
        tip = vertices[(direction * vertices[:, 0]).argmax()]
        assert direction * (tip[0] - x) > 0
        assert tip[1] == pytest.approx(y)
        source = symbols[stream.source].get_bbox()
        target = symbols[stream.destination].get_bbox()
        assert source.ymin < y < source.ymax and target.ymin < y < target.ymax
        assert x == pytest.approx(
            source.xmax if direction == 1 else source.xmin, abs=0.1
        )
        assert tip[0] == pytest.approx(
            target.xmin if direction == 1 else target.xmax, abs=0.1
        )
        label = next(t for t in diagram.texts if t.get_text() == stream.label)
        assert label.get_position()[0] == pytest.approx((x + tip[0]) / 2, abs=0.1)
        assert y < label.get_position()[1] < y + 0.4
