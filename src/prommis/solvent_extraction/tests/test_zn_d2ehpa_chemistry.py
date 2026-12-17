#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Zinc packet admission, direct contacts and native equilibrium closure."""

import ast
import subprocess
import sys
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

import pyomo.environ as pe

from idaes.core.util.model_statistics import degrees_of_freedom

import numpy as np
import pytest

from prommis.solvent_extraction import epcsaft as sx
from prommis.solvent_extraction import zn_d2ehpa as zinc


@pytest.mark.unit
def test_optional_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules.update(epcsaft=None, epcsaft_pse=None)
from prommis.solvent_extraction import zn_d2ehpa as zinc
metadata = zinc.packet_metadata()
assert metadata["release_disposition"] == "illustrative_limited"
assert metadata["reference_cases"][41] == dict(znso4_M=0.05,h2so4_M=0.0005,d2ehpa_M=0.1,na2so4_M=0,aqueous_flow_l_h=1,organic_flow_l_h=1)
for operation in (zinc.build_chemistry, lambda:zinc.feed_inventory(**metadata["reference_cases"][41]), lambda:zinc.solve_contact({},{}),lambda:zinc.certify_contact({},{})):
    try:
        operation()
    except ModuleNotFoundError as exc:
        assert exc.name == "epcsaft" and "pip install epcsaft" in str(exc)
    else:
        raise AssertionError("Engine dependency not enforced")
""",
        ],
        check=True,
    )


@pytest.mark.unit
def test_package_imports():
    for path in Path(zinc.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
                for name in names:
                    assert {"produced_water", "lithium_extraction"}.isdisjoint(
                        name.split(".")
                    )


@pytest.mark.unit
def test_release_checksum(tmp_path):
    raw = (files(zinc) / "data" / "packet.json").read_bytes()
    assert sha256(raw).hexdigest() == zinc.PACKET_SHA256
    path = tmp_path / "packet.json"
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="checksum"):
        zinc.load_packet(path)
    assert zinc.load_packet(path, verify_checksum=False) == zinc.load_packet()


@pytest.mark.unit
@pytest.mark.parametrize(
    "path,value",
    [
        (("parameters_sha256",), "bad"),
        (("molecular_packet_sha256",), "bad"),
        (("standard_states", "fit_json_sha256"), "bad"),
        (("standard_states", "ln_K_EOS", "sodium_free", "X"), None),
        (("parameters", "model_coefficients"), None),
        (("species", 0), "unknown"),
        (("supports", "sodium_free", "phases", "organic", 0), "water"),
        (("supports", "sodium_free", "phases", "aqueous", 0), None),
        (("conservation", "sodium_bearing", "B", 0), [0] * 12),
        (("conservation", "sodium_free", "N", 0, 0), 2),
        (("reactions", "X", "zn"), -2),
        (("reactions", "D"), {}),
        (("operating_domain", "temperature_K"), 25),
        (("packet_id",), "unknown"),
    ],
)
def test_reject_declaration(path, value):
    packet = zinc.load_packet()
    target = packet
    for key in path[:-1]:
        target = target[key]
    if value is None:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    with pytest.raises(ValueError):
        zinc.build_chemistry(packet=packet)


@pytest.mark.unit
def test_reject_support_and_feeds():
    with pytest.raises(ValueError, match="support"):
        zinc.build_chemistry("other")
    for args in [
        (0, 0, 0.1),
        (0.05, -0.001, 0.1),
        (0.05, 0.01, 0.1, 1),
        (0.05, 0.0005, 0.1, 3),
        (0.05, 0.0005, 0.1, 0, 0),
    ]:
        with pytest.raises(ValueError):
            zinc.feed_inventory(*args)


@pytest.mark.unit
@pytest.mark.parametrize("support,size", [("sodium_free", 6), ("sodium_bearing", 7)])
def test_stoichiometry(support, size):
    doc = zinc.load_packet()
    basis = doc["conservation"][support]
    spec = doc["supports"][support]
    b, n = np.array(basis["B"]), np.array(basis["N"])
    nu = np.array(
        [
            [doc["reactions"][r].get(i, 0) for r in spec["reactions"]]
            for i in spec["species"]
        ]
    )
    charge = np.array([doc["charges"][i] for i in spec["species"]])
    assert np.linalg.matrix_rank(b) == size
    assert np.linalg.matrix_rank(n) == np.linalg.matrix_rank(nu) == size - 2
    for matrix in (n, nu):
        assert np.linalg.norm(b @ matrix, np.inf) <= 1e-12
        assert not np.any(charge @ matrix)
    assert not np.any(charge @ doc["feed_matrix"][support])


def _check_closure(result):
    assert max(map(abs, result["closure"].values())) < 1e-12
    assert max(map(abs, result["relative_closure"].values())) < 1e-12
    assert max(map(abs, result["affinity"].values())) < 1e-9


@pytest.mark.component
@pytest.mark.parametrize("row", [1, 41, 78])
def test_replay(row):
    pytest.importorskip("epcsaft")
    meta = zinc.packet_metadata()
    case = next(
        c for c in meta["qualification"]["replay_fixtures"] if c["source_row"] == row
    )
    feeds = zinc.feed_inventory(**meta["reference_cases"][row])
    chemistry = zinc.build_chemistry(case["support"])
    assert len(chemistry.species) == (12 if row == 78 else 10)
    assert not np.any(np.array(chemistry.charges) @ chemistry.feed_matrix)
    result = zinc.solve_contact(*feeds)
    for key, value in case["expected"].items():
        assert result[{"D": "D_Zn", "E": "E_Zn"}.get(key, key)] == pytest.approx(
            value, rel=1e-10, abs=1e-12
        )
    _check_closure(result)


@pytest.mark.component
def test_native_contact(tmp_path):
    pytest.importorskip("epcsaft")
    if not pe.SolverFactory("ipopt").available(False):
        pytest.skip("IPOPT required")
    feeds = zinc.feed_inventory(**zinc.packet_metadata()["reference_cases"][41])
    direct = zinc.solve_contact(*feeds)
    chemistry = zinc.build_chemistry()
    model = sx.build_stages(chemistry, *feeds, 1, first_order=True)
    sx.initialize(
        model,
        [
            zinc.load_packet()["qualification"]["replay_fixtures"][1][
                "initial_guess_mol"
            ]
        ],
    )
    assert degrees_of_freedom(model) == 0
    assert not any(
        cls.__name__ == "EpcsaftBlockData"
        for block in model.component_data_objects(pe.Block)
        for cls in type(block).__mro__
    )
    sx.solve(
        model,
        tmp_path,
        closure_tolerance=1e-10,
        throughput_normalization=1,
        hessian="limited-memory",
    )
    amounts = {i: pe.value(v) for i, v in model.fs.stage[1].outlet.items()}
    native = chemistry.certify({**feeds[0], **feeds[1]}, amounts)
    assert amounts == pytest.approx(direct["amounts"], rel=1e-10, abs=1e-12)
    assert {"na", "naso4"}.isdisjoint(amounts)
    assert abs(native["D_Zn"] - direct["D_Zn"]) < 5e-4
    assert abs(native["E_Zn"] - direct["E_Zn"]) * 100 < 0.05
    _check_closure(native)
