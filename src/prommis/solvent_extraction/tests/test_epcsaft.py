#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Native extraction interfaces on small, non-electrolyte test systems."""

import ast
import json
import subprocess
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import pyomo.environ as pe

from idaes.core import FlowDirection, FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.unit_models import MSContactor

import numpy as np
import pytest

from prommis.solvent_extraction import epcsaft as sx


@pytest.mark.unit
def test_optional_imports():
    tree = ast.parse(Path(sx.__file__).read_text())
    imports = [
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ]
    imports.extend(
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    )
    assert not any("produced_water" in name for name in imports)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules.update(epcsaft=None, epcsaft_pse=None)
from prommis.solvent_extraction import epcsaft
try:
    epcsaft._engine()
except ModuleNotFoundError as error:
    assert error.name == "epcsaft" and "install epcsaft" in str(error)
else:
    raise AssertionError("missing Engine accepted")
""",
        ],
        check=True,
    )


def _mixture(*alkanes):
    # Synthetic interface tests only. Set unlike dispersion corrections to zero.
    engine = pytest.importorskip("epcsaft")
    if not hasattr(engine, "installed_packet_root"):
        pytest.skip(
            "These test mixtures require the bundled ePC-SAFT parameter packets"
        )
    data = engine.parameters.parameter_document(
        engine.installed_packet_root(),
        [
            ("feos-gross-sadowski-2002/1", ("water",)),
            ("feos-gross-sadowski-2001/1", alkanes),
        ],
        k_ij=dict.fromkeys(combinations(("water", *alkanes), 2), 0.0),
    )
    # The entrainment policy uses the flowsheet component name "diluent".
    data = json.loads(json.dumps(data).replace('"hexane"', '"diluent"'))
    return engine.Mixture(engine.Parameters.from_mapping(data))


@pytest.mark.component
def test_single_problem_adapter():
    """Ordinary single-Problem LLE uses the installed adapter directly."""
    adapter = pytest.importorskip("epcsaft_pse")
    mixture = _mixture("hexane")
    eq = pytest.importorskip("epcsaft.equilibrium")
    model = pe.ConcreteModel()
    model.fs = fs = FlowsheetBlock(dynamic=False)
    ids = mixture.component_ids
    phases, streams = [], {}
    for name, direction, guess in (
        ("aqueous", FlowDirection.forward, (0.999, 0.001)),
        ("organic", FlowDirection.backward, (0.001, 0.999)),
    ):
        props = sx.MolarFlowParameters(phase=name, species=ids)
        fs.add_component(name + "_properties", props)
        streams[name] = dict(
            property_package=props,
            flow_direction=direction,
            has_energy_balance=False,
            has_pressure_balance=False,
        )
        phases.append(
            eq.Phase(name, kind="liquid", support=ids, composition_guess=guess)
        )
    fs.unit = unit = MSContactor(number_of_finite_elements=1, streams=streams)
    for phase in phases:
        for s, n in zip(ids, phase.composition_guess):
            getattr(unit, phase.name + "_inlet_state")[0].flow_mol_comp[s].fix(n)
            getattr(unit, phase.name)[0, 1].flow_mol_comp[s].set_value(n)
    problem = eq.Problem(
        T=298.15, P=1e5, phases=phases, feed=eq.Amounts(dict.fromkeys(ids, 1.0))
    )
    result = adapter.adapt_mscontactor(
        unit,
        model=mixture,
        problem=problem,
        temperature=problem.T,
        pressure=problem.P,
        identity_component="water",
    )
    direct = eq.solve_equilibrium(mixture, problem)
    assert direct.success
    block = result.stages[0, 1].equilibrium
    for j, s in enumerate(ids):
        _, amount = block.conserved["aqueous", s]
        # The adapter exposes mol/s, whereas the test streams use mol/h.
        expected = direct.amounts[0] * direct.phase_mole_fractions(0)[j]
        assert pe.value(amount) * 3600 == pytest.approx(expected)
    assert degrees_of_freedom(model) == 0


WATER, DILUENT, ISOMER, ABSENT = SPECIES = (
    "water",
    "diluent",
    "2-methylpentane",
    "3-methylpentane",
)
AQ = {WATER: 4.0}
ORG = {DILUENT: 2.0, ISOMER: 0.0, ABSENT: 0.0}
PROFILE = {WATER: 4.0, DILUENT: 1.5, ISOMER: 0.5, ABSENT: 0.0}


@pytest.fixture
def chemistry():
    """One isomerization, an affine solvent inventory and an absent isomer."""
    mixture = _mixture("hexane", ISOMER)
    eq = pytest.importorskip("epcsaft.equilibrium")
    problem = eq.Problem(
        T=298.15,
        P=1e5,
        phases=[
            eq.Phase(
                "aqueous", kind="liquid", support=(WATER,), composition_guess=[1.0]
            ),
            eq.Phase(
                "organic",
                kind="liquid",
                support=(DILUENT, ISOMER),
                composition_guess=[0.5, 0.5],
            ),
        ],
        feed=eq.Amounts({WATER: 4.0, DILUENT: 2.0, ISOMER: 0.0}),
        reactions=[
            eq.Reaction(
                {DILUENT: -1, ISOMER: 1}, name="isomerization", equilibrium_constant=1.0
            )
        ],
    )
    return sx.Chemistry(
        SPECIES,
        ((WATER,), SPECIES[1:]),
        ((1, 0, 0, 0), (0, 1, 1, 1)),
        (0,) * 4,
        (WATER, "total", ISOMER),
        (0, 0, 0),
        ((1, 0, 0), (0, 1, -1), (0, 0, 1)),
        mixture,
        problem,
        None,
        parameters=(("total", 2.0),),
        continuation=eq.Continuation(
            initial_step=0.25, minimum_step=1 / 64, max_steps=64, max_retries_per_step=4
        ),
        identity_component=WATER,
        minimum_gap=0.1,
        packet_id="test/1",
        fit_packet_id="test/1",
        fit_id="test-fit",
        reaction_coordinates=("isomerization",),
    )


@pytest.mark.unit
def test_profile_and_clone(chemistry):
    model = sx.build_stages(chemistry, AQ, ORG, 2, profiles=[PROFILE] * 2)
    assert model.case.incoming(2, ISOMER) is model.fs.boundary[ISOMER]
    assert model.fs.boundary[ISOMER].fixed
    clone = model.clone()
    sx.initialize(clone, [PROFILE, {**PROFILE, ISOMER: 0.75}])
    assert pe.value(clone.case.incoming(1, ISOMER)) == 0.75
    assert pe.value(model.case.incoming(1, ISOMER)) == 0.5
    unit = clone.fs.extraction.mscontactor
    assert pe.value(unit.heterogeneous_reaction_extent[0, 1, ISOMER]) == -0.25
    assert (
        pe.value(
            unit.organic_heterogeneous_reactions_generation[0, 1, "organic", DILUENT]
        )
        == 0.25
    )
    for invalid in (
        [PROFILE],
        [PROFILE, AQ],
        [PROFILE, {**PROFILE, ISOMER: -1}],
        [PROFILE, {**PROFILE, ISOMER: np.nan}],
    ):
        with pytest.raises(ValueError, match="retained"):
            sx.initialize(model, invalid)


@pytest.mark.unit
def test_declaration(chemistry):
    for supports in (((WATER, DILUENT), SPECIES[1:]), ((WATER,), SPECIES[1:3])):
        with pytest.raises(ValueError, match="disjoint, complete"):
            replace(chemistry, supports=supports)
    with pytest.raises(ValueError, match="packet"):
        replace(chemistry, packet_id="test/2")
    with pytest.raises(ValueError, match="reaction coordinates"):
        replace(chemistry, reaction_coordinates=("other",))
    with pytest.raises(ValueError, match="independent"):
        sx.build_stages(
            replace(chemistry, conservation=chemistry.conservation[:1] * 2), AQ, ORG, 1
        )
    model = sx.build_stages(chemistry, AQ, ORG, 1)
    reactions = model.fs.extents
    matrix = np.array(
        [
            [
                reactions.reaction_stoichiometry.get((r, phase, s), 0)
                for r in reactions.reaction_idx
            ]
            for phase, support in zip(("aqueous", "organic"), chemistry.supports)
            for s in support
        ]
    )
    basis = np.asarray(chemistry.conservation)
    assert np.linalg.norm(basis @ matrix, ord=np.inf) <= 1e-12
    assert np.linalg.matrix_rank(matrix) == len(SPECIES) - np.linalg.matrix_rank(basis)


@pytest.mark.unit
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("loss", [0.0, 0.2])
def test_entrainment(chemistry, count, loss):
    from prommis.produced_water.extraction import stage

    fraction = loss / ORG[DILUENT]
    reduced = {s: n if s == WATER else n * (1 - fraction) for s, n in PROFILE.items()}
    profiles = [reduced] * (count - 1) + [PROFILE]
    model = stage.build_stages(
        chemistry,
        AQ,
        ORG,
        count,
        profiles=profiles,
        raffinate_diluent_loss=loss,
        raffinate_water_basis=AQ[WATER],
    )
    fs = model.fs
    unit = fs.extraction.mscontactor
    assert hasattr(fs, "raffinate_entrained_organic") == bool(loss)
    for k in fs.stages:
        reaction = unit.heterogeneous_reactions[0, k]
        assert pe.value(reaction.equilibrium_amount[ABSENT]) == 0.0
        assert pe.value(model.case.incoming(k, "total")) == pytest.approx(
            2.0 if k == count else 2.0 - loss
        )
        for s in ORG:
            entering = ORG[s] if k == count else profiles[k][s]
            if k == count - 1:
                entering -= fraction * PROFILE[s]
            assert pe.value(model.case.incoming(k, s)) == pytest.approx(entering)
            balance = unit.organic_material_balance[0, k, s]
            assert pe.value(balance.body - balance.lower) == pytest.approx(0.0)
        expected = profiles[k - 1][ISOMER] if k == count else 0.0
        assert pe.value(
            unit.heterogeneous_reaction_extent[0, k, ISOMER]
        ) == pytest.approx(expected)
        # The native external function must consume the same adjusted controls.
        args = reaction.equilibrium_amount[ISOMER].expr.args
        for i, s in enumerate(chemistry.control_species):
            assert args[2 + i] is model.case.incoming(k, s)
    if loss:
        fs.boundary[WATER].fix(2 * AQ[WATER])
        assert pe.value(fs.raffinate_entrained_fraction) == pytest.approx(2 * fraction)
        for s in ORG:
            assert pe.value(fs.raffinate_entrained_organic[s]) == pytest.approx(
                2 * fraction * PROFILE[s]
            )


@pytest.mark.component
@pytest.mark.parametrize("normalization", [0.5, 4.0])
def test_scaled_solve(chemistry, normalization, tmp_path):
    if not pe.SolverFactory("ipopt").available(False):
        pytest.skip("IPOPT required")
    model = sx.build_stages(chemistry, AQ, ORG, 1, profiles=[PROFILE])
    result = sx.solve(
        model, tmp_path, closure_tolerance=1e-10, throughput_normalization=normalization
    )
    assert result["options"]["constr_viol_tol"] == (
        1e-10 if normalization < 1 else 2.5e-11
    )
    assert result["scaled_kkt"]["feasibility"] <= result["options"]["constr_viol_tol"]
    outlet = model.fs.stage[1].outlet
    assert pe.value(outlet[DILUENT] + outlet[ISOMER]) == pytest.approx(2.0)
    assert pe.value(outlet[ABSENT]) == pytest.approx(0.0)
