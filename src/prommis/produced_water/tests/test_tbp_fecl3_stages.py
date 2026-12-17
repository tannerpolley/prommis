#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Conserving limiting cases for the TBP–ferric chloride contact train."""

import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pyomo.environ as pe
from pyomo.core.base.block import ScalarBlock
from pyomo.util.check_units import assert_units_consistent

from idaes.core.util.model_statistics import degrees_of_freedom

import numpy as np
import pytest

from prommis.produced_water.extraction import tbp_fecl3_stages as tbp
from prommis.produced_water.process.routes import MissingDependency


def _section(ions, *rates, ratio=1):
    return tbp.TBPSection(
        {"H2O_aq": 50, **ions}, ratio, stages=len(rates) or 1, extents=rates
    )


def _recipe():
    return tbp.TBPCircuitRecipe(
        sections={
            "extraction": _section(
                {"Li_aq": 0.5, "Cl_aq": 0.5},
                {"exchange_na": 0.0625},
                {"exchange_na": 0.0625},
            ),
            "scrub": _section({"Li_aq": 0.25, "Cl_aq": 0.25}),
            "strip": _section(
                {"H_aq": 0.5, "Cl_aq": 0.5}, {"strip_li": 0.125}, ratio=2
            ),
            "regeneration": _section(
                {"Na_aq": 0.25, "OH_aq": 0.25, "H_aq": 0.0625, "Cl_aq": 0.0625},
                {"regenerate": 0.125, "neutralize": 0.0625},
            ),
        },
        organic_l_h=1,
        organic_mol_l={"Na_R_org": 0.25, "TBP_org": 1, "diluent_org": 2},
    )


@pytest.mark.unit
def test_exchange_and_regeneration():
    train = tbp.build_tbp_circuit(_recipe())
    train.initialize()
    assert degrees_of_freedom(train.model) == 0
    assert_units_consistent(train.model)
    assert len(train.stages) == 5
    assert pe.value(train.stages["extraction", 2]["Li_aq"]) == pytest.approx(0.375)
    assert pe.value(train.stages["extraction", 1]["L_R_org"]) == pytest.approx(0.125)
    assert pe.value(train.stages["extraction", 2]["Na_aq"]) == pytest.approx(0.125)
    assert pe.value(train.stages["strip", 1]["H_R_org"]) == pytest.approx(0.125)
    assert pe.value(train.ledgers["strip_effluent"]["Li_aq"]) == pytest.approx(0.125)
    assert {k: pe.value(v) for k, v in train.ledgers["acid"].items()} == pytest.approx(
        dict(initial=0.25, net=0.125, residual=0.125, strip_li=0.125, other_sinks=0)
    )
    regenerated = train.stages["regeneration", 1]
    assert pe.value(regenerated["Na_R_org"]) == pytest.approx(0.25)
    assert pe.value(regenerated["H2O_aq"]) == pytest.approx(50.1875)
    assert pe.value(regenerated["OH_aq"]) == pytest.approx(0.0625)
    assert pe.value(regenerated["Na_aq"]) == pytest.approx(0.125)
    train.verify_adapter_blocks()
    train.stages["strip", 1]["Cl_aq"].set_value(0.01)
    with pytest.raises(ValueError, match="charge"):
        train.verify_conservation()


@pytest.mark.component
@pytest.mark.solver
def test_square_solve():
    solver = pe.SolverFactory("ipopt")
    if not solver.available(False):
        pytest.skip("IPOPT is required")
    train = tbp.build_tbp_circuit(_recipe())
    train.initialize()
    acid = train.ledgers["acid"]["residual"]
    acid.set_value(0.16)
    # Keep zero-inventory components at zero inside IPOPT's relaxed bounds.
    pe.assert_optimal_termination(
        solver.solve(train.model, options={"bound_push": 1e-10})
    )
    assert pe.value(acid) == pytest.approx(0.125)
    train.verify_conservation()


@pytest.mark.unit
@pytest.mark.parametrize(
    "topology,carrier,sites", [("mg_r2", "MgR2_org", 2), ("mg_cl_r", "MgClR_org", 1)]
)
def test_magnesium_inversion_and_scrub(topology, carrier, sites):
    chem = tbp.TBPStageChemistry(mg_topology=topology)
    for name in tbp.SECTIONS:
        reactions = chem.reactions(name)
        a, n = tbp.check_stoichiometry_and_rank(chem, reactions)
        np.testing.assert_array_equal(a @ n, 0)
        assert np.linalg.matrix_rank(n) == len(reactions)
    inversion = tbp.build_tbp_stage(
        "scrub",
        _section({"Mg_aq": 1, "Cl_aq": 2}, {"invert_mg": 1}),
        {"H_R_org": sites},
        organic_l_h=1,
        chemistry=chem,
    )
    inversion.initialize()
    out = inversion.stages["scrub", 1]
    assert pe.value(out[carrier]) == 1
    assert pe.value(out["H_aq"]) == pe.value(out["Cl_aq"]) == sites
    wash = tbp.build_tbp_stage(
        "scrub",
        _section({"Li_aq": sites, "Cl_aq": sites}, {"exchange_mg": 1}),
        {carrier: 1},
        organic_l_h=1,
        chemistry=chem,
    )
    wash.initialize()
    out = wash.stages["scrub", 1]
    assert pe.value(out["L_R_org"]) == sites
    assert pe.value(out["Mg_aq"]) == 1
    assert pe.value(out["Cl_aq"]) == 2
    assert pe.value(out[carrier]) == 0


@pytest.mark.unit
def test_reject_rank_charge_and_inventory_defects():
    chem = tbp.TBPStageChemistry()
    rows = chem.reactions("extraction")
    with pytest.raises(ValueError, match="Dependent"):
        tbp.check_stoichiometry_and_rank(chem, dict(rows, duplicate=rows["load_li"]))
    with pytest.raises(ValueError, match="conservation"):
        tbp.check_stoichiometry_and_rank(chem, {"bad": dict(rows["load_li"], Cl_aq=-3)})
    with pytest.raises(ValueError, match="charge"):
        tbp.build_tbp_stage(
            "extraction", _section({"Fe_aq": 1, "Cl_aq": 2}), {}, organic_l_h=1
        )
    with pytest.raises(ValueError, match="organic species"):
        tbp.build_tbp_stage("strip", _section({}), {"Li_aq": 1}, organic_l_h=1)


@pytest.mark.unit
def test_trace_exchange_preserves_sign():
    contact = _section({"Li_aq": 1e-9, "Cl_aq": 1e-9}, {"exchange_na": 1e-10})
    train = tbp.build_tbp_stage(
        "extraction", contact, {"Na_R_org": 0.15}, organic_l_h=1
    )
    train.initialize()
    outlet = train.stages["extraction", 1]
    assert pe.value(outlet["Li_aq"]) == pytest.approx(
        9e-10, rel=tbp.CLOSURE_RTOL, abs=0
    )
    assert pe.value(outlet["L_R_org"]) == pytest.approx(
        1e-10, rel=tbp.CLOSURE_RTOL, abs=0
    )


@pytest.mark.unit
def test_fresh_loading_and_capacity():
    case = tbp.build_tbp_stage(
        "extraction",
        _section({"Fe_aq": 1, "Cl_aq": 4, "Li_aq": 1}, {"load_li": 1}),
        {"TBP_org": 3},
        organic_l_h=1,
    )
    case.initialize()
    out = case.stages["extraction", 1]
    assert pe.value(out["L_R_org"]) == 1
    assert pe.value(out["TBP_org"]) == 1
    assert pe.value(out["H2O_aq"]) == 48
    assert pe.value(out["Cl_aq"]) == pe.value(out["Fe_aq"]) == 0
    assert tbp.check_fe_capacity(0, 0) == 0
    assert tbp.check_fe_capacity(1, 6, h=1, na=1, mg_r2=1, mg_cl_r=1) == -5
    for li, fe in ((1, 0), (1.1, 1)):
        with pytest.raises(ValueError, match="Fe capacity"):
            tbp.check_fe_capacity(li, fe)
    with pytest.raises(ValueError, match="Fe capacity"):
        tbp.check_fe_capacity(1, 2, mg_r2=1)
    with pytest.raises(ValueError, match="nonnegative"):
        tbp.build_tbp_stage(
            "extraction",
            _section({"Li_aq": 1, "Cl_aq": 1}, {"load_li": 1}),
            {"TBP_org": 3},
            organic_l_h=1,
        ).initialize()


@pytest.mark.unit
def test_reverse_strip_acid_requires_protonated_carrier():
    contact = _section({"Li_aq": 1, "Cl_aq": 1}, {"strip_li": -1})
    case = tbp.build_tbp_stage("strip", contact, {"H_R_org": 1}, organic_l_h=1)
    case.initialize()
    assert pe.value(case.ledgers["acid"]["net"]) == -1
    assert pe.value(case.ledgers["acid"]["residual"]) == 1
    assert pe.value(case.stages["strip", 1]["L_R_org"]) == 1
    with pytest.raises(ValueError, match="nonnegative"):
        tbp.build_tbp_stage("strip", contact, {}, organic_l_h=1).initialize()


@pytest.mark.unit
def test_acid_limit():
    li = 2.10 / 6.941
    acid = 2.5 / 15
    assert round(100 * tbp.check_acid_exhaustion(li, acid), 1) == 55.1
    assert 0.803 * li - acid == pytest.approx(0.0763, abs=0.00005)
    with pytest.raises(ValueError, match="acid"):
        tbp.check_acid_exhaustion(li, acid, stripped=0.803 * li)
    with pytest.raises(ValueError, match="acid"):
        tbp.check_acid_exhaustion(li, acid, stripped=acid, other_sinks=0.01)
    case = tbp.build_tbp_stage(
        "strip",
        _section({"H_aq": 2.5, "Cl_aq": 2.5}, {"strip_li": 0.803 * li}, ratio=15),
        {"L_R_org": li},
        organic_l_h=1,
    )
    with pytest.raises(ValueError, match="acid"):
        case.initialize()


@pytest.mark.unit
def test_precipitate_requires_destination():
    regeneration = _section(
        {"Fe_aq": 1, "Cl_aq": 3, "Na_aq": 3, "OH_aq": 3}, {"precipitate": 1}
    )
    with pytest.raises(ValueError, match="solids route"):
        tbp.build_tbp_stage("regeneration", regeneration, {}, organic_l_h=1)
    with pytest.raises(ValueError, match="solids route"):
        tbp.check_fe_precipitation(0, saturation_index_upper=0.01)
    case = tbp.build_tbp_stage(
        "regeneration", regeneration, {}, organic_l_h=1, solids_route=True
    )
    case.initialize()
    outlet = case.ledgers["regeneration_effluent"]
    assert pe.value(case.ledgers["solids"]["FeOH3_s"]) == 1
    assert "FeOH3_s" not in outlet
    assert pe.value(outlet["OH_aq"]) == pe.value(outlet["Fe_aq"]) == 0
    assert pe.value(outlet["Na_aq"]) == pe.value(outlet["Cl_aq"]) == 3


@pytest.mark.unit
def test_recycle_and_solvent_sinks():
    train = tbp.build_tbp_circuit(
        replace(
            _recipe(),
            recycle_fraction=0.75,
            scrub_recycle_fraction=0.5,
            entrainment_fraction=0.0625,
            loss_fraction=0.0625,
            dissolution_fraction=0.125,
        )
    )
    train.initialize()
    ledgers = train.ledgers
    assert pe.value(ledgers["scrub_return"]["Li_aq"]) == 0.125
    assert pe.value(ledgers["scrub_effluent"]["Li_aq"]) == 0.125
    assert pe.value(ledgers["recycle"]["Na_R_org"]) == 0.1875
    for s, makeup in (("TBP_org", 0.25), ("diluent_org", 0.5)):
        assert ledgers["makeup"][s] == makeup
        total = sum(
            pe.value(ledgers[k][s])
            for k in ("purge", "entrainment", "dissolution", "loss")
        )
        assert total == pytest.approx(makeup)
        assert pe.value(ledgers["recycle"][s]) == pytest.approx(
            0.75 * 0.875 * makeup / (1 - 0.75 * 0.875)
        )
    with pytest.raises(ValueError, match="splits"):
        tbp.build_tbp_circuit(
            replace(_recipe(), recycle_fraction=0.9, loss_fraction=0.2)
        )


@pytest.mark.component
def test_empirical_without_engine():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules.update(epcsaft=None,epcsaft_pse=None)
from prommis.produced_water.extraction import tbp_fecl3_stages as tbp
case = tbp.build_tbp_stage("strip",tbp.TBPSection({"H_aq":1,"Cl_aq":1,"H2O_aq":50},1,extents=({"strip_li":1},)),
                            {"L_R_org":1},organic_l_h=1)
case.initialize()
tbp.assert_no_duplicate_equilibrium_wrappers(case.model)
assert case.stages["strip",1]["Li_aq"].value == 1
""",
        ],
        check=True,
    )


class EpcsaftBlockData(ScalarBlock):
    """Minimal stand-in for the optional base block."""


class StageEquilibrium(EpcsaftBlockData):
    pass


def _declaration(**options):
    chem = tbp.TBPStageChemistry(mode="epcsaft_adapter")
    aq, org = chem.formulas()
    declaration = tbp.QualifiedEquilibrium(
        "test/1",
        True,
        True,
        object(),
        SimpleNamespace(T=298.15, P=1e5),
        "H2O_aq",
        {s: s for s in aq | org},
    )
    return replace(chem, equilibrium=replace(declaration, **options))


def _adapter_contact(chem):
    return tbp.build_tbp_stage(
        "strip",
        _section({"H_aq": 1, "Cl_aq": 1}, ratio=1),
        {"L_R_org": 1},
        organic_l_h=1,
        chemistry=chem,
    )


@pytest.fixture
def adapter(monkeypatch):
    def reactions(problem, **kwargs):
        row = tbp.TBPStageChemistry().reactions("strip")["strip_li"]
        return tbp.sx.ExtentReactions(
            concrete=True,
            stoichiometry={
                ("strip_li", "aqueous" if s.endswith("_aq") else "organic", s): v
                for s, v in row.items()
            },
        )

    def adapt(ms, **kwargs):
        assert kwargs["counter_ion"] == "Cl_aq"
        ms.equilibrium_stages = pe.Block([0], ms.elements)
        for (t, k), stage in ms.equilibrium_stages.items():
            stage.equilibrium = StageEquilibrium()
            stage.equilibrium.row = pe.Constraint(
                expr=ms.heterogeneous_reaction_extent[t, k, "strip_li"] == 0
            )
        return SimpleNamespace(stages=ms.equilibrium_stages)

    stub = SimpleNamespace(mscontactor_reactions=reactions, adapt_mscontactor=adapt)
    monkeypatch.setitem(sys.modules, "epcsaft", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "epcsaft_pse", stub)
    return stub


@pytest.mark.unit
def test_adapter_ownership(adapter):
    train = _adapter_contact(_declaration())
    train.verify_adapter_blocks()
    assert degrees_of_freedom(train.model) == 0
    assert train.sections["strip"].component("transfer") is None
    with pytest.raises(ValueError, match="wrapper"):
        tbp.assert_no_duplicate_equilibrium_wrappers(train.model)
    stage = train.sections["strip"].mscontactor.equilibrium_stages[0, 1]
    stage.duplicate = StageEquilibrium()
    with pytest.raises(ValueError, match="wrapper"):
        train.verify_adapter_blocks()
    stage.del_component("duplicate")
    train.model.fs.standalone = EpcsaftBlockData()
    with pytest.raises(ValueError, match="wrapper"):
        train.verify_adapter_blocks()


@pytest.mark.component
@pytest.mark.solver
def test_adapter_initialization(adapter):
    solver = pe.SolverFactory("ipopt")
    if not solver.available(False):
        pytest.skip("IPOPT is required")
    solver.options["bound_push"] = 1e-10
    train = _adapter_contact(_declaration())
    train.initialize(solver=solver)
    assert degrees_of_freedom(train.model) == 0
    assert pe.value(train.stages["strip", 1]["L_R_org"]) == pytest.approx(1)


@pytest.mark.unit
def test_no_empirical_fallback(adapter, monkeypatch):
    with pytest.raises(ValueError, match="Barred"):
        _adapter_contact(_declaration(packet_id="iron-iii-chloride-fixed-geometry/1"))
    with pytest.raises(ValueError, match="Unqualified"):
        _adapter_contact(_declaration(qualified=False))
    with pytest.raises(ValueError, match="activity unavailable"):
        _adapter_contact(_declaration(fecl4_activity_available=False))

    def refuse(*args, **kwargs):
        raise RuntimeError("Engine refused equilibrium")

    adapter.adapt_mscontactor = refuse
    with pytest.raises(RuntimeError, match="Engine refused"):
        _adapter_contact(_declaration())
    monkeypatch.setitem(sys.modules, "epcsaft_pse", None)
    with pytest.raises(MissingDependency):
        _adapter_contact(_declaration())


@pytest.mark.unit
@pytest.mark.parametrize("index", [None, 0.01])
@pytest.mark.parametrize(
    "ions, organic",
    [
        ({"FeCl_aq": 1, "OH_aq": 2}, {}),
        ({"Na_aq": 1, "OH_aq": 1}, {"H_R_org": 1}),
    ],
)
def test_adapter_regeneration_requires_stability(adapter, index, ions, organic):
    contact = _section(ions)
    with pytest.raises(ValueError, match="precipitation"):
        tbp.build_tbp_stage(
            "regeneration",
            replace(contact, saturation_index_upper=index),
            organic,
            organic_l_h=1,
            chemistry=_declaration(),
        )
