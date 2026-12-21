#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Cross-route integration verification for the TBP-FeCl3 extraction boundary.

All built circuit tests here use explicitly tagged algebraic fixtures only.
Neither Outcome A nor Outcome B passes full physical qualification.
"""

import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pyomo.environ as pe
from pyomo.core.base.block import ScalarBlock
from pyomo.network import Arc, Port
from pyomo.util.check_units import assert_units_consistent

from idaes.core import FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom

import pytest

from prommis.produced_water.extraction import TBPFeCl3Route
from prommis.produced_water.extraction import tbp_fecl3_accounts as accounts
from prommis.produced_water.extraction import tbp_fecl3_stages as stages
from prommis.produced_water.extraction.tbp_fecl3_route import pfd_declarations
from prommis.produced_water.process import design as flowsheet_design
from prommis.produced_water.process.preconcentration_screening import (
    CarbonateBasis,
    prepare_feed,
)
from prommis.produced_water.process.routes import (
    MaterialApplicabilityError,
    MissingDependency,
    ReturnDestination,
)
from prommis.produced_water.process.waters import (
    MOLAR_MASS,
    WATER_MOLAR_MASS_KG,
    BrineFeed,
)
from prommis.produced_water.process.whole_process import (
    connect_liquor_to_carbonation,
    qualify_liquor,
)


def _synthetic_feed(mg=1, li=0.2, na=0):
    mol = {"Li": li, "Mg": mg, "Na": na, "K": 0, "Ca": 0, "Cl": 2 * mg + li + na}
    return BrineFeed(
        "synthetic",
        {e: n * MOLAR_MASS[e] * 1000 for e, n in mol.items()},
        water_kg_per_l=50 * WATER_MOLAR_MASS_KG,
        temperature_c=25,
        ph=6,
    )


def _delivery(feed=None):
    feed = feed or _synthetic_feed()
    return prepare_feed(
        feed,
        1,
        temperature_c=feed.temperature_c,
        pressure_pa=101325,
        carbonate=CarbonateBasis.from_assay(feed),
    )


def _section(ions, **extents):
    return stages.TBPSection({"H2O_aq": 50, **ions}, 1, extents=(extents,))


def _exploratory_route():
    circuit = stages.TBPCircuitRecipe(
        sections={
            "extraction": stages.TBPSection({}, 1, extents=({"exchange_na": 0.125},)),
            "scrub": _section({"Li_aq": 0.25, "Cl_aq": 0.25}, exchange_na=0.03125),
            "strip": _section({"H_aq": 0.125, "Cl_aq": 0.125}, strip_li=0.125),
            "regeneration": _section(
                {"Na_aq": 0.25, "OH_aq": 0.25, "H_aq": 0.0625, "Cl_aq": 0.0625},
                regenerate=0.125,
                neutralize=0.0625,
            ),
        },
        organic_l_h=1,
        organic_mol_l={"Na_R_org": 0.5, "TBP_org": 1.19, "diluent_org": 2},
        recycle_fraction=0.5,
        scrub_recycle_fraction=0.5,
    )
    basis = accounts.TBPCostBasis(
        prices={
            name: accounts.Quote(2, 2020, 1.25)
            for name in (*accounts.MANDATORY, "water", "LiCl", "NaCl", "Fe(OH)3")
        },
        diluent_kg_mol=0.17,
        material="fluoropolymer lining",
        exposure_basis=dict.fromkeys(
            ("HCl", "FeCl3", "concentrated chloride"), "fixture only"
        ),
        material_factor=1.5,
        lining_usd_2023=1000,
        replacement_years=5,
        annual_maintenance_fraction=0.05,
        operating_hours_year=8000,
    )
    return TBPFeCl3Route(
        mode="exploratory",
        feed_h_mol_l=0,
        feed_fe_mol_l=0,
        fecl3_mol_l=0.25,
        pressure_pa=101325,
        circuit=circuit,
        evidence_ids=("fixed algebraic extents",),
        cost_basis=basis,
    )


@pytest.fixture
def route():
    return _exploratory_route()


@pytest.mark.component
def test_lazy_dependencies_and_native_imports():
    script = """
import sys

for pkg in ("epcsaft", "epcsaft_pse", "watertap", "reaktoro", "cyipopt"):
    sys.modules[pkg] = None

import pyomo.environ as pe
from pyomo.network import Arc, Port
from idaes.core.util.model_statistics import degrees_of_freedom

from prommis.produced_water.extraction import TBPFeCl3Route
from prommis.produced_water.extraction import (
    tbp_fecl3_accounts,
    tbp_fecl3_route,
    tbp_fecl3_stages,
)
from prommis.produced_water.process.preconcentration_screening import (
    CarbonateBasis,
    prepare_feed,
)
from prommis.produced_water.process.routes import ReturnDestination
from prommis.produced_water.process.waters import (
    MOLAR_MASS,
    WATER_MOLAR_MASS_KG,
    BrineFeed,
)
from prommis.produced_water.process.whole_process import qualify_liquor

assert TBPFeCl3Route is tbp_fecl3_route.TBPFeCl3Route

mol = {"Li": 0.2, "Mg": 1, "Na": 0, "K": 0, "Ca": 0, "Cl": 2.2}
feed = BrineFeed(
    "synthetic",
    {e: n * MOLAR_MASS[e] * 1000 for e, n in mol.items()},
    water_kg_per_l=50 * WATER_MOLAR_MASS_KG,
    temperature_c=25,
    ph=6,
)
handoff = prepare_feed(
    feed,
    1,
    temperature_c=25,
    pressure_pa=101325,
    carbonate=CarbonateBasis.from_assay(feed),
)
circuit = tbp_fecl3_stages.TBPCircuitRecipe(
    sections={
        "extraction": tbp_fecl3_stages.TBPSection({}, 1, extents=({"exchange_na": 0.125},)),
        "scrub": tbp_fecl3_stages.TBPSection(
            {"H2O_aq": 50, "Li_aq": 0.25, "Cl_aq": 0.25},
            1,
            extents=({"exchange_na": 0.03125},),
        ),
        "strip": tbp_fecl3_stages.TBPSection(
            {"H2O_aq": 50, "H_aq": 0.125, "Cl_aq": 0.125},
            1,
            extents=({"strip_li": 0.125},),
        ),
        "regeneration": tbp_fecl3_stages.TBPSection(
            {"H2O_aq": 50, "Na_aq": 0.25, "OH_aq": 0.25, "H_aq": 0.0625, "Cl_aq": 0.0625},
            1,
            extents=({"regenerate": 0.125, "neutralize": 0.0625},),
        ),
    },
    organic_l_h=1,
    organic_mol_l={"Na_R_org": 0.5, "TBP_org": 1.19, "diluent_org": 2},
    recycle_fraction=0.5,
    scrub_recycle_fraction=0.5,
)
basis = tbp_fecl3_accounts.TBPCostBasis(
    prices={
        name: tbp_fecl3_accounts.Quote(2, 2020, 1.25)
        for name in (*tbp_fecl3_accounts.MANDATORY, "water", "LiCl", "NaCl", "Fe(OH)3")
    },
    diluent_kg_mol=0.17,
    material="fluoropolymer lining",
    exposure_basis=dict.fromkeys(("HCl", "FeCl3", "concentrated chloride"), "fixture only"),
    material_factor=1.5,
    lining_usd_2023=1000,
    replacement_years=5,
    annual_maintenance_fraction=0.05,
    operating_hours_year=8000,
)
route = TBPFeCl3Route(
    mode="exploratory",
    feed_h_mol_l=0,
    feed_fe_mol_l=0,
    fecl3_mol_l=0.25,
    pressure_pa=101325,
    circuit=circuit,
    evidence_ids=("fixed algebraic extents",),
    cost_basis=basis,
)
assert route.screen(feed).disposition == "exploratory"
projection = route.project(feed)
assert projection.feed_mol_l["Li"] == 0.2
admission = route.admit(handoff)
model = pe.ConcreteModel()
result = route.build(model, admission)
assert degrees_of_freedom(model) == 0
model.tbp_train.verify_conservation()
model.tbp_train.verify_adapter_blocks()
qualify_liquor(result.liquor, {"concentrate_li_mol_kg": 1}).require_admissible()
fs = model.fs
amounts = result.side_streams["aqueous_bleed"].components
fs.wash_in = pe.Var(fs.time, tuple(amounts), units=pe.units.mol / pe.units.hr)
fs.receiver = Port(initialize={"flow_mol_comp": fs.wash_in})
result.connect_return(destination=ReturnDestination("wash", fs.receiver, tuple(amounts)), fraction=0.5)
assert degrees_of_freedom(model) == 0
for pkg in ("epcsaft", "epcsaft_pse", "watertap", "reaktoro", "cyipopt"):
    assert sys.modules[pkg] is None
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.unit
@pytest.mark.parametrize(
    "case,disposition,match",
    [
        ("dilute_site", "outside_domain", "MgCl2|Unsupported impurity"),
        ("dilute_synthetic", "outside_domain", "MgCl2"),
        ("off_grid_mg", "outside_domain", "MgCl2"),
        ("zhou_2025_third_phase", "outside_domain", "third phase"),
        ("shi_2019", "data_limited", "Shi 2019"),
        ("conditional_outcome_a", "outside_domain", "Screening only"),
        ("thermodynamic_outcome_c", "data_limited", "not determined"),
        ("barred_packet", "outside_domain", "Barred"),
    ],
)
def test_preflight_and_refusal_ordering(route, case, disposition, match):
    feed = _synthetic_feed()
    test_route = route
    if case == "dilute_site":
        feed = BrineFeed.from_site("115557")
    elif case == "dilute_synthetic":
        feed = _synthetic_feed(mg=0.001, li=0.001, na=5.999)
    elif case == "off_grid_mg":
        feed = _synthetic_feed(mg=2.5)
    elif case == "zhou_2025_third_phase":
        feed = replace(feed, temperature_c=20)
        test_route = replace(
            route,
            diluent="Mextral DT100",
            tbp_volume_fraction=0.60,
            fecl3_mol_l=20 / 55.845,
            feed_h_mol_l=0.05,
        )
    elif case == "shi_2019":
        test_route = replace(route, mode="shi_2019")
    elif case == "conditional_outcome_a":
        test_route = replace(route, mode="conditional")
    elif case == "thermodynamic_outcome_c":
        test_route = replace(route, mode="thermodynamic")
    elif case == "barred_packet":
        test_route = replace(route, packet_id="iron-iii-chloride-fixed-geometry/1")

    # 1. screen(feed) evaluates applicability without solver or optional thermodynamics.
    screen = test_route.screen(feed)
    assert screen.disposition == disposition
    assert screen.operation == "screen"

    # 2. project(feed) retains the preliminary projection on chemistry refusal.
    projection = test_route.project(feed)
    assert projection.route == test_route.name

    # 3. admit(handoff) refuses before any model construction.
    handoff = _delivery(feed)
    with pytest.raises(MaterialApplicabilityError, match=match) as err:
        test_route.admit(handoff)
    assert err.value.applicability.disposition == disposition
    assert err.value.applicability.operation == "admit"

    # 4. build(model, ...) never mutates the model on refusal, even with a refused admission.
    model = pe.ConcreteModel()
    refused = replace(
        route.admit(_delivery()), handoff=handoff, applicability=err.value.applicability
    )
    with pytest.raises(MaterialApplicabilityError, match=match):
        test_route.build(model, refused)
    assert not model.component_map()


@pytest.mark.unit
def test_stale_and_mismatched_admission_no_mutation(route):
    admission = route.admit(_delivery())
    model = pe.ConcreteModel()

    other_route = replace(route, fecl3_mol_l=0.30)
    with pytest.raises(MaterialApplicabilityError, match="stale"):
        other_route.build(model, admission)
    assert not model.component_map()

    mutated = replace(admission, accepted_inputs={})
    with pytest.raises(MaterialApplicabilityError, match="stale"):
        route.build(model, mutated)
    assert not model.component_map()

    wrong_name = replace(
        admission,
        applicability=replace(admission.applicability, route="other_route"),
    )
    with pytest.raises(MaterialApplicabilityError, match="stale"):
        route.build(model, wrong_name)
    assert not model.component_map()

    refused = replace(
        admission,
        applicability=replace(admission.applicability, disposition="outside_domain"),
    )
    with pytest.raises(MaterialApplicabilityError):
        route.build(model, refused)
    assert not model.component_map()


@pytest.mark.component
@pytest.mark.solver
def test_square_solve_conservation_and_zero_epcsaft_blocks(route):
    solver = pe.SolverFactory("ipopt")
    if not solver.available(False):
        pytest.skip("IPOPT required")
    model = pe.ConcreteModel()
    admission = route.admit(_delivery())
    model.economic_basis = {"operating_hours": 4250}
    result = route.build(model, admission, square=True, square_solver=solver)
    lining = result.costing.purchases["tbp_lining"]
    assert pe.value(lining.rate * lining.price) * 4250 == pytest.approx(375)
    assert route.cost_basis.operating_hours_year == 8000

    assert degrees_of_freedom(model) == 0
    assert_units_consistent(model)
    model.tbp_train.verify_conservation()
    stages.assert_no_duplicate_equilibrium_wrappers(model)
    assert (
        max(
            abs(pe.value(row.body - row.lower))
            for row in model.component_data_objects(pe.Constraint, active=True)
        )
        <= 1e-7
    )
    assert pe.value(result.liquor.species_mol_h["Li"]) == pytest.approx(0.125)
    assert pe.value(result.liquor.water_mol_h) == pytest.approx(50)


class EpcsaftBlockData(ScalarBlock):
    """Minimal stand-in for EpcsaftBlockData to test adapter ownership."""


class StageEquilibrium(EpcsaftBlockData):
    pass


@pytest.mark.unit
def test_adapter_owned_stage_block_exception(monkeypatch):
    def mscontactor_reactions(problem, **kwargs):
        row = stages.TBPStageChemistry().reactions("strip")["strip_li"]
        return stages.sx.ExtentReactions(
            concrete=True,
            stoichiometry={
                ("strip_li", "aqueous" if s.endswith("_aq") else "organic", s): v
                for s, v in row.items()
            },
        )

    def adapt_mscontactor(ms, **kwargs):
        ms.equilibrium_stages = pe.Block([0], ms.elements)
        for (t, k), stage in ms.equilibrium_stages.items():
            stage.equilibrium = StageEquilibrium()
            stage.equilibrium.row = pe.Constraint(
                expr=ms.heterogeneous_reaction_extent[t, k, "strip_li"] == 0
            )
        return SimpleNamespace(stages=ms.equilibrium_stages)

    stub = SimpleNamespace(
        mscontactor_reactions=mscontactor_reactions,
        adapt_mscontactor=adapt_mscontactor,
    )
    monkeypatch.setitem(sys.modules, "epcsaft", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "epcsaft_pse", stub)

    chem = stages.TBPStageChemistry(mode="epcsaft_adapter")
    aq, org = chem.formulas()
    eq = stages.QualifiedEquilibrium(
        packet_id="qualified-test/1",
        qualified=True,
        fecl4_activity_available=True,
        model=object(),
        problem=SimpleNamespace(T=298.15, P=1e5),
        identity_component="H2O_aq",
        species={s: s for s in aq | org},
    )
    train = stages.build_tbp_stage(
        "strip",
        stages.TBPSection({"H2O_aq": 50, "H_aq": 1, "Cl_aq": 1}, 1),
        {"L_R_org": 1},
        organic_l_h=1,
        chemistry=replace(chem, equilibrium=eq),
    )
    # TBP adapter-owned stage blocks pass verify_adapter_blocks().
    train.verify_adapter_blocks()
    assert degrees_of_freedom(train.model) == 0

    # Canonical zero-wrapper check (allow_adapter_owned=False) remains strict.
    with pytest.raises(ValueError, match="wrapper"):
        stages.assert_no_duplicate_equilibrium_wrappers(
            train.model, allow_adapter_owned=False
        )

    # Standalone or duplicate EpcsaftBlockData blocks are rejected even on adapter path.
    train.model.fs.standalone = EpcsaftBlockData()
    with pytest.raises(ValueError, match="wrapper"):
        train.verify_adapter_blocks()
    train.model.fs.del_component("standalone")

    monkeypatch.setitem(sys.modules, "epcsaft_pse", None)
    with pytest.raises(MissingDependency):
        stages.build_tbp_stage(
            "strip",
            stages.TBPSection({"H2O_aq": 50, "H_aq": 1, "Cl_aq": 1}, 1),
            {"L_R_org": 1},
            organic_l_h=1,
            chemistry=replace(chem, equilibrium=eq),
        )


@pytest.mark.unit
def test_aqueous_return_and_receiver_handoff(route):
    model = pe.ConcreteModel()
    result = route.build(model, route.admit(_delivery()))

    with pytest.raises(ValueError, match="destination"):
        result.connect_return(fraction=0.5)
    with pytest.raises(ValueError, match="fraction"):
        result.connect_return(fraction=-0.1)

    fs = model.fs
    amounts = result.side_streams["aqueous_bleed"].components
    fs.wash_in = pe.Var(fs.time, tuple(amounts), units=pe.units.mol / pe.units.hr)
    fs.receiver = Port(initialize={"flow_mol_comp": fs.wash_in})
    destination = ReturnDestination("wash", fs.receiver, tuple(amounts))
    split = result.connect_return(destination=destination, fraction=0.25)

    assert degrees_of_freedom(model) == 0
    assert pe.value(fs.wash_in[0, "Li"]) == pytest.approx(0.25 * 0.09375)
    assert pe.value(split["purged"].components["Li"]) == pytest.approx(0.75 * 0.09375)

    # Clean polished strip liquor passes downstream receiver qualification.
    liquor_check = qualify_liquor(result.liquor, {"concentrate_li_mol_kg": 1})
    liquor_check.require_admissible()
    assert liquor_check.disposition == "inside_domain"
    assert result.liquor_port is model.fs.tbp.liquor_port


@pytest.mark.unit
@pytest.mark.parametrize(
    "defect,match",
    [
        ("residual_fe", "unsupported_species_without_fixed_zero"),
        ("free_acid", "free_H_disagrees_with_chloride_minus_metal_equivalents"),
        ("residual_solvent", "unsupported_species_without_fixed_zero"),
        ("unquantified_impurity", "unquantified_liquor_inventory"),
    ],
)
def test_downstream_carbonation_refuses_unpolished_tbp_liquor(route, defect, match):
    model = pe.ConcreteModel()
    result = route.build(model, route.admit(_delivery()))
    base = result.liquor
    species = dict(base.species_mol_h)
    absent = base.absent_species
    unquantified = base.unquantified

    if defect == "residual_fe":
        species["Fe"] = 0.01
        absent = tuple(e for e in absent if e != "Fe")
    elif defect == "free_acid":
        species["H"] = 0.05
    elif defect == "residual_solvent":
        species["TBP"] = 0.001
        absent = tuple(e for e in absent if e != "TBP")
    elif defect == "unquantified_impurity":
        unquantified = ("Fe",)

    unpolished = replace(
        base,
        species_mol_h=species,
        absent_species=absent,
        unquantified=unquantified,
    )
    assumptions = flowsheet_design.case_assumptions("base")
    downstream = pe.ConcreteModel()
    downstream.fs = FlowsheetBlock(dynamic=False)
    with pytest.raises(MaterialApplicabilityError, match=match):
        connect_liquor_to_carbonation(downstream.fs, unpolished, assumptions)
    assert downstream.fs.component("concentration") is None
    assert downstream.fs.component("carbonation") is None


@pytest.mark.unit
def test_tbp_pfd_unit_connection_and_boundary_parity(route):
    model = pe.ConcreteModel()
    result = route.build(model, route.admit(_delivery()))
    b = model.fs.tbp
    declared_units, declared_connections, declared_ports = pfd_declarations()

    # 1. One-to-one unit parity on the TBP train.
    built_units = {
        unit.name: (type(unit).__name__.removeprefix("_Scalar"), "PrOMMiS")
        for unit in b.component_data_objects(pe.Block, descend_into=False)
        if hasattr(unit, "mscontactor")
    }
    assert built_units == declared_units

    # 2. Zero internal Arcs and exact 1-to-1 organic inter-section connections.
    built_arcs = list(b.component_data_objects(Arc, descend_into=True))
    assert built_arcs == []
    expected_targets = {
        "scrub": "organic_extraction_to_scrub",
        "strip": "organic_scrub_to_strip",
        "regeneration": "organic_strip_to_regeneration",
        "extraction": "organic_recycle",
    }
    assert set(declared_connections) == set(expected_targets.values())
    for section, conn_key in expected_targets.items():
        src, dst = declared_connections[conn_key]
        assert isinstance(model.find_component(src), Port)
        assert isinstance(model.find_component(dst), Port)
        assert dst == f"fs.tbp.{section}.organic_inlet"
        assert {
            s for name, s in b.inlet if name == section and s.endswith("_org")
        } == set(route.circuit.chemistry.formulas()[1])

    # 3. One-to-one open boundary port parity.
    open_ports = set()
    for unit_name in built_units:
        unit = model.find_component(unit_name)
        for port in unit.component_data_objects(Port, descend_into=False):
            if "aqueous" in port.local_name:
                open_ports.add(port.name)
    open_ports.add(result.liquor_port.name)
    assert open_ports == set(declared_ports)


@pytest.mark.unit
@pytest.mark.parametrize("split", ["dissolution_fraction", "entrainment_fraction"])
def test_unquantified_solvent_carryover(route, split):
    route = replace(route, circuit=replace(route.circuit, **{split: 0.01}))
    result = route.build(pe.ConcreteModel(), route.admit(_delivery()))
    liquor = result.liquor
    assert set(liquor.unquantified) == {"TBP", "diluent"}
    assert not set(liquor.absent_species).intersection(liquor.unquantified)
    assert (
        qualify_liquor(liquor, {"concentrate_li_mol_kg": 1}).disposition
        == "data_limited"
    )
    downstream = pe.ConcreteModel()
    downstream.fs = FlowsheetBlock(dynamic=False)
    with pytest.raises(
        MaterialApplicabilityError, match="unquantified_liquor_inventory"
    ):
        connect_liquor_to_carbonation(
            downstream.fs, liquor, flowsheet_design.case_assumptions("base")
        )
    assert downstream.fs.component("concentration") is None
    assert downstream.fs.component("carbonation") is None
