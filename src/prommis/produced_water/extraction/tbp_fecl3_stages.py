#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Isothermal TBP–ferric chloride contacts on a mol/h basis.

Empirical extents are supplied observations or limiting cases. They predict
neither speciation nor extraction efficiency. An equilibrium declaration must
come from an independently qualified source. No Fe packet is selected here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Literal

import pyomo.environ as pe
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from idaes.core import FlowDirection, FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom

import numpy as np

from prommis.produced_water.process.preconcentration_screening import CLOSURE_RTOL
from prommis.produced_water.process.routes import require_optional
from prommis.solvent_extraction import epcsaft as sx
from prommis.solvent_extraction.solvent_extraction import SolventExtraction

SECTIONS = ("extraction", "scrub", "strip", "regeneration")
CHARGES = {
    "Li_aq": 1,
    "Na_aq": 1,
    "K_aq": 1,
    "Ca_aq": 2,
    "Mg_aq": 2,
    "Fe_aq": 3,
    "H_aq": 1,
    "Cl_aq": -1,
    "OH_aq": -1,
    "FeCl_aq": 2,
    "FeCl2_aq": 1,
    "FeCl4_aq": -1,
    "FeOH_aq": 2,
}
TBP = {"TBP": 1, "C": 12, "H": 27, "O": 4, "P": 1}
# The diluent is a conserved pseudocomponent. Its composition is unspecified.
ELEMENTS = (
    "Li",
    "Fe",
    "Cl",
    "Na",
    "K",
    "Mg",
    "Ca",
    "H",
    "O",
    "C",
    "P",
    "TBP",
    "diluent",
)


@dataclass(frozen=True)
class QualifiedEquilibrium:
    """Caller-qualified isothermal Engine declaration, including component aliases."""

    packet_id: str
    qualified: bool
    fecl4_activity_available: bool
    model: Any
    problem: Any
    identity_component: str
    species: Mapping[str, str]


@dataclass(frozen=True)
class TBPStageChemistry:
    """Common ligand and hydration counts per Fe site are explicit structural assumptions."""

    mg_topology: Literal["mg_r2", "mg_cl_r"] = "mg_r2"
    tbp_per_site: int = 2
    water_per_site: int = 2
    mode: Literal["empirical", "epcsaft_adapter"] = "empirical"
    equilibrium: QualifiedEquilibrium | None = None

    def __post_init__(self):
        if self.mg_topology not in ("mg_r2", "mg_cl_r"):
            raise ValueError("Unknown Mg topology")
        if (self.tbp_per_site, self.water_per_site) not in ((1, 3), (2, 2), (3, 1)):
            raise ValueError("Unsupported TBP and hydration counts")
        if self.mode not in ("empirical", "epcsaft_adapter"):
            raise ValueError("Unknown TBP modeling mode")
        if self.mode == "empirical" and self.equilibrium is not None:
            raise ValueError(
                "Empirical chemistry cannot include an equilibrium declaration"
            )

    @property
    def mg_carrier(self):
        return "MgR2_org" if self.mg_topology == "mg_r2" else "MgClR_org"

    @property
    def mg_sites(self):
        return 2 if self.mg_topology == "mg_r2" else 1

    def formulas(self):
        """Return elemental and molecular counts for the selected species only."""
        aq = {s + "_aq": {s: 1} for s in ("Li", "Na", "K", "Ca", "Mg", "Fe", "H", "Cl")}
        aq.update(H2O_aq={"H": 2, "O": 1}, OH_aq={"H": 1, "O": 1})
        if self.mode == "epcsaft_adapter":
            for k in range(1, 5):
                aq[f"FeCl{k if k>1 else ''}_aq"] = {"Fe": 1, "Cl": k}
            aq["FeOH_aq"] = {"Fe": 1, "O": 1, "H": 1}
        else:
            # Suspended solid on the spent aqueous stream, never a dissolved ion.
            aq["FeOH3_s"] = {"Fe": 1, "H": 3, "O": 3}
        org = {"TBP_org": TBP, "diluent_org": {"diluent": 1}}
        for carrier, ion in (
            ("L_R_org", "Li"),
            ("H_R_org", "H"),
            ("Na_R_org", "Na"),
            (self.mg_carrier, "Mg"),
        ):
            sites = self.mg_sites if ion == "Mg" else 1
            counts = {j: n * self.tbp_per_site * sites for j, n in TBP.items()}
            counts["H"] += 2 * self.water_per_site * sites
            counts["O"] += self.water_per_site * sites
            counts["Fe"] = sites
            counts["Cl"] = 4 * sites + int(carrier == "MgClR_org")
            counts[ion] = counts.get(ion, 0) + 1
            org[carrier] = counts
        return aq, org

    def reactions(self, section):
        """Products-positive columns. Positive exchange displaces Na or Mg with Li."""
        n = self.mg_sites
        chloride = 2 - n
        exchange = {"Na_R_org": -1, "Li_aq": -1, "L_R_org": 1, "Na_aq": 1}
        scrub = {
            self.mg_carrier: -1,
            "Li_aq": -n,
            "L_R_org": n,
            "Mg_aq": 1,
            "Cl_aq": chloride,
        }
        inversion = {
            "H_R_org": -n,
            "Mg_aq": -1,
            "Cl_aq": -chloride,
            self.mg_carrier: 1,
            "H_aq": n,
        }
        load = {
            "Fe_aq": -1,
            "Cl_aq": -4,
            "Li_aq": -1,
            "TBP_org": -self.tbp_per_site,
            "H2O_aq": -self.water_per_site,
            "L_R_org": 1,
        }
        return {
            "extraction": {
                "load_li": load,
                "exchange_na": exchange,
                "exchange_mg": scrub,
            },
            "scrub": {
                "exchange_na": exchange,
                "exchange_mg": scrub,
                "invert_mg": inversion,
            },
            "strip": {
                "strip_li": {"L_R_org": -1, "H_aq": -1, "H_R_org": 1, "Li_aq": 1},
                "strip_na": {"Na_R_org": -1, "H_aq": -1, "H_R_org": 1, "Na_aq": 1},
                "strip_mg": {j: -v for j, v in inversion.items()},
            },
            "regeneration": {
                "regenerate": {
                    "H_R_org": -1,
                    "Na_aq": -1,
                    "OH_aq": -1,
                    "Na_R_org": 1,
                    "H2O_aq": 1,
                },
                "neutralize": {"H_aq": -1, "OH_aq": -1, "H2O_aq": 1},
                "precipitate": {"Fe_aq": -1, "OH_aq": -3, "FeOH3_s": 1},
            },
        }[section]


@dataclass(frozen=True)
class TBPSection:
    """Aqueous feed in mol/L of solution, including water and all counterions.

    Supply ionic amounts (e.g. one Fe_aq and three Cl_aq per FeCl3) and
    per-contact extents in mol/h, ordered along the aqueous flow. Omitted
    empirical reactions have zero extent. No implied preparation water.
    """

    aqueous_mol_l: Mapping[str, float]
    organic_to_aqueous: float
    stages: int = 1
    extents: tuple[Mapping[str, float], ...] = ()
    saturation_index_upper: float | None = None


@dataclass(frozen=True)
class TBPCircuitRecipe:
    """Fixed nominal volumes. Organic splits refer to regenerated outlet flows.

    Fresh organic concentrations apply to the makeup volume (one minus recycle
    times nominal flow). Dissolution removes a fraction of free solvent before
    the split. Purge is the remainder after entrainment, loss and recycle.
    Scrub return goes to the scrub inlet, displacing fresh wash by volume.
    """

    sections: Mapping[str, TBPSection]
    organic_l_h: float
    organic_mol_l: Mapping[str, float]
    chemistry: TBPStageChemistry = field(default_factory=TBPStageChemistry)
    recycle_fraction: float = 0
    scrub_recycle_fraction: float = 0
    entrainment_fraction: float = 0
    loss_fraction: float = 0
    dissolution_fraction: float = 0
    solids_route: bool = False

    @property
    def purge_fraction(self) -> float:
        """Fraction of recovered organic remaining after the other splits."""
        return 1 - math.fsum(
            (self.recycle_fraction, self.entrainment_fraction, self.loss_fraction)
        )


def _remaining(inlet, change):
    """Remove cancellation noise relative to the species throughput (mol/h)."""
    return 0.0 if math.isclose(inlet, -change, rel_tol=CLOSURE_RTOL) else inlet + change


def _recycled_inlet(makeup, recycle, changes):
    """Solve F = makeup + recycle * (F + net generation), in mol/h."""
    changes = tuple(changes)
    produced = math.fsum(x for x in changes if x > 0)
    consumed = math.fsum(x for x in changes if x < 0)
    return _remaining(makeup + recycle * produced, recycle * consumed) / (1 - recycle)


def _nonnegative(*amounts):
    if any(not math.isfinite(n) or n < 0 for n in amounts):
        raise ValueError("Material amounts must be finite and nonnegative")


def check_fe_capacity(li, fe, *, h=0, na=0, mg_r2=0, mg_cl_r=0):
    """Return signed Li excess, rejecting insufficient Fe for any carrier."""
    _nonnegative(li, fe, h, na, mg_r2, mg_cl_r)
    if math.fsum((li, h, na, 2 * mg_r2, mg_cl_r)) > fe:
        raise ValueError(f"Insufficient organic Fe capacity (Li minus Fe = {li-fe:g})")
    return li - fe


def check_acid_exhaustion(li, initial_acid, *, stripped=0, other_sinks=0):
    """Return the maximum one-for-one stripped fraction on a common mole basis."""
    _nonnegative(li, initial_acid, stripped, other_sinks)
    if (
        _remaining(li, -stripped) < 0
        or _remaining(initial_acid, -stripped - other_sinks) < 0
    ):
        raise ValueError("Strip exceeds lithium inventory or exhausts available acid")
    return min(1.0, (initial_acid - other_sinks) / li) if li else 0.0


def check_fe_precipitation(
    precipitated, *, saturation_index_upper=None, solids_route=False
):
    """Refuse a solids-free path if precipitation or supersaturation is possible."""
    _nonnegative(precipitated)
    if saturation_index_upper is not None and not math.isfinite(saturation_index_upper):
        raise ValueError("Invalid Fe saturation index")
    if precipitated or (
        saturation_index_upper is not None and saturation_index_upper > 0
    ):
        if not solids_route or not precipitated:
            raise ValueError(
                "Fe(OH)3 requires explicit precipitation and a solids route"
            )
    return precipitated


def _check_adapter_stability(section, formulas, flows):
    if (
        section.saturation_index_upper is None
        and pe.value(flows.get("OH_aq", 0)) > 0
        and any(formulas[s].get("Fe") and pe.value(n) > 0 for s, n in flows.items())
    ):
        raise ValueError("Fe and hydroxide require a precipitation check")


def _check_stream(flows):
    _nonnegative(*flows.values())
    charges = [CHARGES.get(s, 0) * n for s, n in flows.items()]
    if abs(math.fsum(charges)) > CLOSURE_RTOL * math.fsum(map(abs, charges)):
        raise ValueError("Bulk phase charge imbalance")


def check_stoichiometry_and_rank(
    chemistry: TBPStageChemistry, reactions: Mapping, *, aqueous=None, organic=None
):
    """Check disjoint supports, bulk charge and independent columns before construction."""
    aq, org = chemistry.formulas()
    formulas = aq | org
    if aq.keys() & org.keys() or not reactions:
        raise ValueError("Expected distinct phase species and nonempty reactions")
    for flows, support in ((aqueous, aq), (organic, org)):
        if flows is not None:
            if flows.keys() - support.keys():
                raise ValueError(
                    f"Unsupported phase species: {flows.keys()-support.keys()}"
                )
            _check_stream(flows)
    for row in reactions.values():
        if row.keys() - formulas.keys():
            raise ValueError("Unsupported reaction species")
    a = np.array(
        [[f.get(j, 0) for f in formulas.values()] for j in ELEMENTS]
        + [
            [CHARGES.get(s, 0) if s in phase else 0 for s in formulas]
            for phase in (aq, org)
        ]
    )
    nu = np.array([[r.get(s, 0) for r in reactions.values()] for s in formulas])
    if np.any(a @ nu):
        raise ValueError(
            "Reaction violates element, solvent or phase charge conservation"
        )
    if np.linalg.matrix_rank(nu) != len(reactions):
        raise ValueError("Dependent stoichiometric columns")
    return a, nu


def _adapter_package(chemistry):
    declaration = chemistry.equilibrium
    if declaration is None or not declaration.qualified or not declaration.packet_id:
        raise ValueError("Unqualified equilibrium declaration")
    if declaration.packet_id.strip() == "iron-iii-chloride-fixed-geometry/1":
        raise ValueError("Barred Fe packet for TBP extraction")
    if (
        not declaration.fecl4_activity_available
        or "FeCl4_aq" not in declaration.species
    ):
        raise ValueError("FeCl4- activity unavailable")
    aq, org = chemistry.formulas()
    if set(declaration.species) != set(aq) | set(org):
        raise ValueError("Incomplete or incompatible equilibrium species")
    require_optional("epcsaft", "epcsaft_pse")
    adapter = import_module("epcsaft_pse")
    package = adapter.mscontactor_reactions(
        declaration.problem, model=declaration.model, species=declaration.species
    )
    rows = {r: {} for r in package.reaction_idx}
    for (r, phase, s), coeff in package.reaction_stoichiometry.items():
        if phase not in ("aqueous", "organic") or s not in (
            aq if phase == "aqueous" else org
        ):
            raise ValueError("Incorrect reaction phase")
        rows[r][s] = coeff
    check_stoichiometry_and_rank(chemistry, rows)
    return adapter, package


def _is_equilibrium(block):
    # Inspect the class hierarchy without importing optional packages on the native path.
    return any(
        cls.__name__ in ("EpcsaftBlock", "EpcsaftBlockData")
        for cls in type(block).__mro__
    )


def assert_no_duplicate_equilibrium_wrappers(block, *, allow_adapter_owned=False):
    """Require exact identity with the adapter result at each intended stage."""
    blocks = [block, *block.component_data_objects(pe.Block, descend_into=True)]
    actual = {id(b) for b in blocks if _is_equilibrium(b)}
    expected = set()
    if allow_adapter_owned:
        for unit in blocks:
            owned = getattr(unit, "_tbp_adapter_equilibria", None)
            if owned is None:
                continue
            stages = unit.equilibrium_stages
            if set(stages) != set(owned) or set(owned) != {
                (0, k) for k in unit.elements
            }:
                raise ValueError("Adapter equilibrium stage coverage mismatch")
            for key, child in owned.items():
                stage = stages[key]
                if (
                    child.parent_block() is not stage
                    or child is not stage.equilibrium
                    or id(child) in expected
                ):
                    raise ValueError("Invalid adapter stage ownership")
                expected.add(id(child))
    if actual != expected:
        raise ValueError("Unexpected or missing equilibrium wrapper")


def _inventory(formulas, stream):
    return {
        j: math.fsum(formulas[s].get(j, 0) * pe.value(v) for s, v in stream.items())
        for j in ELEMENTS
    }


def _check_balance(incoming, outgoing):
    for j, left in incoming.items():
        right = outgoing[j]
        if not math.isclose(left, right, rel_tol=CLOSURE_RTOL):
            raise ValueError(f"{j} imbalance: {left:g} in, {right:g} out")


def _states(unit, phase):
    """Inlet followed by the states in physical flow order."""
    ms = unit.mscontactor
    yield getattr(ms, phase + "_inlet_state")[0].flow_mol_comp
    for k in (ms.elements if phase == "aqueous" else reversed(ms.elements)):
        yield getattr(ms, phase)[0, k].flow_mol_comp


@dataclass
class TBPBuild:
    """Live section units, indexed stage states and mol/h boundary ledgers."""

    model: pe.ConcreteModel
    block: pe.Block
    recipe: TBPCircuitRecipe
    sections: dict[str, SolventExtraction]
    stages: dict[tuple[str, int], dict]
    ledgers: dict[str, Mapping]

    def verify_adapter_blocks(self):
        assert_no_duplicate_equilibrium_wrappers(
            self.model,
            allow_adapter_owned=self.recipe.chemistry.mode == "epcsaft_adapter",
        )

    def _initialize_phase(self, name, phase, fraction):
        unit = self.sections[name]
        ms = unit.mscontactor
        states = list(_states(unit, phase))
        b = self.block
        for s, flow in states[0].items():
            key = name, s
            if fraction and key in b.return_fraction:
                # F = makeup + r*(F + sum of stage generation).
                r = fraction * b.return_fraction[key]
                makeup = b.fresh[key] + (1 - fraction) * b.tear[key]
                path = self.sections.values() if phase == "organic" else (unit,)
                changes = (
                    pe.value(
                        getattr(
                            u.mscontactor, phase + "_heterogeneous_reactions_generation"
                        )[0, k, phase, s]
                    )
                    for u in path
                    for k in u.mscontactor.elements
                )
                flow.set_value(_recycled_inlet(makeup, r, changes))
            else:
                calculate_variable_from_constraint(flow, b.inlet[key])
        order = ms.elements if phase == "aqueous" else reversed(ms.elements)
        # Use the native generation term directly. The outlet coefficient is
        # -1, so an absolute-tolerance unit-slope trial can invert trace flows.
        generation = getattr(ms, phase + "_heterogeneous_reactions_generation")
        for k, upstream, state in zip(order, states, states[1:]):
            for s, v in state.items():
                v.set_value(
                    _remaining(
                        pe.value(upstream[s]), pe.value(generation[0, k, phase, s])
                    )
                )

    def _initialize_equilibrium(self, solver):
        # Tear both recycles. Only the section being initialized sees fixed
        # inlets. Restore the full connected problem even on an Engine refusal.
        b = self.block
        b.closure.set_value(0)
        for name, unit in self.sections.items():
            fixed = []
            try:
                for phase in ("aqueous", "organic"):
                    inlet = next(_states(unit, phase))
                    for s, flow in inlet.items():
                        calculate_variable_from_constraint(flow, b.inlet[name, s])
                        flow.fix()
                        fixed.append(flow)
                pe.assert_optimal_termination(solver.solve(unit))
            finally:
                for flow in fixed:
                    flow.unfix()

    def initialize(self, *, solver=None):
        """Sweep open sections, then restore the specified recycle continuously.

        For fixed extents the tear map is affine, so each continuation point
        can be solved directly. Equilibrium sections need an external solver.
        """
        self.verify_adapter_blocks()
        b = self.block
        empirical = self.recipe.chemistry.mode == "empirical"
        if not empirical and solver is None:
            raise ValueError("Equilibrium initialization requires a solver")
        if empirical:
            for unit in self.sections.values():
                ms = unit.mscontactor
                for idx, extent in ms.heterogeneous_reaction_extent.items():
                    extent.set_value(pe.value(unit.observed_extent[idx]))
                for phase in ("aqueous", "organic"):
                    generation = getattr(
                        ms, phase + "_heterogeneous_reactions_generation"
                    )
                    for idx, eq in getattr(
                        ms, phase + "_heterogeneous_reaction_constraint"
                    ).items():
                        calculate_variable_from_constraint(generation[idx], eq)
        recycle = self.recipe.recycle_fraction or self.recipe.scrub_recycle_fraction
        try:
            if not empirical:
                self._initialize_equilibrium(solver)
            for fraction in ((0, 0.5, 1) if recycle else (1,)):
                b.closure.set_value(fraction)
                if empirical:
                    for name in self.sections:
                        self._initialize_phase(name, "aqueous", fraction)
                        self._initialize_phase(name, "organic", fraction)
                elif fraction:
                    # Retain the preceding solution as the next continuation seed.
                    pe.assert_optimal_termination(solver.solve(b))
        finally:
            b.closure.set_value(1)
        self.verify_conservation()

    def verify_conservation(self):
        """Check physical phase flows, individual contacts and the external boundary."""
        self.verify_adapter_blocks()
        aq, org = self.recipe.chemistry.formulas()
        formulas = aq | org
        for name, unit in self.sections.items():
            aqueous = list(_states(unit, "aqueous"))
            organic = list(reversed(list(_states(unit, "organic"))))
            if name == "strip" and self.recipe.chemistry.mode == "empirical":
                acid = self.ledgers["acid"]
                # Reverse exchange releases a proton per displaced H carrier.
                li, others = pe.value(acid["strip_li"]), pe.value(acid["other_sinks"])
                check_acid_exhaustion(
                    pe.value(organic[-1]["L_R_org"]),
                    pe.value(acid["initial"]) - min(0, li) - min(0, others),
                    stripped=max(0, li),
                    other_sinks=max(0, others),
                )
                _check_balance(
                    {"acid": pe.value(acid["initial"])},
                    {"acid": pe.value(acid["net"] + acid["residual"])},
                )
            for state in (*aqueous, *organic):
                _check_stream({s: pe.value(v) for s, v in state.items()})
            for k in unit.mscontactor.elements:
                incoming = dict(aqueous[k - 1]) | dict(organic[k])
                outgoing = self.stages[name, k]
                _check_balance(
                    _inventory(formulas, incoming), _inventory(formulas, outgoing)
                )
                if self.recipe.chemistry.mode == "epcsaft_adapter":
                    for state in (incoming, outgoing):
                        _check_adapter_stability(
                            self.recipe.sections[name], formulas, state
                        )
            if name == "regeneration" and "FeOH3_s" in aq:
                outlet = aqueous[-1]
                check_fe_precipitation(
                    pe.value(outlet["FeOH3_s"]),
                    solids_route=self.recipe.solids_route,
                    saturation_index_upper=self.recipe.sections[
                        name
                    ].saturation_index_upper,
                )
                if (
                    pe.value(outlet["Fe_aq"]) > 0
                    and pe.value(outlet["OH_aq"]) > 0
                    and self.recipe.sections[name].saturation_index_upper is None
                ):
                    raise ValueError(
                        "Residual Fe and hydroxide require a precipitation check"
                    )
        inputs = {
            s: math.fsum(v for (_, j), v in self.block.fresh.items() if s == j)
            for s in formulas
        }
        outputs = {
            s: math.fsum(
                pe.value(stream[s]) for stream in self.block.sinks if s in stream
            )
            for s in formulas
        }
        _check_balance(_inventory(formulas, inputs), _inventory(formulas, outputs))
        for row in self.block.component_data_objects(pe.Constraint, active=True):
            if row.equality and not math.isclose(
                pe.value(row.body),
                pe.value(row.lower),
                rel_tol=CLOSURE_RTOL,
                abs_tol=CLOSURE_RTOL,
            ):
                raise ValueError(
                    f"Unscaled equation residual in {row.name}: {pe.value(row.body-row.lower):g}"
                )


def _build_section(b, name, section, chemistry, adapter, package):
    aq, _ = chemistry.formulas()
    if adapter is None:
        reactions = chemistry.reactions(name)
        check_stoichiometry_and_rank(chemistry, reactions)
        stoich = {
            (r, "aqueous" if s in aq else "organic", s): v
            for r, row in reactions.items()
            for s, v in row.items()
            if v
        }
        package = sx.ExtentReactions(stoichiometry=stoich)
        b.add_component(name + "_reactions", package)
    unit = SolventExtraction(
        number_of_finite_elements=section.stages,
        heterogeneous_reaction_package=package,
        aqueous_stream={
            "property_package": b.aqueous_properties,
            "flow_direction": FlowDirection.forward,
        },
        organic_stream={
            "property_package": b.organic_properties,
            "flow_direction": FlowDirection.backward,
        },
    )
    b.add_component(name, unit)
    ms = unit.mscontactor
    for phase in ("aqueous", "organic"):
        for state in _states(unit, phase):
            for v in state.values():
                v.setlb(0)
    if adapter is None:
        rates = section.extents or ({},) * section.stages
        for row in rates:
            if row.keys() - reactions.keys() or any(
                not math.isfinite(v) for v in row.values()
            ):
                raise ValueError(f"Invalid {name} extents")
            if name == "regeneration":
                _nonnegative(*row.values())
        extents = ms.heterogeneous_reaction_extent
        unit.observed_extent = pe.Param(
            extents.index_set(),
            initialize={(t, k, r): rates[k - 1].get(r, 0) for t, k, r in extents},
            units=pe.units.mol / pe.units.hour,
        )
        # Omitted mechanisms are structurally absent. Fix their coordinates so
        # a solver cannot introduce traces of a species with zero inventory.
        unit.transfer = pe.Constraint(pe.Any)
        for idx, extent in extents.items():
            _, k, r = idx
            if r in rates[k - 1]:
                unit.transfer[idx] = extent == unit.observed_extent[idx]
            else:
                extent.fix(0)
    return unit


def _attach_adapter(unit, adapter, eq):
    ms = unit.mscontactor
    result = adapter.adapt_mscontactor(
        ms,
        model=eq.model,
        problem=eq.problem,
        temperature=eq.problem.T,
        pressure=eq.problem.P,
        identity_component=eq.identity_component,
        species=eq.species,
        counter_ion="Cl_aq",
        charge_tolerance=CLOSURE_RTOL,
    )
    if (
        result.stages is not ms.equilibrium_stages
        or result.stages.parent_block() is not ms
    ):
        raise ValueError("Equilibrium stages must belong to the adapted contactor")
    ms._tbp_adapter_equilibria = {
        idx: stage.equilibrium for idx, stage in result.stages.items()
    }


def _validate_recipe(recipe, aq, org):
    recycle = recipe.recycle_fraction
    scrub = recipe.scrub_recycle_fraction
    entrainment, loss, dissolved = (
        recipe.entrainment_fraction,
        recipe.loss_fraction,
        recipe.dissolution_fraction,
    )
    _nonnegative(recipe.organic_l_h, recycle, scrub, entrainment, loss, dissolved)
    if (
        recipe.organic_l_h == 0
        or max(recycle, scrub) >= 1
        or dissolved > 1
        or recipe.purge_fraction < 0
    ):
        raise ValueError(
            "Require positive flow, feasible splits and a finite recycle bleed"
        )
    if recipe.organic_mol_l.keys() - org.keys():
        raise ValueError("Unsupported organic species")
    _check_stream(recipe.organic_mol_l)
    for section in recipe.sections.values():
        if (
            not isinstance(section.stages, int)
            or isinstance(section.stages, bool)
            or section.stages < 1
            or not math.isfinite(section.organic_to_aqueous)
            or section.organic_to_aqueous <= 0
        ):
            raise ValueError("Require positive stage count and phase ratio")
        if section.extents and (
            recipe.chemistry.mode != "empirical"
            or len(section.extents) != section.stages
        ):
            raise ValueError("Specify one extent mapping per empirical stage only")
        if (
            section.aqueous_mol_l.keys() - aq.keys()
            or "FeOH3_s" in section.aqueous_mol_l
        ):
            raise ValueError("Unsupported aqueous species")
        _check_stream(section.aqueous_mol_l)
        if recipe.chemistry.mode == "epcsaft_adapter":
            _check_adapter_stability(
                section, aq | org, dict(section.aqueous_mol_l) | recipe.organic_mol_l
            )
        check_fe_precipitation(
            sum(row.get("precipitate", 0) for row in section.extents),
            saturation_index_upper=section.saturation_index_upper,
            solids_route=recipe.solids_route,
        )


def _organic_boundary(b, recipe, sections, previous, ledgers):
    recycle = recipe.recycle_fraction
    entrainment = recipe.entrainment_fraction
    loss = recipe.loss_fraction
    dissolved = recipe.dissolution_fraction
    first = next(iter(sections))
    inlet = sections[first].mscontactor.organic_inlet_state[0].flow_mol_comp
    ledgers["dissolution"] = {
        s: (dissolved if s in ("TBP_org", "diluent_org") else 0) * v
        for s, v in previous.items()
    }
    b.sinks.append(ledgers["dissolution"])
    recovered = {s: v - ledgers["dissolution"][s] for s, v in previous.items()}
    for key, fraction in (
        ("purge", recipe.purge_fraction),
        ("entrainment", entrainment),
        ("loss", loss),
        ("recycle", recycle),
    ):
        ledgers[key] = {s: fraction * v for s, v in recovered.items()}
        if key != "recycle":
            b.sinks.append(ledgers[key])
    for s, v in inlet.items():
        fresh = recipe.organic_l_h * (1 - recycle) * recipe.organic_mol_l.get(s, 0)
        b.fresh[first, s] = fresh
        b.tear[first, s] = recipe.organic_l_h * recycle * recipe.organic_mol_l.get(s, 0)
        b.inlet[first, s] = (
            v
            == fresh
            + (1 - b.closure) * b.tear[first, s]
            + b.closure * ledgers["recycle"][s]
        )
        if recycle:
            b.return_fraction[first, s] = recycle * (
                1 - dissolved if s in ("TBP_org", "diluent_org") else 1
            )
        v.set_value(recipe.organic_l_h * recipe.organic_mol_l.get(s, 0))
    ledgers["makeup"] = {s: b.fresh[first, s] for s in inlet}


def _build(recipe, model):
    chemistry = recipe.chemistry
    aq, org = chemistry.formulas()
    _validate_recipe(recipe, aq, org)
    adapter, package = (
        _adapter_package(chemistry)
        if chemistry.mode == "epcsaft_adapter"
        else (None, None)
    )
    model = pe.ConcreteModel() if model is None else model
    if model.component("fs") is not None and model.fs.component("tbp") is not None:
        raise ValueError("A TBP train already exists on this flowsheet")
    if model.component("fs") is None:
        model.fs = FlowsheetBlock(dynamic=False)
    model.fs.tbp = b = pe.Block()
    b.aqueous_properties = sx.MolarFlowParameters(phase="aqueous", species=tuple(aq))
    b.organic_properties = sx.MolarFlowParameters(phase="organic", species=tuple(org))
    sections = {
        name: _build_section(
            b, name, recipe.sections[name], chemistry, adapter, package
        )
        for name in SECTIONS
        if name in recipe.sections
    }
    stages = {}
    ledgers = {}
    b.fresh = {}
    b.sinks = []
    b.closure = pe.Param(initialize=1, mutable=True, within=pe.UnitInterval)
    b.return_fraction = {}
    b.tear = {}
    b.inlet = pe.Constraint(pe.Any)
    previous = None
    for name, unit in sections.items():
        ms = unit.mscontactor
        section = recipe.sections[name]
        for k in ms.elements:
            stages[name, k] = dict(ms.aqueous[0, k].flow_mol_comp) | dict(
                ms.organic[0, k].flow_mol_comp
            )
        ratio = recipe.scrub_recycle_fraction if name == "scrub" else 0
        volume = recipe.organic_l_h / section.organic_to_aqueous
        outlet = ms.aqueous[0, section.stages].flow_mol_comp
        for s, v in ms.aqueous_inlet_state[0].flow_mol_comp.items():
            fresh = volume * (1 - ratio) * section.aqueous_mol_l.get(s, 0)
            b.fresh[name, s] = fresh
            b.tear[name, s] = volume * ratio * section.aqueous_mol_l.get(s, 0)
            b.inlet[name, s] = (
                v
                == fresh
                + (1 - b.closure) * b.tear[name, s]
                + b.closure * ratio * outlet[s]
            )
            if ratio:
                b.return_fraction[name, s] = ratio
            v.set_value(volume * section.aqueous_mol_l.get(s, 0))
        ledgers[name + "_fresh"] = {s: b.fresh[name, s] for s in aq}
        if ratio:
            ledgers["scrub_return"] = {s: ratio * v for s, v in outlet.items()}
        ledgers[name + "_effluent"] = {s: (1 - ratio) * v for s, v in outlet.items()}
        if name == "regeneration" and "FeOH3_s" in aq:
            ledgers["solids"] = {"FeOH3_s": ledgers[name + "_effluent"].pop("FeOH3_s")}
            b.sinks.append(ledgers["solids"])
        b.sinks.append(ledgers[name + "_effluent"])
        if name == "strip" and adapter is None:
            h = ms.aqueous_inlet_state[0].flow_mol_comp["H_aq"]
            rates = ms.heterogeneous_reaction_extent
            li = sum(rates[0, k, "strip_li"] for k in ms.elements)
            others = sum(
                rates[0, k, "strip_na"] + chemistry.mg_sites * rates[0, k, "strip_mg"]
                for k in ms.elements
            )
            ledgers["acid"] = dict(
                initial=h,
                net=li + others,
                residual=outlet["H_aq"],
                strip_li=li,
                other_sinks=others,
            )
        if previous is not None:
            for s, v in ms.organic_inlet_state[0].flow_mol_comp.items():
                b.inlet[name, s] = v == previous[s]
        previous = ms.organic[0, 1].flow_mol_comp
    _organic_boundary(b, recipe, sections, previous, ledgers)
    if adapter is not None:
        for unit in sections.values():
            for s, v in unit.mscontactor.organic_inlet_state[0].flow_mol_comp.items():
                v.set_value(recipe.organic_l_h * recipe.organic_mol_l.get(s, 0))
            for phase in ("aqueous", "organic"):
                states = list(_states(unit, phase))
                for state in states[1:]:
                    for s, v in state.items():
                        v.set_value(states[0][s].value)
            _attach_adapter(unit, adapter, chemistry.equilibrium)
    build = TBPBuild(model, b, recipe, sections, stages, ledgers)
    build.verify_adapter_blocks()
    if degrees_of_freedom(b) != 0:
        raise ValueError("TBP sections must be square")
    return build


def build_tbp_stage(
    section: str,
    contact: TBPSection,
    organic_mol_l: Mapping[str, float],
    *,
    organic_l_h: float,
    chemistry: TBPStageChemistry = TBPStageChemistry(),
    solids_route: bool = False,
    model=None,
) -> TBPBuild:
    """Build a once-through countercurrent section, including a single contact."""
    if section not in SECTIONS:
        raise ValueError("Unknown TBP section")
    return _build(
        TBPCircuitRecipe(
            {section: contact},
            organic_l_h,
            organic_mol_l,
            chemistry,
            solids_route=solids_route,
        ),
        model,
    )


def build_tbp_circuit(recipe: TBPCircuitRecipe, *, model=None) -> TBPBuild:
    """Build extraction, scrub, strip and regeneration in organic flow order."""
    if set(recipe.sections) != set(SECTIONS):
        raise ValueError("A circuit requires all four TBP sections")
    return _build(recipe, model)
