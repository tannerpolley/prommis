#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Native countercurrent extraction with stage-specific ePC-SAFT declarations.

Use epcsaft_pse.adapt_mscontactor for a single equilibrium problem. This
extension supports different active species per stage, affine feed maps and
entrainment coupled to the material balances. Flows are in mol/h.
"""

import json
import math
import os
import re
import shutil
import time
from dataclasses import KW_ONLY, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from pyomo.common.collections import ComponentMap
from pyomo.common.config import ConfigValue
from pyomo.common.errors import ApplicationError
from pyomo.contrib.pynumero.exceptions import PyNumeroEvaluationError
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP
from pyomo.core.expr.numeric_expr import DivisionExpression
from pyomo.environ import (
    Block,
    ConcreteModel,
    Constraint,
    Expression,
    NonNegativeReals,
    Objective,
    RangeSet,
    Reference,
    Set,
    SolverFactory,
    Suffix,
    TransformationFactory,
    Var,
    units,
    value,
)
from pyomo.opt import check_optimal_termination
from pyomo.util.calc_var_value import calculate_variable_from_constraint

import idaes
from idaes.core import (
    Component,
    FlowDirection,
    FlowsheetBlock,
    MaterialBalanceType,
    MaterialFlowBasis,
    Phase,
    PhysicalParameterBlock,
    ProcessBlockData,
    StateBlock,
    StateBlockData,
    declare_process_block_class,
)
from idaes.core.base.property_meta import HasPropertyClassMetadata
from idaes.core.scaling import CustomScalerBase
from idaes.core.scaling.util import get_scaling_factor_suffix
from idaes.core.util.misc import add_object_reference

import numpy as np

from prommis.solvent_extraction.solvent_extraction import SolventExtraction

EXTRACTION_WALL_SECONDS = 1200


def _engine():
    try:
        from epcsaft import equilibrium
        from epcsaft.idaes import PropertyExternalFunction, asl_library
    except ModuleNotFoundError as exc:
        if exc.name != "epcsaft":
            raise
        raise ModuleNotFoundError(
            "Native extraction requires epcsaft. Install it with pip install epcsaft.",
            name=exc.name,
        ) from exc
    return equilibrium, PropertyExternalFunction, asl_library


@dataclass(frozen=True)
class Chemistry:
    """A fixed stage declaration. Packet identifiers include their revision.

    For fitted declarations, supply the packet used for the fit and the
    fitted reaction names required in this stage's active Problem.
    """

    species: tuple
    supports: tuple
    conservation: tuple
    charges: tuple
    control_species: tuple
    feed_offset: tuple
    feed_matrix: tuple
    mixture: object
    problem: object
    certify: object
    parameters: tuple = ()
    _: KW_ONLY
    # Fixed-T/P two-liquid ePC-SAFT record: continuation, phase-identity species and minimum gap.
    continuation: object
    identity_component: str
    minimum_gap: float
    packet_id: str | None = None
    fit_packet_id: str | None = None
    fit_id: str | None = None
    reaction_coordinates: tuple = ()

    def __deepcopy__(self, memo):
        # Clones share the fixed Engine declaration, never the model's flow variables.
        return self

    def __post_init__(self):
        if self.fit_id is not None or self.fit_packet_id is not None:
            if not self.packet_id or self.packet_id != self.fit_packet_id:
                raise ValueError("fit and parameter packet revisions must match")
            if not self.fit_id or not self.reaction_coordinates:
                raise ValueError("fit requires an identity and reaction coordinates")
        supports = self.supports
        if (
            len(supports) != 2
            or not all(supports)
            or len(set(self.species)) != len(self.species)
            or set().union(*supports) != set(self.species)
            or sum(map(len, supports)) != len(self.species)
        ):
            raise ValueError(
                "this stage requires disjoint, complete chemistry phase supports"
            )
        ids = set(self.mixture.component_ids)
        if (
            not ids.issubset(self.species)
            or self.identity_component not in ids
            or (
                tuple(set(p.support or ()) for p in self.problem.phases)
                != tuple(ids.intersection(support) for support in supports)
            )
        ):
            raise ValueError("active phase supports must match the stage mixture")
        reactions = self.problem.reactions
        if not set(self.reaction_coordinates).issubset(
            r.name for r in reactions
        ) or any(
            not r.stoichiometry or not ids.issuperset(r.stoichiometry)
            for r in reactions
        ):
            raise ValueError("missing reaction coordinates in the active problem")
        if not set(self.control_species).issubset(
            set(self.species) | dict(self.parameters).keys()
        ):
            raise ValueError("missing feed control coordinates")
        if len(self.feed_offset) != len(ids) or np.shape(self.feed_matrix) != (
            len(ids),
            len(self.control_species),
        ):
            raise ValueError(
                "affine feed map must cover the active mixture and controls"
            )


class _Incoming(dict):
    """Keep Pyomo expressions in the clone graph instead of capturing the original model."""

    def __call__(self, k, s):
        return self[k, s]


UNITS = {
    "time": units.hour,
    "length": units.m,
    "mass": units.kg,
    "amount": units.mol,
    "temperature": units.K,
}


@declare_process_block_class("MolarFlowParameters")
class MolarFlowParametersData(PhysicalParameterBlock):
    """One phase whose state is the molar flow of each declared species."""

    CONFIG = PhysicalParameterBlock.CONFIG()
    CONFIG.declare("phase", ConfigValue(domain=str))
    CONFIG.declare("species", ConfigValue(domain=tuple))
    CONFIG.declare("molar_mass_kg_mol", ConfigValue(domain=dict, default=None))
    # Opt-in: solution volume is a per-state flow the caller supplies, independent of the H2O amount.
    CONFIG.declare("declared_volume", ConfigValue(domain=bool, default=False))

    def build(self):
        super().build()
        self.add_component(self.config.phase, Phase())
        for s in self.config.species:
            self.add_component(s, Component())
        self._state_block_class = MolarFlowState  # noqa: F821 (declared by IDAES)

    @classmethod
    def define_metadata(cls, obj):
        obj.add_properties(
            {
                "flow_mol_comp": {"method": None},
                "flow_vol": {"method": "_flow_vol"},
                "conc_mass_comp": {"method": "_conc_mass_comp"},
            }
        )
        obj.add_default_units(UNITS)


@declare_process_block_class("MolarFlowState", block_class=StateBlock)
class MolarFlowStateData(StateBlockData):
    """Component molar flows, with mol/h units applied at the material balance interface."""

    def build(self):
        super().build()
        self.flow_mol_comp = Var(self.params.component_list, initialize=0.0)

    def _flow_vol(self):
        if self.params.config.declared_volume:
            self.flow_vol = Var(
                domain=NonNegativeReals, initialize=1.0
            )  # L/h of solution, fixed by the caller
            return
        # The liquor accounting declares 1 kg water per litre.
        self.flow_vol = Expression(
            expr=self.flow_mol_comp["H2O"] * self.params.config.molar_mass_kg_mol["H2O"]
        )

    def _conc_mass_comp(self):
        mass = self.params.config.molar_mass_kg_mol
        self.conc_mass_comp = Expression(
            self.params.component_list,
            rule=lambda b, j: b.flow_mol_comp[j] * mass[j] / b.flow_vol,
        )

    def get_material_flow_terms(self, p, j):
        return (
            self.flow_mol_comp[j] * units.mol / units.hour
        )  # IDAES balances carry the units

    def get_material_flow_basis(self):
        return MaterialFlowBasis.molar

    def default_material_balance_type(self):
        return MaterialBalanceType.componentTotal

    def define_state_vars(self):
        return {"flow_mol_comp": self.flow_mol_comp}


@declare_process_block_class("ExtentReactions")
class ExtentReactionsData(ProcessBlockData, HasPropertyClassMetadata):
    """Heterogeneous reactions whose extents are algebraic transfer coordinates, keyed (reaction, phase, species).

    The empty element list leaves PrOMMiS SolventExtraction without distribution-coefficient equations.
    """

    CONFIG = ProcessBlockData.CONFIG()
    CONFIG.declare("stoichiometry", ConfigValue(domain=dict))

    def build(self):
        super().build()
        self.reaction_stoichiometry = dict(self.config.stoichiometry)
        self.reaction_idx = Set(
            initialize=list(dict.fromkeys(r for r, _, _ in self.reaction_stoichiometry))
        )
        self.element_list = Set(initialize=[])

    @classmethod
    def define_metadata(cls, obj):
        obj.add_default_units(UNITS)

    def build_reaction_block(self, *args, **kwargs):
        return ExtentReactionBlock(
            *args, parameters=self, **kwargs
        )  # noqa: F821 (declared by IDAES)


@declare_process_block_class("ExtentReactionBlock")
class ExtentReactionBlockData(ProcessBlockData):
    CONFIG = ProcessBlockData.CONFIG()
    CONFIG.declare("parameters", ConfigValue())

    def build(self):
        super().build()
        add_object_reference(self, "params", self.config.parameters)


@declare_process_block_class("EpcsaftExtractionReactions")
class EpcsaftExtractionReactionsData(ExtentReactionsData):
    """Extent reactions whose stage blocks close each stage with the native ePC-SAFT two-liquid equilibrium."""

    def build_reaction_block(self, *args, **kwargs):
        return EpcsaftExtractionReactionBlock(
            *args, parameters=self, **kwargs
        )  # noqa: F821 (declared by IDAES)


@declare_process_block_class("EpcsaftExtractionReactionBlock")
class EpcsaftExtractionReactionBlockData(ExtentReactionBlockData):
    def build_equilibrium(self, chemistry, controls, outlets, phases, first_order):
        """Equate each independent outlet ``outlets[s]`` to its Engine amount in phase ``phases[s]``.

        ``controls`` are the stage's entering flows; the Engine record anchors at their current values.
        """
        equilibrium, PropertyExternalFunction, asl_library = _engine()
        engine, ids = chemistry.mixture, chemistry.mixture.component_ids
        anchor = [value(c) for c in controls]
        amounts = {}
        # Match the Engine's sequential affine feed-map accumulation at the anchor.
        for j, offset, row in zip(
            ids, chemistry.feed_offset, chemistry.feed_matrix, strict=True
        ):
            total = float(offset)
            for a, n in zip(row, anchor, strict=True):
                total += a * n
            amounts[j] = total
        record = equilibrium.asl_record(
            engine,
            replace(chemistry.problem, feed=equilibrium.Amounts(amounts)),
            chemistry.continuation,
            chemistry.feed_offset,
            chemistry.feed_matrix,
            anchor,
            ids.index(chemistry.identity_component),
            chemistry.minimum_gap,
            warm_start=False,
        )
        self.derivatives = "first_order" if first_order else "exact"
        self.phase_component_amount = PropertyExternalFunction(
            library=str(asl_library()),
            function="epcsaft_equilibrium_phase_component_amount"
            + ("_first_order" if first_order else ""),
        )
        args = (
            chemistry.problem.T,
            chemistry.problem.P,
            *controls,
            *engine.active_parameter_values,
            record,
        )
        # A species can be transported through the common cascade basis while
        # being absent from an individual stage's declared equilibrium support.
        self.equilibrium_amount = Expression(
            list(outlets),
            rule=lambda b, s: (
                b.phase_component_amount(*args, str(phases[s]), str(ids.index(s)))
                if s in ids
                else 0.0
            ),
        )
        self.equilibrium_constraint = Constraint(
            list(outlets),
            rule=lambda b, s: outlets[s] == b.equilibrium_amount[s],
        )
        self._outlets = outlets

    def seed_equilibrium(self):
        """Set each bound outlet to the Engine amount at the current entering flows."""
        for s, outlet in self._outlets.items():
            outlet.set_value(value(self.equilibrium_amount[s]))


def build_stages(
    chemistry,
    aqueous_feed,
    organic_feed,
    stages,
    *,
    model=None,
    maximum_stages=5,
    case=None,
    entrainment=None,
    first_order=False,
    profiles=None,
):
    """Build aqueous-forward and organic-backward stages on a mutable case.

    The optional entrainment hook receives the contactor, outlet flows,
    parameters, feeds, stage indices and default incoming(k, species). It
    attaches loss balances and returns the effective incoming accessor.
    """
    if type(stages) is not int or stages not in range(1, maximum_stages + 1):
        raise ValueError(
            f"stage count must be an integer from 1 through {maximum_stages}"
        )
    chemistries = (
        (chemistry,) * stages if isinstance(chemistry, Chemistry) else tuple(chemistry)
    )
    if len(chemistries) != stages:
        raise ValueError("one fixed chemistry declaration is required per stage")
    chemistry = chemistries[0]
    species, basis = chemistry.species, np.asarray(chemistry.conservation)
    if any(
        c.species != species
        or c.supports != chemistry.supports
        or c.conservation != chemistry.conservation
        for c in chemistries
    ):
        raise ValueError(
            "outer species, phase allocation and conserved quantities must agree across stages"
        )
    if (
        basis.ndim != 2
        or basis.shape[1] != len(species)
        or not 0 < len(basis) < len(species)
    ):
        raise ValueError("conservation rows must leave independent extent coordinates")
    # Balance rows determine the pivot species; Engine equalities close the remaining degrees of freedom.
    pivots = []
    for j in range(len(species)):
        if np.linalg.matrix_rank(basis[:, [*pivots, j]]) > len(pivots):
            pivots.append(j)
    if len(pivots) != len(basis):
        raise ValueError("chemistry conservation rows must be independent")
    independent = [j for j in range(len(species)) if j not in pivots]
    # One extent per independent species, N = [-B_p^-1 B_i; I], so outlets conserve every chemistry row.
    extents = np.zeros((len(species), len(independent)))
    extents[pivots] = -np.linalg.solve(basis[:, pivots], basis[:, independent])
    extents[independent, range(len(independent))] = 1.0
    if np.linalg.norm(basis @ extents, ord=np.inf) > 1e-12 or np.linalg.matrix_rank(
        extents
    ) != len(species) - len(basis):
        raise ValueError(
            "extent stoichiometry must span the null space of the chemistry conservation rows"
        )
    phases = {
        name: p for p, support in enumerate(chemistry.supports) for name in support
    }
    inlet = {
        s: float(aqueous_feed.get(s, 0.0) + organic_feed.get(s, 0.0)) for s in species
    }
    if any(not np.isfinite(n) or n < 0 for n in inlet.values()):
        raise ValueError("chemistry feed must be finite and nonnegative")
    model = ConcreteModel() if model is None else model
    model.case = SimpleNamespace() if case is None else case
    if model.component("fs") is None:
        model.fs = FlowsheetBlock(dynamic=False)
    fs = model.fs
    names = ("aqueous", "organic")
    fs.aqueous_properties = MolarFlowParameters(
        phase="aqueous", species=chemistry.supports[0]
    )  # noqa: F821 (declared by IDAES)
    fs.organic_properties = MolarFlowParameters(
        phase="organic", species=chemistry.supports[1]
    )  # noqa: F821 (declared by IDAES)
    stoichiometry = {
        (species[j], names[phases[s]], s): float(extents[i, r])
        for r, j in enumerate(independent)
        for i, s in enumerate(species)
        if extents[i, r]
    }
    fs.extents = EpcsaftExtractionReactions(
        stoichiometry=stoichiometry
    )  # noqa: F821 (declared by IDAES)
    fs.extraction = SolventExtraction(
        number_of_finite_elements=stages,
        heterogeneous_reaction_package=fs.extents,
        aqueous_stream={
            "property_package": fs.aqueous_properties,
            "flow_direction": FlowDirection.forward,
        },
        organic_stream={
            "property_package": fs.organic_properties,
            "flow_direction": FlowDirection.backward,
        },
    )
    unit = fs.extraction.mscontactor
    fs.stages = RangeSet(stages)
    flows = {
        (k, s): getattr(unit, names[phases[s]])[0, k].flow_mol_comp[s]
        for k in fs.stages
        for s in species
    }
    feeds = {
        s: getattr(unit, names[phases[s]] + "_inlet_state")[0].flow_mol_comp[s]
        for s in species
    }
    for flow in (*flows.values(), *feeds.values()):
        flow.setlb(0.0)
    for s, flow in feeds.items():
        flow.fix(inlet[s])
    fs.boundary = Reference(feeds)
    fs.stage = Block(fs.stages)
    for k in fs.stages:
        fs.stage[k].outlet = Reference({s: flows[k, s] for s in species})
    parameters = dict(chemistry.parameters)
    fs.parameters = Var(
        tuple(parameters), domain=NonNegativeReals, initialize=parameters
    )
    for s, n in parameters.items():
        fs.parameters[s].fix(n)
    model.case.chemistry = chemistry
    model.case.chemistries = chemistries
    model.case.feeds = (dict(aqueous_feed), dict(organic_feed))

    def incoming(k, s):
        if s in parameters:
            return fs.parameters[s]
        other = k - 1 if phases[s] == 0 else k + 1
        return flows[other, s] if other in fs.stages else feeds[s]

    if entrainment is not None:
        incoming = entrainment(unit, flows, fs.parameters, feeds, fs.stages, incoming)
    model.case.incoming = _Incoming(
        ((k, s), incoming(k, s)) for k in fs.stages for s in (*species, *parameters)
    )
    # Use fixed boundary variables directly to avoid redundant zero-flow equations.
    # Anchor each Engine record at the supplied profile or the boundary inventory.
    for (_, s), flow in flows.items():
        flow.set_value(inlet[s])
    if profiles is not None:
        initialize(model, profiles)
    for k in fs.stages:
        chemistry = chemistries[k - 1]
        unit.heterogeneous_reactions[fs.time.first(), k].build_equilibrium(
            chemistry,
            [model.case.incoming(k, s) for s in chemistry.control_species],
            {species[j]: fs.stage[k].outlet[species[j]] for j in independent},
            phases,
            first_order,
        )
    model.feasibility = Objective(expr=0.0)
    return model


def initialize(model, profiles):
    """Set retained stage amounts and their extents; no surrogate, cascade sweep or equilibrium solve."""
    if len(profiles) != len(model.fs.stages):
        raise ValueError("one retained profile is required per stage")
    for amounts in profiles:
        if set(amounts) != set(model.case.chemistry.species):
            raise ValueError(
                "retained profile must contain the complete declared species"
            )
        if any(not np.isfinite(n) or n < 0 for n in amounts.values()):
            raise ValueError("retained amounts must be finite and nonnegative")
    for k, amounts in zip(model.fs.stages, profiles, strict=True):
        for s, n in amounts.items():
            model.fs.stage[k].outlet[s].set_value(n)
    unit = model.fs.extraction.mscontactor
    for (_, k, r), extent in unit.heterogeneous_reaction_extent.items():
        extent.set_value(value(model.fs.stage[k].outlet[r] - model.case.incoming(k, r)))
    for name in ("aqueous", "organic"):
        generation = getattr(unit, name + "_heterogeneous_reactions_generation")
        for index, constraint in getattr(
            unit, name + "_heterogeneous_reaction_constraint"
        ).items():
            calculate_variable_from_constraint(generation[index], constraint)


def _scaled_kkt(logfile):
    """Read IPOPT's convergence errors in the explicitly scaled coordinates."""
    text = Path(logfile).read_text() if Path(logfile).is_file() else ""
    return {
        key: float(matches[-1])
        for key, label in (
            ("stationarity", "Dual infeasibility"),
            ("complementarity", "Complementarity"),
            ("feasibility", "Constraint violation"),
            ("bound_violation", "Variable bound violation"),
            ("overall_error", "Overall NLP error"),
        )
        if (matches := re.findall(r"^" + label + r"\.*:\s+(\S+)", text, re.MULTILINE))
    }


def _kkt(model, nlp=None):
    """Record KKT residuals in the original model's coordinates."""
    if nlp is None:
        configure_asl()
        nlp = PyomoNLP(model)
    variables, constraints = nlp.get_pyomo_variables(), nlp.get_pyomo_constraints()
    x = np.array([value(v) for v in variables])
    dual = -np.array([model.dual.get(c, 0.0) for c in constraints])
    zl = np.array([model.ipopt_zL_out.get(v, 0.0) for v in variables])
    zu = -np.array([model.ipopt_zU_out.get(v, 0.0) for v in variables])
    nlp.set_primals(x)
    nlp.set_duals(dual)
    g = nlp.evaluate_constraints()
    lower, upper = nlp.primals_lb(), nlp.primals_ub()
    gl, gu = nlp.constraints_lb(), nlp.constraints_ub()
    lf, uf = np.isfinite(lower), np.isfinite(upper)
    rows = np.flatnonzero(gl < gu)
    up, down = np.maximum(dual[rows], 0.0), np.maximum(-dual[rows], 0.0)
    up_finite, down_finite = np.isfinite(gu[rows]), np.isfinite(gl[rows])
    stationarity = (
        nlp.evaluate_grad_objective() + nlp.evaluate_jacobian().T @ dual - zl + zu
    )
    return {
        "stationarity": float(np.max(abs(stationarity))),
        "complementarity": float(
            max(
                np.max(abs(zl[lf] * (x - lower)[lf]), initial=0),
                np.max(abs(zu[uf] * (upper - x)[uf]), initial=0),
                np.max(abs(up[up_finite] * (gu - g)[rows][up_finite]), initial=0),
                np.max(abs(down[down_finite] * (g - gl)[rows][down_finite]), initial=0),
            )
        ),
        "feasibility": float(
            max(
                np.max(np.maximum(gl - g, 0)),
                np.max(np.maximum(g - gu, 0)),
                np.max(np.maximum(lower - x, 0)),
                np.max(np.maximum(x - upper, 0)),
            )
        ),
        "multiplier_sign": float(
            max(
                np.max(-zl),
                np.max(-zu),
                np.max(up[~up_finite], initial=0),
                np.max(down[~down_finite], initial=0),
                0,
            )
        ),
    }


def _load_scaled_solution(model, scaled):
    """Map the returned primal and IPOPT multipliers back to the physical model."""
    factors = scaled.component_scaling_factor_map
    objective = next(scaled.component_data_objects(Objective, active=True))
    objective_factor = factors[objective]
    for original in model.component_data_objects(Var):
        if not original.fixed:
            variable = scaled.find_component(original.name)
            if variable.value is not None:
                original.set_value(
                    variable.value / factors[variable], skip_validation=True
                )
    for name in ("dual", "ipopt_zL_out", "ipopt_zU_out"):
        target = getattr(model, name)
        target.clear()
        for component, multiplier in getattr(scaled, name).items():
            target[model.find_component(component.name)] = (
                multiplier * factors[component] / objective_factor
            )


def _ipopt(model, directory, options):
    """One IPOPT run with its option file and log in ``directory``; the result, or the error IPOPT's exit raised."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "ipopt.opt"
    path.write_text("".join(f"{key} {item}\n" for key, item in options.items()))
    try:
        return SolverFactory(
            "ipopt",
            executable=shutil.which(
                "ipopt", path=idaes.bin_directory
            ),  # ipopt.exe on Windows
            # IPOPT splits option values at spaces; relative to the tutorial folder the path has none.
            options={"option_file_name": os.path.relpath(path)},
        ).solve(model, logfile=str(directory / "ipopt.log"), load_solutions=False)
    except ApplicationError as error:
        return error
    except (
        ValueError
    ) as error:  # Pyomo refuses to load the point of an IPOPT error status
        if "bad status" not in str(error):
            raise
        return error


def _attempt(name, result, directory):
    """IPOPT's exit message and iteration count of one attempt, read from its log."""
    log = Path(directory) / "ipopt.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    found = {
        key: re.findall(pattern, text)
        for key, pattern in (
            ("iterations", r"Number of Iterations\.+:\s+(\d+)"),
            ("exit", r"EXIT: (.+)"),
        )
    }
    return {
        "attempt": name,
        "message": (
            found["exit"][-1].strip()
            if found["exit"]
            else (
                str(result)
                if isinstance(result, Exception)
                else str(result.solver.message)
            )
        ),
        "iterations": int(found["iterations"][-1]) if found["iterations"] else None,
    }


def solved_values(model):
    """Every variable value; equal to the stored tuple only while the model still holds its accepted solve."""
    return tuple(v.value for v in model.component_data_objects(Var))


def _optimal(result):
    return (
        not isinstance(result, Exception)
        and check_optimal_termination(result)
        and "Optimal Solution Found" in str(result.solver.message)
    )


class SolventExtractionScaler(CustomScalerBase):
    """Use the initialized flowsheet to set order-of-magnitude IPOPT scales."""

    @staticmethod
    def _inverse_magnitude(magnitude):
        if not magnitude:
            return 1.0
        # Choose a decade from the nominal, then use its nearest binary scale.
        # IPOPT can divide out a power of two exactly when evaluating the raw NLP.
        return 2.0 ** -round(round(math.log10(magnitude)) * math.log2(10))

    def variable_scaling_routine(self, model, overwrite=False, submodel_scalers=None):
        fs = model.fs
        amounts = ComponentMap()
        if hasattr(fs, "stage"):
            inventory = {}
            for species, feed in fs.boundary.items():
                outlets = [fs.stage[k].outlet[species] for k in fs.stages]
                nominal = max(abs(v.value or 0.0) for v in (feed, *outlets))
                inventory[species] = nominal
                for flow in outlets:
                    amounts[flow] = nominal
                amounts[feed] = abs(feed.value or 0.0) or nominal
            unit = fs.extraction.mscontactor
            for component in (
                unit.heterogeneous_reaction_extent,
                unit.aqueous_heterogeneous_reactions_generation,
                unit.organic_heterogeneous_reactions_generation,
            ):
                for index, variable in component.items():
                    # A transfer is a difference of flows, which can round to zero at the starting point.
                    amounts[variable] = inventory[index[-1]]
        for variable in model.component_data_objects(Var):
            if variable.parent_component().local_name == "split_fraction":
                magnitude = 1.0
            else:
                magnitude = amounts.get(variable, abs(variable.value or 0.0))
            if (
                not magnitude
                and not variable.fixed
                and variable.lb is not None
                and variable.ub is not None
            ):
                magnitude = variable.ub - variable.lb
            self.set_variable_scaling_factor(
                variable, self._inverse_magnitude(magnitude), overwrite=overwrite
            )

    def constraint_scaling_routine(self, model, overwrite=False, submodel_scalers=None):
        fs = model.fs
        outlets = ComponentMap()
        if hasattr(fs, "stage"):
            unit = fs.extraction.mscontactor
            for k in fs.stages:
                reactions = unit.heterogeneous_reactions[fs.time.first(), k]
                for s, row in reactions.equilibrium_constraint.items():
                    outlets[row] = fs.stage[k].outlet[s]
        for equation in model.component_data_objects(Constraint, active=True):
            if equation in outlets:
                # Scale by the dissolved or outlet amount without evaluating the Engine at nominal inputs.
                factor = self.get_scaling_factor(outlets[equation])
            else:
                terms = self.get_sum_terms_nominal_values(equation)
                factor = self._inverse_magnitude(max(map(abs, terms), default=0.0))
            self.set_constraint_scaling_factor(equation, factor, overwrite=overwrite)
        for objective in model.component_data_objects(Objective, active=True):
            expr = objective.expr
            while expr.is_named_expression_type():
                expr = expr.expr
            if isinstance(expr, DivisionExpression):
                numerator, denominator = expr.args
                magnitude = sum(
                    map(abs, self.get_sum_terms_nominal_values(numerator))
                ) / (abs(sum(self.get_sum_terms_nominal_values(denominator))) or 1.0)
            else:
                magnitude = (
                    sum(map(abs, self.get_sum_terms_nominal_values(expr)))
                    if expr.is_potentially_variable()
                    else abs(value(expr))
                )
            get_scaling_factor_suffix(objective.parent_block())[objective] = (
                self._inverse_magnitude(magnitude)
            )

    def limit_variable_scaling(self, model, dual_error_amplification):
        # A raw dual residual is the scaled residual times the variable-to-objective scale ratio.
        objective = next(model.component_data_objects(Objective, active=True), None)
        objective_factor = (
            1.0
            if objective is None
            else get_scaling_factor_suffix(objective.parent_block())[objective]
        )
        limit = dual_error_amplification * objective_factor
        for variable in model.component_data_objects(Var):
            if self.get_scaling_factor(variable) > limit:
                self.set_variable_scaling_factor(variable, limit, overwrite=True)


def solve(
    model,
    directory,
    *,
    closure_tolerance,
    throughput_normalization,
    wall_seconds=EXTRACTION_WALL_SECONDS,
    hessian="exact",
    max_iterations=50,
):
    """Run IPOPT on the IDAES-scaled model using the caller's closure policy.

    Throughput normalization is the dimensionless ratio to the nominal feed.
    """
    directory = Path(directory).resolve()
    options = {
        "print_user_options": "yes",
        "hessian_approximation": hessian,
        "bound_relax_factor": 0.0,
        "nlp_scaling_method": "none",
        "tol": 1e-11,
        "constr_viol_tol": closure_tolerance / max(1.0, throughput_normalization),
        "dual_inf_tol": 1e-7,
        "compl_inf_tol": 1e-7,
        "max_iter": max_iterations,
        "acceptable_iter": 0,
        "bound_push": 1e-8,
        "bound_frac": 1e-8,
        "mu_init": 1e-6,
        "max_cpu_time": float(wall_seconds),
    }
    if len(model.fs.stages) == 1:
        options["expect_infeasible_problem"] = "yes"
    started = time.monotonic()
    scaler = SolventExtractionScaler(
        overwrite=True,
        max_variable_scaling_factor=2.0**14,
        max_constraint_scaling_factor=2.0**33,
        min_variable_scaling_factor=2.0**-33,
        min_constraint_scaling_factor=2.0**-33,
    )
    dual_error_amplification = 2.0 ** math.ceil(
        math.log2(options["dual_inf_tol"] / options["tol"])
    )
    scaler.scale_model(
        model,
        second_stage_fill_in=[
            lambda m: scaler.limit_variable_scaling(m, dual_error_amplification)
        ],
    )
    for name in ("dual", "ipopt_zL_out", "ipopt_zU_out"):
        if not hasattr(model, name):
            setattr(model, name, Suffix(direction=Suffix.IMPORT))
    # IPOPT tests the input-space absolute tolerances before its internal scaling.
    # Case metadata owns live Engine objects and is not part of the NLP.
    scaled = model.clone(memo={id(model.case): None})
    TransformationFactory("core.scale_model").apply_to(scaled, rename=False)
    left = wall_seconds - (time.monotonic() - started)
    if left <= 0:
        raise TimeoutError("candidate wall budget exhausted")
    options["max_cpu_time"] = left
    model.case.solved_values = None
    attempt, result = "user-scaling", _ipopt(scaled, directory, options)
    attempts = [_attempt(attempt, result, directory)]
    optimal = _optimal(result)
    model.case.solution = {
        "termination": "optimal" if optimal else "unresolved",
        "kkt": None,
        "scaled_kkt": _scaled_kkt(directory / "ipopt.log"),
        "attempt": attempt,
        "solve_and_kkt_s": time.monotonic() - started,
        "options": options,
        "attempts": attempts,
    }
    if not isinstance(result, Exception) and len(result.solution):
        scaled.solutions.load_from(result, ignore_invalid_labels=True)
        _load_scaled_solution(model, scaled)
        try:
            model.case.solution["kkt"] = _kkt(model)
        except PyNumeroEvaluationError as error:
            model.case.solution["raw_kkt_unavailable"] = str(error)
        model.case.solution["solve_and_kkt_s"] = time.monotonic() - started
    if not optimal:
        raise RuntimeError(
            "IPOPT unresolved: "
            + (
                f"{type(result).__name__}: {result}"
                if isinstance(result, Exception)
                else str(result.solver.termination_condition)
            )
            + "; attempts: "
            + json.dumps(attempts)
        )
    model.case.solved_values = solved_values(model)
    return model.case.solution


def configure_asl():
    from pyomo.contrib.pynumero.asl import AmplInterface

    # IDAES installs its ASL beside IPOPT, which need not be on the process search path.
    if not AmplInterface.available():
        library = Path(idaes.bin_directory) / "libpynumero_ASL.so"
        if library.is_file():
            AmplInterface.libname = str(library)
