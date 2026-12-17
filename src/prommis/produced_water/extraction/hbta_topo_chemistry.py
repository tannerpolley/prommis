#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Fixed-temperature HBTA/TOPO Set C equilibria and countercurrent initialization.

The fitted apparent Li/Na exchange and HBTA dissociation constants use
aqueous molal infinite dilution and organic 1 mol/L infinite dilution.
The parameter file preserves the Figiel chloride-mixture refit and the
ligand-derived organic priors. Aqueous BTA and OH use chloride ion priors.
"""

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module

from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process.waters import NOMINAL_WATER_MOL_L

TEMPERATURE_K = 298.15
PRESSURE_PA = 101325.0
TRACE_H = 1.0e-10
LN_K = {"R1": -15.523617784022598, "R2": -20.148974353930264, "R5": -24.586883726779362}
SEEDS = (0.05, 0.3, 1.0e-3, 0.9)
PRESSURE_RELATIVE_LIMIT = 1.0e-6
AQUEOUS = (
    "water",
    "lithium-cation",
    "sodium-cation",
    "hydrogen-cation",
    "chloride-anion",
    "hydroxide-anion",
    "bta-anion",
)
ORGANIC = ("diluent", "hbta", "topo", "lithium-carrier", "sodium-carrier")
SPECIES = AQUEOUS + ORGANIC
CHARGE = {
    "lithium-cation": 1,
    "sodium-cation": 1,
    "hydrogen-cation": 1,
    "chloride-anion": -1,
    "hydroxide-anion": -1,
    "bta-anion": -1,
}
MOIETIES = {  # conserved rows: every reaction below leaves each one unchanged
    "O": {"water": 1, "hydroxide-anion": 1},
    "diluent": {"diluent": 1},
    "Li": {"lithium-cation": 1, "lithium-carrier": 1},
    "Na": {"sodium-cation": 1, "sodium-carrier": 1},
    "Cl": {"chloride-anion": 1},
    "BTA": {"hbta": 1, "lithium-carrier": 1, "sodium-carrier": 1, "bta-anion": 1},
    "TOPO": {"topo": 1, "lithium-carrier": 1, "sodium-carrier": 1},
    "H": {"hydrogen-cation": 1, "hbta": 1, "hydroxide-anion": -1},
}
REACTIONS = {
    "RW": {"water": -1, "hydrogen-cation": 1, "hydroxide-anion": 1},
    "R1": {
        "lithium-cation": -1,
        "hbta": -1,
        "topo": -1,
        "lithium-carrier": 1,
        "hydrogen-cation": 1,
    },
    "R2": {
        "sodium-cation": -1,
        "hbta": -1,
        "topo": -1,
        "sodium-carrier": 1,
        "hydrogen-cation": 1,
    },
    "R5": {"hbta": -1, "hydrogen-cation": 1, "bta-anion": 1},
}


@lru_cache(maxsize=2)
def model(components):
    epcsaft = import_module("epcsaft")

    path = REPO_ROOT / "hbta_topo/parameters.json"
    return epcsaft.Mixture(
        epcsaft.Parameters.from_mapping(
            json.loads(path.read_text(encoding="utf-8")), components=components
        )
    )


@dataclass(frozen=True)
class State:
    """One contact per litre of aqueous phase. base > 0 is NaOH entering as NaA.T; base < 0 is HCl."""

    identity: str
    temperature_k: float
    organic_to_aqueous: float
    li: float  # aqueous feed, mol/L
    na: float
    hbta: float  # organic, mol/L of organic
    topo: float
    base: float = 0.0  # mol per L of aqueous
    hydrogen: float = 1.0e-10  # aqueous H+ before base, mol/L
    li_org: float = 0.0  # loaded organic Li and Na chelates, mol/L of organic
    na_org: float = 0.0
    bta: float = (
        0.0  # aqueous BTA- entering, mol/L (a set C cascade stage downstream of another)
    )


@lru_cache(maxsize=None)
def offsets(components: tuple[str, ...], temperature_k: float) -> dict[str, float]:
    """ln(c_ref) + mu_res(infinite dilution) per species: ln a_i = ln c_i + mu_res_i - offset_i."""
    mixture, ids = model(components), components
    result = {}
    for solvent, members, ln_reference in (
        ("water", AQUEOUS, None),
        ("diluent", ORGANIC, math.log(1000.0)),
    ):
        s = ids.index(solvent)
        pure = mixture.state(
            temperature_k,
            P=PRESSURE_PA,
            x=tuple(float(k == s) for k in range(len(ids))),
            phase="liquid",
        )
        if solvent == "water":
            result["water"] = (
                math.log(pure.molar_density)
                + pure.residual_chemical_potential_over_rt[s]
            )
            ln_reference = math.log(
                pure.molar_density * 0.01801528
            )  # c/m at infinite dilution, kg/m3: molal basis
        for name in members:
            if name == solvent or name not in ids:
                continue
            i = ids.index(name)
            x = [0.0] * len(ids)
            x[s], x[i] = 1.0 - 1.0e-20, 1.0e-20
            trace = mixture.state(
                temperature_k, P=PRESSURE_PA, x=tuple(x), phase="liquid"
            )
            result[name] = ln_reference + trace.residual_chemical_potential_over_rt[i]
    return result


def ln_k_at(reaction: str, ln_k_298: float, temperature_k: float) -> float:
    if (
        reaction == "RW"
    ):  # Harned and Robinson (1940) molal Kw: pKw 14.167 at 293.15 K, 13.995 at 298.15 K
        t = temperature_k
        return math.log(10.0) * (-4470.99 / t + 6.0875 - 0.01706 * t)
    return ln_k_298


def inventory(state: State) -> tuple[dict[str, float], dict[str, float]]:
    """Aqueous and organic feed amounts (mol) for one litre of aqueous; chloride closes the aqueous charge."""
    v = state.organic_to_aqueous
    base, acid = max(state.base, 0.0), max(-state.base, 0.0)
    li_c, na_c = state.li_org * v, state.na_org * v
    # NaOH saponifies the extractant first (NaOH + HA + T -> NaA.T + H2O); only NaOH beyond its capacity stays free.
    saponified = min(base, max(min(state.hbta, state.topo) * v - li_c - na_c, 0.0))
    na_c += saponified
    free = base - saponified
    aqueous = {
        "water": NOMINAL_WATER_MOL_L,
        "lithium-cation": state.li,
        "sodium-cation": state.na + free,
        "hydrogen-cation": state.hydrogen + acid,
        "hydroxide-anion": free,
        "bta-anion": state.bta,
    }
    aqueous["chloride-anion"] = state.li + state.na + state.hydrogen + acid - state.bta
    organic = {
        "hbta": state.hbta * v - li_c - na_c,
        "topo": state.topo * v - li_c - na_c,
        "lithium-carrier": li_c,
        "sodium-carrier": na_c,
    }
    if min(organic["hbta"], organic["topo"]) < -1.0e-15 or (
        li_c + na_c > 0 and min(state.hbta, state.topo) == 0.0
    ):
        raise ValueError(
            f"{state.identity}: organic metal inventory exceeds the extractant"
        )
    organic = {k: max(value, 0.0) for k, value in organic.items()}
    return aqueous, organic


def network(
    feed: dict[str, float], with_water: bool = False
) -> tuple[tuple[str, ...], list[tuple[str, dict]]]:
    """Present species and active reactions: closure of the positive feed under the set's reactions.

    Water autoprotolysis (RW) and OH- enter with free NaOH or when solve() finds the contact above pH 7. In acidic
    contacts OH- is below 1e-7 mol/L; carrying it there leaves unbuffered states stalled above the row tolerance.
    """
    water = with_water or feed.get("hydroxide-anion", 0.0) > 0.0
    reactions = [
        (name, REACTIONS[name])
        for name in (("RW",) if water else ()) + ("R1", "R2", "R5")
    ]
    present = {name for name, amount in feed.items() if amount > 0.0}
    changed = True
    while changed:
        changed = False
        for _, nu in reactions:
            for sign in (1, -1):
                if all(s in present for s, c in nu.items() if c * sign < 0):
                    new = {s for s, c in nu.items() if c * sign > 0} - present
                    present |= new
                    changed |= bool(new)
    active = [(n, nu) for n, nu in reactions if all(s in present for s in nu)]
    return tuple(s for s in SPECIES if s in present), active


def _seeded(feed_phases, active, fraction, species=SPECIES, aqueous=AQUEOUS):
    """Positive starting amounts: a small extent of each active reaction in whichever direction is feasible."""
    phases = [dict(p) for p in feed_phases]
    where = {s: 0 if s in aqueous else 1 for s in species}
    for _ in range(3):
        for _, nu in active:
            for sign in (1, -1):
                reactants = [s for s, c in nu.items() if c * sign < 0]
                if all(phases[where[s]].get(s, 0.0) > 0.0 for s in reactants):
                    extent = fraction * min(
                        phases[where[s]][s] / abs(nu[s]) for s in reactants
                    )
                    if (
                        "water" in nu
                    ):  # water autoprotolysis: a trace extent, not a fraction of 55 mol of water
                        extent = min(extent, 1.0e-7)
                    for s, c in nu.items():
                        phases[where[s]][s] = (
                            phases[where[s]].get(s, 0.0) + sign * c * extent
                        )
                    break
    return phases


def _certificate(
    state,
    mixture,
    components,
    problem,
    compiled,
    result,
    active,
    ln_k_engine,
):
    count = len(components)
    amounts, potentials, states = [], {}, []
    for p in range(2):
        x = tuple(result.mole_fractions[p * count : (p + 1) * count])
        phase_state = mixture.state(
            state.temperature_k, rho=result.molar_densities[p], x=x
        )
        states.append(phase_state)
        amounts.append(
            {name: result.amounts[p] * x[i] for i, name in enumerate(components)}
        )
        for i, name in enumerate(components):
            if (name in AQUEOUS) == (p == 0):
                potentials[name] = (
                    math.log(x[i] * phase_state.molar_density)
                    + phase_state.residual_chemical_potential_over_rt[i]
                )
    feed = problem.feed.values
    point = list(result.coordinates[: compiled.primal_size])
    gradient, jacobian = compiled.objective_gradient(point), compiled.jacobian(point)
    rows = [
        i
        for i, row in enumerate(compiled.rows)
        if str(row.kind).split(".")[-1] not in ("Chemical", "Pressure")
    ]
    kkt = max(
        abs(
            gradient[j]
            + math.fsum(
                mu * jacobian[i * compiled.primal_size + j]
                for mu, i in zip(result.constraint_multipliers, rows, strict=True)
            )
        )
        for j in range(compiled.primal_size)
    )
    return (
        amounts,
        potentials,
        {
            "balance_inf_norm": max(
                abs(
                    math.fsum(
                        w * (amounts[0][s] + amounts[1][s] - feed.get(s, 0.0))
                        for s, w in row.items()
                        if s in components
                    )
                )
                for row in MOIETIES.values()
            ),
            "charge_inf_norm": max(
                abs(math.fsum(CHARGE.get(s, 0) * a for s, a in phase.items()))
                for phase in amounts
            ),
            "absence_inf_norm": max(
                abs(amounts[p][s])
                for p in range(2)
                for s in components
                if (s in AQUEOUS) != (p == 0)
            ),
            "reaction_affinity_inf_norm": max(
                abs(
                    math.fsum(c * potentials[s] for s, c in nu.items()) - ln_k_engine[n]
                )
                for n, nu in active
            ),
            "kkt_stationarity_inf_norm": kkt,
            "pressure_relative_inf_norm": max(
                abs(s.pressure / PRESSURE_PA - 1.0) for s in states
            ),
            "reduced_hessian_min_eigenvalue": result.reduced_hessian_minimum,
            "direction_rank": count - compiled.rank,
        },
    )


def is_strict(result, check: dict, active) -> bool:
    """The strict-state criteria on an Engine result and its _certificate.

    The Engine checks reduced-Hessian stability before returning a successful state."""
    return (
        result.requested_tolerance_met
        and result.topology_event.name == "None_"
        and result.jacobian_rank == result.unknown_count
        and check["direction_rank"] == len(active)
        and check["balance_inf_norm"] <= 1e-9
        and check["charge_inf_norm"] <= 1e-9
        and check["absence_inf_norm"] <= 1e-14
        and check["reaction_affinity_inf_norm"] <= 1e-6
        and check["kkt_stationarity_inf_norm"] <= 1e-7
        and check["pressure_relative_inf_norm"] <= PRESSURE_RELATIVE_LIMIT
    )


def solve(state: State, ln_k: dict[str, float], guess=None) -> dict:
    """_solve_once without OH- first. If that fails, or the contact is above pH 7, where OH- is not negligible,
    the retained state carries water autoprotolysis (warm-started from the first state when there is one).
    """
    try:
        result = _solve_once(state, ln_k, guess)
    except RuntimeError:
        return _solve_once(state, ln_k, None, with_water=True)
    if (
        "RW" in result["active_reactions"]
        or result["ph"] is None
        or result["ph"] <= 7.0
    ):
        return result
    aqueous, organic = result["phase_amounts_mol"]
    start = [
        dict(aqueous, **{"hydroxide-anion": 10.0 ** (result["ph"] - 14.0)}),
        dict(organic),
    ]
    try:
        return _solve_once(state, ln_k, start, with_water=True)
    except RuntimeError:
        return _solve_once(state, ln_k, None, with_water=True)


def _solve_once(
    state: State,
    ln_k: dict[str, float],
    guess=None,
    with_water: bool = False,
    *,
    seeds=SEEDS,
) -> dict:
    """Strict Engine state or a RuntimeError; the first strict start is kept.

    guess: the phase amounts of a neighbouring strict state, tried first as the composition guess. Weakly
    buffered states near pH 5-9 with trace H+, OH- and chelate stall above the 1e-10 row tolerance from the
    reaction-extent starts; a neighbouring state's composition starts them on the right scale.
    """
    aqueous, organic = inventory(state)
    components, active = network({**aqueous, **organic, "diluent": 1.0}, with_water)
    mixture = model(components)
    offset = offsets(components, state.temperature_k)
    ln_k_engine = {}
    for name, nu in active:
        ln_k_engine[name] = ln_k_at(
            name, ln_k.get(name, 0.0), state.temperature_k
        ) + math.fsum(c * offset[s] for s, c in nu.items())
    diluent = (
        mixture.state(
            state.temperature_k,
            P=PRESSURE_PA,
            x=tuple(float(s == "diluent") for s in components),
            phase="liquid",
        ).molar_density
        * state.organic_to_aqueous
        * 1.0e-3
    )
    organic = {"diluent": diluent, **organic}
    amounts, potentials, check, problem = solve_declared(
        state,
        mixture,
        components,
        active,
        ln_k_engine,
        (aqueous, organic),
        guess,
        seeds=seeds,
    )
    outside = [
        mixture.outside_domains(
            tuple(phase[s] / sum(phase.values()) for s in components)
        )
        for phase in amounts
    ]
    if any(outside):
        raise RuntimeError(f"{state.identity}: outside parameter domains: {outside}")
    ph = -(potentials["hydrogen-cation"] - offset["hydrogen-cation"]) / math.log(10.0)
    return {
        "mixture": mixture,
        "problem": problem,
        "active_reactions": tuple(n for n, _ in active),
        "ph": ph,
        "phase_amounts_mol": amounts,
        **check,
    }


def solve_declared(
    state, mixture, components, active, ln_k_engine, unseeded, guess, *, seeds
):
    """Try the retained strict equilibrium starts for one declared stage."""
    epcsaft = import_module("epcsaft")
    equilibrium = import_module("epcsaft.equilibrium")

    failures = []
    feed = {s: unseeded[0].get(s, 0.0) + unseeded[1].get(s, 0.0) for s in components}
    for fraction in (("guess",) if guess else ()) + seeds:
        aq, org = (
            guess
            if fraction == "guess"
            else _seeded(unseeded, active, fraction, components)
        )
        phases = []
        for name, amounts, members in (
            ("aqueous", aq, AQUEOUS),
            ("organic", org, tuple(s for s in components if s not in AQUEOUS)),
        ):
            support = tuple(s for s in components if s in members)
            total = math.fsum(amounts.get(s, 0.0) for s in support)
            phases.append(
                equilibrium.Phase(
                    name,
                    kind="liquid",
                    support=support,
                    amount=equilibrium.Free(),
                    composition_guess=[
                        max(amounts.get(s, 0.0), 1e-30) / total for s in support
                    ],
                )
            )
        problem = equilibrium.Problem(
            T=state.temperature_k,
            P=PRESSURE_PA,
            feed=equilibrium.Amounts(feed),
            phases=phases,
            row_tolerance=1e-10,
            reactions=[
                equilibrium.Reaction(nu, equilibrium_constant=math.exp(ln_k_engine[n]))
                for n, nu in active
            ],
        )
        try:
            compiled = equilibrium.compile_problem(mixture, problem)
            result = equilibrium.solve_equilibrium(mixture, problem)
        except (
            Exception
        ) as error:  # noqa: BLE001 - a failed start is recorded and the next start tried
            failures.append(f"{fraction}: {type(error).__name__}: {error}")
            continue
        if not result.success:
            failures.append(f"{fraction}: {result.solver_status} {result.message}")
            continue
        try:
            amounts, potentials, check = _certificate(
                state,
                mixture,
                components,
                problem,
                compiled,
                result,
                active,
                ln_k_engine,
            )
        except epcsaft.ParameterError as error:
            if not str(error).startswith("non-electroneutral composition: charge sum "):
                raise
            failures.append(f"{fraction}: {type(error).__name__}: {error}")
            continue
        if not is_strict(result, check, active):
            failures.append(f"{fraction}: not strict {check}")
            continue
        return amounts, potentials, check, problem
    raise RuntimeError(
        f"{state.identity} (declared reactions): no strict start: {failures}"
    )


def acidity_at_ph(ph: float) -> float:
    """Net acidity H+ - OH- (mol/L) of an unbuffered solution at ``ph``, with the Harned-Robinson molal Kw."""
    h = 10.0**-ph
    return h - math.exp(ln_k_at("RW", 0.0, TEMPERATURE_K)) / h


def stage_state(
    identity: str,
    *,
    organic_to_aqueous: float,
    extractant: float,
    li: float,
    na: float,
    acidity: float,
    li_org: float = 0.0,
    na_org: float = 0.0,
    hbta: float | None = None,
    bta: float = 0.0,
) -> State:
    """One stage per litre of aqueous. ``extractant`` is TOPO, mol/L of organic; ``hbta`` is the organic's
    BTA-bearing extractant HA + LiA.T + NaA.T (``extractant`` when omitted); ``li_org`` and ``na_org`` are the
    entering LiA.T and NaA.T, mol/L of organic; ``bta`` is the entering aqueous BTA-, mol/L.
    """
    hbta = extractant if hbta is None else hbta
    if acidity > 0.0:
        return State(
            identity,
            TEMPERATURE_K,
            organic_to_aqueous,
            li,
            na,
            hbta,
            extractant,
            hydrogen=acidity,
            li_org=li_org,
            na_org=na_org,
            bta=bta,
        )
    base = (
        TRACE_H - acidity
    )  # NaOH; its Na is taken from the stream's Na so the Na row is unchanged
    return State(
        identity,
        TEMPERATURE_K,
        organic_to_aqueous,
        li,
        na - base,
        hbta,
        extractant,
        base=base,
        hydrogen=TRACE_H,
        li_org=li_org,
        na_org=na_org,
        bta=bta,
    )


def outlets(
    result: dict, organic_to_aqueous: float
) -> tuple[dict[str, float], dict[str, float]]:
    """Aqueous (Li, Na, acidity, BTA-; mol per L aqueous) and organic (LiA.T, NaA.T, HA + LiA.T + NaA.T; mol per L
    organic) leaving a stage."""
    aq, org = result["phase_amounts_mol"]
    v = organic_to_aqueous
    aqueous = {
        "li": aq["lithium-cation"],
        "na": aq["sodium-cation"],
        "acidity": aq.get("hydrogen-cation", 0.0) - aq.get("hydroxide-anion", 0.0),
        "bta": aq.get("bta-anion", 0.0),
    }
    li, na = org.get("lithium-carrier", 0.0) / v, org.get("sodium-carrier", 0.0) / v
    hbta = org.get("hbta", 0.0) / v + li + na
    return aqueous, {"li": li, "na": na, "hbta": hbta}


def build_cascade(parent, aqueous, recipe):
    """Initialize from fresh saponified organic and attach native countercurrent stages."""
    from pyomo.environ import Constraint

    from prommis.produced_water.extraction import stage

    equilibrium = import_module("epcsaft.equilibrium")
    ratio = recipe.organic_to_aqueous_ratio
    extractant = recipe.extractant_mol_l
    total_topo = ratio * extractant
    fresh = {
        "li": 0.0,
        "na": recipe.saponification_ratio * extractant,
        "hbta": extractant,
    }
    organic = [fresh] * recipe.stages
    guesses = [None] * recipe.stages
    for _ in range(1000):
        incoming, leaving, contacts = aqueous, [], []
        for k in range(recipe.stages):
            entering = organic[k + 1] if k + 1 < recipe.stages else fresh
            state = stage_state(
                f"stage {k + 1}",
                organic_to_aqueous=ratio,
                extractant=extractant,
                li=incoming["li"],
                na=incoming["na"],
                acidity=incoming["acidity"],
                bta=incoming["bta"],
                li_org=entering["li"],
                na_org=entering["na"],
                hbta=entering["hbta"],
            )
            contact = solve(state, LN_K, guess=guesses[k])
            guesses[k] = contact["phase_amounts_mol"]
            incoming, outgoing = outlets(contact, ratio)
            leaving.append(outgoing)
            contacts.append(contact)
        change = max(
            abs(a[s] - b[s]) for a, b in zip(organic, leaving, strict=True) for s in a
        )
        organic = leaving
        if change <= 1e-11:
            break
    else:
        raise RuntimeError(f"HBTA/TOPO stage sweep did not close: {change:g} mol/L")

    controls = tuple(
        s for s in SPECIES if s not in ("water", "chloride-anion", "topo")
    ) + ("topo_total_mol",)
    continuation = equilibrium.Continuation(
        initial_step=0.25, minimum_step=1.0 / 64, max_steps=64, max_retries_per_step=4
    )
    declarations, profiles = [], []
    for contact in contacts:
        mixture = contact["mixture"]
        ids = mixture.component_ids
        matrix = []
        for s in ids:
            row = {c: float(s == c) for c in controls}
            if s == "hydroxide-anion":
                row = dict.fromkeys(controls, 0.0)
            elif s == "chloride-anion":
                row = {c: CHARGE.get(c, 0.0) for c in controls}
            elif s in ("sodium-cation", "hbta", "sodium-carrier"):
                row["hydroxide-anion"] = 1.0 if s == "sodium-carrier" else -1.0
            elif s == "topo":
                row.update(
                    {
                        "lithium-carrier": -1.0,
                        "sodium-carrier": -1.0,
                        "hydroxide-anion": -1.0,
                        "topo_total_mol": 1.0,
                    }
                )
            matrix.append(tuple(row[c] for c in controls))
        declarations.append(
            stage.Chemistry(
                SPECIES,
                (AQUEOUS, ORGANIC),
                tuple(
                    tuple(MOIETIES[n].get(s, 0.0) for s in SPECIES)
                    for n in ("Li", "Na", "H", "BTA")
                ),
                tuple(CHARGE.get(s, 0.0) for s in SPECIES),
                controls,
                tuple(NOMINAL_WATER_MOL_L if s == "water" else 0.0 for s in ids),
                tuple(matrix),
                mixture,
                contact["problem"],
                None,
                (("topo_total_mol", total_topo),),
                continuation=continuation,
                identity_component="water",
                minimum_gap=0.001,
            )
        )
        aq, org = contact["phase_amounts_mol"]
        profiles.append({s: aq.get(s, 0.0) + org.get(s, 0.0) for s in SPECIES})

    boundary = stage_state(
        "boundary",
        organic_to_aqueous=ratio,
        extractant=extractant,
        li=aqueous["li"],
        na=aqueous["na"],
        acidity=aqueous["acidity"],
        na_org=fresh["na"],
    )
    aq, org = inventory(boundary)
    org["diluent"] = contacts[-1]["problem"].feed.values["diluent"]
    stage.build_stages(
        declarations, aq, org, recipe.stages, model=parent, profiles=profiles
    )

    def nonnegative_inventory(fs, k, species):
        declaration = declarations[k - 1]
        j = declaration.mixture.component_ids.index(species)
        return (
            declaration.feed_offset[j]
            + sum(
                a * parent.case.incoming(k, c)
                for a, c in zip(declaration.feed_matrix[j], controls, strict=True)
                if a
            )
            >= 0
        )

    parent.fs.affine_capacity = Constraint(
        parent.fs.stages, ("hbta", "topo"), rule=nonnegative_inventory
    )
    return contacts


def certify_cascade(parent, recipe, contacts):
    """Check the native solution against strict, independently solved stage states."""
    from pyomo.environ import value

    ratio = recipe.organic_to_aqueous_ratio
    errors = {}
    parent.hbta_stage_balance_mol_per_raw_l = {}
    for k, reference in zip(parent.fs.stages, contacts, strict=True):
        inlet = {s: value(parent.case.incoming(k, s)) for s in SPECIES if s != "topo"}
        state = stage_state(
            f"stage {k}",
            organic_to_aqueous=ratio,
            extractant=recipe.extractant_mol_l,
            li=inlet["lithium-cation"],
            na=inlet["sodium-cation"],
            acidity=inlet["hydrogen-cation"] - inlet["hydroxide-anion"],
            bta=inlet["bta-anion"],
            li_org=inlet["lithium-carrier"] / ratio,
            na_org=inlet["sodium-carrier"] / ratio,
            hbta=sum(inlet[s] for s in ("hbta", "lithium-carrier", "sodium-carrier"))
            / ratio,
        )
        result = solve(state, LN_K, guess=reference["phase_amounts_mol"])
        if result["active_reactions"] != reference["active_reactions"]:
            raise RuntimeError(f"Stage {k} equilibrium changed its active reactions")
        parent.hbta_stage_balance_mol_per_raw_l[k] = result["balance_inf_norm"] * value(
            parent.fs.washed_feed_l_per_raw_l
        )
        aq, org = result["phase_amounts_mol"]
        errors[k] = max(
            abs(value(parent.fs.stage[k].outlet[s]) - aq.get(s, 0) - org.get(s, 0))
            for s in SPECIES
        )
    if max(errors.values()) > 1e-9:
        raise RuntimeError(f"HBTA/TOPO stage discrepancies (mol/L): {errors}")
    return errors
