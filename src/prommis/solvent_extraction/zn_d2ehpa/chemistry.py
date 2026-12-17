#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Fixed-temperature zinc sulfate extraction by D2EHPA in isododecane."""

import json
from dataclasses import replace
from functools import partial
from hashlib import sha256
from importlib.resources import files
from math import exp, isfinite, log
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from prommis.solvent_extraction.epcsaft import Chemistry

PACKET_SHA256 = "d3a6f237d2e195b7bb1aa13293db096bff30d810a840546611af3e08b3a4e8d8"


def _engine():
    try:
        import epcsaft
        from epcsaft import equilibrium
    except ModuleNotFoundError as exc:
        if exc.name != "epcsaft":
            raise
        raise ModuleNotFoundError(
            "Zinc extraction requires epcsaft. Install it with pip install epcsaft.",
            name=exc.name,
        ) from exc
    return epcsaft, equilibrium


def _read(path=None, verify_checksum=True):
    resource = (
        files(__package__) / "data" / "packet.json" if path is None else Path(path)
    )
    raw = resource.read_bytes()
    if verify_checksum and sha256(raw).hexdigest() != PACKET_SHA256:
        raise ValueError("Zinc packet checksum mismatch")
    return json.loads(raw)


def load_packet(path=None, *, verify_checksum=True):
    """Read the v1 release. Disabling byte verification permits reformatting only."""
    packet = _read(path, verify_checksum)
    validate_packet(packet)
    return packet


def validate_packet(packet):
    """Check both active reaction spaces and the complete frozen declaration."""
    frozen = _read()
    try:
        states = packet["standard_states"]
        encoded = json.dumps(
            packet["parameters"], sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if sha256(encoded.encode()).hexdigest() != packet["parameters_sha256"]:
            raise ValueError("Molecular parameters checksum mismatch")
        if (
            packet["molecular_packet_sha256"] != states["molecular_packet_sha256"]
            or states != frozen["standard_states"]
        ):
            raise ValueError("Molecular packet and standard-state fit mismatch")
        for name, size in (("sodium_free", 6), ("sodium_bearing", 7)):
            support = packet["supports"][name]
            ids = support["species"]
            phases = support["phases"]
            if phases["aqueous"] + phases["organic"] != ids or len(set(ids)) != len(
                ids
            ):
                raise ValueError("Incomplete or overlapping phase supports")
            basis = packet["conservation"][name]
            b, n = np.array(basis["B"]), np.array(basis["N"])
            nu = np.array(
                [
                    [packet["reactions"][r].get(i, 0) for r in support["reactions"]]
                    for i in ids
                ]
            )
            if np.linalg.matrix_rank(b) != size or any(
                np.linalg.matrix_rank(m) != size - 2
                or np.linalg.norm(b @ m, np.inf) > 1e-12
                for m in (n, nu)
            ):
                raise ValueError("Invalid conservation or reaction basis")
        # This consumer accepts one release, including its units, species,
        # fit, support ordering, operating limits and replay recipes.
        if packet != frozen:
            raise ValueError("Declaration differs from the released zinc packet")
    except (KeyError, TypeError, AttributeError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid zinc packet schema") from exc


def _validated(packet):
    if packet is None:
        return load_packet()
    validate_packet(packet)
    return packet


def packet_metadata(packet=None):
    """Return qualification evidence and fresh-feed recipes on a one-hour basis."""
    doc = _validated(packet)
    qualification = doc["qualification"]
    return dict(
        packet_id=doc["packet_id"],
        revision=doc["revision"],
        release_disposition=qualification["release_disposition"],
        limitations=(
            "Numerical demonstration only. No predictive advantage over finite-inventory "
            "ideal mass action on locked acidity and Na2SO4 transfer tests. "
            "Not qualified for process design."
        ),
        qualification=qualification,
        operating_domain=doc["operating_domain"],
        reference_cases={
            case["source_row"]: {
                **{k.replace("_0_M", "_M"): v for k, v in case["feed_M"].items()},
                **{
                    phase + "_flow_l_h": v
                    for phase, v in case["initial_volume_L"].items()
                },
            }
            for case in qualification["replay_fixtures"]
        },
    )


def _problem(doc, name, feed, groups, guess=None):
    engine, eq = _engine()
    ids = list(feed)
    mixture = engine.Mixture(
        engine.Parameters.from_mapping(doc["parameters"], components=ids)
    )
    st = doc["standard_states"]
    reactions = {
        r: doc["reactions"][r]
        for r in doc["supports"][name]["reactions"]
        if doc["reactions"][r].keys() <= feed.keys()
    }
    if guess is None:
        # Start inside the feasible inventory by advancing each association
        # halfway to its limiting reagent. B is written as dissociation.
        guess = feed.copy()
        for r in ("D", "X", "B", "Z", "N"):
            if r not in reactions:
                continue
            sign = -1 if r == "B" else 1
            extent = (
                sign
                * 0.5
                * min(
                    -guess[i] / (sign * v)
                    for i, v in reactions[r].items()
                    if sign * v < 0
                )
            )
            for i, v in reactions[r].items():
                guess[i] += v * extent
    phases = []
    for phase, members in groups.items():
        total = sum(guess[i] for i in members)
        phases.append(
            eq.Phase(
                phase,
                kind=doc["equilibrium"]["kind"],
                amount=eq.Free(),
                support=members,
                composition_guess=[guess[i] / total for i in members],
            )
        )
    problem = eq.Problem(
        T=st["T_K"],
        P=st["P_Pa"],
        phases=phases,
        feed=eq.Amounts(feed),
        reactions=[
            eq.Reaction(row, name=r, equilibrium_constant=exp(st["ln_K_EOS"][name][r]))
            for r, row in reactions.items()
        ],
    )
    return mixture, problem


def _amounts(doc, name, controls):
    values = (
        np.array(doc["feed_offset"][name])
        + np.array(doc["feed_matrix"][name]) @ controls
    )
    return dict(zip(doc["supports"][name]["species"], values.tolist(), strict=True))


def build_chemistry(support="sodium_free", *, packet=None):
    """Declare the active liquid supports and a charge-neutral stage feed map."""
    doc = _validated(packet)
    if support not in doc["supports"]:
        raise ValueError("Unsupported zinc chemistry support")
    _, eq = _engine()
    spec = doc["supports"][support]
    ids = tuple(spec["species"])
    case = next(
        c
        for c in doc["qualification"]["replay_fixtures"]
        if c["support"] == support and c["source_row"] != 1
    )
    feed = _amounts(doc, support, case["controls_mol"])
    mixture, problem = _problem(
        doc, support, feed, spec["phases"], case["initial_guess_mol"]
    )
    # Internal streams can contain associated salts and loaded extractant.
    # Eliminate free sulfate by electroneutrality for all ASL perturbations.
    controls = tuple(i for i in ids if i != "so4")
    charges = doc["charges"]
    matrix = tuple(
        tuple(
            -charges[j] / charges[i] if i == "so4" else float(i == j) for j in controls
        )
        for i in ids
    )
    settings = doc["equilibrium"]
    states = doc["standard_states"]
    return Chemistry(
        ids,
        tuple(tuple(spec["phases"][p]) for p in settings["phases"]),
        tuple(map(tuple, doc["conservation"][support]["B"])),
        tuple(charges[i] for i in ids),
        controls,
        tuple(doc["feed_offset"][support]),
        matrix,
        mixture,
        problem,
        partial(certify_contact, packet=doc),
        continuation=eq.Continuation(**settings["continuation"]),
        identity_component=settings["identity_component"],
        minimum_gap=settings["minimum_gap"],
        packet_id=doc["molecular_packet_sha256"],
        fit_packet_id=states["molecular_packet_sha256"],
        fit_id=states["fit_json_sha256"],
        reaction_coordinates=("X",),
    )


def _solve(mixture, problem):
    _, eq = _engine()
    result = eq.solve_equilibrium(mixture, problem)
    if not result.success:
        raise ArithmeticError((result.message, result.classified_residuals))
    return result


def _carrier(doc, name, phase, feed):
    """Determine solvent inventory for one litre of separately equilibrated feed."""
    engine, _ = _engine()
    solvent = "water" if phase == "aqueous" else "i"
    st = doc["standard_states"]
    pure = engine.Pure(
        engine.Parameters.from_mapping(doc["parameters"], components=[solvent])
    )
    density = pure.state(st["T_K"], P=st["P_Pa"], phase="liquid").molar_density / 1000
    if not feed["h"]:
        feed = {i: v for i, v in feed.items() if i not in ("h", "hso4")}
    ids = [i for i in doc["supports"][name]["phases"][phase] if i in feed and i != "x"]

    def residual(amount):
        values = {i: feed[i] for i in ids}
        values[solvent] += amount
        result = _solve(*_problem(doc, name, values, {phase: ids}))
        return 1000 * result.amounts[0] / result.molar_densities[0] - 1

    return brentq(residual, 0.5 * density, 1.5 * density)


def feed_inventory(
    znso4_M,
    h2so4_M,
    d2ehpa_M,
    na2so4_M=0.0,
    aqueous_flow_l_h=1.0,
    organic_flow_l_h=1.0,
    *,
    packet=None,
):
    """Map analytical concentrations to fresh aqueous and organic flows in mol/h."""
    doc = _validated(packet)
    recipe = dict(
        znso4_0_M=znso4_M, h2so4_0_M=h2so4_M, d2ehpa_0_M=d2ehpa_M, na2so4_0_M=na2so4_M
    )
    for key, (low, high) in doc["operating_domain"]["feed_envelope_M"].items():
        if not low <= recipe[key] <= high:
            raise ValueError(f"{key} outside the released envelope")
    if any(not isfinite(q) or q <= 0 for q in (aqueous_flow_l_h, organic_flow_l_h)):
        raise ValueError("Phase flows must be positive and finite")
    reference = next(
        c["feed_M"]
        for c in doc["qualification"]["replay_fixtures"]
        if c["source_row"] == 41
    )
    if na2so4_M and any(
        recipe[k] != v for k, v in reference.items() if k != "na2so4_0_M"
    ):
        raise ValueError("Salt challenges require the row 41 recipe")
    name = "sodium_bearing" if na2so4_M else "sodium_free"
    controls = dict(Z=znso4_M, acid=h2so4_M, N=2 * na2so4_M, L=d2ehpa_M, W_T=0, I_T=0)
    feed = _amounts(doc, name, [controls[k] for k in doc["controls"][name]])
    for phase, solvent in (("aqueous", "water"), ("organic", "i")):
        feed[solvent] += _carrier(doc, name, phase, feed)
    groups = doc["supports"][name]["phases"]
    return (
        {i: feed[i] * aqueous_flow_l_h for i in groups["aqueous"]},
        {i: feed[i] * organic_flow_l_h for i in groups["organic"]},
    )


def _support(feed):
    return (
        "sodium_bearing"
        if feed.get("na", 0) + feed.get("naso4", 0) > 0
        else "sodium_free"
    )


def solve_contact(aqueous_feed, organic_feed, *, packet=None):
    """Solve one direct contact from entering species flows and certify the result."""
    doc = _validated(packet)
    _, eq = _engine()
    chemistry = build_chemistry(_support(aqueous_feed), packet=doc)
    if any(
        set(stream) != set(group)
        for stream, group in zip(
            (aqueous_feed, organic_feed), chemistry.supports, strict=True
        )
    ):
        raise ValueError("Feeds do not match active phase supports")
    feed = {**aqueous_feed, **organic_feed}
    if any(not isfinite(v) or v < 0 for v in feed.values()):
        raise ValueError("Invalid feed amounts")
    anchor = np.array([feed[i] for i in chemistry.control_species])
    neutral = np.array(chemistry.feed_offset) + np.array(chemistry.feed_matrix) @ anchor
    if np.any(neutral < 0) or not np.allclose(
        neutral, [feed[i] for i in chemistry.species], rtol=1e-12, atol=0
    ):
        raise ValueError("Feed must be charge neutral")
    problem = replace(chemistry.problem, feed=eq.Amounts(feed))
    result = _solve(chemistry.mixture, problem)
    fractions = np.array(result.mole_fractions).reshape(2, -1)
    amounts = dict(zip(chemistry.species, fractions.T @ result.amounts, strict=True))
    return chemistry.certify(feed, amounts)


def certify_contact(feed, amounts, *, packet=None):
    """Recompute liquid states, affinities and balances from combined mol/h maps.

    D_Zn is the nominal equal-volume amount ratio, D_eos uses outlet volumes,
    and E_Zn is the fraction of total entering zinc in the organic outlet.
    Densities are kg/m³, volumes L/h and closure residuals mol/h (Q in eq/h).
    """
    doc = _validated(packet)
    engine, _ = _engine()
    name = _support(feed)
    spec = doc["supports"][name]
    ids = spec["species"]
    if (
        set(feed) != set(ids)
        or set(amounts) != set(ids)
        or any(not isfinite(v) or v <= 0 for v in amounts.values())
    ):
        raise ValueError("Invalid contact inventories")
    mixture = engine.Mixture(
        engine.Parameters.from_mapping(doc["parameters"], components=ids)
    )
    st = doc["standard_states"]
    volumes, density, activities = {}, {}, {}
    for phase, group in spec["phases"].items():
        total = sum(amounts[i] for i in group)
        x = [amounts[i] / total if i in group else 0 for i in ids]
        state = mixture.state(st["T_K"], P=st["P_Pa"], x=x, phase="liquid")
        if state.pressure_density_derivative <= 0 or (
            phase == "aqueous"
            and x[ids.index("water")] < doc["equilibrium"]["minimum_gap"]
        ):
            raise ArithmeticError("Unstable liquid or lost aqueous phase identity")
        volumes[phase] = 1000 * total / state.molar_density
        density[phase] = state.molar_density * sum(
            xi * doc["molar_mass_kg_mol"][i] for i, xi in zip(ids, x, strict=True)
        )
        for i in group:
            j = ids.index(i)
            activities[i] = (
                log(x[j] * state.molar_density)
                + state.residual_chemical_potential_over_rt[j]
                - st["offsets"][name][i]
            )
    affinity = {
        r: sum(v * activities[i] for i, v in doc["reactions"][r].items())
        - st["ln_K"][r]
        for r in spec["reactions"]
    }
    basis = doc["conservation"][name]
    b = np.array(basis["B"])
    initial = np.array([feed[i] for i in ids])
    delta = np.array([amounts[i] for i in ids]) - initial
    closure = dict(zip(basis["rows"], b @ delta, strict=True))
    scales = dict(zip(basis["rows"], abs(b) @ initial, strict=True))
    d = amounts["x"] / (amounts["zn"] + amounts["znso4"])
    return dict(
        amounts=amounts,
        net_transfer=amounts["x"] - feed["x"],
        D_Zn=d,
        D_eos=d * volumes["aqueous"] / volumes["organic"],
        E_Zn=amounts["x"] / scales["Z"],
        pH=(activities["water"] - activities["h"]) / log(10),
        density=density,
        volume_L=volumes,
        affinity=affinity,
        closure=closure,
        relative_closure={key: v / scales[key] for key, v in closure.items()},
    )
