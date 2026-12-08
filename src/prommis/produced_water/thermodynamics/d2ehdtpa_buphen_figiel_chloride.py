#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Assemble the retained chloride packets with the D2EHDTPA/BuPhen organic parameters."""

import hashlib
import json
from copy import deepcopy
from functools import lru_cache

from prommis.produced_water.thermodynamics import d2ehdtpa_buphen_reactions as rc

# Preserve the projection helper at its original import location.
# pylint: disable-next=unused-import
from prommis.produced_water.thermodynamics.d2ehdtpa_buphen_species import (
    FIGIEL_PACKET,
    PACKETS,
    SHARED_AQUEOUS_PACKET,
    lumped_feed,
    packet_directory,
)

D2_AQUEOUS = ("water", *(rc.ION[e][0] for e in ("Li", "Na", "K", "Mg", "Ca", "Cl")))


def fingerprint(root):
    """Engine data/tools/validate_packets.py packet fingerprint."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix().encode()
        digest.update(
            len(relative).to_bytes(8, "big")
            + relative
            + path.stat().st_size.to_bytes(8, "big")
            + path.read_bytes()
        )
    return digest.hexdigest()


def packet_payload(packet_id=None):
    return _packet_payload(FIGIEL_PACKET if packet_id is None else packet_id)


@lru_cache(maxsize=None)
def _packet_payload(packet_id):
    if packet_id == SHARED_AQUEOUS_PACKET:
        return assemble_packet(
            packet_directory(packet_id), None, "lithium-d2ehdtpa-buphen-option-1"
        )
    _, expected, _, document_id, _ = PACKETS[packet_id]
    return assemble_packet(packet_directory(packet_id), expected, document_id)


def assemble_packet(path, expected_fingerprint, document_id):
    """Project the aqueous packet onto D2 species and retain the organic parameters."""
    if expected_fingerprint is not None and fingerprint(path) != expected_fingerprint:
        raise RuntimeError("Packet copy differs from the Engine lock fingerprint")
    packet = json.loads((path / "parameters/parameters.json").read_text())
    held = rc.payload()
    aqueous = set(D2_AQUEOUS)
    held_aqueous = {"water", *(name for name, _, _ in rc.ION.values())}
    document = deepcopy(packet)
    document["components"] = [
        c for c in packet["components"] if c["component_id"] in aqueous
    ]
    document["components"] += [
        deepcopy(c) for c in held["components"] if c["component_id"] not in held_aqueous
    ]
    prior = {c["component_id"]: c for c in rc.organic_priors()["components"]}
    for record in document["components"][
        len(aqueous) :
    ]:  # Born needs the solvation factor that Held omitted.
        name = record["component_id"]
        factor = deepcopy(
            next(
                c
                for c in prior["diluent" if name == "diluent" else "hbta"][
                    "coefficients"
                ]
                if c["family"] == "solvation_factor"
            )
        )
        factor["identity"] = f"component/{name}/solvation_factor"
        record["coefficients"].append(factor)
    names = {c["component_id"] for c in document["components"]}
    document["pairs"] = [
        p
        for p in packet["pairs"]
        if {p["component_id_a"], p["component_id_b"]} <= aqueous
    ]
    document["pairs"] += [
        deepcopy(p)
        for p in held["pairs"]
        if {p["component_id_a"], p["component_id_b"]} <= names
        and not {p["component_id_a"], p["component_id_b"]} <= held_aqueous
    ]
    document["correlations"] = [
        c for c in packet["correlations"] if c["component_id"] in aqueous
    ]
    if "cation_mixing" in document:
        document["cation_mixing"] = [
            r
            for r in packet["cation_mixing"]
            if {r["solvent"], r["anion"], *r["cations"]} <= aqueous
        ]
    document["topology"]["sites"] = [
        s for s in packet["topology"]["sites"] if s["component_id"] in aqueous
    ]
    document["topology"]["edges"] = [
        e
        for e in packet["topology"]["edges"]
        if {e["endpoint_a"]["component_id"], e["endpoint_b"]["component_id"]} <= aqueous
    ]
    used = json.dumps(document["components"] + document["pairs"])
    for key, field in (("sources", "source_id"), ("domains", "domain_id")):
        present = {r[field] for r in document[key]}
        document[key] += [
            r for r in held[key] if r[field] not in present and f'"{r[field]}"' in used
        ]
    document["document_id"] = document_id
    return document


def packet_label(packet_id):
    if packet_id == SHARED_AQUEOUS_PACKET:
        return f"CONDITIONAL on {packet_id}: fixed D aqueous subset; Sr lumped into Ca"
    return f"CONDITIONAL on {packet_id}: {PACKETS[packet_id][4]}"
