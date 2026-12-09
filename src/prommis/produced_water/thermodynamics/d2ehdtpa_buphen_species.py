#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""D2EHDTPA/BuPhen species, equilibrium state and aqueous parameter sources."""

import json
import math
from functools import lru_cache

from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process.waters import NOMINAL_WATER_MOL_L
from prommis.produced_water.thermodynamics.aqueous_chloride_packet import (
    SHARED_AQUEOUS_PACKET,
    shared_packet_directory,
)

ION = {
    "Li": ("lithium-cation", "Li+", 1),
    "Na": ("sodium-cation", "Na+", 1),
    "K": ("potassium-cation", "K+", 1),
    "Mg": ("magnesium-cation", "Mg+2", 2),
    "Ca": ("calcium-cation", "Ca+2", 2),
    "Sr": ("strontium-cation", "Sr+2", 2),
    "Cl": ("chloride-anion", "Cl-", -1),
}

T, P = 298.15, 101325.0
PACKETS = {
    "figiel-2025-chloride-activity-refit/2": (
        "9c70c7ae16775c6ebcba69f740a31ee4008ce1e9",
        "f8a914fb66df0893041e8a3a57c8d5e998ae06492c7246ad91310d3660a97e69",
        "conditional_figiel_packet",
        "d2ehdtpa-buphen-conditional-figiel-chloride-refit-2",
        "provisional packet (relaxed fit target; independent review pending); binary MgCl2/CaCl2 "
        "only, 298.15 K, 1 bar, 0.001-4.5 mol/kg; not qualified for mixed brines; 73/168 rows above 0.02 decade; "
        "Mg/Ca-water and Mg/Ca-chloride k_ij at bounds (not identified); no Sr2+ parameters (Sr lumped into Ca)",
    ),
}

FIGIEL_PACKET = next(iter(PACKETS))


def aqueous_feed(feed, *, water_mol_l=NOMINAL_WATER_MOL_L):
    """The existing stage aqueous inventory, independent of its equilibrium solve."""
    if not math.isfinite(water_mol_l) or water_mol_l <= 0:
        raise ValueError("Extraction water inventory must be finite and positive")
    aq = {"water": water_mol_l, **{ION[e][0]: n for e, n in feed.items() if n > 0}}
    aq[ION["Na"][0]] = feed.get("Na", 0)
    aq[ION["Cl"][0]] = math.fsum(ION[e][2] * n for e, n in feed.items())
    return aq


def lumped_feed(feed):
    """MS-2 Sr2+ counted as Ca2+ (equal moles and charge); the packet has no Sr2+ parameters."""
    feed = feed.copy()
    feed["Ca"] += feed.pop("Sr")
    return feed


def packet_directory(packet_id):
    if packet_id == SHARED_AQUEOUS_PACKET:
        return shared_packet_directory()
    return (REPO_ROOT / "d2ehdtpa_buphen/results") / PACKETS[packet_id][2] / "packet"


def resolve_packet(solvent, ion_basis, *, packet_id=None, retained_packet=None):
    """Apply the explicit, retained and standalone packet choices in that order."""
    if packet_id is not None and (
        ion_basis != "packet" or packet_id not in (*PACKETS, SHARED_AQUEOUS_PACKET)
    ):
        raise ValueError(f"Unsupported explicit packet {packet_id!r} for {solvent}")
    if ion_basis == "packet":
        return packet_id or retained_packet or FIGIEL_PACKET
    return None


@lru_cache(maxsize=None)
def packet_pressure_domain(packet_id):
    """Read pressure limits in Pa from the Figiel aqueous domain of the selected packet."""
    if packet_id is None:
        return None, None
    document = json.loads(
        (packet_directory(packet_id) / "parameters/parameters.json").read_text()
    )
    domain_id = "figiel-298-k-1-bar"
    domain = next(row for row in document["domains"] if row["domain_id"] == domain_id)
    pressure = (domain["pressure_min"], domain["pressure_max"])
    to_pascal = {"Pa": 1.0, "bar": 1e5}
    return domain_id, tuple(
        value["magnitude"] * to_pascal[value["unit"]] for value in pressure
    )
