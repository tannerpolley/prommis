#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""records and feed quantities only; no equilibrium or process model is built."""

import math
from collections.abc import Callable
from dataclasses import dataclass

from prommis.produced_water.process import waters as brines

SHARED = "analyses.shared.hbta_topo_configured_reactive_lle.scripts"
D2 = "analyses.prototypes.d2ehdtpa_buphen_ms2_prototype.scripts"
CASES = ("base", "optimistic")


@dataclass
class Case:
    """Model inputs, decision variables, and attained state for one extraction case."""

    solvent: str | None = None
    name: str | None = None
    physical_feed: dict | None = None
    design: dict | None = None
    design_range: dict | None = None
    feeds: tuple[dict, dict] | None = None
    chemistry: object = None
    chemistries: tuple = ()
    incoming: Callable | None = None
    maximum_stages: int = 5
    packet_id: str | None = None
    conserved_names: tuple = ()
    omitted_moieties: tuple = ()
    returns_aqueous: bool = False
    process_assumptions: dict | None = None
    decisions: dict | None = None
    objective: dict | None = None
    plant_inputs: dict | None = None
    solution: dict | None = None
    solved_values: dict | None = None


D2_PROCESS = {
    "design": {
        "optimized": False,
        "stages": (5,),
        "scopes": {"extraction_only": ("base",), "full_process": CASES},
        # /#214 retained design starts every solve; O/A 1.25 at Mars Hill.
        "fixed": {"B": 1.0, "S": 1.2, "O_A": 1.0, "Sr_decade": 0.0},
        "site_fixed": {"MarsHill": {"O_A": 1.25}},
        # design range, released by BuPhen M, site ratio per feed Li, O/A; organic sites M.
        "bounds": {"B": (0.25, 1.0), "S": (0.9, 1.5), "O_A": (0.5, 2.0)},
        "sites_mol_l": (0.020, 0.060),
        "li_target": 0.95,
        "sodium_limit": None,
    },
}
SOLVENTS = {
    "D2EHDTPA-Held": {
        "owner": "lithium_extraction.prototypes.produced_water_sx_prototype.d2ehdtpa_buphen",
        "feed_owner": f"{D2}.reaction_coordinates:aqueous_feed",
        "chemistry_owner": f"{D2}.reaction_coordinates",
        "conservation_owner": f"{D2}.reaction_coordinates:MOIETIES",
        "certificate_owner": f"{SHARED}.mechanism_candidates:is_strict",
        "domain_owner": f"{D2}.reaction_coordinates:payload",
        "labels": [
            "Held mixed-Mg discrepancy remains unresolved",
            "Na and formulation transfer not supported (F2)",
        ],
        "name": "D2EHDTPA/BuPhen, Held ion parameters",
        "cell_id": {
            "extraction_only": "D2Held_{site}",
            "full_process": "D2Held_{site}_full_process_{case}",
        },
        "ion_basis": "held_explicit_sr",
        "strip_lumped": {},
        **D2_PROCESS,  # under d2ehdtpa_buphen.ANALYSIS
    },
    "D2EHDTPA-Figiel": {
        "owner": f"{D2}.conditional_figiel_packet",
        "feed_owner": f"{D2}.conditional_figiel_packet:lumped_feed",
        "chemistry_owner": f"{D2}.conditional_figiel_packet",
        "conservation_owner": f"{D2}.reaction_coordinates:MOIETIES (Sr lumped into Ca)",
        "certificate_owner": f"{SHARED}.mechanism_candidates:is_strict",
        "domain_owner": f"{D2}.conditional_figiel_packet:packet_payload",
        "labels": [
            "provisional conditional basis (#197)",
            "binary salts only; Sr counted as Ca",
            "Na and formulation transfer not supported (F2)",
        ],
        "name": "D2EHDTPA/BuPhen, Figiel ion parameters",
        "cell_id": {
            "extraction_only": "D2Figiel_{site}",
            "full_process": "D2Figiel_{site}_full_process_{case}",
        },
        "ion_basis": "packet",
        "strip_lumped": {
            "strip_Sr_mol_L_feed": 0.0
        },  # Figiel's ion basis lumps Sr into Ca
        **D2_PROCESS,
    },
}

SCOPES = ("extraction_only", "full_process")


# Species names are transport labels, not a new reaction or element-conservation model.
SPECIES_LABELS = {
    "water": "water",
    "lithium-cation": "Li",
    "sodium-cation": "Na",
    "hydrogen-cation": "H",
    "hydroxide-anion": "OH",
    "bta-anion": "BTA",
    "chloride-anion": "Cl",
    "potassium-cation": "K",
    "magnesium-cation": "Mg",
    "calcium-cation": "Ca",
    "strontium-cation": "Sr",
}


def extraction_feed(
    brine,
    solvent,
    scope="extraction_only",
    *,
    process_pH=brines.PROCESS_PH,
    synthetic_softened=False,
):
    """Physical and model feed inventories per litre of raw brine."""
    record = SOLVENTS[solvent]
    if scope not in SCOPES:
        raise ValueError(f"Unknown extraction scope {scope!r}")
    if not math.isfinite(process_pH):
        raise ValueError("process pH must be finite")
    if brine["water_kg"] is None and not synthetic_softened:
        return {
            "unavailable": "physical water inventory unavailable: SG or TDS not reported"
        }
    if synthetic_softened:
        physical = {e: brine["mol"][e] for e in ("Li", "Na", "K")}
        physical.update(water=55.508, H=10**-process_pH)
        physical["Cl"] = sum(physical[e] for e in ("Li", "Na", "K", "H"))
    else:
        physical = dict(
            brine["mol"], water=brine["water_kg"] / brines.WATER_MOLAR_MASS_KG
        )
    if any(not math.isfinite(n) or n < 0 for n in physical.values()):
        raise ValueError("physical feed must be finite and nonnegative")
    removed = {}
    from prommis.produced_water.thermodynamics import d2ehdtpa_buphen_reactions as rc

    cations = {e: physical.get(e, 0.0) for e in rc.ION if e != "Cl"}
    if synthetic_softened:
        cations["K"] = 0.0  # unchanged KCl remains in physical accounting.
    if record["ion_basis"] == "packet":
        from prommis.produced_water.thermodynamics.d2ehdtpa_buphen_figiel_chloride import (
            lumped_feed,
        )

        cations = lumped_feed(cations)
    aqueous = rc.aqueous_feed(cations)
    model = {SPECIES_LABELS[e]: n for e, n in aqueous.items()}
    if synthetic_softened:
        removed = {e: brine["mol"].get(e, 0) for e in ("Mg", "Ca", "Sr", "Ba")}
        removed["Cl"] = 2 * sum(removed.values())
    conditioning = (
        {"H": physical["H"], "Cl": physical["H"]} if synthetic_softened else {}
    )
    adjustment = {
        e: model.get(e, 0.0) - physical.get(e, 0.0)
        for e in physical.keys() | model.keys()
    }
    labels = brine["labels"] + record["labels"]
    quantities = (
        ("projected Li", model["Li"], "mol/L aqueous"),
        ("projected Na", model["Na"], "mol/L aqueous"),
        ("process pH", process_pH, "dimensionless"),
    )
    for quantity, value, unit in quantities:
        labels.append(
            f"{quantity} = {value:.17g} {unit}: physical calibration coverage unverified for arbitrary brine; "
            f'owner {record["chemistry_owner"]}'
        )
    labels.append(
        f"process pH = {process_pH:.17g} dimensionless: H/pH not represented by "
        f'existing feed chemistry; owner {record["feed_owner"]}'
    )
    labels.append(
        "changed model input: raw-brine source/mass basis; physical feed and model feed are tracked separately"
    )
    return {
        "basis": "mol per raw litre",
        "physical_feed": physical,
        "model_feed": model,
        "model_composition_adjustment": adjustment,
        "removed_at_no_cost": removed,
        "assumed_conditioning_input_mol_per_raw_l": conditioning,
        "synthetic_softened": synthetic_softened,
        "dropped_components": (
            ["Br", "SO4", "B", "H2S", "Fe", "Mn", "Zn", "NPOC"]
            if synthetic_softened
            else []
        ),
        "water_mass_basis": (
            "55.508 mol water per nominal litre (#216)"
            if synthetic_softened
            else "Reaktoro pitzer.dat H2O molar mass 0.018016 kg/mol"
        ),
        "process_pH": process_pH,
        "pH_basis": "process assumption; H/pH is not represented by the existing D2EHDTPA feed owner",
        "labels": labels,
    }
