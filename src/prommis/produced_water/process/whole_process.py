#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Connect a recovery liquor to shared cleanup, concentration and carbonation."""

import math
from dataclasses import replace

from pyomo.environ import is_fixed, units, value
from pyomo.network import Arc as Arc

from idaes.models.unit_models import Mixer as Mixer
from idaes.models.unit_models import Separator as Separator
from idaes.models.unit_models import Translator as Translator

from prommis.produced_water.process import cleanup_and_evaporation, plant_duties
from prommis.produced_water.process import strip_and_carbonation as downstream
from prommis.produced_water.process.liquor_properties import CATION_CHARGES
from prommis.produced_water.process.routes import (
    MARS_HILL_CAKE_REPLAY,
    CarbonationReference,
    DomainCheck,
    MaterialApplicabilityError,
    RouteApplicability,
    SideStream,
    validate_return,
)
from prommis.solvent_extraction.solvent_extraction import (
    SolventExtraction as SolventExtraction,
)

# The developer walkthrough supplies the strip and regeneration constructors here.


__all__ = [
    "Arc",
    "Mixer",
    "Separator",
    "SolventExtraction",
    "Translator",
    "connect_cleanup",
    "connect_liquor_to_carbonation",
    "qualify_liquor",
]


def qualify_liquor(liquor, assumptions, *, evidence=None):
    """Assess a single aqueous chloride liquor on its declared material basis."""
    evidence = evidence or {}
    species = liquor.species_mol_h
    optional = (*cleanup_and_evaporation.HARDNESS, "C", "K")
    supported = {"Li", "Na", "Cl", "H", *cleanup_and_evaporation.HARDNESS, "C"}
    missing = {"Li", "Na", "Cl", "H"} - species.keys()
    missing.update(
        e for e in optional if e not in species and e not in liquor.absent_species
    )
    unknown = tuple(sorted(set(evidence.get("unquantified", ())) | missing))
    reasons = []
    checks = []
    positive = {
        "water": (liquor.water_mol_h, "mol/h"),
        "volume": (liquor.volume_m3_h, "m3/h"),
        "temperature": (liquor.temperature_k, "K"),
        "pressure": (liquor.pressure_pa, "Pa"),
        "raw_flow": (liquor.raw_l_h, "L/h"),
        "lithium_target": (assumptions.get("concentrate_li_mol_kg"), "mol/kg water"),
    }
    for name, (amount, unit) in positive.items():
        v = value(amount, exception=False)
        checks.append(DomainCheck(name, v, 0, None, unit, "strictly positive"))
        if v is None or not math.isfinite(v) or v <= 0:
            reasons.append(f"invalid_{name}")
    amounts = {e: value(n, exception=False) for e, n in species.items()}
    if any(n is None or not math.isfinite(n) or n < 0 for n in amounts.values()):
        reasons.append("invalid_species_flow")
    if not missing and not reasons:
        if amounts["Li"] <= 0:
            reasons.append("nonpositive_liquid_lithium")
        equivalents = amounts["Cl"] - sum(
            charge * amounts.get(e, 0) for e, charge in CATION_CHARGES.items()
        )
        raw = value(liquor.raw_l_h)
        if not math.isclose(
            equivalents / raw, amounts["H"] / raw, rel_tol=1e-8, abs_tol=1e-12
        ):
            reasons.append("free_H_disagrees_with_chloride_minus_metal_equivalents")
    unsupported = tuple(
        sorted(
            e
            for e in species.keys() - (supported - {"C"})
            if not is_fixed(species[e]) or amounts[e] != 0
        )
    )
    if unsupported:
        reasons.append("unsupported_species_without_fixed_zero")
    if any(amounts.get(e, 0) != 0 for e in set(species) & set(liquor.absent_species)):
        reasons.append("declared_absent_species_has_flow")
    if evidence.get("phase", "aqueous") != "aqueous":
        reasons.append("requires_single_aqueous_liquor")
    if unknown:
        reasons.append("unquantified_liquor_inventory")
    disposition = (
        "outside_domain"
        if any(r != "unquantified_liquor_inventory" for r in reasons)
        else (
            "data_limited"
            if unknown or not liquor.species_basis
            else "exploratory" if evidence.get("nominal_replay") else "inside_domain"
        )
    )
    return RouteApplicability(
        "carbonation",
        evidence.get("feed", "supplied liquor"),
        disposition,
        tuple(reasons),
        tuple(evidence.get("limitations", ())),
        tuple(checks),
        unknown,
        {},
        None,
        None,
        {
            "species_basis": liquor.species_basis,
            "volume_basis": evidence.get("volume_basis", "supplied solution volume"),
            "water_basis": evidence.get("water_basis", "supplied solvent water"),
            "species_mol_h": amounts,
            "declared_absent": liquor.absent_species,
            "unsupported_species": unsupported,
        },
    )


def connect_liquor_to_carbonation(
    fs,
    liquor,
    assumptions,
    *,
    cake_moisture=0.105,
    mother_return=None,
    mother_return_fraction=0.0,
    qualification_evidence=None,
    reference_case=None,
):
    """Connect qualified hourly liquor to cleanup and the shared carbonate separator."""
    assessment = qualify_liquor(liquor, assumptions, evidence=qualification_evidence)
    if assessment.disposition not in ("inside_domain", "exploratory"):
        raise MaterialApplicabilityError(assessment)
    validate_return(mother_return, mother_return_fraction)
    if not 0 <= cake_moisture < 1:
        raise ValueError("Crude cake moisture must lie in [0, 1)")
    recycle = assumptions["mother_recycle"]
    if not 0 <= recycle < 1:
        raise ValueError("Internal mother recycle requires an external discharge")
    if reference_case is not None and reference_case.name != MARS_HILL_CAKE_REPLAY:
        raise ValueError(f"Unknown carbonation reference {reference_case.name!r}")
    retained = None if reference_case is None else reference_case.start
    fs.model().carbonation_applicability = assessment
    cleanup_and_evaporation.connect_hourly_liquor(fs, liquor, assumptions)
    plant_duties.check_mvr_rating(fs, assumptions, liquor.raw_l_h, assessment)
    downstream.connect(fs, assumptions, retained)
    concentrate = fs.concentration.concentrate_state[0].flow_mol_comp
    for e, n in fs.carbonation.mixer.concentrate_state[0].flow_mol_comp.items():
        n.set_value(value(concentrate[e]))
    downstream.initialize(fs, retained, recycle)
    return downstream.partition_cake(
        fs, liquor, cake_moisture, reference_case, mother_return, mother_return_fraction
    )


def connect_cleanup(fs, recovery, assumptions):
    """Compose the recovery route's liquor with shared carbonation."""
    initial = recovery.carbonation_start
    reference = (
        CarbonationReference(MARS_HILL_CAKE_REPLAY, initial)
        if initial is not None
        else None
    )
    liquor = recovery.liquor
    if "K" not in liquor.species_mol_h and "K" not in liquor.absent_species:
        liquor = replace(liquor, absent_species=(*liquor.absent_species, "K"))
    cake = connect_liquor_to_carbonation(
        fs,
        liquor,
        assumptions,
        reference_case=reference,
        qualification_evidence={
            "feed": recovery.applicability.feed,
            "nominal_replay": reference is not None,
            "limitations": recovery.applicability.limitations,
            # Recovery routes hand over the inventory supported by their receiver mapping.
            "unquantified": (),
        },
    )
    if recovery.connect_return is not None:
        purge = fs.carbonation.net_mother_mol_h
        recovery.connect_return(
            {e: value(n) / liquor.raw_l_h for e, n in purge.items()}
        )
    loop = fs.component("mother_liquor_return")
    if loop is not None:
        downstream.split(fs)
        ledger = fs.model().carbonation_discharge
        for name, state in (
            ("returned", loop.splitter.returned_state),
            ("purged", loop.splitter.waste_state),
        ):
            ledger[name] = SideStream(
                "aqueous",
                {e: n * liquor.raw_l_h for e, n in state[0].flow_mol_comp.items()},
                units.mol / units.hr,
            )
    return cake
