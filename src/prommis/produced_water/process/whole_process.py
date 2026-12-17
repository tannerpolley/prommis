#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Connect a recovery liquor to shared cleanup, concentration and carbonation."""

import math

from pyomo.environ import is_fixed, units, value
from pyomo.network import Arc as Arc

from idaes.models.unit_models import Mixer as Mixer
from idaes.models.unit_models import Separator as Separator
from idaes.models.unit_models import Translator as Translator

from prommis.produced_water.process import cleanup_and_evaporation, plant_duties
from prommis.produced_water.process import strip_and_carbonation as downstream
from prommis.produced_water.process.liquor_properties import excess_chloride
from prommis.produced_water.process.routes import (
    MARS_HILL_CAKE_REPLAY,
    CarbonationReference,
    DomainCheck,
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
    supported = {"Li", "Na", "Cl", "H", *cleanup_and_evaporation.HARDNESS}
    missing = {"Li", "Na", "Cl", "H"} - species.keys()
    missing.update(
        e for e in optional if e not in species and e not in liquor.absent_species
    )
    missing.update(evidence.get("unquantified", ()))
    missing.update(liquor.unquantified)
    if not liquor.species_basis:
        missing.add("species_basis")
    reasons = []
    refusal = {}

    def refuse(reason, actual, units_label, limit):
        reasons.append(reason)
        if not refusal:
            refusal.update(
                operation="liquor qualification",
                reason=reason,
                actual=actual,
                units=units_label,
                basis=liquor.species_basis,
                limit=limit,
                evidence=("stoichiometric cleanup",),
                partial_result=liquor,
            )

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
        if v is None:
            missing.add(name)
        elif not math.isfinite(v) or v <= 0:
            refuse(f"invalid_{name}", v, unit, "> 0")
    amounts = {e: value(n, exception=False) for e, n in species.items()}
    missing.update(e for e, n in amounts.items() if n is None)
    if any(n is not None and (not math.isfinite(n) or n < 0) for n in amounts.values()):
        refuse("invalid_species_flow", amounts, "mol/h", "finite and nonnegative")
    if not missing.intersection(supported | {"raw_flow"}) and not reasons:
        if amounts["Li"] <= 0:
            refuse("nonpositive_liquid_lithium", amounts["Li"], "mol/h", "> 0")
        raw = value(liquor.raw_l_h)
        equivalents = excess_chloride(amounts) / raw
        free_h = amounts["H"] / raw
        tolerance = {"rel_tol": 1e-8, "abs_tol": 1e-12}
        if not math.isclose(equivalents, free_h, **tolerance):
            refuse(
                "free_H_disagrees_with_chloride_minus_metal_equivalents",
                free_h,
                "mol/raw L",
                {"excess_chloride": equivalents, **tolerance},
            )
    unsupported = tuple(
        sorted(
            e
            for e in species.keys() - supported
            if amounts[e] is not None and (not is_fixed(species[e]) or amounts[e] != 0)
        )
    )
    if unsupported:
        refuse(
            "unsupported_species_without_fixed_zero",
            {e: amounts[e] for e in unsupported},
            "mol/h",
            "fixed zero",
        )
    if any(amounts.get(e) not in (None, 0) for e in liquor.absent_species):
        refuse(
            "declared_absent_species_has_flow",
            amounts,
            "mol/h",
            "zero for declared absences",
        )
    if evidence.get("phase", "aqueous") != "aqueous":
        refuse("requires_single_aqueous_liquor", evidence["phase"], "phase", "aqueous")
    unknown = tuple(sorted(missing))
    disposition = "exploratory" if evidence.get("nominal_replay") else "inside_domain"
    if reasons:
        disposition = "outside_domain"
    elif unknown:
        disposition = "data_limited"
    if unknown:
        refuse(
            "unquantified_liquor_inventory",
            unknown,
            "inventory names",
            "complete inventory",
        )
    details = {
        "species_basis": liquor.species_basis,
        "volume_basis": evidence.get("volume_basis", "supplied solution volume"),
        "water_basis": evidence.get("water_basis", "supplied solvent water"),
        "species_mol_h": amounts,
        "declared_absent": liquor.absent_species,
        "unsupported_species": unsupported,
    }
    return RouteApplicability(
        "carbonation",
        evidence.get("feed", "supplied liquor"),
        disposition,
        reasons=tuple(reasons),
        limitations=tuple(evidence.get("limitations", ())),
        checks=tuple(checks),
        missing_analytes=unknown,
        details=details,
        **refusal,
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
    assessment.require_admissible()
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
    downstream.initialize(fs, recycle)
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
    cake = connect_liquor_to_carbonation(
        fs,
        liquor,
        assumptions,
        reference_case=reference,
        qualification_evidence={
            "feed": recovery.applicability.feed,
            "nominal_replay": reference is not None,
            "limitations": recovery.applicability.limitations,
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
