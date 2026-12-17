#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Physical feed, modeled liquid and receiving-chemistry boundary."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING

from prommis.produced_water.process.waters import (
    ANALYTES,
    CHARGE,
    MOLAR_MASS,
    WATER_MOLAR_MASS_KG,
    BrineFeed,
    charge_closure,
)

if TYPE_CHECKING:
    from prommis.produced_water.process.routes import RouteApplicability
    from prommis.produced_water.process.waters import AnalyteState, ChargeClosure

WATER = "H2O"
ASSAY_CHARGE = CHARGE | {WATER: 0}
MASS_G_MOL = MOLAR_MASS | {
    WATER: 1000 * WATER_MOLAR_MASS_KG,
    "water": 1000 * WATER_MOLAR_MASS_KG,
    "CO2": MOLAR_MASS["C"] + 2 * MOLAR_MASS["O"],
    "OH": MOLAR_MASS["O"] + MOLAR_MASS["H"],
}
# WaterTAP reference results close at this relative precision on both outlets.
CLOSURE_RTOL = 1e-7


def charge_record(mol_h, component_charge=None):
    """Return charge on the declared coordinates, including explicit neutrals."""
    if component_charge is None:
        component_charge = ASSAY_CHARGE
    missing = mol_h.keys() - component_charge.keys()
    if missing:
        raise ValueError(f"Missing component charges for {sorted(missing)}")
    equivalents = [component_charge[ion] * amount for ion, amount in mol_h.items()]
    if not all(map(math.isfinite, equivalents)):
        raise ValueError("Nonfinite component charge or flow")
    charge = math.fsum(equivalents)
    throughput = math.fsum(map(abs, equivalents))
    return {"eq_h": charge, "relative": charge / throughput if throughput else 0.0}


@dataclass(frozen=True)
class CarbonateBasis:
    """Total C source and pH basis at one location, including any imposed condition."""

    carbon: str  # "dic", "closed_hco3", or "unavailable"
    ph: float | None
    ph_basis: str

    @classmethod
    def from_assay(cls, feed):
        carbon = (
            "dic"
            if feed.dic_mg_c_l is not None
            else ("closed_hco3" if "HCO3" in feed.ions_mg_l else "unavailable")
        )
        return cls(
            carbon, feed.ph, "reported assay" if feed.ph is not None else "not reported"
        )

    def __post_init__(self):
        if self.carbon not in {"dic", "closed_hco3", "unavailable"}:
            raise ValueError(f"Unknown inorganic carbon basis: {self.carbon}")
        if self.ph is not None and not math.isfinite(self.ph):
            raise ValueError("pH must be finite")
        if not self.ph_basis:
            raise ValueError("pH needs a named basis")


@dataclass(frozen=True)
class Liquid:
    """Component inventory in mol/h and independently specified or modeled solution volume."""

    name: str
    mol_h: dict[str, float]
    volume_l_h: float | None
    density_basis: str
    temperature_c: float | None
    pressure_pa: float | None
    carbonate: CarbonateBasis
    derivation: str
    quantity_state: str = "model_result"
    molar_mass_g_mol: dict[str, float] | None = None
    conditions_basis: str = "specified operating conditions"
    closure_only_analytes: dict[str, AnalyteState] = field(default_factory=dict)
    component_charge: Mapping[str, float] = field(default_factory=ASSAY_CHARGE.copy)
    charge_basis: str = "aqueous assay components"
    solvent_water_mol_h: float | None = None

    def __post_init__(self):
        if self.solvent_water_mol_h is not None and (
            not math.isfinite(self.solvent_water_mol_h) or self.solvent_water_mol_h < 0
        ):
            raise ValueError("Invalid speciated water flow")
        if not self.charge_basis:
            raise ValueError("A component charge basis is required")
        for e, n in self.mol_h.items():
            if e not in MASS_G_MOL or not math.isfinite(n) or n < 0:
                raise ValueError(f"{self.name}: unsupported or invalid {e} flow {n}")
        if self.volume_l_h is not None and (
            not math.isfinite(self.volume_l_h) or self.volume_l_h <= 0
        ):
            raise ValueError(f"{self.name}: positive physical solution volume required")
        if self.pressure_pa is not None and (
            not math.isfinite(self.pressure_pa) or self.pressure_pa <= 0
        ):
            raise ValueError(f"{self.name}: positive absolute pressure required")
        if self.temperature_c is not None and (
            not math.isfinite(self.temperature_c) or self.temperature_c <= -273.15
        ):
            raise ValueError(f"{self.name}: invalid temperature")

    @property
    def mol_l(self):
        if self.volume_l_h is None:
            return None
        return {
            e: n / self.volume_l_h
            for e, n in self.mol_h.items()
            if e not in (WATER, "water")
        }

    def mass_g_mol(self, species):
        if self.molar_mass_g_mol is not None:
            return self.molar_mass_g_mol[species]
        return MASS_G_MOL[species]

    @property
    def mass_kg_h(self):
        return math.fsum(n * self.mass_g_mol(e) / 1000 for e, n in self.mol_h.items())

    @property
    def water_kg_h(self):
        if self.solvent_water_mol_h is not None:
            return self.solvent_water_mol_h * WATER_MOLAR_MASS_KG
        if WATER in self.mol_h:
            return self.mol_h[WATER] * self.mass_g_mol(WATER) / 1000
        return None

    def record(self):
        mol = self.mol_l
        dic = None
        if mol is not None and self.carbonate.carbon == "dic" and "C" in mol:
            dic = mol["C"] * MOLAR_MASS["C"] * 1000
        elif mol is not None and self.carbonate.carbon == "dic" and "CO2" in mol:
            dic = (mol["CO2"] + mol.get("HCO3", 0.0)) * MOLAR_MASS["C"] * 1000
        masses = (
            None
            if mol is None
            else {e: n * self.mass_g_mol(e) * 1000 for e, n in mol.items()}
        )
        return asdict(self) | {
            "mol_l": mol,
            "mg_l": masses,
            "dic_mg_c_l": dic,
            "water_kg_h": self.water_kg_h,
            "water_kg_l": (
                self.water_kg_h / self.volume_l_h
                if self.water_kg_h is not None and self.volume_l_h
                else None
            ),
            "represented_density_kg_l": (
                self.mass_kg_h / self.volume_l_h if self.volume_l_h else None
            ),
            "represented_tds_mg_l": (
                math.fsum(masses.values()) if masses is not None else None
            ),
            "tds_basis": "represented dissolved species mass per physical litre of solution",
            "analyte_derivations": {
                e: {
                    "state": self.quantity_state if e in self.mol_h else "unavailable",
                    "basis": (
                        self.derivation
                        if e in self.mol_h
                        else "no quantified modeled inventory"
                    ),
                }
                for e in dict.fromkeys((*ANALYTES[:-1], *self.mol_h))
            }
            | {
                "DIC": {
                    "state": self.quantity_state if dic is not None else "unavailable",
                    "basis": self.carbonate.carbon,
                }
            },
            "charge": charge_record(self.mol_h, self.component_charge),
        }

    def screening_input(self):
        if self.volume_l_h is None or not self.water_kg_h:
            raise ValueError(
                "Quantitative receiver handoff requires solution volume and solvent water"
            )
        if (
            abs(charge_record(self.mol_h, self.component_charge)["relative"])
            > CLOSURE_RTOL
        ):
            raise ValueError("Modeled outlet is not electroneutral")
        record = self.record()
        return {
            "name": self.name,
            "site": self.name,
            "mol": record["mol_l"],
            "water_kg": record["water_kg_l"],
            "tds_mg_l": record["represented_tds_mg_l"],
        }


@dataclass(frozen=True)
class FeedHandoff:
    source: BrineFeed
    closure: ChargeClosure
    liquid: Liquid
    projection_notes: tuple[str, ...]
    raw_l_h: float
    conditioning_operations: tuple[str, ...] = ()
    side_streams: Mapping[str, object] = field(default_factory=dict)
    qualification_findings: tuple[object, ...] = ()
    treatment_accounts: Mapping[str, object] = field(default_factory=dict)

    def inlet_record(self):
        source_closed = self.closure.closed_mol_l
        projected = {
            e: n / self.raw_l_h
            for e, n in self.liquid.mol_h.items()
            if e not in (WATER, "water")
        }
        changes = {
            e: projected.get(e, 0.0) - source_closed.get(e, 0.0)
            for e in sorted(projected.keys() | source_closed.keys())
            if projected.get(e, 0.0) != source_closed.get(e, 0.0)
        }
        return {
            "raw_l_h": self.raw_l_h,
            "charge_closure": asdict(self.closure),
            "assay_to_model_adjustments_mol_h": {
                e: (projected.get(e, 0.0) - self.closure.reported_mol_l.get(e, 0.0))
                * self.raw_l_h
                for e in sorted(projected.keys() | self.closure.reported_mol_l.keys())
                if projected.get(e, 0.0) != self.closure.reported_mol_l.get(e, 0.0)
            },
            "post_charge_closure_adjustments_mol_l": changes,
            "modeled_inlet": self.liquid.record(),
            "projection_notes": self.projection_notes,
        }

    def source_record(self):
        return asdict(self.source) | {
            "locator": self.source.source.locator if self.source.source else None,
            "states": {e: self.source.state(e) for e in ANALYTES},
        }


def prepare_feed(assay: BrineFeed, fresh_l_h, *, temperature_c, pressure_pa, carbonate):
    if not isinstance(assay, BrineFeed):
        raise TypeError("Pre-concentration requires the PrOMMiS BrineFeed assay")
    closure = charge_closure(assay)
    mol_h = {e: amt * fresh_l_h for e, amt in closure.closed_mol_l.items()}
    notes = []
    if "CO2" in mol_h and "HCO3" in mol_h:
        # The assay ledger reports total C as CO2-equivalent independently of HCO3.
        # The material inventory counts the bicarbonate carbon once.
        residual_c = mol_h["CO2"] - mol_h["HCO3"]
        if residual_c < 0:
            del mol_h["CO2"]
            carbonate = CarbonateBasis("unavailable", carbonate.ph, carbonate.ph_basis)
            notes.append(
                "Reported HCO3 carbon exceeds DIC; carbon closure and calcite coverage unresolved"
            )
        else:
            mol_h["CO2"] = residual_c
            notes.append(
                "DIC as C comprises reported HCO3 and remaining CO2-equivalent carbon"
            )
    if assay.water_kg_per_l is not None:
        mol_h[WATER] = assay.water_kg_per_l * fresh_l_h / WATER_MOLAR_MASS_KG
    ion = closure.balancing_ion
    closure_only = {} if closure.balancing_ion_reported else {ion: assay.state(ion)}
    liquid = Liquid(
        f"{assay.name} feed",
        mol_h,
        fresh_l_h,
        assay.water_basis or "source solvent water unavailable",
        temperature_c,
        pressure_pa,
        carbonate,
        "PrOMMiS charge-closure ledger on reported assay",
        "assay_derived",
        closure_only_analytes=closure_only,
        component_charge={e: ASSAY_CHARGE[e] for e in mol_h},
        charge_basis="charge-closed raw assay",
    )
    return FeedHandoff(assay, closure, liquid, tuple(notes), fresh_l_h)


@dataclass(frozen=True)
class ChemistryCheck:
    """Receiver evidence for a value or a closed numeric interval in the stated units."""

    quantity: str
    value: object
    units: str
    state: str  # pass, outside_domain, data_limited
    evidence: str
    reason: str

    def __post_init__(self):
        if (
            self.state not in {"pass", "outside_domain", "data_limited"}
            or not self.evidence
            or not self.reason
        ):
            raise ValueError(
                "Receiver chemistry checks require a disposition, evidence and reason"
            )

    def covers(self, delivered):
        def matches(value, expected):
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isclose(value, expected, rel_tol=CLOSURE_RTOL)
            )

        if delivered is None:
            return False
        if isinstance(delivered, dict):
            return (
                isinstance(self.value, dict)
                and self.value.keys() == delivered.keys()
                and all(matches(self.value[e], n) for e, n in delivered.items())
            )
        if isinstance(self.value, (list, tuple)) and len(self.value) == 2:
            lower, upper = self.value
            return (
                all(
                    isinstance(bound, (int, float))
                    and not isinstance(bound, bool)
                    and math.isfinite(bound)
                    for bound in (lower, upper)
                )
                and lower <= upper
                and (
                    lower <= delivered <= upper
                    or matches(lower, delivered)
                    or matches(upper, delivered)
                )
            )
        return matches(self.value, delivered)


@dataclass(frozen=True)
class SolidPhase:
    name: str
    mol_h: float
    evidence: str

    def __post_init__(self):
        if not math.isfinite(self.mol_h) or self.mol_h < 0 or not self.evidence:
            raise ValueError(
                "Solid inventory requires a nonnegative amount and its evidence"
            )


@dataclass(frozen=True)
class ReceiverResult:
    feed: FeedHandoff
    outlet: Liquid
    native_input: dict | None
    native: RouteApplicability | None
    disposition: str
    checks: tuple[ChemistryCheck, ...]
    solids: tuple[SolidPhase, ...]
    other_receivers: dict = field(default_factory=dict)

    def record(self):
        return {
            "source": self.feed.source_record(),
            "inlet": self.feed.inlet_record(),
            "outlet": self.outlet.record(),
            "native_input": self.native_input,
            "native": asdict(self.native) if self.native is not None else None,
            "disposition": self.disposition,
            "checks": [asdict(check) for check in self.checks],
            "solids": [asdict(phase) for phase in self.solids],
            "other_receivers": self.other_receivers,
        }


def screen_receiver(
    feed, outlet, *, solids=(), chemistry_evidence=(), other_routes=None
):
    """Screen D2 through PrOMMiS and assess chemistry on the delivered liquid."""
    from prommis.produced_water.process.feeds import D2Route
    from prommis.produced_water.produced_water_flowsheet import screen_routes

    record = outlet.record()
    conditions = (
        ("salinity", record["represented_tds_mg_l"], "mg/L", record["tds_basis"]),
        ("pH", outlet.carbonate.ph, "pH", outlet.carbonate.ph_basis),
        ("temperature", outlet.temperature_c, "degC", outlet.conditions_basis),
        ("pressure", outlet.pressure_pa, "Pa absolute", outlet.conditions_basis),
    )
    delivered = {(quantity, units): value for quantity, value, units, _ in conditions}
    delivered.update({(e, "mol/L"): n for e, n in (record["mol_l"] or {}).items()})
    delivered.update({(e, "mg/L"): n for e, n in (record["mg_l"] or {}).items()})
    delivered["outlet inventory", "mol/L"] = record["mol_l"]
    checks = []
    checked = set()
    for check in chemistry_evidence:
        if check.covers(delivered.get((check.quantity, check.units))):
            checked.add(check.quantity)
            checks.append(check)
        else:
            checks.append(
                replace(
                    check,
                    state="data_limited",
                    reason="Evidence does not match the delivered value or units. "
                    f"Supplied {check.state} check: {check.reason}",
                )
            )
    for phase in solids:
        if phase.mol_h > 0:
            checks.append(
                ChemistryCheck(
                    phase.name,
                    phase.mol_h,
                    "mol/h",
                    "outside_domain",
                    phase.evidence,
                    "D2 requires a single aqueous feed at the contactor inlet",
                )
            )
    other_receivers = {
        "adsorption": {
            "disposition": "pending",
            "reason": "Sorbent screen not supplied",
        },
        "carbonation": {
            "disposition": "pending",
            "reason": "No quantitative liquor handoff",
        },
    }
    if (
        outlet.volume_l_h is None
        or not outlet.water_kg_h
        or abs(record["charge"]["relative"]) > CLOSURE_RTOL
    ):
        checks.append(
            ChemistryCheck(
                "material handoff",
                outlet.volume_l_h,
                "L/h",
                "data_limited",
                outlet.derivation,
                "Outlet volume, water or electroneutrality unavailable",
            )
        )
        disposition = (
            "outside_domain"
            if any(c.state == "outside_domain" for c in checks)
            else "data_limited"
        )
        return ReceiverResult(
            feed,
            outlet,
            None,
            None,
            disposition,
            tuple(checks),
            tuple(solids),
            other_receivers,
        )

    native_input = outlet.screening_input()
    extra = other_routes or {}
    native, *others = screen_routes(
        native_input, routes=(D2Route(physical_water=True), *extra.values())
    )
    other_receivers.update(
        {key: asdict(result) for key, result in zip(extra, others, strict=True)}
    )
    if "carbonation" not in extra:
        other_receivers["carbonation"] = _screen_carbonation(feed, outlet, solids)
    for quantity, value, units, basis in conditions:
        if value is None or quantity not in checked:
            checks.append(
                ChemistryCheck(
                    quantity,
                    value,
                    units,
                    "data_limited",
                    basis,
                    "Receiver chemistry coverage at the delivered condition is unresolved",
                )
            )
    omitted = native.projection.omitted if native.projection is not None else {}
    lumped = native.projection.lumped if native.projection is not None else {}
    for e, n in record["mol_l"].items():
        if (e in omitted or e in lumped) and n > 0 and e not in checked:
            treatment = f"mapped to {lumped[e]}" if e in lumped else "omitted"
            checks.append(
                ChemistryCheck(
                    e,
                    n,
                    "mol/L",
                    "data_limited",
                    "Native D2 projection",
                    f"Delivered {e} is {treatment} and its effect on D2 is unbounded",
                )
            )
    for e in ("Li", "Na", "Ca", "Mg", "Cl"):
        n = record["mol_l"].get(e)
        if e not in checked:
            checks.append(
                ChemistryCheck(
                    e,
                    n,
                    "mol/L",
                    "data_limited",
                    "Native D2 projection and fitted packet",
                    f"Physical calibration coverage for delivered {e} is unverified",
                )
            )
    for e in ("SO4", "Ba"):
        if e not in record["mol_l"] and e not in checked:
            checks.append(
                ChemistryCheck(
                    e,
                    None,
                    "mol/L",
                    "data_limited",
                    feed.source.state(e),
                    f"Delivered {e} is unresolved",
                )
            )
    if (
        outlet.quantity_state in {"bounded_estimate", "imposed_scenario"}
        and "outlet inventory" not in checked
    ):
        checks.append(
            ChemistryCheck(
                "outlet inventory",
                record["mol_l"],
                "mol/L",
                "data_limited",
                outlet.derivation,
                "Receiver requires coverage of the scenario inventory",
            )
        )
    states = {c.state for c in checks} | {native.disposition}
    disposition = next(
        state
        for state in ("outside_domain", "data_limited", "exploratory", "inside_domain")
        if state in states
    )
    return ReceiverResult(
        feed,
        outlet,
        native_input,
        native,
        disposition,
        tuple(checks),
        tuple(solids),
        other_receivers,
    )


def _screen_carbonation(feed, outlet, solids):
    """Assess the delivered liquor while preserving unresolved free acid."""
    if outlet.temperature_c is None or outlet.pressure_pa is None:
        return {
            "disposition": "data_limited",
            "reason": "Carbonation handoff requires local temperature and pressure",
        }

    from prommis.produced_water.process.design import case_assumptions
    from prommis.produced_water.process.routes import LiquorState
    from prommis.produced_water.process.whole_process import qualify_liquor

    species = {e: n for e, n in outlet.mol_h.items() if e not in (WATER, "water")}
    absent = (
        ("C",)
        if outlet.carbonate.carbon == "dic" and outlet.record()["dic_mg_c_l"] == 0
        else ()
    )
    liquor = LiquorState(
        (
            outlet.solvent_water_mol_h
            if outlet.solvent_water_mol_h is not None
            else outlet.mol_h[WATER]
        ),
        species,
        outlet.volume_l_h / 1000,
        outlet.temperature_c + 273.15,
        outlet.pressure_pa,
        feed.raw_l_h,
        outlet.derivation,
        absent,
    )
    assessment = qualify_liquor(
        liquor,
        case_assumptions("base"),
        evidence={
            "feed": outlet.name,
            "volume_basis": outlet.density_basis,
            "water_basis": "actual modeled solvent water at delivered volume",
            "phase": (
                "solid and aqueous"
                if any(phase.mol_h > 0 for phase in solids)
                else "aqueous"
            ),
            "limitations": (
                "Reactor salt-domain check requires the conditioned mixed-reactor inlet",
            ),
        },
    )
    return asdict(assessment)
