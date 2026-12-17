#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Material ledger for measured cuts and declared adsorption/IX recipes."""

from dataclasses import dataclass, field
from math import fsum, isfinite

from pyomo.environ import value

from prommis.produced_water.process.waters import CHARGE, WATER_MOLAR_MASS_KG

BALANCE_TOL = 1e-9  # mol or equivalent per raw litre for fully specified inventories
CHLORIDE_SPECIES = ("Li", "Na", "Cl", "H", "Mg", "Ca", "Sr")
REQUIRED_CUT = (*CHLORIDE_SPECIES, "K", "SO4", "B", "Al", "Mn", "Ti", "C", "Ba", "Br")


@dataclass(frozen=True)
class Inventory:
    """Moles, solvent kg and solution litres per cycle on a stated basis.

    An omitted coordinate is unquantified unless explicitly absent. Charge is
    calculated only when an ionic assay covers the charged material
    coordinates or a solid/site charge is supplied.
    """

    mol: dict
    basis: str
    water_kg: float | None = None
    solution_l: float | None = None
    absent: tuple[str, ...] = ()
    known_present: dict[str, str] = field(default_factory=dict)
    ionic_mol: dict | None = None
    solid_charge_eq: float | None = None
    ph: float | None = None
    temperature_k: float | None = None
    pressure_pa: float | None = None

    def __post_init__(self):
        if any(e in self.mol for e in self.absent):
            raise ValueError("Declare each coordinate as an amount or absent")
        if set(self.known_present) & set(self.absent):
            raise ValueError("Known present material cannot be declared absent")
        if not self.basis:
            raise ValueError("An inventory needs a material basis")
        amounts = (
            *self.mol.values(),
            self.water_kg,
            self.solution_l,
            *(self.ionic_mol or {}).values(),
        )
        for amount in amounts:
            n = value(amount, exception=False)
            if n is not None and (not isfinite(n) or n < 0):
                raise ValueError(f"Invalid material amount {n} on {self.basis}")
        if self.solid_charge_eq is not None and (
            self.ionic_mol is not None or not isfinite(self.solid_charge_eq)
        ):
            raise ValueError(
                "Supply either an ionic assay or a finite solid/site charge"
            )

    def amount(self, key, raw_l=1.0):
        if key == "water_kg":
            return value(self.water_kg, exception=False)
        if key == "charge_eq":
            return self.charge(raw_l)[0]
        return 0.0 if key in self.absent else value(self.mol.get(key), exception=False)

    def material_assay(self, raw_l=1.0):
        assay = self.ionic_mol or {}
        # An explicit dissolved CO2 assay can account for analytical inorganic C.
        if (
            "C" in self.mol
            and "CO2" not in self.mol
            and "C" not in assay
            and "CO2" in assay
        ):
            co2 = value(assay["CO2"], exception=False)
            carbon = self.amount("C")
            if (
                co2 is not None
                and carbon is not None
                and abs(co2 - carbon) <= BALANCE_TOL * raw_l
            ):
                return {("C" if e == "CO2" else e): n for e, n in assay.items()}
        return assay

    def missing_ions(self, raw_l=1.0):
        assay = self.material_assay(raw_l)
        missing = []
        for e, amount in self.mol.items():
            if (e not in CHARGE or CHARGE[e] != 0) and e not in assay:
                n = value(amount, exception=False)
                if n is not None and n > 0:
                    missing.append(e)
        return missing

    def charge(self, raw_l=1.0):
        if self.ionic_mol is None:
            return self.solid_charge_eq, abs(self.solid_charge_eq or 0.0)
        if self.missing_ions(raw_l):
            return None, None
        terms = []
        for e, amount in self.ionic_mol.items():
            n = value(amount, exception=False)
            if n is None or (n != 0 and e not in CHARGE):
                return None, None
            if n != 0:
                terms.append(CHARGE[e] * n)
        return fsum(terms), fsum(map(abs, terms))


@dataclass(frozen=True)
class Stream:
    inventory: Inventory
    destination: str
    phase: str = "aqueous"

    def __post_init__(self):
        if not self.destination:
            raise ValueError("A stream needs a named destination")


@dataclass(frozen=True)
class Stage:
    name: str
    elapsed_h: float | None
    inlets: dict[str, Stream]
    outlets: dict[str, Stream]
    start: dict[str, Inventory]
    end: dict[str, Inventory]


@dataclass(frozen=True)
class Cycle:
    """One bed or batch, with fresh brine counted once and actual inventory changes."""

    stages: tuple[Stage, ...]
    raw_l: float
    analytes: tuple[str, ...]
    basis: str
    bed_l: float | None = None
    sorbent_kg: float | None = None
    periodic_evidence: str | None = None

    def __post_init__(self):
        if not isfinite(self.raw_l) or self.raw_l <= 0 or not self.stages:
            raise ValueError(
                "A cycle needs positive fresh feed volume and named stages"
            )
        if any(
            n is not None and (not isfinite(n) or n <= 0)
            for n in (self.bed_l, self.sorbent_kg)
        ):
            raise ValueError(
                "Declared bed volume and sorbent mass must be finite and positive"
            )
        if len({s.name for s in self.stages}) != len(self.stages):
            raise ValueError("Stage names must be unique")
        names = [
            name for stage in self.stages for name in (*stage.inlets, *stage.outlets)
        ]
        if len(set(names)) != len(names):
            raise ValueError("Cycle inlets and outlets need distinct stream names")

    @property
    def outlets(self):
        return {
            name: stream
            for stage in self.stages
            for name, stream in stage.outlets.items()
        }

    @property
    def material_analytes(self):
        coordinates = dict.fromkeys((*REQUIRED_CUT, *self.analytes))
        for stage in self.stages:
            inventories = [
                stream.inventory
                for stream in (*stage.inlets.values(), *stage.outlets.values())
            ]
            for inventory in (*inventories, *stage.start.values(), *stage.end.values()):
                coordinates.update(
                    dict.fromkeys(
                        (*inventory.mol, *inventory.absent, *inventory.known_present)
                    )
                )
        return tuple(coordinates)

    def balance(self):
        quantities = (*self.material_analytes, "water_kg", "charge_eq")

        def residuals(inputs, outputs):
            return {
                key: _balance_coordinate(key, inputs, outputs, self.raw_l)
                for key in quantities
            }

        def streams(group):
            return [(name, stream.inventory) for name, stream in group.items()]

        stages = {
            s.name: residuals(
                streams(s.inlets) + list(s.start.items()),
                streams(s.outlets) + list(s.end.items()),
            )
            for s in self.stages
        }
        # Check each inventory itself at stage boundaries so opposite errors cannot cancel.
        boundaries = [
            {
                name: residuals([(name, a.end[name])], [(name, b.start[name])])
                for name in a.end.keys() & b.start.keys()
            }
            for a, b in zip(self.stages, self.stages[1:])
        ]
        boundary_gaps = [
            f"{a.name} → {b.name}: {name} inventory missing"
            for a, b in zip(self.stages, self.stages[1:])
            for name in sorted(a.end.keys() ^ b.start.keys())
        ]
        total = residuals(
            [item for s in self.stages for item in streams(s.inlets)]
            + list(self.stages[0].start.items()),
            streams(self.outlets) + list(self.stages[-1].end.items()),
        )
        aqueous = {}
        aqueous_inventories = []
        ionic_inventory = {}
        for stage in self.stages:
            for name, stream in (stage.inlets | stage.outlets).items():
                if stream.phase == "aqueous":
                    inventory = stream.inventory
                    aqueous_inventories.append(("stream", name, inventory))
                    charge, scale = inventory.charge(self.raw_l)
                    aqueous[name] = _residual(
                        "charge_eq", charge, scale, self.raw_l, (name,)
                    )
            for position, inventories in (("start", stage.start), ("end", stage.end)):
                for name, inventory in inventories.items():
                    if name == "interstitial" or inventory.ionic_mol is not None:
                        aqueous_inventories.append(
                            ("inventory", f"{stage.name}/{name}_{position}", inventory)
                        )
        for kind, name, inventory in aqueous_inventories:
            assay = inventory.material_assay(self.raw_l)
            for e in (*assay, *inventory.missing_ions(self.raw_l)):
                ionic = value(assay.get(e), exception=False)
                material = inventory.amount(e, self.raw_l)
                difference = (
                    None if ionic is None or material is None else ionic - material
                )
                check = _residual(
                    e,
                    difference,
                    max(ionic or 0.0, material or 0.0),
                    self.raw_l,
                    (name,),
                )
                if e in inventory.absent and ionic:
                    check["status"] = "failed"
                if check["status"] != "closed":
                    key = (
                        f"{kind}:{name}"
                        if name in ionic_inventory and e in ionic_inventory[name]
                        else name
                    )
                    ionic_inventory.setdefault(key, {})[e] = check
        results = [
            *total.values(),
            *aqueous.values(),
            *(r for stage in stages.values() for r in stage.values()),
            *(r for stream in ionic_inventory.values() for r in stream.values()),
            *(
                r
                for boundary in boundaries
                for inventory in boundary.values()
                for r in inventory.values()
            ),
        ]
        statuses = {r["status"] for r in results}
        status = (
            "failed"
            if "failed" in statuses
            else (
                "unquantified"
                if "unquantified" in statuses or boundary_gaps
                else "closed"
            )
        )
        return {
            "status": status,
            "stages": stages,
            "cycle": total,
            "aqueous_charge": aqueous,
            "ionic_inventory": ionic_inventory,
            "boundaries": boundaries,
            "boundary_gaps": boundary_gaps,
        }

    def recipe_gaps(self, collected):
        """Check the operating sequence and hydraulic basis before scaling a cycle."""
        steps = ("loading", "displacement", "elution", "regeneration")
        names = tuple(stage.name for stage in self.stages)
        if (
            tuple(name for name in names if name in steps) != steps
            or names[0] != "loading"
        ):
            yield "Missing ordered loading, displacement, elution and regeneration recipe"
        if self.bed_l is None or self.sorbent_kg is None:
            yield "Missing bed volume or sorbent inventory for hydraulic scaling"
        for stage in self.stages:
            if stage.name not in steps:
                continue
            if not stage.start or not stage.end:
                yield f"{stage.name}: missing bed inventories"
            if stage.name == "elution" and collected not in stage.outlets:
                yield f"{collected}: missing elution cut"
            for group in (stage.inlets, stage.outlets):
                if not group:
                    yield f"{stage.name}: missing cycle streams"
                for name, stream in group.items():
                    if stream.phase == "aqueous" and not stream.inventory.solution_l:
                        yield f"{stage.name}/{name}: missing hydraulic volume"

    def scale(self, raw_l_h):
        """Parallel equivalent beds at constant per-bed loading, including downtime."""
        if not isfinite(raw_l_h) or raw_l_h <= 0:
            raise ValueError("Raw flow must be finite and positive")
        if not self.periodic_evidence or any(
            s.elapsed_h is None or not isfinite(s.elapsed_h) or s.elapsed_h <= 0
            for s in self.stages
        ):
            raise ValueError(
                "Periodic rate requires recipe-matched cycle and timing evidence"
            )
        start, end = self.stages[0].start, self.stages[-1].end
        if start != end or self.balance()["status"] != "closed":
            raise ValueError(
                "Periodic rate requires closed stage and restored end inventories"
            )
        elapsed_h = fsum(s.elapsed_h for s in self.stages)
        equivalents = raw_l_h * elapsed_h / self.raw_l
        return {
            "cycles_h": equivalents / elapsed_h,
            "equivalent_beds": equivalents,
            "elapsed_h": elapsed_h,
        }


def _balance_coordinate(key, inputs, outputs, raw_l):
    incoming = [(n, a.amount(key, raw_l)) for n, a in inputs]
    outgoing = [(n, a.amount(key, raw_l)) for n, a in outputs]
    terms = incoming + outgoing
    missing = tuple(n for n, v in terms if v is None)
    residual = (
        None if missing else fsum([v for _, v in incoming] + [-v for _, v in outgoing])
    )
    if key == "charge_eq":
        # Normalize charge error by total ionic/site equivalents, not net stream charge.
        scale = max(
            fsum(a.charge(raw_l)[1] or 0.0 for _, a in inputs),
            fsum(a.charge(raw_l)[1] or 0.0 for _, a in outputs),
        )
    else:
        scale = max(
            fsum(abs(v) for _, v in incoming if v is not None),
            fsum(abs(v) for _, v in outgoing if v is not None),
        )
    return _residual(key, residual, scale, raw_l, missing)


def _residual(key, residual, scale, raw_l, missing):
    tolerance = BALANCE_TOL * (WATER_MOLAR_MASS_KG if key == "water_kg" else 1)
    if residual is None:
        return {
            "status": "unquantified",
            "per_raw_l": None,
            "relative": None,
            "missing_inventories": missing,
        }
    normalized = residual / raw_l
    return {
        "status": "closed" if abs(normalized) <= tolerance else "failed",
        "per_raw_l": normalized,
        "relative": residual / scale if scale else 0.0,
    }


@dataclass(frozen=True)
class DutyRecipe:
    """Variable duties and route purchases per declared cycle."""

    power_kwh: float
    heat_mj: float
    fresh_water_m3: float
    waste_kg: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        amounts = (
            self.power_kwh,
            self.heat_mj,
            self.fresh_water_m3,
            *self.waste_kg.values(),
        )
        if any(not isfinite(n) or n < 0 for n in amounts):
            raise ValueError(
                "Duties and waste quantities must be finite and nonnegative"
            )
