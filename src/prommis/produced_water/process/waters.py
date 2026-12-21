#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Source-located raw brines, mol per raw litre; no softening or extraction solve."""

import csv
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from prommis.produced_water.paths import REPO_ROOT

# Reaktoro 2.13 pitzer.dat values used for brine conversion, including its species masses.
MOLAR_MASS = {
    "H": 1.008,
    "O": 16.0,
    "C": 12.0111,
    "Na": 22.9898,
    "K": 39.0983,
    "Mg": 24.305,
    "Ca": 40.08,
    "Sr": 87.62,
    "Ba": 137.33,
    "Li": 6.941,
    "Cl": 35.453,
    "Br": 79.904,
    "S": 32.064,
    "B": 10.81,
    "SO4": 96.06509715981777,
    "HCO3": 61.01964857990889,
}
NOMINAL_WATER_MOL_L = 55.508
WATER_MOLAR_MASS_KG = 0.018016  # Reaktoro 2.13 pitzer.dat H2O, kg/mol; not the Engine's water approximation.
CHARGE = {
    "Li": 1,
    "Na": 1,
    "K": 1,
    "Ca": 2,
    "Mg": 2,
    "Sr": 2,
    "Ba": 2,
    "Cl": -1,
    "Br": -1,
    "SO4": -2,
    "B": 0,
    "HCO3": -1,
    "CO2": 0,
    "H": 1,
    "OH": -1,
    "BTA": -1,
    "water": 0,
}
PROCESS_PH = 5.77
CURATED = {
    "MS2": "MS-2",
    "BR2": "BR-2",
    "MarsHill": "17258",
    "Westmoreland": "164",
    "Wolfcamp": "115557",
}
SOUTH_AR = "reference/smackover_sar_li/input/usgs_southAR/southAR_brines_2022.txt"
PWGD = "reference/produced_water/usgs_pwgd_v3_site_extract.csv"
ANALYTES = (
    "Li",
    "Na",
    "K",
    "Ca",
    "Mg",
    "Sr",
    "Ba",
    "Cl",
    "Br",
    "SO4",
    "B",
    "HCO3",
    "DIC",
)
REQUIRED = ("Li", "Na", "Ca", "Mg", "Cl")


AnalyteState = Literal["measured", "below_detection", "not_reported"]
ANALYTE_STATES = MEASURED, BELOW_DETECTION, NOT_REPORTED = (
    "measured",
    "below_detection",
    "not_reported",
)

# Temperature definitions follow the metadata of the two retained USGS releases.
TABLES = (
    (SOUTH_AR, "SITEID", "IDDB", "degC", "field_brine", "Field brine temperature."),
    (
        PWGD,
        "IDUSGS",
        "REFERENCE",
        "degF",
        "database_reported_with_fallback",
        "Combined temperature in order of precedence: TEMP, PHT, CONDT, RESIST. "
        "PHT, CONDT and RESIST are temperatures recorded during pH, conductivity "
        "and resistivity measurements. The retained row does not identify "
        "which input supplied TEMP.",
    ),
)


@dataclass(frozen=True)
class SampleSource:
    """Location, units and verbatim row of a reported assay."""

    table: str
    key_field: str
    sample_id: str
    reference: str | None
    units: Mapping[str, str]
    row: Mapping[str, str]
    temperature_basis: str | None = None
    temperature_definition: str | None = None

    @property
    def locator(self) -> str:
        key = f"{self.table}: {self.key_field}={self.sample_id}"
        if self.reference is None:
            return key
        reference = (
            f"IDDB={self.reference}" if self.key_field == "SITEID" else self.reference
        )
        return f"{key}; {reference}"


@dataclass(frozen=True)
class BrineFeed:
    """Reported produced-water chemistry in mg/L and sample conditions."""

    name: str
    ions_mg_l: dict[str, float]
    close_with: str = "Cl"
    water_kg_per_l: float | None = None
    tds_mg_l: float | None = None
    below_detection: dict[str, float] = field(default_factory=dict)
    dic_mg_c_l: float | None = None
    ph: float | None = None
    temperature_c: float | None = None
    specific_gravity: float | None = None
    water_basis: str | None = None
    source: SampleSource | None = None

    def __post_init__(self):
        overlap = self.ions_mg_l.keys() & self.below_detection.keys()
        if self.dic_mg_c_l is not None and "DIC" in self.below_detection:
            overlap.add("DIC")
        if overlap:
            raise ValueError(f"Analytes reported in two states: {sorted(overlap)}")
        reported = self.ions_mg_l | self.below_detection
        if self.dic_mg_c_l is not None:
            reported["DIC"] = self.dic_mg_c_l
        for quantity, value in reported.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{quantity} must be finite and nonnegative")
        if self.water_kg_per_l is not None and self.water_basis is None:
            object.__setattr__(self, "water_basis", "supplied")

    def state(self, analyte: str) -> AnalyteState:
        """Return the reporting state of an analyte, including DIC."""
        if analyte in self.ions_mg_l or (
            analyte == "DIC" and self.dic_mg_c_l is not None
        ):
            return MEASURED
        if analyte in self.below_detection:
            return BELOW_DETECTION
        return NOT_REPORTED

    @classmethod
    def from_site(cls, site: str = "MarsHill"):
        """Load a retained USGS produced-water assay by site name or ID."""
        return site_assay(site)

    def to_raw_feed(self):
        """Convert the assay to the legacy feed record and attach its ledger."""
        missing = [e for e in REQUIRED[:-1] if self.state(e) != MEASURED]
        if missing:
            raise ValueError(f"BrineFeed missing required ions (mg/L): {missing}")
        return _raw_record(self, charge_closure(self)) | {"site": self.name}


@dataclass(frozen=True)
class ChargeClosure:
    """Reported and electroneutral inventories in mol/L of raw brine."""

    balancing_ion: str
    balancing_ion_reported: bool
    reported_mol_l: Mapping[str, float]
    closed_mol_l: Mapping[str, float]
    cation_eq_l: float
    anion_eq_l: float
    adjustment_mol_l: float
    adjustment_percent_anion_eq: float | None
    excluded: Mapping[str, AnalyteState]

    @property
    def large(self) -> bool:
        """Whether the adjustment exceeds five percent of reported anion charge."""
        percent = self.adjustment_percent_anion_eq
        return percent is None or abs(percent) > 5


def feed(mg_l, close_with="Cl", co2_mol=0.0):
    """The reported-ion conversion and charge closure, unchanged."""
    mol = {k: v / 1000.0 / MOLAR_MASS[k] for k, v in mg_l.items()}
    charge = sum(CHARGE[k] * n for k, n in mol.items())
    mol[close_with] -= charge / CHARGE[close_with]
    if co2_mol:
        mol["CO2"] = co2_mol
    return mol


def _cell(value):
    """Parse one reported number or a less-than reporting limit."""
    text = (value or "").strip()
    below = text.startswith("<")
    try:
        number = float(text[1:] if below else text)
    except ValueError:
        return None, None
    if not math.isfinite(number) or number < 0:
        return None, None
    return (None, number) if below else (number, None)


def site_assay(name):
    """Load one physical assay from the retained source tables."""
    identity = CURATED.get(name, str(name))
    matches = []
    for table in TABLES:
        path, key, *_ = table
        with (REPO_ROOT / path).open() as stream:
            matches.extend(
                (table, row) for row in csv.DictReader(stream) if row[key] == identity
            )
    if len(matches) != 1:
        raise ValueError(
            f"USGS ID {identity}: expected one retained source row, found {len(matches)}"
        )
    (path, key, ref, unit, basis, definition), row = matches[0]
    values = {e: _cell(row.get(e)) for e in (*ANALYTES, "PH", "TEMP", "SG", "TDS")}
    sg, tds = values["SG"][0], values["TDS"][0]
    water = None if sg is None or tds is None else sg - tds / 1e6
    if water is not None and water <= 0:
        raise ValueError(
            f"USGS ID {identity}: SG minus TDS gives nonpositive water mass"
        )
    temp = values["TEMP"][0]
    if temp is not None and unit == "degF":
        temp = (temp - 32) * 5 / 9
    source = SampleSource(
        path,
        key,
        identity,
        row.get(ref),
        {
            "ions": "mg/L",
            "DIC": "mg C/L",
            "TEMP": unit,
            "PH": "pH",
            "SG": "1",
            "TDS": "mg/L",
        },
        row,
        basis,
        definition,
    )
    return BrineFeed(
        name=name,
        ions_mg_l={e: values[e][0] for e in ANALYTES[:-1] if values[e][0] is not None},
        water_kg_per_l=water,
        tds_mg_l=tds,
        below_detection={e: values[e][1] for e in ANALYTES if values[e][1] is not None},
        dic_mg_c_l=values["DIC"][0],
        ph=values["PH"][0],
        temperature_c=temp,
        specific_gravity=sg,
        water_basis="SG - TDS/1e6" if water is not None else None,
        source=source,
    )


def charge_closure(assay, balancing_ion=None):
    """Close measured ions in source order and retain the signed adjustment."""
    ion = assay.close_with if balancing_ion is None else balancing_ion
    if not CHARGE.get(ion, 0) or ion not in MOLAR_MASS:
        raise ValueError(f"Charge closure requires a charged ion, got {ion!r}")
    ordered = dict.fromkeys((*ANALYTES, *assay.ions_mg_l))
    mg_l = {e: assay.ions_mg_l[e] for e in ordered if e in assay.ions_mg_l}
    reported = {e: n / 1000.0 / MOLAR_MASS[e] for e, n in mg_l.items()}
    dic = assay.dic_mg_c_l
    co2 = (dic or 0.0) / 1000 / MOLAR_MASS["C"]
    mg_l.setdefault(ion, 0.0)
    closed = feed(mg_l, close_with=ion, co2_mol=co2)
    if dic is not None:
        reported["CO2"] = closed["CO2"] = co2
    if closed[ion] < 0:
        raise ValueError(f"{assay.name}: charge closure requires negative {ion}")
    adjustment = closed[ion] - reported.get(ion, 0.0)
    anions = sum(-CHARGE[e] * n for e, n in reported.items() if CHARGE[e] < 0)
    adjustment_eq = abs(CHARGE[ion]) * adjustment
    return ChargeClosure(
        balancing_ion=ion,
        balancing_ion_reported=ion in reported,
        reported_mol_l=reported,
        closed_mol_l=closed,
        cation_eq_l=sum(CHARGE[e] * n for e, n in closed.items() if CHARGE[e] > 0),
        anion_eq_l=sum(-CHARGE[e] * n for e, n in closed.items() if CHARGE[e] < 0),
        adjustment_mol_l=adjustment,
        adjustment_percent_anion_eq=100 * adjustment_eq / anions if anions else None,
        excluded={e: assay.state(e) for e in ANALYTES if assay.state(e) != MEASURED},
    )


def _raw_record(assay, closure):
    omitted = list(closure.excluded)
    labels = [
        (
            f"{e}: below detection (<{assay.below_detection[e]:g})"
            if state == BELOW_DETECTION
            else f"{e}: not reported"
        )
        for e, state in closure.excluded.items()
    ]
    if assay.ph is None:
        omitted.append("pH")
        labels.append("pH: not reported")
    if closure.large:
        labels.append("large charge-closure adjustment")
    if assay.water_kg_per_l is None:
        labels.append("water mass unavailable: SG or TDS not reported")
    result = {
        "name": assay.name,
        "source_locator": assay.source.locator if assay.source else None,
        "source_row": assay.source.row if assay.source else None,
        "printed_mg_l": dict(assay.ions_mg_l),
        "dic_mg_c_l": assay.dic_mg_c_l,
        "measured_pH": assay.ph,
        "water_kg": assay.water_kg_per_l,
        "tds_mg_l": assay.tds_mg_l,
        "mol": dict(closure.closed_mol_l),
        "omitted": omitted,
        "labels": labels,
        "pH": PROCESS_PH,
        "pH_basis": "process assumption, not measured feed pH",
        "divalent_scale": 1.0,
        "charge_closure_mol_l": closure.adjustment_mol_l,
        "charge_closure_percent_anion_eq": closure.adjustment_percent_anion_eq,
        "ca_mg_li_mass_ratio": (
            (assay.ions_mg_l["Ca"] + assay.ions_mg_l["Mg"]) / assay.ions_mg_l["Li"]
            if assay.ions_mg_l["Li"]
            else None
        ),
        "assay": assay,
        "charge_closure": closure,
    }
    if assay.temperature_c is not None:
        result["T_C"] = assay.temperature_c
    return result


def raw_feed(name, scale=1.0, *, lithium_scale=1.0, reference_cations=None):
    """Convert a retained site assay and apply any requested model-basis changes."""
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Ca/Mg scale must be finite and nonnegative")
    if not math.isfinite(lithium_scale) or lithium_scale < 0:
        raise ValueError("Lithium scale must be finite and nonnegative")
    assay = site_assay(name)
    identity = assay.source.sample_id
    missing = [e for e in REQUIRED if assay.state(e) != MEASURED]
    if missing:
        raise ValueError(
            f'USGS ID {identity}: missing required analytes: {", ".join(missing)}'
        )
    raw = _raw_record(assay, charge_closure(assay))
    mol = raw["mol"]
    for e, n in (reference_cations or {}).items():
        if e not in mol or CHARGE[e] <= 0 or not math.isfinite(n) or n < 0:
            raise ValueError(
                "reference conversions require reported finite nonnegative cations"
            )
        mol["Cl"] += CHARGE[e] * (n - mol[e])
        mol[e] = n
    for e in ("Ca", "Mg"):
        original = mol[e]
        mol[e] *= scale
        mol["Cl"] += 2 * (mol[e] - original)
    if mol["Cl"] < 0:
        raise ValueError(
            f"USGS ID {identity}: Ca/Mg scaling requires negative chloride"
        )
    if raw["ca_mg_li_mass_ratio"] is not None:
        raw["ca_mg_li_mass_ratio"] *= scale
    raw["divalent_scale"] = scale
    original_li = mol["Li"]
    mol["Li"] *= lithium_scale
    mol["Cl"] += mol["Li"] - original_li
    if lithium_scale != 1.0:
        raw["lithium_scale"] = lithium_scale
        raw["li_mg_per_raw_l"] = mol["Li"] * MOLAR_MASS["Li"] * 1000
        raw["ca_mg_li_mass_ratio"] = (
            sum(mol[e] * MOLAR_MASS[e] for e in ("Ca", "Mg"))
            / (mol["Li"] * MOLAR_MASS["Li"])
            if mol["Li"]
            else None
        )
    return raw
