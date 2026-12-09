#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""records and feed quantities only; no equilibrium or process model is built."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass

from prommis.produced_water.extraction import d2ehdtpa_buphen_accounts as accounts
from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process import design
from prommis.produced_water.process import waters as brines
from prommis.produced_water.process.routes import (
    DomainCheck,
    RouteApplicability,
    RouteProjection,
)
from prommis.produced_water.thermodynamics import d2ehdtpa_buphen_species as species

CASES = ("base", "optimistic")
D2_ROUTE_NAME = "D2EHDTPA/BuPhen SX"
D2_REQUIRED_ANALYTES = ("Li", "Na", "Ca", "Mg")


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
        # The retained design starts every solve; O/A 1.25 at Mars Hill.
        "fixed": {"B": 1.0, "S": 1.2, "O_A": 1.0, "Sr_decade": 0.0},
        "site_fixed": {"MarsHill": {"O_A": 1.25}},
        # design range, released by BuPhen M, site ratio per feed Li, O/A; organic sites M.
        "bounds": accounts.CALIBRATED_RANGE["bounds"],
        "sites_mol_l": accounts.CALIBRATED_RANGE["sites_mol_l"],
        "li_target": 0.95,
        "sodium_limit": None,
    },
}
SOLVENTS = {
    "D2EHDTPA-Held": {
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
        "fit_folder": "",
        **D2_PROCESS,  # under d2ehdtpa_buphen.ANALYSIS
    },
    "D2EHDTPA-Figiel": {
        "labels": [
            "provisional conditional basis",
            "binary salts only; Sr counted as Ca",
            "Na and formulation transfer not supported (F2)",
        ],
        "name": "D2EHDTPA/BuPhen, Figiel ion parameters",
        "cell_id": {
            "extraction_only": "D2Figiel_{site}",
            "full_process": "D2Figiel_{site}_full_process_{case}",
        },
        "ion_basis": "packet",
        "fit_folder": "conditional_figiel_packet",
        **D2_PROCESS,
    },
}

SCOPES = ("extraction_only", "full_process")


def extraction_chemistry(solvent, *, retained=None, ln_k=None, packet_id=None):
    """Resolve the selected ion basis and its source constants before overrides."""
    if solvent not in SOLVENTS:
        raise ValueError(f"Unknown D2EHDTPA solvent: {solvent!r}")
    record = SOLVENTS[solvent]
    chemistry = dict(retained or {})
    resolved_packet = species.resolve_packet(
        solvent,
        record["ion_basis"],
        packet_id=packet_id,
        retained_packet=chemistry.get("packet"),
    )
    if ln_k is None and "ln_k" not in chemistry:
        fit = (
            REPO_ROOT
            / "d2ehdtpa_buphen/results"
            / record["fit_folder"]
            / "fig7_exchange_start0.json"
        )
        try:
            ln_k = json.loads(fit.read_text())["ln_K_Li_Mg_Ca"]
        except FileNotFoundError as exc:
            raise ValueError(
                f"No packaged fit for {solvent}; supply SolventSystem.ln_K_Li_Mg_Ca"
            ) from exc
    if ln_k is not None:
        chemistry["ln_k"] = list(ln_k)
    if packet_id is not None and packet_id != chemistry.get("packet"):
        chemistry.pop("packet_path", None)
        chemistry.pop("packet_sha256", None)
    chemistry["packet"] = resolved_packet
    return chemistry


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


def unrepresented_ions(brine):
    """Reported ions outside the extraction model, in mol/mol fresh lithium."""
    mol = brine["mol"]
    return {
        ion: amount / mol["Li"]
        for ion, amount in mol.items()
        if amount > 0 and ion not in SPECIES_LABELS.values()
    }


def extraction_water_basis(brine, *, physical_water=False):
    """Return the water inventory used by equilibrium per litre of raw brine."""
    if not physical_water:
        return "nominal calibration", brines.NOMINAL_WATER_MOL_L
    mass = brine.get("water_kg")
    if mass is None or not math.isfinite(mass) or mass <= 0:
        raise ValueError(
            "Physical extraction water requires positive water_kg_per_l or site SG and TDS"
        )
    return "physical assay", mass / brines.WATER_MOLAR_MASS_KG


def resolve_brine(brine):
    """Resolve sites and mg/L inputs while preserving legacy mol/L records."""
    if isinstance(brine, str):
        return brines.site_assay(brine)
    if isinstance(brine, brines.BrineFeed):
        return brine
    if isinstance(brine, dict):
        if "mol" in brine:
            return brine
        return brines.BrineFeed("custom", brine)
    raise TypeError(f"Unsupported brine specification: {type(brine).__name__}")


def required_analyte_gaps(feed):
    """Identify missing or censored assays before charge closure or projection."""
    assay = feed if isinstance(feed, brines.BrineFeed) else feed.get("assay")
    if assay is not None:
        return {
            e: assay.state(e)
            for e in D2_REQUIRED_ANALYTES
            if assay.state(e) != brines.MEASURED
        }
    return {
        e: brines.NOT_REPORTED for e in D2_REQUIRED_ANALYTES if e not in feed["mol"]
    }


def missing_analyte_diagnostic(gaps):
    states = ", ".join(f"{e} ({state.replace('_', ' ')})" for e, state in gaps.items())
    return f"D2EHDTPA/BuPhen requires measured analytes: {states}"


def _validate_molar_inventory(inventory):
    if any(not math.isfinite(n) or n < 0 for n in inventory.values()):
        raise ValueError("physical feed must be finite and nonnegative")


def _inventory_change(before, after):
    return {
        e: after.get(e, 0.0) - before.get(e, 0.0) for e in before.keys() | after.keys()
    }


def extraction_feed(
    brine,
    solvent,
    scope="extraction_only",
    *,
    process_pH=brines.PROCESS_PH,
    synthetic_softened=False,
    physical_water=False,
    packet_id=None,
):
    """Physical, conditioned and equilibrium inventories per litre of raw brine."""
    record = SOLVENTS[solvent]
    if scope not in SCOPES:
        raise ValueError(f"Unknown extraction scope {scope!r}")
    if not math.isfinite(process_pH):
        raise ValueError("process pH must be finite")
    mol = brine["mol"]
    _validate_molar_inventory(mol)
    if "Li" not in mol:
        raise accounts.OutsideDomain(
            missing_analyte_diagnostic({"Li": brines.NOT_REPORTED})
        )
    closure = brine.get("charge_closure")
    reported_li = closure.reported_mol_l.get("Li") if closure is not None else None
    if mol["Li"] == 0 or reported_li == 0:
        accounts.extractor_inlet_lithium(
            0, accounts.CALIBRATED_RANGE, recycled_li_fraction=0.0
        )
    water_basis, water_mol_l = extraction_water_basis(
        brine, physical_water=physical_water
    )
    mass = brine.get("water_kg")
    physical = dict(mol)
    if mass is not None:
        physical["water"] = mass / brines.WATER_MOLAR_MASS_KG
    _validate_molar_inventory(physical)

    removed, acid, conditioning = {}, {}, {}
    feed_inventory = physical
    if synthetic_softened:
        softened = {e: mol[e] for e in ("Li", "Na", "K") if e in mol}
        softened["Cl"] = sum(softened.values())
        softening = _inventory_change(mol, softened)
        acid = {"H": 10**-process_pH, "Cl": 10**-process_pH}
        # Match the retained Li, Na, K, H summation order for the teaching inventory.
        feed_inventory = softened | {
            "water": water_mol_l,
            "H": acid["H"],
            "Cl": softened["Cl"] + acid["Cl"],
        }
        conditioning = {
            "softening": {e: n for e, n in softening.items() if n},
            "acid": acid,
        }
        removed = {e: mol.get(e, 0) for e in ("Mg", "Ca", "Sr", "Ba")}
        removed["Cl"] = 2 * sum(removed.values())

    cations = {e: feed_inventory.get(e, 0.0) for e in species.ION if e != "Cl"}
    if synthetic_softened:
        cations["K"] = 0.0
    lumped = {}
    if record["ion_basis"] == "packet":
        if cations["Sr"] > 0:
            lumped["Sr"] = "Ca"
        cations = species.lumped_feed(cations)
    aqueous = species.aqueous_feed(cations, water_mol_l=water_mol_l)
    model = {SPECIES_LABELS[e]: n for e, n in aqueous.items()}
    adjustment = _inventory_change(physical, model)
    if "water" not in physical:
        adjustment.pop("water")

    labels = [*brine.get("labels", ()), *record["labels"]]
    labels.extend(
        f"{ion}: {ratio:.4g} mol/mol Li outside the extraction model"
        for ion, ratio in unrepresented_ions(brine).items()
    )
    quantities = (
        ("projected Li", model["Li"], "mol/L aqueous"),
        ("projected Na", model["Na"], "mol/L aqueous"),
        ("process pH", process_pH, "dimensionless"),
    )
    for quantity, value, unit in quantities:
        labels.append(
            f"{quantity} = {value:.17g} {unit}: physical calibration coverage unverified for arbitrary brine"
        )
    labels.append(
        f"process pH = {process_pH:.17g} dimensionless: H/pH not represented by "
        "existing feed chemistry"
    )
    labels.append(
        "changed model input: raw-brine source/mass basis; physical feed and model feed are tracked separately"
    )
    packet_id = species.resolve_packet(
        solvent, record["ion_basis"], packet_id=packet_id
    )
    domain, pressure_bounds = species.packet_pressure_domain(packet_id)
    if (
        pressure_bounds is not None
        and not pressure_bounds[0] <= species.P <= pressure_bounds[1]
    ):
        labels.append(
            f"Equilibrium pressure {species.P:,.0f} Pa is outside the packet domain "
            f"{domain} ({pressure_bounds[0]:,.0f}–{pressure_bounds[1]:,.0f} Pa)."
        )
    result = {
        "basis": "mol per raw litre",
        "physical_feed": physical,
        "model_feed": model,
        "model_composition_adjustment": adjustment,
        "removed_at_no_cost": removed,
        "assumed_conditioning_input_mol_per_raw_l": acid,
        "synthetic_softened": synthetic_softened,
        "dropped_components": (
            ["Br", "SO4", "B", "H2S", "Fe", "Mn", "Zn", "NPOC"]
            if synthetic_softened
            else []
        ),
        "water_mass_basis": water_basis,
        "water_mol_l": water_mol_l,
        "process_pH": process_pH,
        "pH_basis": "process assumption; H/pH is not represented by the existing D2EHDTPA feed model",
        "labels": labels,
        "raw_brine": brine,
    }
    if synthetic_softened:
        result["conditioned_feed"] = feed_inventory
    result["route_projection"] = RouteProjection(
        route=D2_ROUTE_NAME,
        basis=result["basis"],
        feed_mol_l=mol,
        feed_water_mol_l=physical.get("water"),
        model_mol_l=model,
        adjustment_mol_l=adjustment,
        lumped=lumped,
        omitted=tuple(e for e in mol if e not in model and e not in lumped),
        assumed_absent=tuple(e for e in cations if e not in mol),
        conditioning=conditioning,
        water_basis=result["water_mass_basis"],
        calibration={
            "package": record["ion_basis"],
            "packet_id": packet_id,
            "temperature_K": species.T,
            "pressure_Pa": species.P,
            "packet_pressure_bounds_Pa": pressure_bounds,
            "packet_pressure_domain": domain,
        },
        process_ph=result["process_pH"],
        process_ph_basis=result["pH_basis"],
        notes=tuple(labels),
    )
    return result


def _retained_candidate():
    return design.selected_plants()["MarsHill", "all_data"][1]["candidate"]


@dataclass(frozen=True)
class D2Route:
    """D2EHDTPA/BuPhen screening on the estimated mixed-inlet lithium basis."""

    solvent: str = "D2EHDTPA-Figiel"
    stages: int = 4
    design_range: dict | None = None
    design_point: dict | None = None
    physical_water: bool = False
    packet_id: str | None = None
    name = D2_ROUTE_NAME
    required_analytes = D2_REQUIRED_ANALYTES

    def _project_record(self, raw, candidate):
        packet = species.resolve_packet(
            self.solvent,
            SOLVENTS[self.solvent]["ion_basis"],
            packet_id=self.packet_id,
            retained_packet=(
                candidate["d2_aqueous"]["packet"]
                if self.solvent == candidate["solvent"]
                else None
            ),
        )
        return extraction_feed(
            raw, self.solvent, physical_water=self.physical_water, packet_id=packet
        )

    def project(self, feed):
        """Return the D2 equilibrium inventory and its changes from the physical feed."""
        feed = resolve_brine(feed)
        if gaps := required_analyte_gaps(feed):
            raise accounts.OutsideDomain(missing_analyte_diagnostic(gaps))
        raw = feed.to_raw_feed() if isinstance(feed, brines.BrineFeed) else feed
        return self._project_record(raw, _retained_candidate())["route_projection"]

    def screen(self, feed):
        """Screen within calibrated stage counts and any explicit range override."""
        result, _ = self.screen_feed(feed)
        return result

    def screen_feed(self, feed, *, integrated=False):
        """Return applicability and the same projection record used for construction."""
        feed = resolve_brine(feed)
        assay = feed if isinstance(feed, brines.BrineFeed) else feed.get("assay")
        candidate = _retained_candidate()
        retained = candidate["design_range"]
        calibrated = accounts.CALIBRATED_RANGE | {
            "strip_aqueous_to_organic_bounds": retained[
                "strip_aqueous_to_organic_bounds"
            ]
        }
        stage_diagnostic = None
        try:
            accounts.validate_stage_count(self.stages)
        except accounts.OutsideDomain as exc:
            stage_diagnostic = str(exc)
        # Preserve explicitly requested counts in the retained integrated grid.
        baseline = calibrated
        if (
            stage_diagnostic is None
            and integrated
            and self.stages in retained["stages"]
        ):
            baseline = calibrated | {"stages": retained["stages"]}
        limits = accounts.merge_design_range(baseline, self.design_range)
        gaps = required_analyte_gaps(feed)
        raw, projection_record, closure, recipe = None, None, None, None
        if isinstance(feed, brines.BrineFeed):
            props = {
                "name": feed.name,
                "tds_mg_l": feed.tds_mg_l,
                "water_kg": feed.water_kg_per_l,
            }
            li_mg = feed.ions_mg_l.get("Li")
            li = li_mg / 1000.0 / brines.MOLAR_MASS["Li"] if li_mg is not None else None
        else:
            props = feed
            _validate_molar_inventory(feed["mol"])
            li = feed["mol"].get("Li")
        if "Li" in gaps:
            li = None
        if gaps:
            diagnostic = missing_analyte_diagnostic(gaps)
            disposition = "data_limited"
        else:
            raw = feed.to_raw_feed() if isinstance(feed, brines.BrineFeed) else feed
            closure = raw.get("charge_closure")
            reported_li = (
                closure.reported_mol_l.get("Li") if closure is not None else None
            )
            if li != 0 and reported_li != 0:
                li = raw["mol"]["Li"]
            else:
                li = 0.0
            diagnostic = stage_diagnostic
            if diagnostic is None:
                try:
                    recipe = accounts.square_recipe(
                        li, limits, self.stages, design_point=self.design_point
                    )
                except accounts.OutsideDomain as exc:
                    diagnostic = str(exc)
            disposition = "outside_domain" if diagnostic else "inside_domain"

        extrapolated = recipe is not None and _expanded_design(
            self.stages, self.design_range, limits, calibrated
        )
        if extrapolated:
            disposition = "exploratory"
        limits_notes = list((raw if raw is not None else props).get("labels", ()))
        if props.get("water_kg") is None and not any(
            "water mass unavailable" in label for label in limits_notes
        ):
            limits_notes.append(
                "water mass unavailable: supply water_kg_per_l or site SG and TDS"
            )
        mass_ratio = (
            sum(raw["mol"][e] * brines.MOLAR_MASS[e] for e in ("Ca", "Mg"))
            / (li * brines.MOLAR_MASS["Li"])
            if raw is not None and li
            else None
        )
        water_basis, water_mol_l = None, None
        if (
            recipe is not None
            or not self.physical_water
            or props.get("water_kg") is not None
        ):
            water_basis, water_mol_l = extraction_water_basis(
                props, physical_water=self.physical_water
            )
        if raw is not None and li > 0 and water_mol_l is not None:
            projection_record = self._project_record(raw, candidate)
            limits_notes.extend(projection_record["labels"])

        recycle = accounts.internal_organic_recycle_assumed(
            recipe["O_A"] if recipe is not None else None
        )
        details = _operating_details(li, limits, recipe) | {
            "name": props.get("name"),
            "tds_mg_l": props.get("tds_mg_l"),
            "water_mass_basis": water_basis,
            "water_mol_l": water_mol_l,
            "ca_mg_li_mass_ratio": mass_ratio,
            "unrepresented_ions_mol_per_mol_li": (
                unrepresented_ions(raw) if raw is not None and li else {}
            ),
            "internal_organic_recycle_assumed": recycle,
            "design_range_extrapolated": extrapolated,
            "diagnostic": diagnostic,
        }
        return (
            RouteApplicability(
                route=self.name,
                feed=assay.name if assay is not None else props.get("name") or "custom",
                disposition=disposition,
                reasons=(diagnostic,) if diagnostic else (),
                limitations=tuple(dict.fromkeys(limits_notes)),
                checks=_domain_checks(details, self.stages, calibrated, limits),
                missing_analytes=tuple(gaps),
                assumptions={"internal_organic_recycle_assumed": recycle},
                closure=closure,
                projection=(
                    projection_record["route_projection"]
                    if projection_record is not None
                    else None
                ),
                details=details,
            ),
            projection_record,
        )


def _expanded_design(stages, override, limits, calibrated):
    return (
        stages not in calibrated["stages"]
        or bool(set((override or {}).get("stages", ())) - set(calibrated["stages"]))
        or any(
            lo < old_lo or hi > old_hi
            for (lo, hi), (old_lo, old_hi) in (
                (limits["sites_mol_l"], calibrated["sites_mol_l"]),
                (
                    limits["strip_aqueous_to_organic_bounds"],
                    calibrated["strip_aqueous_to_organic_bounds"],
                ),
                *(
                    (limits["bounds"][k], old)
                    for k, old in calibrated["bounds"].items()
                ),
            )
        )
    )


def _operating_details(li, limits, recipe):
    mass = 1000 * brines.MOLAR_MASS["Li"]
    window = accounts.operating_limits(limits)
    for band in window.values():
        band["inlet_mg_l"] = tuple(n * mass for n in band["inlet_mol_l"])
        band["fresh_mg_l"] = tuple(n * mass for n in band["fresh_mol_l"])
    inlet = None if li is None else li / (1 - accounts.RECYCLED_LI_FRACTION)
    sites = None if recipe is None else inlet * recipe["S"] / recipe["O_A"]
    exp_low, exp_high = accounts.EXPERIMENTAL_SITES_MOL_L
    return window | {
        "fresh_li_mg_l": None if li is None else li * mass,
        "estimated_inlet_li_mg_l": None if inlet is None else inlet * mass,
        "square_recipe": recipe,
        "estimated_sites_mol_l": sites,
        "experimental_sites_mol_l": accounts.EXPERIMENTAL_SITES_MOL_L,
        "inside_experimental_sites": sites is not None and exp_low <= sites <= exp_high,
    }


def _domain_checks(details, stages, calibrated, limits):
    adjustable = details["adjustable"]
    recipe = details["square_recipe"] or {}
    stage_counts = tuple(calibrated["stages"])
    checks = [
        DomainCheck(
            "extractor inlet Li",
            details["estimated_inlet_li_mg_l"],
            *adjustable["inlet_mg_l"],
            "mg/L",
            "adjustable site-supply window",
        ),
        DomainCheck(
            "fresh Li",
            details["fresh_li_mg_l"],
            *adjustable["fresh_mg_l"],
            "mg/L",
            f"adjustable site supply with {accounts.RECYCLED_LI_FRACTION:.1%} recycled inlet Li",
        ),
        DomainCheck(
            "organic sites",
            details["estimated_sites_mol_l"],
            *calibrated["sites_mol_l"],
            "mol/L organic",
            "D2 calibration",
        ),
        DomainCheck(
            "stages",
            stages,
            min(stage_counts),
            max(stage_counts),
            "count",
            "D2 calibration",
            permitted=stage_counts,
        ),
        *(
            DomainCheck(
                k, recipe.get(k), *calibrated["bounds"][k], unit, "D2 calibration"
            )
            for k, unit in (("B", "mol/L organic"), ("O_A", "L/L"), ("S", "mol/mol Li"))
        ),
    ]
    permitted = tuple(limits["stages"])
    if permitted != stage_counts:
        checks.append(
            DomainCheck(
                "permitted stages",
                stages,
                min(permitted) if permitted else None,
                max(permitted) if permitted else None,
                "count",
                "effective design range",
                permitted=permitted,
            )
        )
    return tuple(checks)
