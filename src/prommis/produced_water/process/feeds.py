#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""records and feed quantities only; no equilibrium or process model is built."""

import json
import math
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from prommis.produced_water.extraction import d2ehdtpa_buphen_accounts as accounts
from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process import design
from prommis.produced_water.process import waters as brines
from prommis.produced_water.process.preconcentration_screening import (
    WATER,
    CarbonateBasis,
    FeedHandoff,
    Liquid,
    prepare_feed,
)
from prommis.produced_water.process.routes import (
    DomainCheck,
    MaterialApplicabilityError,
    RouteAdmission,
    RouteApplicability,
    RouteProjection,
    require_optional,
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
    """Pair each supported aqueous parameterization with its own exchange fit."""
    if solvent not in SOLVENTS:
        raise ValueError(f"Unknown D2EHDTPA solvent: {solvent!r}")
    record = SOLVENTS[solvent]
    resolved_packet = species.resolve_packet(
        solvent,
        record["ion_basis"],
        packet_id=packet_id,
        retained_packet=(retained or {}).get("packet"),
    )
    chemistry = {"packet": resolved_packet}
    if resolved_packet == species.SHARED_AQUEOUS_PACKET:
        chemistry = (retained or design.d2_case()["d2_aqueous"]).copy()
        if ln_k is None:
            ln_k = chemistry["ln_k"]
    elif ln_k is None and resolved_packet == species.FIGIEL_PACKET:
        fit = (
            REPO_ROOT
            / "d2ehdtpa_buphen/results"
            / record["fit_folder"]
            / "fig7_exchange_start0.json"
        )
        ln_k = json.loads(fit.read_text(encoding="utf-8"))["ln_K_Li_Mg_Ca"]
    if ln_k is None:
        raise ValueError(
            f"No packaged fit for {solvent}; supply SolventSystem.ln_K_Li_Mg_Ca or D2Route.ln_K_Li_Mg_Ca"
        )
    if len(ln_k) != 3 or not all(map(math.isfinite, ln_k)):
        raise ValueError("Exchange fit requires three finite Li, Mg and Ca constants")
    return chemistry | {"ln_k": list(ln_k)}


def d2_assumptions(case, overrides):
    """Resolve and validate process and formulation inputs before building units."""
    from prommis.produced_water.process.costing import entrainment_l_per_l

    assumptions = design.case_assumptions(case) | {
        "entrainment_l_per_l": entrainment_l_per_l(case),
        "strip_fractions": accounts.BASIS["strip_fractions"][case],
        "modifier_volume_fractions": accounts.HISTORICAL_OCTANOL_FRACTIONS,
    }
    for key in ("strip_fractions", "modifier_volume_fractions"):
        supplied = overrides.get(key, {})
        if supplied.keys() - assumptions[key].keys():
            raise ValueError(
                f"Unknown {key}: {sorted(supplied.keys() - assumptions[key].keys())}"
            )
        assumptions[key] = assumptions[key] | supplied
    assumptions.update(
        {
            k: v
            for k, v in overrides.items()
            if k not in ("strip_fractions", "modifier_volume_fractions")
        }
    )
    accounts.validate_entrainment(assumptions["entrainment_l_per_l"])
    if any(not 0 <= v <= 1 for v in assumptions["strip_fractions"].values()):
        raise ValueError(
            "Strip transfer fractions must be finite and between zero and one"
        )
    cap = assumptions["strip_hcl_limit_mol_l"]
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("Strip HCl cap must be finite and positive in mol/L")
    fractions = assumptions["modifier_volume_fractions"]
    if not all(0 < v < 1 for v in fractions.values()) or sum(fractions.values()) >= 1:
        raise ValueError(
            "Modifier volume fractions must be finite and positive with total below one"
        )
    return assumptions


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
    if mol["Li"] == 0:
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


class _D2Refusal(MaterialApplicabilityError, accounts.OutsideDomain):
    """Preserve the historical exception for callers of the D2 operating window."""


@dataclass(frozen=True, kw_only=True)
class _BypassLiquid(Liquid):
    component_charge: dict[str, int]
    charge_basis: str


@dataclass(frozen=True, kw_only=True)
class _BypassHandoff(FeedHandoff):
    raw_l_h: float


@dataclass(frozen=True)
class D2Route:
    """Integrated D2EHDTPA/BuPhen recovery on the estimated mixed-inlet lithium basis.

    Modifier overrides use the nominal diluent volume for inventory and losses.
    The equilibrium fit retains its calibrated formulation.
    """

    solvent: str = "D2EHDTPA-Figiel"
    stages: int = 4
    design_range: dict | None = None
    design_point: dict | None = None
    physical_water: bool = False
    packet_id: str | None = None
    ln_K_Li_Mg_Ca: tuple[float, float, float] | None = None
    entrainment_l_per_l: float | None = None
    strip_fractions: dict[str, float] | None = None
    strip_hcl_limit_mol_l: float | None = None
    modifier_volume_fractions: dict[str, float] | None = None
    unit_prices: dict[str, float] | None = None
    case: str = "base"
    replay_mars_hill: bool = False
    name = D2_ROUTE_NAME
    required_analytes = D2_REQUIRED_ANALYTES

    @staticmethod
    def prepare_handoff(feed, raw_l_h):
        """Prepare the charge-closed bypass on the D2 equilibrium basis."""
        if (
            not isinstance(raw_l_h, (float, int))
            or isinstance(raw_l_h, bool)
            or not math.isfinite(raw_l_h)
            or raw_l_h <= 0
        ):
            raise ValueError("D2 bypass requires finite positive raw_l_h")
        handoff = prepare_feed(
            feed,
            raw_l_h,
            temperature_c=species.T - 273.15,
            pressure_pa=species.P,
            carbonate=CarbonateBasis(
                (
                    "dic"
                    if feed.dic_mg_c_l is not None
                    else "closed_hco3" if "HCO3" in feed.ions_mg_l else "unavailable"
                ),
                feed.ph,
                "reported assay" if feed.ph is not None else "not reported",
            ),
        )
        charges = brines.CHARGE | {WATER: 0}
        liquid = _BypassLiquid(
            **(
                vars(handoff.liquid)
                | {
                    "component_charge": {e: charges[e] for e in handoff.liquid.mol_h},
                    "charge_basis": "charge-closed raw assay",
                }
            )
        )
        return _BypassHandoff(
            **(vars(handoff) | {"raw_l_h": raw_l_h, "liquid": liquid})
        )

    def admit(self, handoff):
        """Qualify a live bypass against the closed assay before equipment construction."""
        source = getattr(handoff, "source", None)
        if not isinstance(source, brines.BrineFeed):
            raise MaterialApplicabilityError(
                RouteApplicability(
                    self.name,
                    "unknown",
                    "data_limited",
                    operation="admit",
                    reason="missing raw assay",
                    actual=source,
                    units="mg/L",
                    basis="raw solution",
                    limit=self.required_analytes,
                    evidence=("BrineFeed",),
                    partial_result=handoff,
                )
            )
        applicability, projected = self.screen_feed(source, integrated=True)
        return self._admit(handoff, applicability, projected)

    def _admit(self, handoff, applicability, projected):
        """Check the delivery against the bypass and bind its recovery inputs."""
        applicability.require_admissible()
        raw_l_h = RouteAdmission.raw_rate(handoff, applicability)
        reference = self.prepare_handoff(handoff.source, raw_l_h)
        liquid = getattr(handoff, "liquid", None)
        for quantity, units in (
            ("closure", "mol/L"),
            ("volume_l_h", "L/h"),
            ("mol_h", "mol/h"),
            ("component_charge", "eq/mol"),
            ("charge_basis", "basis"),
            ("temperature_c", "degC"),
            ("pressure_pa", "Pa"),
            ("density_basis", "basis"),
            ("carbonate", "basis"),
        ):
            if quantity == "closure":
                actual, expected = getattr(handoff, "closure", None), reference.closure
            else:
                actual, expected = getattr(liquid, quantity, None), getattr(
                    reference.liquid, quantity
                )
            if actual != expected:
                raise MaterialApplicabilityError(
                    applicability.refusal(
                        "admit",
                        f"unqualified D2 bypass {quantity}",
                        actual=actual,
                        units=units,
                        basis=reference.liquid.charge_basis,
                        limit=expected,
                        evidence=applicability.evidence,
                        partial_result=handoff,
                        disposition=(
                            "data_limited" if actual is None else "outside_domain"
                        ),
                    )
                )
        evidence = applicability.evidence
        replay = None
        recipe = applicability.details["square_recipe"]
        if self.replay_mars_hill:
            if (
                handoff.source != brines.site_assay("MarsHill")
                or self.case != "base"
                or self.stages != 4
                or self.solvent != "D2EHDTPA-Figiel"
            ):
                raise MaterialApplicabilityError(
                    applicability.refusal(
                        "admit",
                        "Mars Hill replay requires the four-stage Mars Hill base case",
                        actual=(
                            handoff.source.name,
                            self.case,
                            self.stages,
                            self.solvent,
                        ),
                        units="recipe",
                        basis="retained replay",
                        limit=("MarsHill", "base", 4, "D2EHDTPA-Figiel"),
                        evidence=evidence,
                        partial_result=handoff,
                    )
                )
            replay = design.mars_hill_replay()
            recipe = replay["fixed_design"]
            evidence += (design.MARS_HILL_RECORD.name,)
        return RouteAdmission(
            handoff,
            applicability,
            recipe,
            asdict(self),
            evidence,
            {
                "projected": projected,
                "replay": replay,
                "delivered_mol_h": dict(handoff.liquid.mol_h),
            },
        )

    def build(self, model, feed, *, raw_l_h=None, square=False, square_solver=None):
        """Build an admitted delivery or prepare the historical raw-feed bypass."""
        if isinstance(feed, RouteAdmission):
            if raw_l_h is not None:
                raise ValueError("An admission already specifies raw_l_h")
            admission = feed
            admission.require_current(self)
            require_optional("epcsaft")
        else:
            feed = resolve_brine(feed)
            applicability, projected = self.screen_feed(feed, integrated=True)
            if applicability.reasons:
                raise _D2Refusal(applicability)
            require_optional("epcsaft")
            if isinstance(feed, dict):
                assay = feed.get("assay")
                if (
                    assay is None
                    or feed["mol"] != brines.charge_closure(assay).closed_mol_l
                    or feed.get("water_kg") != assay.water_kg_per_l
                ):
                    raise MaterialApplicabilityError(
                        applicability.refusal(
                            "admit",
                            "legacy inventory requires a matching raw assay",
                            actual=feed["mol"],
                            units="mol/L",
                            basis="raw solution",
                            limit=applicability.closure,
                            evidence=("charge closure",),
                            partial_result=feed,
                            disposition=(
                                "data_limited" if assay is None else "outside_domain"
                            ),
                        )
                    )
                feed = assay
            handoff = self.prepare_handoff(feed, raw_l_h)
            admission = self._admit(handoff, applicability, projected)
        applicability = admission.applicability
        if applicability.disposition == "exploratory":
            warnings.warn(
                "The selected stage count or design range extends beyond the calibrated "
                "D2EHDTPA/BuPhen range. The resulting plant estimates are exploratory.",
                UserWarning,
                stacklevel=3,
            )
        from prommis.produced_water.extraction.d2ehdtpa_buphen_route import build

        return build(self, model, admission, square=square, square_solver=square_solver)

    def _project_record(self, raw, candidate, chemistry=None):
        packet = (
            chemistry["packet"]
            if chemistry is not None
            else species.resolve_packet(
                self.solvent,
                SOLVENTS[self.solvent]["ion_basis"],
                packet_id=self.packet_id,
                retained_packet=(
                    candidate["d2_aqueous"]["packet"]
                    if self.solvent == candidate["solvent"]
                    else None
                ),
            )
        )
        result = extraction_feed(
            raw, self.solvent, physical_water=self.physical_water, packet_id=packet
        )
        if chemistry is not None:
            projection = result["route_projection"]
            result["route_projection"] = replace(
                projection,
                calibration=projection.calibration
                | {
                    "ln_K_Li_Mg_Ca": tuple(chemistry["ln_k"]),
                },
            )
        return result

    def project(self, feed):
        """Return the D2 equilibrium inventory and its changes from the physical feed."""
        feed = resolve_brine(feed)
        if gaps := required_analyte_gaps(feed):
            raise accounts.OutsideDomain(missing_analyte_diagnostic(gaps))
        if isinstance(feed, brines.BrineFeed) and feed.ions_mg_l.get("Li") == 0:
            accounts.extractor_inlet_lithium(
                0, accounts.CALIBRATED_RANGE, recycled_li_fraction=0.0
            )
        raw = feed.to_raw_feed() if isinstance(feed, brines.BrineFeed) else feed
        return self._project_record(raw, design.d2_case())["route_projection"]

    def screen(self, feed):
        """Screen within calibrated stage counts and any explicit range override."""
        result, _ = self.screen_feed(feed)
        return result

    def screen_feed(self, feed, *, integrated=False):
        """Return applicability and the same projection record used for construction."""
        feed = resolve_brine(feed)
        assay = feed if isinstance(feed, brines.BrineFeed) else feed.get("assay")
        candidate = design.d2_case()
        overrides = candidate["process_assumptions"] | {
            key: getattr(self, key)
            for key in (
                "entrainment_l_per_l",
                "strip_fractions",
                "strip_hcl_limit_mol_l",
                "modifier_volume_fractions",
            )
            if getattr(self, key) is not None
        }
        assumptions = d2_assumptions(self.case, overrides)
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
            unsupported = feed.ions_mg_l.keys() - (
                brines.CHARGE.keys() & brines.MOLAR_MASS.keys()
            )
            gaps.update({e: "unknown_charge_or_mass" for e in sorted(unsupported)})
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
            li = (
                0.0
                if isinstance(feed, brines.BrineFeed) and li == 0
                else raw["mol"]["Li"]
            )
            diagnostic = stage_diagnostic
            if diagnostic is None:
                try:
                    recipe = accounts.square_recipe(
                        li, limits, self.stages, design_point=self.design_point
                    )
                except accounts.OutsideDomain as exc:
                    diagnostic = str(exc)
            disposition = "outside_domain" if diagnostic else "inside_domain"

        if recipe is not None and self.physical_water and props.get("water_kg") is None:
            diagnostic = "Physical extraction water requires a measured water mass"
            disposition = "data_limited"
            recipe = None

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
            chemistry = None
            if recipe is not None:
                chemistry = extraction_chemistry(
                    self.solvent,
                    retained=(
                        candidate["d2_aqueous"]
                        if self.solvent == candidate["solvent"]
                        else None
                    ),
                    ln_k=self.ln_K_Li_Mg_Ca,
                    packet_id=self.packet_id,
                )
            projection_record = self._project_record(raw, candidate, chemistry)
            projection_record.update(
                recovery_chemistry=chemistry,
                recovery_assumptions=assumptions,
                recovery_design_range=limits,
            )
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
        evidence = ("mars_hill/d2_case.json",)
        if projection_record is not None:
            calibration = projection_record["route_projection"].calibration
            evidence += (calibration["packet_id"] or calibration["package"],)
        assessment = RouteApplicability(
            route=self.name,
            feed=assay.name if assay is not None else props.get("name") or "custom",
            disposition=disposition,
            reasons=(),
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
            evidence=evidence,
        )
        if diagnostic:
            if gaps:
                actual, unit, basis, limit = (
                    gaps,
                    "reporting state",
                    "raw assay",
                    self.required_analytes,
                )
            elif stage_diagnostic or self.stages not in limits["stages"]:
                actual, unit, basis, limit = (
                    self.stages,
                    "count",
                    "extraction stages",
                    tuple(limits["stages"]),
                )
            elif disposition == "data_limited":
                actual, unit, basis, limit = (
                    None,
                    "kg/L",
                    "physical water",
                    "positive water mass",
                )
            elif self.design_point:
                actual, unit, basis, limit = (
                    self.design_point,
                    "recipe",
                    "D2 design point",
                    limits,
                )
            else:
                actual, unit, basis, limit = (
                    details["fresh_li_mg_l"],
                    "mg/L",
                    "fresh lithium",
                    details["adjustable"]["fresh_mg_l"],
                )
            assessment = assessment.refusal(
                "screen",
                diagnostic,
                actual=actual,
                units=unit,
                basis=basis,
                limit=limit,
                evidence=evidence,
                partial_result=assessment.projection,
                disposition=disposition,
            )
        return assessment, projection_record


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
