#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Evidence-gated recovery route for a qualified chloride eluate."""

from dataclasses import asdict, dataclass, replace
from math import isclose, isfinite
from typing import TYPE_CHECKING

from pyomo.environ import is_fixed
from pyomo.environ import units as u
from pyomo.environ import value

from prommis.produced_water.extraction.adsorption_ledger import (
    BALANCE_TOL,
    CHLORIDE_SPECIES,
    REQUIRED_CUT,
    Cycle,
    DutyRecipe,
)
from prommis.produced_water.process.design import case_assumptions
from prommis.produced_water.process.plant_duties import UTILITY_UNITS
from prommis.produced_water.process.preconcentration_screening import ASSAY_CHARGE
from prommis.produced_water.process.routes import (
    FirstFill,
    LiquorState,
    MaterialApplicabilityError,
    Purchase,
    RecoveryBuild,
    RecoveryCosting,
    RouteAdmission,
    RouteApplicability,
    RouteProjection,
    SideStream,
    UtilityDuty,
)
from prommis.produced_water.process.waters import (
    ANALYTES,
    MEASURED,
    MOLAR_MASS,
    WATER_MOLAR_MASS_KG,
    charge_closure,
)
from prommis.produced_water.process.whole_process import qualify_liquor

if TYPE_CHECKING:
    from prommis.produced_water.process.waters import BrineFeed

TRANSFER_GAPS = (
    "Missing recipe-matched competitive loading evidence on the delivered brine",
    "Missing recipe-matched elution and impurity-transfer evidence on the delivered brine",
)


@dataclass(frozen=True)
class AdsorptionIXRoute:
    """Admit only a closed cycle with evidence for this assay and receiver."""

    name: str = "Adsorption/Li-IX"
    cycle: Cycle | None = None
    collected: str = "eluate"
    matched_feed: "BrineFeed | None" = None
    duty_recipe: DutyRecipe | None = None
    limitations: tuple[str, ...] = ()
    evidence_gaps: tuple[str, ...] = ()
    known_incompatibilities: tuple[str, ...] = ()
    loading_evidence_ids: tuple[str, ...] = ()
    elution_transfer_evidence_ids: tuple[str, ...] = ()
    formulation_id: str | None = None
    recipe_id: str | None = None
    validation_record: dict | None = None
    required_analytes = ANALYTES

    def __post_init__(self):
        for ids in (self.loading_evidence_ids, self.elution_transfer_evidence_ids):
            if not isinstance(ids, tuple) or any(
                not isinstance(key, str) or not key.strip() for key in ids
            ):
                raise ValueError("Evidence IDs must be tuples of nonblank strings")

    @property
    def conditioning_options(self):
        """Use the declared loading pressure for the raw bypass."""
        inlet = self.cycle.stages[0].inlets.get("raw_feed") if self.cycle else None
        return {"pressure_pa": inlet.inventory.pressure_pa} if inlet else {}

    def _assess(self, feed, *, raw_l_h, delivery=None):
        assay_label = "Raw assay" if delivery is None else "Delivered assay"
        missing = [e for e in self.required_analytes if feed.state(e) != MEASURED]
        gaps = [f"{assay_label} {e}: {feed.state(e)}" for e in missing]
        outside = list(self.known_incompatibilities)
        cut_gaps = []
        delivered_l_h = raw_l_h if delivery is None else delivery.volume_l_h
        if delivered_l_h is None:
            gaps.append("Delivered assay solution volume is unquantified")
        if delivery is not None and delivery.pressure_pa is None:
            gaps.append("Delivered assay pressure is unquantified")
        if feed.water_kg_per_l is None:
            gaps.append(f"{assay_label} solvent water is unavailable")
            missing.append("water")
        elif not isfinite(feed.water_kg_per_l) or feed.water_kg_per_l <= 0:
            outside.append(f"{assay_label} solvent water must be finite and positive")
        closure = None
        try:
            closure = charge_closure(feed)
        except (KeyError, ValueError) as error:
            gaps.append(f"Computational charge adjustment unavailable: {error}")

        raw = closure.reported_mol_l if closure else {}
        hco3 = feed.ions_mg_l.get("HCO3", 0.0) / 1000 / MOLAR_MASS["HCO3"]
        dic = (feed.dic_mg_c_l or 0.0) / 1000 / MOLAR_MASS["C"]
        if hco3 and (not dic or hco3 > dic + BALANCE_TOL):
            gaps.append(
                "Reported HCO3 carbon exceeds or lacks reported DIC; total inorganic C is unresolved"
            )

        details = {
            "raw_assay": asdict(feed),
            "analyte_states": {e: feed.state(e) for e in self.required_analytes},
            "source": feed.source.locator if feed.source else None,
            "reported_mol_per_raw_l": dict(closure.reported_mol_l) if closure else None,
            "signed_computational_adjustment_mol_per_raw_l": (
                closure.adjustment_mol_l if closure else None
            ),
            "carbon_basis": "Reported DIC includes HCO3 carbon; no unreported DIC is inferred",
        }
        liquor = projection = rates = None
        checks = ()
        matched = self.matched_feed is not None and feed == self.matched_feed
        if delivery is not None:
            matched = not gaps and self._matches_delivery(feed, delivery, raw)
        if self.cycle is None and (feed.ph is None or not isfinite(feed.ph)):
            gaps.append(f"{assay_label} pH is unquantified")
        if feed.temperature_c is None or not isfinite(feed.temperature_c):
            gaps.append(f"{assay_label} temperature is unquantified")
        matched = matched and not gaps
        if self.cycle:
            cut_gaps.extend(self.cycle.recipe_gaps(self.collected))
            inlet = self.cycle.stages[0].inlets.get("raw_feed")
            ph_gap = _feed_ph_gap(inlet, feed.ph, assay_label)
            if ph_gap:
                cut_gaps.append(ph_gap)
                matched = False
            if inlet is None:
                cut_gaps.append(
                    f"{self.cycle.basis}: raw_feed loading inventory is unquantified"
                )
                matched = False
            elif inlet.inventory.pressure_pa is None:
                cut_gaps.append("Missing loading pressure")
                matched = False
            elif matched:
                reported = {e: raw[e] for e in REQUIRED_CUT if e in raw} | {"C": dic}
                if inlet.inventory.water_kg is None or any(
                    inlet.inventory.amount(e) is None for e in reported
                ):
                    cut_gaps.append("Incomplete raw_feed loading inventory")
                    matched = False
                else:
                    mismatches = _feed_mismatches(
                        inlet.inventory, self.cycle.raw_l, reported, feed, delivery
                    )
                    if mismatches:
                        outside.append(
                            f'Cycle fresh feed differs from reported assay: {", ".join(mismatches)}'
                        )
                        matched = False
        loading = matched and bool(self.loading_evidence_ids)
        elution = matched and bool(self.elution_transfer_evidence_ids)
        unreleased = tuple(
            gap
            for gap, released in zip(TRANSFER_GAPS, (loading, elution), strict=True)
            if not released
        )
        effective = tuple(dict.fromkeys((*self.evidence_gaps, *unreleased)))
        gaps.extend(effective)
        details.update(
            formulation_id=self.formulation_id,
            recipe_id=self.recipe_id,
            validation_record=self.validation_record,
            loading_evidence_ids=self.loading_evidence_ids,
            elution_transfer_evidence_ids=self.elution_transfer_evidence_ids,
            loading_evidence_released=loading,
            elution_transfer_evidence_released=elution,
            effective_evidence_gaps=effective,
        )
        if self.duty_recipe is None:
            cut_gaps.append("Missing physical duty recipe")

        stream = self.cycle.outlets.get(self.collected) if self.cycle else None
        if stream is None:
            cut_gaps.append(
                f"{self.collected}: required cut inventory is unquantified (mol and solvent kg per cycle)"
            )
        else:
            cycle = self.cycle
            cut = stream.inventory
            if stream.phase != "aqueous":
                outside.append(
                    f"{self.collected}: requires a single aqueous phase (declared {stream.phase})"
                )
            ledger = cycle.balance()
            details.update(
                cycle_basis=cycle.basis,
                collected_cut=self.collected,
                collected_phase=stream.phase,
                collected_cut_basis=cut.basis,
                collected_ph=cut.ph,
                collected_mol_per_cycle={e: cut.amount(e) for e in cut.mol},
                collected_water_kg_per_cycle=cut.water_kg,
                collected_solution_l_per_cycle=cut.solution_l,
                collected_absence=cut.absent,
                known_present=cut.known_present,
                balance_status=ledger["status"],
            )
            for e in (*REQUIRED_CUT, "water_kg", "charge_eq"):
                if cut.amount(e) is None:
                    missing.append(e)
                    cut_gaps.append(
                        f"{self.collected}: {e} unquantified on {cut.basis}"
                    )
            for e in ("solution_l", "temperature_k", "pressure_pa"):
                if getattr(cut, e) is None:
                    missing.append(e)
                    cut_gaps.append(
                        f"{self.collected}: {e} unquantified on {cut.basis}"
                    )
            if "C" not in cut.mol and "C" not in cut.absent:
                outside.append(
                    f"{self.collected}: C omitted without evidence of absence"
                )
            outside.extend(
                f"{self.collected}: {e} requires evidence-backed fixed zero or removal"
                for e, n in cut.mol.items()
                if e not in CHLORIDE_SPECIES
                and e not in cut.known_present
                and n is not None
                and (not is_fixed(n) or cut.amount(e) not in (0, None))
            )
            outside.extend(
                f"{self.collected}: {e} requires accounted removal ({basis})"
                for e, basis in cut.known_present.items()
                if e not in CHLORIDE_SPECIES
            )
            outside.extend(
                f"{self.collected}: {e} in ionic assay requires evidence-backed fixed zero or removal"
                for e, n in (cut.ionic_mol or {}).items()
                if e not in CHLORIDE_SPECIES
                and n is not None
                and (not is_fixed(n) or value(n, exception=False) not in (0, None))
            )
            outside.extend(
                f"{name}: {e} ionic assay conflicts with material inventory"
                for name, checks in ledger["ionic_inventory"].items()
                for e, check in checks.items()
                if check["status"] == "failed"
            )
            for group in (ledger["cycle"], *ledger["stages"].values()):
                for quantity, balance in group.items():
                    if balance["status"] != "unquantified":
                        continue
                    missing.append(quantity)
                    names = ", ".join(balance["missing_inventories"])
                    cut_gaps.append(
                        f"{names}: {quantity} unquantified on {cycle.basis}"
                    )
            cut_gaps.extend(ledger["boundary_gaps"])
            if ledger["status"] == "unquantified" and not cut_gaps:
                cut_gaps.append(f"{cycle.basis}: unquantified stage/cycle inventory")
            if ledger["status"] == "failed":
                outside.append(f"{cycle.basis}: failed stage/cycle balance")
            gaps.extend(dict.fromkeys(cut_gaps))
            if matched and not gaps and not outside:
                try:
                    rates = cycle.scale(delivered_l_h)
                except ValueError as error:
                    gaps.append(str(error))
            if rates:
                factor = rates["cycles_h"]
                liquor = LiquorState(
                    cut.water_kg * factor / WATER_MOLAR_MASS_KG,
                    {e: n * factor for e, n in cut.mol.items()},
                    cut.solution_l * factor / 1000,
                    cut.temperature_k,
                    cut.pressure_pa,
                    raw_l_h,
                    cut.basis,
                    cut.absent,
                )
                receiver = qualify_liquor(
                    liquor,
                    case_assumptions("base"),
                    evidence={"feed": feed.name, "phase": stream.phase},
                )
                checks = receiver.checks
                if receiver.disposition == "outside_domain":
                    outside.extend(receiver.reasons)
                elif receiver.disposition == "data_limited":
                    gaps.extend(receiver.reasons)
                    missing.extend(receiver.missing_analytes)
                else:
                    cycles_per_raw_l = factor / raw_l_h
                    analytes = (*cycle.material_analytes, "water_kg")
                    projection = RouteProjection(
                        self.name,
                        cycle.basis,
                        raw,
                        feed.water_kg_per_l / WATER_MOLAR_MASS_KG,
                        raw,
                        {},
                        {},
                        (),
                        (),
                        {
                            name: {
                                e: stream.inventory.amount(e) * cycles_per_raw_l
                                for e in analytes
                            }
                            for name, stream in cycle.outlets.items()
                        },
                        feed.water_basis,
                        {"cycle_basis": cycle.basis, **rates},
                        feed.ph,
                        (
                            delivery.carbonate.ph_basis
                            if delivery
                            else "Supplied recipe-matched raw assay pH"
                        ),
                        (
                            "Physical outlets shown per raw litre. Computational charge adjustment is not applied.",
                        ),
                    )

        if stream is None:
            gaps.extend(cut_gaps)
        details["data_limited_reasons"] = tuple(gaps)
        details["outside_domain_reasons"] = tuple(outside)
        assessment = RouteApplicability(
            self.name,
            feed.name,
            (
                "data_limited"
                if cut_gaps or effective or missing
                else (
                    "outside_domain"
                    if outside
                    else "data_limited" if gaps else "exploratory"
                )
            ),
            tuple(outside + gaps),
            self.limitations,
            checks,
            tuple(dict.fromkeys(missing)),
            {"recipe_matched_cycle": matched},
            closure,
            projection,
            details,
            operation="adsorption cycle",
            reason=(outside + gaps or [None])[0],
            actual=details,
            units="mol, kg solvent and L per cycle",
            basis=self.cycle.basis if self.cycle else feed.name,
            limit="matched loading and elution, closed periodic material and duty recipe",
            evidence=self.loading_evidence_ids + self.elution_transfer_evidence_ids,
        )
        return assessment, liquor, rates

    def _matches_delivery(self, feed, delivery, raw):
        recipe = self.matched_feed
        if recipe is None or recipe.water_kg_per_l is None:
            return False
        try:
            reference = charge_closure(recipe).reported_mol_l
        except (KeyError, ValueError):
            return False
        extra_species = delivery.mol_h.keys() - raw.keys() - {"H2O"}
        return (
            raw.keys() == reference.keys()
            and all(
                delivery.component_charge.get(e) == ASSAY_CHARGE.get(e)
                for e in delivery.mol_h
            )
            and all(
                isclose(n, reference[e], rel_tol=0.0, abs_tol=BALANCE_TOL)
                for e, n in raw.items()
            )
            and not any(delivery.mol_h[e] for e in extra_species)
            and isclose(
                feed.water_kg_per_l,
                recipe.water_kg_per_l,
                rel_tol=0.0,
                abs_tol=WATER_MOLAR_MASS_KG * BALANCE_TOL,
            )
            and feed.temperature_c == recipe.temperature_c
            and feed.ph == recipe.ph
        )

    def screen(self, feed):
        return self._assess(feed, raw_l_h=1.0)[0]

    def screen_delivery(
        self, feed, delivered, *, upstream_stop=None, upstream_scaling=()
    ):
        """Assess a conditioned brine while retaining the original throughput and losses."""
        return self._delivery(
            replace(feed, liquid=delivered),
            upstream_stop=upstream_stop,
            upstream_scaling=upstream_scaling,
        )[0]

    def _delivery(self, feed, *, upstream_stop=None, upstream_scaling=()):
        delivered = feed.liquid
        preliminary = self.screen(feed.source)
        original_raw_l_h = RouteAdmission.raw_rate(feed, preliminary)
        try:
            record = delivered.record()
        except ValueError as error:
            raise MaterialApplicabilityError(
                preliminary.refusal(
                    "admit",
                    str(error),
                    actual=delivered.component_charge,
                    units="eq/mol",
                    basis=delivered.charge_basis,
                    limit="complete charge ledger",
                    evidence=preliminary.evidence,
                    partial_result=feed,
                    disposition="data_limited",
                )
            ) from error
        mol_l = record["mol_l"] or {}
        assay = replace(
            feed.source,
            # Modeled inventories can include charge-closure quantities for unmeasured analytes.
            ions_mg_l={
                e: mol_l[e] * MOLAR_MASS[e] * 1000
                for e in self.required_analytes
                if e != "DIC"
                if e in mol_l and feed.source.state(e) == MEASURED
            },
            dic_mg_c_l=(
                record["dic_mg_c_l"] if feed.source.state("DIC") == MEASURED else None
            ),
            water_kg_per_l=record["water_kg_l"],
            tds_mg_l=record["represented_tds_mg_l"],
            specific_gravity=None,
            ph=delivered.carbonate.ph,
            temperature_c=delivered.temperature_c,
            water_basis=delivered.density_basis,
        )
        assessment, liquor, rates = self._assess(
            assay, raw_l_h=original_raw_l_h, delivery=delivered
        )
        projection = assessment.projection
        original_water = feed.source.water_kg_per_l
        if projection is not None:
            fraction = delivered.volume_l_h / original_raw_l_h
            projection = replace(
                projection,
                feed_mol_l=feed.closure.reported_mol_l,
                feed_water_mol_l=(
                    None
                    if original_water is None
                    else original_water / WATER_MOLAR_MASS_KG
                ),
                model_mol_l={
                    e: n * fraction for e, n in projection.model_mol_l.items()
                },
                notes=projection.notes
                + ("Model feed reflects delivered material per original raw litre.",),
            )
        original_li = (
            feed.closure.reported_mol_l["Li"] * original_raw_l_h
            if feed.source.state("Li") == MEASURED
            else None
        )
        delivered_li = delivered.mol_h.get("Li")
        assessment = replace(
            assessment,
            projection=projection,
            closure=feed.closure,
            details=assessment.details
            | {
                "raw_assay": asdict(feed.source),
                "delivered_assay": record,
                "reported_mol_per_raw_l": dict(feed.closure.reported_mol_l),
                "signed_computational_adjustment_mol_per_raw_l": feed.closure.adjustment_mol_l,
                "delivered_unquantified": tuple(
                    e for e in self.required_analytes if assay.state(e) != MEASURED
                ),
                "original_raw_l_h": original_raw_l_h,
                "preconcentration_li_loss_mol_h": (
                    original_li - delivered_li
                    if original_li is not None and delivered_li is not None
                    else None
                ),
                "preconcentration_stop": upstream_stop,
                "preconcentration_scaling": upstream_scaling,
            },
        )

        return assessment, liquor, rates

    def admit(self, handoff):
        """Bind the periodic recipe to the delivered flow and original raw capacity."""
        assessment, liquor, rates = self._delivery(handoff)
        assessment.require_admissible()
        closure = charge_closure(handoff.source)
        if handoff.closure != closure:
            raise MaterialApplicabilityError(
                assessment.refusal(
                    "admit",
                    "Raw assay closure differs from source",
                    actual=handoff.closure,
                    units="mol/L",
                    basis="raw assay",
                    limit=closure,
                    evidence=assessment.evidence,
                    partial_result=handoff,
                )
            )
        return RouteAdmission(
            handoff,
            assessment,
            self.cycle,
            {"collected": self.collected, "duties": asdict(self.duty_recipe)},
            assessment.evidence,
            {"liquor": liquor, "rates": rates},
        )

    def project(self, feed):
        assessment = self.screen(feed)
        if assessment.projection is None:
            raise MaterialApplicabilityError(assessment)
        return assessment.projection

    def build(self, model, feed, *, raw_l_h=None, square=False, square_solver=None):
        """Scale hourly material and duties from the evidence-backed cycle."""
        if isinstance(feed, RouteAdmission):
            if raw_l_h is not None:
                raise ValueError("An admission already specifies raw_l_h")
            admission = feed
            admission.require_current(self)
        else:
            from prommis.produced_water.produced_water_flowsheet import condition_feed

            self.screen(feed).require_admissible()
            admission = self.admit(
                condition_feed(feed, raw_l_h, **self.conditioning_options)
            )
        assessment = admission.applicability
        liquor = admission.accepted_inputs["liquor"]
        rates = admission.accepted_inputs["rates"]
        factor = rates["cycles_h"]
        mol_h = u.mol / u.hr
        analytes = self.cycle.material_analytes
        side_streams = {
            name: SideStream(
                stream.phase,
                {e: stream.inventory.amount(e) * factor for e in analytes}
                | {"H2O": stream.inventory.water_kg * factor / WATER_MOLAR_MASS_KG},
                mol_h,
                volume_l_h=(
                    None
                    if stream.inventory.solution_l is None
                    else stream.inventory.solution_l * factor
                ),
            )
            for name, stream in self.cycle.outlets.items()
            if name != self.collected
        }
        recipe = self.duty_recipe
        amounts = {
            "power": recipe.power_kwh,
            "heat": recipe.heat_mj,
            "fresh_water": recipe.fresh_water_m3,
        }
        duties = {
            name: UtilityDuty(amount * factor, UTILITY_UNITS[name])
            for name, amount in amounts.items()
        }
        purchases = {
            name: Purchase(amount * factor * u.kg / u.hr, None, "waste")
            for name, amount in recipe.waste_kg.items()
        }
        first_fill = {
            "sorbent": FirstFill(self.cycle.sorbent_kg * rates["equivalent_beds"], None)
        }
        bed_volume = {
            "sorbent_beds": self.cycle.bed_l * rates["equivalent_beds"] / 1000
        }
        costing = RecoveryCosting(
            purchases=purchases, first_fill=first_fill, working_volumes_m3=bed_volume
        )
        return RecoveryBuild(
            replace(
                assessment,
                details=assessment.details
                | {
                    "side_stream_destinations": {
                        name: stream.destination
                        for name, stream in self.cycle.outlets.items()
                    },
                    "rates": rates,
                    "unquantified_duties": tuple(
                        name for name in UTILITY_UNITS if name not in duties
                    ),
                },
            ),
            liquor,
            side_streams=side_streams,
            duties=duties,
            costing=costing,
            # The integrated builder invokes this callback before assembling plant accounts.
            initialize=lambda: build_integrated_duties(
                getattr(model, "recovery", None) or costing
            ),
        )


def _feed_ph_gap(inlet, feed_ph, assay_label):
    if feed_ph is None or not isfinite(feed_ph):
        return f"{assay_label} pH is unquantified"
    if inlet is not None:
        inlet_ph = inlet.inventory.ph
        if inlet_ph is None or not isfinite(inlet_ph):
            return "Cycle raw_feed loading pH is unquantified"
        if not isclose(inlet_ph, feed_ph, rel_tol=0.0, abs_tol=1e-9):
            return f"Cycle raw_feed loading pH {inlet_ph} differs from reported feed pH {feed_ph}"
    return None


def _feed_mismatches(inventory, raw_l, reported, feed, delivery):
    tolerance = BALANCE_TOL * raw_l
    matched = {
        e: isclose(inventory.amount(e), n * raw_l, rel_tol=0, abs_tol=tolerance)
        for e, n in reported.items()
    }
    matched["water"] = isclose(
        inventory.water_kg,
        feed.water_kg_per_l * raw_l,
        rel_tol=0,
        abs_tol=WATER_MOLAR_MASS_KG * tolerance,
    )
    matched["solution volume"] = inventory.solution_l is not None and isclose(
        inventory.solution_l, raw_l, rel_tol=0, abs_tol=tolerance
    )
    if feed.temperature_c is not None:
        matched["temperature"] = inventory.temperature_k is not None and isclose(
            inventory.temperature_k, feed.temperature_c + 273.15
        )
    if delivery is not None:
        matched["pressure"] = delivery.pressure_pa == inventory.pressure_pa
    return [e for e, agrees in matched.items() if not agrees]


def build_integrated_duties(recovery):
    """Gate production account assembly until a common economic basis is available."""
    costing = recovery.costing if isinstance(recovery, RecoveryBuild) else recovery
    missing = [
        f"missing purchase price: {name}"
        for name, entry in costing.purchases.items()
        if entry.price is None
    ]
    missing += [
        f"missing first-fill price: {name}"
        for name, entry in costing.first_fill.items()
        if entry.price_usd_kg is None
    ]
    raise ValueError(
        "; ".join(
            (
                *missing,
                "Integrated economics unavailable: common operating-hour, currency/year, and saleable LCE basis pending",
            )
        )
    )


# These source observations do not establish closed cycles on produced water.
LITERATURE_ROUTES = (
    AdsorptionIXRoute(
        name="Al-LDH",
        collected="eluate_6_BV",
        evidence_gaps=(
            "Table 4 cut: Cl, sulfate (SO4), inorganic C, Sr and solvent-water mass unquantified",
            "Durability run: matched loading effluent and sorbent/interstitial inventory changes unavailable",
            "Table 3 extraction fraction and the 36 L/L-bed durability schedule have different bases",
        ),
        known_incompatibilities=(
            "eluate_6_BV: K requires evidence-backed fixed zero or removal",
            "eluate_6_BV: B requires accounted removal (BO3^3- printed mass, unverified elemental/ionic basis)",
        ),
        limitations=(
            "Aleynikov and Belousova (2025), Tables 3–4 and Fig. 8",
            "Table 4 reports BO3^3- at 0.87 and 0.10 g/L solution in the 2 and 6 BV cuts, respectively",
        ),
    ),
    AdsorptionIXRoute(
        name="HMO-2",
        evidence_gaps=(
            "Batch closure requires matched inlet, treated brine, solid Li/Mn, fines and rinse inventories",
            "Acid-cut solvent water, collected volume, residual free acidity, SO4/bisulfate and quantitative dissolved Mn and coion inventories",
            "Recipe-matched second-cycle elution, degradation and regeneration or media bleed and makeup",
        ),
        known_incompatibilities=(
            "eluate: SO4 requires accounted removal (sulfuric acid strip)",
            "eluate: Mn requires accounted removal (dissolved Mn in the optimized acid cut)",
            "eluate: B requires accounted removal (reported in the optimized acid cut)",
        ),
        limitations=("Seip et al. (2021), Figs. 8, A.8 and A.9",),
    ),
    AdsorptionIXRoute(
        name="HTO",
        evidence_gaps=(
            "Recipe-matched produced-water competitive loading",
            "Matched rinse/acid volumes and Li/coion cut totals",
            "Buffer/acid amounts and Ti-loss inventory in the matched cycle",
            "Regeneration, dissolved Ti and produced-water transfer",
        ),
        limitations=(
            "Chitrakar et al. (2014), Fig. 7 and Regeneration, and Jang and Chung (2016), synthetic Marcellus brine",
        ),
    ),
    AdsorptionIXRoute(
        name="TP207",
        evidence_gaps=(
            "Matched high-salinity competing-ion breakthrough",
            "Impurity-resolved acid, rinse and regeneration volumes and inventories",
            "Bed hydraulics and geometry on the claimed produced-water feed",
        ),
        limitations=(
            "Arroyo et al. (2019), Lewatit TP 207 Na- and H-form bench results, Tables 6–8",
        ),
    ),
)
