#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Admission and recovery boundary for isothermal TBP–ferric chloride contacts.

Only explicitly supplied algebraic fixtures can be constructed. Neither the
single-contact screen nor the published circuit summary qualifies a plant.
"""

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from numbers import Real

import pyomo.environ as pe
from pyomo.network import Port

from idaes.core.util.model_statistics import degrees_of_freedom

from prommis.produced_water.extraction import tbp_fecl3_stages as stages
from prommis.produced_water.extraction.tbp_fecl3_accounts import (
    FE_G_MOL,
    TBPCostBasis,
    recovery_accounts,
)
from prommis.produced_water.process.preconcentration_screening import (
    CLOSURE_RTOL,
    charge_record,
)
from prommis.produced_water.process.routes import (
    DomainCheck,
    LiquorState,
    MaterialApplicabilityError,
    RecoveryBuild,
    ReturnDestination,
    RouteAdmission,
    RouteApplicability,
    RouteProjection,
    SideStream,
    split_return,
    validate_return,
)
from prommis.produced_water.process.waters import (
    MEASURED,
    WATER_MOLAR_MASS_KG,
    charge_closure,
)

# Nominal pure TBP concentration (mol/L). Allow two volume percentage
# points for the exploratory conversion from total ligand to neat volume.
PURE_TBP_MOL_L = 3.65
TBP_VOLUME_TOLERANCE = 0.02
BARRED_PACKET = "iron-iii-chloride-fixed-geometry/1"
LIMITATIONS = (
    "Algebraic inventory only. No qualified phase behavior, heat demand, product or plant cost.",
    "Nominal isothermal section volumes and pressure. No startup lithium inventory.",
)


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def _refuse(
    assessment, reason, actual, limit, units="recipe", disposition="outside_domain"
):
    raise MaterialApplicabilityError(
        assessment.refusal(
            "admit",
            reason,
            actual=actual,
            units=units,
            basis="delivered TBP circuit",
            limit=limit,
            evidence=assessment.evidence,
            partial_result=assessment.projection,
            disposition=disposition,
        )
    )


@dataclass(frozen=True)
class TBPFeCl3Route:
    """Single-contact screen or explicitly tagged four-section fixture.

    Fe and free acid absence must be supplied separately when the shared
    brine assay has no such fields. The FeCl3 dose is per delivered litre.
    For a fixture leave the extraction aqueous mapping empty. The handoff
    supplies it, including water, before addition of anhydrous FeCl3.
    """

    name = "tbp_fecl3"
    required_analytes = ("Li", "Mg", "Ca", "Na", "K", "Cl")
    mode: str = "conditional"
    feed_fe_mol_l: float | None = None
    feed_h_mol_l: float | None = None
    fecl3_mol_l: float | None = None
    pressure_pa: float | None = None
    tbp_volume_fraction: float = 0.60
    diluent: str = "kerosene"
    fresh_solvent: bool = True
    organic_to_aqueous: float = 1
    contact_min: float = 10
    settling_min: float = 30
    packet_id: str | None = None
    evidence_ids: tuple[str, ...] = ()
    circuit: stages.TBPCircuitRecipe | None = None
    cost_basis: TBPCostBasis | None = None

    @property
    def conditioning_options(self):
        return {"pressure_pa": self.pressure_pa}

    def project(self, feed):
        """Retain the preliminary projection even on a chemistry refusal."""
        assessment = self.screen(feed)
        if assessment.projection is None:
            assessment.require_admissible()
        return assessment.projection

    def screen(self, feed):
        return self._assess(feed)

    def _assess(self, feed, handoff=None, raw=None):
        missing = [e for e in self.required_analytes if feed.state(e) != MEASURED]
        evidence = (self.mode, *self.evidence_ids)
        result = RouteApplicability(
            self.name,
            feed.name,
            "data_limited",
            evidence=evidence,
            limitations=LIMITATIONS,
            missing_analytes=tuple(missing),
            assumptions={"isothermal": True, "anhydrous_FeCl3": True},
            details={
                "ions_mg_l": dict(feed.ions_mg_l),
                "below_detection_mg_l": dict(feed.below_detection),
            },
        )
        try:
            closure = charge_closure(feed)
        except (KeyError, ValueError) as error:
            return result.refusal(
                "screen",
                f"Unsupported assay or charge closure: {error}",
                actual=feed.ions_mg_l,
                units="mg/L",
                basis="reported assay",
                limit="mapped nonnegative charge closure",
                evidence=evidence,
            )
        water = (
            None
            if feed.water_kg_per_l is None
            else feed.water_kg_per_l / WATER_MOLAR_MASS_KG
        )
        raw_water = water
        mol = dict(closure.closed_mol_l)
        temperature, pressure = feed.temperature_c, self.pressure_pa
        ratio = 1
        conditioning = {}
        reasons = []
        if handoff is not None:
            liquid = handoff.liquid
            volume = liquid.volume_l_h
            if not _finite(volume) or volume <= 0:
                return result.refusal(
                    "admit",
                    "Invalid delivered volume",
                    actual=volume,
                    units="L/h",
                    basis="solution",
                    limit="finite and positive",
                    evidence=evidence,
                    disposition="data_limited" if volume is None else "outside_domain",
                )
            ratio = volume / raw
            temperature, pressure = liquid.temperature_c, liquid.pressure_pa
            invalid = {e: n for e, n in liquid.mol_h.items() if not _finite(n) or n < 0}
            if invalid:
                return result.refusal(
                    "admit",
                    "Invalid delivered component flow",
                    actual=invalid,
                    units="mol/h",
                    basis="delivered solution",
                    limit="finite and nonnegative",
                    evidence=evidence,
                )
            mol = {e: n / volume for e, n in liquid.mol_h.items() if e != "H2O"}
            missing.extend(
                e
                for e in self.required_analytes
                if e not in mol or e in liquid.closure_only_analytes
            )
            water = liquid.mol_h.get("H2O")
            if water is not None:
                water /= volume
            if handoff.conditioning_operations:
                source_li = closure.reported_mol_l.get("Li")
                if source_li is not None and (
                    source_li <= 0
                    or mol.get("Li", 0) * ratio > source_li * (1 + CLOSURE_RTOL)
                ):
                    reasons.append("Conditioning cannot create fresh-feed lithium")
                for finding in handoff.qualification_findings:
                    if isinstance(finding, Mapping):
                        if finding.get("closure", {}).get(
                            "passed"
                        ) is False or finding.get("scaling", {}).get("blocks"):
                            reasons.append("Conditioning failed closure or scaling")
                        if finding.get("scaling", {}).get("unresolved"):
                            missing.append("conditioning scaling evidence")
                conditioning["delivered minus raw"] = {
                    e: mol.get(e, 0) * ratio - closure.closed_mol_l.get(e, 0)
                    for e in mol.keys() | closure.closed_mol_l.keys()
                }
            elif (
                ratio != 1
                or any(
                    not math.isclose(
                        n, closure.closed_mol_l.get(e, 0), rel_tol=CLOSURE_RTOL
                    )
                    for e, n in mol.items()
                )
                or any(
                    n and e not in mol and e not in self.required_analytes
                    for e, n in closure.closed_mol_l.items()
                )
                or (
                    water is not None
                    and feed.water_kg_per_l is not None
                    and not math.isclose(
                        water * WATER_MOLAR_MASS_KG,
                        feed.water_kg_per_l,
                        rel_tol=CLOSURE_RTOL,
                    )
                )
            ):
                reasons.append("Direct delivery differs from the raw assay")
            if handoff.closure != closure or liquid.solvent_water_mol_h not in (
                None,
                liquid.mol_h.get("H2O"),
            ):
                reasons.append("Inconsistent assay closure or solvent water")
        hydrogen = mol.get("H", self.feed_h_mol_l)
        fe = self.feed_fe_mol_l
        dose = self.fecl3_mol_l
        if _finite(dose):
            conditioning["FeCl3"] = {"Fe": dose * ratio, "Cl": 3 * dose * ratio}
        projection = self._projection(
            feed, handoff, closure, mol, raw_water, ratio, conditioning, evidence
        )
        checks = []

        def check(key, x, low, high, unit, permitted=None):
            entry = DomainCheck(
                key,
                x,
                low,
                high,
                unit,
                "delivered solution" if handoff else "raw assay",
                permitted,
            )
            checks.append(entry)
            if x is None:
                missing.append(key)
            elif not _finite(x) or not entry.inside:
                reasons.append(key)

        for e, x in (
            ("temperature", temperature),
            ("pressure", pressure),
            ("water", water),
            ("Fe", fe),
            ("H", hydrogen),
            ("FeCl3", dose),
        ):
            if x is None:
                missing.append(e)
        if any(n and e not in (*self.required_analytes, "H") for e, n in mol.items()):
            reasons.append("Unsupported impurity")
        if feed.below_detection:
            missing.extend(feed.below_detection)
        if handoff and any(
            handoff.liquid.component_charge.get(e) != stages.CHARGES.get(e + "_aq", 0)
            for e in handoff.liquid.mol_h
            if e in (*self.required_analytes, "H", "H2O")
        ):
            reasons.append("Incompatible delivered charge basis")
        if self.feed_h_mol_l is not None and hydrogen != self.feed_h_mol_l:
            reasons.append("Conflicting acid assay")
        if not set(self.required_analytes).intersection(missing):
            charge = charge_record(
                {
                    e: n
                    for e, n in mol.items()
                    if e in self.required_analytes or e == "H"
                }
            )
            check(
                "charge",
                charge["relative"],
                -CLOSURE_RTOL,
                CLOSURE_RTOL,
                "relative equivalents",
            )
            if abs(closure.adjustment_mol_l) > CLOSURE_RTOL * closure.anion_eq_l:
                reasons.append("Reported charge requires a material adjustment")
        check("pressure", pressure, 0, None, "Pa")
        check("water", water, 0, None, "mol/L")
        if pressure == 0 or water == 0:
            reasons.append("Require positive water and absolute pressure")
        if temperature is not None and (
            not _finite(temperature) or temperature <= -273.15
        ):
            reasons.append("Invalid temperature")
        packet, limited = self._check_chemistry(
            mol, temperature, hydrogen, check, reasons, missing
        )
        missing = tuple(dict.fromkeys(missing))
        if missing:
            limited.append("Missing assay or conditions: " + ", ".join(missing))
        disposition = (
            "outside_domain"
            if reasons
            else "data_limited" if limited else "exploratory"
        )
        failed = next((c for c in checks if not _finite(c.value) or not c.inside), None)
        return replace(
            result,
            disposition=disposition,
            reasons=tuple(reasons + limited),
            closure=closure,
            checks=tuple(checks),
            missing_analytes=missing,
            projection=projection,
            operation="admit" if handoff else "screen",
            reason=next(iter(reasons + limited), None),
            actual=failed.value if failed else self.mode,
            units=failed.unit if failed else "recipe",
            basis=failed.basis if failed else "TBP chemistry",
            limit=(
                (failed.permitted or (failed.lower, failed.upper))
                if failed
                else "qualified chemistry or explicit fixture"
            ),
            details=result.details
            | {
                "delivered_l_per_raw_l": ratio,
                "water_mol_per_raw_l": None if water is None else water * ratio,
                "temperature_c": temperature,
                "pressure_pa": pressure,
                "packet": packet,
                "water_basis": (
                    handoff.liquid.density_basis if handoff else feed.water_basis
                ),
                "fe_g_l": dose * FE_G_MOL if _finite(dose) else None,
                "acidity_mol_l": hydrogen,
                "diluent": self.diluent,
                "O/A": (
                    self.circuit.sections["extraction"].organic_to_aqueous
                    if self.mode == "exploratory"
                    and self.circuit
                    and "extraction" in self.circuit.sections
                    else self.organic_to_aqueous
                ),
                "measured_zero": tuple(
                    e for e, n in closure.reported_mol_l.items() if n == 0
                ),
            },
        )

    def _projection(
        self, feed, handoff, closure, mol, raw_water, ratio, conditioning, evidence
    ):
        """Store fresh and delivered quantities on the same raw-litre basis."""
        projected = {e: n * ratio for e, n in mol.items()}
        for e, n in conditioning.get("FeCl3", {}).items():
            projected[e] = projected.get(e, 0) + n
        return RouteProjection(
            self.name,
            "mol per fresh raw litre",
            dict(closure.reported_mol_l),
            raw_water,
            projected,
            {closure.balancing_ion: closure.adjustment_mol_l},
            {},
            tuple(closure.excluded),
            (),
            conditioning,
            feed.water_basis or "unknown",
            {"mode": self.mode, "evidence": evidence, "packet": self.packet_id},
            handoff.liquid.carbonate.ph if handoff else feed.ph,
            (
                handoff.liquid.carbonate.ph_basis
                if handoff
                else (
                    "reported"
                    if feed.ph is not None
                    else "unknown, not inferred from acidity"
                )
            ),
            (
                ()
                if handoff is None
                else (*handoff.projection_notes, *handoff.conditioning_operations)
            ),
        )

    def _check_chemistry(self, mol, temperature, hydrogen, check, reasons, missing):
        """Gate chemistry before importing optional thermodynamics or constructing units."""
        li, mg = mol.get("Li"), mol.get("Mg")
        fe, dose = self.feed_fe_mol_l, self.fecl3_mol_l
        chemistry = self.circuit.chemistry if self.circuit else None
        declaration = chemistry.equilibrium if chemistry else None
        packet = declaration.packet_id if declaration else self.packet_id
        limited = []
        if any(p and p.strip() == BARRED_PACKET for p in (packet, self.packet_id)):
            reasons.append("Barred iron-iii-chloride-fixed-geometry/1 packet")
        elif (
            packet
            or self.mode == "thermodynamic"
            or (chemistry and chemistry.mode != "empirical")
        ):
            limited.append("FeCl4- activity unavailable: not determined")
        elif (
            self.diluent.casefold() == "mextral dt100"
            and self.tbp_volume_fraction == 0.60
        ):
            reasons.append(
                "Zhou 2025 observed third phase excludes the two-liquid model"
            )
        elif self.mode == "shi_2019":
            limited.append(
                "Shi 2019 primary section balances, uncertainties and volumes unavailable"
            )
        elif self.mode in ("conditional", "exploratory"):
            # Normalize only binary unit-conversion noise at an exact reported salt level.
            if _finite(mg):
                for level in (1, 2, 3, 4):
                    if abs(mg - level) <= math.ulp(level):
                        mg = level
                        break
            check("MgCl2", mg, None, None, "mol/L", (1, 2, 3, 4))
            if _finite(li) and abs(li - 0.2) <= math.ulp(0.2):
                li = 0.2
            check("LiCl", li, 0.2, 0.2, "mol/L")
            check("FeCl3", dose, 0, None, "mol/L")
            check(
                "Fe/Li", dose / li if _finite(dose) and li else None, 1, 1.6, "mol/mol"
            )
            check("feed Fe", fe, 0, 0, "mol/L")
            check("H", hydrogen, 0, 0, "mol/L")
            check("temperature", temperature, 23, 27, "degC")
            check("TBP", self.tbp_volume_fraction, 0.6, 0.6, "volume fraction")
            if self.circuit and all(
                _finite(n) for n in self.circuit.organic_mol_l.values()
            ):
                _, formulas = chemistry.formulas()
                total = math.fsum(
                    n * formulas.get(s, {}).get("TBP", 0)
                    for s, n in self.circuit.organic_mol_l.items()
                )
                check(
                    "TBP from inventory",
                    total / PURE_TBP_MOL_L,
                    0.60 - TBP_VOLUME_TOLERANCE,
                    0.60 + TBP_VOLUME_TOLERANCE,
                    "volume fraction",
                )
            for e in ("Na", "Ca", "K"):
                check(e, mol.get(e), 0, 0, "mol/L")
            if self.diluent != "kerosene":
                reasons.append("Unsupported diluent")
            if self.mode == "conditional":
                check("O/A", self.organic_to_aqueous, 1, 1, "L/L")
                check("contact", self.contact_min, 10, 10, "min")
                check("settling", self.settling_min, 30, 30, "min")
                if not self.fresh_solvent:
                    reasons.append("Fresh solvent required")
                blockers = limited if missing else reasons
                blockers.append(
                    "Outcome A failed full consistency. Screening only, no qualified circuit"
                )
            elif (
                not self.circuit
                or not self.cost_basis
                or not self.evidence_ids
                or not all(s.strip() for s in self.evidence_ids)
            ):
                limited.append(
                    "Exploratory fixture needs extents, evidence and cost inputs"
                )
        else:
            reasons.append("Unknown TBP recipe")
        return packet, limited

    def admit(self, handoff):
        """Bind a snapshot of all accepted material and fixed fixture inputs."""
        raw = RouteAdmission.raw_rate(handoff, self.screen(handoff.source))
        assessment = self._assess(handoff.source, handoff, raw)
        assessment.require_admissible()
        liquid = handoff.liquid
        volume = liquid.volume_l_h
        extraction = {
            e + "_aq": liquid.mol_h[e] / volume
            for e in (*self.required_analytes, "H2O")
        }
        extraction["Fe_aq"] = self.fecl3_mol_l
        extraction["Cl_aq"] += 3 * self.fecl3_mol_l
        circuit = self.circuit
        if set(circuit.sections) != set(stages.SECTIONS):
            _refuse(
                assessment,
                "Incomplete fixture",
                tuple(circuit.sections),
                stages.SECTIONS,
                disposition="data_limited",
            )
        inlet = circuit.sections["extraction"]
        if (
            inlet.aqueous_mol_l
            or not _finite(inlet.organic_to_aqueous)
            or not _finite(circuit.organic_l_h)
            or not math.isclose(
                circuit.organic_l_h,
                volume * inlet.organic_to_aqueous,
                rel_tol=CLOSURE_RTOL,
            )
        ):
            _refuse(
                assessment,
                "Extraction must use the live delivery once",
                inlet,
                volume,
                "L/h",
            )
        circuit = replace(
            circuit,
            sections=dict(
                circuit.sections, extraction=replace(inlet, aqueous_mol_l=extraction)
            ),
        )
        try:
            _validate_fixture(circuit)
        except ValueError as error:
            _refuse(
                assessment,
                str(error),
                circuit,
                "conserving fixture with compatible strip outlet",
            )
        self.cost_basis.validate()
        self.cost_basis.price("water")
        if circuit.sections["scrub"].aqueous_mol_l.get("Li_aq"):
            self.cost_basis.price("LiCl")
        if circuit.organic_mol_l.get("Na_R_org") or any(
            s.aqueous_mol_l.get("Na_aq", 0) > s.aqueous_mol_l.get("OH_aq", 0)
            for s in circuit.sections.values()
        ):
            self.cost_basis.price("NaCl")
        if any(
            row.get("precipitate") for row in circuit.sections["regeneration"].extents
        ):
            self.cost_basis.price("Fe(OH)3")
        assessment = replace(
            assessment,
            details=assessment.details | {"cost_basis": deepcopy(self.cost_basis)},
        )
        return RouteAdmission(
            handoff,
            assessment,
            deepcopy(self),
            {
                "temperature_c": liquid.temperature_c,
                "pressure_pa": liquid.pressure_pa,
                "volume_l_h": volume,
            },
            assessment.evidence,
            {
                "circuit": deepcopy(circuit),
                "mol_h": dict(liquid.mol_h),
                "conditioning": handoff.conditioning_operations,
                "qualification": deepcopy(handoff.qualification_findings),
            },
        )

    def build(self, model, admission, *, square=False, square_solver=None):
        admission.require_current(self)
        recipe = admission.accepted_inputs["circuit"]
        train = stages.build_tbp_circuit(recipe, model=model)
        b, fs = train.block, model.fs
        model.feed_handoff = admission.handoff
        model.tbp_train = train

        def initialize():
            train.initialize()
            if square or square_solver is not None:
                if degrees_of_freedom(b):
                    raise ValueError("Fixed TBP circuit must be square")
                solver = (
                    square_solver
                    if square_solver is not None
                    else pe.SolverFactory("ipopt")
                )
                # Preserve absent species at zero within IPOPT's relaxed bounds.
                kwargs = {}
                if getattr(solver, "name", "") == "ipopt":
                    kwargs["options"] = {"bound_push": 1e-10}
                pe.assert_optimal_termination(solver.solve(b, **kwargs))
            train.verify_conservation()
            train.verify_adapter_blocks()

        initialize()
        flows = train.ledgers
        _provenance(train, admission)
        liquor = _liquor(train, admission)
        sides = _side_streams(flows, recipe)

        def connect_return(
            purge=None, *, destination: ReturnDestination | None = None, fraction=0
        ):
            """Split the scrub bleed, or retain the shared carbonation discharge."""
            validate_return(destination, fraction)
            if purge is not None:
                # The shared receiver already owns this split. Do not count it twice.
                if (
                    destination is not None
                    or fraction
                    or not hasattr(model, "carbonation_discharge")
                ):
                    raise ValueError(
                        "Specify mother return on the carbonation receiver"
                    )
                return model.carbonation_discharge
            amounts = sides["aqueous_bleed"].components
            split = split_return(fs, "tbp_wash_split", amounts, destination, fraction)
            volume = sides["aqueous_bleed"].volume_l_h
            if volume is not None:
                r = fs.tbp_wash_split.fraction
                split["returned"] = replace(split["returned"], volume_l_h=volume * r)
                split["purged"] = replace(split["purged"], volume_l_h=volume * (1 - r))
            sides.update(wash_return=split["returned"], aqueous_bleed=split["purged"])
            return split

        accounts, duties = recovery_accounts(
            train,
            self.cost_basis,
            operating_hours=getattr(model, "economic_basis", {}).get("operating_hours"),
        )

        def initialize_costing():
            train.verify_conservation()
            self.cost_basis.validate()
            for name, item in accounts.purchases.items():
                if (
                    item.price is None
                    or not _finite(pe.value(item.price))
                    or pe.value(item.price) <= 0
                ):
                    raise ValueError(f"Invalid purchase price for {name}")

        initialize_costing()
        return RecoveryBuild(
            admission.applicability,
            liquor,
            controls={
                f"{name}_{k}_{r}": var
                for name, unit in train.sections.items()
                for (
                    _,
                    k,
                    r,
                ), var in unit.mscontactor.heterogeneous_reaction_extent.items()
                if not var.fixed
            },
            side_streams=sides,
            duties=duties,
            costing=accounts,
            process_case="exploratory",
            unit_prices={
                k: self.cost_basis.price(k)
                for k in accounts.purchases
                if k != "tbp_lining"
            },
            connect_return=connect_return,
            initialize=initialize,
            initialize_costing=initialize_costing,
            liquor_port=b.liquor_port,
        )


def _validate_fixture(recipe):
    """Restrict the algebraic inventory to mapped reagents and forward Li transfers."""
    if any(
        not _finite(v)
        for v in (
            recipe.organic_l_h,
            recipe.recycle_fraction,
            recipe.scrub_recycle_fraction,
            recipe.loss_fraction,
            recipe.entrainment_fraction,
            recipe.dissolution_fraction,
            *recipe.organic_mol_l.values(),
            *(s.organic_to_aqueous for s in recipe.sections.values()),
            *(x for s in recipe.sections.values() for x in s.aqueous_mol_l.values()),
        )
    ):
        raise ValueError("Invalid phase flow, split or composition")
    aqueous, organic = recipe.chemistry.formulas()
    stages._validate_recipe(recipe, aqueous, organic)
    if any(
        recipe.organic_mol_l.get(s, 0) <= 0 for s in ("TBP_org", "diluent_org")
    ) or any(
        n and s not in ("Na_R_org", "TBP_org", "diluent_org")
        for s, n in recipe.organic_mol_l.items()
    ):
        raise ValueError(
            "Require fresh solvent and mapped Na carrier without inherited Li"
        )
    supported = {
        "scrub": {"H2O_aq", "Li_aq", "Cl_aq", "Na_aq", "H_aq"},
        "strip": {"H2O_aq", "H_aq", "Cl_aq"},
        "regeneration": {"H2O_aq", "Na_aq", "OH_aq", "H_aq", "Cl_aq", "Fe_aq"},
    }
    organic_changes = []
    for name in stages.SECTIONS:
        section = recipe.sections[name]
        aq = section.aqueous_mol_l
        if aq.get("H2O_aq", 0) <= 0 or (
            name in supported
            and any(n and s not in supported[name] for s, n in aq.items())
        ):
            raise ValueError(f"Unmapped {name} impurity or missing water")
        if aq.get("OH_aq", 0) > aq.get("Na_aq", 0):
            raise ValueError("Unmapped regenerant")
        reactions = recipe.chemistry.reactions(name)
        if not section.extents or any(
            row.keys() - reactions.keys()
            or any(not _finite(x) or x < 0 for x in row.values())
            for row in section.extents
        ):
            raise ValueError(f"Require explicit nonnegative {name} extents")
        changes = [
            {
                species: math.fsum(
                    reactions[reaction].get(species, 0) * extent
                    for reaction, extent in row.items()
                )
                for species in (*aqueous, *organic)
            }
            for row in section.extents
        ]
        # Aqueous stages are numbered along the feed. Organic runs countercurrent.
        organic_changes.extend(reversed(changes))
        volume = recipe.organic_l_h / section.organic_to_aqueous
        recycle = recipe.scrub_recycle_fraction if name == "scrub" else 0
        residual = {
            s: _trace_flow(
                name, s, volume * (1 - recycle) * aq.get(s, 0), recycle, changes
            )
            for s in aqueous
        }
        if name == "extraction" and math.fsum(row["Li_aq"] for row in changes) >= 0:
            raise ValueError("Missing fresh lithium transfer")
        if name == "strip" and (
            residual["Li_aq"] <= 0
            or any(residual[s] for s in ("H_aq", "Mg_aq", "Na_aq"))
        ):
            raise ValueError("Unpolished strip acid, impurities or missing product Li")
        if (
            name == "regeneration"
            and residual["Fe_aq"]
            and residual["OH_aq"]
            and section.saturation_index_upper is None
        ):
            raise ValueError("Residual Fe and hydroxide require a precipitation check")
    for s in organic:
        fresh = (
            recipe.organic_l_h
            * (1 - recipe.recycle_fraction)
            * recipe.organic_mol_l.get(s, 0)
        )
        recycle = recipe.recycle_fraction
        if s in ("TBP_org", "diluent_org"):
            recycle *= 1 - recipe.dissolution_fraction
        _trace_flow("Organic", s, fresh, recycle, organic_changes)


def _trace_flow(name, species, fresh, recycle, changes):
    """Solve the steady inlet and check each contact before any model exists."""
    flow = stages._recycled_inlet(fresh, recycle, (row[species] for row in changes))
    if flow < 0:
        raise ValueError(f"{name} transfer exceeds available {species}")
    for row in changes:
        flow = stages._remaining(flow, row[species])
        if flow < 0:
            raise ValueError(f"{name} transfer exceeds available {species}")
    return flow


def _provenance(train, admission):
    """At steady state the recycled Li has the same source fractions as stripped Li.

    With only forward loading before strip, the common mixed fraction is
    independent of recycle. No Li enters in first fill or regeneration.
    """
    b, flows = train.block, train.ledgers
    b.fresh_li = pe.Expression(
        expr=admission.raw_l_h * admission.projection.feed_mol_l["Li"]
    )
    b.conditioning_li_loss = pe.Expression(
        expr=b.fresh_li - flows["extraction_fresh"]["Li_aq"]
    )
    b.raffinate_li = pe.Expression(expr=flows["extraction_effluent"]["Li_aq"])
    b.external_licl = pe.Expression(expr=flows["scrub_fresh"]["Li_aq"])
    b.gross_scrub_li = pe.Expression(
        expr=b.scrub.mscontactor.aqueous_inlet_state[0].flow_mol_comp["Li_aq"]
    )
    b.product_li = pe.Expression(expr=flows["strip_effluent"]["Li_aq"])
    b.purge_li = pe.Expression(
        expr=sum(flows[k]["L_R_org"] for k in ("purge", "entrainment", "loss"))
    )
    b.holdup_change_li = pe.Expression(expr=0)
    loaded = flows["extraction_fresh"]["Li_aq"] - b.raffinate_li
    scrubbed = b.external_licl - flows["scrub_effluent"]["Li_aq"]
    b.feed_share = pe.Expression(expr=loaded / (loaded + scrubbed))
    b.product_feed_li = pe.Expression(expr=b.product_li * b.feed_share)
    b.purge_feed_li = pe.Expression(expr=b.purge_li * b.feed_share)
    b.purge_scrub_li = pe.Expression(expr=b.purge_li - b.purge_feed_li)
    b.product_startup_li = pe.Expression(expr=0)
    b.product_scrub_li = pe.Expression(expr=b.product_li - b.product_feed_li)
    b.R_feed = pe.Expression(expr=b.product_feed_li / b.fresh_li)
    b.R_net = pe.Expression(expr=(b.product_li - b.external_licl) / b.fresh_li)


def _liquor(train, admission):
    b = train.block
    outlet = train.ledgers["strip_effluent"]
    conditions = admission.operating_conditions
    amounts = {e: outlet[e + "_aq"] for e in ("H2O", "Li", "Na", "Cl", "H")}
    b.liquor_mol_h = pe.Expression(
        train.model.fs.time, tuple(amounts), rule=lambda _, t, e: amounts[e]
    )
    b.liquor_port = Port(initialize={"flow_mol_comp": b.liquor_mol_h})
    solvents = ("TBP", "diluent")
    carryover = train.recipe.dissolution_fraction or train.recipe.entrainment_fraction
    return LiquorState.from_port(
        b.liquor_port,
        volume_m3_h=train.recipe.organic_l_h
        / train.recipe.sections["strip"].organic_to_aqueous
        / 1000,
        temperature_k=conditions["temperature_c"] + 273.15,
        pressure_pa=conditions["pressure_pa"],
        raw_l_h=admission.raw_l_h,
        species_basis="exploratory TBP strip, aqueous ions, mol/h",
        absent_species=("Mg", "Ca", "Sr", "C", "K", "Fe")
        + (() if carryover else solvents),
        unquantified=solvents if carryover else (),
    )


def _side_streams(flows, recipe):
    mol_h = pe.units.mol / pe.units.hr
    sides = {
        "organic_" + key: SideStream("organic", flows[key], mol_h)
        for key in ("purge", "entrainment", "loss", "recycle", "dissolution")
    }
    r = recipe.scrub_recycle_fraction
    for label, key, section, fraction in (
        ("raffinate", "extraction_effluent", "extraction", 1),
        ("aqueous_bleed", "scrub_effluent", "scrub", 1 - r),
        ("scrub_return", "scrub_return", "scrub", r),
        ("regeneration_discharge", "regeneration_effluent", "regeneration", 1),
    ):
        sides[label] = SideStream(
            "aqueous",
            {
                e.removesuffix("_aq"): n
                for e, n in flows.get(key, {}).items()
                if e.endswith("_aq")
            },
            mol_h,
            volume_l_h=(
                recipe.organic_l_h
                / recipe.sections[section].organic_to_aqueous
                * fraction
                if section in recipe.sections
                else None
            ),
        )
    sides["solids"] = SideStream("solid", flows["solids"], mol_h)
    return sides


def pfd_declarations():
    """Return unit, internal organic connection, and boundary port specs for TBP."""
    units = {
        f"fs.tbp.{name}": ("SolventExtraction", "PrOMMiS") for name in stages.SECTIONS
    }
    connections = {
        "organic_extraction_to_scrub": (
            "fs.tbp.extraction.organic_outlet",
            "fs.tbp.scrub.organic_inlet",
        ),
        "organic_scrub_to_strip": (
            "fs.tbp.scrub.organic_outlet",
            "fs.tbp.strip.organic_inlet",
        ),
        "organic_strip_to_regeneration": (
            "fs.tbp.strip.organic_outlet",
            "fs.tbp.regeneration.organic_inlet",
        ),
        "organic_recycle": (
            "fs.tbp.regeneration.organic_outlet",
            "fs.tbp.extraction.organic_inlet",
        ),
    }
    boundary_ports = {
        "fs.tbp.extraction.aqueous_inlet": "Conditioned feed + FeCl3",
        "fs.tbp.extraction.aqueous_outlet": "Raffinate",
        "fs.tbp.scrub.aqueous_inlet": "Scrub wash",
        "fs.tbp.scrub.aqueous_outlet": "Scrub bleed / return",
        "fs.tbp.strip.aqueous_inlet": "Strip HCl",
        "fs.tbp.strip.aqueous_outlet": "Strip liquor",
        "fs.tbp.regeneration.aqueous_inlet": "Regenerant",
        "fs.tbp.regeneration.aqueous_outlet": "Spent regeneration + solids",
        "fs.tbp.liquor_port": "Downstream liquor handoff",
    }
    return units, connections, boundary_ports
