#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""HBTA/TOPO recovery from softened MS-2 brine through the acid-recovered strip outlet."""

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from prommis.produced_water.extraction import hbta_topo_chemistry as chemistry
from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process import waters as brines
from prommis.produced_water.process.routes import (
    DomainCheck,
    FirstFill,
    LiquorState,
    MaterialApplicabilityError,
    Purchase,
    RecoveryBuild,
    RecoveryCosting,
    RouteApplicability,
    RouteProjection,
    SideStream,
    UtilityDuty,
)
from prommis.produced_water.process.softening import (
    soften_water,
    split_washed,
    water_service_accounts,
)
from prommis.produced_water.process.waters import (
    ANALYTES,
    MEASURED,
    BrineFeed,
    ChargeClosure,
    charge_closure,
)

REPLAY = "MS-2 base"
WASHED_RECORD = REPO_ROOT / "hbta_topo/ms2_conditioned_feed.json"
LIMITATIONS = (
    "Numerical replay. Transfer to physical washed brine at its pH and salinity is unresolved.",
    "Hardness competition, loaded scrub/strip and organic losses lack physical validation.",
)


@dataclass(frozen=True)
class Recipe:
    stages: int = 3
    temperature_k: float = 298.15
    pressure_pa: float = 101325.0
    organic_to_aqueous_ratio: float = 1.0
    extractant_mol_l: float = 0.10
    saponification_ratio: float = 0.70
    process_ph: float = brines.PROCESS_PH
    moisture: float = 0.70
    wash_volumes: float = 1.0
    soda_multiple: float = 1.2
    scrub_na_efficiency: float = 0.90
    scrub_li_loss: float = 0.10
    scrub_hcl_mol_l: float = 1.0
    strip_li_fraction: float = 0.95
    strip_hcl_mol_l: float = 2.5
    strip_aqueous_to_organic: float = 0.10
    acid_recovery: float = 0.90


REFERENCE_RECIPE = Recipe()
ASSAY_FIELDS = tuple(
    f.name for f in fields(BrineFeed) if f.name not in ("name", "source")
)
ASSAY_OBSERVATIONS = ("ph", "temperature_c", "tds_mg_l", "specific_gravity")


class HBTATOPORoute:
    """Three-stage countercurrent recovery for the fixed softened MS-2 assay."""

    name = "HBTA/TOPO"

    required_analytes = tuple(e for e in ANALYTES if e != "HCO3")

    def __init__(self, *, replay=None, recipe=REFERENCE_RECIPE, service_fraction=0.0):
        if not 0 <= service_fraction < 1:
            raise ValueError("Recovery requires a water-service fraction in [0, 1)")
        self.replay = replay
        self.recipe = recipe
        self.service_fraction = service_fraction

    def screen(self, feed: BrineFeed) -> RouteApplicability:
        """Check reporting coverage and the explicit replay identity before importing a solver."""
        missing = tuple(e for e in self.required_analytes if feed.state(e) != MEASURED)
        water = feed.water_kg_per_l
        checks = tuple(
            DomainCheck(
                k,
                v,
                expected,
                expected,
                unit,
                REPLAY,
                permitted=(expected,) if k == "stages" else None,
            )
            for (k, v), expected, unit in zip(
                asdict(self.recipe).items(),
                asdict(REFERENCE_RECIPE).values(),
                (
                    "stages",
                    "K",
                    "Pa",
                    "L/L",
                    "mol/L",
                    "mol/mol",
                    "pH",
                    "mass fraction",
                    "wash volumes",
                    "mol/mol",
                    "fraction",
                    "fraction",
                    "mol/L",
                    "fraction",
                    "mol/L",
                    "L/L",
                    "fraction",
                ),
                strict=True,
            )
        )
        details = {
            "requested_replay": self.replay,
            "requested_recipe": asdict(self.recipe),
            "reported_ions_mg_l": dict(feed.ions_mg_l),
            "reported_dic_mg_c_l": feed.dic_mg_c_l,
            "reported_ph": feed.ph,
            "reported_temperature_c": feed.temperature_c,
            "water_kg_per_raw_l": water,
            "water_basis": feed.water_basis,
            "below_detection_mg_l": dict(feed.below_detection),
            "analyte_states": {e: feed.state(e) for e in ANALYTES},
            "source": feed.source.locator if feed.source else None,
        }
        missing_water = water is None
        invalid_water = water is not None and (not math.isfinite(water) or water <= 0)
        outside = [
            f"{check.quantity} differs from the fixed replay recipe"
            for check in checks
            if not check.inside
        ]
        gaps = [f"{e} is {feed.state(e)}" for e in missing]
        if missing_water:
            gaps.append("Actual feed water is unavailable")
        if invalid_water:
            outside.append("Actual feed water must be finite and positive")
        if self.replay is None:
            gaps.append("HBTA/TOPO requires an explicit MS-2 replay selection")
        elif self.replay != REPLAY:
            outside.append("Requested replay is unsupported")
        closure: ChargeClosure | None = None
        projection = None
        if not missing:
            try:
                closure = charge_closure(feed)
            except (ValueError, KeyError) as error:
                outside.append(f"Charge closure failed: {error}")
        if not gaps and not outside:
            reference = BrineFeed.from_site("MS2")
            unavailable = tuple(
                k
                for k in ASSAY_OBSERVATIONS
                if getattr(feed, k) is None and getattr(reference, k) is not None
            )
            gaps.extend(
                f"Reported assay observation {k} is unavailable" for k in unavailable
            )
            differences = tuple(
                k
                for k in ASSAY_FIELDS
                if k not in unavailable and getattr(feed, k) != getattr(reference, k)
            )
            details["assay_differences"] = differences
            if differences:
                outside.append(
                    "Assay differs from the MS-2 replay: " + ", ".join(differences)
                )
            elif not gaps:
                try:
                    washed = self._reference_washed()
                except FileNotFoundError:
                    gaps.append("Retained MS-2 conditioning record is unavailable")
                except (KeyError, TypeError, ValueError) as error:
                    gaps.append(
                        f"Retained MS-2 conditioning record is incomplete: {error}"
                    )
                else:
                    projection = self._projection(feed, closure, washed)
        return RouteApplicability(
            self.name,
            feed.name,
            "outside_domain" if outside else "data_limited" if gaps else "exploratory",
            tuple(outside + gaps),
            LIMITATIONS,
            checks,
            missing + (("water",) if missing_water else ()),
            {"explicit_replay": self.replay == REPLAY},
            closure,
            projection,
            details,
        )

    def project(self, feed: BrineFeed) -> RouteProjection:
        assessment = self.screen(feed)
        if assessment.projection is None:
            raise MaterialApplicabilityError(assessment)
        return assessment.projection

    @staticmethod
    def _reference_washed():
        base = json.loads(WASHED_RECORD.read_text(encoding="utf-8"))
        if not isinstance(base, dict):
            raise ValueError("Expected a single conditioned-feed record")

        def finite(amount):
            return type(amount) in (int, float) and math.isfinite(amount)

        for key in ("feed_l", "pH", "moisture", "wash_volumes"):
            if not finite(base.get(key)):
                raise ValueError(f"Missing or invalid {key}")
        required = {
            "raw_mol": ("Li", "Ca", "Mg", "Sr", "Ba"),
            "aqueous_mol": ("Li", "Na", "Ca", "Mg", "Sr", "Ba"),
            "aqueous_species_mol": ("H2O",),
            "physical_component_mol": (
                "Li",
                "Na",
                "Cl",
                "H",
                "water",
                "Ca",
                "Mg",
                "Sr",
                "Ba",
            ),
            "reagent_mol": ("NaOH", "Na2CO3", "HCl"),
        }
        for key, species in required.items():
            ledger = base.get(key)
            if not isinstance(ledger, dict) or not set(species) <= ledger.keys():
                raise ValueError(f"Incomplete {key}")
            if any(not finite(n) or n < 0 for n in ledger.values()):
                raise ValueError(f"Invalid amount in {key}")
        if (
            min(
                base["feed_l"],
                base["aqueous_species_mol"]["H2O"],
                base["aqueous_mol"]["Li"],
            )
            <= 0
        ):
            raise ValueError("Conditioned flow, water and lithium must be positive")
        charges = base.get("physical_component_charge")
        if (
            not isinstance(charges, dict)
            or charges.keys() != base["physical_component_mol"].keys()
            or any(not finite(z) for z in charges.values())
        ):
            raise ValueError("Incomplete physical component charges")
        return base

    def _projection(self, feed, closure, washed):
        volume = washed["feed_l"]
        state = _aqueous_state(washed)
        aqueous, _ = chemistry.inventory(
            chemistry.stage_state(
                "washed boundary", organic_to_aqueous=1.0, extractant=0.0, **state
            )
        )
        physical = dict(washed["physical_component_mol"])
        model = {e: volume * aqueous[s] for e, s in AQUEOUS_LABELS.items()}
        return RouteProjection(
            self.name,
            "mol/raw L as analytical components",
            closure.reported_mol_l,
            feed.water_kg_per_l / brines.WATER_MOLAR_MASS_KG,
            model,
            {
                s: model.get(s, 0.0) - physical.get(s, 0.0)
                for s in physical.keys() | model.keys()
            },
            {},
            tuple(sorted(physical.keys() - model.keys())),
            (),
            {
                "charge_closed": closure.closed_mol_l,
                "conditioned": physical,
                "conditioned_actual_water": {
                    "water": washed["aqueous_species_mol"]["H2O"]
                },
            },
            "Actual raw and conditioned water and nominal Engine water are reported separately.",
            {
                "reference": REPLAY,
                "aqueous_packet": "figiel-2025-chloride-mixture-refit/4",
                "fit": "HBTA/TOPO Set C single-stage",
                "temperature_k": self.recipe.temperature_k,
                "pressure_pa": self.recipe.pressure_pa,
            },
            self.recipe.process_ph,
            "Fixed process pH at 25 °C",
            LIMITATIONS,
        )

    def soften(self, feed):
        """Apply the fixed treatment recipe to the whole admitted raw flow."""
        self.project(feed)
        return self._soften(feed)

    def _soften(self, feed):
        recipe = self.recipe
        return soften_water(
            feed,
            process_ph=recipe.process_ph,
            moisture=recipe.moisture,
            wash_volumes=recipe.wash_volumes,
            soda_multiple=recipe.soda_multiple,
        )

    def build(
        self,
        model,
        feed,
        *,
        raw_l_h,
        square=False,
        square_solver=None,
        period_h=1.0,
        requested_offtake_m3=0.0,
        unit_value_usd_m3=0.0,
        qualification=None,
        host_paid=False,
        unit_prices=None,
    ):
        """Build recovery and book reuse over the requested accounting period.

        Purchase and utility rates remain hourly. Plant purchase prices override
        screening defaults in USD_2023/kg and supply solvent prices by name.
        """
        assessment = self.screen(feed)
        if assessment.projection is None:
            raise MaterialApplicabilityError(assessment)
        if not math.isfinite(raw_l_h) or raw_l_h <= 0:
            raise ValueError("Raw water flow must be finite and positive")
        try:
            import_module("epcsaft")
        except ModuleNotFoundError as error:
            if error.name != "epcsaft":
                raise
            raise ModuleNotFoundError(
                "HBTA/TOPO recovery requires ePC-SAFT", name="epcsaft"
            ) from error

        from pyomo.environ import assert_optimal_termination

        from prommis.produced_water.extraction import stage

        washed = self._soften(feed)
        _check_washed(washed, self._reference_washed())
        allocation = split_washed(washed, self.service_fraction)
        sx = washed | allocation["sx"]
        projection = self._projection(feed, assessment.closure, sx)
        assessment = replace(assessment, projection=projection)
        model.softening = washed
        model.water_allocation = allocation
        model.water_service = water_service_accounts(
            washed,
            allocation["water_service"],
            raw_l_h=raw_l_h,
            period_h=period_h,
            requested_offtake_m3=requested_offtake_m3,
            unit_value_usd_m3=unit_value_usd_m3,
            qualification=qualification,
            host_paid=host_paid,
            unit_prices=unit_prices,
        )
        contacts = chemistry.build_cascade(model, _aqueous_state(sx), self.recipe)
        model.fs.washed_feed_l_per_raw_l.set_value(sx["feed_l"])

        if square_solver is not None:
            assert_optimal_termination(square_solver.solve(model))
        else:
            stage.configure_asl()
            with TemporaryDirectory() as scratch:
                stage.solve(model, Path(scratch))
        model.hbta_stage_errors_mol_l = chemistry.certify_cascade(
            model, self.recipe, contacts
        )
        return _connect_recovery(
            model.fs, self.recipe, assessment, raw_l_h, unit_prices or {}
        )


AQUEOUS_LABELS = {
    "Li": "lithium-cation",
    "Na": "sodium-cation",
    "H": "hydrogen-cation",
    "Cl": "chloride-anion",
    "OH": "hydroxide-anion",
    "BTA": "bta-anion",
    "water": "water",
}
STRIP_LABELS = {e: AQUEOUS_LABELS[e] for e in ("H", "Cl", "Li", "Na")}


def _aqueous_state(washed):
    return {
        "li": washed["aqueous_mol"]["Li"] / washed["feed_l"],
        "na": washed["aqueous_mol"]["Na"] / washed["feed_l"],
        "acidity": chemistry.acidity_at_ph(washed["pH"]),
        "bta": 0.0,
    }


def _check_washed(washed, reference):
    differences = {
        f"{key}/{e}": washed[key].get(e, 0.0) - reference[key].get(e, 0.0)
        for key in ("raw_mol", "physical_component_mol", "aqueous_mol", "reagent_mol")
        for e in washed[key].keys() | reference[key].keys()
    }
    differences.update(
        {
            k: washed[k] - reference[k]
            for k in ("feed_l", "pH", "moisture", "wash_volumes")
        }
    )
    differences["actual_water_mol"] = (
        washed["water"]["washed_mol"] - reference["aqueous_species_mol"]["H2O"]
    )
    failures = {
        k: n for k, n in differences.items() if not math.isfinite(n) or abs(n) > 1e-9
    }
    if failures:
        raise ValueError(f"Live conditioning differs from the MS-2 replay: {failures}")


def _connect_recovery(fs, recipe, assessment, raw_l_h, unit_prices):
    """Attach fixed-fraction scrub and strip, acid split, and the public liquor translator."""
    from pyomo.contrib.incidence_analysis import solve_strongly_connected_components
    from pyomo.environ import (
        Block,
        Constraint,
        Expression,
        SolverFactory,
        TransformationFactory,
        units,
        value,
    )
    from pyomo.network import Arc
    from pyomo.util.subsystems import TemporarySubsystemManager

    from idaes.core import MomentumBalanceType
    from idaes.core.util.misc import add_object_reference
    from idaes.models.unit_models import Separator, Translator
    from idaes.models.unit_models.separator import EnergySplittingType, SplittingType

    from prommis.produced_water.extraction import stage
    from prommis.produced_water.process.cleanup_and_evaporation import HARDNESS
    from prommis.produced_water.process.costing import (
        hydraulics,
        load_screening_cost_assumptions,
        mixing_time_h,
        usd_per,
    )
    from prommis.produced_water.process.design import MASS_KG_PER_MOL
    from prommis.produced_water.process.strip_and_carbonation import (
        fixed_fraction_strip,
    )

    fs.hbta_recovery = recovery = Block()
    volume = fs.washed_feed_l_per_raw_l
    loaded = fs.stage[1].outlet
    complexes = {"Li": "lithium-carrier", "Na": "sodium-carrier"}
    ions = {e: STRIP_LABELS[e] for e in complexes}
    protons = dict.fromkeys(complexes, 1.0)
    released = {e: {"hbta": 1.0, "topo": 1.0} for e in complexes}
    scrub = fixed_fraction_strip(
        recovery,
        "scrub",
        complexes,
        ions,
        protons,
        released,
        {"Li": recipe.scrub_li_loss, "Na": recipe.scrub_na_efficiency},
        spectators=("diluent",),
    )
    strip = fixed_fraction_strip(
        recovery,
        "strip",
        complexes,
        ions,
        protons,
        released,
        {"Li": recipe.strip_li_fraction, "Na": 1.0},
    )
    scrub_inlet = scrub.unit.mscontactor.organic_inlet_state[0].flow_mol_comp
    scrub.loaded = Constraint(
        tuple(scrub_inlet), rule=lambda _, s: scrub_inlet[s] == volume * loaded[s]
    )
    source_acid = recipe.scrub_hcl_mol_l * recipe.organic_to_aqueous_ratio * volume / 10
    proton_demand = volume * (
        recipe.scrub_li_loss * loaded["lithium-carrier"]
        + recipe.scrub_na_efficiency * loaded["sodium-carrier"]
    )
    # Fix the active bound at this fixed-design solution and retain the other bound.
    acid, other = (
        (source_acid, proton_demand)
        if value(source_acid) >= value(proton_demand)
        else (proton_demand, source_acid)
    )
    scrub.acid_demand = Constraint(expr=acid >= other)
    strip.scrubbed = Arc(
        source=scrub.unit.organic_outlet, destination=strip.unit.organic_inlet
    )
    recovery.strip_water_kg = Expression(
        expr=recipe.organic_to_aqueous_ratio * volume * recipe.strip_aqueous_to_organic
    )
    recovery.gross_hcl_mol = Expression(
        expr=recipe.strip_hcl_mol_l * recovery.strip_water_kg
    )

    for unit, dose in ((scrub, acid), (strip, recovery.gross_hcl_mol)):
        inlet = unit.unit.mscontactor.aqueous_inlet_state[0].flow_mol_comp
        unit.acid_feed = Constraint(
            ("H", "Cl"),
            rule=lambda _, e, inlet=inlet, dose=dose: inlet[STRIP_LABELS[e]] == dose,
        )
        unit.acid_sufficiency = Constraint(
            expr=unit.aqueous_out[STRIP_LABELS["H"]] >= 0
        )

    recovery.acid_recovery = acid_split = Separator(
        property_package=recovery.acid_properties,
        outlet_list=["recovered", "liquor"],
        split_basis=SplittingType.componentFlow,
        energy_split_basis=EnergySplittingType.none,
        momentum_balance_type=MomentumBalanceType.none,
    )
    acid_split.feed = Arc(
        source=strip.unit.aqueous_outlet, destination=acid_split.inlet
    )
    recovered = acid_split.recovered_state[0].flow_mol_comp
    acid_split.split_fraction[0, "recovered", STRIP_LABELS["H"]].fix(
        recipe.acid_recovery
    )
    for e in ("Li", "Na"):
        acid_split.split_fraction[0, "recovered", STRIP_LABELS[e]].fix(0.0)
    acid_split.recover_hcl = Constraint(
        expr=recovered[STRIP_LABELS["Cl"]] == recovered[STRIP_LABELS["H"]]
    )
    recovery.handoff_properties = stage.MolarFlowParameters(
        phase="aqueous", species=(*STRIP_LABELS, "H2O")
    )
    recovery.strip_liquid = translator = Translator(
        inlet_property_package=recovery.acid_properties,
        outlet_property_package=recovery.handoff_properties,
    )
    add_object_reference(fs, "strip_liquid", translator)
    translator.feed = Arc(source=acid_split.liquor, destination=translator.inlet)
    output = translator.properties_out[0].flow_mol_comp
    # The acid split remains on the replay basis (mol/raw L). Export mol/h.
    translator.mapping = Constraint(
        tuple(output),
        rule=lambda b, e: output[e]
        == raw_l_h
        * (
            b.properties_in[0].flow_mol_comp[STRIP_LABELS[e]]
            if e in STRIP_LABELS
            else recovery.strip_water_kg / brines.WATER_MOLAR_MASS_KG
        ),
    )
    TransformationFactory("network.expand_arcs").apply_to(recovery)
    # Give the scalar separator equations a nonzero chloride start.
    acid_split.mixed_state[0].flow_mol_comp[STRIP_LABELS["Cl"]].set_value(
        value(recovery.gross_hcl_mol)
    )
    with TemporarySubsystemManager(to_fix=[loaded[s] for s in scrub_inlet]):
        solve_strongly_connected_components(recovery, solver=SolverFactory("ipopt"))

    raffinate = fs.stage[recipe.stages].outlet
    projection = assessment.projection
    inlet = projection.conditioning["conditioned"]
    model_delta = {
        e: volume * raffinate[s] - projection.model_mol_l[e]
        for e, s in AQUEOUS_LABELS.items()
    }
    charges = fs.model().softening["physical_component_charge"] | {"OH": -1, "BTA": -1}
    charge_change = math.fsum(charges[e] * value(n) for e, n in model_delta.items())
    if abs(charge_change) > 1e-12:
        raise RuntimeError(
            f"HBTA/TOPO raffinate charge change is {charge_change:g} eq/raw L"
        )
    physical = {
        e: inlet.get(e, 0.0) + model_delta.get(e, 0.0)
        for e in inlet.keys() | model_delta.keys()
    }
    recovery.li_extraction_fraction = Expression(
        expr=1 - raffinate[ions["Li"]] / fs.boundary[ions["Li"]]
    )
    recovery.hbta_dissolved_loss_fraction = Expression(
        expr=raffinate["bta-anion"]
        / (recipe.organic_to_aqueous_ratio * recipe.extractant_mol_l)
    )

    def hourly(amounts):
        return {e: n * raw_l_h for e, n in amounts.items()}

    def ion_flows(state):
        return {e: state[s] for e, s in STRIP_LABELS.items()}

    def aqueous_stream(amounts):
        return SideStream("aqueous", hourly(amounts), units.mol / units.hr)

    liquor = LiquorState(
        output["H2O"],
        {e: output[e] for e in STRIP_LABELS},
        recovery.strip_water_kg * raw_l_h / 1000,
        recipe.temperature_k,
        recipe.pressure_pa,
        raw_l_h,
        "Acid-recovered strip ions with nominal strip water before neutralization.",
        absent_species=(*HARDNESS, "C", "K"),
        unquantified=("recovered_acid_water",),
    )
    saponification = volume * fs.boundary["sodium-carrier"]
    organic_rate = volume * recipe.organic_to_aqueous_ratio * raw_l_h / 1000
    contacts = {
        "extraction": (recipe.stages, volume * raw_l_h / 1000),
        "scrub": (1, acid / recipe.scrub_hcl_mol_l * raw_l_h / 1000),
        "strip": (1, liquor.volume_m3_h),
        # The screening design uses 2 mol/L NaOH for saponification.
        "regeneration": (1, saponification / 2 * raw_l_h / 1000),
    }
    volumes = {"surge": organic_rate * 0.75}
    power = {}
    for name, (count, aqueous_rate) in contacts.items():
        size = hydraulics(aqueous_rate, organic_rate)
        # Central organic bed depth (m) and surge residence time (h).
        volumes[name] = count * (
            organic_rate * mixing_time_h() + 0.225 * size["settler_area_m2"]
        )
        power[name + "_contact_power"] = UtilityDuty(
            count * (size["mixer_power_kw"] + size["pump_power_kw"]), units.kW
        )
    metals = sum(strip.organic_out[species] for species in complexes.values())
    solvent = {
        "HBTA": strip.organic_out["hbta"] + metals,
        "TOPO": strip.organic_out["topo"] + metals,
        "diluent": strip.organic_out["diluent"],
    }
    screening = load_screening_cost_assumptions()
    losses = {
        name: {s: n * fraction for s, n in solvent.items()}
        for name, fraction in (
            ("organic_entrainment", screening.organic_entrainment_loss_fraction),
            ("organic_purge", screening.organic_purge_fraction),
        )
    }
    dissolved = volume * raffinate["bta-anion"]
    makeup = {s: sum(loss[s] for loss in losses.values()) for s in solvent}
    makeup["HBTA"] += dissolved
    # Process-accounting molar masses in kg/mol. Mechanical spreading among
    # the individual aqueous outlets and carrier-water transfers are unknown.
    mass = {"HBTA": 0.216157, "TOPO": 0.38663, "diluent": 0.17033484}
    initial = {
        "HBTA": recipe.extractant_mol_l,
        "TOPO": recipe.extractant_mol_l,
        "diluent": fs.boundary["diluent"] / recipe.organic_to_aqueous_ratio,
    }
    makeup_kg_h = {s: n * raw_l_h * mass[s] for s, n in makeup.items()}
    fill_kg = {
        s: 1000 * sum(volumes.values()) * n * mass[s] for s, n in initial.items()
    }
    service = fs.model().water_service
    period = service["period_h"]
    treatment_kg_h = {k: n / period for k, n in service["gross_treatment_kg"].items()}
    wash_mol_h = service["wash_water_mol"] / period
    project_treatment = service["treatment_payer"] == "project"
    # Use nominal strip water and charge cake-wash water to the treatment payer.
    fresh_water = liquor.volume_m3_h
    if project_treatment:
        fresh_water += wash_mol_h * brines.WATER_MOLAR_MASS_KG / 1000
    # Strip neutralization belongs to the downstream liquor cleanup.
    rates = makeup_kg_h | {
        "scrub_HCl31": acid * raw_l_h * MASS_KG_PER_MOL["HCl31"],
        "strip_HCl31": liquor.species_mol_h["Cl"] * MASS_KG_PER_MOL["HCl31"],
        "saponification_NaOH": saponification * raw_l_h * MASS_KG_PER_MOL["NaOH"],
    }
    treatment_prices = service["treatment_prices_usd_kg"]
    if project_treatment:
        rates.update(
            {k: n for k, n in treatment_kg_h.items() if k != "sludge"},
            softening_sludge=treatment_kg_h["sludge"],
        )
    prices = (
        {
            "scrub_HCl31": screening.hcl_31pct_solution_price,
            "strip_HCl31": screening.hcl_31pct_solution_price,
            "saponification_NaOH": screening.naoh_price,
        }
        | unit_prices
        | treatment_prices
        | {"softening_sludge": treatment_prices["sludge"]}
    )
    recovery.unquantified_water_transfers = (
        "recovered_acid_water",
        "scrub_dilution",
        "aqueous_organic_transfer",
    )
    return RecoveryBuild(
        applicability=assessment,
        liquor=liquor,
        liquor_port=translator.outlet,
        unit_prices=unit_prices,
        costing=RecoveryCosting(
            purchases={
                k: Purchase(
                    n * units.kg / units.hr,
                    (
                        price * usd_per(units.kg)
                        if (price := prices.get(k)) is not None
                        else None
                    ),
                    "waste" if k == "softening_sludge" else "chemical",
                )
                for k, n in rates.items()
            },
            first_fill={k: FirstFill(n, prices.get(k)) for k, n in fill_kg.items()},
            working_volumes_m3=volumes,
            aqueous_dissolution_kg_h={"HBTA": dissolved * raw_l_h * mass["HBTA"]},
        ),
        side_streams={
            **{
                name: SideStream("organic", hourly(amounts), units.mol / units.hr)
                for name, amounts in losses.items()
            },
            "raffinate": aqueous_stream(physical),
            "water_service": aqueous_stream(
                fs.model().water_allocation["water_service"]["physical_component_mol"]
            ),
            "scrub_waste": aqueous_stream(ion_flows(scrub.aqueous_out)),
            "strip_to_acid_recovery": aqueous_stream(ion_flows(strip.aqueous_out)),
            "recovered_hcl": aqueous_stream(ion_flows(recovered)),
            "regeneration_discharge": aqueous_stream(
                {
                    "Li": strip.organic_out["lithium-carrier"],
                    "reaction_water": saponification,
                }
            ),
        },
        duties={
            **power,
            "power": UtilityDuty(sum(d.quantity for d in power.values()), units.kW),
            "heat": UtilityDuty(0.0, units.MJ / units.hr),
            "fresh_water": UtilityDuty(fresh_water, units.m**3 / units.hr),
            **{
                f"{s}_makeup": UtilityDuty(n, units.kg / units.hr)
                for s, n in makeup_kg_h.items()
            },
            **{f"{s}_first_fill": UtilityDuty(n, units.kg) for s, n in fill_kg.items()},
            **{
                k: UtilityDuty(n, units.kg / units.hr)
                for k, n in treatment_kg_h.items()
            },
            "softening_wash_water": UtilityDuty(wash_mol_h, units.mol / units.hr),
            "scrub_hcl": UtilityDuty(acid * raw_l_h, units.mol / units.hr),
            "strip_gross_hcl": UtilityDuty(
                recovery.gross_hcl_mol * raw_l_h, units.mol / units.hr
            ),
            "strip_fresh_hcl": UtilityDuty(
                liquor.species_mol_h["Cl"], units.mol / units.hr
            ),
            "neutralization_naoh": UtilityDuty(
                liquor.species_mol_h["H"], units.mol / units.hr
            ),
            "saponification_naoh": UtilityDuty(
                saponification * raw_l_h, units.mol / units.hr
            ),
        },
    )
