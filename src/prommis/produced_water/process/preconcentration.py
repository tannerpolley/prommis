#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Native NF and RO replays and component-accounted MVR concentration."""

import math
from dataclasses import asdict, dataclass, replace
from importlib import import_module

from pyomo.common.errors import ApplicationError
from pyomo.environ import ConcreteModel, assert_optimal_termination, value
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from idaes.core import FlowsheetBlock
from idaes.core.util.exceptions import InitializationError
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.util.scaling import calculate_scaling_factors

from prommis.produced_water.extraction.stage import MolarFlowParameters
from prommis.produced_water.process.cleanup_and_evaporation import add_mvr_separator
from prommis.produced_water.process.costing import mvr_power_kw

from .pitzer_scaling import ScalingScreen, liquid_scaling_state, screen_stage
from .preconcentration_screening import (
    CLOSURE_RTOL,
    WATER,
    CarbonateBasis,
    Liquid,
    charge_record,
    prepare_feed,
    screen_receiver,
)

NO_CARBON = CarbonateBasis("unavailable", None, "not evaluated by the membrane model")


class StageStop(ValueError):
    def __init__(self, disposition, reason, **details):
        super().__init__(reason)
        self.disposition = disposition
        self.details = details


def require_watertap():
    try:
        import_module("watertap")
    except ModuleNotFoundError as exc:
        if exc.name != "watertap":
            raise
        raise StageStop(
            "missing_dependency", "Install optional WaterTAP 1.8.0 for NF or RO"
        ) from exc


def balances(feed, *outlets):
    output = {
        e: math.fsum(out.mol_h.get(e, 0.0) for out in outlets)
        for e in sorted(feed.mol_h.keys() | {e for out in outlets for e in out.mol_h})
    }
    components = {}
    for e, n in output.items():
        incoming = feed.mol_h.get(e, 0.0)
        residual = n - incoming
        scale = max(incoming, n)
        components[e] = {
            "mol_h": residual,
            "relative": residual / scale if scale else 0.0,
        }
    streams = (feed, *outlets)
    charges = [charge_record(s.mol_h, s.component_charge) for s in streams]
    charge = {s.name: c for s, c in zip(streams, charges, strict=True)}
    same_charges = all(
        stream.component_charge[e] == feed.component_charge.get(e)
        for stream in outlets
        for e in stream.mol_h
    )
    mass_out = math.fsum(out.mass_kg_h for out in outlets)
    mass_in = feed.mass_kg_h
    mass_scale = max(mass_in, mass_out)
    mass_residual = mass_out - mass_in
    mass = {
        "kg_h": mass_residual,
        "relative": mass_residual / mass_scale if mass_scale else 0.0,
    }
    nonnegative = all(
        n >= 0 for stream in (feed, *outlets) for n in stream.mol_h.values()
    )
    passed = (
        nonnegative
        and same_charges
        and all(
            abs(r["relative"]) <= CLOSURE_RTOL
            for r in (mass, *components.values(), *charges)
        )
    )
    return dict(
        passed=passed,
        nonnegative=nonnegative,
        mass=mass,
        components=components,
        charge=charge,
        consistent_charges=same_charges,
    )


@dataclass(frozen=True)
class Stage:
    name: str
    feed: Liquid
    forward: Liquid
    side: Liquid
    utilities: dict
    coverage: str
    details: dict
    limiting_liquids: tuple[Liquid, ...]

    def record(self, scaling):
        closure = balances(self.feed, self.forward, self.side)
        bulk = (self.feed, self.side if self.name == "NF" else self.forward)
        return {
            "name": self.name,
            "coverage": self.coverage,
            "details": self.details,
            "feed": self.feed.record(),
            "forward": self.forward.record(),
            "side": self.side.record(),
            "utility": self.utilities,
            "closure": closure,
            "side_fraction": {
                e: self.side.mol_h.get(e, 0.0) / n
                for e, n in self.feed.mol_h.items()
                if n > 0
            },
            "scaling": screen_stage(
                scaling,
                bulk=tuple(liquid_scaling_state(liq.name, liq) for liq in bulk),
                limiting=tuple(
                    liquid_scaling_state(liq.name, liq) for liq in self.limiting_liquids
                ),
            ),
        }


def _mcas_liquid(name, state, ions, *, pressure=None):
    flow = {
        e: 3600 * value(state.flow_mol_phase_comp["Liq", j]) for e, j in ions.items()
    }
    return Liquid(
        name,
        flow,
        3.6e6 * value(state.flow_vol_phase["Liq"]),
        "native MCAS solution volume",
        value(state.temperature) - 273.15,
        value(state.pressure) if pressure is None else pressure,
        NO_CARBON,
        "WaterTAP MCAS dissolved component flow",
        component_charge={
            e: 0 if e == WATER else value(state.params.charge_comp[j])
            for e, j in ions.items()
        },
        charge_basis="WaterTAP MCAS dissolved components",
        molar_mass_g_mol={
            e: 1000 * value(state.params.mw_comp[j]) for e, j in ions.items()
        },
        conditions_basis=(
            "native membrane state at local feed-side pressure"
            if pressure is not None
            else "native process outlet temperature and pressure"
        ),
    )


def replay_nf():
    """Replay the owner flow sheet (Li/Mg/Cl) including its native pump."""
    require_watertap()
    from prommis.nanofiltration.nf_brine import main

    try:
        model = main()
    except (ApplicationError, InitializationError, RuntimeError, ValueError) as exc:
        raise StageStop("model_or_solve_error", f"Native NF replay: {exc}") from exc
    fs = model.fs
    unit = fs.unit
    ions = {WATER: WATER, "Li": "Li_+", "Mg": "Mg_2+", "Cl": "Cl_-"}
    feed = _mcas_liquid("NF feed", unit.feed_side.properties_in[0], ions)
    retentate = _mcas_liquid("NF reject", unit.feed_side.properties_out[0], ions)
    permeate = _mcas_liquid("NF permeate", unit.mixed_permeate[0], ions)
    local = tuple(
        _mcas_liquid(
            f"NF {location} interface",
            unit.feed_side.properties_interface[0, x],
            ions,
            pressure=bulk.pressure_pa,
        )
        for x, location, bulk in ((0, "inlet", feed), (1, "outlet", retentate))
    )
    power_kw = value(fs.pump.control_volume.work[0]) / 1000
    details = dict(
        area_m2=value(unit.area),
        recovery=value(unit.recovery_vol_phase[0, "Liq"]),
        rejection_li=value(unit.rejection_intrinsic_phase_comp[0, "Liq", ions["Li"]]),
        owner="prommis.nanofiltration.nf_brine",
        feed_pressure_pa=feed.pressure_pa,
        pump_inlet_pressure_pa=value(fs.pump.inlet.pressure[0]),
    )
    return Stage(
        "NF",
        feed,
        permeate,
        retentate,
        {"pump_electric_kw": power_kw, "basis": "native NF pump"},
        "reference_only",
        details,
        local,
    )


RO_IONS = {WATER: WATER, "Na": "Na_+", "Cl": "Cl_-", "Ca": "Ca_2+", "SO4": "SO4_2-"}


@dataclass(frozen=True)
class ROConfiguration:
    """Native water/solute transport and hydraulic specification for the MCAS replay."""

    diffusivity_m2_s: dict
    permeability_m_s: dict
    membrane_area_m2: float
    water_permeability_m_pa_s: float
    permeate_pressure_pa: float
    channel_height_m: float
    spacer_porosity: float
    length_m: float
    chloride_range_m_s: tuple[float, float] | None = None


RO_REFERENCE = ROConfiguration(
    {"Na": 1.33e-9, "Cl": 2.03e-9, "Ca": 1e-9, "SO4": 1e-9},
    {"Na": 3.5e-8, "Ca": 3.5e-8, "SO4": 3.5e-8},
    37,
    4.2e-12,
    101325,
    0.001,
    0.9,
    16,
)


def replay_ro(config=RO_REFERENCE, *, fixed_chloride=None):
    """Execute WaterTAP 1.8.0 test_RO_with_MCAS_NaCl_CaSO4's first square solve."""
    require_watertap()
    ModuleType = import_module("watertap.core").ModuleType
    get_solver = import_module("watertap.core.solvers").get_solver
    MCASParameterBlock = import_module(
        "watertap.property_models.multicomp_aq_sol_prop_pack"
    ).MCASParameterBlock
    ro = import_module("watertap.unit_models.reverse_osmosis_0D")

    model = ConcreteModel()
    model.fs = fs = FlowsheetBlock(dynamic=False)
    fs.props = MCASParameterBlock(
        solute_list=[RO_IONS[e] for e in config.diffusivity_m2_s],
        diffusivity_data={
            ("Liq", RO_IONS[e]): d for e, d in config.diffusivity_m2_s.items()
        },
        material_flow_basis="mass",
    )
    fs.unit = unit = ro.ReverseOsmosis0D(
        property_package=fs.props,
        has_pressure_change=True,
        concentration_polarization_type=ro.ConcentrationPolarizationType.calculated,
        mass_transfer_coefficient=ro.MassTransferCoefficient.calculated,
        pressure_change_type=ro.PressureChangeType.calculated,
        module_type=ModuleType.spiral_wound,
    )
    fractions = {"Na": 11122e-6, "Cl": 20101.6e-6, "Ca": 382e-6, "SO4": 2136e-6}
    fractions[WATER] = 1.0 - math.fsum(fractions.values())
    for e, frac in fractions.items():
        unit.inlet.flow_mass_phase_comp[0, "Liq", RO_IONS[e]].fix(frac / 3.6)
    inlet = unit.feed_side.properties[0, unit.first_element]
    outlet = unit.feed_side.properties[0, unit.length_domain.last()]
    inlet.assert_electroneutrality(defined_state=True, adjust_by_ion=RO_IONS["Cl"])
    cl_adjustment = (
        value(inlet.flow_mass_phase_comp["Liq", RO_IONS["Cl"]]) - fractions["Cl"] / 3.6
    )

    unit.inlet.pressure[0].fix(5e6)
    unit.inlet.temperature[0].fix(298.15)
    unit.area.fix(config.membrane_area_m2)
    unit.A_comp.fix(config.water_permeability_m_pa_s)
    chloride = unit.B_comp[0, RO_IONS["Cl"]]
    for e, permeability in config.permeability_m_s.items():
        unit.B_comp[0, RO_IONS[e]].fix(permeability)
    if fixed_chloride is not None:
        chloride.fix(fixed_chloride)
    unit.permeate.pressure[0].fix(config.permeate_pressure_pa)
    unit.feed_side.channel_height.fix(config.channel_height_m)
    unit.feed_side.spacer_porosity.fix(config.spacer_porosity)
    unit.length.fix(config.length_m)

    for e, scale in {WATER: 1, "Na": 1e2, "Cl": 1e2, "Ca": 1e4, "SO4": 1e4}.items():
        fs.props.set_default_scaling(
            "flow_mass_phase_comp", scale, index=("Liq", RO_IONS[e])
        )
    calculate_scaling_factors(unit)
    dof = degrees_of_freedom(model)
    if dof != 0 or chloride.fixed or not unit.eq_electroneutrality_permeate[0].active:
        raise StageStop(
            "invalid_specification",
            "RO requires zero DOF and dependent chloride permeability",
            dof=dof,
            initialized=False,
        )
    try:
        unit.initialize()
    except (ApplicationError, InitializationError, RuntimeError) as exc:
        raise StageStop(
            "model_or_solve_error", f"Native RO initialization: {exc}", dof=dof
        ) from exc
    solve_dof = degrees_of_freedom(model)
    if solve_dof != 0:
        raise StageStop(
            "invalid_specification",
            "RO specification changed during initialization",
            dof=solve_dof,
        )
    try:
        assert_optimal_termination(get_solver().solve(model))
    except (ApplicationError, RuntimeError) as exc:
        raise StageStop(
            "model_or_solve_error", f"Native RO solve: {exc}", dof=solve_dof
        ) from exc
    feed = _mcas_liquid("RO feed", inlet, RO_IONS)
    retentate = _mcas_liquid("RO retentate", outlet, RO_IONS)
    permeate = _mcas_liquid("RO permeate", unit.mixed_permeate[0], RO_IONS)
    local = tuple(
        _mcas_liquid(
            f"RO {name} interface",
            unit.feed_side.properties_interface[0, x],
            RO_IONS,
            pressure=bulk.pressure_pa,
        )
        for x, name, bulk in (
            (unit.first_element, "inlet", feed),
            (unit.length_domain.last(), "outlet", retentate),
        )
    )
    chloride_value = value(chloride)
    native_range = (value(chloride.lb), value(chloride.ub))
    in_native_range = native_range[0] <= chloride_value <= native_range[1]
    bounds = config.chloride_range_m_s
    in_membrane_range = (
        None if bounds is None else bounds[0] <= chloride_value <= bounds[1]
    )
    # Water flux / (rho A) is the native SD equation's local net driving pressure.
    net_driving_pa = {
        x: value(
            unit.flux_mass_phase_comp[0, x, "Liq", WATER]
            / (unit.dens_solvent * unit.A_comp[0, WATER])
        )
        for x in (unit.first_element, unit.length_domain.last())
    }
    details = dict(
        owner="WaterTAP 1.8.0 test_RO_with_MCAS_NaCl_CaSO4",
        configuration=asdict(config),
        dof_before_initialize=dof,
        dof_before_solve=solve_dof,
        chloride_fixed=chloride.fixed,
        native_permeate_electroneutrality=unit.eq_electroneutrality_permeate[0].active,
        chloride_permeability_m_s=chloride_value,
        watertap_chloride_bounds_m_s=native_range,
        within_watertap_range=in_native_range,
        within_membrane_range=in_membrane_range,
        chloride_feed_adjustment_kg_s=cl_adjustment,
        net_driving_pressure_pa=net_driving_pa,
        water_recovery=value(unit.recovery_vol_phase[0, "Liq"]),
    )
    hydraulic = (
        (feed.pressure_pa - config.permeate_pressure_pa) * feed.volume_l_h / 3.6e9
    )
    coverage = (
        "reference_only"
        if in_native_range
        and in_membrane_range is not False
        and min(net_driving_pa.values()) > 0
        else "outside_domain"
    )
    return Stage(
        "RO",
        feed,
        retentate,
        permeate,
        {
            "hydraulic_kw": hydraulic,
            "pump_electric_kw": None,
            "basis": "Q ΔP from permeate pressure; pump efficiency unspecified",
        },
        coverage,
        details,
        local,
    )


def mvr(feed, *, evaporation_kg_h, product_density_kg_l, vapor_rating_kg_h=None):
    """Solve the component-flow split at a declared hot-liquor state and density."""
    if feed.temperature_c is None or feed.pressure_pa is None:
        raise StageStop(
            "data_limited",
            "MVR requires local hot-liquor temperature and absolute pressure",
        )
    water_kg_h = feed.water_kg_h
    if water_kg_h is None:
        raise StageStop(
            "data_limited", "MVR requires a quantified solvent-water inventory"
        )
    if not math.isfinite(evaporation_kg_h):
        raise StageStop(
            "invalid_specification", "MVR evaporation target must be finite"
        )
    if not 0 <= evaporation_kg_h < water_kg_h:
        raise StageStop(
            "outside_domain",
            "MVR evaporation target requires positive residual solvent and no trim water",
        )
    if (
        not math.isfinite(product_density_kg_l)
        or product_density_kg_l <= 0
        or feed.volume_l_h is None
    ):
        raise StageStop(
            "data_limited",
            "MVR requires feed solution volume and a specified concentrate density",
        )
    if vapor_rating_kg_h is not None and (
        not math.isfinite(vapor_rating_kg_h) or vapor_rating_kg_h <= 0
    ):
        raise StageStop(
            "invalid_specification", "MVR vapor capacity must be finite and positive"
        )

    model = ConcreteModel()
    model.fs = fs = FlowsheetBlock(dynamic=False)
    fs.props = MolarFlowParameters(
        phase="Liq",
        species=tuple(feed.mol_h),
        declared_volume=True,
        molar_mass_kg_mol={e: feed.mass_g_mol(e) / 1000 for e in feed.mol_h},
    )
    unit = add_mvr_separator(fs, fs.props)
    unit.split_fraction[0, "vapor", WATER].fix(evaporation_kg_h / water_kg_h)
    for e, n in feed.mol_h.items():
        unit.mixed_state[0].flow_mol_comp[e].fix(n)
        calculate_variable_from_constraint(
            unit.split_fraction[0, "concentrate", e], unit.sum_split_frac[0, e]
        )
        for name in ("concentrate", "vapor"):
            state = getattr(unit, f"{name}_state")[0]
            calculate_variable_from_constraint(
                state.flow_mol_comp[e], unit.material_splitting_eqn[0, name, e]
            )
    amounts = {e: value(unit.concentrate_state[0].flow_mol_comp[e]) for e in feed.mol_h}
    mass = math.fsum(n * feed.mass_g_mol(e) / 1000 for e, n in amounts.items())
    concentrate = replace(
        feed,
        name="MVR concentrate",
        mol_h=amounts,
        volume_l_h=mass / product_density_kg_l,
        density_basis="specified concentrate solution density",
        quantity_state="model_result",
        derivation="IDAES component-flow separator; retained solutes and closed carbon scenario",
    )
    vapor = Liquid(
        "MVR vapor",
        {e: value(unit.vapor_state[0].flow_mol_comp[e]) for e in feed.mol_h},
        None,
        "vapor/condensate volume not specified",
        feed.temperature_c,
        feed.pressure_pa,
        NO_CARBON,
        "IDAES water evaporation; zero entrainment scenario",
        molar_mass_g_mol=feed.molar_mass_g_mol,
        component_charge=feed.component_charge,
        charge_basis=feed.charge_basis,
    )
    actual = vapor.water_kg_h
    exceeds_rating = vapor_rating_kg_h is not None and actual > vapor_rating_kg_h
    return Stage(
        "MVR",
        feed,
        concentrate,
        vapor,
        {
            "reference_electric_kw": mvr_power_kw(actual),
            "basis": "PrOMMiS strip MVR duty per kg condensate",
        },
        "outside_domain" if exceeds_rating else "conditional",
        {
            "evaporation_kg_h": actual,
            "product_density_kg_l": product_density_kg_l,
            "vapor_rating_kg_h": vapor_rating_kg_h,
            "exceeds_vapor_rating": exceeds_rating,
            "limits": [
                "Brine boiling-point rise and heat/compression envelope unresolved",
                "Closed carbon and no entrainment assumed",
            ],
        },
        (replace(concentrate, name="MVR limiting hot liquor"),),
    )


@dataclass(frozen=True)
class TrainConfiguration:
    name: str
    stages: tuple[str, ...] = ()
    mvr_evaporation_kg_h: float | None = None
    mvr_product_density_kg_l: float | None = None
    mvr_temperature_c: float | None = None
    mvr_pressure_pa: float | None = None
    mvr_carbonate: CarbonateBasis | None = None
    mvr_vapor_rating_kg_h: float | None = None


def run_train(
    assay,
    fresh_l_h,
    config,
    *,
    temperature_c,
    pressure_pa,
    carbonate,
    scaling=None,
    delivery=False,
    chemistry_evidence=(),
    membrane_replays=None,
    stage_builders=None,
):
    """Report comparisons, or return a qualified handoff for live route admission."""
    if scaling is None:
        scaling = ScalingScreen()
    if tuple(config.stages) != tuple(
        s for s in ("NF", "RO", "MVR") if s in config.stages
    ):
        raise ValueError("Use an ordered subset of NF, RO and MVR")
    feed = prepare_feed(
        assay,
        fresh_l_h,
        temperature_c=temperature_c,
        pressure_pa=pressure_pa,
        carbonate=carbonate,
    )
    forward = feed.liquid
    stages, sides = [], []
    stop = None
    for technology in config.stages:
        try:
            builder = (stage_builders or {}).get(technology)
            if builder is not None:
                stage = builder(forward, config)
                if stage.name != technology or stage.feed != forward:
                    raise StageStop(
                        "outside_domain", "Stage does not match the delivered inlet"
                    )
            elif technology in ("NF", "RO"):
                require_watertap()
                stage = (membrane_replays or {}).get(technology)
                if stage is None or not _matches_replay(technology, forward, stage):
                    raise StageStop(
                        "data_limited",
                        f"{technology} membrane and solute transport coverage is unavailable "
                        "for the supplied assay and operating conditions",
                    )
            elif technology == "MVR":
                stage = _mvr_stage(forward, config)
            else:
                raise ValueError(f"Unknown pre-concentration stage: {technology}")
            if forward.closure_only_analytes:
                stage = _retain_replay_provenance(stage, forward)
            record = stage.record(scaling)
        except StageStop as exc:
            stop = {
                "stage": technology,
                "disposition": exc.disposition,
                "reason": str(exc),
                **exc.details,
            }
            break
        except (
            InitializationError,
            ApplicationError,
            ArithmeticError,
            RuntimeError,
        ) as exc:
            stop = {
                "stage": technology,
                "disposition": "model_or_solve_error",
                "reason": f"{type(exc).__name__}: {exc}",
            }
            break
        stages.append(record)
        forward = stage.forward
        sides.append(stage.side)
        if not record["closure"]["passed"]:
            stop = {
                "stage": technology,
                "disposition": "balance_failure",
                "reason": "Stage balance tolerance exceeded",
            }
        elif stage.details.get("engine_driving_pressure_positive") is False or any(
            p is not None and p <= 0
            for p in stage.details.get("net_driving_pressure_pa", {}).values()
        ):
            stop = {
                "stage": technology,
                "disposition": "outside_domain",
                "reason": "Nonpositive net driving pressure",
                "net_driving_pressure_pa": stage.details.get(
                    "net_driving_pressure_pa",
                    stage.details.get("min_engine_net_driving_pressure_pa"),
                ),
            }
        elif stage.details.get("engine_driving_pressure_positive", True) is None or any(
            p is None or not math.isfinite(p)
            for p in stage.details.get("net_driving_pressure_pa", {}).values()
        ):
            stop = {
                "stage": technology,
                "disposition": "data_limited",
                "reason": "Unresolved osmotic reference state",
            }
        elif record["scaling"]["blocks"]:
            feed_blocks = [
                block
                for block in record["scaling"]["blocks"]
                if block["location"] == stage.feed.name
            ]
            stop = {
                "stage": technology,
                "disposition": "scaling_block",
                "reason": feed_blocks or record["scaling"]["blocks"],
                "first_binding_location": "feed" if feed_blocks else "evaluated outlet",
                "first_binding_water_recovery": 0.0 if feed_blocks else None,
            }
        elif stage.coverage != "supported" or record["scaling"]["unresolved"]:
            stop = {
                "stage": technology,
                "disposition": (
                    stage.coverage if stage.coverage != "supported" else "data_limited"
                ),
                "reason": (
                    "Unresolved scaling screen"
                    if stage.coverage == "supported"
                    else stage.details.get(
                        "limits",
                        ["Unit replay alone does not establish transport coverage"],
                    )
                ),
                "scaling_unresolved": record["scaling"]["unresolved"],
            }
        if stop:
            break
    balance = balances(feed.liquid, forward, *sides)
    if not stop and not balance["passed"]:
        stop = {
            "stage": config.name,
            "disposition": "balance_failure",
            "reason": "Train balance tolerance exceeded",
        }
    if delivery:
        handoff = replace(
            feed,
            liquid=forward,
            conditioning_operations=tuple(s["name"] for s in stages),
            side_streams={s.name: s for s in sides},
            qualification_findings=tuple(stages),
        )
        if stop:
            _refuse_delivery(config, handoff, stop, balance)
        return handoff
    receiver = screen_receiver(feed, forward, chemistry_evidence=chemistry_evidence)
    if not config.stages and receiver.disposition != "inside_domain":
        stop = {
            "stage": "receiver",
            "disposition": receiver.disposition,
            "reason": (
                receiver.native.reasons
                if receiver.native and receiver.native.reasons
                else [
                    check.reason for check in receiver.checks if check.state != "pass"
                ]
            ),
        }
    volume_recovery = (
        None if forward.volume_l_h is None else 1 - forward.volume_l_h / fresh_l_h
    )
    initial_li = feed.liquid.mol_h.get("Li", 0.0)
    li_retention = forward.mol_h.get("Li", 0.0) / initial_li if initial_li else None
    return dict(
        configuration=asdict(config),
        stop=stop,
        stages=stages,
        receivers=receiver.record(),
        balance=balance,
        li_retention=li_retention,
        solution_volume_removal_fraction=volume_recovery,
        requested_train_completed=len(stages) == len(config.stages),
    )


def _refuse_delivery(config, handoff, stop, balance):
    from .routes import MaterialApplicabilityError, RouteApplicability

    status = stop["disposition"]
    execution = {
        "model_or_solve_error": "numerical_failure",
        "numerical_failure": "numerical_failure",
        "balance_failure": "numerical_failure",
        "missing_dependency": "missing_dependency",
        "boundary_undecided": "boundary_undecided",
    }.get(status)
    raise MaterialApplicabilityError(
        RouteApplicability(
            config.name,
            handoff.source.name,
            (
                "outside_domain"
                if status
                in ("outside_domain", "scaling_block", "invalid_specification")
                else "data_limited"
            ),
            closure=handoff.closure,
            operation=stop["stage"],
            reason=str(stop["reason"]),
            actual=stop,
            units="stage record",
            basis="delivered liquid",
            limit="supported stage with closed balances and resolved, clear scaling",
            evidence=config.stages,
            partial_result={"handoff": handoff, "balance": balance},
            execution_reason=execution,
        )
    )


def _matches_replay(technology, liquid, stage):
    """Use a native replay only at its proved material, volumetric and operating basis."""
    return (
        stage.name == technology
        and liquid.mol_h.keys() == stage.feed.mol_h.keys()
        and all(
            liquid.component_charge[e] == stage.feed.component_charge[e]
            for e in liquid.mol_h
        )
        and liquid.volume_l_h is not None
        and math.isclose(liquid.volume_l_h, stage.feed.volume_l_h, rel_tol=CLOSURE_RTOL)
        and liquid.temperature_c == stage.feed.temperature_c
        and liquid.pressure_pa
        == stage.details.get("pump_inlet_pressure_pa", stage.feed.pressure_pa)
        and all(
            math.isclose(n, stage.feed.mol_h[e], rel_tol=CLOSURE_RTOL)
            for e, n in liquid.mol_h.items()
        )
    )


def _retain_replay_provenance(stage, feed):
    def annotate(liquid):
        return replace(
            liquid,
            closure_only_analytes=liquid.closure_only_analytes
            | feed.closure_only_analytes,
        )

    return replace(
        stage,
        feed=annotate(stage.feed),
        forward=annotate(stage.forward),
        side=annotate(stage.side),
        limiting_liquids=tuple(annotate(liquid) for liquid in stage.limiting_liquids),
    )


def _mvr_stage(forward, config):
    if None in (
        config.mvr_evaporation_kg_h,
        config.mvr_product_density_kg_l,
        config.mvr_temperature_c,
        config.mvr_pressure_pa,
        config.mvr_carbonate,
    ):
        raise StageStop(
            "data_limited",
            "Supply MVR evaporation, density, local T/P and carbonate basis",
        )
    conditioned = replace(
        forward,
        name="MVR hot feed",
        temperature_c=config.mvr_temperature_c,
        pressure_pa=config.mvr_pressure_pa,
        carbonate=config.mvr_carbonate,
        conditions_basis="imposed hot-liquor temperature and pressure",
    )
    return mvr(
        conditioned,
        evaporation_kg_h=config.mvr_evaporation_kg_h,
        product_density_kg_l=config.mvr_product_density_kg_l,
        vapor_rating_kg_h=config.mvr_vapor_rating_kg_h,
    )
