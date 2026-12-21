#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
r"""
Produced-Water Lithium Solvent-Extraction Plant
===============================================

Author: Tanner Polley

This flowsheet models an integrated produced-water lithium extraction and refining plant
converting Mars Hill oilfield brine into battery-grade lithium carbonate
(:math:`\ge 99.5\%\;\text{Li}_2\text{CO}_3`, :math:`\text{Na} \le 100\;\text{mg/kg dry Li}_2\text{CO}_3`).

Implementation
--------------

The plant couples ten steady-state process sections in a single Pyomo/IDAES model:

1. Four-stage countercurrent solvent extraction using D2EHDTPA/BuPhen with live ePC-SAFT
   liquid-liquid phase equilibrium
2. Acid stripping and organic cleanup with closed organic recycle
3. Plant-scale sizing and REE-style capital and operating costing
4. Crude lithium carbonate precipitation and hot-water cake washing
5. Bicarbonation flash (:math:`\text{CO}_2` dissolution), ion-exchange polishing,
   thermal decarbonation flash, and finished carbonate drying and packaging
6. Optional bleed-return recycle from bicarbonation back to crude carbonation

Degrees of Freedom
------------------

Ten operating controls specify the plant when fixed for a square solve (0 degrees of freedom)
and are released during levelized-cost optimization (10 degrees of freedom):

* Upstream extraction and stripping: organic-to-aqueous ratio ``O_A``, BuPhen molarity ``B``,
  extractant-to-lithium supply ratio ``S``, and strip aqueous-to-organic ratio
  ``strip_aqueous_to_organic``
* Downstream carbonate finishing: bicarbonation temperature ``cold_C`` and total pressure
  ``cold_total_bar``, decarbonation temperature ``hot_C`` and CO2 excess pressure
  ``hot_excess_bar``, purge fraction ``bleed_fraction``, and heat-recovery effectiveness
  ``sensible_recovery``

Default Flowsheet Specifications
--------------------------------

============================================================= ========== ====================
Description                                                   Value      Units
============================================================= ========== ====================
Raw brine feed capacity                                       1000       :math:`\text{m}^3/\text{h}`
Extraction stages                                             4          :math:`\text{stages}`
Target product purity                                         >= 99.5    :math:`\text{wt}\%`
Target product sodium impurity                                <= 100     mg/kg dry Li2CO3
============================================================= ========== ====================

The integrated plant requires ``epcsaft 0.2.2`` and ``epcsaft-pse 0.3.0``. See
``docs/tutorials/produced_water/lithium_setup.md``.
"""

import logging
import math
import os
import re
import tempfile
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field, replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from unittest.mock import patch

import pyomo.environ as pe
from pyomo.util.infeasible import find_infeasible_bounds, find_infeasible_constraints

from idaes.core.util.model_statistics import degrees_of_freedom

from prommis.produced_water.finishing.finishing import (
    check_finishing_salts,
    failed_checks,
)

# Plotting helpers are re-exported for the tutorial's ``pw.plot_*`` calls.
# pylint: disable-next=unused-import
from prommis.produced_water.plotting import (
    LCE_BENCHMARKS,
    MARS_HILL_ENGINEERING_LEVERS,
    MARS_HILL_SENSITIVITY_DRIVERS,
    PFD_UNIT_REGISTRY,
    extraction_profile,
    plot_buphen_sensitivity,
    plot_control_sensitivity,
    plot_cost_breakdown,
    plot_cost_sensitivity,
    plot_cost_uncertainty,
    plot_cost_waterfall,
    plot_extraction_profile,
    plot_flowsheet,
    plot_purge_tradeoff,
)
from prommis.produced_water.process import reporting, waters
from prommis.produced_water.process.costing import CARBONATE_KG_MOL, economic_basis
from prommis.produced_water.process.feeds import D2_ROUTE_NAME
from prommis.produced_water.process.routes import (
    MARS_HILL_CAKE_REPLAY,
    SideStream,
    require_optional,
)
from prommis.produced_water.process.waters import BrineFeed as BrineFeed


@dataclass(frozen=True)
class SolventSystem:
    """Solvent-extraction chemistry, stage count, and economic parameter overrides."""

    name: str = "D2EHDTPA-Figiel"
    stages: int = 4
    ln_K_Li_Mg_Ca: tuple[float, float, float] | None = None
    packet_id: str | None = None
    entrainment_l_per_l: float | None = None
    unit_prices: dict[str, float] = field(default_factory=dict)
    design_range: dict | None = None
    strip_fractions: dict[str, float] | None = None
    strip_hcl_limit_mol_l: float | None = None
    modifier_volume_fractions: dict[str, float] | None = None


D2EHDTPA_BUPHEN = SolventSystem()


def screen_routes(brine, routes=None):
    """Return applicability for each recovery route on a site or mg/L assay."""
    from prommis.produced_water.process.feeds import D2Route, resolve_brine

    assay = resolve_brine(brine)
    return tuple(
        route.screen(assay) for route in ((D2Route(),) if routes is None else routes)
    )


def _d2_route(system, physical_water, design_point, **options):
    from prommis.produced_water.process.feeds import D2Route

    return D2Route(
        solvent=system.name,
        stages=system.stages,
        design_range=system.design_range,
        design_point=design_point,
        physical_water=physical_water,
        packet_id=system.packet_id,
        ln_K_Li_Mg_Ca=system.ln_K_Li_Mg_Ca,
        entrainment_l_per_l=system.entrainment_l_per_l,
        strip_fractions=system.strip_fractions,
        strip_hcl_limit_mol_l=system.strip_hcl_limit_mol_l,
        modifier_volume_fractions=system.modifier_volume_fractions,
        unit_prices=system.unit_prices,
        **options,
    )


def _screen_integrated(brine, solvent, physical_water, design_point):
    return _d2_route(solvent, physical_water, design_point).screen_feed(
        brine, integrated=True
    )


def operating_window(brine, *, solvent=None, physical_water=False, design_point=None):
    """Screen a fresh-feed assay against the estimated D2EHDTPA/BuPhen window.

    Accepts a site name/ID, :class:`BrineFeed`, or ion concentrations in mg/L.
    A rejected assay returns its diagnostic and no square recipe. The envelope
    uses a retained lithium recycle estimate. A ``design_point`` can override the
    selected recipe within that envelope.
    """
    result, _ = _screen_integrated(
        brine, solvent or D2EHDTPA_BUPHEN, physical_water, design_point
    )
    return result.details


def build_extraction_cascade(
    stages=None,
    *,
    O_A=None,
    B=None,
    S=None,
    solvent="D2EHDTPA-Figiel",
    site=None,
    brine=None,
    synthetic_softened=None,
    physical_water=False,
):
    """Build and initialize a standalone countercurrent extraction cascade.

    With no feed specified, use the softened MS2 teaching feed. Supplying a
    site or assay uses its reported ions unless synthetic softening is requested.
    For that feed, omitted controls are selected from the fresh-lithium basis.
    """
    from prommis.produced_water.extraction import d2ehdtpa_buphen_accounts as accounts
    from prommis.produced_water.process import feeds as records

    system = (
        solvent
        if isinstance(solvent, SolventSystem)
        else SolventSystem(solvent, stages=3)
    )
    stages = system.stages if stages is None else stages
    accounts.validate_stage_count(stages)
    if system.entrainment_l_per_l is not None:
        accounts.validate_entrainment(system.entrainment_l_per_l)
    teaching_feed = brine is None and site is None
    if synthetic_softened is None:
        synthetic_softened = teaching_feed
    assay = records.resolve_brine(brine if brine is not None else site or "MS2")
    if gaps := records.required_analyte_gaps(assay):
        raise accounts.OutsideDomain(records.missing_analyte_diagnostic(gaps))
    raw = assay.to_raw_feed() if isinstance(assay, BrineFeed) else assay
    limits = accounts.merge_design_range(accounts.CALIBRATED_RANGE, system.design_range)
    controls = {k: v for k, v in dict(B=B, S=S, O_A=O_A).items() if v is not None}
    lithium = (
        0.0
        if isinstance(assay, BrineFeed) and assay.ions_mg_l.get("Li") == 0
        else raw["mol"]["Li"]
    )
    if lithium == 0:
        accounts.extractor_inlet_lithium(lithium, limits, recycled_li_fraction=0.0)
    if teaching_feed:
        controls = dict(B=1.0, S=1.5, O_A=1.8153) | controls
    elif len(controls) < 3:
        controls = accounts.square_recipe(
            lithium, limits, stages, design_point=controls, recycled_li_fraction=0.0
        )
        controls.pop("strip_aqueous_to_organic")
    accounts.site_supply(
        controls["B"],
        controls["S"],
        controls["O_A"],
        stages,
        site_basis_li_mol_l=lithium,
        design_range=limits,
    )
    chemistry = records.extraction_chemistry(
        system.name, ln_k=system.ln_K_Li_Mg_Ca, packet_id=system.packet_id
    )
    feed = records.extraction_feed(
        raw,
        system.name,
        synthetic_softened=synthetic_softened,
        physical_water=physical_water,
        packet_id=chemistry["packet"],
    )
    design = controls | {
        "Sr_decade": 0.0,
        "site_basis_li_mol_l": lithium,
        "ln_K_Li_Mg_Ca": chemistry["ln_k"],
    }
    recycle_assumed = accounts.internal_organic_recycle_assumed(controls["O_A"])
    from prommis.produced_water.extraction import d2ehdtpa_buphen_stage as d2_stage
    from prommis.produced_water.extraction import stage

    with equilibrium_output():
        model = d2_stage.build_flowsheet(
            feed,
            solvent=system.name,
            stages=stages,
            scenario=design,
            design_range=limits,
            packet_id=chemistry["packet"],
            raffinate_entrainment_l=system.entrainment_l_per_l or 0.0,
        )
        profile = d2_stage.single_contact_profile(model, design)
        stage.initialize(model, [profile] * stages)
        d2_stage.decisions(model)
    model.internal_organic_recycle_assumed = recycle_assumed
    return model


def solve_extraction_cascade(model):
    """Solve a standalone D2EHDTPA/BuPhen extraction cascade and return the solver result."""
    from prommis.produced_water.extraction import stage
    from prommis.produced_water.extraction.d2ehdtpa_buphen_accounts import (
        internal_organic_recycle_assumed,
    )

    with TemporaryDirectory() as logs, equilibrium_output():
        result = stage.solve(model, Path(logs) / "extraction_cascade.log")
    model.internal_organic_recycle_assumed = internal_organic_recycle_assumed(
        pe.value(model.case.decisions["O_A"])
    )
    result["internal_organic_recycle_assumed"] = model.internal_organic_recycle_assumed
    return result


def _square_solver():
    # The public conda installation includes the executable IPOPT interface.
    # Keep the fixed upstream recipe near its initialized bound values.
    return pe.SolverFactory(
        "ipopt",
        options=dict(
            tol=1e-9,
            bound_relax_factor=0,
            bound_push=1e-11,
            bound_frac=1e-11,
            mu_init=1e-8,
            max_iter=90,
        ),
    )


def condition_feed(feed, raw_l_h, *, conditioning="bypass", **options):
    """Prepare a bypass, whole-water softening or a TrainConfiguration delivery.

    Softening accepts the recipe and service arguments of softened_handoff.
    Trains accept run_train options, including an optional scaling screen.
    """
    from prommis.produced_water.process.preconcentration_screening import (
        CarbonateBasis,
        prepare_feed,
    )

    if not math.isfinite(raw_l_h) or raw_l_h <= 0:
        raise ValueError("Raw water flow must be finite and positive")
    if conditioning == "softening":
        from prommis.produced_water.process.softening import softened_handoff

        return softened_handoff(feed, raw_l_h, **options)
    conditions = {
        "temperature_c": feed.temperature_c,
        "pressure_pa": None,
        "carbonate": CarbonateBasis.from_assay(feed),
    } | options
    if conditioning == "bypass":
        return prepare_feed(feed, raw_l_h, **conditions)
    from prommis.produced_water.process.preconcentration import (
        TrainConfiguration,
        run_train,
    )

    if not isinstance(conditioning, TrainConfiguration):
        raise ValueError(f"Unknown feed conditioning: {conditioning}")
    return run_train(feed, raw_l_h, conditioning, delivery=True, **conditions)


def build_upstream(
    model=None,
    *,
    brine=None,
    site="MarsHill",
    route=None,
    conditioning=None,
    conditioning_options=None,
    solvent=None,
    stages=None,
    capacity_m3_h=1000,
    square_start=False,
    square_solver=None,
    design_point=None,
    physical_water=False,
    objective_inputs=None,
):
    """Attach a recovery route and shared crude-carbonate plant to a ConcreteModel.

    With an explicit route, configure D2-only solvent, stages, design point and
    physical-water settings on that route. The default selects the Mars Hill D2
    benchmark recipe for the default assay and solvent. Capacity changes resize
    the equipment on that chemistry basis. An admitted route defaults to bypass
    unless it declares conditioning. Pass "softening" or a TrainConfiguration
    and supply operating and service inputs in conditioning_options.
    """
    from prommis.produced_water.process.feeds import D2Route, resolve_brine

    if route is not None and (
        solvent is not None
        or stages is not None
        or design_point is not None
        or physical_water
    ):
        raise ValueError(
            "Configure solvent, stages, design_point and physical_water on the explicit route"
        )
    if route is None:
        system = solvent or D2EHDTPA_BUPHEN
        if stages is not None:
            system = replace(system, stages=stages)
        replay_system = replace(system, unit_prices={}) == D2EHDTPA_BUPHEN
        route = _d2_route(
            system,
            physical_water,
            design_point,
            replay_mars_hill=(
                brine is None
                and site == "MarsHill"
                and replay_system
                and not physical_water
                and design_point is None
            ),
        )
    feed = resolve_brine(site if brine is None else brine)
    if not math.isfinite(capacity_m3_h) or capacity_m3_h <= 0:
        raise ValueError("Plant capacity must be finite and positive")
    inputs = (objective_inputs or {}) | {"capacity_m3_h": capacity_m3_h}
    if isinstance(route, D2Route):
        inputs["unit_prices"] = inputs.get("unit_prices", {}) | dict(
            route.unit_prices or {}
        )
        route = replace(route, unit_prices=inputs["unit_prices"])
    basis = economic_basis(inputs)
    raw_l_h = capacity_m3_h * 1000
    if isinstance(route, D2Route):
        assessment = route.screen(feed, integrated=True)
    else:
        assessment = route.screen(feed)
    assessment.require_admissible()
    options = dict(getattr(route, "conditioning_options", {})) | (
        conditioning_options or {}
    )
    if conditioning is None:
        conditioning = getattr(route, "conditioning", "bypass")
    handoff = None
    if hasattr(route, "admit") and isinstance(feed, BrineFeed):
        require_optional("epcsaft")
        if conditioning == "bypass" and isinstance(route, D2Route) and not options:
            handoff = route.prepare_handoff(feed, raw_l_h)
        else:
            if conditioning == "softening":
                options["unit_prices"] = basis["unit_prices"] | (
                    options.get("unit_prices") or {}
                )
            handoff = condition_feed(
                feed, raw_l_h, conditioning=conditioning, **options
            )
        delivery = route.admit(handoff)
        delivery.applicability.require_admissible()
        build_options = {}
    else:
        # Raw-only routes and historical molar records perform their own admission.
        if conditioning != "bypass" or options:
            raise ValueError(
                "Conditioning requires a BrineFeed and live route admission"
            )
        delivery = feed
        build_options = {"raw_l_h": raw_l_h}
    model = pe.ConcreteModel() if model is None else model
    model.economic_basis = basis
    if handoff is not None:
        model.feed_handoff = handoff
        if handoff.treatment_accounts:
            model.softening = handoff.treatment_accounts["washed"]
            model.water_allocation = handoff.treatment_accounts["allocation"]
            model.water_service = handoff.treatment_accounts["water_service"]
    with costing_output(), equilibrium_output():
        model.recovery = recovery = route.build(
            model,
            delivery,
            square=square_start,
            square_solver=square_solver,
            **build_options,
        )
        if recovery.liquor.raw_l_h != raw_l_h:
            raise ValueError(
                "Recovery liquor raw feed rate does not match plant capacity"
            )
        from prommis.produced_water.finishing.unified_flowsheet import (
            build_upstream as compose,
        )

        model, controls = compose(
            model,
            feed=feed,
            recovery=recovery,
            square=square_start,
            objective_inputs=basis,
        )
    model.operating_controls = controls
    model.operating_basis = {name: pe.value(var) for name, var in controls.items()}
    return model


def add_finishing_package(
    model,
    *,
    finishing_return_route="none",
    bleed_return=None,
    square_start=None,
    flash_builder=None,
    crude_cake_mother_mol_kg=None,
    crude_cake_hardness_kg_kg=None,
):
    """Attach the modular, extraction-agnostic battery-grade Li2CO3 finishing package onto ``model``.

    Connects cake wash, cold CO2 bicarbonation, ion-exchange polishing, hot thermal decarbonation
    with economizer, and drying/milling to the crude Li2CO3 stream produced upstream.
    """
    from prommis.produced_water.finishing.unified_flowsheet import (
        add_finishing_package as _add_finishing_package,
    )

    with costing_output(), equilibrium_output():
        model, controls = _add_finishing_package(
            model,
            bleed_return=bleed_return or finishing_return_route,
            square=square_start,
            flash_builder=flash_builder,
            crude_cake_mother_mol_kg=crude_cake_mother_mol_kg,
            crude_cake_hardness_kg_kg=crude_cake_hardness_kg_kg,
        )
    model.operating_controls = controls
    model.operating_basis = {name: pe.value(var) for name, var in controls.items()}
    return model


def build(
    model=None,
    *,
    brine=None,
    site="MarsHill",
    route=None,
    conditioning=None,
    conditioning_options=None,
    solvent=None,
    stages=None,
    finishing_return_route="none",
    capacity_m3_h=1000,
    square_start=False,
    square_solver=None,
    objective_inputs=None,
    bleed_return=None,
    flash_builder=None,
    design_point=None,
    physical_water=False,
    crude_cake_mother_mol_kg=None,
    crude_cake_hardness_kg_kg=None,
):
    """Build the complete upstream + finishing plant onto ``model`` (creating one if omitted).

    Pass a Pyomo ``ConcreteModel`` as ``model`` (standard IDAES/PrOMMiS pattern), plus optional
    ``brine`` (:class:`BrineFeed` or ``{ion: mg_L}`` dict), ``site``, ``solvent``
    (:class:`SolventSystem`), or ``stages`` to customize the plant. A ``design_point``
    mapping overrides the selected square controls within the selected range.
    Configure these D2-only options on the route when supplying an explicit route.
    Set ``physical_water=True`` to use the feed water mass instead of the nominal
    calibration inventory. The optional crude-cake assays supply K and Cl in
    mol/kg of mother liquor and Ca and Mg in kg/kg of crude lithium carbonate.

    When the installed IDAES ``Flash`` accepts ``phase_outlet_map``, the two finishing
    flashes are IDAES ``Flash`` units on the ePC-SAFT electrolyte property package and the
    economizer is an IDAES ``HeatExchanger``. Otherwise the finishing train uses the
    reactive electrolyte flash and the algebraic economizer. ``flash_builder`` overrides
    the choice.
    """
    model = build_upstream(
        model,
        brine=brine,
        site=site,
        route=route,
        conditioning=conditioning,
        conditioning_options=conditioning_options,
        solvent=solvent,
        stages=stages,
        capacity_m3_h=capacity_m3_h,
        square_start=square_start,
        square_solver=square_solver,
        objective_inputs=objective_inputs,
        design_point=design_point,
        physical_water=physical_water,
    )
    return add_finishing_package(
        model,
        finishing_return_route=finishing_return_route,
        bleed_return=bleed_return,
        square_start=square_start,
        flash_builder=flash_builder,
        crude_cake_mother_mol_kg=crude_cake_mother_mol_kg,
        crude_cake_hardness_kg_kg=crude_cake_hardness_kg_kg,
    )


def set_operating_conditions(model, **settings):
    """Fix the built route and finishing controls at their recipe or supplied values."""
    unknown = settings.keys() - model.operating_controls.keys()
    if unknown:
        raise ValueError(f"Unknown controls: {sorted(unknown)}")
    for name, var in model.operating_controls.items():
        var.fix(settings.get(name, model.operating_basis[name]))


def set_scaling(model):
    """Use IPOPT gradient scaling for the coupled balances and cost objective."""
    model.ipopt_scaling = {"nlp_scaling_method": "gradient-based"}


def initialize_system(model):
    """Initialize the finishing units from the retained upstream feed and cake assay."""
    from prommis.produced_water.process import strip_and_carbonation as carbonation

    with costing_output(), equilibrium_output():
        # Select the carbonation branch and seed its equilibrium for the current feed.
        carbonation.seed_equilibrium(model.fs)
        model.initialize_finishing()


def solve_system(model):
    """Solve the coupled balances and return the finished product and cost accounts."""
    check_finishing_salts(model)
    options = dict(
        tol=1e-8,
        max_iter=180,
        bound_relax_factor=0,
        bound_push=1e-11,
        bound_frac=1e-11,
        mu_init=1e-8,
        hessian_approximation="exact",
        # Apply the balance tolerance to acceptable-level exits too.
        OF_acceptable_constr_viol_tol=1e-10,
    )
    if degrees_of_freedom(model) == 0:
        # The closure report converts the flash residual to kg/h at plant scale.
        options.update(tol=1e-10, constr_viol_tol=1e-10, OF_acceptable_iter=0)
    with TemporaryDirectory() as scratch, equilibrium_output():
        log = Path(scratch) / "ipopt.log"
        result = pe.SolverFactory("ipopt").solve(
            model, options=options | model.ipopt_scaling, logfile=str(log)
        )
        pe.assert_optimal_termination(result)
        from prommis.produced_water.process.strip_and_carbonation import (
            check_carbonation_solution,
        )

        check_carbonation_solution(model.fs)
        row, costs, diagnostics = model.report_solution(log.read_text())
    errors = failed_checks(row, diagnostics)
    if errors:
        raise ValueError(", ".join(errors))
    dof = degrees_of_freedom(model)
    if model.finishing_cake.source == MARS_HILL_CAKE_REPLAY and dof == 0:
        model.replay_square_solved = True
    if model.recovery.applicability.route == D2_ROUTE_NAME:
        from prommis.produced_water.extraction.d2ehdtpa_buphen_accounts import (
            internal_organic_recycle_assumed,
        )

        row.update(
            water_mass_basis=model.brine_window.get("water_mass_basis"),
            water_mol_l=model.brine_window.get("water_mol_l"),
            design_range_extrapolated=model.brine_window.get(
                "design_range_extrapolated", False
            ),
            internal_organic_recycle_assumed=internal_organic_recycle_assumed(
                pe.value(model.recovery.controls["O_A"])
            ),
        )
    return row | {
        "overall_pct": pe.value(model.fs.raw_to_crude) * row["recovery_pct"],
        "dof": dof,
        "ipopt_iterations": diagnostics["ipopt_iterations"],
        "finishing_accounts": costs,
        "result": flowsheet_result(model, diagnostics=diagnostics),
    }


def add_costing(model):
    """Combine the attached upstream and finishing accounts on an annual finished-product basis."""
    fs = model.fs
    fs.finished_t_y = pe.Expression(expr=fs.finishing_costing.finished_t_y)
    fs.delivered_cost_usd_y = pe.Expression(
        expr=fs.finishing_costing.delivered_cost_usd_y
    )


def optimize_model(model, *, finishing_return_fraction=0.0, bleed_return_fraction=None):
    """Release the operating controls and minimize cost per tonne of finished carbonate."""
    if bleed_return_fraction is None:
        bleed_return_fraction = finishing_return_fraction
    if not 0 <= bleed_return_fraction <= 1:
        raise ValueError("Bleed return fraction must lie in [0, 1]")
    loop = model.fs.component("finishing_return")
    if loop is not None:
        loop.fraction.set_value(bleed_return_fraction)
    elif bleed_return_fraction:
        raise ValueError("Build with a bleed return destination first")
    if (
        loop is None
        and getattr(model, "replay_square_solved", False)
        and model.fs.bicarbonation.k.is_variable_type()
        and model.recovery.optimize is not None
    ):
        # Use the incumbent only if the current values still satisfy the live
        # model, to the coupled NLP's solve tolerance. Prices can change too.
        with equilibrium_output():
            feasible = (
                next(find_infeasible_bounds(model, tol=1e-8), None) is None
                and next(find_infeasible_constraints(model, tol=1e-8), None) is None
            )
            cost = pe.value(model.obj.expr, exception=False) if feasible else None
        if cost is not None and math.isfinite(cost):
            model.replay_cost_ceiling = pe.Constraint(expr=model.obj.expr <= cost)
            try:
                return model.recovery.optimize(model, solve_system)
            finally:
                model.del_component(model.replay_cost_ceiling)
    if model.recovery.optimize is not None:
        return model.recovery.optimize(model, solve_system)
    for var in model.operating_controls.values():
        var.unfix()
    return solve_system(model)


class SweepPoint(dict):
    """Keep the detached result out of the tutorial's numeric DataFrame columns."""

    def __init__(self, values, result):
        super().__init__(values)
        self.result = result


@contextmanager
def _sweep_state(model):
    """Restore the caller's solution and control freedom even on a failed solve."""
    square_solved = getattr(model, "replay_square_solved", None)
    variables = [(v, v.value) for v in model.component_data_objects(pe.Var)]
    controls = [(v, v.fixed) for v in model.operating_controls.values()]
    dryer = model.fs.product_handling
    limits = [*dryer.grade_constraint.values(), dryer.purity_constraint[0]]
    active = [c for c in limits if c.active]

    def restore():
        for var, start in variables:
            var.set_value(start, skip_validation=True)

    try:
        for var, _ in controls:
            var.fix()
        yield restore, active
    finally:
        restore()
        for var, fixed in controls:
            if fixed:
                var.fix()
            else:
                var.unfix()
        for constraint in active:
            constraint.activate()
        if square_solved is not None:
            model.replay_square_solved = square_solved
        elif hasattr(model, "replay_square_solved"):
            del model.replay_square_solved


def screen_operating_controls(model):
    """Release one control per solve. Each returned row carries its snapshot in .result."""
    rows = []
    with _sweep_state(model) as (restore, _):
        base_cost = solve_system(model)["total_usd_t"]
        for name, var in model.operating_controls.items():
            restore()
            base = pe.value(var)
            var.unfix()
            try:
                row = solve_system(model)
                rows.append(
                    SweepPoint(
                        {
                            "control": name,
                            "base": base,
                            "optimum": pe.value(var),
                            "lower": var.lb,
                            "upper": var.ub,
                            "base_usd_t": base_cost,
                            "opt_usd_t": row["total_usd_t"],
                            "savings_usd_t": base_cost - row["total_usd_t"],
                            "overall_pct": row["overall_pct"],
                            "Na_ppm": row["Na_ppm"],
                        },
                        replace(
                            row["result"],
                            scenario_id=f"{row['result'].scenario_id}/control/{name}",
                        ),
                    )
                )
            finally:
                var.fix(base)
    return rows


def sweep_finishing_bleed(model, bleeds):
    """Relax dryer limits and keep the original specification in each row's .result."""
    rows = []
    with _sweep_state(model) as (_, active):
        for constraint in active:
            constraint.deactivate()
        for bleed in bleeds:
            model.operating_controls["bleed_fraction"].fix(bleed)
            row = solve_system(model)
            result = replace(
                row["result"],
                scenario_id=f"{row['result'].scenario_id}/bleed/{bleed!r}",
            )
            product, economics = result.product, result.economics
            rows.append(
                SweepPoint(
                    {
                        "Bleed (%)": 100.0 * bleed,
                        "Cost (USD/t)": (
                            economics.usd_t
                            if economics.usd_t is not None
                            else economics.hypothetical_usd_t
                        ),
                        "Na (ppm solids)": product.mg_kg_solids["Na"],
                        "Na (mg/kg carbonate)": product.mg_kg_lce["Na"],
                    },
                    result,
                )
            )
    return rows


def costing_summary(model, row=None):
    """Expose the signed annual ledger and the tutorial's per-tonne groupings."""
    result = _stored_result(model, row)
    if result is not None:
        e, route_id, reason = result.economics, result.route_id, result.cost_reason
    else:
        route_id = model.recovery.applicability.route
        dryer = getattr(model.fs, "product_handling", None)
        product = reporting.product_snapshot(dryer) if dryer is not None else None
        e = (
            reporting.economics_snapshot(model, product)
            if hasattr(model, "plant_inputs")
            else None
        )
        reason = e.withheld_reason if e else "plant accounts unavailable"
    summary = {
        "economics": e,
        "accounts": e.accounts if e else {},
        "total_usd_t": e.usd_t if e else None,
        "withheld_reason": reason,
        "hypothetical_usd_t": e.hypothetical_usd_t if e else None,
    }
    if e is None:
        return summary
    summary.update(
        finished_lce_t_y=e.production_t_y,
        saleable_t_y=e.saleable_t_y,
        total_tpc_musd=None if e.installed_usd is None else e.installed_usd / 1e6,
        annual_usd=e.annual_usd,
        basis=e.basis,
    )
    # Physical production can still normalize component charges before the
    # accounts reconcile. Only the reporting ledger releases a delivered cost.
    tonnes = e.production_t_y
    if (
        not tonnes
        or tonnes <= 0
        or any(a.annual_usd is None for a in e.accounts.values())
    ):
        return summary

    def annual(*categories):
        return math.fsum(
            a.annual_usd for a in e.accounts.values() if a.category in categories
        )

    credit = -annual("credit")
    gross = annual("chemical", "utility", "waste", "overhead")
    summary.update(
        capex_usd_t=annual("capital", "first_fill") / tonnes,
        fom_usd_t=annual("fixed") / tonnes,
        vom_usd_t=(gross - credit) / tonnes,
        gross_vom_usd_t=gross / tonnes,
        water_credit_usd_y=credit,
        water_credit_usd_t=credit / tonnes,
    )
    if (
        e.usd_t is not None
        and route_id == D2_ROUTE_NAME
        and "plant/BuPhen" in e.accounts
    ):
        exposure = reporting.purchase_sensitivity(e, "BuPhen")
        direct = e.accounts["plant/BuPhen"].annual_usd / tonnes
        summary.update(
            buphen_vom_usd_t=direct,
            other_vom_usd_t=summary["vom_usd_t"] - direct,
            buphen_kg_per_t=exposure.kg_t,
            buphen_price_usd_kg=exposure.price_usd_kg,
        )
    return summary


def input_register(model):
    """Read the current route, controls, specifications and purchase basis."""
    fs, recovery = getattr(model, "fs", None), model.recovery
    result = _capture(model, solved=False)
    rows = []

    def add(section, name, val, units, origin, status="Fixed input"):
        rows.append(
            {
                "Section": section,
                "Input": name,
                "Value": str(val),
                "Units": units,
                "Status / Bounds": status,
                "Origin & Why": origin,
            }
        )

    feed = result.feed
    source = feed.source.locator if feed and feed.source else result.site_name
    add("Feed & scale", "Raw brine site", result.site_name, "—", source)
    if feed and "Li" in feed.ions_mg_l:
        add("Feed & scale", "Fresh-feed lithium", feed.ions_mg_l["Li"], "mg/L", source)
    add(
        "Feed & scale", "Raw brine feed capacity", result.raw_l_h / 1000, "m3/h", source
    )
    add("Recovery", "Scenario", result.scenario_id, "—", source)
    add("Recovery", "Route", result.route_id, "—", result.disposition)
    if result.conditioning:
        add("Recovery", "Conditioning", ", ".join(result.conditioning), "—", source)
    if result.applicability.evidence:
        add(
            "Recovery",
            "Route evidence",
            ", ".join(result.applicability.evidence),
            "—",
            result.route_id,
        )
    details = result.applicability.details
    for key in (
        "formulation_id",
        "recipe_id",
        "cycle_basis",
        "loading_evidence_ids",
        "elution_transfer_evidence_ids",
        "collected_cut",
        "water_mass_basis",
        "water_basis",
        "diluent",
        "packet",
    ):
        if details.get(key):
            add("Recovery", key, details[key], "—", result.route_id)
    for check in result.applicability.checks:
        if check.quantity in details.get("requested_recipe", {}):
            add("Recovery recipe", check.quantity, check.value, check.unit, check.basis)
    for key, unit in (
        ("temperature_c", "°C"),
        ("pressure_pa", "Pa"),
        ("O/A", "L/L"),
        ("fe_g_l", "g/L"),
        ("acidity_mol_l", "mol/L"),
    ):
        if details.get(key) is not None:
            add("Recovery recipe", key, details[key], unit, result.route_id)
    for key, item in recovery.duties.items():
        add(
            "Recovery duty",
            key,
            pe.value(item.quantity),
            str(item.units),
            result.route_id,
            "Model duty",
        )
    for key, volume in recovery.costing.working_volumes_m3.items():
        add(
            "Recovery inventory",
            key,
            pe.value(volume),
            "m3",
            result.route_id,
            "Model volume",
        )
    for key, item in recovery.costing.first_fill.items():
        add(
            "First fill",
            key,
            pe.value(item.mass_kg),
            "kg",
            result.route_id,
            "Initial inventory",
        )
        add(
            "First fill",
            key + " price",
            (
                pe.value(item.price_usd_kg)
                if item.price_usd_kg is not None
                else "unavailable"
            ),
            "USD/kg",
            result.route_id,
        )
    check_units = {c.quantity: c.unit for c in result.applicability.checks}
    for name, control in result.controls.items():
        recipe = result.recipe.get("operating_basis", {}).get(name)
        origin = control["label"]
        if recipe is not None:
            origin += f" (build value {recipe})"
        state = "Fixed" if control["fixed"] else "Free"
        add(
            "Operating control",
            name,
            control["value"],
            check_units.get(name, control["units"]),
            origin,
            f"{state} [{control['lower']}, {control['upper']}]",
        )

    if result.route_id == D2_ROUTE_NAME:
        _d2_inputs(model, add)
    if hasattr(model, "tbp_train"):
        recipe = model.tbp_train.recipe
        for name in (
            "recycle_fraction",
            "scrub_recycle_fraction",
            "entrainment_fraction",
            "loss_fraction",
            "dissolution_fraction",
        ):
            add(
                "Recovery recipe",
                name,
                getattr(recipe, name),
                "fraction",
                result.route_id,
            )
    for path in (
        "carbonation.splitter.split_fraction",
        "mother_liquor_return.fraction",
        "carbonation_mother_link.fraction",
        "finishing_bleed_link.fraction",
        "hot_wash.wash_ratio",
        "hot_wash.displacement",
        "ix_polishing.divalent_slip",
        "decarbonation.co2_capture",
        "product_handling.cake_moisture",
        "carbonation.cake_moisture",
    ):
        param = fs.find_component(path) if fs is not None else None
        if param is not None:
            if param.is_indexed():
                param = param[0, "recycle"]
            add(
                "Process settings",
                path,
                pe.value(param),
                str(pe.units.get_units(param)),
                param.name,
            )
    if hasattr(fs, "product_handling"):
        dryer = fs.product_handling
        for (_, species), c in dryer.grade_constraint.items():
            add(
                "Grade limit",
                "Max " + species,
                pe.value(c.upper),
                "mg/kg dry Li2CO3",
                c.name,
                "Active" if c.active else "Relaxed",
            )
        c = dryer.purity_constraint[0]
        add(
            "Grade limit",
            "Minimum Li2CO3 purity",
            100 * pe.value(c.lower),
            "wt%",
            c.name,
            "Active" if c.active else "Relaxed",
        )

    basis = getattr(model, "economic_basis", {})
    for key, unit in (
        ("operating_hours", "h/y"),
        ("reporting_year", "year"),
        ("discount_rate", "fraction"),
        ("operating_life", "y"),
        ("crf", "1/y"),
        ("operators", "per shift"),
        ("supervisors", "per shift"),
        ("engineers", "persons"),
        ("engineer_paid_hours", "h/person/y"),
        ("finishing_operators", "per shift"),
        ("cooling_price_usd_gj", "USD/GJ"),
        ("di_polishing_usd_m3", "USD/m3"),
        ("water_price_usd_gal", "USD/US gal"),
        ("energy_factor", "factor"),
        ("capital_factor", "factor"),
    ):
        if key in basis:
            add(
                "Economics (QGESS)",
                key.replace("_", " ").capitalize(),
                f"{basis[key]:,g}" if key == "operating_hours" else f"{basis[key]:g}",
                unit,
                "Scenario economic basis",
            )
    plant = getattr(model, "plant_inputs", {}).get("purchases")
    if plant is None:
        plant = {k: (p.rate, p.price) for k, p in recovery.costing.purchases.items()}
    quotes = (details.get("cost_basis") or {}).get("prices", {})
    finishing = getattr(getattr(fs, "finishing_costing", None), "purchases", {})
    for section, purchases in (
        ("Plant purchases", plant),
        ("Finishing purchases", finishing),
    ):
        for key, (_, price) in purchases.items():
            origin = (
                "Scenario price" if key in basis.get("unit_prices", {}) else section
            )
            if key in quotes:
                origin += f" (source year {quotes[key]['source_year']})"
            add(
                section,
                key,
                pe.value(price) if price is not None else "unavailable",
                str(pe.units.get_units(price)) if price is not None else "—",
                origin,
                "Unit price",
            )
    return rows


def _d2_inputs(model, add):
    from prommis.produced_water.extraction.d2ehdtpa_buphen_route import formulation

    case = model.case
    add(
        "Recovery", "Extraction stages", len(model.fs.stages), "stages", "Built cascade"
    )
    for name, mass in formulation(model).items():
        add(
            "Formulation",
            name,
            pe.value(mass),
            "kg/m3 organic",
            "Charged organic formulation",
        )
    problem = case.chemistry.problem
    add(
        "Recovery",
        "Extraction temperature",
        problem.T,
        "K",
        "Equilibrium specification",
    )
    add("Recovery", "Extraction pressure", problem.P, "Pa", "Equilibrium specification")
    add(
        "Recovery",
        "Exchange ln K (Li, Mg, Ca)",
        case.design["ln_K_Li_Mg_Ca"],
        "—",
        case.packet_id,
    )
    for key, unit in (
        ("strip_fractions", "fraction"),
        ("entrainment_l_per_l", "L/L"),
        ("modifier_volume_fractions", "fraction"),
        ("strip_hcl_limit_mol_l", "mol/L"),
        ("moisture", "mass fraction"),
        ("wash_volumes", "volumes"),
        ("concentrate_li_mol_kg", "mol Li/kg water"),
        ("carbonation_temperature_k", "K"),
    ):
        if key in case.process_assumptions:
            add(
                "Process settings",
                key,
                case.process_assumptions[key],
                unit,
                model.recovery.process_case,
            )


def unit_inventory(model):
    """Return every process unit model on ``model.fs`` with its class and PFD label.

    Plain ``UnitModelBlock``s on the flowsheet hold equipment cost accounts, and a unit nested
    inside another unit (the ``MSContactor`` core of each ``SolventExtraction``) is part of
    its parent, so neither is listed.
    """
    from idaes.core import UnitModelBlock, UnitModelBlockData

    def is_unit(block):
        return isinstance(block, UnitModelBlockData) and not isinstance(
            block, UnitModelBlock
        )

    rows = []
    for block in model.fs.component_data_objects(pe.Block, descend_into=True):
        if not is_unit(block) or is_unit(block.parent_block()):
            continue
        cls = type(block).__name__.removeprefix("_Scalar")
        module = {c.__name__: c.__module__ for c in type(block).__mro__}[cls]
        spec = PFD_UNIT_REGISTRY.get(block.name)
        rows.append(
            {
                "Unit model": block.name,
                "PFD label": spec.label if spec else "—",
                "Class": cls,
                "Library": {"prommis": "PrOMMiS", "idaes": "IDAES"}.get(
                    module.split(".")[0], module
                ),
            }
        )
    return rows


def _capture(model, *, solved, scenario_id=None, diagnostics=None, recipe=None):
    fs = getattr(model, "fs", None)
    feed = getattr(getattr(model, "feed_handoff", None), "source", None)
    assessment = model.recovery.applicability
    site = feed.source.sample_id if feed and feed.source else assessment.feed
    stage = None
    if solved:
        stage = "recovery"
        for component, name in (
            ("carbonation", "carbonation"),
            ("product_handling", "finishing"),
            ("finishing_costing", "costing"),
        ):
            if hasattr(fs, component):
                stage = name
    return reporting.site_route_result(
        model,
        scenario_id=scenario_id
        or getattr(model, "scenario_id", None)
        or getattr(model, "economic_basis", {}).get("scenario_id", "flowsheet"),
        site_id=site,
        solve_state="solved" if solved else "not_run",
        last_completed_stage=stage,
        diagnostics=diagnostics,
        recipe=recipe,
    )


def _molar_stream(
    label, origin, amounts, factor, volume=None, *, phase="aqueous", masses=None
):
    stream = SideStream(
        phase,
        {k: n * factor for k, n in amounts.items()},
        pe.units.mol / pe.units.hr,
        volume,
    )
    return reporting.stream_snapshot(stream, label, origin, mass_g_mol=masses)


def _d2_streams(model, q, conditions):
    """Add only the organic circuit built for the D2 tutorial."""
    from prommis.produced_water.extraction.d2ehdtpa_buphen_accounts import (
        MOLAR_MASS_KG_MOL,
    )

    fs, chemistry = model.fs, model.case.chemistry
    mixture, recycle = chemistry.mixture, fs.organic_recycle
    masses = {
        k: 1000 * n
        for k, n in zip(mixture.component_ids, mixture.parameters.molar_masses)
    }
    masses["ha"] = 1000 * MOLAR_MASS_KG_MOL["D2EHDTPA"]
    loaded = fs.strip.unit.mscontactor.organic_inlet_state[0].flow_mol_comp
    volume = recycle.loaded_volume_l
    for key in ("raw", "raffinate", "loaded", "barren"):
        conditions[key] = (chemistry.problem.T - 273.15, chemistry.problem.P / 1e5)
    return {
        "loaded": _molar_stream(
            "Loaded organic",
            "extraction",
            loaded,
            q,
            volume * q,
            phase="organic",
            masses=masses,
        ),
        "barren": _molar_stream(
            "Barren organic",
            "regeneration",
            recycle.returned,
            q,
            (volume - recycle.strip_entrained_volume_l) * q,
            phase="organic",
            masses=masses,
        ),
    }


def flowsheet_result(model, *, scenario_id=None, diagnostics=None):
    """Detach a solved model, including the internal streams on the tutorial PFD."""
    fs, recovery = getattr(model, "fs", None), model.recovery
    q = recovery.liquor.raw_l_h
    extra, conditions = {}, {}
    if recovery.applicability.route == D2_ROUTE_NAME and hasattr(fs, "organic_recycle"):
        extra.update(_d2_streams(model, q, conditions))
    if hasattr(fs, "carbonation"):
        from prommis.produced_water.process import carbonation

        carbon = fs.carbonation
        extra["cleaned"] = _molar_stream(
            "Cleaned liquor",
            "cleanup",
            fs.cleanup.filter.filtrate_state[0].flow_mol_comp,
            q,
        )
        extra["concentrate"] = _molar_stream(
            "MVR concentrate",
            "concentration",
            fs.concentration.concentrate_state[0].flow_mol_comp,
            q,
        )
        extra["purge"] = _molar_stream(
            "Carbonation purge",
            "carbonation",
            carbon.net_mother_mol_h,
            1,
            masses={"C": waters.MOLAR_MASS["C"] + 3 * waters.MOLAR_MASS["O"]},
        )
        if not hasattr(fs, "crude_kg_h"):
            extra["crude"] = reporting.stream_snapshot(
                SideStream(
                    "solid", {"Li2CO3": carbon.crystal_kg_h}, pe.units.kg / pe.units.hr
                ),
                "Crude Li2CO3",
                "carbonation",
            )
        if hasattr(model, "plant_inputs"):
            conditions["crude"] = conditions["purge"] = (
                model.plant_inputs["carbonation_temperature_k"] - 273.15,
                carbonation.PRESSURE_PA / 1e5,
            )
    if hasattr(fs, "bicarbonation"):
        from prommis.produced_water.finishing.finishing import water_saturation_bar

        cold, hot = fs.bicarbonation, fs.decarbonation
        batches = 1000 * cold.circulation
        amounts = {i: cold.component(f"filtrate_{i}") for i in hot.liquid_mol_comp}
        mw = waters.MOLAR_MASS
        masses = {s: mw[k] for s, k in reporting.SPECIES_LABELS.items() if k in mw}
        masses.update(
            {
                "hydronium-cation": 3 * mw["H"] + mw["O"],
                "hydroxide-anion": mw["H"] + mw["O"],
                "carbonate-anion": mw["C"] + 3 * mw["O"],
                "bicarbonate-anion": mw["HCO3"],
                "carbon-dioxide": mw["C"] + 2 * mw["O"],
            }
        )
        extra["filtrate"] = _molar_stream(
            "Bicarb filtrate",
            "bicarbonation",
            amounts,
            batches,
            cold.filtrate_volume_m3 * batches * 1000,
            masses=masses,
        )
        conditions["filtrate"] = (cold.tc, cold.pc)
        t = pe.value(hot.th)
        conditions["finishing_bleed"] = (
            t,
            water_saturation_bar(t, saturation_model=model.saturation_model)
            + pe.value(hot.excess),
        )
    result = _capture(
        model,
        solved=True,
        scenario_id=scenario_id,
        diagnostics=diagnostics,
        recipe={"conditions": conditions},
    )
    return replace(result, streams=MappingProxyType(dict(result.streams) | extra))


def _stored_result(model, row):
    if isinstance(model, reporting.SiteRouteResult):
        return model
    if isinstance(row, reporting.SiteRouteResult):
        return row
    if isinstance(row, SweepPoint):
        return row.result
    return row.get("result") if isinstance(row, dict) else None


def _result(model, row):
    result = _stored_result(model, row)
    if result is not None or model is None:
        return result
    return flowsheet_result(model)


def _grade_text(product):
    status = {True: "on-spec", False: "off-spec", None: "unknown"}[product.compliant]
    assays = [reporting.format_grade(product, j) for j in product.specification.limits]
    purity = product.purity_pct if product.purity_pct is not None else "unknown"
    return "; ".join([f"{purity} wt% Li2CO3 ({status})", *assays])


def _d2_metal_rates(stream):
    """The organic complexes each contain one mole of their named metal."""

    def metal(complex_id, element):
        n = stream.components.get(complex_id)
        return None if n is None else n * waters.MOLAR_MASS[element] / 1000

    return metal("lib2a", "Li"), metal("naa", "Na")


def _stream_values(key, stream, result):
    volume = None if stream.volume_l_h is None else stream.volume_l_h / 1000
    kg = stream.kg_h
    li = kg.get("Li", kg.get("lithium-cation"))
    na = kg.get("Na", kg.get("sodium-cation"))
    if kg.get("Li2CO3") is not None:
        li = kg["Li2CO3"] * 2 * waters.MOLAR_MASS["Li"] / (1000 * CARBONATE_KG_MOL)
    if result.route_id == D2_ROUTE_NAME and stream.phase == "organic":
        li, na = _d2_metal_rates(stream)
    total = math.fsum(kg.values()) if kg and None not in kg.values() else None
    notes = stream.destination or stream.origin
    if key == "raw":
        notes = result.site_name
    elif key == "product":
        notes = _grade_text(result.product)
    return {
        "Stream": _stream_label(key, result),
        "Total flow": (
            f"{volume} m3/h"
            if volume is not None
            else (
                f"{total} kg/h"
                if stream.phase == "solid" and total is not None
                else "unavailable"
            )
        ),
        "Volumetric flow (m³/h)": volume,
        "Total mass flow (kg/h)": total,
        "Li (kg/h)": li,
        "Na (kg/h)": na,
        "Li concentration (mg/L)": (
            li * 1000 / volume if li is not None and volume and volume > 0 else None
        ),
        "Notes": notes,
    }


def _stream_label(key, result):
    if key == "raw":
        return "Raw brine feed"
    if key == "product" and result.product.compliant:
        return "Battery-grade Li2CO3"
    if key == "liquor":
        return result.applicability.details.get(
            "collected_cut",
            (
                "Loaded strip liquor"
                if result.route_id == D2_ROUTE_NAME
                else result.streams[key].label
            ),
        )
    if key == "raffinate" and result.route_id == D2_ROUTE_NAME:
        return "Extraction raffinate"
    return result.streams[key].label


def stream_table(model, row=None):
    """Report boundary rates on each stream's own volume. None means unavailable."""
    result = _result(model, row)
    keys = ["raw"]
    if result.route_id == D2_ROUTE_NAME:
        keys.append("raffinate")
    else:
        keys.extend(
            k for k in result.streams if k not in _PFD_STREAMS or k == "raffinate"
        )
    keys.extend(("liquor", "crude", "product"))
    return [
        _stream_values(k, result.streams[k], result)
        for k in keys
        if k in result.streams
    ]


_PFD_STREAMS = {
    "raw": "S1 Raw brine",
    "raffinate": "S2 Raffinate",
    "loaded": "S3 Loaded organic",
    "barren": "S4 Barren organic",
    "liquor": "S5 Strip liquor",
    "cleaned": "S6 Cleaned liquor",
    "concentrate": "S7 MVR concentrate",
    "purge": "S8 Carbonation purge",
    "crude": "S9 Crude Li2CO3",
    "filtrate": "S10 Bicarb filtrate",
    "finishing_bleed": "S11 Finishing purge",
    "product": "S12",
}


_SPECIES_LABELS = {
    "water": "H₂O",
    "H2O": "H₂O",
    "lithium-cation": "Li⁺",
    "Li": "Li⁺",
    "sodium-cation": "Na⁺",
    "Na": "Na⁺",
    "Cl": "Cl⁻",
    "K": "K⁺",
    "Ca": "Ca²⁺",
    "Mg": "Mg²⁺",
    "Sr": "Sr²⁺",
    "carbonate": "CO₃²⁻",
    "potassium-cation": "K⁺",
    "magnesium-cation": "Mg²⁺",
    "calcium-cation": "Ca²⁺",
    "strontium-cation": "Sr²⁺",
    "chloride-anion": "Cl⁻",
    "hydrogen-cation": "H⁺",
    "hydronium-cation": "H₃O⁺",
    "hydroxide-anion": "OH⁻",
    "carbonate-anion": "CO₃²⁻",
    "C": "CO₃²⁻",  # upstream liquor carries dissolved carbon as carbonate
    "bicarbonate-anion": "HCO₃⁻",
    "carbon-dioxide": "CO₂(aq)",
    "Li2CO3": "Li₂CO₃(s)",
    "lib2a": "LiB2A",
    "naa": "NaA",
    "mga2": "MgA2",
    "caa2": "CaA2",
    "sra2": "SrA2",
    "ha": "HA",
    "buphen": "BuPhen",
    "diluent": "Diluent",
}


def detailed_stream_table(model, row=None):
    """Show detached stream rates and dryer assays. A dash denotes unavailable data."""
    import pandas as pd

    result = _result(model, row)
    streams = result.streams
    d2 = result.route_id == D2_ROUTE_NAME
    keys = list(_PFD_STREAMS) if d2 else list(streams)
    if d2:
        keys.extend(("raffinate_entrained_organic", "strip_entrained_organic"))
    conditions = result.recipe.get("conditions", {})
    columns = {}
    for key in keys:
        if key not in streams:
            continue
        stream = streams[key]
        values = _stream_values(key, stream, result)
        name = values["Stream"]
        if d2 and key in ("raffinate_entrained_organic", "strip_entrained_organic"):
            name = ("S2o " if key == "raffinate_entrained_organic" else "S5o ") + name
        if d2 and key in _PFD_STREAMS:
            name = _PFD_STREAMS[key] + (" " + name if key == "product" else "")
        t, p = conditions.get(key, (None, None))
        li, na = values["Li (kg/h)"], values["Na (kg/h)"]
        column = {
            "Phase": stream.phase,
            "Temperature (°C)": t,
            "Pressure (bar)": p,
            "Volumetric flow (m³/h)": values["Volumetric flow (m³/h)"],
            "Total mass flow (kg/h)": values["Total mass flow (kg/h)"],
            "Li flow (kg/h)": li,
            "Na flow (kg/h)": na,
            "Li concentration (mg/L)": values["Li concentration (mg/L)"],
            "Na/Li mass ratio (kg/kg)": (
                na / li if li and na is not None and stream.phase != "solid" else None
            ),
        }
        for species, mass in stream.kg_h.items():
            label = _SPECIES_LABELS.get(species, species)
            if species == "C" and key != "purge":
                label = "C"
            column[f"{label} (kg/h)"] = mass
        if key == "product":
            product = result.product
            column["Li₂CO₃ purity (wt%)"] = product.purity_pct
            column["Grade"] = values["Notes"]
            for j, assay in product.mg_kg_lce.items():
                column[f"{j} (mg/kg dry Li2CO3)"] = assay
                column[f"{j} in product solids (ppm)"] = product.mg_kg_solids[j]
        columns[name] = column
    return pd.DataFrame(columns, dtype=object).fillna("—")


def display_results(row, model=None):
    """Print product compliance on its governing basis and available process metrics."""
    result = _result(model, row)
    if result is not None:
        print(
            f"{result.scenario_id} | {result.site_name} | {result.route_id} | {result.disposition}"
        )
        print(
            _grade_text(result.product)
            if result.product
            else f"Product withheld: {result.product_reason}"
        )
        for entry in stream_table(result):
            li = entry["Li (kg/h)"]
            rate = "unavailable" if li is None else f"{li:.2f} kg/h"
            print(f"  {entry['Stream']:22s} | {entry['Total flow']:22s} | Li={rate}")
    else:
        print(f"Product purity:          {row['purity_pct']:.3f} wt% Li2CO3")
        print(
            f"Product sodium:          {row['Na_ppm']!r} mg/kg dry solids (grade unknown)"
        )
    if isinstance(row, dict):
        if "overall_pct" in row:
            print(f"Overall Li recovery:     {row['overall_pct']:.2f} %")
        if "dof" in row:
            print(f"Degrees of freedom:      {row['dof']}")


def display_costing(row, model=None):
    """Print each signed annual charge and the reconciled saleable cost, if available."""
    result = _result(model, row)
    if result is None:
        print(f"Delivered cost:          {row['total_usd_t']:,.2f} USD/t Li2CO3")
        return
    summary = costing_summary(result)
    if result.economics:
        print(
            f"{result.scenario_id} | {result.route_id} | {result.economics.gate} | USD_{summary['basis']['reporting_year']}/y"
        )
        for name, account in summary["accounts"].items():
            amount = (
                "unavailable"
                if account.annual_usd is None
                else f"{account.annual_usd:,.2f}"
            )
            print(f"{name}: {amount}")
        if summary["total_usd_t"] is not None:
            print(f"Annual cost: {summary['annual_usd']:,.2f} USD/y")
            print(f"Saleable product: {summary['saleable_t_y']:,.2f} t/y")
    if summary["total_usd_t"] is None:
        print(f"Delivered cost withheld: {summary['withheld_reason']}")
        if summary["hypothetical_usd_t"] is not None:
            print(
                f"Hypothetical production cost: {summary['hypothetical_usd_t']:,.2f} USD/t"
            )
    else:
        print(f"Delivered cost:          {summary['total_usd_t']:,.2f} USD/t Li2CO3")


@contextmanager
def equilibrium_output():
    """Suppress routine ePC-SAFT ASL record-registration stderr messages while keeping errors."""
    with tempfile.TemporaryFile() as messages:
        stderr = os.dup(2)
        try:
            os.dup2(messages.fileno(), 2)
            yield
        finally:
            os.dup2(stderr, 2)
            os.close(stderr)
            messages.seek(0)
            for line in messages:
                if not re.fullmatch(
                    rb"epcsaft_(?:equilibrium|property) prepared record [0-9]+\s*",
                    line,
                ):
                    os.write(2, line)


@contextmanager
def costing_output():
    """Silence verbose REECosting parameter-register printing and symbolic-bound notices."""
    logger = logging.getLogger("idaes.core.base.costing_base")

    def bounds_notice(record):
        return not record.getMessage().startswith(
            "flow_expr is an expression with a lower bound"
        )

    logger.addFilter(bounds_notice)
    currency_logger = logging.getLogger(
        "idaes.prommis.costing.ree_costing_dictionaries"
    )

    def repeated_currency(record):
        return "already appear in Pyomo unit registry" not in record.getMessage()

    currency_logger.addFilter(repeated_currency)
    try:
        with StringIO() as sink, redirect_stdout(sink), patch(
            "idaes.models.costing.QGESS.stdout", sink
        ):
            yield
    finally:
        logger.removeFilter(bounds_notice)
        currency_logger.removeFilter(repeated_currency)


def main(*, bleed_return="none", bleed_return_fraction=0.0):
    """Build, solve, cost, and optimize the produced-water lithium extraction plant."""
    model = build(bleed_return=bleed_return)
    set_operating_conditions(model)
    set_scaling(model)
    initialize_system(model)
    solve_system(model)
    add_costing(model)
    return model, optimize_model(model, bleed_return_fraction=bleed_return_fraction)


if __name__ == "__main__":
    _, result = main()
    display_results(result)
    display_costing(result)
