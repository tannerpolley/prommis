#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Optimize two wet reactive flashes and the five finishing operations."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pyomo.environ as pe
from pyomo.network import Arc
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from idaes.core.util.initialization import propagate_state
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.util.scaling import set_scaling_factor
from idaes.models.unit_models.flash import FlashData

from prommis.produced_water.finishing.accounts import LATENT, costing
from prommis.produced_water.finishing.connections import (
    connect,
    finishing_flowsheet,
    outlet,
    port,
    view,
)
from prommis.produced_water.native_properties import (
    electrolyte_properties,
    eos_water_saturation_bar,
    set_finishing_state_bounds,
)
from prommis.produced_water.process.costing import CARBONATE_KG_MOL, economic_basis
from prommis.produced_water.process.routes import (
    CAKE_GATE_BASIS,
    MARS_HILL_CAKE_REPLAY,
    CrudeCakeState,
    MaterialApplicabilityError,
    RouteApplicability,
    SideStream,
    require_optional,
    split_return,
    validate_return,
)
from prommis.produced_water.unit_models import (
    IonExchangePolisher,
    ReactiveElectrolyteFlash,
    SensibleEconomizer,
    SolidDryer,
    SolidWasher,
)
from prommis.produced_water.unit_models.carbonate_finishing_units import (
    MOLAR_MASS,
    IonExchangePolisherData,
    SolidDryerData,
    SolidWasherData,
)

HOT_EXCESS_BOUNDS = (0.008, 0.85)
K_FIT = 0.2872902673678629
V = pe.value
u = pe.units
KG_H = u.kg / u.hr
M3_H = u.m**3 / u.hr
MOL_L = u.mol / u.L
# Ca and Mg carried with the crude cake, kg per kg LCE.
HARDNESS = {"Ca": 0.00012, "Mg": 0.00008}
# Absolute tolerances corresponding to the retained full-scale closure limits.
LOOP_ELEMENT_TOL_MOL_H = 0.01
LOOP_MASS_TOL_G_H = 0.01


NA_MIN_MOL_BATCH = 1e-9
LI_MOL_BATCH = 4.0
LCE_PER_LI = CARBONATE_KG_MOL / 2


@dataclass(frozen=True)
class FinishingSettings:
    """Fixed operating conditions and live design parameters for finishing."""

    cold_C: float = 25.0
    hot_C: float = 90.0
    cold_total_bar: float = 2.0
    hot_excess_bar: float = 0.20
    bleed_fraction: float = 0.16
    sensible_recovery: float = 0.85
    wash_ratio: float = SolidWasherData.CONFIG.wash_ratio
    displacement: float = SolidWasherData.CONFIG.displacement
    ix_slip: float = IonExchangePolisherData.CONFIG.divalent_slip
    co2_capture: float = 0.95
    hot_cake_moisture: float = SolidDryerData.CONFIG.cake_moisture
    min_purity: float = SolidDryerData.CONFIG.min_purity
    max_Na_mg_kg: float = SolidDryerData.CONFIG.max_Na_mg_kg
    max_K_mg_kg: float = SolidDryerData.CONFIG.max_K_mg_kg
    max_Cl_mg_kg: float = SolidDryerData.CONFIG.max_Cl_mg_kg


def finishing_controls(fs):
    """Return the six existing controls for square solves and optimization."""
    return dict(
        cold_C=fs.bicarbonation.tc,
        hot_C=fs.decarbonation.th,
        cold_total_bar=fs.bicarbonation.pc,
        hot_excess_bar=fs.decarbonation.excess,
        bleed_fraction=fs.decarbonation.bleed,
        sensible_recovery=fs.economizer.hx,
    )


FINISH = (
    "cold_C",
    "hot_C",
    "cold_total_bar",
    "hot_excess_bar",
    "bleed_fraction",
    "sensible_recovery",
)
SQUARE_FINISH = tuple(getattr(FinishingSettings(), key) for key in FINISH)


def _qualify_cake(cake, settings):
    """Check the declared cake inventory and the positive sodium branch."""
    if cake.mother_mol_kg.keys() - {"Li", "Na", "K", "Cl"}:
        raise ValueError("Cake mother liquor accepts Li, Na, K and Cl")
    if cake.solid_impurity_kg_h.keys() - HARDNESS.keys():
        raise ValueError("Cake solid impurities accept Ca and Mg")
    if cake.gate_usd_t is None or cake.gate_cost_basis != CAKE_GATE_BASIS:
        raise ValueError(f"Finishing requires a gate price in {CAKE_GATE_BASIS}")
    values = (
        cake.dry_lce_kg_h,
        cake.entrained_water_kg_h,
        cake.gate_usd_t,
        *cake.mother_mol_kg.values(),
        *cake.solid_impurity_kg_h.values(),
    )
    if (
        any(not math.isfinite(V(n)) or V(n) < 0 for n in values)
        or V(cake.dry_lce_kg_h) <= 0
    ):
        raise ValueError(
            "Cake requires positive crystals and finite nonnegative water, assays and price"
        )
    for name in ("displacement", "ix_slip", "co2_capture"):
        if not 0 <= getattr(settings, name) <= 1:
            raise ValueError(f"{name} must lie in [0, 1]")
    if not 0 <= settings.hot_cake_moisture < 1:
        raise ValueError("hot_cake_moisture must lie in [0, 1)")
    if not 1e-6 <= settings.bleed_fraction <= 0.8:
        raise ValueError("bleed_fraction must lie in [1e-6, 0.8]")

    retained_water = (1 - settings.displacement) * V(cake.entrained_water_kg_h)
    retained_na = retained_water * V(cake.mother_mol_kg.get("Na", 0))
    ix_na = _cake_ix_sodium(cake, settings.ix_slip)
    # Each batch can export at most the Li entering the cold flash.
    washed_lce = V(cake.dry_lce_kg_h) * (
        1 - settings.wash_ratio * SolidWasherData.CONFIG.wash_solubility_g_kg / 1000
    ) + LCE_PER_LI * retained_water * V(cake.mother_mol_kg.get("Li", 0))
    minimum_batches = washed_lce / (LI_MOL_BATCH * LCE_PER_LI)
    _check_sodium(
        cake.source, retained_na, ix_na, settings.bleed_fraction * minimum_batches
    )
    return retained_water


def _cake_ix_sodium(cake, slip):
    return (
        2
        * (1 - slip)
        * sum(1000 * V(n) / MOLAR_MASS[e] for e, n in cake.solid_impurity_kg_h.items())
    )


def _check_sodium(source, retained_na, ix_na, bleed_batches):
    floor = NA_MIN_MOL_BATCH * bleed_batches
    available = retained_na + ix_na
    if available == 0 or available < floor:
        reason = (
            "zero_finishing_sodium_feed"
            if available == 0
            else "sodium_lower_bound_conflict"
        )
        raise MaterialApplicabilityError(
            RouteApplicability(
                "finishing",
                source,
                "outside_domain",
                reasons=(reason,),
                operation="finishing",
                reason=reason,
                actual=available,
                units="mol/h",
                basis="retained cake sodium plus ion-exchange release",
                limit=f"positive and at least {floor} mol/h",
                evidence=("sodium balance at minimum bleed",),
                details={
                    "retained_post_wash_Na_mol_h": retained_na,
                    "ix_released_Na_mol_h": ix_na,
                    "minimum_Na_mol_h": floor,
                },
            )
        )


def water_saturation_bar(
    temperature_c, *, saturation_model="antoine", engine=None, block=None
):
    """Water saturation in bar for the selected hot-flash pressure coordinate."""
    if saturation_model == "antoine":
        return 10 ** (8.07131 - 1730.63 / (233.426 + temperature_c)) * 0.00133322368
    if saturation_model != "eos":
        raise ValueError(f"Unknown saturation model: {saturation_model}")
    if engine is None:
        require_optional("epcsaft")
        # pylint: disable-next=import-error
        from epcsaft.examples.li_bicarbonate.model import case

        engine, _ = case(
            293.15,
            5e5,
            interaction=K_FIT,
            nacl=0.025,
            kcl=0.0002,
            extended_temperature=True,
        )
    return eos_water_saturation_bar(engine, temperature_c, block=block)


def _validate_offset(offset):
    lo, hi = HOT_EXCESS_BOUNDS
    if not lo <= offset <= hi:
        raise ValueError(f"hot_excess_bar must lie in [{lo}, {hi}] bar, got {offset}")


def _alias(block, name, target):
    """Name ``target`` on ``block`` without declaring a second component."""
    object.__setattr__(block, name, target)


def _add_reactive_flash(fs, name, model, problem, derivatives):
    try:
        from epcsaft.examples.li_bicarbonate.model import GAS, LI, W
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] != "epcsaft":
            raise
        raise ModuleNotFoundError(
            "Install the lithium tutorial environment (lithium_setup.md)."
        ) from exc

    params = electrolyte_properties(model, problem, derivatives)
    fs.add_component(name + "_properties", params)
    unit = ReactiveElectrolyteFlash(
        problem=problem,
        model=model,
        conserved_properties=params,
        counter_ion=LI,
        identity_component=W,
        vapor_species=(W, GAS),
        solid_species=("Li2CO3",),
        derivatives=derivatives,
    )
    fs.add_component(name, unit)
    state = unit.properties[0]
    set_finishing_state_bounds(state)
    # Keep the batch balances on their molar basis. Inverse trace amounts
    # from property initialization would magnify some rows by more than 1e8.
    for amount in state.flow_mol_phase_comp_true.values():
        set_scaling_factor(amount, 1, overwrite=False)
    for row in state.equilibrium.output_constraints.values():
        set_scaling_factor(row, 1, overwrite=False)
    # Use bar for pressure and a nominal liquid density of 50,000 mol/m³.
    # Keep the density equality on the same scale as its output.
    set_scaling_factor(state.pressure, 1e-5, overwrite=False)
    for component in (
        state.dens_mol_liq,
        state.density.output_constraints["density", None],
    ):
        set_scaling_factor(component, 2e-5, overwrite=False)
    short = "cold" if name == "bicarbonation" else "hot"
    _alias(unit, short, unit.equilibrium)
    _alias(unit, short + "_density", unit.liquid_density)
    unit.seed_properties = unit.initialize
    return unit


def default_flash_builder():
    """Return the IDAES Flash builder when Flash routes phase outlets.

    Released IDAES versions without ``phase_outlet_map`` use the reactive flash
    and the algebraic economizer instead.
    """
    if "phase_outlet_map" in FlashData.CONFIG:
        # pylint: disable-next=import-outside-toplevel
        from prommis.produced_water.native_flowsheet import add_native_flash

        return add_native_flash
    return _add_reactive_flash


def _chloride_free(model, problem):
    """Remove chloride from the EOS support, balancing its charge with carbonate."""
    # pylint: disable=import-error
    from epcsaft import Mixture, Parameters, equilibrium
    from epcsaft.examples.li_bicarbonate.model import CL, C, W
    from epcsaft.parameters import document_mapping

    # pylint: enable=import-error

    ids = [j for j in model.component_ids if j != CL]
    model = Mixture(
        Parameters.from_mapping(document_mapping(model.parameters), components=ids)
    )
    feed = dict(problem.feed.values)
    feed[C] += feed.pop(CL) / 2
    ratios = dict(problem.neutral_reference.solute_molality_ratios)
    ratios[C] += ratios.pop(CL) / 2
    liquid, vapor = problem.phases
    problem = replace(
        problem,
        phases=[replace(liquid, support=ids), vapor],
        feed=equilibrium.Molalities(feed, solvent=(W,), solvent_mass_kg=1.0),
        neutral_reference=equilibrium.NeutralReference(
            solvent=W,
            solute_molality_ratios=ratios,
            standard_molality_mol_per_kg=1.0,
        ),
    )
    return model, problem


def flashes(
    fs,
    hot_pco2=None,
    derivatives="first_order",
    interaction=K_FIT,
    flash_builder=None,
    *,
    saturation_model="antoine",
    potassium=True,
    chloride=True,
    flash_start=None,
):
    """Build the cold flash, IX polishing, economizer and hot flash liquor train.

    The hardness load and the hot side of the economizer stay fixed until
    ``build_model`` connects them. ``flash_builder`` defaults to
    :func:`default_flash_builder`. IDAES ``Flash`` units are joined by an IDAES
    ``HeatExchanger``, reactive flashes by a ``SensibleEconomizer``.
    """
    flash_builder = flash_builder or default_flash_builder()
    try:
        from epcsaft.examples.li_bicarbonate.model import CL, GAS, LI, NA, C, K, W
        from epcsaft.examples.li_bicarbonate.model import case as bicarbonate_case
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] != "epcsaft":
            raise
        raise ModuleNotFoundError(
            "Install the lithium tutorial environment (lithium_setup.md)."
        ) from exc

    # Wet CO2 headspace above a condenser under pressure or mild vacuum.
    # Parameterize away from pure steam. Actual partial pressures come from VLE.
    # For a prescribed headspace, start from its requested CO2 partial
    # pressure above water saturation. VLE determines the actual partial pressure.
    excess = 0.32 if hot_pco2 is None else hot_pco2
    model, cp = bicarbonate_case(
        293.15,
        5e5,
        interaction=interaction,
        nacl=0.025,
        kcl=0.0002 if potassium else 0,
        extended_temperature=True,
    )

    def saturation(temperature, block=None):
        return water_saturation_bar(
            temperature, saturation_model=saturation_model, engine=model, block=block
        )

    _, hp = bicarbonate_case(
        363.15,
        (saturation(90) + excess) * 1e5,
        interaction=interaction,
        nacl=0.025,
        kcl=0.0002 if potassium else 0,
        extended_temperature=True,
    )
    if not chloride:
        _, hp = _chloride_free(model, hp)
        model, cp = _chloride_free(model, cp)
    ids = model.component_ids
    fs.finishing_water_molar_mass_kg = pe.Param(
        initialize=model.parameters.molar_masses[ids.index(W)]
    )
    cold = flash_builder(fs, "bicarbonation", model, cp, derivatives)
    fs.ix_polishing = ix = IonExchangePolisher(liquor_species=ids)
    native = isinstance(cold, FlashData)
    if not native:
        fs.economizer = hx = SensibleEconomizer(liquor_species=ids)
    hot = flash_builder(fs, "decarbonation", model, hp, derivatives)

    start = flash_start or {}
    cold.tc = pe.Var(bounds=(15, 30), initialize=start.get("cold_C", 20))
    cold.pc = pe.Var(bounds=(1, 8.1), initialize=start.get("cold_total_bar", 5))
    hot.th = pe.Var(bounds=(80, 95), initialize=start.get("hot_C", 90))
    initial_offset = start.get("hot_excess_bar", excess)
    _validate_offset(initial_offset)
    hot.excess = pe.Var(bounds=HOT_EXCESS_BOUNDS, initialize=initial_offset)
    ph = saturation(hot.th, hot) + hot.excess
    for flash_unit, t, p in ((cold, cold.tc, cold.pc), (hot, hot.th, ph)):
        flash_unit.temperature_eq = pe.Constraint(
            expr=flash_unit.temperature == (t + 273.15) * u.K
        )
        flash_unit.pressure_eq = pe.Constraint(
            expr=u.convert(flash_unit.pressure, to_units=u.bar) == p * u.bar
        )

    # The EOS feed basis is one cold flash batch: 1 kg water, 4 mol Li with
    # charge-balancing carbonate, 3 mol CO2 and the recycled brine salts.
    feed = cold.feed_mol_comp
    feed.fix(0)
    feed[W].fix(1 / model.parameters.molar_masses[0])
    feed[LI].fix(LI_MOL_BATCH)
    feed[GAS].fix(3.0)
    for name, i, upper, lower, start in (
        ("na", NA, 0.15, NA_MIN_MOL_BATCH, 0.025),
        ("cl", CL, 0.15, 1e-9, 0.015),
        ("k", K, 0.1, 1e-12, 0.0002),
    ):
        if i not in feed:
            cold.add_component(name, pe.Expression(expr=0 * u.mol))
            continue
        feed[i].unfix()
        feed[i].setlb(lower)
        feed[i].setub(upper)
        feed[i].set_value(start)
        _alias(cold, name, feed[i])
    feed[C].unfix()
    cold.carbonate_feed = pe.Constraint(
        expr=feed[C] == 2 * u.mol + (cold.na + cold.k - cold.cl) / 2
    )

    # IX trace metal removal and sodium release enter the separate steady
    # inventory of build_model, which also connects the economizer hot side.
    ix.hardness_load_kg_h.fix(0)
    port(
        cold,
        "liquor_outlet",
        volume_m3=cold.liquid_volume_m3,
        species_mol={i: cold.liquid_mol_comp[i] for i in ids},
    )
    fs.cold_filtrate = Arc(source=cold.liquor_outlet, destination=ix.inlet)
    if native:
        # pylint: disable-next=import-outside-toplevel
        from prommis.produced_water.native_flowsheet import add_native_economizer

        add_native_economizer(fs, ids)
    else:
        hx.liquid_in.fix()
        hx.conc_in.fix()
        hot.feed_volume_m3 = pe.Var(
            initialize=1e-3, domain=pe.NonNegativeReals, units=u.m**3
        )
        port(
            hot,
            "liquor_inlet",
            volume_m3=hot.feed_volume_m3,
            species_mol={i: hot.feed_mol_comp[i] for i in ids},
        )
        fs.polished_liquor = Arc(source=ix.outlet, destination=hx.cold_inlet)
        fs.preheated_liquor = Arc(source=hx.cold_outlet, destination=hot.liquor_inlet)
        fs.economizer_temperatures = pe.Constraint(
            fs.time,
            ["hot", "cold"],
            rule=lambda b, t, side: (
                hx.temperature_hot_in[t] == hot.temperature
                if side == "hot"
                else hx.temperature_cold_in[t] == cold.temperature
            ),
        )
    view(
        ix,
        "feed",
        volume_m3=ix.volume_in[0] / u.m**3,
        **{i: ix.species_mol_in[0, i] / u.mol for i in ids},
    )
    view(
        cold,
        "filtrate",
        volume_m3=cold.liquid_volume_m3 / u.m**3,
        **{i: cold.liquid_mol_comp[i] / u.mol for i in ids},
    )
    initialize_liquor(fs)

    vc = cold.liquid_volume_m3 / u.m**3
    vh = hot.liquid_volume_m3 / u.m**3
    gc, wc = (cold.vapor_mol_comp[i] / u.mol for i in (GAS, W))
    gh, wh = (hot.vapor_mol_comp[i] / u.mol for i in (GAS, W))
    cold.compression = pe.Constraint(expr=cold.pc >= ph + 0.001)
    cold.ppcold = pe.Expression(expr=cold.pc * gc / (gc + wc))
    cold.cold_pressure = pe.Constraint(expr=pe.inequality(1, cold.ppcold, 8))
    return (
        cold.liquid_mol_comp[LI] * 0.036945 / u.mol / vc,
        hot.liquid_mol_comp[LI] * 0.036945 / u.mol / vh,
        vc,
        vh,
        gh,
        wh,
        ph,
        ph * gh / (gh + wh),
    )


def initialize_liquor(fs):
    """Initialize the liquor train in flow order at the current controls and salts."""
    try:
        from epcsaft.examples.li_bicarbonate.model import C
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] != "epcsaft":
            raise
        raise ModuleNotFoundError(
            "Install the lithium tutorial environment (lithium_setup.md)."
        ) from exc

    cold, ix, hx, hot = (
        fs.bicarbonation,
        fs.ix_polishing,
        fs.economizer,
        fs.decarbonation,
    )
    for flash in (cold, hot):
        calculate_variable_from_constraint(flash.temperature, flash.temperature_eq)
        calculate_variable_from_constraint(flash.pressure, flash.pressure_eq)
    calculate_variable_from_constraint(cold.feed_mol_comp[C], cold.carbonate_feed)
    native = isinstance(cold, FlashData)
    if not native:
        for t in fs.time:
            hx.temperature_hot_in[t].set_value(V(hot.temperature))
            hx.temperature_cold_in[t].set_value(V(cold.temperature))
    cold.seed_properties()
    propagate_state(fs.cold_filtrate)
    ix.initialize()
    if native:
        # pylint: disable-next=import-outside-toplevel
        from prommis.produced_water.native_flowsheet import initialize_native_liquor

        initialize_native_liquor(fs)
        return
    propagate_state(fs.polished_liquor)
    hx.initialize()
    propagate_state(fs.preheated_liquor)
    hot.seed_properties()


def _add_mother_return(fs, mother_liquor, hot_conc):
    """Return the hot mother liquor through the algebraic economizer."""
    cold, hx, hot = fs.bicarbonation, fs.economizer, fs.decarbonation
    outlet(
        hot,
        "mother_outlet",
        liquid_m3_h=mother_liquor.liquid_m3_h * M3_H,
        conc_mol_l={k: x * MOL_L for k, x in hot_conc.items()},
    )
    fs.mother_liquor = Arc(source=hot.mother_outlet, destination=hx.hot_inlet)
    hx.liquid_in.unfix()
    hx.conc_in.unfix()
    propagate_state(fs.mother_liquor)
    hx.initialize()
    view(
        hx,
        "hot_feed",
        liquid_m3_h=hx.liquid_in[0] / M3_H,
        **{f"{k.lower()}_mol_l": hx.conc_in[0, k] / MOL_L for k in hx.hot_components},
    )
    cooled = connect(fs, "cooled_mother", hx.hot_outlet, cold, "recycle_feed")
    return view(
        cold,
        "recycle_in",
        liquid_m3_h=cooled.liquid_m3_h[0] / M3_H,
        **{f"{k.lower()}_mol_l": cooled.conc_mol_l[0, k] / MOL_L for k in hot_conc},
    )


def _finishing_basis(model, objective_inputs, unit_prices):
    if hasattr(model, "economic_basis"):
        return model.economic_basis
    inputs = dict(objective_inputs or {})
    inputs["unit_prices"] = inputs.get("unit_prices", {}) | (unit_prices or {})
    return economic_basis(inputs)


def build_model(
    feed_y,
    gate,
    mother,
    hot_pco2=None,
    *,
    model=None,
    saturation_model="antoine",
    derivatives="first_order",
    interaction=K_FIT,
    wash_ratio=0.25,
    displacement=0.90,
    cake_load=1.0,
    ix_slip=0.01,
    flash_builder=None,
    hardness_kg_kg=None,
    unit_prices=None,
    objective_inputs=None,
    flash_start=None,
):
    """Build the tutorial example from its annual dry LCE rate with free controls."""
    basis = _finishing_basis(model, objective_inputs, unit_prices)
    feed = feed_y * 1000 / basis["operating_hours"]
    cake = CrudeCakeState(
        feed,
        feed * (0.105 / 0.895) * cake_load,
        mother,
        {e: feed * n for e, n in (HARDNESS | (hardness_kg_kg or {})).items()},
        gate,
        source=MARS_HILL_CAKE_REPLAY,
    )
    settings = FinishingSettings(
        wash_ratio=wash_ratio, displacement=displacement, ix_slip=ix_slip
    )
    return _build_finishing(
        model,
        cake,
        settings,
        derivatives,
        flash_builder,
        basis,
        interaction=interaction,
        hot_pco2=hot_pco2,
        flash_start=flash_start,
        fix_controls=False,
        saturation_model=saturation_model,
    )


def attach_finishing(
    model=None,
    *,
    cake,
    settings=None,
    bleed_return=None,
    bleed_return_fraction=0.0,
    unit_prices=None,
    objective_inputs=None,
    flash_builder=None,
    derivatives="first_order",
    saturation_model="antoine",
):
    """Attach finishing to an hourly cake inventory and fix its operating controls."""
    settings = settings or FinishingSettings()
    return _build_finishing(
        model,
        cake,
        settings,
        derivatives,
        flash_builder,
        _finishing_basis(model, objective_inputs, unit_prices),
        bleed_return=bleed_return,
        bleed_return_fraction=bleed_return_fraction,
        saturation_model=saturation_model,
    )


def _build_finishing(
    model,
    cake_state,
    settings,
    derivatives,
    flash_builder,
    basis,
    *,
    interaction=K_FIT,
    hot_pco2=None,
    flash_start=None,
    fix_controls=True,
    saturation_model="antoine",
    bleed_return=None,
    bleed_return_fraction=0.0,
):
    _validate_offset(settings.hot_excess_bar)
    retained_water = _qualify_cake(cake_state, settings)
    if derivatives not in ("first_order", "exact"):
        raise ValueError(f"Unsupported finishing derivative mode {derivatives!r}")
    validate_return(bleed_return, bleed_return_fraction)
    replay = cake_state.source == MARS_HILL_CAKE_REPLAY
    mother = {e: cake_state.mother_mol_kg.get(e, 0) for e in ("Li", "Na", "K", "Cl")}
    hardness = {e: cake_state.solid_impurity_kg_h.get(e, 0) for e in HARDNESS}
    if flash_start is None and fix_controls and not replay:
        flash_start = {key: getattr(settings, key) for key in FINISH[:4]}
    try:
        from epcsaft.examples.li_bicarbonate.model import (
            CL,
            GAS,
            LI,
            NA,
            OH,
            B,
            C,
            H,
            K,
            W,
        )
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] != "epcsaft":
            raise
        raise ModuleNotFoundError(
            "Install the lithium tutorial environment (lithium_setup.md)."
        ) from exc

    m = finishing_flowsheet(model)
    m.economic_basis = basis
    m.finishing_cake = cake_state
    m.finishing_derivatives = derivatives
    m.saturation_model = saturation_model
    fs = m.fs
    c, r, vc, vh, gas, water, ph, pp = flashes(
        fs,
        hot_pco2,
        derivatives,
        interaction,
        flash_builder,
        saturation_model=saturation_model,
        potassium=retained_water * V(mother["K"]) > 0,
        chloride=retained_water * V(mother["Cl"]) > 0,
        flash_start=flash_start,
    )
    cold, ix, hx, hot = (
        fs.bicarbonation,
        fs.ix_polishing,
        fs.economizer,
        fs.decarbonation,
    )
    if hot_pco2 is not None:
        hot.fixed_headspace = pe.Constraint(expr=pp == hot_pco2)
    _alias(hx, "hx", hx.effectiveness[0])
    if not replay:
        hx.hx.set_value(settings.sensible_recovery)
    hot.bleed = pe.Var(
        bounds=(1e-6, 0.8), initialize=0.05 if replay else settings.bleed_fraction
    )
    ix.divalent_slip.set_value(settings.ix_slip)
    feed = cake_state.dry_lce_kg_h
    gate = cake_state.gate_usd_t
    fs.hot_wash = wash = SolidWasher(
        wash_ratio=settings.wash_ratio,
        displacement=settings.displacement,
        specified_entrainment=True,
    )
    fs.product_handling = dryer = SolidDryer(
        specified_entrainment=not replay,
        cake_moisture=settings.hot_cake_moisture,
        min_purity=settings.min_purity,
        max_Na_mg_kg=settings.max_Na_mg_kg,
        max_K_mg_kg=settings.max_K_mg_kg,
        max_Cl_mg_kg=settings.max_Cl_mg_kg,
    )
    outlet(
        fs,
        "crude_cake",
        lce_kg_h=feed * KG_H,
        entrained_water_kg_h=cake_state.entrained_water_kg_h * KG_H,
        mother_mol_kg={k: mother[k] * u.mol / u.kg for k in wash.mother_species},
    )
    fs.crude_feed = Arc(source=fs.crude_cake, destination=wash.inlet)
    propagate_state(fs.crude_feed)
    wash.initialize()
    wash.reject_li_mol_h = pe.Expression(
        expr=wash.wash_loss_kg_h[0] / KG_H / LCE_PER_LI
    )
    wash.reject_salt_mol_h = pe.Expression(
        wash.ions,
        rule=lambda b, e: b.displacement
        * b.entrained_water_kg_h[0]
        / KG_H
        * b.mother_mol_kg[0, e]
        / (u.mol / u.kg),
    )
    washed = connect(fs, "washed_cake", wash.outlet, cold, "cake_feed")
    fresh = washed.lce_kg_h[0] / KG_H
    feed_lce = feed + wash.incoming_dissolved_lce_kg_h[0] / KG_H
    feed_y = feed_lce * basis["operating_hours"] / 1000
    crystal = hot.solid_mol_comp["Li2CO3"] * CARBONATE_KG_MOL / u.mol
    held = dryer.cake_moisture / (1 - dryer.cake_moisture)
    water_molar_mass = fs.finishing_water_molar_mass_kg
    liquid_water = hot.liquid_mol_comp[W] / u.mol * water_molar_mass
    cake = crystal * held / 1000 if replay else vh * crystal * held / liquid_water
    hot.cake_liquor_fraction = pe.Expression(expr=cake / vh)
    if not replay:
        if V(hot.cake_liquor_fraction) >= 1:
            raise ValueError("Hot cake draw exhausts the available flash solvent water")
        hot.available_liquid = pe.Constraint(
            expr=hot.cake_liquor_fraction <= 1 - hot.bleed.lb
        )

    purge = (vh - cake) * hot.bleed
    dry_per_batch = crystal + cake * r
    # Express the circulation in thousands of flash batches/h for the NLP.
    cold.circulation = pe.Var(
        domain=pe.PositiveReals,
        initialize=V(fresh / (dry_per_batch + purge * r)) / 1000,
    )
    batches = 1000 * cold.circulation
    gross = batches * gas * 0.04401
    hot.co2_capture = pe.Param(
        initialize=settings.co2_capture, mutable=True, within=pe.UnitInterval
    )
    outlet(hot, "gas_out", co2_kg_h=hot.co2_capture * gross * KG_H)
    gas_recycle = connect(fs, "co2_recycle", hot.gas_out, cold, "gas_feed")
    # The link and capture parameter impose a nonnegative rate, including exact zero.
    gas_recycle.co2_kg_h[0].domain = pe.Reals
    co2_return = gas_recycle.co2_kg_h[0] / KG_H

    # Cooling changes the temperature, without separation or reaction. Carry
    # the hot-liquor composition on both legs of the recycle. Concentrations
    # are mol/L on the hot volume basis, including hydrogen as water equivalents.
    def concentration(i):
        if i in hot.liquid_mol_comp:
            return hot.liquid_mol_comp[i] / u.mol / (1000 * vh)
        return 0.0

    concentrations = {
        name: concentration(key)
        for name, key in [("Li", LI), ("Na", NA), ("K", K), ("Cl", CL)]
    }
    concentrations["water_equiv"] = (
        concentration(W)
        + (concentration(B) + 3 * concentration(H) + concentration(OH)) / 2
    )
    concentrations["excess_co2"] = (
        concentration(GAS)
        + concentration(B)
        + concentration(C)
        - (concentration(LI) + concentration(NA) + concentration(K) - concentration(CL))
        / 2
    )
    mother_liquor = view(
        hot,
        "mother",
        liquid_m3_h=batches * (vh - purge - cake),
        **{f"{k.lower()}_mol_l": x for k, x in concentrations.items()},
    )
    hot_conc = {k: mother_liquor.vars[f"{k.lower()}_mol_l"] for k in concentrations}
    if isinstance(cold, FlashData):
        # pylint: disable-next=import-outside-toplevel
        from prommis.produced_water.native_flowsheet import add_native_mother_return

        recycle, returned = add_native_mother_return(fs, (vh - purge - cake) / vh)
    else:
        recycle = _add_mother_return(fs, mother_liquor, hot_conc)
        # Returned species, mol/h.
        returned = {
            k: recycle.liquid_m3_h * 1000 * recycle.vars[f"{k.lower()}_mol_l"]
            for k in concentrations
        }
    cold.li_balance = pe.Constraint(
        expr=(fresh + returned["Li"] * 0.036945) / feed == batches * vc * c / feed
    )
    cold.co2_makeup_kg_h = pe.Expression(
        expr=gross
        - co2_return
        + 0.04401
        * (batches * vh * 1000 * hot_conc["excess_co2"] - returned["excess_co2"])
    )
    cold.water_makeup_mol_h = pe.Expression(
        expr=batches * vh * 1000 * hot_conc["water_equiv"] - returned["water_equiv"]
    )
    cold.net_di_water_mol_h = pe.Expression(
        expr=cold.water_makeup_mol_h
        - (0 if replay else wash.retained_water_kg_h[0] / KG_H / water_molar_mass)
    )
    # All overhead water is refluxed. The TEA prices replacement liquor at
    # its water-like volume and the dryer moisture at the retained cake basis.
    purge_m3_h = batches * (vh - cake) - recycle.liquid_m3_h
    makeup = cold.co2_makeup_kg_h
    # Crude-cake Ca and Mg load the IX bed, which releases two Na per divalent.
    ix.hardness_load_kg_h.unfix()
    fs.hardness_feed = pe.Constraint(
        fs.time,
        ix.divalents,
        rule=lambda b, t, j: ix.hardness_load_kg_h[t, j] == hardness[j] * KG_H,
    )
    for t, j in ix.hardness_load_kg_h:
        ix.hardness_load_kg_h[t, j].set_value(V(hardness[j]))
        if pe.is_fixed(hardness[j]) and V(hardness[j]) == 0:
            ix.hardness_slip_kg_h[t, j].fix(0)
            ix.slip_eq[t, j].deactivate()
            dryer.impurity_kg_h[t, j].fix(0)
            dryer.impurity_eq[t, j].deactivate()
    for e, ion in (("K", K), ("Cl", CL)):
        if ion not in cold.feed_mol_comp:
            dryer.impurity_kg_h[0, e].fix(0)
            dryer.impurity_eq[0, e].deactivate()
    ix.removed_kg_h = pe.Expression(
        fs.time,
        ix.divalents,
        rule=lambda b, t, e: b.hardness_load_kg_h[t, e] - b.hardness_slip_kg_h[t, e],
    )
    ix.initialize()
    # Washed-cake salt from the mother liquor (mol/kg water) plus the Na
    # released during sodium-form chelation enters the recycle inventory.
    impurity = {k: washed.impurity_kg_h[0, k] / KG_H for k in wash.ions}
    ix_na_mol_h = ix.sodium_release_kg_h[0] / KG_H * 1000 / MOLAR_MASS["Na"]
    if not replay:
        _check_sodium(
            cake_state.source,
            V(impurity["Na"]) * 1000 / MOLAR_MASS["Na"],
            V(ix_na_mol_h),
            settings.bleed_fraction * V(batches),
        )
    impurity["Na"] += ix.sodium_release_kg_h[0] / KG_H
    salts = (
        ("Na", NA, cold.na),
        ("Cl", CL, cold.cl),
        ("K", K, cold.k),
    )
    if not replay:
        # Spectator ions leave only in the cake draw and liquid bleed. Seed
        # their flash inventory from that loss at the initialized circulation.
        drained_batches = V(batches * (cake + purge) / vh)
        for elem, ion, count in salts:
            if ion in cold.feed_mol_comp:
                amount = V(impurity[elem]) * 1000 / MOLAR_MASS[elem] / drained_batches
                count.set_value(max(count.lb, min(amount, count.ub)))
        initialize_liquor(fs)
        propagate_state(fs.mother_liquor)
        propagate_state(fs.cooled_mother)
        cold.circulation.set_value(V(fresh / (dry_per_batch + purge * r)) / 1000)
    for elem, ion, count in salts:
        aw = MOLAR_MASS[elem]

        if ion not in cold.feed_mol_comp:
            continue
        returned_ion = returned[elem]
        cold.add_component(
            "inventory_" + elem,
            pe.Constraint(
                expr=count / u.mol * cold.circulation
                == (impurity[elem] * 1000 / aw + returned_ion) / 1000
            ),
        )
    # Salt carried into the dryer is the hot mother-liquor concentration
    # times entrained volume, including when the liquor return is throttled.
    hot.cake_water_kg_h = pe.Expression(
        expr=batches * hot.cake_liquor_fraction * liquid_water
    )
    entrainment = (
        {}
        if replay
        else {
            "entrained_liquor_m3_h": batches * cake * M3_H,
            "water_evaporated_kg_h": hot.cake_water_kg_h * KG_H,
        }
    )
    outlet(
        hot,
        "cake_outlet",
        crystal_kg_h=batches * crystal * KG_H,
        conc_mol_l={k: hot_conc[k] * MOL_L for k in dryer.liquor_ions},
        **entrainment,
    )
    fs.crystal_cake = Arc(source=hot.cake_outlet, destination=dryer.feed)
    fs.hardness_slip = Arc(source=ix.slip_outlet, destination=dryer.hardness_inlet)
    propagate_state(fs.crystal_cake)
    propagate_state(fs.hardness_slip)
    dryer.initialize()
    dry = dryer.product_lce_kg_h[0] / KG_H
    dryer.costing_water_kg_h = pe.Expression(
        expr=dry * held if replay else dryer.water_evaporated_kg_h[0] / KG_H
    )
    view(hot, "cake", lce_kg_h=dry)
    hot.bleed_volume_m3_h = pe.Expression(expr=purge_m3_h)
    bleed_litres = 1000 * hot.bleed_volume_m3_h
    hot.bleed_excess_co2_mol_h = pe.Expression(
        expr=bleed_litres * hot_conc["excess_co2"]
    )
    hot.bleed_mol_h = pe.Expression(
        ("H2O", "Li", "Na", "Cl", "K", "C"),
        initialize={
            "H2O": bleed_litres
            * (hot_conc["water_equiv"] if replay else concentration(W)),
            **{
                e: bleed_litres * hot_conc[e] if ion in hot.liquid_mol_comp else 0
                for e, ion in (("Li", LI), ("Na", NA), ("Cl", CL), ("K", K))
            },
            "C": bleed_litres * sum(concentration(i) for i in (B, C, GAS)),
        },
    )
    m.finishing_bleed = split_return(
        fs, "finishing_bleed_link", hot.bleed_mol_h, bleed_return, bleed_return_fraction
    )
    hot.effluent_bleed_m3_h = pe.Expression(
        expr=(
            hot.bleed_volume_m3_h
            if replay
            else (1 - fs.finishing_bleed_link.fraction) * hot.bleed_volume_m3_h
        )
    )
    hot.uncaptured_co2_kg_h = pe.Expression(expr=gross - co2_return)
    hot.gross_co2_kg_h = pe.Expression(expr=gross)
    dryer.grade_mg_kg_lce = pe.Expression(
        dryer.liquor_ions - ("Li",),
        rule=lambda b, e: b.impurity_kg_h[0, e] * 1e6 / b.product_lce_kg_h[0],
    )
    dryer.grade_margin_mg_kg_lce = pe.Expression(
        dryer.grade_mg_kg_lce.index_set(),
        rule=lambda b, e: b.component(f"max_{e}_mg_kg") - b.grade_mg_kg_lce[e],
    )
    _alias(dryer, "purity", dryer.purity_constraint[0])
    for k in ("Na", "K", "Cl"):
        _alias(dryer, "limit_" + k, dryer.grade_constraint[0, k])
    pe.TransformationFactory("network.expand_arcs").apply_to(m)
    costs, installed, steam = costing(
        fs,
        feed,
        dry,
        batches * hot.feed_volume_m3 / u.m**3,
        purge_m3_h,
        gross,
        makeup,
        co2_return,
        recycle.liquid_m3_h,
        batches * water * 0.018015,
        cold.tc,
        hot.th,
        cold.pc,
        ph,
        retained_cake_water_kg_h=0 if replay else wash.retained_water_kg_h[0] / KG_H,
        basis=basis,
        effluent_bleed=hot.effluent_bleed_m3_h,
    )
    plant = fs.finishing_costing
    train = plant.train_usd_t
    # Transfer the upstream net charge once on the actual incoming LCE basis,
    # including dissolved lithium in the interstitial liquid of physical cakes.
    plant.delivered_cost_usd_y = pe.Expression(
        expr=gate * feed_y + plant.annual_cost_usd_y + plant.return_cooling_usd_y
    )
    total = plant.delivered_cost_usd_y / plant.finished_t_y
    if fix_controls:
        for key, var in finishing_controls(fs).items():
            var.fix(getattr(settings, key))
    m.obj = pe.Objective(expr=total / 1000)

    hot.whole_cake_li_closure_kg_h = pe.Expression(
        expr=dry
        + hot.bleed_mol_h["Li"] * LCE_PER_LI
        + wash.wash_loss_kg_h[0] / KG_H
        - feed_lce
    )

    formulas = {
        W: (0, 0, 2, 1, 0, 0, 0, 0),
        LI: (1, 0, 0, 0, 0, 0, 0, 1),
        C: (0, 1, 0, 3, 0, 0, 0, -2),
        GAS: (0, 1, 0, 2, 0, 0, 0, 0),
        B: (0, 1, 1, 3, 0, 0, 0, -1),
        H: (0, 0, 3, 1, 0, 0, 0, 1),
        OH: (0, 0, 1, 1, 0, 0, 0, -1),
        NA: (0, 0, 0, 0, 1, 0, 0, 1),
        K: (0, 0, 0, 0, 0, 1, 0, 1),
        CL: (0, 0, 0, 0, 0, 0, 1, -1),
    }

    drain = (purge_m3_h + batches * cake) / vh
    net = {
        i: drain * hot.liquid_mol_comp[i] / u.mol
        for i in formulas
        if i in hot.liquid_mol_comp
    }
    n_solid = batches * crystal / CARBONATE_KG_MOL
    for i, count in ((LI, 2), (C, 1)):
        net[i] += count * (n_solid - fresh / CARBONATE_KG_MOL)
    for ion, elem in ((NA, "Na"), (K, "K"), (CL, "Cl")):
        salt_in = impurity[elem] * 1000 / MOLAR_MASS[elem]
        net[ion] = (
            hot.bleed_mol_h[elem]
            + dryer.impurity_kg_h[0, elem] / KG_H * 1000 / MOLAR_MASS[elem]
            - salt_in
        )
        net[C] -= formulas[ion][-1] * salt_in / 2
    net[GAS] += (gross - co2_return - makeup) / 0.04401
    net[W] -= cold.water_makeup_mol_h
    elements = ("Li", "C", "H", "O", "Na", "K", "Cl", "charge")
    residuals = {
        e: sum(net[i] * formulas[i][j] for i in net) for j, e in enumerate(elements)
    }
    fs.finishing_loop_mol_h = pe.Expression(elements, initialize=residuals)
    masses = {"Li": 6.94, "C": 12.011, "H": 1.008, "O": 15.999} | {
        e: MOLAR_MASS[e] for e in ("Na", "K", "Cl")
    }
    fs.finishing_loop_mass_g_h = pe.Expression(
        expr=sum(fs.finishing_loop_mol_h[e] * aw for e, aw in masses.items())
    )

    def report(log):
        diag = {
            k: float(re.search("^" + k + r"\.*:\s+\S+\s+(\S+)", log, re.M)[1])
            for k in ["Dual infeasibility", "Constraint violation", "Complementarity"]
        }
        for side, stage in (("cold", cold), ("hot", hot)):
            net = {
                i: (
                    V(stage.liquid_mol_comp[i] - stage.feed_mol_comp[i])
                    if i in stage.liquid_mol_comp
                    else 0.0
                )
                for i in formulas
            }
            for i in (W, GAS):
                net[i] += V(stage.vapor_mol_comp[i])
            n = V(stage.solid_mol_comp["Li2CO3"])
            net[LI] += 2 * n
            net[C] += n
            diag[side + "_mol_residuals"] = {
                name: sum(net[i] * f[j] for i, f in formulas.items())
                for j, name in enumerate(
                    ("Li", "C", "H", "O", "Na", "K", "Cl", "charge")
                )
            }
        diag["finishing_loop_mol_h"] = {
            e: V(n) for e, n in fs.finishing_loop_mol_h.items()
        }
        diag["finishing_loop_mass_g_h"] = V(fs.finishing_loop_mass_g_h)
        ledger = m.finishing_bleed
        conditioning = ledger.get("conditioning")
        if isinstance(conditioning, Mapping):
            ledger = {**conditioning, **ledger}
        diag.update(
            cake_source=cake_state.source,
            dryer_costing_basis=(
                "historical_finished_lce" if replay else "entrained_water"
            ),
            physical_crude_cake_closure=not replay,
            effluent_costing_basis=(
                "historical_gross_bleed" if replay else "purged_bleed"
            ),
            grade_mg_kg_lce={k: V(n) for k, n in dryer.grade_mg_kg_lce.items()},
            grade_margin_mg_kg_lce={
                k: V(n) for k, n in dryer.grade_margin_mg_kg_lce.items()
            },
            grade_compliant=(
                V(dryer.product_purity[0]) >= V(dryer.min_purity)
                and all(V(n) >= 0 for n in dryer.grade_margin_mg_kg_lce.values())
            ),
            finishing_bleed_mol_h={
                name: {e: V(n) for e, n in stream.components.items()}
                for name, stream in ledger.items()
                if isinstance(stream, SideStream)
            },
        )
        diag["ipopt_iterations"] = int(
            re.search(r"Number of Iterations....:\s+(\d+)", log)[1]
        )
        diag["minimum_phase_amount_mol"] = min(
            V(sum(phase.values()))
            for stage in (cold, hot)
            for phase in (stage.liquid_mol_comp, stage.vapor_mol_comp)
        )
        diag["minimum_solid_mol"] = min(
            V(stage.solid_mol_comp["Li2CO3"]) for stage in (hot, cold)
        )
        row = dict(
            feed_t_y=feed_y,
            finished_t_y=plant.finished_t_y,
            delivered_cost_usd_y=plant.delivered_cost_usd_y,
            reporting_year=basis["reporting_year"],
            operating_hours=basis["operating_hours"],
            gate_usd_t=gate,
            cold_C=cold.tc,
            hot_C=hot.th,
            cold_total_bar=cold.pc,
            hot_total_bar=ph,
            cold_pco2_bar=cold.ppcold,
            hot_pco2_bar=pp,
            cold_g_L=c,
            hot_g_L=r,
            single_pass_pct=100 * crystal / (vc * c),
            recovery_pct=100 * dry / feed_lce,
            circulation_m3_h=batches * vc,
            steam_t_h=steam,
            steam_GJ_t=steam * LATENT * 1000 / dry,
            co2_return_kg_h=co2_return,
            water_makeup_mol_h=cold.water_makeup_mol_h,
            co2_makeup_kg_h=makeup,
            capex_M=installed / 1e6,
            train_usd_t=train,
            purge_loss_usd_t=gate * purge_m3_h * r / dry,
            wash_loss_usd_t=gate * wash.wash_loss_kg_h[0] / KG_H / dry,
            total_usd_t=total,
            purity_pct=100 * dryer.product_purity[0],
            sensible_recovery=hx.hx,
            bleed_fraction=hot.bleed,
            dry_product_kg_h=dry,
            wash_loss_kg_h=wash.wash_loss_kg_h[0] / KG_H,
            purge_loss_kg_h=purge_m3_h * r,
            hot_recycle_m3_h=recycle.liquid_m3_h,
            hx_approach_K=(1 - hx.hx) * (hot.th - cold.tc),
            li_closure_kg_h=fresh - dry - purge_m3_h * r,
            whole_cake_li_closure_kg_h=hot.whole_cake_li_closure_kg_h,
            dryer_water_evaporated_kg_h=(
                hot.cake_water_kg_h if replay else dryer.water_evaporated_kg_h[0]
            ),
            dryer_costing_water_kg_h=dryer.costing_water_kg_h,
            net_di_water_mol_h=cold.net_di_water_mol_h,
            wash_crystal_dissolution_kg_h=wash.crystal_dissolution_kg_h[0],
            wash_displaced_lce_kg_h=wash.displaced_lce_kg_h[0],
            **{k + "_ppm": dryer.impurity_ppm[0, k] for k in dryer.impurities},
        )
        return (
            {k: V(v) for k, v in row.items()}
            | {
                k: diag[k]
                for k in (
                    "cake_source",
                    "dryer_costing_basis",
                    "effluent_costing_basis",
                    "grade_compliant",
                )
            },
            {k: V(v) for k, v in costs.items()},
            diag,
        )

    m.report_solution = report
    return m


def optimize(feed_y, gate, mother, hot_pco2=None):
    m = build_model(feed_y, gate, mother, hot_pco2)
    return solve_model(m)


def check_finishing_salts(model):
    """Check the flash species against the live cake before initialization or solve."""
    # pylint: disable-next=import-error
    from epcsaft.examples.li_bicarbonate.model import CL, K

    fs = model.fs
    _validate_offset(V(fs.decarbonation.excess))
    cake = model.finishing_cake
    retained = (1 - V(fs.hot_wash.displacement)) * V(cake.entrained_water_kg_h)
    species = fs.bicarbonation.feed_mol_comp
    changed = [
        e
        for e, ion in (("K", K), ("Cl", CL))
        if (retained * V(cake.mother_mol_kg.get(e, 0)) > 0) != (ion in species)
    ]
    if changed:
        raise ValueError(
            f"Live post-wash salt inventory changed for {', '.join(changed)}. "
            "Rebuild finishing with the current cake assay and displacement."
        )
    # Sodium is always present and also enters from the polishing bed.
    ix_na = _cake_ix_sodium(cake, V(fs.ix_polishing.divalent_slip))
    _check_sodium(cake.source, retained * V(cake.mother_mol_kg.get("Na", 0)), ix_na, 0)


def _solve_cyipopt(model, options, logfile):
    """Use the equilibrium-aware PyNumero reader for exact second derivatives."""
    # pylint: disable=import-error
    from epcsaft.pynumero import EquilibriumPyomoNLP
    from epcsaft_pse.properties import ConservedEquilibriumStateData
    from epcsaft_pse.solver import get_coupled_cyipopt_solver

    first = model.finishing_derivatives == "first_order"
    for state in model.block_data_objects(active=True):
        if (
            isinstance(state, ConservedEquilibriumStateData)
            and state.config.has_phase_equilibrium
        ):
            if state.params.config.derivatives != model.finishing_derivatives:
                raise ValueError(f"Mixed derivative orders at {state.name}")
    options = {k.removeprefix("OF_"): v for k, v in options.items()}
    if options["hessian_approximation"] != ("limited-memory" if first else "exact"):
        raise ValueError("Hessian approximation conflicts with callback derivatives")
    options.update(acceptable_iter=0, bound_relax_factor=0.0)
    solver = get_coupled_cyipopt_solver(
        model, limited_memory=first, solver_options=options
    )
    result, nlp = solver.solve(
        model,
        return_nlp=True,
        options={"output_file": str(logfile), "file_print_level": 5},
    )
    if isinstance(nlp, EquilibriumPyomoNLP) == first:
        raise RuntimeError("Unexpected coupled equilibrium NLP reader")
    return result


def solve_model(m, *, solver=None, solver_options=None):
    """Solve finishing with Hessian settings compatible with its flash callbacks."""
    if solver == "cyipopt":
        require_optional("cyipopt")
    check_finishing_salts(m)
    mode = m.finishing_derivatives
    options = dict(
        tol=1e-10,
        OF_acceptable_iter=0,
        dual_inf_tol=1e-9,
        constr_viol_tol=1e-10,
        compl_inf_tol=1e-10,
        linear_solver="mumps",
        bound_relax_factor=0,
        max_iter=300,
        hessian_approximation="limited-memory" if mode == "first_order" else "exact",
    )
    dof = degrees_of_freedom(m)
    integrated = hasattr(m, "upstream_cake")
    if integrated:
        options = dict(
            tol=1e-8,
            max_iter=180,
            bound_push=1e-11,
            bound_frac=1e-11,
            mu_init=1e-8,
            linear_solver="mumps",
            bound_relax_factor=0,
            hessian_approximation="exact",
            OF_acceptable_constr_viol_tol=1e-10,
            **m.ipopt_scaling,
        )
        if dof == 0:
            options.update(tol=1e-10, constr_viol_tol=1e-10, OF_acceptable_iter=0)
    options.update(solver_options or {})
    if (
        not integrated
        and dof > 0
        and isinstance(m.fs.bicarbonation, ReactiveElectrolyteFlash)
    ):
        options.setdefault("nlp_scaling_method", "user-scaling")
    if dof == 0:
        # A fixed-recipe seed must satisfy the balance tolerance on an acceptable exit.
        options.setdefault("OF_acceptable_constr_viol_tol", options["constr_viol_tol"])
    if mode == "first_order" and options["hessian_approximation"] != "limited-memory":
        raise ValueError(
            "First-order finishing callbacks require a limited-memory Hessian"
        )
    if not integrated:
        # Presolve fixed payroll, zero revenue and other constant accounts.
        pe.TransformationFactory("contrib.constraints_to_var_bounds").apply_to(
            m.fs.finishing_costing
        )
    with TemporaryDirectory() as scratch:
        logfile = Path(scratch) / "ipopt.log"
        if solver == "cyipopt":
            result = _solve_cyipopt(m, options, logfile)
        else:
            if solver is None or isinstance(solver, str):
                solver = pe.SolverFactory(solver or "ipopt")
            result = solver.solve(m, logfile=str(logfile), options=options)
        log = logfile.read_text()
        if not pe.check_optimal_termination(result):
            raise RuntimeError(log[-5000:])
    if integrated:
        from prommis.produced_water.process.strip_and_carbonation import (
            check_carbonation_solution,
        )

        check_carbonation_solution(m.fs)
    row, costs, diagnostics = m.report_solution(log)
    if solver == "cyipopt":
        count = re.search(
            r"Number of Lagrangian Hessian evaluations[. ]*[:=]\s*(\d+)", log
        )
        diagnostics["hessian_evaluations"] = int(count[1])
        if (
            mode == "exact"
            and diagnostics["ipopt_iterations"]
            and not diagnostics["hessian_evaluations"]
        ):
            raise RuntimeError("No Hessians evaluated during exact solve")
    return row, costs, diagnostics


def failed_checks(row, d):
    costs = sum(
        row[k]
        for k in ("gate_usd_t", "wash_loss_usd_t", "purge_loss_usd_t", "train_usd_t")
    )
    checks = {
        "finishing loop element balance": max(
            map(abs, d["finishing_loop_mol_h"].values())
        )
        <= LOOP_ELEMENT_TOL_MOL_H,
        "finishing loop mass balance": abs(d["finishing_loop_mass_g_h"])
        <= LOOP_MASS_TOL_G_H,
        "positive phases": min(d["minimum_phase_amount_mol"], d["minimum_solid_mol"])
        > 0,
        "flash balance": max(
            abs(v)
            for side in ("hot", "cold")
            for v in d[side + "_mol_residuals"].values()
        )
        <= 1e-8,
        "lithium closure": max(
            abs(row["li_closure_kg_h"]),
            abs(row.get("whole_cake_li_closure_kg_h", 0)),
        )
        <= 1e-6,
        "product purity": row["purity_pct"] >= 99.5,
        "cost reconstruction": abs(row["total_usd_t"] - costs) < 1e-6,
    }
    return [name for name, ok in checks.items() if not ok]
