#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Produced-water plant with native IDAES carbonate equilibrium flash states."""

import pyomo.environ as pe

from idaes.core import EnergyBalanceType
from idaes.core.util.misc import add_object_reference
from idaes.models.unit_models import Flash

from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.native_properties import (
    EpcsaftElectrolyteParameterBlock,
    inventories,
)

u = pe.units
PHASE_OUTLETS = {"Liq": "liq_outlet", "Vap": "vap_outlet", "Sol": "sol_outlet"}


def add_native_flash(fs, name, engine, problem, derivatives):
    """Attach a standard Flash and convert the one-second batch interfaces to rates."""
    try:
        from epcsaft.examples.li_bicarbonate.model import CL, GAS, LI, NA, K, W
    except ModuleNotFoundError as exc:
        if exc.name != "epcsaft":
            raise
        raise ModuleNotFoundError(
            "Install the lithium tutorial environment (lithium_setup.md)."
        ) from exc

    params = EpcsaftElectrolyteParameterBlock(engine=engine, problem=problem)
    fs.add_component(name + "_properties", params)
    flash = Flash(
        property_package=params,
        phase_outlet_map=PHASE_OUTLETS,
        energy_balance_type=EnergyBalanceType.none,
        has_heat_transfer=False,
        has_pressure_change=False,
    )
    fs.add_component(name, flash)
    inlet = flash.control_volume.properties_in[0]
    outlet = flash.control_volume.properties_out[0]
    add_object_reference(flash, "temperature", inlet.temperature)
    add_object_reference(flash, "pressure", inlet.pressure)
    flash.isothermal = pe.Constraint(expr=outlet.temperature == inlet.temperature)
    flash.feed_mol_comp = pe.Var(
        engine.component_ids,
        initialize=params.feed_start,
        bounds=(0, None),
        units=u.mol,
    )
    rates = inventories(flash.feed_mol_comp)
    flash.feed_basis = pe.Constraint(
        params.component_list,
        rule=lambda b, j: inlet.flow_mol_comp[j] == rates[j] / u.s,
    )

    # The liquid port supplies the elemental ion totals. Resolve the carbonate
    # and water species for IX on the equilibrium state's true-species basis.
    ions = {LI: "lithium", NA: "sodium", K: "potassium", CL: "chloride"}

    def liquid_amount(b, j):
        if j in ions:
            return b.liq_outlet.flow_mol_comp[0, ions[j]] * u.s
        return outlet.flow_mol_phase_comp_true["Liq", j] * u.s

    flash.liquid_mol_comp = pe.Expression(engine.component_ids, rule=liquid_amount)
    gas = {W: "water_equivalent", GAS: "carbon"}
    flash.vapor_mol_comp = pe.Expression(
        gas, rule=lambda b, j: b.vap_outlet.flow_mol_comp[0, gas[j]] * u.s
    )
    # The solid port carries two Li equivalents per mole of Li2CO3.
    flash.solid_mol_comp = pe.Expression(
        ["Li2CO3"], rule=lambda b, j: b.sol_outlet.flow_mol_comp[0, "lithium"] * u.s / 2
    )
    flash.liquid_volume_m3 = pe.Expression(
        expr=sum(flash.liquid_mol_comp.values()) / outlet.dens_mol_liq
    )

    def seed():
        for state in (inlet, outlet):
            state.temperature.set_value(inlet.temperature.value)
            state.pressure.set_value(inlet.pressure.value)
            for j, amount in rates.items():
                state.flow_mol_comp[j].set_value(pe.value(amount))
            state.seed_equilibrium()

    flash.seed_properties = seed
    return flash


def build(model=None, **kwargs):
    """Build the shared extraction, strip, carbonation and costing train with native flashes."""
    return plant.build(model, flash_builder=add_native_flash, **kwargs)
