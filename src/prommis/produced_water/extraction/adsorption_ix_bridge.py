#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Hydraulic, breakthrough and optional activity outputs from PrOMMiS IX."""

from pyomo.environ import units as u


def ion_exchange_cycle_outputs(unit):
    """Read live outputs for the configured IonExchangeMultiComp train.

    Removal integrates the host's breakthrough curves over loading. A measured
    Li cycle must establish the allocation to eluate, rinses and wastes.
    Regeneration and rinse volumes describe solutions and require a water-source
    inventory before they can be counted as freshwater purchases.
    """
    pumping = {
        "loading": unit.main_pump_power,
        "backwash": unit.backwash_pump_power,
    }
    solution = {"backwash": unit.backwash_flow_rate * unit.backwash_time}
    if unit.config.regenerant != "single_use":
        pumping.update(rinse=unit.rinse_pump_power, regeneration=unit.regen_pump_power)
        solution.update(
            rinse=unit.rinse_flow_rate * unit.rinse_time,
            regeneration=unit.regen_flow_rate * unit.regeneration_time,
        )
    return {
        "bed_volume": unit.bed_volume,
        "column_volume": unit.column_volume,
        "columns": unit.number_columns,
        "installed_columns": unit.number_columns_total,
        "loading_time": unit.target_breakthrough_time,
        "cycle_time": unit.cycle_time,
        "removed_mol": {
            ion: u.convert(
                unit.total_mass_removed[ion] * unit.target_breakthrough_time,
                to_units=u.mol,
            )
            for ion in unit.reactive_ion_set
        },
        "solution_volume": solution,
        "pump_power": pumping,
    }


def attach_ion_exchange_activities(unit, *, model, species, counter_ion, outputs):
    """Attach and initialize optional reporting equations at an initialized IX inlet."""
    # pylint: disable=import-outside-toplevel
    try:
        from epcsaft_pse import adapt_mcas
    except ModuleNotFoundError as error:
        if error.name not in {"epcsaft", "epcsaft_pse"}:
            raise
        raise ModuleNotFoundError(
            f"IX activity reporting requires epcsaft and epcsaft_pse (missing {error.name})",
            name=error.name,
        ) from error
    except ImportError as error:
        raise ImportError(
            "IX activity reporting requires epcsaft_pse with adapt_mcas"
        ) from error
    from prommis.ion_exchange.ion_exchange_multicomponent import (
        IonExchangeMultiCompData,
    )

    if not isinstance(unit, IonExchangeMultiCompData):
        raise TypeError("unit must be a PrOMMiS IonExchangeMultiComp")
    # The IX adapter does not forward the solvent to the MCAS activity block.
    state = unit.process_flow.properties_in[unit.flowsheet().time.first()]
    state.epcsaft_activity = adapt_mcas(
        state,
        model=model,
        species=species,
        counter_ion=counter_ion,
        solvent="H2O",
        outputs=outputs,
    )
    state.epcsaft_activity.initialize()
    return state.epcsaft_activity
