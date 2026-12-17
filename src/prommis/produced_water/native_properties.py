#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Conserved inventory basis of the lithium bicarbonate finishing flashes."""

import pyomo.environ as pe

RATE = pe.units.mol / pe.units.s


def _projection():
    """True-species coefficients of the independent material balances."""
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
    return {
        "water_equivalent": {W: 1, B: 0.5, H: 1.5, OH: 0.5},
        "lithium": {LI: 1, "Li2CO3": 2},
        "carbon": {C: 1, GAS: 1, B: 1, "Li2CO3": 1},
        "sodium": {NA: 1},
        "potassium": {K: 1},
        "chloride": {CL: 1},
    }


def inventories(amounts):
    """Project true species amounts onto the independent material balances."""
    return {
        k: sum(a * amounts[j] for j, a in row.items() if j in amounts)
        for k, row in _projection().items()
        if any(j in amounts for j in row)
    }


def neutral_species(q):
    """Electroneutral true-species amounts from the conserved inventory mapping."""
    # pylint: disable-next=import-error
    from epcsaft.examples.li_bicarbonate.model import CL, GAS, LI, NA, C, K, W

    water, li, carbon, na = (
        q[name] for name in ("water_equivalent", "lithium", "carbon", "sodium")
    )
    k, cl = q.get("potassium", 0), q.get("chloride", 0)
    carbonate = (li + na + k - cl) / 2
    return {
        W: water,
        LI: li,
        C: carbonate,
        GAS: carbon - carbonate,
        NA: na,
        K: k,
        CL: cl,
    }


def set_finishing_state_bounds(state):
    """Keep the density inputs and T/P on the finishing property domain."""
    state.temperature.setlb(283.15)
    state.temperature.setub(368.15)
    state.pressure.setlb(1e4)
    state.pressure.setub(1e6)
    if state.config.has_phase_equilibrium:
        # Density evaluates these phase amounts at every NLP trial point.
        for amount in state.flow_mol_phase_comp_true.values():
            amount.setlb(0)


def electrolyte_properties(engine, problem, derivatives="exact"):
    """Build the shared VLSE property package on the sensible liquid basis."""
    try:
        from epcsaft.examples.li_bicarbonate.model import W
        from epcsaft_pse import ConservedEquilibriumParameterBlock
    except ModuleNotFoundError as exc:
        package = (exc.name or "").partition(".")[0]
        if package not in {"epcsaft", "epcsaft_pse"}:
            raise
        raise ModuleNotFoundError(
            "Finishing requires the optional epcsaft and epcsaft-pse packages "
            "(see lithium_setup.md).",
            name=package,
        ) from exc

    ids = engine.component_ids
    projection = {
        k: {j: a for j, a in row.items() if j in ids or j == "Li2CO3"}
        for k, row in _projection().items()
    }
    projection = {k: row for k, row in projection.items() if row}
    columns = [
        neutral_species(dict.fromkeys(projection, 0.0) | {k: 1.0}) for k in projection
    ]
    return ConservedEquilibriumParameterBlock(
        model=engine,
        problem=problem,
        inventories=projection,
        engine_controls=tuple(projection),
        feed_matrix={j: [column.get(j, 0.0) for column in columns] for j in ids},
        phases={"L": "Liq", "V": "Vap", "Li2CO3": "Sol"},
        identity_component=W,
        derivatives=derivatives,
    )


def eos_water_saturation_bar(engine, temperature_c, *, block=None):
    """Project pure water from the flash mixture for a scalar or live pressure."""
    # pylint: disable=import-error
    from epcsaft.examples.li_bicarbonate.model import W
    from epcsaft.idaes import pure_saturation_pressure
    from epcsaft.idaes._saturation import (
        PropertyExternalFunction,
        asl_library,
        property_asl_record,
        saturation_parameters,
    )

    water, _ = saturation_parameters(engine, W)
    if block is None:
        result = pure_saturation_pressure(water, temperature_c + 273.15)
        if not result.available:
            raise RuntimeError(result.message)
        return result.pressure_pa / 1e5

    # The pressure selector supplies both T derivatives to the nonlinear solver.
    u = pe.units
    active = water.active_parameter_values
    block.water_psat = PropertyExternalFunction(
        library=str(asl_library()),
        function="epcsaft_pure_saturation",
        units=u.Pa,
        arg_units=[u.K, *[u.dimensionless] * len(active), None, None],
    )
    pressure = block.water_psat(
        (temperature_c + 273.15) * u.K, *active, property_asl_record(water), "0"
    )
    return u.convert(pressure, to_units=u.bar) / u.bar
