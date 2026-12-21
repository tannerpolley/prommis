#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Nameplate equipment and purchases for the Mars Hill lithium circuit.

Model flows are per raw litre. Liquid volumes in the sizing calculations are m3/h,
masses kg/h, heat MJ/h and power kW. All equipment sees the hourly nameplate duty.
"""

import math
from dataclasses import replace
from functools import cache
from numbers import Integral

from pyomo.environ import Block, Constraint, ConstraintList, Param, Var
from pyomo.environ import units as u
from pyomo.environ import value

from prommis.produced_water.process import cleanup_and_evaporation, costing
from prommis.produced_water.process import design as flowsheet
from prommis.produced_water.process import waters as brines
from prommis.produced_water.process.costing import load_screening_cost_assumptions
from prommis.produced_water.process.routes import (
    DomainCheck,
    MaterialApplicabilityError,
    Purchase,
)

SETTLER_LOADING_M3_H_M2 = 1.83
THICKENER_WORKING_FT3 = 1000.0
THICKENER_RESIDENCE_H = 3.0
THICKENER_SLURRY_KG_M3 = 60.0


def thickener_volume_ft3(slurry_m3_h):
    """Working volume at the common thickener residence time."""
    return (
        slurry_m3_h
        * THICKENER_RESIDENCE_H
        * u.convert_value(1, from_units=u.m**3, to_units=u.ft**3)
    )


def thickener_count(dry_solids_kg_h):
    """Count the installed vessels when dry solids set the slurry duty."""
    volume = thickener_volume_ft3(dry_solids_kg_h / THICKENER_SLURRY_KG_M3)
    return max(1, math.ceil(volume / THICKENER_WORKING_FT3))


def thickener_power_kw(count, volume_per_vessel_ft3):
    return count * 0.0018963 * volume_per_vessel_ft3**1.2195


@cache
def sensible_heat_mj_kg(inlet_k=298.15, outlet_k=343.15, pressure_pa=101325):
    from idaes.models.properties.iapws95 import htpx

    p = pressure_pa * u.Pa
    return (htpx(T=outlet_k * u.K, P=p) - htpx(T=inlet_k * u.K, P=p)) / (
        1e6 * brines.WATER_MOLAR_MASS_KG
    )


def liquor_kg(stream):
    """Li, Na, Cl and carbonate equivalents from the carbonation outlet in mol/raw L."""
    masses = {e: brines.MOLAR_MASS[e] / 1000 for e in ("Li", "Na", "Cl")}
    masses.update(
        C=(brines.MOLAR_MASS["C"] + 3 * brines.MOLAR_MASS["O"]) / 1000,
        H2O=brines.WATER_MOLAR_MASS_KG,
    )
    return sum(stream[e] * masses[e] for e in masses if e in stream)


UTILITY_UNITS = {"power": u.kW, "heat": u.MJ / u.hr, "fresh_water": u.m**3 / u.hr}


def value_unit(duty, unit):
    return u.convert_value(1.0, from_units=duty.units, to_units=unit) * duty.quantity


def water_credit_usd_h(handoff):
    """Reconcile eligible reuse against the delivered service stream and period."""
    if handoff is None or "softening" not in handoff.conditioning_operations:
        return 0.0
    from prommis.produced_water.process.softening import qualified_volume_m3

    ledger = handoff.treatment_accounts["water_service"]
    if "credit_usd" not in ledger:
        return 0.0
    period = ledger["period_h"]
    service = handoff.side_streams.get("water_service")
    volume = service.volume_l_h * period / 1000 if service is not None else 0
    qualified = qualified_volume_m3(volume, ledger["receiving_use_qualification"])
    requested, price = (
        ledger["requested_eligible_offtake_m3"],
        ledger["unit_value_usd_m3"],
    )
    credited = min(requested, qualified)
    if (
        not all(math.isfinite(n) and n >= 0 for n in (requested, price))
        or not math.isclose(volume, ledger["water_service_m3"])
        or not math.isclose(qualified, ledger["qualified_m3"])
        or not math.isclose(credited, ledger["credited_m3"])
        or not math.isclose(credited * price, ledger["credit_usd"])
    ):
        raise ValueError("Inconsistent whole-water service credit")
    return ledger["credit_usd"] / period


def conditioning_purchases(handoff):
    """Reconcile period accounts to the whole-water ledger before hourly costing."""
    if handoff is None or "softening" not in handoff.conditioning_operations:
        return {}, 0.0
    from prommis.produced_water.process.softening import softening_masses

    accounts = handoff.treatment_accounts
    if not {"washed", "water_service"} <= accounts.keys():
        raise ValueError("Missing whole-water treatment accounts")
    washed, service = accounts["washed"], accounts["water_service"]
    period = service["period_h"]
    raw_l = period * handoff.raw_l_h
    masses = softening_masses(washed)
    quantities = service["gross_treatment_kg"]
    prices = service["treatment_prices_usd_kg"]
    if (
        not math.isfinite(period)
        or period <= 0
        or masses.keys() != quantities.keys()
        or masses.keys() != prices.keys()
        or any(not math.isfinite(p) or p < 0 for p in prices.values())
        or not math.isclose(
            math.fsum(quantities[k] * prices[k] for k in quantities),
            service["gross_treatment_usd"],
        )
        or any(not math.isclose(quantities[k], n * raw_l) for k, n in masses.items())
        or not math.isclose(service["wash_water_mol"], washed["wash_water_mol"] * raw_l)
    ):
        raise ValueError("Incomplete or inconsistent whole-water treatment ledger")
    if service["treatment_payer"] == "host":
        return {}, 0.0
    if service["treatment_payer"] != "project":
        raise ValueError("Unknown treatment payer")
    purchases = {
        ("softening_sludge" if k == "sludge" else k): Purchase(
            n / period * u.kg / u.hr,
            prices[k] * costing.usd_per(u.kg),
            "waste" if k == "sludge" else "chemical",
        )
        for k, n in quantities.items()
    }
    wash_m3_h = service["wash_water_mol"] / period * brines.WATER_MOLAR_MASS_KG / 1000
    return purchases, wash_m3_h


def merge_purchases(conditioning, recovery, common):
    """Each chemical or waste account has exactly one owner."""
    merged = {}
    reserved = {"purchased_power", "purchased_water", "purchased_heat"}
    for purchases in (conditioning, recovery, common):
        duplicates = (merged.keys() | reserved) & purchases.keys()
        if duplicates:
            raise ValueError(f"Duplicate purchase accounts {sorted(duplicates)}")
        merged.update(purchases)
    return merged


def build(model, scenario, *, crude_dryer, handoff=None):
    if not hasattr(model, "economic_basis"):
        # Direct account callers may already supply resolved prices, CRF and staffing.
        scenario = costing.economic_basis(scenario) | {
            k: scenario[k] for k in ("crf", "staff_per_shift") if k in scenario
        }
    fs, q = model.fs, scenario["capacity_m3_h"]
    usd = getattr(u, f"USD_{scenario['reporting_year']}")
    carbon = fs.carbonation
    annual_hours = scenario["operating_hours"]
    eq, buys, chemicals, waste = {}, {}, [], []
    thickeners, thickener_ratings = {}, {}
    fs.plant_sizing = b = Block()
    b.capacities = ConstraintList()
    recovery = model.recovery
    duties = {
        name: value_unit(duty, unit)
        for name, unit in UTILITY_UNITS.items()
        if (duty := recovery.duties.get(name)) is not None
    }
    power = duties.get("power", 0)
    conditioning, wash_m3_h = conditioning_purchases(handoff)
    water = duties.get("fresh_water", 0) + wash_m3_h
    basis = load_screening_cost_assumptions()

    def duty(name, expression):
        # An explicit material or hydraulic rate keeps common physical flows
        # from being expanded throughout the nonlinear equipment equations.
        initial = value(expression) / q
        variable = Var(initialize=initial)
        b.add_component(name, variable)
        b.add_component(name + "_balance", Constraint(expr=variable == expression / q))
        return q * variable

    def account(name, code, size, unit, count=1):
        if name in eq:
            raise ValueError(f"Duplicate equipment account {name}")
        eq[name] = (code, size * unit, count)

    def mix(name, flow, residence, codes, mass_kg_h=None):
        nonlocal power
        volume = flow * residence
        stir = basis.mixer_power_density * volume
        power += (
            stir
            + costing.hydraulics(flow, 0.0, aqueous_kg_h=mass_kg_h)["pump_power_kw"]
        )
        account(name + "_tank", codes[0], volume, u.m**3)
        account(name + "_agitator", codes[1], stir, u.kW)
        account(name + "_pump", codes[2], flow, u.m**3 / u.hr)

    def separate(name, flow, dry, wet, codes):
        nonlocal power
        account(name + "_settler", codes[0], flow / SETTLER_LOADING_M3_H_M2, u.m**2)
        account(name + "_press", codes[1], wet * 3 / 1000, u.m**3)
        account(name + "_conveyor", codes[2], wet, u.kg / u.hr)
        underflow = dry / THICKENER_SLURRY_KG_M3
        rating = scenario.get(name + "_thickener_rating", {})
        solids_limited = rating.get("solids_limited", value(underflow) <= value(flow))
        if solids_limited:
            slurry = underflow
            if hasattr(underflow - flow, "is_expression_type"):
                b.capacities.add(underflow <= flow)
        else:
            slurry = flow
            if hasattr(flow - underflow, "is_expression_type"):
                b.capacities.add(flow <= underflow)
        ft3 = thickener_volume_ft3(slurry)
        specified = scenario.get(name + "_thickener_count")
        n = specified or max(1, math.ceil(value(ft3) / THICKENER_WORKING_FT3))
        lower = rating.get("lower", bool(specified and n > 1))
        if hasattr(ft3, "is_expression_type"):
            b.capacities.add(ft3 <= THICKENER_WORKING_FT3 * n)
            if lower:
                b.capacities.add(THICKENER_WORKING_FT3 * (n - 1) <= ft3)
        thickeners[name] = n
        per = ft3 / n
        power_floor = rating.get("power_floor", value(per) < 10)
        if power_floor:
            if hasattr(per, "is_expression_type"):
                b.capacities.add(per <= 10)
            per = 10.0
        elif hasattr(per, "is_expression_type"):
            b.capacities.add(per >= 10)
        power += thickener_power_kw(n, per)
        thickener_ratings[name] = dict(
            count=n, lower=lower, solids_limited=solids_limited, power_floor=power_floor
        )

    strip = recovery.liquor.volume_m3_h
    # The replay declares a nominal 1 kg/L prepared strip. Physical handoffs
    # carry separate solvent and dissolved-species masses at the supplied volume.
    mass = recovery.liquor.water_mol_h * brines.WATER_MOLAR_MASS_KG + sum(
        n * brines.MOLAR_MASS[e] / 1000
        for e, n in recovery.liquor.species_mol_h.items()
    )
    if recovery.carbonation_start is not None:
        mass = strip * 1000
    liquor = strip
    for name, dose, component in (
        ("cleanup_hydroxide", fs.cleanup.naoh_mol, "NaOH"),
        ("cleanup_carbonate", fs.cleanup.na2co3_mol, "Na2CO3"),
    ):
        added = q * dose * flowsheet.MASS_KG_PER_MOL[component]
        liquor += added
        mass += 1000 * added
        mix(name, liquor, 0.5, ("8.1", "8.2", "8.3"), mass)
    if any(
        e in recovery.liquor.species_mol_h for e in cleanup_and_evaporation.HARDNESS
    ):
        sludge = duty("cleanup_wet_kg_h", q * 1000 * fs.cleanup.wet_sludge_kg)
        dry = q * 1000 * fs.cleanup.dry_sludge_kg
        separate("cleanup", liquor, dry, sludge, ("8.6", "8.4", "8.5"))
    water += q * (
        fs.cleanup.water["fresh_wash_water_kg"]
        + fs.cleanup.water["concentrator_trim_water_kg"]
    )
    mvr_feed = mvr_feed_m3_h(fs, q * 1000)
    for name, equipment in recovery.costing.equipment.items():
        if name in eq:
            raise ValueError(f"Duplicate equipment account {name}")
        eq[name] = (equipment.account, equipment.size, equipment.count)
    fill = recovery.costing.working_volumes_m3
    fill_mass = {
        name: item.mass_kg for name, item in recovery.costing.first_fill.items()
    }
    if unpriced := [
        name
        for name, item in recovery.costing.first_fill.items()
        if item.price_usd_kg is None
    ]:
        raise ValueError(f"Missing first-fill prices for {unpriced}")
    first_fill = sum(
        item.mass_kg * item.price_usd_kg
        for item in recovery.costing.first_fill.values()
    )

    dry = duty("product_kg_h", carbon.crystal_kg_h)
    wet = dry + carbon.cake_water_kg_h
    slurry_mass = 1000 * q * liquor_kg(carbon.mixer.mixed_state[0].flow_mol_comp)
    # Carbonation liquor has the screening density of 1 kg/L.
    slurry = duty("carbonation_m3_h", slurry_mass / 1000)
    mix("carbonation", slurry, 4.5, ("9.1", "9.3", "9.4"), slurry_mass)
    separate("product", slurry, dry, wet, ("9.7", "9.5", "9.6"))
    if crude_dryer:
        discharged = dry / 0.995
        account("product_bin", "3.1", discharged * 3, u.kg)
    pressure = scenario.get("carbonation_pressure_pa", 101325)
    sensible = slurry_mass * sensible_heat_mj_kg(
        value(recovery.liquor.temperature_k),
        scenario["carbonation_temperature_k"],
        pressure,
    )
    account("carbonation_heater", "4.8", sensible, u.MJ / u.hr)
    water += carbon.cake_water_kg_h / 1000
    # An equal volume of fresh wash displaces the interstitial liquor back to the mother stream.
    returned = fs.component("mother_liquor_return")
    condition_return = returned is not None and (
        not returned.fraction.fixed or value(returned.fraction) > 0
    )
    if condition_return:
        mix(
            "mother_conditioning",
            q * liquor_kg(returned.conditioning_load),
            0.1,
            ("6.1", "6.2", "6.3"),
        )

    mvr_feed = duty("mvr_liquid_m3_h", mvr_feed)
    vapor_kg_h = 1000 * q * fs.cleanup.water["concentrator_vapor_kg"]
    concentrator = scenario["concentration_equipment"]
    feed_mgd = (
        mvr_feed
        * u.convert_value(1, from_units=u.m**3 / u.hr, to_units=u.gallon / u.day)
        / 1e6
    )
    mvr = n, segment = scenario.get("mvr_configuration") or mvr_configuration(
        value(feed_mgd)
    )
    lo, hi = mvr_interval(n, segment)
    b.mvr_minimum_mgd = Param(initialize=lo, mutable=True)
    b.mvr_maximum_mgd = Param(initialize=hi, mutable=True)
    b.capacities.add((b.mvr_minimum_mgd, feed_mgd, b.mvr_maximum_mgd))
    if "mvr_vapor_rating_kg_h" in scenario:
        b.mvr_vapor_limit_kg_h = Param(
            initialize=n * scenario["mvr_vapor_rating_kg_h"], mutable=True
        )
        b.capacities.add(vapor_kg_h <= b.mvr_vapor_limit_kg_h)
    quote, reference_flow, exponent = mvr_quote(n, segment)
    b.mvr_reference_cost_musd = Param(initialize=quote, mutable=True)
    if segment:
        b.mvr_reference_flow_mgd = Param(initialize=reference_flow, mutable=True)
        b.mvr_quote_exponent = Param(initialize=exponent, mutable=True)
        quote_musd = (
            b.mvr_reference_cost_musd
            * (feed_mgd / b.mvr_reference_flow_mgd) ** b.mvr_quote_exponent
        )
    else:
        quote_musd = b.mvr_reference_cost_musd
    installed = u.convert(quote_musd * 1e6 * u.USD_2009, usd)
    power += costing.mvr_power_kw(vapor_kg_h)
    dryer = None
    dryer_rating = None
    heat = sensible
    if crude_dryer:
        vapor = wet - discharged
        dryer_rating = trains, size = scenario.get(
            "dryer_configuration"
        ) or dryer_configuration(value(vapor), value(discharged))
        vmax, dmax, fan, drive, purchase = DRYERS[size]
        if not scenario.get("dryer_discharge_only"):
            b.capacities.add(vapor <= trains * vmax)
        b.dryer_discharge_limit_kg_h = Param(initialize=trains * dmax, mutable=True)
        b.capacities.add(discharged <= b.dryer_discharge_limit_kg_h)
        dryer = dict(
            evaporation_kg_h=vapor,
            heat_mj_h=vapor * (317.5 / 136.1) * costing.WATER_LATENT_HEAT_MJ_KG,
            power_kw=trains * (fan + drive),
            installed_cost=u.convert(trains * purchase * 1.5 * 2.25 * u.USD_1994, usd),
        )
        installed += dryer["installed_cost"]
        power += dryer["power_kw"]
        heat += dryer["heat_mj_h"]

    common_rates = {
        "cleanup_NaOH": fs.cleanup.naoh_mol * flowsheet.MASS_KG_PER_MOL["NaOH"],
        "cleanup_Na2CO3": fs.cleanup.na2co3_mol * flowsheet.MASS_KG_PER_MOL["Na2CO3"],
        "sludge": fs.cleanup.wet_sludge_kg,
        "carbonation_Na2CO3": carbon.carbonate_mol
        * flowsheet.MASS_KG_PER_MOL["Na2CO3"],
    }
    if condition_return:
        common_rates["mother_conditioning_HCl31"] = returned.conditioning_load[
            "HCl31_kg"
        ]
    common = {
        name: Purchase(
            1000 * q * rate * u.kg / u.hr,
            costing.purchase_price(name, scenario["prices"]) * costing.usd_per(u.kg),
            "waste" if name == "sludge" else "chemical",
        )
        for name, rate in common_rates.items()
    }
    purchases = merge_purchases(conditioning, recovery.costing.purchases, common)
    for name, purchase in purchases.items():
        if purchase.price is None:
            raise ValueError(f"Missing purchase price for {name}")
        # Re-denominate face-value screening prices without equipment escalation.
        price = purchase.price
        if usd is not u.USD_2023 and name != "tbp_lining":
            price = price * usd / u.USD_2023
        buys[name] = (purchase.rate, price)
        (waste if purchase.classification == "waste" else chemicals).append(name)
    heat += duties.get("heat", 0)
    buys["purchased_power"] = (
        power * u.kW,
        scenario["electricity_price_usd_kwh"] * usd / u.kWh,
    )
    buys["purchased_heat"] = (
        heat * u.MJ / u.hr,
        scenario["heat_price_usd_mj"] * usd / u.MJ,
    )
    buys["purchased_water"] = (
        water * u.m**3 / u.hr,
        scenario["water_price_usd_gal"] * usd / u.gal,
    )
    return dict(
        equipment=eq,
        water_credit_usd_y=annual_hours * water_credit_usd_h(handoff),
        recovery_heat_mj_h=duties.get("heat", 0),
        carbonation_mass_kg_h=slurry_mass,
        carbonation_temperature_k=scenario["carbonation_temperature_k"],
        carbonation_pressure_pa=pressure,
        product_thickener_count=thickeners["product"],
        thickener_ratings=thickener_ratings,
        purchases=buys,
        chemicals=chemicals,
        waste=waste,
        dry_kg_h=dry,
        operating_hours=annual_hours,
        crf=scenario["crf"],
        staff_per_shift=scenario["staff_per_shift"],
        concentration_equipment=concentrator,
        capital_factor=scenario.get("capital_factor", 1.0),
        first_fill_usd=first_fill,
        installed_packages=installed,
        fill_mass_kg=fill_mass,
        fill_volume_m3=fill,
        three_effect=None,
        mvr_configuration=mvr,
        dryer_configuration=dryer_rating,
        crude_dryer=dryer,
        crude_gate_costing_basis=(
            "historical_crude_dryer" if crude_dryer else "wet_cake_separation"
        ),
        mvr_feed_m3_h=mvr_feed,
        mvr_vapor_kg_h=vapor_kg_h,
        # max(0, net water) is 1-Lipschitz, including at the trim/vapor changeover.
        mvr_vapor_bound_basis_kg_h=(
            1000
            * q
            * (
                fs.cleanup.water["combined_filtrate_water_kg"]
                - fs.cleanup.water["concentrate_water_kg"]
            )
        ),
    )


# --- Plant inventory and packaged equipment ---


# Swenson, Perry table 12-18: evaporation and discharge kg/h, fan and drive kW, 1994 FOB USD.
DRYERS = (
    (136.1, 408, 3.7, 2.2, 158000),
    (181.4, 522, 3.7, 5.6, 168466),
    (226.8, 685, 5.6, 5.6, 173066),
    (317.5, 953, 7.5, 7.5, 204400),
    (408.2, 1270, 11.2, 14.9, 241066),
    (544.3, 1633, 18.6, 18.6, 298933),
    (861.8, 2586, 22.4, 37.3, 393333),
)
# USBR table 2.9, US Mgal/day of liquid feed and installed million USD.
MVR_PACKAGES = ((0.2, 5.280), (1.0, 17.698), (5.0, 51.196))


def dryer_configuration(evaporation_kg_h, discharge_kg_h):
    """Least purchase cost for identical parallel machines satisfying both duties."""
    if min(evaporation_kg_h, discharge_kg_h) < 0:
        raise ValueError("Negative dryer throughput")
    choices = []
    for i, (vapor, solids, _, _, cost) in enumerate(DRYERS):
        count = math.ceil(max(evaporation_kg_h / vapor, discharge_kg_h / solids))
        choices.append((count * cost, count, i))
    _, trains, size = min(choices)
    return trains, size


def mvr_configuration(feed_mgd):
    if not math.isfinite(feed_mgd) or feed_mgd <= 0:
        raise ValueError("MVR sizing requires a positive liquid feed")
    trains = math.ceil(feed_mgd / MVR_PACKAGES[-1][0])
    flow = feed_mgd / trains
    if flow < MVR_PACKAGES[0][0]:
        return trains, 0
    return trains, next(
        i for i, (capacity, _) in enumerate(MVR_PACKAGES) if i and flow <= capacity
    )


def mvr_interval(trains, segment):
    """Admissible total liquid feed in US MGD for a fixed hardware selection."""
    if (
        not isinstance(trains, Integral)
        or isinstance(trains, bool)
        or trains < 1
        or not isinstance(segment, Integral)
        or isinstance(segment, bool)
        or not 0 <= segment < len(MVR_PACKAGES)
    ):
        raise ValueError("Invalid MVR train count or segment")
    return (
        trains * MVR_PACKAGES[segment - 1][0] if segment else 0,
        trains * MVR_PACKAGES[segment][0],
    )


def mvr_feed_m3_h(fs, raw_l_h):
    """Filtered solutes plus filtrate water at the cleanup density of 1 kg/L."""
    return (
        raw_l_h
        / 1000
        * (
            fs.cleanup.water["combined_filtrate_water_kg"]
            + liquor_kg(fs.cleanup.liquor)
        )
    )


def check_mvr_rating(fs, assumptions, raw_l_h, applicability):
    """Check an explicitly rated MVR at the current liquid and vapor flow."""
    if not ({"mvr_configuration", "mvr_vapor_rating_kg_h"} & assumptions.keys()):
        return
    volumetric_feed = mvr_feed_m3_h(fs, raw_l_h)
    feed_mgd = (
        value(volumetric_feed)
        * u.convert_value(1, from_units=u.m**3 / u.hr, to_units=u.gallon / u.day)
        / 1e6
    )
    trains, size = assumptions.get("mvr_configuration") or mvr_configuration(feed_mgd)
    lo, hi = mvr_interval(trains, size)
    checks = [
        DomainCheck(
            "mvr_liquid_feed",
            feed_mgd,
            lo,
            hi,
            "US Mgal/day",
            "installed MVR train rating",
        )
    ]
    if "mvr_vapor_rating_kg_h" in assumptions:
        vapor = raw_l_h * value(fs.cleanup.water["concentrator_vapor_kg"])
        checks.append(
            DomainCheck(
                "mvr_vapor",
                vapor,
                0,
                trains * assumptions["mvr_vapor_rating_kg_h"],
                "kg/h",
                "installed MVR vapor rating",
            )
        )
    if not all(check.inside for check in checks):
        raise MaterialApplicabilityError(
            replace(
                applicability,
                disposition="outside_domain",
                reasons=(*applicability.reasons, "mvr_equipment_rating"),
                checks=(*applicability.checks, *checks),
            )
        )


def mvr_quote(trains, segment):
    """USBR 2009 million USD, reference flow in MGD, and exponent."""
    lo, hi = mvr_interval(trains, segment)
    if segment == 0:
        return trains * MVR_PACKAGES[0][1], 1.0, 0.0
    a, b = MVR_PACKAGES[segment - 1][1], MVR_PACKAGES[segment][1]
    return trains * a, lo, math.log(b / a) / math.log(hi / lo)
