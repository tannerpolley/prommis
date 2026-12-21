#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Steady-state incremental finishing screen. Rates are per operating hour."""

import pyomo.environ as pe
from pyomo.environ import log
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from idaes.core import UnitModelBlock
from idaes.models.unit_models.heat_exchanger import HeatExchangerData

from prommis.costing.ree_costing import (
    REECosting,
    REECostingData,
    REEUnitModelCostingBlock,
)
from prommis.produced_water.process.costing import INPUTS
from prommis.produced_water.process.costing import WATER_LATENT_HEAT_MJ_KG as LATENT
from prommis.produced_water.process.costing import (
    complete_costing,
    configure_costing,
    purchase_price,
)

# Default for callers that convert tutorial throughputs outside a model.
HOURS = INPUTS["operating_hours"]


def costing(
    fs,
    feed,
    dry,
    liquid,
    purge,
    gross_co2,
    makeup_co2,
    recycle_co2,
    hot_return,
    vapor_water,
    tc,
    th,
    pc,
    ph,
    retained_cake_water_kg_h=0.0,
    *,
    basis,
    effluent_bleed,
):
    """Size finishing equipment and register incremental operating charges."""
    year = str(basis["reporting_year"])
    fs.finishing_costing = REECosting(
        CEPCI_year=year, has_fixed_OM=True, has_variable_OM=True
    )
    plant = fs.finishing_costing
    u = pe.units
    usd = plant.base_currency
    hours, crf = basis["operating_hours"], basis["crf"]
    prices = basis["unit_prices"]
    configure_costing(plant, basis, {"operator": basis["finishing_operators"]})
    steam = 1000 * LATENT * basis["heat_price_usd_mj"]
    hx = fs.economizer
    exchanger = isinstance(hx, HeatExchangerData)
    if exchanger:
        # The IDAES HeatExchanger solves both liquor enthalpy balances on the
        # flashes' one-batch-per-second basis.
        batches = 1000 * fs.bicarbonation.circulation
        hx.hot_out_C = pe.Expression(
            expr=hx.hot_side.properties_out[0].temperature / u.K - 273.15
        )
        hx.recovered_MJ_h = pe.Expression(
            expr=batches * u.convert(hx.heat_duty[0] * u.s, to_units=u.MJ) / u.MJ
        )
        hx.trim_MJ_h = pe.Expression(expr=hot_return * 4.18 * (hx.hot_out_C - tc))
    else:
        hx.hot_out_C = pe.Expression(expr=hx.temperature_hot_out[0] / u.K - 273.15)
        mj_h = u.MJ / u.hr
        hx.recovered_MJ_h = pe.Expression(expr=u.convert(hx.heat_duty[0], mj_h) / mj_h)
        hx.trim_MJ_h = pe.Expression(expr=u.convert(hx.trim_duty[0], mj_h) / mj_h)
    recovered = hx.recovered_MJ_h
    compressor_kw = (
        (recycle_co2 + makeup_co2) / 44.01 * 8.314 * 298 * log(pc / ph) / (0.70 * 3600)
    )
    wash = fs.hot_wash.wash_water_kg_h[0] / (u.kg / u.hr) / 1000
    wet_cake_water = fs.product_handling.costing_water_kg_h
    sensible = liquid * 1000 * 0.00418 * (th - tc)
    decomposition = gross_co2 / 44.01 * 50  # MJ/kmol CO2 released
    stripper = sensible - recovered + decomposition
    plant.dryer_duty_MJ_h = pe.Expression(
        expr=wet_cake_water * (317.5 / 136.1) * LATENT
    )
    dryer = plant.dryer_duty_MJ_h
    wash_heat = wash * 1000 * 0.00418 * (70 - 25)
    # Reflux condensed overhead; dryer evaporation is made up with DI water.
    hot_vapor = vapor_water
    overhead_heat = hot_vapor * LATENT
    stripper += overhead_heat
    # With 25 C utilities, mechanically chill the remaining recycle trim
    # and ambient makeup. A 3 K cooling-water approach and COP 3 are assumed.
    trim = hx.trim_MJ_h

    def positive(x):
        return (x + (x * x + 1e-8) ** 0.5) / 2

    chilled = trim - positive(trim - hot_return * 4.18 * positive(28 - tc))
    chilled += purge * 4.18 * positive(25 - tc)
    ix = fs.ix_polishing
    ix.bed_m3 = pe.Expression(expr=liquid / 10)
    ix.carbon_m3 = pe.Expression(expr=liquid / 12)
    ix.regeneration_m3_h = pe.Expression(expr=ix.bed_m3 / 72)
    bed, carbon, regen_m3_h = ix.bed_m3, ix.carbon_m3, ix.regeneration_m3_h
    di = (
        wash
        + purge
        + (wet_cake_water - retained_cake_water_kg_h) / 1000
        + 5 * regen_m3_h
    )
    # Small pressure drop pumps, three transfers, 2 bar each.
    pumps = liquid * 3 * 2e5 / (3600 * 0.70 * 1000)
    equipment = []

    def unit(step, name, duty, units, ref, cost, exponent=0.6, account="", count=1):
        parent = (
            fs.hot_wash,
            fs.bicarbonation,
            fs.ix_polishing,
            fs.decarbonation,
            fs.product_handling,
        )[step - 1]
        if name == "Feed-effluent exchanger":
            parent = fs.economizer
        item = UnitModelBlock()
        parent.add_component(name.lower().replace(" ", "_").replace("-", "_"), item)
        if account:
            unit_basis = {
                "gal": u.gal,
                "hp": u.hp,
                "MBTU/hr": u.MBTU / u.hr,
                "ton/hr": u.ton / u.hr,
                "gal/min": u.gal / u.min,
            }[units]
            item.size = pe.Expression(expr=duty * unit_basis)
            item.costing = REEUnitModelCostingBlock(
                flowsheet_costing_block=plant,
                costing_method=REECostingData.get_equipment_costing,
                costing_method_arguments=dict(
                    cost_accounts=[account],
                    scaled_param=item.size,
                    n_equip=count,
                    scale_down_parallel_equip=False,
                    CEPCI_year=year,
                ),
            )
            bec = item.costing.bare_erected_cost[account]
            calculate_variable_from_constraint(
                bec, item.costing.bare_erected_cost_eq[account]
            )
            installed = u.convert(bec * plant.Lang_factor, usd)
        else:
            item.installed_package = pe.Expression(
                expr=count * cost * (duty / ref) ** exponent * u.USD_2023
            )
            installed = u.convert(item.installed_package, usd)
        equipment.append((step, installed, bool(account)))

    unit(
        1,
        "Repulp vessel",
        (wash + feed / 2100) * 0.5 / 0.8 * 264.172,
        "gal",
        0,
        0,
        account="4.1",
    )
    unit(1, "Agitator", (wash + feed / 2100) * 0.5 / 0.7457, "hp", 0, 0, account="5.2")
    unit(1, "Hot wash heater", wash_heat / 1055.056, "MBTU/hr", 0, 0, account="4.8")
    unit(1, "Wash belt filter", feed / 907.185, "ton/hr", 0, 0, account="4.7")
    unit(1, "DI polishing skid", di, "m3/h", 10, 120000)
    unit(2, "Stainless agitated pressure vessel", liquid * 1 / 0.8, "m3", 50, 1300000)
    unit(2, "Recycle gas compressor", compressor_kw, "kW", 75, 360000)
    unit(2, "Clarifying filter", liquid / 4, "m2", 12, 160000)
    unit(2, "Transfer pump", liquid * 4.40287, "gal/min", 0, 0, account="6.3", count=3)
    unit(3, "IX column and regeneration skid", bed, "m3 resin", 5, 210000, count=2)
    unit(3, "Carbon guard", carbon, "m3 carbon", 4, 120000)
    unit(4, "Agitated crystallizer", liquid * 1.5 / 0.8, "m3", 80, 1400000)
    unit(4, "Crystallizer steam heater", stripper / 3600, "MW", 3, 450000)
    unit(4, "CO2 reflux condenser", overhead_heat / 3600, "MW", 1, 215000)
    # Countercurrent, 1 kW/(m2 K), with the Chen approximation of the LMTD.
    if exchanger:
        hx.chen_lmtd_K = pe.Expression(expr=hx.delta_temperature[0] / u.K)
        area = batches / 3600 * hx.area / u.m**2
    else:
        # Both terminal differences use the economizer's own inlet states.
        dt1 = (
            hx.temperature_hot_in[0] - hx.temperature_cold_in[0]
        ) / u.K - recovered / (liquid * 4.18)
        dt2 = hx.approach_temperature[0] / u.K
        hx.chen_lmtd_K = pe.Expression(expr=(dt1 * dt2 * (dt1 + dt2) / 2) ** (1 / 3))
        area = recovered / (3.6 * hx.chen_lmtd_K)
    unit(4, "Feed-effluent exchanger", area, "m2", 100, 185000)
    unit(4, "Recycle trim cooler", trim / 3600, "MW", 3, 280000)
    unit(4, "Packaged chiller", chilled / 3600 + 1e-9, "MW cooling", 1, 350000)
    unit(4, "Purge collection", purge * 4, "m3", 25, 80000)
    unit(5, "Product centrifuge", dry / 1000, "t/h dry", 2, 480000)
    unit(5, "Indirect dryer", wet_cake_water, "kg/h evaporated", 300, 640000)
    unit(5, "Air classifier mill", dry / 1000, "t/h dry", 2, 680000)
    unit(5, "Magnetic separator", dry / 1000, "t/h dry", 2, 85000)
    unit(5, "Bagging line", dry / 1000, "t/h dry", 2, 220000)

    output = dry * hours / 1000
    costs = {}
    for step in range(1, 6):
        costs[f"Capital step {step}"] = (
            crf
            * basis["capital_factor"]
            * sum(price / usd for stage, price, _ in equipment if stage == step)
            / output
        )
    media = {"Resin": 8500, "GAC": 2.50}
    resin_fill = 2 * bed * purchase_price("Resin first fill", prices, defaults=media)
    carbon_fill = (
        carbon * 500 * purchase_price("GAC first fill", prices, defaults=media)
    )
    costs["Media first fill"] = crf * (resin_fill + carbon_fill) / output
    utilities = {
        "Chilling": chilled / (3.6 * 3),
        "Compression": compressor_kw,
        "Transfer pumps": pumps,
        "Milling": 70 * dry / 1000,
        "Dryer fans": 12 * dry / 1000,
        "Agitation and auxiliaries": liquid * 0.6 + feed / 1000 * 5,
    }
    # Each entry carries an hourly physical demand and a price per physical unit.
    rates = {
        name: (kw * u.kWh / u.hr, basis["electricity_price_usd_kwh"] * usd / u.kWh)
        for name, kw in utilities.items()
    }
    for name, heat in [
        ("Wash steam", wash_heat),
        ("Stripper steam", stripper),
        ("Dryer steam", dryer),
    ]:
        rates[name] = (
            heat / (1000 * LATENT) * u.tonne / u.hr,
            steam * usd / u.tonne,
        )
    rates["Water and DI polishing"] = (
        di * u.m**3 / u.hr,
        (basis["water_price_usd_gal"] * 264.172 + basis["di_polishing_usd_m3"])
        * usd
        / u.m**3,
    )
    cooling = overhead_heat + trim
    rates["Cooling water service"] = (
        cooling / 1000 * u.GJ / u.hr,
        basis["cooling_price_usd_gj"] * usd / u.GJ,
    )
    purchases = {
        "CO2 makeup": (makeup_co2, u.kg, 0.14),
        "Resin replacement": (
            2 * bed / (4 * hours),
            u.m**3,
            purchase_price("Resin replacement", prices, defaults=media),
        ),
        "GAC replacement": (
            carbon * 500 / hours,
            u.kg,
            purchase_price("GAC replacement", prices, defaults=media),
        ),
        "HCl regeneration": (
            regen_m3_h * 60 / 0.31,
            u.kg,
            purchase_price("HCl regeneration", prices),
        ),
        "NaOH regeneration": (
            regen_m3_h * 40,
            u.kg,
            purchase_price("NaOH regeneration", prices),
        ),
        "Aqueous effluent": (effluent_bleed + wash + 5 * regen_m3_h, u.m**3, 2),
        "Filter media and bags": (dry / 1000, u.tonne, 12),
    }
    for name, (demand, unit_basis, price) in purchases.items():
        rates[name] = (
            demand * unit_basis / u.hr,
            prices.get(name, price) * usd / unit_basis,
        )
    plant.purchases = rates
    resources = {}
    for name, (flow, _) in rates.items():
        resources[name] = pe.Expression(fs.time, rule=lambda b, t, flow=flow: flow)
        plant.add_component(name, resources[name])
    plant.build_REE_process_costs(
        preserve_resource_prices=True,
        resources=resources,
        resource_prices={k: v[1] for k, v in rates.items()},
        chemicals=list(purchases),
        waste=[],
        annual_revenue=0 * usd / u.year,
        production_rate=dry * u.kg / u.hr,
        additional_chemicals_cost=(resin_fill + carbon_fill) * usd,
    )
    plant.other_plant_costs.unfix()
    plant.packages_eq = pe.Constraint(
        expr=plant.other_plant_costs
        == u.convert(
            sum(price for _, price, uky in equipment if not uky), plant.CEPCI_units
        )
    )
    complete_costing(plant, basis)
    annual = usd / u.year

    def per_output(amount):
        return u.convert(amount, annual) / annual / output

    for name in rates:
        costs[name] = per_output(
            plant.variable_operating_costs[0, name] * plant.capacity_factor
        )
    costs["Chemical and waste overhead"] = 0.2 * sum(costs[name] for name in purchases)
    costs["Operating labor"] = per_output(plant.annual_labor_cost)
    costs["QA and administration"] = per_output(
        plant.quality_assurance_and_control_cost + plant.admin_and_support_labor_cost
    )
    costs["Maintenance"] = per_output(plant.maintenance_and_material_cost)
    costs["Property tax and insurance"] = per_output(
        plant.property_taxes_and_insurance_cost
    )
    costs["Fixed overhead"] = per_output(
        0.2 * plant.capacity_factor * plant.total_fixed_OM_cost
    )
    plant.return_cooling_usd_y = pe.Expression(expr=0)
    plant.finished_t_y = pe.Expression(expr=output)
    plant.train_usd_t = pe.Expression(
        expr=(plant.annual_cost_usd_y + plant.return_cooling_usd_y) / plant.finished_t_y
    )
    return (
        costs,
        u.convert(plant.total_TPC, usd) / usd,
        (stripper + dryer + wash_heat) / (1000 * LATENT),
    )
