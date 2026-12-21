#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Operating accounts and REE plant costing on the raw-brine flow basis."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import expm1, isclose, isfinite, log1p
from pathlib import Path

from pyomo.environ import Block, Constraint, Expression, Param
from pyomo.environ import units as pyunits
from pyomo.environ import units as u
from pyomo.environ import value
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from idaes.core import FlowsheetCostingBlockData, declare_process_block_class

from prommis.costing.ree_costing_dictionaries import register_ree_currency_units
from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process import design as flowsheet

# Prices are declared before any costing block exists, so the currency is registered on import.
register_ree_currency_units()
RAW_L_H = (
    1000 / pyunits.hr
)  # 1 m3/h raw brine; model amounts are per raw (or nominal aqueous) litre
WATER_LATENT_HEAT_MJ_KG = (
    2.2565407482377573  # IAPWS-IF97, saturated water at 101.325 kPa
)

# Issue equipment screens. Steam uses the saturated enthalpy drop.
USEFUL_HEAT_USD_MJ = 5.23 / (1.037 * 1055.05585262 * 0.80)


def mvr_power_kw(vapor_kg_h):
    """MVR electricity at 26.42 kWh per cubic metre of condensate."""
    return vapor_kg_h * 26.42 / 1000


GRAVITY_M_S2 = 9.80665


def mixer_settler():
    """Contactor register row: 6 min mixing time, 2.443 m3/h per m2 settler loading."""
    return flowsheet._row(
        "reference/tea/contactor_technology_register.csv",
        "technology_id",
        "mixer_settler",
    )


def mixing_time_h():
    return float(mixer_settler()["mixing_time_min"]) / 60


@declare_process_block_class("OperatingCosting")
class OperatingCostingData(FlowsheetCostingBlockData):
    def build_global_params(self):
        plant = self.parent_block().component("plant_costing")
        self.base_currency = (
            plant.base_currency if plant is not None else pyunits.USD_2023
        )
        self.base_period = pyunits.hr

    def build_process_costs(self):
        self.operating_cost = Expression(expr=sum(self.aggregate_flow_costs.values()))

    def initialize_build(self):
        pass


def usd_per(unit):
    return pyunits.USD_2023 / unit


CARBONATE_KG_MOL = 0.07389  # Li₂CO₃ product mass basis of the retained plant accounts


def entrainment_l_per_l(case):
    """Shared mechanical loss: litres of organic per litre of every aqueous stream leaving
    the circuit, from the sourced mass loss and the copper-plant organic density."""
    row = flowsheet._row("reference/tea/solvent_entrainment.csv", "case", case)
    return (
        float(row["organic_mg_per_l_aqueous"])
        / float(row["organic_density_kg_l"])
        / 1e6
    )


def attach(fs, flows, li_kg_h, active=None):
    """`flows` maps flow type to (flow per hour at 1 m3/h raw brine, price); `li_kg_h` is the scope's Li basis;
    `active` maps each active-set component (decision 1) to its unpriced loss per hour, kept outside the cost.

    A later scope replaces an earlier block, so each account is costed exactly once.
    """
    if hasattr(fs, "costing"):
        fs.del_component(fs.costing)
    fs.costing = OperatingCosting()  # noqa: F821 (declared by the decorator above)
    for name, (flow, price) in flows.items():
        fs.costing.register_flow_type(name, price)
        fs.costing.cost_flow(flow, name)
    fs.costing.cost_process()
    fs.costing.li_kg_h = Expression(expr=li_kg_h)
    fs.costing.usd_kg_li = Expression(
        expr=fs.costing.operating_cost / fs.costing.li_kg_h
    )
    if active is not None:
        fs.costing.active_loss = Expression(tuple(active), rule=lambda b, k: active[k])
        fs.costing.active_loss_kg_h = Expression(expr=sum(active.values()))
    fs.costing.initialize()
    return fs.costing


def hydraulics(aqueous_m3_h, organic_m3_h, *, aqueous_kg_h=None):
    """Mixer-settler screening sizing of legacy `contactor_design.add_hydraulic_design`, from the existing registers.

    Accepts numbers or Pyomo expressions; results are m3, m2 and kW for one contact.
    """
    a = load_screening_cost_assumptions()
    row = mixer_settler()
    total = aqueous_m3_h + organic_m3_h
    holdup = total * mixing_time_h()
    area = total / float(row["settler_capacity_m3_h_m2"])
    if aqueous_kg_h is None:
        aqueous_kg_h = 1000 * aqueous_m3_h
    mass_kg_h = aqueous_kg_h + 1000 * a.formulated_organic_density * organic_m3_h
    return {
        "mixing_holdup_m3": holdup,
        "settler_area_m2": area,
        "active_volume_m3": holdup + area * a.settler_depth,
        "mixer_power_kw": holdup * a.mixer_power_density,
        "pump_power_kw": mass_kg_h
        / 3600
        * GRAVITY_M_S2
        * a.pump_head
        / a.pump_efficiency
        / 1000,
        "throughput_m3_h": total,
    }


# Lithium A3-A4: PrOMMiS REECosting (UKy Fire Clay accounts, IDAES QGESS) as a screening transfer from
# rare-earth correlations. CEPCI 2023 keeps the face-value source-period prices unescalated; equipment
# reference costs are CEPCI-converted from $2016. Each A1 account enters QGESS once as a priced resource.
def _initialize_plant_om(plant):
    """Initialize the PrOMMiS flowsheet accounts in dependency order."""
    for name in (
        "annual_operating_labor_cost",
        "annual_technical_labor_cost",
        "annual_labor_cost",
        "admin_and_support_labor_cost",
        "property_taxes_and_insurance_cost",
        "total_sales_revenue",
        "custom_fixed_costs",
        "maintenance_and_material_cost",
        "quality_assurance_and_control_cost",
        "sales_patenting_and_research_cost",
        "total_fixed_OM_cost",
    ):
        equation = (
            "sum_custom_fixed_costs" if name == "custom_fixed_costs" else name + "_eq"
        )
        calculate_variable_from_constraint(
            getattr(plant, name), getattr(plant, equation)
        )
    for index, cost in plant.variable_operating_costs.items():
        calculate_variable_from_constraint(cost, plant.variable_cost_eq[index])
    for t, cost in plant.total_variable_OM_cost.items():
        calculate_variable_from_constraint(
            plant.plant_overhead_cost[t], plant.plant_overhead_cost_eq[t]
        )
        calculate_variable_from_constraint(cost, plant.total_variable_cost_eq[t])


def configure_costing(plant, basis, staff):
    """Set calendar utilization, fixed charge and continuously staffed positions."""
    plant.fixed_charge_factor.set_value(basis["crf"])
    plant.tasc_toc_factor.set_value(1)
    plant.capacity_factor.set_value(basis["capacity_factor"])
    for role in plant.operators_per_shift:
        plant.operators_per_shift[role].set_value(staff.get(role, 0))


def complete_costing(plant, basis):
    """Scale installed equipment before maintenance, excluding initial inventory."""
    plant.maintenance_and_material_cost_eq.set_value(
        plant.maintenance_and_material_cost == 0.0275 * plant.total_TPC / u.year
    )
    if basis["capital_factor"] != 1:
        from pyomo.core.expr.visitor import replace_expressions

        rhs = replace_expressions(
            plant.total_TPC_eq.body, {id(plant.total_TPC): 0.0 * plant.CEPCI_units}
        )
        plant.total_TPC_eq.set_value(plant.total_TPC == -basis["capital_factor"] * rhs)
    annual = plant.base_currency / u.year
    plant.annual_cost_usd_y = Expression(
        expr=u.convert(
            plant.annualized_cost / u.year
            + plant.total_fixed_OM_cost
            + plant.capacity_factor * plant.total_variable_OM_cost[0],
            annual,
        )
        / annual
    )


def add_plant_costing(model, capacity_m3_h, levelized):
    """Attach REE capital and operating cost accounts at the raw brine nameplate rate."""
    from idaes.core import UnitModelBlock

    from prommis.costing.ree_costing import (
        REECosting,
        REECostingData,
        REEUnitModelCostingBlock,
    )

    fs, q = model.fs, capacity_m3_h
    basis = model.economic_basis
    year = str(basis["reporting_year"])
    fs.plant_costing = REECosting(
        CEPCI_year=year, has_fixed_OM=True, has_variable_OM=True
    )
    plant = fs.plant_costing
    plant.raw_water_m3_h = Param(initialize=q)
    kg_h = pyunits.kg / pyunits.hr
    configure_costing(plant, basis, levelized["staff_per_shift"])
    equipment = levelized["equipment"]
    purchases = levelized["purchases"]
    chemicals, waste = levelized["chemicals"], levelized["waste"]
    extra = dict(
        annual_revenue=0 * plant.base_currency / pyunits.year,
        additional_chemicals_cost=levelized["first_fill_usd"] * plant.base_currency,
    )
    for name, (account, size, count) in equipment.items():
        unit = UnitModelBlock()
        fs.add_component("plant_" + name, unit)
        unit.size = Expression(expr=size)
        unit.costing = REEUnitModelCostingBlock(
            flowsheet_costing_block=plant,
            costing_method=REECostingData.get_equipment_costing,
            costing_method_arguments={
                "cost_accounts": [account],
                "scaled_param": unit.size,
                "n_equip": count,
                "scale_down_parallel_equip": False,
                "CEPCI_year": year,
            },
        )
        calculate_variable_from_constraint(
            unit.costing.bare_erected_cost[account],
            unit.costing.bare_erected_cost_eq[account],
        )
    fs.plant_rates = Block()
    for name, (rate, price) in purchases.items():
        fs.plant_rates.add_component(
            name, Expression(fs.time, rule=lambda b, t, rate=rate: rate)
        )
    fs.plant_production = Expression(
        expr=pyunits.convert(levelized["dry_kg_h"] * kg_h, pyunits.kg / pyunits.year)
    )
    plant.build_REE_process_costs(
        preserve_resource_prices=True,
        production_rate=fs.plant_production,
        resources={f: getattr(fs.plant_rates, f) for f in purchases},
        resource_prices={f: price for f, (_, price) in purchases.items()},
        chemicals=chemicals,
        waste=waste,
        **extra,
    )
    plant.other_plant_costs.unfix()
    plant.installed_packages = Constraint(
        expr=plant.other_plant_costs
        == pyunits.convert(levelized["installed_packages"], plant.CEPCI_units)
    )
    calculate_variable_from_constraint(
        plant.other_plant_costs, plant.installed_packages
    )
    complete_costing(plant, basis)
    calculate_variable_from_constraint(plant.total_BEC, plant.total_BEC_eq)
    calculate_variable_from_constraint(plant.total_TPC, plant.total_TPC_eq)
    _initialize_plant_om(plant)
    return plant


# --- Screening cost assumptions ---


ASSUMPTIONS_RELATIVE_PATH = Path("reference/tea/screening_cost_assumptions.csv")


@dataclass(frozen=True)
class ScreeningCostAssumptions:
    annual_operating_hours: float
    hcl_31pct_solution_price: float
    naoh_price: float
    formulated_organic_price: float
    formulated_organic_density: float
    extraction_stage_operation_auxiliary: float
    electricity_price: float
    scrub_strip_regeneration_auxiliary: float
    waste_handling_allowance: float
    settler_depth: float
    mixer_power_density: float
    pump_head: float
    pump_efficiency: float
    acid_recovery_fraction: float
    organic_entrainment_loss_fraction: float
    organic_degradation_loss_fraction: float
    organic_purge_fraction: float
    fixed_opex_fraction: float
    capital_contingency_fraction: float
    capital_recovery_factor: float

    def __post_init__(self) -> None:
        if any(not isfinite(getattr(self, name)) for name in self.__dataclass_fields__):
            raise ValueError("screening-cost assumptions must be finite")
        positive = (
            "annual_operating_hours",
            "formulated_organic_density",
            "settler_depth",
            "mixer_power_density",
            "pump_head",
            "capital_recovery_factor",
        )
        nonnegative = (
            "hcl_31pct_solution_price",
            "naoh_price",
            "formulated_organic_price",
            "extraction_stage_operation_auxiliary",
            "electricity_price",
            "scrub_strip_regeneration_auxiliary",
            "waste_handling_allowance",
        )
        fractions = (
            "acid_recovery_fraction",
            "organic_entrainment_loss_fraction",
            "organic_degradation_loss_fraction",
            "organic_purge_fraction",
            "fixed_opex_fraction",
            "capital_contingency_fraction",
        )
        if any(getattr(self, name) <= 0.0 for name in positive):
            raise ValueError("positive screening-cost assumptions must exceed zero")
        if any(getattr(self, name) < 0.0 for name in nonnegative):
            raise ValueError("screening-cost prices and allowances must be nonnegative")
        if any(not 0.0 <= getattr(self, name) <= 1.0 for name in fractions):
            raise ValueError("screening-cost fractions must be between zero and one")
        if self.annual_operating_hours > 8784.0:
            raise ValueError("annual operating hours cannot exceed a leap year")
        if not 0.0 < self.pump_efficiency <= 1.0:
            raise ValueError("pump efficiency must be between zero and one")
        if self.capital_recovery_factor > 1.0:
            raise ValueError("capital recovery factor must not exceed one")


def load_screening_cost_assumptions(
    root: Path | None = None,
    *,
    basis: str = "base",
) -> ScreeningCostAssumptions:
    """Load a named low/base/high HBTA/TOPO assumption row."""

    if basis not in {"base", "low", "high"}:
        raise ValueError("cost assumption basis must be base, low, or high")
    root = REPO_ROOT if root is None else Path(root)
    with (root / ASSUMPTIONS_RELATIVE_PATH).open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        raw_bounds = tuple(row[name] for name in ("low", "base", "high"))
        if not any(raw_bounds):
            continue
        if not all(raw_bounds):
            raise ValueError(
                "screening-cost bounds must provide low, base, and high together"
            )
        bounds = tuple(float(number) for number in raw_bounds)
        if (
            not all(isfinite(number) for number in bounds)
            or not bounds[0] <= bounds[1] <= bounds[2]
        ):
            raise ValueError(
                "screening-cost bounds must be finite and ordered low <= base <= high"
            )
    values = {row["parameter"]: float(row[basis]) for row in rows if row[basis]}
    return ScreeningCostAssumptions(**values)


# --- Levelized REECosting attachment ---


TOPO_CATALOG = 738.0
SOURCED = (
    0.150,
    0.03748,
    0.0,
    False,
)  # Soda ash and wet-sludge price case of the five-water study.
with (REPO_ROOT / "mars_hill/ligand_prices/revision_prices.csv").open(
    encoding="utf-8"
) as stream:
    PRICES = {
        row["component"]: float(row["nominal"])
        for row in csv.DictReader(stream)
        if row["nominal"]
    }
PRICES["TOPO"] = 0.0  # Unquoted ceiling before the plant scenario is applied.


def purchase_price(name, prices=None, *, defaults=None, octanol_masses=None):
    """Prefer specific then canonical overrides before consulting source defaults."""
    prices = {} if prices is None else prices
    defaults = PRICES if defaults is None else defaults
    component = {
        "HCl regeneration": "HCl",
        "NaOH regeneration": "NaOH",
        "diluent": "n_dodecane",
        "softening_sludge": "sludge",
        "Resin replacement": "Resin",
        "GAC replacement": "GAC",
        "Resin first fill": "Resin",
        "GAC first fill": "GAC",
    }.get(name)
    for suffix in ("HCl31", "HCl", "NaOH", "Na2CO3"):
        if name.endswith(suffix):
            component = suffix.removesuffix("31")
            break
    for layer in (prices, defaults):
        if name in layer:
            return layer[name]
        if component is not None and component in layer:
            return layer[component]
    if name.startswith("octanol_"):
        a, b = (
            purchase_price(k, prices, defaults=defaults)
            for k in ("1_octanol", "2_octanol")
        )
        if a == b:
            return a
        if octanol_masses is not None:
            x, y = octanol_masses
            return (a * x + b * y) / (x + y) if x + y else 0.0
    raise ValueError(f"Missing purchase price for {name}")


with (REPO_ROOT / "reference/tea/levelized_cost_inputs.csv").open() as stream:
    INPUTS = {r["quantity"]: float(r["value"]) for r in csv.DictReader(stream)}
TOPO_USD_KG = {
    "advertised": INPUTS["topo_advertised"],
    "free": 0.0,
    "catalog": TOPO_CATALOG,
}
YEAR_HOURS = value(u.convert(1 * u.year, u.hr))
INDUSTRIAL_ELECTRICITY_USD_KWH = INPUTS["electricity_price_usd_kwh"]


def economic_basis(objective_inputs=None):
    """Resolve constant-dollar screening inputs. Purchases are face-value USD
    of the reporting year. Only dated equipment quotes use CEPCI escalation.
    """
    obj = objective_inputs or {}
    basis = (
        INPUTS
        | dict(
            capacity_m3_h=INPUTS["capacity"],
            heat_price_usd_mj=USEFUL_HEAT_USD_MJ,
            capital_factor=1.0,
            energy_factor=1.0,
            unit_prices={},
            topo="advertised",
        )
        | obj
    )
    year = basis["reporting_year"]
    if not isfinite(year) or int(year) != year or not hasattr(u, f"USD_{int(year)}"):
        raise ValueError(f"Unsupported reporting year {year}")
    basis["reporting_year"] = int(year)
    for key in ("capacity_m3_h", "operating_hours", "operating_life"):
        if not isfinite(basis[key]) or basis[key] <= 0:
            raise ValueError(f"Invalid {key}")
    for key in (
        "discount_rate",
        "operators",
        "supervisors",
        "engineers",
        "engineer_paid_hours",
        "finishing_operators",
        "capital_factor",
        "energy_factor",
        "electricity_price_usd_kwh",
        "heat_price_usd_mj",
        "water_price_usd_gal",
        "cooling_price_usd_gj",
        "di_polishing_usd_m3",
    ):
        if not isfinite(basis[key]) or basis[key] < 0:
            raise ValueError(f"Invalid {key}")
    for name, price in basis["unit_prices"].items():
        if not isfinite(value(price)) or value(price) < 0:
            raise ValueError(f"Invalid purchase price for {name}")
    factor = basis["operating_hours"] / YEAR_HOURS
    if factor > 1 or not isclose(obj.get("capacity_factor", factor), factor):
        raise ValueError("Invalid operating_hours or inconsistent capacity_factor")
    rate, life = basis["discount_rate"], basis["operating_life"]
    basis["capacity_factor"] = factor
    basis["crf"] = rate / -expm1(-life * log1p(rate)) if rate else 1 / life
    basis["staff_per_shift"] = dict(
        operator=basis["operators"],
        supervisor=basis["supervisors"],
        engineer=basis["engineers"] * basis["engineer_paid_hours"] / YEAR_HOURS,
    )
    for key in ("electricity_price_usd_kwh", "heat_price_usd_mj"):
        basis[key] *= basis["energy_factor"]
    return basis


_DEFAULTS = economic_basis()
CRF = _DEFAULTS["crf"]
STAFF_PER_SHIFT = _DEFAULTS["staff_per_shift"]


def attach_levelized(model, obj, *, crude_dryer):
    from prommis.produced_water.process import plant_duties

    soda, sludge, *_ = SOURCED
    scenario = dict(obj)
    scenario["prices"] = (
        PRICES
        | {
            "TOPO": TOPO_USD_KG[scenario["topo"]],
            "Na2CO3": soda,
            "sludge": sludge,
        }
        | scenario["unit_prices"]
    )
    frozen = obj.get("frozen_plant")
    if frozen:
        for key in ("mvr_configuration", "dryer_configuration"):
            scenario[key] = frozen[key]
    inputs = plant_duties.build(
        model,
        scenario,
        crude_dryer=crude_dryer,
        handoff=getattr(model, "feed_handoff", None),
    )
    if frozen:
        # Keep actual duties live for the overload report, and cost the charged
        # hardware. A limiting duty must not suppress a closed chemistry result.
        model.fs.plant_sizing.capacities.deactivate()
        inputs["required_equipment"] = inputs["equipment"]
        inputs["frozen_plant"] = frozen
        if set(inputs["equipment"]) != set(frozen["equipment"]):
            raise ValueError("Equipment boundary changed at fixed controls")
        inputs["equipment"] = {
            k: (
                code,
                frozen["equipment"][k]["size"] * u.get_units(size),
                frozen["equipment"][k]["count"],
            )
            for k, (code, size, _) in inputs["required_equipment"].items()
        }
        inputs["first_fill_usd"] = frozen["first_fill_usd"]
        inputs["fill_mass_kg"] = frozen["first_fill_kg"]
        inputs["fill_volume_m3"] = frozen["first_fill_volume_m3"]
        inputs["installed_packages"] = frozen["installed_packages_usd"] * u.USD_2023

    model.plant_inputs = inputs
    add_plant_costing(model, obj["capacity_m3_h"], levelized=inputs)
