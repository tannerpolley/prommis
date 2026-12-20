#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Isothermal TBP circuit accounts on a pure-reagent, USD_2023 basis.

Prices, service life and compatibility are scenario inputs. These equipment
and inventory sensitivities exclude thermal duties and plant financing.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pyomo.environ as pe

from prommis.produced_water.process import costing, design
from prommis.produced_water.process.routes import (
    Equipment,
    FirstFill,
    Purchase,
    RecoveryCosting,
    UtilityDuty,
)
from prommis.produced_water.process.waters import MOLAR_MASS, WATER_MOLAR_MASS_KG

LI_KG_MOL = MOLAR_MASS["Li"] / 1000
FE_G_MOL = 55.845
KG_MOL = {
    "HCl": design.HCL_MOLAR_MASS_KG,
    "NaOH": design.MASS_KG_PER_MOL["NaOH"],
    "FeCl3": 0.16220,
    "TBP": 0.26632,
    "NaCl": (MOLAR_MASS["Na"] + MOLAR_MASS["Cl"]) / 1000,
    "LiCl": LI_KG_MOL + MOLAR_MASS["Cl"] / 1000,
    "water": WATER_MOLAR_MASS_KG,
    "Fe(OH)3": (FE_G_MOL + 3 * (MOLAR_MASS["O"] + MOLAR_MASS["H"])) / 1000,
    "Mg(OH)2": (MOLAR_MASS["Mg"] + 2 * (MOLAR_MASS["O"] + MOLAR_MASS["H"])) / 1000,
    "MgCO3": (MOLAR_MASS["Mg"] + MOLAR_MASS["C"] + 3 * MOLAR_MASS["O"]) / 1000,
}
MANDATORY = ("HCl", "NaOH", "FeCl3", "TBP", "diluent")
STOICHIOMETRIC_KG_KG_LI = {s: KG_MOL[s] / LI_KG_MOL for s in ("HCl", "NaOH")}


def fe_replacement(loaded_g_l, scrubbed_g_l, brine_li_g_l):
    """Signed Fe discrepancy (g/L) and noncreditable FeCl3 sensitivity (kg/kg Li).

    Equal organic volumes only. A concentration gap cannot authorize a purchase.
    """
    if (
        not all(
            math.isfinite(n) and n >= 0
            for n in (loaded_g_l, scrubbed_g_l, brine_li_g_l)
        )
        or not brine_li_g_l
    ):
        raise ValueError("Require nonnegative Fe and positive brine Li loadings")
    gap = loaded_g_l - scrubbed_g_l
    return gap, max(0, gap) / brine_li_g_l * KG_MOL["FeCl3"] * 1000 / FE_G_MOL


def _positive(x):
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(x)
        and x > 0
    )


@dataclass(frozen=True)
class Quote:
    """Source-year USD/kg and multiplier to USD_2023/kg."""

    usd_kg: float
    source_year: int
    escalation: float

    def price(self, name):
        if not all(
            _positive(x) for x in (self.usd_kg, self.source_year, self.escalation)
        ) or not math.isfinite(self.usd_kg * self.escalation):
            raise ValueError(f"Invalid price or escalation for {name}")
        return self.usd_kg * self.escalation


@dataclass(frozen=True)
class TBPCostBasis:
    """Explicit wetted-service assumptions for the entire train.

    The replaceable lining quote excludes the base mixer-settler and pump
    shells. Maintenance is an annual fraction of the lined replacement cost.
    """

    prices: Mapping[str, Quote]
    diluent_kg_mol: float
    material: str
    exposure_basis: Mapping[str, str]
    material_factor: float
    lining_usd_2023: float
    replacement_years: float
    annual_maintenance_fraction: float
    operating_hours_year: float

    def validate(self):
        material = " ".join(
            (self.material or "").casefold().replace("-", " ").replace("_", " ").split()
        )
        if (
            not material
            or material == "unknown"
            or "carbon steel" in material
            or "mild steel" in material
            or not all(
                (self.exposure_basis.get(service) or "").strip()
                for service in ("HCl", "FeCl3", "concentrated chloride")
            )
        ):
            raise ValueError(
                "Require compatible material and documented exposure for each service"
            )
        if not all(
            _positive(x)
            for x in (
                self.material_factor,
                self.lining_usd_2023,
                self.replacement_years,
                self.annual_maintenance_fraction,
                self.operating_hours_year,
                self.diluent_kg_mol,
            )
        ):
            raise ValueError(
                "Require positive material, lifetime, maintenance and operating inputs"
            )
        for name in MANDATORY:
            self.price(name)

    def price(self, name):
        quote = self.prices.get(name)
        if not isinstance(quote, Quote):
            raise ValueError(f"Missing price for {name}")
        return quote.price(name)


def reagent_burdens(accounts, feed_product_li_kg_h, dry_lce_kg_h):
    """Return kg/kg brine-derived product Li and kg/t actual dry LCE by purchase."""
    if not all(_positive(pe.value(v)) for v in (feed_product_li_kg_h, dry_lce_kg_h)):
        raise ValueError("Positive fresh-feed product Li and dry LCE rates required")
    return {
        name: (
            pe.value(p.rate) / pe.value(feed_product_li_kg_h),
            1000 * pe.value(p.rate) / pe.value(dry_lce_kg_h),
        )
        for name, p in accounts.purchases.items()
        if name != "tbp_lining" and p.classification == "chemical"
    }


def purchases(mol_h, basis):
    """Price pure reagent equivalents, including any separately balanced Mg base."""
    basis.validate()
    u = pe.units
    masses = KG_MOL | {"diluent": basis.diluent_kg_mol}
    bought = {}
    missing = set(MANDATORY) - mol_h.keys()
    if missing:
        raise ValueError(f"Missing explicit makeup rates for {sorted(missing)}")
    for name, amount in mol_h.items():
        if not math.isfinite(pe.value(amount)) or pe.value(amount) < 0:
            raise ValueError(f"Invalid makeup rate for {name}")
        if name in MANDATORY or pe.value(amount) > 0:
            bought[name] = Purchase(
                amount * masses[name] * u.kg / u.hr,
                basis.price(name) * costing.usd_per(u.kg),
                "waste" if name == "Fe(OH)3" else "chemical",
            )
    return bought


def recovery_accounts(train, basis, *, operating_hours=None):
    """Price the fresh boundary only. Internal solvent and wash returns cancel."""
    u = pe.units
    recipe, flows = train.recipe, train.ledgers
    org = recipe.organic_l_h / 1000
    equipment, volumes = {}, {}
    power = 0
    for name, code in (
        ("extraction", "5"),
        ("scrub", "6"),
        ("strip", "7"),
        ("regeneration", "7"),
    ):
        section = recipe.sections[name]
        h = costing.hydraulics(org / section.organic_to_aqueous, org)
        n = section.stages
        equipment[f"tbp_{name}_stage"] = Equipment(
            code + ".4", h["active_volume_m3"] * u.m**3, n
        )
        equipment[f"tbp_{name}_pump"] = Equipment(
            code + ".3", h["throughput_m3_h"] * u.m**3 / u.hr, n
        )
        volumes[name] = n * h["active_volume_m3"] * org / h["throughput_m3_h"]
        power += n * (h["mixer_power_kw"] + h["pump_power_kw"])

    # Fresh Na_R is prepared from NaCl, FeCl3, TBP and hydration water.
    def formulation(stream):
        sites = stream.get("Na_R_org", 0)
        return {
            "NaCl": sites,
            "FeCl3": sites,
            "TBP": stream.get("TBP_org", 0) + recipe.chemistry.tbp_per_site * sites,
            "water": recipe.chemistry.water_per_site * sites,
            "diluent": stream.get("diluent_org", 0),
        }

    rates = formulation(flows["makeup"])
    rates["FeCl3"] += flows["extraction_fresh"]["Fe_aq"]
    rates["LiCl"] = flows["scrub_fresh"]["Li_aq"]
    rates["NaOH"] = flows["regeneration_fresh"]["OH_aq"]
    rates["HCl"] = 0
    for name in ("scrub", "strip", "regeneration"):
        fresh = flows[name + "_fresh"]
        rates["water"] += fresh["H2O_aq"]
        rates["HCl"] += fresh["H_aq"]
        rates["FeCl3"] += fresh["Fe_aq"]
        rates["NaCl"] += fresh["Na_aq"] - fresh["OH_aq"]
    rates["Fe(OH)3"] = flows["solids"]["FeOH3_s"]
    bought = purchases(rates, basis)
    # Keep actual hydraulic nameplates separate from the service-life charge.
    bought["tbp_lining"] = Purchase(
        (1 / basis.replacement_years + basis.annual_maintenance_fraction)
        / (basis.operating_hours_year if operating_hours is None else operating_hours)
        / u.hr,
        basis.lining_usd_2023 * basis.material_factor * u.USD_2023,
    )
    masses = KG_MOL | {"diluent": basis.diluent_kg_mol}
    fill = {
        name: FirstFill(
            n * 1000 * sum(volumes.values()) * masses[name], basis.price(name)
        )
        for name, n in formulation(recipe.organic_mol_l).items()
        if n
    }
    dissolved = {
        name: flows["dissolution"][name + "_org"] * masses[name] * u.kg / u.hr
        for name in ("TBP", "diluent")
    }
    return RecoveryCosting(equipment, bought, fill, volumes, dissolved), {
        "power": UtilityDuty(power, u.kW)
    }
