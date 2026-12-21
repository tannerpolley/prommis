#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Detached process, product and economic records for one site and recovery route."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from numbers import Real
from types import MappingProxyType

from pyomo.core.base.units_container import InconsistentUnitsError
from pyomo.environ import units as u
from pyomo.environ import value
from pyomo.repn import generate_standard_repn

from prommis.produced_water.process import costing, waters
from prommis.produced_water.process.feeds import D2_ROUTE_NAME, SPECIES_LABELS
from prommis.produced_water.process.preconcentration_screening import MASS_G_MOL
from prommis.produced_water.process.routes import (
    DomainCheck,
    RouteApplicability,
    RouteProjection,
    SideStream,
)


def _number(x):
    """An uninitialized variable is a missing result."""
    n = value(x, exception=False)
    return float(n) if isinstance(n, Real) and math.isfinite(n) else None


def _freeze(x):
    """Detach nested metadata, preserving the public assay and screening records."""
    if x is None or isinstance(x, (str, int, float)):
        return x
    if isinstance(x, Mapping):
        return MappingProxyType({_freeze(k): _freeze(v) for k, v in x.items()})
    if isinstance(x, (set, frozenset)):
        x = sorted(x, key=str)
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if is_dataclass(x):
        data = {f.name: _freeze(getattr(x, f.name)) for f in fields(x)}
        if isinstance(
            x,
            (
                RouteApplicability,
                RouteProjection,
                DomainCheck,
                waters.BrineFeed,
                waters.SampleSource,
                waters.ChargeClosure,
            ),
        ):
            return replace(x, **data)
        return MappingProxyType(data)
    if isinstance(x, Real) or hasattr(x, "is_numeric_type"):
        return _number(x)
    return str(x)


CARBONATE = "dry Li2CO3"
SOLIDS = "dry solids"


@dataclass(frozen=True)
class GradeSpecification:
    """Upper impurity limits in mg/kg and minimum carbonate mass fraction."""

    limits: Mapping[str, float | None]
    min_purity: float | None
    denominator: str = CARBONATE

    def __post_init__(self):
        if self.denominator not in (CARBONATE, SOLIDS):
            raise ValueError("Unknown grade denominator")
        object.__setattr__(
            self,
            "limits",
            MappingProxyType({k: _number(n) for k, n in self.limits.items()}),
        )
        object.__setattr__(self, "min_purity", _number(self.min_purity))


@dataclass(frozen=True)
class Product:
    lce_kg_h: float | None
    dry_solids_kg_h: float | None
    impurity_kg_h: Mapping
    purity_pct: float | None
    mg_kg_lce: Mapping
    mg_kg_solids: Mapping
    specification: GradeSpecification
    relaxed: bool
    compliant: bool | None

    @property
    def assays(self):
        return (
            self.mg_kg_lce
            if self.specification.denominator == CARBONATE
            else self.mg_kg_solids
        )

    def passes(self, species):
        return _passes(self.assays.get(species), self.specification.limits.get(species))


def _passes(assay, limit):
    if assay is None or limit is None:
        return None
    return assay <= limit


def product_snapshot(dryer, specification=None):
    """Read the SolidDryer carbonate-based constraints even when deactivated."""
    product = _number(dryer.product_lce_kg_h[0])
    impurities = {j: _number(n) for (t, j), n in dryer.impurity_kg_h.items() if t == 0}
    masses = [product, *impurities.values()]
    solids = math.fsum(masses) if None not in masses else None
    if specification is None:
        specification = GradeSpecification(
            {
                j: _number(getattr(dryer, f"max_{j}_mg_kg", None))
                for j in ("Na", "Cl", "K")
            },
            _number(getattr(dryer, "min_purity", None)),
        )
    relaxed = (
        any(not c.active for c in dryer.grade_constraint.values())
        or not dryer.purity_constraint[0].active
    )

    def assays(mass):
        return MappingProxyType(
            {
                j: 1e6 * n / mass if n is not None and mass and mass > 0 else None
                for j, n in impurities.items()
            }
        )

    purity = product / solids if solids and solids > 0 else None
    result = Product(
        product,
        solids,
        MappingProxyType(impurities),
        None if purity is None else 100 * product / solids,
        assays(product),
        assays(solids),
        specification,
        relaxed,
        None,
    )
    checks = [_passes(specification.min_purity, purity)]
    checks.extend(
        result.passes(j) for j in specification.limits.keys() | {"Na", "Cl", "K"}
    )
    return replace(
        result, compliant=False if False in checks else None if None in checks else True
    )


def format_grade(product, species="Na"):
    """Show both round-trip numbers on the same basis used to decide compliance."""

    def decimal(n):
        return "unknown" if n is None else repr(float(n))

    status = {True: "on-spec", False: "off-spec", None: "unknown"}[
        product.passes(species)
    ]
    spec = product.specification
    return (
        f"{species} {decimal(product.assays.get(species))} mg/kg {spec.denominator} "
        f"(limit {decimal(spec.limits.get(species))}, {status})"
    )


@dataclass(frozen=True)
class Stream:
    label: str
    origin: str
    destination: str | None
    phase: str
    volume_l_h: float | None
    components: Mapping
    units: str
    kg_h: Mapping


def stream_snapshot(stream, label, origin, destination=None, *, mass_g_mol=None):
    """Preserve native flows, converting only quantities with a known mass basis."""
    volume = _number(stream.volume_l_h)
    components = {e: _number(n) for e, n in stream.components.items()}
    masses = MASS_G_MOL | (mass_g_mol or {})
    units = str(stream.units)

    def kg_h(e, n):
        if n is None:
            return None
        if units == str(u.kg / u.hr):
            return n
        if e not in masses:
            return None
        if units == str(u.mol / u.L) and volume is not None:
            return n * volume * masses[e] / 1000
        if units == str(u.mol / u.hr):
            return n * masses[e] / 1000
        return None

    return Stream(
        label,
        origin,
        destination,
        stream.phase,
        volume,
        MappingProxyType(components),
        units,
        MappingProxyType({e: kg_h(e, n) for e, n in components.items()}),
    )


def _streams(model, recovery, product, mass_g_mol, feed, raw_l_h):
    streams = {}
    if feed and raw_l_h is not None:
        measured = {k: n * raw_l_h / 1e6 for k, n in feed.ions_mg_l.items()}
        if feed.water_kg_per_l is not None:
            measured["H2O"] = feed.water_kg_per_l * raw_l_h
        streams["raw"] = stream_snapshot(
            SideStream("aqueous", measured, u.kg / u.hr, raw_l_h),
            "Reported feed",
            feed.name,
        )
    fs = getattr(model, "fs", None)
    if recovery:
        a = recovery.applicability
        destinations = a.details.get("side_stream_destinations", {})
        sides = dict(recovery.side_streams)
        if a.route == D2_ROUTE_NAME and hasattr(model, "case"):
            from prommis.produced_water.extraction.d2ehdtpa_buphen_accounts import (
                MOLAR_MASS_KG_MOL,
            )

            mixture = model.case.chemistry.mixture
            mass_g_mol = (
                {
                    k: 1000 * n
                    for k, n in zip(
                        mixture.component_ids, mixture.parameters.molar_masses
                    )
                }
                | {
                    k: MASS_G_MOL[e]
                    for k, e in SPECIES_LABELS.items()
                    if e in MASS_G_MOL
                }
                | {"ha": 1000 * MOLAR_MASS_KG_MOL["D2EHDTPA"]}
                | (mass_g_mol or {})
            )
            sides["raffinate"] = replace(
                sides["raffinate"], volume_l_h=fs.aqueous_volume * raw_l_h
            )
        for name, stream in sides.items():
            streams[name] = stream_snapshot(
                stream,
                name.replace("_", " "),
                a.route,
                destinations.get(name),
                mass_g_mol=mass_g_mol,
            )
        liquor = recovery.liquor
        q = _number(liquor.volume_m3_h)
        streams["liquor"] = stream_snapshot(
            SideStream(
                "aqueous",
                dict(liquor.species_mol_h, H2O=liquor.water_mol_h),
                u.mol / u.hr,
                None if q is None else q * 1000,
            ),
            "Recovery liquor",
            a.route,
            "cleanup",
            mass_g_mol=mass_g_mol,
        )
    if hasattr(fs, "crude_kg_h"):
        streams["crude"] = stream_snapshot(
            SideStream("solid", {"Li2CO3": fs.crude_kg_h}, u.kg / u.hr),
            "Crude Li2CO3",
            "carbonation",
        )
    hot = getattr(fs, "decarbonation", None)
    if hasattr(hot, "bleed_mol_h"):
        streams["finishing_bleed"] = stream_snapshot(
            SideStream(
                "aqueous", hot.bleed_mol_h, u.mol / u.hr, hot.bleed_volume_m3_h * 1000
            ),
            "Finishing bleed",
            "decarbonation",
        )
        for name, stream in model.finishing_bleed.items():
            if isinstance(stream, SideStream):
                returned = fs.finishing_bleed_link.fraction * hot.bleed_volume_m3_h
                volume = {
                    "purged": hot.bleed_volume_m3_h - returned,
                    "returned": returned,
                }.get(name)
                if volume is not None:
                    stream = replace(stream, volume_l_h=1000 * volume)
                streams["finishing_" + name] = stream_snapshot(
                    stream, name, "finishing bleed"
                )
    if product:
        streams["product"] = stream_snapshot(
            SideStream(
                "solid",
                dict(product.impurity_kg_h, Li2CO3=product.lce_kg_h),
                u.kg / u.hr,
            ),
            "Dry product",
            "product handling",
        )
    return MappingProxyType(streams)


@dataclass(frozen=True)
class Account:
    """One signed annual charge. First fill is separate from installed capital."""

    category: str
    annual_usd: float | None
    quantity: float | None = None
    units: str | None = None
    price: float | None = None
    price_units: str | None = None
    purchase_id: str | None = None
    multiplier: float | None = None
    source_year: int | None = None
    # Component kg/h and prices for a blended purchase, without duplicating its charge.
    blend: tuple[tuple[str, float, float], ...] = ()


@dataclass(frozen=True)
class Economics:
    basis: Mapping
    gate: str
    product_definition: str
    accounts: Mapping[str, Account]
    installed_usd: float | None
    annual_usd: float | None
    production_t_y: float | None
    saleable_t_y: float | None
    usd_t: float | None
    hypothetical_usd_t: float | None
    withheld_reason: str | None


def _overhead(block):
    """Read marginal burdens from the actual linear QGESS overhead equation."""
    repn = generate_standard_repn(block.plant_overhead_cost_eq[0].body)
    if not repn.is_linear():
        return {}
    coefficients = {id(v): c for v, c in zip(repn.linear_vars, repn.linear_coefs)}
    scale = coefficients[id(block.plant_overhead_cost[0])]
    return {
        name: 1 - coefficients.get(id(cost), 0) / scale
        for (_, name), cost in block.variable_operating_costs.items()
    }


def _price_id(name, prices):
    # Resolve the same aliases and priority as the costing model, including
    # explicit overrides whose numerical price happens to equal the default.
    keys = set(prices) | set(costing.PRICES) | {"GAC", "Resin"}
    if name.startswith("octanol_") and name not in prices:
        return None
    return costing.purchase_price(name, {k: k for k in keys}, defaults={name: name})


def _block_accounts(block, entries, basis, prefix, quotes):
    usd, hours = block.base_currency, basis["operating_hours"]
    accounts = {}
    multipliers = _overhead(block)
    for name, (rate, price) in entries.items():
        category = (
            "chemical"
            if name in block.chemicals_list
            else "waste" if name in block.waste_list else "utility"
        )
        if rate is None or price is None:
            accounts[name] = Account(category, None)
            continue
        annual = _number(u.convert(rate * price * u.hr, usd) * hours)
        key = _price_id(name, basis["unit_prices"]) if category != "utility" else None
        quote = quotes.get(name)
        # Volumetric services and utilities retain their own physical price units.
        try:
            kg_h = u.convert(rate, u.kg / u.hr)
        except InconsistentUnitsError:
            kg_h = None
        if kg_h is not None:
            rate, price = kg_h, u.convert(price, usd / u.kg)
        accounts[name] = Account(
            category,
            annual,
            _number(rate),
            str(u.get_units(rate)),
            _number(price),
            str(u.get_units(price)),
            key,
            multipliers.get(name),
            getattr(quote, "source_year", None),
        )
    accounts["overhead"] = Account(
        "overhead",
        _number(
            u.convert(
                block.plant_overhead_cost[0] * block.capacity_factor * u.year, usd
            )
        ),
    )
    accounts["fixed"] = Account(
        "fixed", _number(u.convert(block.total_fixed_OM_cost * u.year, usd))
    )
    installed = _number(u.convert(block.total_TPC, usd))
    fill = _number(u.convert(block.additional_chemicals_cost, usd))
    annual = _number(u.convert(block.annualized_cost, usd))
    capital = None if None in (annual, fill) else annual - basis["crf"] * fill
    accounts["capital"] = Account("capital", capital)
    return {prefix + "/" + k: v for k, v in accounts.items()}, installed, fill


def _modifier_links(model, accounts, prices):
    """Resolve each isomer in blended D2 losses at the solved formulation."""
    if model.recovery.applicability.route != D2_ROUTE_NAME:
        return
    for mechanism in ("entrainment", "dissolution"):
        key = "plant/octanol_" + mechanism
        if key not in accounts or accounts[key].purchase_id is not None:
            continue
        blend = []
        for i in (1, 2):
            name = f"{i}_octanol"
            kg_h = _number(
                model.fs.losses[f"octanol_{i}_{mechanism}"]
                * model.recovery.liquor.raw_l_h
            )
            blend.append((name, kg_h, _number(costing.purchase_price(name, prices))))
        accounts[key] = replace(accounts[key], blend=tuple(blend))


def _inventory(model, basis, quotes, media_usd):
    """Use the charged inventory, including any independently priced stock."""
    data = model.plant_inputs
    prices, crf = basis["unit_prices"], basis["crf"]
    fills = {}
    if "frozen_plant" in data:
        fills["plant/inventory"] = Account(
            "first_fill", _number(crf * data["first_fill_usd"])
        )
    else:
        for name, mass in data["fill_mass_kg"].items():
            specific = "first_fill_" + name
            key = specific if specific in prices else name
            quote = quotes.get(name)
            item = model.recovery.costing.first_fill.get(name)
            price = _number(item.price_usd_kg) if item else None
            kg = _number(mass)
            fills["plant/" + specific] = Account(
                "first_fill",
                None if None in (price, kg) else crf * kg * price,
                kg,
                "kg",
                price,
                "USD/kg",
                key,
                1.0,
                getattr(quote, "source_year", None),
            )
    if media_usd is not None:
        # GAC is replaced once per operating year. Resin is quoted per bed
        # volume and must never be included in a mass-based sensitivity.
        fc = model.fs.finishing_costing
        if "GAC replacement" not in fc.purchases:
            fills["finishing/Media first fill"] = Account("first_fill", crf * media_usd)
            return fills
        rate, replacement = fc.purchases["GAC replacement"]
        kg = _number(u.convert(rate, u.kg / u.hr) * basis["operating_hours"])
        key = _price_id("GAC first fill", prices)
        price = prices.get(key)
        if price is None and "GAC replacement" not in prices:
            price = replacement
        price = _number(price)
        if None not in (price, kg):
            fills["finishing/GAC first fill"] = Account(
                "first_fill", crf * kg * price, kg, "kg", price, "USD/kg", key, 1.0
            )
            media_usd -= kg * price
            name = "Resin first fill"
        else:
            name = "Media first fill"
        fills["finishing/" + name] = Account("first_fill", crf * media_usd)
    return fills


def economics_snapshot(model, product):
    """Reconcile nonoverlapping annual charges against the delivered objective."""
    fs, data, basis = model.fs, model.plant_inputs, model.economic_basis
    quotes = getattr(
        model.recovery.applicability.details.get("cost_basis"), "prices", {}
    )
    pc = fs.plant_costing
    fc = getattr(fs, "finishing_costing", None)
    accounts, installed, fill = _block_accounts(
        pc, data["purchases"], basis, "plant", quotes
    )
    _modifier_links(model, accounts, basis["unit_prices"])
    accounts["water_credit"] = Account("credit", _number(-fs.water_credit_usd_y))
    media = None
    missing = set(pc.variable_operating_costs.index_set()) != {
        (0, k) for k in data["purchases"]
    }
    missing |= set(data["fill_mass_kg"]) != set(model.recovery.costing.first_fill)
    if fc is not None:
        finishing, extra, media = _block_accounts(
            fc, fc.purchases, basis, "finishing", {}
        )
        missing |= set(fc.variable_operating_costs.index_set()) != {
            (0, k) for k in fc.purchases
        }
        accounts.update(finishing)
        accounts["return_cooling"] = Account(
            "utility", _number(fc.return_cooling_usd_y)
        )
        installed = None if None in (installed, extra) else installed + extra
    accounts.update(_inventory(model, basis, quotes, media))
    annual = _number(
        fc.delivered_cost_usd_y if fc is not None else fs.upstream_cost_usd_y
    )
    tonnes = _number(fc.finished_t_y) if fc is not None else None
    reason = None
    production_cost = None
    if fc is None or product is None:
        reason = "crude cake gate only"
    elif (
        missing
        or None in (installed, fill, media, annual)
        or any(a.annual_usd is None for a in accounts.values())
    ):
        reason = "incomplete accounts"
    elif tonnes is None or tonnes <= 0 or not product.lce_kg_h or product.lce_kg_h <= 0:
        reason = "no positive production"
    elif not math.isclose(
        annual,
        math.fsum(a.annual_usd for a in accounts.values()),
        rel_tol=0,
        abs_tol=0.005 * tonnes,
    ):
        reason = "unreconciled annual accounts"
    else:
        production_cost = annual / tonnes
        if product.compliant is not True:
            reason = (
                "off-spec product" if product.compliant is False else "unknown grade"
            )
    return Economics(
        _freeze(basis),
        data["crude_gate_costing_basis"],
        "finished dry Li2CO3" if fc is not None else "crude cake",
        MappingProxyType(accounts),
        installed,
        annual,
        tonnes,
        tonnes if reason is None else None,
        production_cost if reason is None else None,
        production_cost if reason == "off-spec product" else None,
        reason,
    )


@dataclass(frozen=True)
class PurchaseSensitivity:
    purchase_id: str
    price_usd_kg: float | None
    cost_usd_t: float | None
    kg_t: float | None
    break_even_usd_kg: float | None
    status: str

    def cost_at(self, price):
        if self.kg_t is None:
            return None
        return self.cost_usd_t + self.kg_t * (price - self.price_usd_kg)


def purchase_sensitivity(
    economics, purchase_id, benchmark=None, price_range=(0, math.inf), *, reprice=None
):
    """Vary one linked USD/kg purchase at fixed production.

    A benchmark must use the same gate and constant dollars as the snapshot.
    For nonlinear pricing supply the account repricer (USD/kg to USD/t) and
    a finite bracket. No constant marginal exposure is reported in that case.
    """
    e = economics
    lo, hi = price_range
    if lo < 0 or not lo <= hi:
        raise ValueError("Invalid purchase price range")
    unavailable = PurchaseSensitivity(
        purchase_id, None, e.usd_t, None, None, "unavailable"
    )
    if e.usd_t is None or not e.saleable_t_y or e.saleable_t_y < 0 or e.withheld_reason:
        return unavailable
    linked = [a for a in e.accounts.values() if a.purchase_id == purchase_id]
    linked.extend(
        replace(a, quantity=q, price=p)
        for a in e.accounts.values()
        for key, q, p in a.blend
        if key == purchase_id
    )
    if not linked or any(a.price is None or a.quantity is None for a in linked):
        return unavailable
    p0 = linked[0].price
    if any(a.price != p0 for a in linked):
        return unavailable
    if reprice is not None:
        from scipy.optimize import brentq

        if benchmark is None or not math.isfinite(hi):
            return unavailable

        def residual(p):
            return reprice(p) - benchmark

        left, right = residual(lo), residual(hi)
        if left == right == 0 or left * right > 0:
            return replace(unavailable, price_usd_kg=p0, status="unbracketed")
        return PurchaseSensitivity(
            purchase_id, p0, e.usd_t, None, brentq(residual, lo, hi), "nonlinear"
        )
    factors = {
        "kg/h": e.basis["operating_hours"] / e.saleable_t_y,
        "kg": e.basis["crf"] / e.saleable_t_y,
        "kg/t": 1,
    }
    if any(a.units not in factors or a.multiplier is None for a in linked):
        return unavailable
    slope = math.fsum(a.multiplier * a.quantity * factors[a.units] for a in linked)
    crossing = None
    status = "linear" if slope else "zero exposure"
    if slope and benchmark is not None:
        crossing = p0 + (benchmark - e.usd_t) / slope
        if not lo <= crossing <= hi:
            crossing, status = None, "out of range"
    return PurchaseSensitivity(purchase_id, p0, e.usd_t, slope, crossing, status)


@dataclass(frozen=True)
class SiteRouteResult:
    """Screening observations and execution state for one scenario point."""

    scenario_id: str
    site_id: str
    route_id: str
    feed: waters.BrineFeed | None
    raw_l_h: float | None
    conditioning: tuple
    delivery: Mapping
    applicability: RouteApplicability
    recipe: Mapping
    requested_extrapolation: bool
    admitted: bool
    last_completed_stage: str | None
    solve_state: str
    execution_reason: str | None
    diagnostics: Mapping
    partial_outputs: Mapping
    streams: Mapping[str, Stream]
    duties: Mapping
    controls: Mapping
    product: Product | None
    economics: Economics | None

    @property
    def key(self):
        return self.scenario_id, self.site_id, self.route_id

    @property
    def site_name(self):
        return self.feed.name if self.feed else self.applicability.feed

    @property
    def disposition(self):
        return self.applicability.disposition

    @property
    def product_release(self):
        return (
            "available"
            if self.product and self.product.lce_kg_h is not None
            else "withheld"
        )

    @property
    def cost_release(self):
        return (
            "available"
            if self.economics and self.economics.usd_t is not None
            else "withheld"
        )

    @property
    def product_reason(self):
        if self.product_release == "withheld":
            return (
                self.execution_reason
                or self.applicability.reason
                or "no solved dryer outlet"
            )
        return None

    @property
    def cost_reason(self):
        if self.economics:
            return self.economics.withheld_reason
        return self.product_reason or "plant accounts unavailable"


def site_route_result(
    model=None,
    *,
    scenario_id,
    site_id,
    route_id=None,
    applicability=None,
    feed=None,
    handoff=None,
    raw_l_h=None,
    conditioning=(),
    recipe=None,
    requested_extrapolation=False,
    admitted=None,
    last_completed_stage=None,
    solve_state=None,
    execution_reason=None,
    diagnostics=None,
    partial_outputs=None,
    specification=None,
    mass_g_mol=None,
):
    """Capture one point before changing the model or restoring sweep controls.

    Pass the original applicability for a screen-only cell. Only an explicitly
    solved point releases calculated outlets. Intermediate diagnostics and
    partial results can be supplied independently of the solve state.
    """
    recovery = getattr(model, "recovery", None)
    fs = getattr(model, "fs", None)
    if applicability is None:
        applicability = recovery.applicability if recovery else None
    if applicability is None:
        raise ValueError("A recovery build or route applicability is required")
    execution_reason = execution_reason or applicability.execution_reason
    if solve_state is None:
        solve_state = "unresolved" if execution_reason else "not_run"
    if solve_state not in ("not_run", "unresolved", "solved"):
        raise ValueError("Invalid solve state")
    if admitted is None:
        admitted = recovery is not None
    solved = solve_state == "solved"
    if solved and (
        model is None
        or not admitted
        or execution_reason
        or applicability.disposition not in ("inside_domain", "exploratory")
    ):
        raise ValueError("A solved result requires admitted, resolved execution")
    handoff = handoff or getattr(model, "feed_handoff", None)
    delivery = {}
    if handoff is not None:
        feed, raw_l_h = handoff.source, handoff.raw_l_h
        conditioning = handoff.conditioning_operations
        delivery = handoff.inlet_record() | {
            "side_streams": handoff.side_streams,
            "qualification_findings": handoff.qualification_findings,
        }
    if recovery:
        raw_l_h = recovery.liquor.raw_l_h
    if feed is None and "raw_assay" in applicability.details:
        assay = dict(applicability.details["raw_assay"])
        if isinstance(assay.get("source"), Mapping):
            assay["source"] = waters.SampleSource(**assay["source"])
        feed = waters.BrineFeed(**assay)
    product = economics = None
    if solved and hasattr(fs, "product_handling"):
        product = product_snapshot(fs.product_handling, specification)
    if solved and hasattr(fs, "plant_costing") and hasattr(model, "plant_inputs"):
        economics = economics_snapshot(model, product)
    controls = dict(recovery.controls) if recovery else {}
    controls.update(getattr(model, "operating_controls", {}))
    control_data = {
        k: dict(
            value=_number(v),
            lower=_number(v.lb),
            upper=_number(v.ub),
            fixed=v.fixed,
            label=v.parent_component().doc or k,
            units=str(u.get_units(v)),
        )
        for k, v in controls.items()
    }
    duties = (
        {
            k: dict(quantity=_number(d.quantity), units=str(d.units))
            for k, d in recovery.duties.items()
        }
        if solved and recovery
        else {}
    )
    recipe = dict(recipe or {})
    if recovery:
        recipe.setdefault("process_case", recovery.process_case)
        recipe.setdefault("liquor_basis", recovery.liquor.species_basis)
    if hasattr(model, "economic_basis") and economics is None:
        recipe.setdefault("economic_basis", model.economic_basis)
    if hasattr(model, "operating_basis"):
        recipe.setdefault("operating_basis", model.operating_basis)
    return SiteRouteResult(
        scenario_id,
        site_id,
        route_id or applicability.route,
        _freeze(feed),
        _number(raw_l_h),
        _freeze((conditioning,) if isinstance(conditioning, str) else conditioning),
        _freeze(delivery),
        _freeze(applicability),
        _freeze(recipe),
        requested_extrapolation,
        admitted,
        last_completed_stage,
        solve_state,
        execution_reason,
        _freeze(diagnostics or {}),
        _freeze(partial_outputs or {}),
        (
            _streams(model, recovery, product, mass_g_mol, feed, raw_l_h)
            if solved
            else MappingProxyType({})
        ),
        _freeze(duties),
        _freeze(control_data),
        product,
        economics,
    )


def validate_comparison(results):
    """Reject incomplete or unlike bases before ranking or drawing a cost series."""
    reference = None
    for result in results:
        e = result.economics
        if (
            result.solve_state != "solved"
            or result.cost_release != "available"
            or result.product is None
            or result.product.compliant is not True
            or e.withheld_reason
            or not e.accounts
            or e.annual_usd is None
            or not e.saleable_t_y
            or e.saleable_t_y <= 0
        ):
            raise ValueError(f"Incomplete economics for {result.key}")
        basis = (
            e.product_definition,
            result.product.specification,
            e.gate,
            *(
                e.basis.get(k)
                for k in (
                    "reporting_year",
                    "capacity_m3_h",
                    "operating_hours",
                    "capacity_factor",
                    "discount_rate",
                    "operating_life",
                    "crf",
                )
            ),
        )
        if None in basis:
            raise ValueError(f"Incomplete comparison basis for {result.key}")
        if reference is not None and basis != reference:
            raise ValueError(f"Incompatible comparison basis for {result.key}")
        reference = basis
