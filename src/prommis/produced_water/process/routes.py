#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Assay projections and applicability records for lithium recovery routes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from prommis.produced_water.process.waters import BrineFeed, ChargeClosure

if TYPE_CHECKING:
    from pyomo.core.expr.numeric_expr import NumericValue
    from pyomo.environ import ConcreteModel, Var
    from pyomo.network import Port


@dataclass(frozen=True)
class RouteProjection:
    """Material inputs and assumptions on the raw-litre basis."""

    route: str
    basis: str
    feed_mol_l: Mapping[str, float]
    feed_water_mol_l: float | None
    model_mol_l: Mapping[str, float]
    adjustment_mol_l: Mapping[str, float]
    lumped: Mapping[str, str]
    omitted: tuple[str, ...]
    assumed_absent: tuple[str, ...]
    conditioning: Mapping[str, Mapping[str, float]]
    water_basis: str
    calibration: Mapping[str, object]
    process_ph: float
    process_ph_basis: str
    notes: tuple[str, ...]


@dataclass(frozen=True)
class DomainCheck:
    """Comparison with a stated range or a discrete set of controls."""

    quantity: str
    value: float | None
    lower: float | None
    upper: float | None
    unit: str
    basis: str
    permitted: tuple[int, ...] | None = None

    @property
    def inside(self) -> bool:
        return (
            self.value is not None
            and (self.lower is None or self.value >= self.lower)
            and (self.upper is None or self.value <= self.upper)
            and (
                self.permitted is None
                or (
                    isinstance(self.value, int)
                    and not isinstance(self.value, bool)
                    and self.value in self.permitted
                )
            )
        )


@dataclass(frozen=True)
class RouteApplicability:
    """Operating envelope, material inputs and limitations of one recovery route."""

    route: str
    feed: str
    disposition: Literal[
        "inside_domain", "exploratory", "outside_domain", "data_limited"
    ]
    reasons: tuple[str, ...]
    limitations: tuple[str, ...]
    checks: tuple[DomainCheck, ...]
    missing_analytes: tuple[str, ...]
    assumptions: Mapping[str, bool]
    closure: ChargeClosure | None
    projection: RouteProjection | None
    details: Mapping[str, object]


@dataclass(frozen=True)
class LiquorState:
    """Live aqueous flow in mol/h, nominal volume in m³/h, and conditions in K and Pa.

    Unquantified inventories are carried into downstream qualification.
    """

    water_mol_h: NumericValue | float
    species_mol_h: Mapping[str, NumericValue | float]
    volume_m3_h: NumericValue | float
    temperature_k: NumericValue | float
    pressure_pa: NumericValue | float
    raw_l_h: float
    species_basis: str
    absent_species: tuple[str, ...] = ()
    unquantified: tuple[str, ...] = ()


@dataclass(frozen=True)
class SideStream:
    """Flow of each declared component on an explicit phase and unit basis."""

    phase: str
    components: Mapping[str, NumericValue | float]
    units: NumericValue


CAKE_GATE_BASIS = "USD_2023/t dry LCE entering finishing"
MARS_HILL_CAKE_REPLAY = "Mars Hill D2 example cake replay"


class MaterialApplicabilityError(ValueError):
    """A material feed cannot enter a unit on the supplied basis."""

    def __init__(self, applicability):
        self.applicability = applicability
        super().__init__(f"{applicability.route}: {', '.join(applicability.reasons)}")


@dataclass(frozen=True)
class CrudeCakeState:
    """Complete cake assay on a crystalline Li2CO3, solvent water and elemental basis.

    Omitted Li/Na/K/Cl and Ca/Mg entries certify zero flow. The gate basis
    includes dissolved LCE in the entering mother liquor.
    """

    dry_lce_kg_h: NumericValue | float
    entrained_water_kg_h: NumericValue | float
    mother_mol_kg: Mapping[str, NumericValue | float]
    solid_impurity_kg_h: Mapping[str, NumericValue | float]
    gate_usd_t: NumericValue | float | None = None
    gate_cost_basis: str = CAKE_GATE_BASIS
    source: str = "supplied cake"


@dataclass(frozen=True)
class CarbonationReference:
    """Named replay and its retained carbonation start."""

    name: str
    start: Mapping[str, Any]


@dataclass(frozen=True)
class ReturnDestination:
    """Receiving port, normalization and optional conditioning outlet ledger."""

    name: str
    inlet: Port
    components: tuple[str, ...]
    basis: str = "mol/h"
    connect: Callable[[SideStream, Port], Any] | None = None
    raw_l_h: NumericValue | float | None = None


def split_return(parent, name, amounts, destination, fraction):
    """Split hourly aqueous material and optionally connect a free receiving Port."""
    from pyomo.environ import (
        Block,
        Constraint,
        Expression,
        Param,
        UnitInterval,
        is_fixed,
        units,
        value,
    )

    validate_return(destination, fraction)
    mol_h = units.mol / units.hr
    block = Block()
    parent.add_component(name, block)
    block.fraction = Param(
        initialize=fraction, within=UnitInterval, mutable=destination is not None
    )
    block.returned = Expression(
        tuple(amounts), rule=lambda b, e: b.fraction * amounts[e]
    )
    block.purged = Expression(
        tuple(amounts), rule=lambda b, e: (1 - b.fraction) * amounts[e]
    )
    sent = SideStream("aqueous", block.returned, mol_h)
    streams = {"returned": sent, "purged": SideStream("aqueous", block.purged, mol_h)}
    if destination is None:
        return streams
    if destination.inlet.model() is not parent.model():
        raise ValueError(f"{destination.name} must be on the same model as the return")
    omitted = set(amounts) - set(destination.components)
    if any(not is_fixed(amounts[e]) or value(amounts[e]) != 0 for e in omitted):
        raise ValueError(
            f"{destination.name} cannot receive components {sorted(omitted)}"
        )
    if destination.connect is not None:
        streams["conditioning"] = destination.connect(sent, destination.inlet)
        return streams

    raw_l_h = destination.raw_l_h
    if destination.basis == "mol/h":
        normalization = 1
        basis_unit = mol_h
    elif (
        destination.basis == "mol/raw L" and raw_l_h is not None and value(raw_l_h) > 0
    ):
        normalization = raw_l_h
        if units.get_units(raw_l_h) == units.dimensionless:
            normalization *= units.L / units.hr
        basis_unit = units.mol / units.L
    else:
        raise ValueError(
            f"Unsupported return basis for {destination.name}: {destination.basis}"
        )
    receiver = destination.inlet.vars.get("flow_mol_comp")
    if receiver is None:
        raise ValueError(f"{destination.name} requires a flow_mol_comp inlet")
    time = parent.time.first()
    keys = {e for t, e in receiver if t == time}
    if keys != set(destination.components) or any(
        receiver[time, e].fixed for e in keys
    ):
        raise ValueError(
            f"{destination.name} needs a free inlet with the declared components"
        )
    links = {}
    for e in keys:
        target_unit = units.get_units(receiver[time, e])
        amount = block.returned[e] if e in amounts else 0
        if units.get_units(amount) == units.dimensionless:
            amount *= mol_h
        normalized = amount / normalization
        links[e] = (
            units.convert(normalized, to_units=basis_unit) / basis_unit
            if target_unit == units.dimensionless
            else units.convert(normalized, to_units=target_unit)
        )
        receiver[time, e].set_value(value(links[e]))
    block.link = Constraint(
        sorted(keys), rule=lambda b, e: receiver[time, e] == links[e]
    )
    return streams


def validate_return(destination, fraction):
    """Check the split and require an explicit destination for positive return."""
    if not 0 <= fraction <= 1:
        raise ValueError("A return fraction must lie in [0, 1]")
    if fraction and destination is None:
        raise ValueError("A positive return fraction requires a destination")


@dataclass(frozen=True)
class UtilityDuty:
    """Live utility magnitude in the indicated physical unit."""

    quantity: NumericValue | float
    units: NumericValue


@dataclass(frozen=True)
class Equipment:
    """REE account, unit-bearing nameplate size per unit, and installed count."""

    account: str
    size: NumericValue
    count: int = 1


@dataclass(frozen=True)
class Purchase:
    """Unit-bearing hourly rate and optional price, classified for plant overhead."""

    rate: NumericValue
    price: NumericValue | None
    classification: Literal["chemical", "waste"] = "chemical"


@dataclass(frozen=True)
class FirstFill:
    """Initial stock in kg and optional price in USD_2023/kg."""

    mass_kg: NumericValue | float
    price_usd_kg: NumericValue | float | None


@dataclass(frozen=True)
class RecoveryCosting:
    equipment: Mapping[str, Equipment] = field(default_factory=dict)
    purchases: Mapping[str, Purchase] = field(default_factory=dict)
    first_fill: Mapping[str, FirstFill] = field(default_factory=dict)
    working_volumes_m3: Mapping[str, NumericValue | float] = field(default_factory=dict)
    aqueous_dissolution_kg_h: Mapping[str, NumericValue] = field(default_factory=dict)


@dataclass(frozen=True)
class RecoveryBuild:
    """Material, control, utility, and cost connections from a built recovery route."""

    applicability: RouteApplicability
    liquor: LiquorState
    controls: Mapping[str, Var] = field(default_factory=dict)
    side_streams: Mapping[str, SideStream] = field(default_factory=dict)
    duties: Mapping[str, UtilityDuty] = field(default_factory=dict)
    costing: RecoveryCosting = field(default_factory=RecoveryCosting)
    process_case: str = "base"
    unit_prices: Mapping[str, float] = field(default_factory=dict)
    carbonation_start: Mapping[str, Any] | None = None
    reference_equipment: Mapping[str, Any] = field(default_factory=dict)
    connect_return: Callable[[Mapping[str, float]], None] | None = None
    initialize: Callable[[], None] | None = None
    initialize_costing: Callable[[], None] | None = None
    optimize: Callable[[ConcreteModel, Callable], dict] | None = None
    liquor_port: Port | None = None


class RecoveryRoute(Protocol):
    """A route that can assess a physical assay before building a model."""

    name: str
    required_analytes: tuple[str, ...]

    def project(self, feed: BrineFeed) -> RouteProjection: ...
    def screen(self, feed: BrineFeed) -> RouteApplicability: ...

    def build(
        self,
        model: ConcreteModel,
        feed: BrineFeed,
        *,
        raw_l_h: float,
        square: bool = False,
        square_solver=None,
    ) -> RecoveryBuild: ...
