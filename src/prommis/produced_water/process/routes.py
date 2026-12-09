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
    """Live aqueous flow in mol/h, nominal volume in m³/h, and conditions in K and Pa."""

    water_mol_h: NumericValue | float
    species_mol_h: Mapping[str, NumericValue | float]
    volume_m3_h: NumericValue | float
    temperature_k: NumericValue | float
    pressure_pa: NumericValue | float
    raw_l_h: float
    species_basis: str
    absent_species: tuple[str, ...] = ()


@dataclass(frozen=True)
class SideStream:
    """Flow of each declared component on an explicit phase and unit basis."""

    phase: str
    components: Mapping[str, NumericValue | float]
    units: NumericValue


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
    """Unit-bearing hourly rate and purchase price, classified for plant overhead."""

    rate: NumericValue
    price: NumericValue
    classification: Literal["chemical", "waste"] = "chemical"


@dataclass(frozen=True)
class FirstFill:
    """Initial stock in kg and price in USD_2023/kg."""

    mass_kg: NumericValue | float
    price_usd_kg: NumericValue | float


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
