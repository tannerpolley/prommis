#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Assay projections and applicability records for lithium recovery routes."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from prommis.produced_water.process.waters import BrineFeed, ChargeClosure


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


class RecoveryRoute(Protocol):
    """A route that can assess a physical assay before building a model."""

    name: str
    required_analytes: tuple[str, ...]

    def project(self, feed: BrineFeed) -> RouteProjection: ...
    def screen(self, feed: BrineFeed) -> RouteApplicability: ...
