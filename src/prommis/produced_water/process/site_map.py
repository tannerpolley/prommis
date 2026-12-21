#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Reference assay screens and detached execution results in a fixed route order."""

from dataclasses import replace
from types import MappingProxyType

from prommis.produced_water.extraction.adsorption_ix_route import AdsorptionIXRoute
from prommis.produced_water.extraction.hbta_topo_route import HBTATOPORoute
from prommis.produced_water.extraction.tbp_fecl3_route import TBPFeCl3Route
from prommis.produced_water.process.feeds import D2Route
from prommis.produced_water.process.reporting import (
    site_route_result,
    validate_comparison,
)
from prommis.produced_water.process.routes import (
    MaterialApplicabilityError,
    MissingDependency,
)
from prommis.produced_water.process.waters import CURATED, BrineFeed

REFERENCE_SITES = ("MarsHill", "Westmoreland", "Wolfcamp")
_ROUTE_TYPES = (D2Route, HBTATOPORoute, AdsorptionIXRoute, TBPFeCl3Route)
ROUTE_IDS = tuple(cls.name for cls in _ROUTE_TYPES)


def _screen(feed, route, scenario_id, raw_l_h, requested, conditioning, options):
    """Keep the unexpanded calibration checks even when a range is overridden."""
    assessment = route.screen(feed)
    recipe = {}
    if isinstance(route, D2Route) and route.design_range:
        recipe["calibrated_screen"] = replace(route, design_range=None).screen(feed)
        recipe["design_range"] = route.design_range
    conditioning = (
        conditioning
        if conditioning is not None
        else getattr(route, "conditioning", "bypass")
    )
    options = dict(getattr(route, "conditioning_options", {})) | dict(options or {})
    recipe.update(conditioning=conditioning, conditioning_options=options)
    attempted = ["screen"]
    completed = "screen"
    handoff = None
    admitted = False
    reason = None
    diagnostics = {}
    if raw_l_h is not None:
        recipe["raw_screen"] = assessment
        try:
            if isinstance(route, D2Route):
                # The integrated plant also admits its retained stage-count grid.
                attempted.append("integrated_screen")
                assessment, _ = route.screen_feed(feed, integrated=True)
                completed = "integrated_screen"
            assessment.require_admissible()
            attempted.append("conditioning")
            if isinstance(route, D2Route) and conditioning == "bypass" and not options:
                handoff = route.prepare_handoff(feed, raw_l_h)
            else:
                from prommis.produced_water.produced_water_flowsheet import (
                    condition_feed,
                )

                handoff = condition_feed(
                    feed, raw_l_h, conditioning=conditioning, **options
                )
            completed = "conditioning"
            attempted.append("admit")
            admission = route.admit(handoff)
            assessment = admission.applicability
            assessment.require_admissible()
            admitted = True
            completed = "admit"
            recipe.update(
                operating_conditions=admission.operating_conditions,
                evidence_ids=admission.evidence_ids,
                recovery=admission.recipe,
            )
        except MaterialApplicabilityError as error:
            assessment = error.applicability
        except MissingDependency as error:
            reason = "missing_dependency"
            diagnostics["dependency"] = str(error)
    recipe["attempted_stages"] = tuple(attempted)
    return site_route_result(
        scenario_id=scenario_id,
        site_id=feed.source.sample_id,
        route_id=route.name,
        feed=feed,
        raw_l_h=raw_l_h,
        handoff=handoff,
        applicability=assessment,
        recipe=recipe,
        requested_extrapolation=requested or assessment.disposition == "exploratory",
        admitted=admitted,
        last_completed_stage=completed,
        diagnostics=diagnostics,
        execution_reason=reason,
    )


def _join(cell, run):
    """Attach the raw screen without replacing delivered checks or partial values."""
    if (
        run.feed is None
        or replace(run.feed, name=cell.site_name) != cell.feed
        or run.applicability.route != cell.route_id
        or (cell.raw_l_h is not None and run.raw_l_h != cell.raw_l_h)
    ):
        raise ValueError(f"Different assay, route or raw flow for {cell.key}")
    if run.admitted:
        cell.applicability.require_admissible()
        if cell.raw_l_h is not None and not cell.admitted:
            raise ValueError(f"Delivery was not admitted for {cell.key}")
        if cell.disposition == "exploratory" and run.disposition != "exploratory":
            raise ValueError(f"Missing exploratory designation for {cell.key}")
    return replace(
        run,
        recipe=MappingProxyType(
            dict(run.recipe)
            | {"map_screen": cell.applicability, "map_recipe": cell.recipe}
        ),
        requested_extrapolation=cell.requested_extrapolation
        or run.requested_extrapolation,
    )


def build_site_map(
    scenario_id="reference",
    *,
    sites=REFERENCE_SITES,
    routes=None,
    snapshots=(),
    raw_l_h=None,
    requested_extrapolation=False,
    conditioning=None,
    conditioning_options=None,
):
    """Return a tuple of SiteRouteResult rows, including every stopped route.

    Supply curated names or source IDs and optionally configured route instances.
    Reference assays always precede other assays (sorted by ID). Supplying raw_l_h
    requests delivery and admission. Build, solve and cost are recorded only from
    supplied snapshots for this scenario. No solver is invoked for a raw screen.
    """
    feeds = {}
    for site in sites:
        site = "MarsHill" if site == "Mars Hill" else site
        name = next((n for n in REFERENCE_SITES if CURATED[n] == str(site)), site)
        feed = BrineFeed.from_site(name)
        key = feed.source.sample_id
        if key in feeds:
            raise ValueError(f"Duplicate assay {key}")
        feeds[key] = feed
    selected = {cls.name: cls() for cls in _ROUTE_TYPES}
    configured = {}
    for route in routes or ():
        if route.name not in selected or route.name in configured:
            raise ValueError(f"Unknown or duplicate route {route.name}")
        configured[route.name] = route
    selected.update(configured)
    runs = {}
    for run in snapshots:
        if run.scenario_id == scenario_id:
            if run.key in runs:
                raise ValueError(f"Duplicate snapshot {run.key}")
            runs[run.key] = run
    rows = []
    for site_id in sorted(feeds, key=_site_order):
        for route in selected.values():
            cell = _screen(
                feeds[site_id],
                route,
                scenario_id,
                raw_l_h,
                requested_extrapolation,
                conditioning,
                conditioning_options,
            )
            rows.append(_join(cell, runs[cell.key]) if cell.key in runs else cell)
    return tuple(rows)


def _site_order(site_id):
    ids = tuple(CURATED[name] for name in REFERENCE_SITES)
    return (ids.index(site_id) if site_id in ids else len(ids), site_id)


def site_route_table(rows):
    """Index one scenario by source ID and route ID, retaining the same records."""
    table = {}
    scenario = None
    for row in rows:
        if scenario is not None and row.scenario_id != scenario:
            raise ValueError("Expected a single scenario")
        scenario = row.scenario_id
        site = table.setdefault(row.site_id, {})
        if row.route_id in site:
            raise ValueError(f"Duplicate cell {row.key}")
        site[row.route_id] = row
    return table


def comparative_costs(rows):
    """Return labeled comparable USD/t points in input order, or refuse the series."""
    rows = tuple(rows)
    validate_comparison(rows)
    return tuple((row.key, row.disposition, row.economics.usd_t) for row in rows)
