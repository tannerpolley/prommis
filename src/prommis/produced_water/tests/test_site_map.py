#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Check physical assay identity, route admission and execution independently."""

import subprocess
import sys
from dataclasses import replace

import pytest

from prommis.produced_water.extraction.adsorption_ix_route import AdsorptionIXRoute
from prommis.produced_water.extraction.hbta_topo_route import HBTATOPORoute
from prommis.produced_water.extraction.tbp_fecl3_route import TBPFeCl3Route
from prommis.produced_water.process import reporting, site_map, waters
from prommis.produced_water.process.feeds import D2Route

pytestmark = pytest.mark.unit


def test_reference_matrix():
    routes = (D2Route(), HBTATOPORoute(), AdsorptionIXRoute(), TBPFeCl3Route())
    with pytest.warns(UserWarning, match="organic recycle"):
        rows = site_map.build_site_map()
    table = site_map.site_route_table(rows)
    assert len({r.key for r in rows}) == len(rows) == 12
    assert tuple(table) == ("17258", "164", "115557")
    assert [r.site_name for r in rows[::4]] == ["MarsHill", "Westmoreland", "Wolfcamp"]
    for row, route in zip(rows, routes * 3):
        assert table[row.site_id][route.name] is row
        source = row.feed.source
        assert source.table == waters.PWGD
        assert source.key_field == "IDUSGS"
        assert source.row["IDUSGS"] == source.sample_id == row.site_id
        direct = route.screen(waters.BrineFeed.from_site(row.site_name))
        assert row.disposition == direct.disposition
        assert row.applicability.checks == direct.checks
        assert row.applicability.missing_analytes == direct.missing_analytes
        assert row.applicability.evidence == direct.evidence
        assert row.applicability.assumptions == direct.assumptions
        assert row.solve_state == "not_run"
        assert row.product_release == row.cost_release == "withheld"
        if route.name != D2Route.name:
            assert row.disposition in ("data_limited", "outside_domain")
            assert row.applicability.missing_analytes
    assert rows == site_map.build_site_map(
        sites=["115557", "164", "17258"], routes=reversed(routes)
    )
    with pytest.raises(ValueError, match="Duplicate assay"):
        site_map.build_site_map(sites=["MarsHill", "17258"])


def test_water_basis_is_local_to_d2():
    base = site_map.build_site_map(sites=["Mars Hill"])
    changed = site_map.build_site_map(
        sites=["MarsHill"], routes=[D2Route(physical_water=True)]
    )
    assert base[1:] == changed[1:]
    assert base[0].feed == changed[0].feed
    assert base[0].applicability.projection.water_basis == "nominal calibration"
    assert changed[0].applicability.projection.water_basis == "physical assay"


def test_extrapolation_requires_route_admission():
    args = dict(sites=["MarsHill"], requested_extrapolation=True, raw_l_h=100000)
    denied = site_map.build_site_map(
        routes=[D2Route(stages=6, design_range={"stages": (1, 2, 3, 4, 5)})], **args
    )[0]
    assert denied.requested_extrapolation and not denied.admitted
    assert denied.disposition == "outside_domain"
    assert denied.recipe["attempted_stages"] == ("screen", "integrated_screen")
    expanded = D2Route(stages=6, design_range={"stages": (2, 4, 6)})
    allowed = site_map.build_site_map(routes=[expanded], **args)[0]
    assert allowed.admitted and allowed.disposition == "exploratory"
    assert (
        allowed.recipe["calibrated_screen"].checks
        == D2Route(stages=6).screen("MarsHill").checks
    )
    assert any(not check.inside for check in denied.applicability.checks)
    assert allowed.recipe["attempted_stages"] == (
        "screen",
        "integrated_screen",
        "conditioning",
        "admit",
    )
    assert allowed.delivery and allowed.solve_state == "not_run"


@pytest.mark.parametrize(
    "reason", ["numerical_failure", "boundary_undecided", "missing_dependency"]
)
def test_execution_stop(reason):
    mars = site_map.build_site_map(raw_l_h=100000, sites=["MarsHill"])[0]
    run = replace(
        mars,
        solve_state="unresolved",
        execution_reason=reason,
        diagnostics={"stage": "recovery"},
        partial_outputs={"installed_usd": 15},
    )
    others = [replace(run, scenario_id="other"), replace(run, site_id="164")]
    rows = site_map.build_site_map(sites=["MarsHill"], snapshots=[*others, run])
    assert rows[0].execution_reason == reason
    assert rows[0].disposition == "inside_domain"
    assert rows[0].partial_outputs == run.partial_outputs
    assert rows[0].diagnostics == run.diagnostics
    assert rows[0].cost_release == "withheld"
    assert all(row.solve_state == "not_run" for row in rows[1:])
    assert (
        site_map.build_site_map(sites=["MarsHill"], snapshots=others)[0].solve_state
        == "not_run"
    )
    with pytest.raises(ValueError, match="Different assay"):
        site_map.build_site_map(
            snapshots=[replace(run, feed=waters.BrineFeed.from_site("Westmoreland"))]
        )
    with pytest.raises(ValueError, match="Duplicate snapshot"):
        site_map.build_site_map(snapshots=[run, run])
    with pytest.raises(ValueError, match="Incomplete economics"):
        site_map.comparative_costs(rows)


def test_comparison_requires_complete_matching_basis():
    mars = site_map.build_site_map(sites=["MarsHill"], raw_l_h=100000)[0]
    grade = reporting.GradeSpecification({"Na": 100}, 0.995)
    product = reporting.Product(1, 1, {}, 100, {}, {}, grade, False, True)
    basis = dict(
        reporting_year=2025,
        capacity_m3_h=100,
        operating_hours=8000,
        capacity_factor=0.9,
        discount_rate=0.1,
        operating_life=20,
        crf=0.12,
    )
    cost = reporting.Economics(
        basis, "plant", "carbonate", {"power": 10}, 100, 80, 8, 8, 10, None, None
    )
    solved = replace(mars, solve_state="solved", product=product, economics=cost)
    rows = site_map.build_site_map(sites=["MarsHill"], snapshots=[solved])
    assert site_map.comparative_costs(rows[:1]) == ((mars.key, "inside_domain", 10),)
    partial = replace(cost, usd_t=None, withheld_reason="missing duty")
    stopped = replace(solved, economics=partial)
    assert stopped.cost_reason == "missing duty"
    with pytest.raises(ValueError, match="Incomplete economics"):
        site_map.comparative_costs([solved, stopped])
    for other in [
        replace(cost, gate="recovery"),
        replace(cost, product_definition="technical"),
        *(
            replace(cost, basis=basis | {key: value + 1})
            for key, value in basis.items()
        ),
    ]:
        with pytest.raises(ValueError, match="Incompatible comparison"):
            site_map.comparative_costs([solved, replace(solved, economics=other)])
    with pytest.raises(ValueError, match="Incompatible comparison"):
        site_map.comparative_costs(
            [
                solved,
                replace(
                    solved,
                    product=replace(
                        product, specification=replace(grade, min_purity=0.99)
                    ),
                ),
            ]
        )


def test_no_optional_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class Block:
    def find_spec(self, fullname, *_):
        if fullname.split(".")[0] in {"epcsaft","epcsaft_pse","reaktoro","watertap","cyipopt","matplotlib"}:
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, Block())
from prommis.produced_water.process.site_map import build_site_map
rows = build_site_map(raw_l_h=100000)
assert sum(r.admitted for r in rows) == 3
assert len(rows) == 12 and all(row.solve_state == "not_run" for row in rows)
""",
        ],
        check=True,
    )
