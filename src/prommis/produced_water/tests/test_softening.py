#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Result-level checks on the whole-water conditioning and reuse ledger."""

import math

import pytest

from prommis.produced_water.process.softening import (
    soften_water,
    split_washed,
    water_service_accounts,
)
from prommis.produced_water.process.waters import BrineFeed


@pytest.fixture(scope="module")
def washed_ms2():
    pytest.importorskip("reaktoro")
    pytest.importorskip("watertap")
    return soften_water(BrineFeed.from_site("MS2"))


@pytest.mark.component
def test_native_cake_disposal_and_split(washed_ms2):
    washed = washed_ms2
    cakes = washed["cake_outlets"].values()
    dry = math.fsum(cake["dry_kg"] for cake in cakes)
    liquid = math.fsum(cake["liquor_kg"] for cake in cakes)
    prewash = dry + math.fsum(cake["prewash_liquor_kg"] for cake in cakes)
    assert (round(dry, 5), round(liquid, 5), round(prewash, 5)) == (
        0.10250,
        0.20007,
        0.34166,
    )
    assert washed["wet_sludge_kg"] == pytest.approx(dry + liquid, abs=1e-12, rel=0)
    assert round(washed["wet_sludge_kg"], 5) == 0.30257
    water = washed["water"]
    assert max(map(abs, water["element_residuals_mol"].values())) <= 1e-9
    assert water["cake_liquor_mol"] == pytest.approx(9.84263, abs=5e-6, rel=0)
    duties = []
    for fraction in (0, 0.40):
        split = split_washed(washed, fraction)
        for name, share in (("sx", 1 - fraction), ("water_service", fraction)):
            branch = split[name]
            for ion in ("Li", "Ca", "Mg", "Sr", "Ba"):
                assert branch["aqueous_mol"][ion] == pytest.approx(
                    share * washed["aqueous_mol"][ion], rel=1e-15, abs=0
                )
            assert branch["actual_water_mol"] == pytest.approx(
                share * water["washed_mol"], rel=1e-15, abs=0
            )
            assert branch["feed_l"] == pytest.approx(
                share * washed["feed_l"], rel=1e-15, abs=0
            )
            assert abs(branch["charge_eq_per_raw_l"]) <= 1e-9
        assert (
            max(abs(r["signed"]) for r in split["boundary_residuals_mol"].values())
            <= 1e-9
        )
        assert abs(split["split_residuals"]["charge_eq_per_raw_l"]["signed"]) <= 1e-15
        accounts = water_service_accounts(
            washed, split["water_service"], raw_l_h=1234.5, period_h=8
        )
        duties.append((accounts["gross_treatment_kg"], accounts["wash_water_mol"]))
    assert duties[0] == duties[1]
    assert duties[1][0]["sludge"] == pytest.approx((dry + liquid) * 1234.5 * 8)
    with pytest.raises(ValueError, match="does not reconcile"):
        water_service_accounts(
            washed | {"wet_sludge_kg": prewash}, split["water_service"], raw_l_h=1234.5
        )


@pytest.mark.component
def test_reuse_volume_cap_value_and_payer(washed_ms2):
    service = split_washed(washed_ms2, 0.4)["water_service"]
    q = service["feed_l"] * 1234.5 * 8 / 1000
    qualification = {
        "passed": True,
        "receiving_use": "industrial wash",
        "quality_evidence": "test certificate",
    }

    def account(request, price=2, **overrides):
        return water_service_accounts(
            washed_ms2,
            service,
            raw_l_h=1234.5,
            period_h=8,
            requested_offtake_m3=request,
            unit_value_usd_m3=price,
            **({"qualification": qualification} | overrides),
        )

    below, at, above = (account(v) for v in (q / 2, q, 2 * q))
    assert [x["credited_m3"] for x in (below, at, above)] == pytest.approx(
        [q / 2, q, q]
    )
    assert [x["credit_usd"] for x in (below, at, above)] == pytest.approx(
        [q, 2 * q, 2 * q]
    )
    assert account(q, price=5)["credit_usd"] == pytest.approx(5 * q)
    assert below["unclaimed_qualified_to_disposal_m3"] == pytest.approx(q / 2)
    for record in (None, qualification | {"passed": False}, {"passed": True}):
        result = account(q, qualification=record)
        assert result["credit_usd"] == 0
        assert result["unqualified_to_disposal_m3"] == pytest.approx(q)
    assert account(q, host_paid=True) == at | {"treatment_payer": "host"}
    assert (
        below["gross_treatment_kg"]
        == at["gross_treatment_kg"]
        == above["gross_treatment_kg"]
    )
