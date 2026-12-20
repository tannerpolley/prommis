#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Result-level checks on the whole-water conditioning and reuse ledger."""

import math
from dataclasses import replace
from types import SimpleNamespace

from pyomo.environ import value

import pytest

from prommis.produced_water.process import plant_duties, softening
from prommis.produced_water.process.preconcentration_screening import (
    ASSAY_CHARGE,
    CLOSURE_RTOL,
    charge_record,
)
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


@pytest.mark.component
def test_physical_and_speciated_charge(washed_ms2):
    physical = washed_ms2["physical_component_mol"]
    charges = washed_ms2["physical_component_charge"]
    assert (charges["C"], charges["B"], charges["S"]) == (-2, -1, -2)
    result = charge_record(physical, charges)
    assert abs(result["relative"]) < CLOSURE_RTOL
    assert result["eq_h"] == pytest.approx(-4.97e-11, abs=1e-12)
    assert charge_record(
        washed_ms2["aqueous_species_mol"], washed_ms2["aqueous_species_charge"]
    )["eq_h"] == pytest.approx(result["eq_h"], abs=1e-12)
    with pytest.raises(ValueError, match="Missing component charges"):
        charge_record(physical)
    wrong = ASSAY_CHARGE | {"C": 0, "S": 0}
    assert charge_record(physical, wrong)["relative"] == pytest.approx(
        0.03904, abs=5e-6
    )
    with pytest.raises(ValueError, match="electroneutral"):
        split_washed(washed_ms2 | {"physical_component_charge": wrong}, 0.4)


@pytest.mark.component
@pytest.mark.parametrize("raw_l_h", [1234.5, 100000])
def test_whole_water_hourly_purchases(washed_ms2, monkeypatch, raw_l_h):
    monkeypatch.setattr(softening, "soften_water", lambda *args, **kwargs: washed_ms2)
    handoff = softening.softened_handoff(
        BrineFeed.from_site("MS2"),
        raw_l_h,
        service_fraction=0.4,
        period_h=8,
    )
    sx, service = handoff.liquid, handoff.side_streams["water_service"]
    for e, n in washed_ms2["physical_component_mol"].items():
        assert sx.mol_h[e] == pytest.approx(n * 0.6 * raw_l_h, rel=CLOSURE_RTOL)
        assert (sx.mol_h[e] + service.mol_h[e]) / raw_l_h == pytest.approx(
            n, rel=CLOSURE_RTOL
        )
    assert sx.mol_l["Li"] == pytest.approx(
        washed_ms2["aqueous_mol"]["Li"] / washed_ms2["feed_l"]
    )
    assert sx.water_kg_h == pytest.approx(
        washed_ms2["aqueous_species_mol"]["H2O"] * 0.018016 * 0.6 * raw_l_h
    )
    assert abs(sx.record()["charge"]["relative"]) < CLOSURE_RTOL
    assert handoff.inlet_record()["assay_to_model_adjustments_mol_h"][
        "Li"
    ] == pytest.approx(sx.mol_h["Li"] - handoff.closure.reported_mol_l["Li"] * raw_l_h)
    chemical = washed_ms2["reagent_mol"]
    expected = {
        "softening_NaOH": chemical["NaOH"] * 0.039997,
        "softening_Na2CO3": chemical["Na2CO3"] * 0.105988,
        "softening_HCl31": chemical["HCl"] * 0.036461 / 0.31,
        "softening_sludge": washed_ms2["dry_sludge_kg"] + washed_ms2["cake_liquor_kg"],
    }
    purchases, wash = plant_duties.conditioning_purchases(handoff)
    assert {k: value(p.rate) / raw_l_h for k, p in purchases.items()} == pytest.approx(
        expected
    )
    assert wash == pytest.approx(
        washed_ms2["wash_water_mol"] * 0.018016 * raw_l_h / 1000
    )
    accounts = handoff.treatment_accounts
    ledger = accounts["water_service"]
    host = replace(
        handoff,
        treatment_accounts=accounts
        | {"water_service": ledger | {"treatment_payer": "host"}},
    )
    assert plant_duties.conditioning_purchases(host) == ({}, 0)
    del ledger["gross_treatment_kg"]["sludge"]
    with pytest.raises(ValueError, match="whole-water"):
        plant_duties.conditioning_purchases(handoff)


@pytest.mark.unit
def test_purchase_collisions():
    for name in ("purchased_power", "purchased_heat", "purchased_water"):
        for owner in range(3):
            sources = [{}, {}, {}]
            sources[owner][name] = None
            with pytest.raises(ValueError, match=name):
                plant_duties.merge_purchases(*sources)
    for left, right in ((0, 1), (0, 2), (1, 2)):
        sources = [{}, {}, {}]
        sources[left]["softening_sludge"] = sources[right]["softening_sludge"] = None
        with pytest.raises(ValueError, match="softening_sludge"):
            plant_duties.merge_purchases(*sources)


@pytest.mark.unit
def test_softening_specificity_and_credit_period():
    assert softening.softening_prices({"NaOH": 0.570})["softening_NaOH"] == 0.570
    assert (
        softening.softening_prices({"NaOH": 0.570, "softening_NaOH": 0})[
            "softening_NaOH"
        ]
        == 0
    )
    for period in (8, 16):
        service = dict(
            period_h=period,
            water_service_m3=10 * period,
            qualified_m3=10 * period,
            requested_eligible_offtake_m3=15 * period,
            credited_m3=10 * period,
            unit_value_usd_m3=2,
            credit_usd=20 * period,
            receiving_use_qualification=dict(
                passed=True, receiving_use="wash", quality_evidence="assay"
            ),
        )
        handoff = SimpleNamespace(
            conditioning_operations=("softening",),
            treatment_accounts={"water_service": service},
            side_streams={"water_service": SimpleNamespace(volume_l_h=10000)},
        )
        assert plant_duties.water_credit_usd_h(handoff) == 20
        service["receiving_use_qualification"] = None
        with pytest.raises(ValueError, match="credit"):
            plant_duties.water_credit_usd_h(handoff)
        service.update(qualified_m3=0, credited_m3=0, credit_usd=0)
        assert plant_duties.water_credit_usd_h(handoff) == 0
