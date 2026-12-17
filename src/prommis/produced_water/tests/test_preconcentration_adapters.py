#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Native unit replays and independent accounting controls."""

import subprocess
import sys
from dataclasses import replace

import pytest

from prommis.produced_water.process import preconcentration as pc
from prommis.produced_water.process.preconcentration_screening import (
    MASS_G_MOL,
    CarbonateBasis,
    Liquid,
)
from prommis.produced_water.process.routes import MaterialApplicabilityError
from prommis.produced_water.process.waters import BrineFeed


def test_optional_dependency_dispatch(monkeypatch):
    def missing_watertap(name):
        assert name == "watertap"
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(pc, "import_module", missing_watertap)
    for run in (pc.replay_nf, pc.replay_ro):
        with pytest.raises(pc.StageStop) as exc:
            run()
        assert exc.value.disposition == "missing_dependency"
    assert pc.balances(brine(), brine())["passed"]


def test_import_and_mvr_without_optional_packages():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

for package in ("watertap", "reaktoro", "epcsaft", "epcsaft_pse"):
    sys.modules[package] = None

from prommis.produced_water.process.pitzer_scaling import ScalingScreen
from prommis.produced_water.process.preconcentration import StageStop, mvr, replay_nf, replay_ro
from prommis.produced_water.process.preconcentration_screening import CarbonateBasis, Liquid

liquid = Liquid(
    "brine", {"H2O": 55.5, "Ca": 0.002, "Ba": 0.001, "SO4": 0.003},
    1, "specified volume", 60, 20000, CarbonateBasis("unavailable", 6.2, "imposed"),
    "specified inventory",
)
record = mvr(liquid, evaporation_kg_h=0.5, product_density_kg_l=1.03).record(ScalingScreen())
assert record["closure"]["passed"]
assert record["scaling"]["disposition"] == "data_limited"
for state in record["scaling"]["states"]:
    assert state["diagnostics"]["disposition"] == "missing_dependency"
    assert state["phases"]["Barite"]["si"] is None

for replay in (replay_nf, replay_ro):
    try:
        replay()
    except StageStop as exc:
        assert exc.disposition == "missing_dependency"
    else:
        raise AssertionError("Unexpected membrane replay without WaterTAP")
""",
        ],
        check=True,
    )


def test_native_nf():
    pytest.importorskip("watertap")
    nf = pc.replay_nf()
    assert nf.details["feed_pressure_pa"] == pytest.approx(1076920.5812393905, rel=1e-5)
    assert nf.details["area_m2"] == pytest.approx(999.9990553265868, rel=1e-5)
    assert nf.details["recovery"] == pytest.approx(0.949999989334488, rel=1e-5)
    assert nf.details["rejection_li"] == pytest.approx(0.01797218846339098, rel=1e-5)
    assert nf.feed.mol_h["Mg"] / nf.feed.mol_h["Li"] * 0.0069 / 0.024 == pytest.approx(
        0.5077446970643547, rel=1e-5
    )
    assert nf.forward.mol_h["Mg"] / nf.forward.mol_h[
        "Li"
    ] * 0.0069 / 0.024 == pytest.approx(0.49851171341975153, rel=1e-5)
    assert nf.forward.name == "NF permeate"
    assert nf.side.name == "NF reject"
    assert nf.utilities["pump_electric_kw"] > 0
    closure = pc.balances(nf.feed, nf.forward, nf.side)
    assert closure["passed"] and closure["nonnegative"]
    assert abs(closure["mass"]["kg_h"]) < 1e-6
    assert [state.name for state in nf.limiting_liquids] == [
        "NF inlet interface",
        "NF outlet interface",
    ]


def test_native_ro_free_chloride_and_specification_validation():
    pytest.importorskip("watertap")
    with pytest.raises(pc.StageStop) as rejected:
        pc.replay_ro(fixed_chloride=3.5e-8)
    assert rejected.value.disposition == "invalid_specification"
    assert rejected.value.details == {"dof": -1, "initialized": False}
    # This is a numerical reference interval centered on the owning solution.
    # No membrane-specific Li/brine interval is asserted for the reference.
    config = replace(pc.RO_REFERENCE, chloride_range_m_s=(3.5e-8, 3.7e-8))
    ro = pc.replay_ro(config)
    assert ro.details["dof_before_initialize"] == ro.details["dof_before_solve"] == 0
    assert (
        ro.details["native_permeate_electroneutrality"]
        and not ro.details["chloride_fixed"]
    )
    assert ro.details["chloride_permeability_m_s"] == pytest.approx(3.57e-8, rel=0.01)
    assert ro.details["watertap_chloride_bounds_m_s"] == (1e-11, 1e-5)
    assert ro.details["within_watertap_range"] and ro.details["within_membrane_range"]
    assert min(ro.details["net_driving_pressure_pa"].values()) > 0
    assert ro.forward.name == "RO retentate" and ro.side.name == "RO permeate"
    for stream in (ro.feed, ro.forward, ro.side):
        assert stream.component_charge == {
            "H2O": 0,
            "Na": 1,
            "Cl": -1,
            "Ca": 2,
            "SO4": -2,
        }
    # Reference feed is 1000 kg/h before the dependent chloride adjustment.
    for ion, kg_h in (("Na", 11.122), ("Ca", 0.382), ("SO4", 2.136)):
        for streams in ((ro.feed,), (ro.forward, ro.side)):
            assert sum(
                s.mol_h[ion] * s.mass_g_mol(ion) / 1000 for s in streams
            ) == pytest.approx(kg_h, rel=pc.CLOSURE_RTOL)
    closure = pc.balances(ro.feed, ro.forward, ro.side)
    assert closure["passed"] and closure["nonnegative"]
    assert abs(closure["charge"]["RO permeate"]["eq_h"]) < 1e-8
    assert abs(closure["mass"]["kg_h"]) < 1e-6


def brine():
    return Liquid(
        "complete synthetic brine",
        {
            "H2O": 55.5,
            "Li": 0.02,
            "Na": 0.10,
            "Ca": 0.001,
            "Mg": 0.002,
            "Ba": 1e-8,
            "SO4": 1e-5,
            "Cl": 0.12598002,
            "CO2": 1e-4,
        },
        1.0,
        "specified volume",
        60,
        20000,
        CarbonateBasis("dic", 5.77, "imposed"),
        "independent brine split fixture",
    )


def test_mvr_independent_split_zero_and_inadmissible_target():
    feed = brine()
    native = pc.mvr(feed, evaporation_kg_h=0.5, product_density_kg_l=1.03)
    assert native.side.water_kg_h == pytest.approx(0.5)
    assert native.forward.water_kg_h == pytest.approx(0.499888)
    solute_kg_h = sum(
        n * MASS_G_MOL[e] / 1000 for e, n in feed.mol_h.items() if e != pc.WATER
    )
    assert native.forward.volume_l_h == pytest.approx((0.499888 + solute_kg_h) / 1.03)
    assert native.forward.mol_h["Li"] == 0.02
    assert native.forward.mol_h["CO2"] == 1e-4
    assert native.utilities["reference_electric_kw"] == pytest.approx(0.01321)
    closure = pc.balances(feed, native.forward, native.side)
    assert closure["passed"] and closure["nonnegative"]
    assert closure["mass"]["kg_h"] == pytest.approx(0, abs=1e-12)
    for ion, n in feed.mol_h.items():
        if ion != pc.WATER:
            assert native.forward.mol_h[ion] == n
            assert native.side.mol_h[ion] == 0
    zero = pc.mvr(feed, evaporation_kg_h=0, product_density_kg_l=feed.mass_kg_h)
    assert zero.side.water_kg_h == 0
    assert zero.forward.mol_h == feed.mol_h
    assert zero.forward.volume_l_h == pytest.approx(feed.volume_l_h)
    for inadmissible in (-0.1, feed.water_kg_h):
        with pytest.raises(pc.StageStop) as exc:
            pc.mvr(feed, evaporation_kg_h=inadmissible, product_density_kg_l=1.03)
        assert exc.value.disposition == "outside_domain"


@pytest.mark.parametrize(
    "water,expected", [(None, "data_limited"), (0, "outside_domain")]
)
def test_mvr_missing_water_is_distinct_from_known_zero_water(water, expected):
    feed = brine()
    amounts = {e: n for e, n in feed.mol_h.items() if e != pc.WATER}
    if water is not None:
        amounts[pc.WATER] = water
    with pytest.raises(pc.StageStop) as exc:
        pc.mvr(
            replace(feed, mol_h=amounts), evaporation_kg_h=0, product_density_kg_l=1.03
        )
    assert exc.value.disposition == expected


def _split(inlet, config):
    def outlet(name, fraction):
        return replace(
            inlet,
            name=name,
            mol_h={e: fraction * n for e, n in inlet.mol_h.items()},
            volume_l_h=fraction * inlet.volume_l_h,
        )

    return pc.Stage(
        config.stages[0],
        inlet,
        outlet("permeate", 0.6),
        outlet("reject", 0.4),
        {},
        "supported",
        {},
        (replace(inlet, name="interface"),),
    )


@pytest.mark.parametrize("raw_l_h", (1234.5, 100000))
def test_live_train_delivery_and_no_failed_predecessor_bypass(raw_l_h):
    assay = BrineFeed(
        "chloride",
        {"Li": 694.1, "Na": 22989.8, "Mg": 0, "Ca": 0, "SO4": 0, "Ba": 0},
        water_kg_per_l=0.95,
    )
    conditions = dict(
        temperature_c=25,
        pressure_pa=101325,
        carbonate=CarbonateBasis("unavailable", 6, "imposed"),
        delivery=True,
    )
    config = pc.TrainConfiguration("NF split", ("NF",))
    handoff = pc.run_train(
        assay, raw_l_h, config, stage_builders={"NF": _split}, **conditions
    )
    assert handoff.raw_l_h == raw_l_h and handoff.source is assay
    assert handoff.conditioning_operations == ("NF",)
    assert handoff.liquid.volume_l_h == pytest.approx(0.6 * raw_l_h)
    assert handoff.liquid.mol_h["Li"] == pytest.approx(0.06 * raw_l_h)
    assert handoff.liquid.mol_l["Li"] == pytest.approx(0.1)
    assert handoff.side_streams["reject"].water_kg_h == pytest.approx(0.38 * raw_l_h)
    (record,) = handoff.qualification_findings
    assert record["closure"]["passed"]
    assert record["scaling"]["states"][0]["phases"]["Gypsum"]["si"] is None

    def rejected(feed, config):
        raise pc.StageStop(
            "outside_domain", "Nonpositive net driving pressure", ndp_pa=-78372
        )

    def unexpected(*args):
        pytest.fail("RO ran after a rejected NF stage")

    with pytest.raises(MaterialApplicabilityError) as failure:
        pc.run_train(
            assay,
            raw_l_h,
            replace(config, stages=("NF", "RO")),
            stage_builders={"NF": rejected, "RO": unexpected},
            **conditions
        )
    assessment = failure.value.applicability
    assert assessment.operation == "NF" and assessment.actual["ndp_pa"] == -78372
    assert assessment.partial_result["handoff"].liquid.volume_l_h == raw_l_h
    assert assessment.disposition == "outside_domain"


def test_conditional_mvr_retains_split_without_delivery():
    assay = BrineFeed.from_site("MS2")
    config = pc.TrainConfiguration(
        "single effect",
        ("MVR",),
        0.5,
        1.15,
        60,
        20000,
        CarbonateBasis("unavailable", None, "not measured"),
    )
    with pytest.raises(MaterialApplicabilityError) as failure:
        pc.run_train(
            assay,
            10,
            config,
            temperature_c=25,
            pressure_pa=101325,
            carbonate=CarbonateBasis.from_assay(assay),
            delivery=True,
        )
    assessment = failure.value.applicability
    assert assessment.operation == "MVR" and assessment.disposition == "data_limited"
    assert assessment.partial_result["balance"]["passed"]
    handoff = assessment.partial_result["handoff"]
    assert handoff.side_streams["MVR vapor"].water_kg_h == pytest.approx(0.5)
