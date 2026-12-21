#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Integration tests for the recovery route's material and cost interfaces."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pyomo.environ as pe

import numpy as np
import pytest

from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.extraction import d2ehdtpa_buphen_accounts as accounts
from prommis.produced_water.process import costing, feeds, waters
from prommis.produced_water.process.routes import (
    Equipment,
    FirstFill,
    LiquorState,
    MaterialApplicabilityError,
    Purchase,
    RecoveryBuild,
    RecoveryCosting,
    RouteAdmission,
    RouteApplicability,
    RouteProjection,
    UtilityDuty,
)
from prommis.produced_water.process.whole_process import connect_cleanup, qualify_liquor

U = pe.units
V = pe.value
WATER = waters.WATER_MOLAR_MASS_KG


class SyntheticRecovery:
    """A supported chloride liquor, one purchased reagent and a priced initial charge."""

    name = "Synthetic recovery"
    required_analytes = ("Li", "Na")

    def __init__(self):
        self.calls = []

    def project(self, feed):
        mol = feed.to_raw_feed()["mol"]
        return RouteProjection(
            self.name,
            "mol per raw litre",
            mol,
            None,
            mol,
            {},
            {},
            (),
            (),
            {},
            "nominal water",
            {},
            7.0,
            "fixture",
            (),
        )

    def screen(self, feed):
        return RouteApplicability(
            self.name,
            feed.name,
            "inside_domain",
            (),
            (),
            (),
            (),
            {},
            waters.charge_closure(feed),
            self.project(feed),
            {},
        )

    def admit(self, handoff):
        assessment = self.screen(handoff.source)
        return RouteAdmission(
            handoff,
            assessment,
            {"loading": 0.05},
            {"temperature_k": 298.15},
            ("synthetic chloride",),
            {"delivered_l_h": handoff.liquid.volume_l_h},
        )

    def build(self, model, feed, *, raw_l_h=None, square=False, square_solver=None):
        if isinstance(feed, RouteAdmission):
            feed.require_current(self)
            raw_l_h = feed.raw_l_h
            assessment = feed.applicability
            loading = feed.recipe["loading"]
            feed = feed.handoff.source
        else:
            assessment = self.screen(feed)
            loading = 0.05
        self.calls.append((model, feed, raw_l_h, square, square_solver))
        model.fixture_loading = pe.Var(initialize=loading)
        model.fixture_loading.fix()
        model.fixture_hcl_kg_h = pe.Param(initialize=20, mutable=True)
        model.fixture_power_kw = pe.Param(initialize=7, mutable=True)
        liquor = LiquorState(
            0.10 / WATER * raw_l_h,
            {
                "Li": model.fixture_loading * raw_l_h,
                "Na": 0.09 * raw_l_h,
                "Cl": (model.fixture_loading + 0.09) * raw_l_h,
                "H": 0.0,
            },
            0.10 * raw_l_h / 1000,
            298.15,
            101325,
            raw_l_h,
            "chloride liquor",
            ("Mg", "Ca", "Sr", "C", "K"),
        )
        return RecoveryBuild(
            applicability=assessment,
            liquor=liquor,
            controls={"fixture_loading": model.fixture_loading},
            duties={"power": UtilityDuty(model.fixture_power_kw, U.kW)},
            costing=RecoveryCosting(
                equipment={"fixture_conveyor": Equipment("8.5", 250 * U.kg / U.hr, 2)},
                purchases={
                    "HCl": Purchase(
                        model.fixture_hcl_kg_h * U.kg / U.hr, 0.10 * U.USD_2023 / U.kg
                    )
                },
                first_fill={"initial reagent": FirstFill(120, 4.8)},
                working_volumes_m3={"fixture storage": 0.12},
            ),
        )


@pytest.mark.unit
def test_custom_recovery_uses_raw_throughput_after_conditioning():
    feed = plant.BrineFeed.from_site()
    route = SyntheticRecovery()
    handoff = SimpleNamespace(
        source=feed, raw_l_h=200, liquid=SimpleNamespace(volume_l_h=100)
    )
    (assessment,) = plant.screen_routes(feed, (route,))
    admission = route.admit(handoff)
    assert admission.applicability == assessment
    model = pe.ConcreteModel()
    result = route.build(model, admission)
    assert result.liquor.raw_l_h == 200
    assert V(result.liquor.species_mol_h["Li"]) == pytest.approx(10)
    handoff.liquid.volume_l_h = 90
    with pytest.raises(MaterialApplicabilityError, match="stale"):
        route.build(pe.ConcreteModel(), admission)


@pytest.mark.unit
def test_d2_numpy_capacity():
    route = feeds.D2Route()
    handoff = route.prepare_handoff(plant.BrineFeed.from_site(), np.int64(100))
    admission = route.admit(replace(handoff, raw_l_h=np.int64(100)))
    assert admission.raw_l_h == 100.0
    assert isinstance(admission.raw_l_h, float)


@pytest.mark.unit
def test_d2_admission_requires_qualified_delivery():
    route = feeds.D2Route()
    feed = plant.BrineFeed.from_site()
    handoff = route.prepare_handoff(feed, 1234.5)
    liquid = handoff.liquid
    for rate in (None, 0, -1, float("nan"), float("inf"), True):
        with pytest.raises(MaterialApplicabilityError, match="raw_l_h"):
            route.admit(replace(handoff, raw_l_h=rate))
    with pytest.raises(MaterialApplicabilityError, match="raw_l_h"):
        route.admit(SimpleNamespace(source=feed, liquid=liquid))
    with pytest.raises(MaterialApplicabilityError, match="missing raw assay"):
        route.admit(object())
    unknown = replace(feed, ions_mg_l=dict(feed.ions_mg_l, unknown=1))
    with pytest.raises(MaterialApplicabilityError, match="unknown"):
        route.admit(replace(handoff, source=unknown))
    for change in (
        {"volume_l_h": 1234.0},
        {"mol_h": dict(liquid.mol_h, Li=0)},
        {"component_charge": dict(liquid.component_charge, Ca=1)},
        {
            "component_charge": {
                k: v for k, v in liquid.component_charge.items() if k != "H2O"
            }
        },
        {"charge_basis": "speciated solution"},
        {"temperature_c": 30},
        {"pressure_pa": 110000},
    ):
        altered = replace(handoff, liquid=replace(liquid, **change))
        with pytest.raises(MaterialApplicabilityError) as caught:
            route.admit(altered)
        refusal = caught.value.applicability
        assert refusal.operation == "admit" and refusal.disposition == "outside_domain"
        assert refusal.actual != refusal.limit
        assert refusal.units and refusal.basis and refusal.evidence
        assert refusal.partial_result is altered


@pytest.mark.unit
def test_d2_rechecks_admission_before_build():
    route = feeds.D2Route()
    handoff = route.prepare_handoff(plant.BrineFeed.from_site(), 1000)
    admission = route.admit(handoff)
    model = pe.ConcreteModel()
    for altered in (
        replace(admission, recipe=dict(admission.recipe, S=0)),
        replace(admission, evidence_ids=()),
        replace(admission, accepted_inputs={}),
        replace(admission, handoff=route.prepare_handoff(handoff.source, 2000)),
        replace(
            admission,
            applicability=replace(admission.applicability, disposition="data_limited"),
        ),
        replace(
            admission,
            applicability=replace(
                admission.applicability, execution_reason="boundary_undecided"
            ),
        ),
    ):
        with pytest.raises(MaterialApplicabilityError):
            route.build(model, altered)
    with pytest.raises(MaterialApplicabilityError):
        replace(route, stages=3).build(model, admission)
    handoff.liquid.mol_h["Li"] *= 0.5
    with pytest.raises(MaterialApplicabilityError):
        route.build(model, admission)
    assert not model.component_map()


@pytest.mark.component
def test_d2_admission_matches_public_mars_hill_replay():
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    route = feeds.D2Route(replay_mars_hill=True)
    feed = plant.BrineFeed.from_site()
    default = plant.build_upstream()
    explicit = plant.build_upstream(route=route)
    assert default.recovery.applicability == explicit.recovery.applicability
    admission = route.admit(route.prepare_handoff(feed, 1_000_000))
    direct = route.build(pe.ConcreteModel(), admission)
    assert direct.applicability == default.recovery.applicability
    for element, flow in default.recovery.liquor.species_mol_h.items():
        assert V(explicit.recovery.liquor.species_mol_h[element]) == pytest.approx(
            V(flow)
        )
        assert (
            direct.liquor.species_mol_h[element]
            is direct.liquor_port.flow_mol_comp[0, element]
        )
    assert direct.liquor.water_mol_h is direct.liquor_port.flow_mol_comp[0, "H2O"]


@pytest.mark.component
@pytest.mark.parametrize(
    ("builder", "capacity"), [(plant.build_upstream, 100), (plant.build, 1000)]
)
def test_route_composition_and_costs(builder, capacity):
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    model, route = pe.ConcreteModel(), SyntheticRecovery()
    feed = plant.BrineFeed.from_site()
    assert builder(model, brine=feed, route=route, capacity_m3_h=capacity) is model
    assert route.calls == [(model, feed, capacity * 1000, False, None)]
    fs = model.fs
    assert not hasattr(model, "case")
    assert not any(
        fs.component(n) is not None
        for n in ("strip", "stages", "organic_recycle", "feed_mixer")
    )
    assert model.recovery.carbonation_start is None
    assert model.route_applicability is model.recovery.applicability
    assert model.route_applicability.route == route.name
    assert model.operating_controls["fixture_loading"] is model.fixture_loading
    assert len(model.operating_controls) == (7 if builder is plant.build else 1)

    receiver = fs.cleanup.mixer.strip_liquor_state[0].flow_mol_comp
    for element, liquid in model.recovery.liquor.species_mol_h.items():
        if element != "H":
            assert V(receiver[element]) * capacity * 1000 == pytest.approx(V(liquid))
    assert V(model.recovery.liquor.species_mol_h["Li"]) == capacity * 50
    assert V(receiver["H2O"]) == pytest.approx(0.10 / WATER)
    assert V(model.recovery.liquor.water_mol_h) == pytest.approx(
        0.10 / WATER * capacity * 1000
    )
    inputs = model.plant_inputs
    assert inputs["crude_gate_costing_basis"] == "wet_cake_separation"
    assert inputs["crude_dryer"] is inputs["dryer_configuration"] is None
    assert "product_bin" not in inputs["equipment"]
    assert V(fs.plant_rates.purchased_heat[0]) == pytest.approx(
        V(fs.plant_carbonation_heater.size)
    )
    cake = model.upstream_cake
    assert V(fs.plant_product_conveyor.size) == pytest.approx(
        V(cake.dry_lce_kg_h + cake.entrained_water_kg_h)
    )
    assert V(cake.entrained_water_kg_h / cake.dry_lce_kg_h) == pytest.approx(
        0.105 / 0.895
    )
    assert V(fs.plant_fixture_conveyor.size) == 250
    # Account 8.5 rates each conveyor at 7,822 USD_2016 at 11 short ton/h.
    rated_ton_h = V(U.convert(250 * U.kg / U.hr, U.ton / U.hr))
    expected_bec = 2 * 7822 * (rated_ton_h / 11) ** 0.5491 * U.USD_2016
    assert V(
        U.convert(
            fs.plant_fixture_conveyor.costing.bare_erected_cost["8.5"], U.USD_2023
        )
    ) == pytest.approx(V(U.convert(expected_bec, U.USD_2023)))
    assert "BuPhen" not in model.plant_inputs["purchases"]
    assert "D2EHDTPA" not in model.plant_inputs["purchases"]
    assert V(
        U.convert(fs.plant_costing.additional_chemicals_cost, U.USD_2023)
    ) == pytest.approx(576)
    assert model.plant_inputs["fill_volume_m3"] == {"fixture storage": 0.12}
    pc = fs.plant_costing
    hours = model.plant_inputs["operating_hours"]

    def annual(amount):
        return V(U.convert(amount * pc.capacity_factor, U.USD_2023 / U.year))

    assert annual(pc.variable_operating_costs[0, "HCl"]) == pytest.approx(
        20 * 0.10 * hours
    )
    assert list(pc.chemicals_list).count("HCl") == 1
    assert V(pc.additional_chemicals_cost) > 0
    power = V(fs.plant_rates.purchased_power[0])
    model.fixture_power_kw.set_value(0)
    assert power - V(fs.plant_rates.purchased_power[0]) == pytest.approx(7)
    model.fixture_power_kw.set_value(7)
    gate = V(pc.cost_of_production)
    dry_rate = (
        V(fs.carbonation.product_mol) * capacity * 1000 * costing.CARBONATE_KG_MOL
    )
    assert V(fs.crude_kg_h) == pytest.approx(dry_rate)
    production = dry_rate * hours
    if builder is plant.build:
        assert V(fs.hot_wash.entrained_water_kg_h[0]) == pytest.approx(
            V(model.upstream_cake.entrained_water_kg_h)
        )
        assert V(fs.finishing_feed_t_y) == pytest.approx(production / 1000)
        # Normalize gate dollars by total incoming LCE, including dissolved Li.
        cake = model.finishing_cake
        gate_lce = (
            dry_rate
            + V(cake.entrained_water_kg_h * cake.mother_mol_kg["Li"])
            * costing.CARBONATE_KG_MOL
            / 2
        )
        gate_ratio = dry_rate / gate_lce
        assert V(fs.finishing_gate_usd_t) == pytest.approx(gate * 1000 * gate_ratio)
        delivered = V(model.obj)
        plant.add_costing(model)
        summary = plant.costing_summary(model, {})
        assert not {"buphen_vom_usd_t", "buphen_kg_per_t"}.intersection(summary)
        assert summary["total_usd_t"] is None
        assert summary["withheld_reason"] == "unreconciled annual accounts"
    model.fixture_hcl_kg_h.set_value(25)
    costing._initialize_plant_om(pc)
    assert annual(pc.variable_operating_costs[0, "HCl"]) == pytest.approx(
        25 * 0.10 * hours
    )
    delta_gate = (25 - 20) * 0.10 * hours * 1.20 / production
    assert V(pc.cost_of_production) - gate == pytest.approx(delta_gate)
    if builder is plant.build:
        assert V(fs.finishing_gate_usd_t) - gate * 1000 * gate_ratio == pytest.approx(
            delta_gate * 1000 * gate_ratio
        )
        assert V(model.obj) - delivered == pytest.approx(
            delta_gate * V(fs.crude_kg_h / fs.decarbonation.cake.lce_kg_h)
        )


@pytest.mark.component
@pytest.mark.parametrize("payer", ["project", "host"])
def test_net_service_credit(monkeypatch, payer):
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    from prommis.produced_water.process import softening

    # The recovery fixture receives 90 m3/h. The other 10 m3/h qualify
    # for reuse against a request for 120 m3 over an eight-hour period.
    washed = dict(
        reagent_mol={"NaOH": 0.001, "Na2CO3": 0, "HCl": 0},
        wet_sludge_kg=0,
        wash_water_mol=0,
    )
    masses = softening.softening_masses(washed)
    prices = softening.softening_prices()
    service = dict(
        period_h=8,
        gross_treatment_kg={k: n * 800000 for k, n in masses.items()},
        treatment_prices_usd_kg=prices,
        gross_treatment_usd=800000
        * masses["softening_NaOH"]
        * prices["softening_NaOH"],
        wash_water_mol=0,
        treatment_payer=payer,
        receiving_use_qualification=dict(
            passed=True, receiving_use="wash", quality_evidence="assay"
        ),
        water_service_m3=80,
        qualified_m3=80,
        requested_eligible_offtake_m3=120,
        credited_m3=80,
        unit_value_usd_m3=2,
        credit_usd=160,
    )

    def conditioned(feed, raw_l_h, **options):
        return SimpleNamespace(
            source=feed,
            raw_l_h=raw_l_h,
            liquid=SimpleNamespace(volume_l_h=90000),
            side_streams={"water_service": SimpleNamespace(volume_l_h=10000)},
            conditioning_operations=("softening",),
            treatment_accounts={
                "washed": washed,
                "allocation": {},
                "water_service": service,
            },
        )

    monkeypatch.setattr(plant, "condition_feed", conditioned)
    model = plant.build(
        route=SyntheticRecovery(),
        capacity_m3_h=100,
        conditioning="softening",
        objective_inputs={"operating_hours": 4250},
    )
    plant.add_costing(model)
    fs = model.fs
    assert ("softening_NaOH" in model.plant_inputs["purchases"]) == (payer == "project")
    credit = 4250 * 10 * 2
    gross = V(
        fs.plant_costing.annual_cost_usd_y + fs.finishing_costing.annual_cost_usd_y
    )
    assert V(fs.delivered_cost_usd_y) == pytest.approx(gross - credit, abs=1e-6, rel=0)
    summary = plant.costing_summary(model, {})
    assert summary["gross_vom_usd_t"] - summary["vom_usd_t"] == pytest.approx(
        credit / V(fs.finished_t_y)
    )


@pytest.mark.unit
def test_recovery_adapter_requires_potassium_evidence():
    model = pe.ConcreteModel()
    model.fs = pe.Block()
    route = SyntheticRecovery()
    recovery = route.build(
        model,
        plant.BrineFeed.from_site(),
        raw_l_h=100_000,
        square=True,
        square_solver=None,
    )
    liquor = replace(recovery.liquor, absent_species=("Mg", "Ca", "Sr", "C"))
    assumptions = {"concentrate_li_mol_kg": 1}
    assert qualify_liquor(liquor, assumptions).disposition == "data_limited"
    with pytest.raises(MaterialApplicabilityError) as caught:
        connect_cleanup(model.fs, replace(recovery, liquor=liquor), assumptions)
    assessment = caught.value.applicability
    assert assessment.disposition == "data_limited"
    assert assessment.missing_analytes == ("K",)


@pytest.mark.component
def test_finishing_residual_normalizes_only_at_integrated_report():
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    from prommis.produced_water.finishing.finishing import failed_checks

    changes = {}
    for capacity in (100, 1000):
        model = plant.build(route=SyntheticRecovery(), capacity_m3_h=capacity)
        report = model.report_solution
        captured = []

        def capture(log):
            captured.append(log)
            return report(log)

        model.report_solution = capture
        plant.set_operating_conditions(model)
        plant.set_scaling(model)
        plant.initialize_system(model)
        plant.solve_system(model)
        (log,) = captured
        _, _, before = report(log)
        sodium = model.fs.product_handling.impurity_kg_h[0, "Na"]
        sodium.set_value(V(sodium) + 0.02299)
        row, _, after = report(log)
        assert after["finishing_loop_mol_h"]["Na"] - before["finishing_loop_mol_h"][
            "Na"
        ] == pytest.approx(1)
        assert after["finishing_loop_mass_g_h"] - before[
            "finishing_loop_mass_g_h"
        ] == pytest.approx(22.99)
        changes[capacity] = (
            after["finishing_loop_mol_per_raw_l"]["Na"]
            - before["finishing_loop_mol_per_raw_l"]["Na"],
            after["finishing_loop_mass_g_per_raw_l"]
            - before["finishing_loop_mass_g_per_raw_l"],
        )
        assert changes[capacity] == pytest.approx(
            (1 / (1000 * capacity), 22.99 / (1000 * capacity))
        )
        assert set(failed_checks(row, after)) >= {
            "finishing loop element balance",
            "finishing loop mass balance",
        }
    assert changes[100][0] == pytest.approx(10 * changes[1000][0])
    assert changes[100][1] == pytest.approx(10 * changes[1000][1])


@pytest.mark.component
@pytest.mark.parametrize("missing", [(), ("Mg",), ("Ca", "Sr")])
def test_custom_liquor_and_supported_ions_without_replay(monkeypatch, missing):
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    forbid_mars_hill_results(monkeypatch)
    site = plant.BrineFeed.from_site()
    feed = replace(
        site,
        name="Measured water",
        water_kg_per_l=0.95,
        ions_mg_l=site.ions_mg_l | dict.fromkeys(missing, 0.0),
    )
    builder = plant.build_upstream if missing else plant.build
    model = builder(brine=feed, route=feeds.D2Route(physical_water=True))
    fs = model.fs
    recovery = model.recovery
    projection = recovery.applicability.projection
    assert model.case.physical_feed["raw_brine"]["assay"] is feed
    assert model.case.physical_feed["route_projection"] is projection
    assert recovery.applicability.closure == waters.charge_closure(feed)
    assert projection.feed_water_mol_l == pytest.approx(0.95 / WATER)
    assert V(fs.feed_mixer.raw_brine_state[0].flow_mol_comp["water"]) == pytest.approx(
        0.95 / WATER
    )
    receiver = fs.cleanup.mixer.strip_liquor_state[0].flow_mol_comp
    for key in ("H2O", "Cl", "Li", "Na", "Mg", "Ca", "Sr"):
        amount = (
            recovery.liquor.water_mol_h
            if key == "H2O"
            else recovery.liquor.species_mol_h.get(key, 0)
        )
        assert V(receiver[key]) == pytest.approx(
            V(amount) / recovery.liquor.raw_l_h, rel=1e-8, abs=1e-12
        )
    assert V(fs.cleanup.unconsumed_hcl_mol) == pytest.approx(
        V(recovery.liquor.species_mol_h["H"]) / recovery.liquor.raw_l_h, rel=1e-8
    )
    assert V(receiver["Li"]) > 0
    assert V(receiver["Mg"]) > 0 if "Mg" not in missing else "Mg" not in fs.strip.metals
    assert V(receiver["Ca"]) > 0 if "Ca" not in missing else "Ca" not in fs.strip.metals
    if "Sr" in missing:
        assert "Sr" not in projection.lumped
    check_solvent_purchases(model)
    check_d2_aqueous_balance(model)
    # A change upstream reaches the cleanup equation without copying the value.
    li = fs.strip.metals["Li"]
    ion = fs.strip.aqueous_out["lithium-cation"]
    before = V(li)
    ion.set_value(before * 1.02)
    assert V(recovery.liquor.species_mol_h["Li"]) == pytest.approx(
        before * 1.02 * recovery.liquor.raw_l_h
    )
    assert V(fs.cleanup.strip_liquor["Li"].body) == pytest.approx(-before * 0.02)


def forbid_mars_hill_results(monkeypatch):
    original = Path.open

    def open_input(path, *args, **kwargs):
        assert path.name != "mars_hill_design_record.json"
        assert "/results/full_process/" not in path.as_posix()
        assert path.name != "five_water_battery_grade.csv"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_input)


@pytest.mark.component
def test_held_route_retains_strontium_without_figiel_packet(monkeypatch):
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    # Held fig7_exchange_start0.json, Li/Mg/Ca fit with the tied Ca/Sr constants.
    fit = (6.134910346779055, 5.749823735306671, 4.821512259266022)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Held selection reached the Figiel packet")

    monkeypatch.setattr(feeds.species, "packet_directory", forbidden)
    route = feeds.D2Route(solvent="D2EHDTPA-Held", ln_K_Li_Mg_Ca=fit)
    model = plant.build_upstream(route=route)
    projection = model.recovery.applicability.projection
    assert model.case.packet_id is None
    assert projection.calibration["ln_K_Li_Mg_Ca"] == fit
    assert "Sr" not in projection.lumped
    assert "strontium-cation" in model.fs.aqueous_properties.component_list
    sr = model.recovery.liquor.species_mol_h["Sr"]
    assert V(sr) > 0
    assert V(
        model.fs.cleanup.mixer.strip_liquor_state[0].flow_mol_comp["Sr"]
    ) == pytest.approx(V(sr) / model.recovery.liquor.raw_l_h)


@pytest.mark.component
@pytest.mark.parametrize(
    "options",
    [
        {"strip_fractions": {"Li": 1.0}},
        {"strip_hcl_limit_mol_l": 0.4},
        {"modifier_volume_fractions": {"octanol_1": 0.08}},
        {"entrainment_l_per_l": 0.00012},
        {"entrainment_l_per_l": 0.0},
    ],
)
def test_d2_operating_overrides_change_live_equations(options):
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    model = plant.build_upstream(route=feeds.D2Route(**options))
    fs, recovery = model.fs, model.recovery
    strip = fs.strip
    if "strip_fractions" in options:
        inlet = strip.unit.mscontactor.organic_inlet_state[0].flow_mol_comp
        expected = options["strip_fractions"]["Li"]
        assert V(inlet["lib2a"]) > 0
        assert V(strip.metals["Li"] / inlet["lib2a"]) == pytest.approx(expected)
        assert V(strip.organic_out["lib2a"]) == pytest.approx(0, abs=1e-12)
    if "strip_hcl_limit_mol_l" in options:
        fixed_flow = V(strip.preparation["outlet_volume_l"])
        observed_cap = V(strip.acid_mol - strip.acid_strength.body)
        assert observed_cap == pytest.approx(
            fixed_flow * options["strip_hcl_limit_mol_l"]
        )
        assert observed_cap > fixed_flow * 0.3
    if "modifier_volume_fractions" in options:
        density = accounts.BASIS["octanol_1"]["density_kg_L"]
        fraction = options["modifier_volume_fractions"]["octanol_1"]
        total_volume = V(sum(recovery.costing.working_volumes_m3.values()))
        assert V(recovery.costing.first_fill["1_octanol"].mass_kg) == pytest.approx(
            total_volume * 1000 * density * fraction
        )
        entrained_l = model.case.process_assumptions["entrainment_l_per_l"] * (
            V(fs.aqueous_volume) + V(strip.preparation["outlet_volume_l"])
        )
        assert V(fs.losses["octanol_1_entrainment"]) == pytest.approx(
            entrained_l * density * fraction
        )
    if "entrainment_l_per_l" in options:
        coefficient = options["entrainment_l_per_l"]
        raffinate = recovery.side_streams["raffinate_entrained_organic"].components
        stages = len(fs.stages)
        assert V(raffinate["diluent"]) == pytest.approx(
            coefficient
            * V(
                fs.aqueous_volume
                * fs.stage[stages].outlet["diluent"]
                / fs.design.organic_volume
            )
            * recovery.liquor.raw_l_h,
            abs=1e-12,
        )
        assert V(fs.organic_recycle.strip_entrained_volume_l) == pytest.approx(
            coefficient * V(strip.preparation["outlet_volume_l"])
        )
        check_solvent_purchases(model)
        if not coefficient:
            assert all(V(n) == 0 for n in raffinate.values())
            assert V(fs.organic_recycle.fresh_acid_form_sites) == pytest.approx(
                0, abs=1e-12
            )
            assert V(recovery.costing.aqueous_dissolution_kg_h["BuPhen"]) > 0


def check_d2_aqueous_balance(model):
    """Reconcile the extracted elements, strip acid and process water on the raw-litre basis."""
    from prommis.produced_water.thermodynamics.d2ehdtpa_buphen_reactions import (
        ION,
        MOIETIES,
    )

    fs, result = model.fs, model.recovery
    q = result.liquor.raw_l_h
    inlet = fs.feed_mixer.mixed_state[0].flow_mol_comp
    raff = result.side_streams["raffinate"].components
    organic = [
        result.side_streams[key].components
        for key in ("raffinate_entrained_organic", "strip_entrained_organic")
    ]

    for element in ("Li", "Na", "Mg", "Ca", "Sr", "Cl"):
        species = ION[element][0]
        if species not in inlet:
            continue
        entering = V(inlet[species])
        transferred = V(result.liquor.species_mol_h.get(element, 0)) / q
        if element == "Na":
            entering += V(fs.organic_recycle.regeneration_naoh)
        if element == "Cl":
            entering += V(fs.strip.acid_mol)
        losses = (
            sum(
                V(n) * MOIETIES[element].get(s, 0)
                for out in organic
                for s, n in out.items()
            )
            / q
        )
        residual = entering - V(raff[species]) / q - transferred - losses
        assert abs(residual) <= 1e-12 + 1e-8 * abs(entering)
    assert V(raff["water"]) / q == pytest.approx(V(inlet["water"]), rel=1e-8)
    prepared = fs.strip.preparation
    strip_water = V(prepared["fresh_dilution_water_kg"] + prepared["stock_water_kg"])
    assert V(result.liquor.water_mol_h) * WATER / q == pytest.approx(
        strip_water, rel=1e-8
    )


def check_solvent_purchases(model):
    """Reconcile material and purchasing boundaries independently of the account expressions."""
    from prommis.produced_water.thermodynamics.d2ehdtpa_buphen_reactions import MOIETIES

    fs, result = model.fs, model.recovery
    q = result.liquor.raw_l_h
    sinks = [
        result.side_streams[name].components
        for name in (
            "raffinate_entrained_organic",
            "strip_entrained_organic",
        )
    ]
    makeup = fs.organic_recycle.makeup_mixer.makeup_state[0].flow_mol_comp
    for ligand, moiety, species in (("D2EHDTPA", "A", "ha"), ("BuPhen", "B", "buphen")):
        stoich = MOIETIES[moiety] | ({"ha": 1} if moiety == "A" else {})
        lost_mol_h = sum(
            V(n) * stoich.get(s, 0) for stream in sinks for s, n in stream.items()
        )
        residual = V(makeup[species]) - lost_mol_h / q
        inlet = sum(
            V(fs.boundary[s]) * stoich.get(s, 0)
            for s in fs.organic_properties.component_list
        )
        assert abs(residual) <= 1e-12 + 1e-8 * abs(inlet)
        mass = accounts.MOLAR_MASS_KG_MOL[ligand]
        purchase = mass * lost_mol_h
        if ligand == "BuPhen":
            free = V(
                fs.stage[len(fs.stages)].outlet["buphen"] / fs.design.organic_volume
            )
            dissolved = (
                q
                * V(fs.aqueous_volume)
                * free
                * mass
                / accounts.BUPHEN_ORGANIC_AQUEOUS_PARTITION
            )
            assert V(result.costing.aqueous_dissolution_kg_h[ligand]) == pytest.approx(
                dissolved, rel=1e-8
            )
            purchase += dissolved
        price = costing.PRICES[ligand]
        pc = fs.plant_costing
        assert V(fs.plant_rates.component(ligand)[0]) == pytest.approx(
            purchase, rel=1e-8, abs=1e-10
        )
        assert V(
            U.convert(
                pc.variable_operating_costs[0, ligand] * pc.capacity_factor,
                U.USD_2023 / U.year,
            )
        ) == pytest.approx(
            purchase * price * model.plant_inputs["operating_hours"], rel=1e-8, abs=1e-6
        )


@pytest.mark.component
def test_explicit_d2_route_applies_plant_unit_price_overrides():
    pytest.importorskip("epcsaft")
    pytest.importorskip("epcsaft_pse")
    from idaes.models.unit_models.flash import FlashData

    builders = [plant.build_upstream]
    if "phase_outlet_map" in FlashData.CONFIG:
        builders.append(plant.build)
    for builder in builders:
        model = builder(
            route=feeds.D2Route(),
            objective_inputs={"unit_prices": {"BuPhen": 35.0}},
        )
        pc = model.fs.plant_costing
        hours = model.plant_inputs["operating_hours"]
        assert V(
            U.convert(
                model.recovery.costing.purchases["BuPhen"].price, U.USD_2023 / U.kg
            )
        ) == pytest.approx(35.0, rel=1e-8)
        assert V(
            model.recovery.costing.first_fill["BuPhen"].price_usd_kg
        ) == pytest.approx(35.0, rel=1e-8)
        assert V(
            U.convert(
                pc.variable_operating_costs[0, "BuPhen"] * pc.capacity_factor,
                U.USD_2023 / U.year,
            )
        ) == pytest.approx(
            V(model.fs.plant_rates.component("BuPhen")[0]) * 35.0 * hours,
            rel=1e-8,
            abs=1e-6,
        )
        assert V(U.convert(pc.additional_chemicals_cost, U.USD_2023)) == pytest.approx(
            sum(
                V(item.mass_kg) * (35.0 if name == "BuPhen" else V(item.price_usd_kg))
                for name, item in model.recovery.costing.first_fill.items()
            ),
            rel=1e-8,
        )
        pinned = builder(
            route=feeds.D2Route(unit_prices={"BuPhen": 50.0}),
            objective_inputs={"unit_prices": {"BuPhen": 35.0}},
        )
        assert V(
            U.convert(
                pinned.recovery.costing.purchases["BuPhen"].price, U.USD_2023 / U.kg
            )
        ) == pytest.approx(50.0, rel=1e-8)
        assert V(
            pinned.recovery.costing.first_fill["BuPhen"].price_usd_kg
        ) == pytest.approx(50.0, rel=1e-8)
