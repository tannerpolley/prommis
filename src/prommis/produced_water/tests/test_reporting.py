#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Independent mass-basis and annual-price checks for detached route records."""

import math
import subprocess
import sys
from dataclasses import replace

import pyomo.environ as pe
from pyomo.environ import units as u

from idaes.core import FlowsheetBlock

import pytest

from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.extraction import hbta_topo_route as hbta
from prommis.produced_water.process import costing
from prommis.produced_water.process import reporting as r
from prommis.produced_water.process import waters
from prommis.produced_water.process.routes import RouteApplicability, SideStream
from prommis.produced_water.tests.test_adsorption_ix_route import chloride_fixture
from prommis.produced_water.tests.test_tbp_fecl3_integration import (
    _delivery,
    _exploratory_route,
)
from prommis.produced_water.unit_models.carbonate_finishing_units import SolidDryer


@pytest.mark.unit
def test_optional_packages_absent():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class BlockOptional:
    def find_spec(self, fullname, *_):
        if fullname.split(".")[0] in {"epcsaft", "epcsaft_pse", "reaktoro", "matplotlib"}:
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, BlockOptional())
from prommis.produced_water.process.reporting import site_route_result
from prommis.produced_water.process.routes import RouteApplicability
a = RouteApplicability("test", "test", "data_limited")
assert site_route_result(scenario_id="base", site_id="site", applicability=a).cost_release == "withheld"
""",
        ],
        check=True,
    )


@pytest.mark.unit
def test_stream_normalization_and_legacy_volume():
    stream = SideStream("aqueous", {"Li": 2}, u.mol / u.hr)
    legacy = r.stream_snapshot(stream, "outlet", "contact")
    assert legacy.volume_l_h is None
    assert legacy.kg_h["Li"] == pytest.approx(0.013882)
    concentration = replace(stream, units=u.mol / u.L)
    assert r.stream_snapshot(concentration, "outlet", "contact").kg_h["Li"] is None
    measured = replace(concentration, volume_l_h=10)
    assert r.stream_snapshot(measured, "outlet", "contact").kg_h["Li"] == pytest.approx(
        0.13882
    )


@pytest.mark.unit
def test_ix_unequal_flow_and_detached_assay():
    route, feed = chloride_fixture(incoming_c=0.002)
    m = pe.ConcreteModel()
    m.recovery = route.build(m, feed, raw_l_h=100000)
    inventory = route.cycle.outlets["spent_brine"].inventory
    cycles_h = 100000 / route.cycle.raw_l
    spent = m.recovery.side_streams["spent_brine"]
    assert spent.volume_l_h == inventory.solution_l * cycles_h == 98000
    result = r.site_route_result(
        m, scenario_id="synthetic", site_id="fixture", solve_state="solved", feed=feed
    )
    assert result.key == ("synthetic", "fixture", route.name)
    assert result.streams["raw"].kg_h["Li"] == pytest.approx(0.075 * 100000 * 0.006941)
    outlet = result.streams["spent_brine"]
    assert outlet.volume_l_h == 98000
    assert result.streams["conditioning_co2"].volume_l_h is None
    assert outlet.destination == "synthetic brine disposal"
    for e in ("Li", "Na"):
        assert outlet.kg_h[e] == pytest.approx(
            inventory.amount(e) * cycles_h * waters.MOLAR_MASS[e] / 1000
        )
    feed.ions_mg_l.clear()
    assert result.feed.ions_mg_l["Li"] > 0
    with pytest.raises(TypeError):
        result.applicability.details["rates"]["cycles_h"] = 0
    assert result.cost_release == result.product_release == "withheld"


@pytest.mark.component
def test_washed_outlet():
    for package in ("epcsaft", "reaktoro", "watertap"):
        pytest.importorskip(package)
    if not pe.SolverFactory("ipopt").available(False):
        pytest.skip("HBTA cascade requires IPOPT")
    m = pe.ConcreteModel()
    route = hbta.HBTATOPORoute(replay=hbta.REPLAY)
    raw = 1234.5
    m.recovery = route.build(m, waters.BrineFeed.from_site("MS2"), raw_l_h=raw)
    streams = m.recovery.side_streams
    expected = raw * pe.value(m.fs.washed_feed_l_per_raw_l)
    assert expected != pytest.approx(raw)
    assert pe.value(streams["raffinate"].volume_l_h) == pytest.approx(expected)
    assert streams["recovered_hcl"].volume_l_h is None


@pytest.mark.unit
def test_tbp_scrub_volume_closure():
    route = _exploratory_route()
    sections = dict(route.circuit.sections)
    sections["scrub"] = replace(sections["scrub"], organic_to_aqueous=0.5)
    circuit = replace(route.circuit, sections=sections, scrub_recycle_fraction=0.25)
    route = replace(route, circuit=circuit)
    m = pe.ConcreteModel()
    m.recovery = route.build(m, route.admit(_delivery()))
    streams = m.recovery.side_streams
    assert streams["raffinate"].volume_l_h == 1
    assert streams["scrub_return"].volume_l_h == 0.5
    assert streams["aqueous_bleed"].volume_l_h + streams["scrub_return"].volume_l_h == 2
    assert streams["solids"].volume_l_h is None


def _dryer(na, limit=100, **impurities):
    m = pe.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.product_handling = d = SolidDryer(max_Na_mg_kg=limit)
    d.product_lce_kg_h[0].set_value(1e6)
    for j in d.impurities:
        d.impurity_kg_h[0, j].set_value(na if j == "Na" else impurities.get(j, 0))
    return d


@pytest.mark.unit
@pytest.mark.parametrize(
    "na", [100.0, 100.04, 100.01, 100.004, math.nextafter(100.0, math.inf)]
)
def test_exact_grade(na):
    dryer = _dryer(na, carbonate=1000)
    dryer.grade_constraint.deactivate()
    product = r.product_snapshot(dryer)
    assert product.relaxed
    assert product.dry_solids_kg_h == 1e6 + 1000 + na
    assert product.purity_pct == pytest.approx(1e8 / (1e6 + 1000 + na))
    assert product.mg_kg_solids["Na"] < 100
    assert product.mg_kg_lce["Na"] == na
    assert product.compliant is (na == 100)
    status = "on-spec" if na == 100 else "off-spec"
    assert (
        r.format_grade(product) == f"Na {na!r} mg/kg dry Li2CO3 (limit 100.0, {status})"
    )
    spec = replace(product.specification, denominator=r.SOLIDS)
    assert r.product_snapshot(dryer, spec).compliant
    dryer.impurity_kg_h[0, "Na"].set_value(0)
    assert product.impurity_kg_h["Na"] == na


@pytest.mark.unit
@pytest.mark.parametrize("extra", [{"K": 51}, {"Cl": 201}, {"carbonate": 6000}])
def test_overall_grade(extra):
    dryer = _dryer(101, limit=101.25, **extra)
    product = r.product_snapshot(dryer)
    assert product.passes("Na") and not product.compliant
    assert "limit 101.25" in r.format_grade(product)
    dryer.product_lce_kg_h[0].set_value(0)
    assert r.product_snapshot(dryer).passes("Na") is None


@pytest.mark.unit
def test_unresolved_is_not_a_product():
    m = pe.ConcreteModel()
    m.residual = pe.Var(initialize=0.067)
    a = RouteApplicability("IX", "Mars Hill", "inside_domain")
    result = r.site_route_result(
        m,
        scenario_id="base",
        site_id="17258",
        applicability=a,
        solve_state="unresolved",
        execution_reason="numerical_failure",
        diagnostics={"scaled_residual": m.residual},
        admitted=True,
        last_completed_stage="conditioning",
        partial_outputs={"Li": 0.5},
    )
    m.residual.set_value(1)
    assert result.diagnostics["scaled_residual"] == 0.067
    assert result.product_reason == result.cost_reason == "numerical_failure"
    assert result.partial_outputs["Li"] == 0.5
    assert result.disposition == "inside_domain"
    with pytest.raises(ValueError, match="Incomplete"):
        r.validate_comparison([result])


def _square(settings):
    pytest.importorskip("epcsaft.examples.li_bicarbonate.model")
    pytest.importorskip("epcsaft_pse.properties")
    if not pe.SolverFactory("ipopt").available(False):
        pytest.skip("Full plant requires IPOPT")
    m = plant.build(square_start=True, objective_inputs=settings)
    plant.set_scaling(m)
    plant.initialize_system(m)
    plant.solve_system(m)
    return m


def _snapshot(m):
    return r.site_route_result(
        m,
        scenario_id="square",
        site_id="17258",
        solve_state="solved",
        last_completed_stage="costing",
    )


@pytest.mark.component
@pytest.mark.parametrize("hours,rate,override", [(8500, 0.10, False), (4250, 0, True)])
def test_reprice_live_plant(hours, rate, override):
    prices = {"NaOH": 0.57}
    if override:
        prices["cleanup_NaOH"] = 0.57  # Equal price, independent contract.
    m = _square(dict(operating_hours=hours, discount_rate=rate, unit_prices=prices))
    fs, data = m.fs, m.plant_inputs
    blocks = fs.plant_costing, fs.finishing_costing
    # Exercise the actual overhead equation with a 30% burden.
    for block in blocks:
        eq = block.plant_overhead_cost_eq[0]
        eq.set_value(eq.expr.arg(0) == 1.5 * eq.expr.arg(1))
        costing._initialize_plant_om(block)
    result = _snapshot(m)
    e = result.economics
    assert result.cost_release == "available"
    assert result.feed.source.sample_id == "17258"
    assert result.streams["raffinate"].volume_l_h == pytest.approx(
        pe.value(fs.aqueous_volume) * result.raw_l_h
    )
    assert result.streams["raffinate"].kg_h["lithium-cation"] > 0
    for i in (1, 2):
        name = f"{i}_octanol"
        quantity = (
            sum(
                pe.value(fs.losses[f"octanol_{i}_{mechanism}"])
                for mechanism in ("entrainment", "dissolution")
            )
            * result.raw_l_h
        )
        annual = (
            quantity * 1.3 * hours
            + pe.value(data["fill_mass_kg"][name]) * e.basis["crf"]
        )
        assert r.purchase_sensitivity(e, name).kg_t == pytest.approx(
            annual / e.saleable_t_y
        )
    tonnes = hours * pe.value(fs.product_handling.product_lce_kg_h[0]) / 1000
    assert e.saleable_t_y == pytest.approx(tonnes)
    assert math.fsum(
        a.annual_usd for a in e.accounts.values()
    ) / tonnes == pytest.approx(1000 * pe.value(m.obj), abs=0.005, rel=0)
    flows = [
        data["purchases"]["regeneration_NaOH"][0],
        fs.finishing_costing.purchases["NaOH regeneration"][0],
    ]
    if not override:
        flows.append(data["purchases"]["cleanup_NaOH"][0])
    life = m.economic_basis["operating_life"]
    crf = rate / (1 - (1 + rate) ** -life) if rate else 1 / life
    fill = pe.value(data["fill_mass_kg"]["NaOH"])
    expected = (1.3 * sum(map(pe.value, flows)) * hours + crf * fill) / tonnes
    benchmark = 1000 * pe.value(m.obj) + 250
    sensitivity = r.purchase_sensitivity(e, "NaOH", benchmark)
    assert sensitivity.kg_t == pytest.approx(expected)
    assert sensitivity.break_even_usd_kg == pytest.approx(0.57 + 250 / expected)
    for price in (0.1, 1.05, sensitivity.break_even_usd_kg):
        fs.plant_sizing.solvent_prices["NaOH"].set_value(price)
        for block in blocks:
            costing._initialize_plant_om(block)
        actual = pe.value(m.obj) * 1000
        assert sensitivity.cost_at(price) == pytest.approx(actual, abs=0.005, rel=0)
    assert actual == pytest.approx(benchmark, abs=0.005, rel=0)
    assert e.basis["unit_prices"]["NaOH"] == 0.57
    assert result.streams["product"].kg_h["Na"] == pe.value(
        fs.product_handling.impurity_kg_h[0, "Na"]
    )
    # A relaxed product remains a production cost only.
    spec = replace(result.product.specification, limits={"Na": 1, "Cl": 200, "K": 50})
    fs.product_handling.grade_constraint.deactivate()
    off_spec = r.site_route_result(
        m,
        scenario_id="sweep",
        site_id="17258",
        solve_state="solved",
        specification=spec,
    )
    assert off_spec.product.relaxed and not off_spec.product.compliant
    assert off_spec.economics.usd_t is off_spec.economics.saleable_t_y is None
    assert off_spec.economics.hypothetical_usd_t == pytest.approx(
        actual, abs=0.005, rel=0
    )
    data["purchases"].pop("cleanup_NaOH")
    partial = _snapshot(m)
    assert partial.cost_release == "withheld" and partial.economics.usd_t is None
    assert partial.cost_reason == "incomplete accounts"


@pytest.fixture(scope="module")
def square():
    return _snapshot(_square({}))


@pytest.mark.component
def test_comparison_basis(square):
    e = square.economics
    r.validate_comparison([square, replace(square, site_id="second")])
    variants = [replace(e, gate="different"), replace(e, product_definition="other")]
    for key in (
        "reporting_year",
        "capacity_m3_h",
        "operating_hours",
        "capacity_factor",
        "operating_life",
        "discount_rate",
        "crf",
    ):
        variants.append(replace(e, basis=dict(e.basis) | {key: e.basis[key] + 1}))
    for other in variants:
        with pytest.raises(ValueError, match="Incompatible"):
            r.validate_comparison([square, replace(square, economics=other)])
    spec = replace(square.product.specification, denominator=r.SOLIDS)
    with pytest.raises(ValueError, match="Incompatible"):
        r.validate_comparison(
            [
                square,
                replace(square, product=replace(square.product, specification=spec)),
            ]
        )


@pytest.mark.component
def test_crossing_limits_and_fill_only(square):
    e = square.economics
    fill = r.Account("first_fill", 0, 15, "kg", 0, "USD/kg", "stock", 1.1)
    e = replace(e, accounts={"stock": fill})
    s = r.purchase_sensitivity(e, "stock", e.usd_t + 1)
    assert s.kg_t == pytest.approx(1.1 * 15 * e.basis["crf"] / e.saleable_t_y)
    assert s.cost_at(s.break_even_usd_kg) == pytest.approx(e.usd_t + 1)
    for target in (e.usd_t - 1, e.usd_t + 1):
        outside = r.purchase_sensitivity(e, "stock", target, (0, 1))
        assert outside.status == "out of range" and outside.break_even_usd_kg is None
    no_stock = replace(e, accounts={"stock": replace(fill, quantity=0)})
    zero = r.purchase_sensitivity(no_stock, "stock", e.usd_t)
    assert zero.status == "zero exposure" and zero.break_even_usd_kg is None
    assert r.purchase_sensitivity(e, "unknown").status == "unavailable"
    nonlinear = r.purchase_sensitivity(
        e, "stock", e.usd_t + 4, (0, 5), reprice=lambda p: e.usd_t + p**2
    )
    assert nonlinear.kg_t is None
    assert nonlinear.break_even_usd_kg == pytest.approx(2)
