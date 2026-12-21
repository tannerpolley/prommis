#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Scenario plots retain physical, numerical and financial distinctions."""

import math
import subprocess
import sys
from dataclasses import replace

import pytest

from prommis.produced_water import plotting as plots
from prommis.produced_water.process import reporting as r, site_map
from prommis.produced_water.produced_water_flowsheet import SweepPoint
from prommis.produced_water.tests.test_reporting import _dryer

pytestmark = pytest.mark.unit


@pytest.fixture
def render():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


def ledger():
    basis = dict(
        reporting_year=2025,
        capacity_m3_h=100,
        operating_hours=8000,
        capacity_factor=0.9,
        discount_rate=0.08,
        operating_life=20,
        crf=0.1,
    )
    accounts = {
        "makeup": r.Account("chemical", 80000, 1, "kg/h", 10, "USD/kg", "resin", 1.2),
        "overhead": r.Account("overhead", 16000),
        "bed": r.Account("first_fill", 100, 100, "kg", 10, "USD/kg", "resin", 1),
        "water": r.Account("credit", -6100),
    }
    return r.Economics(
        basis,
        "plant",
        "dry carbonate",
        accounts,
        50000,
        90000,
        100,
        100,
        900,
        None,
        None,
    )


def matrix():
    rows = list(site_map.build_site_map())
    for i, reason in enumerate(
        ("numerical_failure", "boundary_undecided", "missing_dependency"), 1
    ):
        rows[i] = replace(rows[i], solve_state="unresolved", execution_reason=reason)
    rows[0] = replace(
        rows[0],
        solve_state="solved",
        product=r.product_snapshot(_dryer(100)),
        economics=ledger(),
    )
    rows[4] = replace(
        rows[4],
        applicability=replace(rows[4].applicability, disposition="exploratory"),
        solve_state="solved",
        product=rows[0].product,
        economics=ledger(),
    )
    return rows


def test_optional_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class Block:
    def find_spec(self, fullname, *_):
        if fullname.split(".")[0] in {"matplotlib","epcsaft","epcsaft_pse","reaktoro"}:
            raise ModuleNotFoundError(fullname,name=fullname)
sys.meta_path.insert(0,Block())
from prommis.produced_water import plotting as p
assert p.pfd_declarations("ix")[0]
assert p._point_grade({"Na_ppm":100.004}).compliant is False
assert p._charges({"vom_usd_t":10})[1]==10
""",
        ],
        check=True,
    )


def test_declarations_and_fallback(render):
    for route, n in (("d2", 24), ("hbta", 5), ("Adsorption/Li-IX", 15)):
        units, streams = plots.pfd_declarations(route)
        assert len(units) == n
        assert all(
            k is None or k in units for s in streams.values() for k in (s.src, s.dst)
        )
    assert "fs.extraction" not in units
    assert {
        "fs.cleanup.mixer",
        "fs.carbonation.reactor",
        "fs.product_handling",
    } <= units.keys()
    assert streams["liquor"].dst == "fs.cleanup.mixer"
    _, ax = plots.plot_flowsheet(route="ix", show=False)
    assert any("Displacement" in t.get_text() for t in ax.texts)
    assert {a.get_gid() for a in [*ax.lines, *ax.patches]} - {
        None
    } == units.keys() | streams.keys()
    row = replace(
        matrix()[3],
        streams={
            "out": r.Stream(
                "Recovered strip", "strip", None, "aqueous", 45, {}, "kg/h", {"Li": 1}
            )
        },
    )
    _, ax = plots.plot_flowsheet(row=row, show=False)
    assert not ax.patches and not ax.lines
    assert (
        "Recovered strip" in ax.texts[0].get_text()
        and "45 L/h" in ax.texts[0].get_text()
    )


@pytest.mark.parametrize(
    "na", [100.0, 100.04, 100.01, 100.004, math.nextafter(100.0, math.inf)]
)
def test_exact_grade_plot(render, na):
    dryer = _dryer(na, carbonate=1000)
    product = r.product_snapshot(dryer)
    row = replace(matrix()[0], product=product)
    point = SweepPoint(
        {"Bleed (%)": 2, "Na_ppm": 0, "control": "flow", "savings_usd_t": 40}, row
    )
    assert product.mg_kg_solids["Na"] < 100
    status = "on-spec" if na == 100 else "off-spec"
    assert plots._point_grade(point).compliant is (na == 100)
    _, ax = plots.plot_purge_tradeoff([point], show=False)
    marker = ax.lines[-1]
    assert marker.get_marker() == ("o" if na == 100 else "X")
    assert marker.get_xdata()[0] == na
    assert f"Product {status}" in marker.get_label()
    assert any(r.format_grade(product) in t.get_text() for t in ax.texts)
    _, ax = plots.plot_control_sensitivity([point], show=False)
    assert any(f"{na!r} mg/kg dry Li2CO3" in t.get_text() for t in ax.texts)
    _, ax = plots.plot_flowsheet(row=row, show=False)
    assert r.format_grade(product) in [t.get_text() for t in ax.texts]


@pytest.mark.parametrize("extra", [{"Cl": 201}, {"K": 51}, {"carbonate": 6000}])
def test_other_limits(render, extra):
    product = r.product_snapshot(_dryer(100.004, limit=101.25, **extra))
    assert product.passes("Na")
    fig, ax = plots.plot_purge_tradeoff(
        [
            {"product": product, "Cost (USD/t)": 905},
            {"Na (ppm solids)": 100, "Cost (USD/t)": 950},
        ],
        show=False,
    )
    assert len(fig.axes) == 2 and ax.lines[-1].get_marker() == "X"
    assert "limit 101.25" in ax.lines[-1].get_label()
    assert "Product off-spec" in ax.lines[-1].get_label()
    assert all(line.get_marker() != "*" for a in fig.axes for line in a.lines)


def test_matrix_and_cost_panels(render):
    rows = matrix()
    _, ax = plots.plot_site_map(reversed(rows), show=False)
    assert len(ax.patches) == len(ax.texts) == 12
    text = "\n".join(t.get_text() for t in ax.texts)
    assert text.count("Cost withheld") == 10 and text.count("900 USD/t") == 2
    for label in (
        "inside_domain",
        "outside_domain",
        "data_limited",
        "exploratory",
        "numerical_failure",
        "boundary_undecided",
        "missing_dependency",
    ):
        assert label in text
    first, second = rows[0], rows[4]
    with pytest.raises(ValueError, match="Incomplete"):
        plots.plot_comparative_costs(rows, show=False)
    for key, value in first.economics.basis.items():
        e = replace(first.economics, basis=first.economics.basis | {key: value + 1})
        pair = [first, replace(second, economics=e)]
        with pytest.raises(ValueError, match="Incompatible"):
            plots.plot_comparative_costs(pair, show=False)
    fig, _ = plots.plot_comparative_costs(pair, separate=True, show=False)
    assert len(fig.axes) == 2
    assert "exploratory" in fig.axes[1].get_yticklabels()[0].get_text()
    _, ax = plots.plot_cost_breakdown(first, show=False)
    assert sorted(p.get_width() for p in ax.patches) == [-61, 1, 160, 800]
    assert (
        next(line for line in ax.lines if line.get_marker() == "D").get_xdata()[0]
        == 900
    )
    assert any(t.get_text() == "Net $900" for t in ax.texts)
    assert next(p for p in ax.patches if p.get_width() < 0).get_hatch()
    _, ax = plots.plot_comparative_costs([first, second], show=False)
    assert "100 m³/h" in ax.get_title() and "CRF 0.1" in ax.get_title()
    assert [t.get_text() for t in ax.texts] == ["$900", "$900"]
    for plot in (plots.plot_cost_sensitivity, plots.plot_cost_waterfall):
        _, ax = plot(scenario=second, show=False)
        assert "unavailable" in ax.texts[0].get_text()


def test_purchase_and_adapter(render):
    e = ledger()
    options = dict(
        benchmarks={"Target": 996.1, "Negative": -500, "High": 3000},
        price_range=(0, 20),
        show=False,
    )
    _, ax = plots.plot_purchase_sensitivity("resin", e, **options)
    assert ax.lines[0].get_ydata()[[0, -1]] == pytest.approx([-61, 1861])
    labels = " ".join(t.get_text() for t in ax.get_legend().texts)
    assert "break-even 11 USD/kg" in labels and labels.count("out of range") == 2
    assert "Break-even (p*)" in labels
    assert len({line.get_linestyle() for line in ax.lines[1:]}) == 3
    for mass, slope in ((100, 0.1), (0, 0)):
        fill = replace(e.accounts["bed"], quantity=mass)
        _, ax = plots.plot_purchase_sensitivity(
            "resin", replace(e, accounts={"bed": fill}), **options
        )
        assert ax.lines[0].get_ydata()[-1] == pytest.approx(900 + 10 * slope)
        if not mass:
            assert "zero exposure" in ax.get_legend().texts[-1].get_text()
    _, ax = plots.plot_purchase_sensitivity("missing", e, **options)
    assert "unavailable" in ax.texts[0].get_text() and not ax.lines
    _, ax = plots.plot_purchase_sensitivity(
        "resin", e, reprice=lambda p: 800 + p**2, **options
    )
    assert ax.lines[0].get_ydata()[-1] == 1200
    legacy = dict(buphen_price_usd_kg=10, buphen_kg_per_t=96.1, total_usd_t=900)
    _, adapter = plots.plot_buphen_sensitivity(legacy, quote=12, **options)
    _, direct = plots.plot_purchase_sensitivity(
        "resin", {"economics": e}, quote=12, **options
    )
    assert adapter.lines[0].get_ydata() == pytest.approx(direct.lines[0].get_ydata())
    assert adapter.collections[0].get_offsets()[0].tolist() == pytest.approx(
        direct.collections[0].get_offsets()[0].tolist()
    )


def test_scenario_drivers_and_levers(render):
    drivers = [dict(label="Resin", low=-35, high=42, on_spec=True)]
    levers = [
        dict(label="Initial", kind="total", value=900),
        dict(label="Resin", kind="delta", value=-55),
    ]
    scenario = replace(matrix()[4], diagnostics={"drivers": drivers, "levers": levers})
    fig, ax = plots.plot_cost_sensitivity(scenario=scenario, show=False)
    assert [a.get_width() for a in ax.patches] == [35, 42]
    assert all("Mars Hill" not in t.get_text() for t in fig.texts)
    _, ax = plots.plot_cost_waterfall(scenario=scenario, show=False)
    assert ax.patches[-1].get_x() == 845


def test_grade_dictionary_and_optimum(render):
    row = {
        "specification": r.GradeSpecification({"Na": 101, "K": 50}, 0.99, r.SOLIDS),
        "mg_kg_solids": {"Na": 100, "K": 51},
        "mg_kg_lce": {"Na": 102, "K": 52},
        "purity_pct": 99.9,
        "Cost (USD/t)": 950,
    }
    fig, ax = plots.plot_purge_tradeoff(
        [row, row | {"is_optimum": True, "mg_kg_solids": {"Na": 101, "K": 50}}],
        show=False,
    )
    assert len(fig.axes) == 1
    assert ax.lines[-2].get_marker() == "X"
    assert "K 51.0 mg/kg dry solids" in ax.lines[-2].get_label()
    assert ax.lines[-1].get_marker() == "*"
    assert "Product on-spec" in ax.lines[-1].get_label()


def test_compare_grade_and_gate(render):
    first = matrix()[0]
    e = first.economics
    product = first.product
    for change in (
        dict(economics=replace(e, gate="alternate")),
        dict(economics=replace(e, product_definition="other")),
        dict(
            product=replace(
                product,
                specification=replace(product.specification, denominator=r.SOLIDS),
            )
        ),
    ):
        other = replace(first, **change)
        with pytest.raises(ValueError, match="Incompatible"):
            plots.plot_comparative_costs([first, other], show=False)
        with pytest.raises(ValueError, match="Incompatible"):
            plots.plot_purchase_sensitivity(
                "resin", first, benchmarks={"different": other}, show=False
            )


def test_ix_without_attached_equipment(render):
    from pyomo.environ import ConcreteModel
    from prommis.produced_water.tests.test_adsorption_ix_route import chloride_fixture

    route, feed = chloride_fixture()
    model = ConcreteModel()
    model.recovery = route.build(model, feed, raw_l_h=100000)
    _, ax = plots.plot_flowsheet(model=model, show=False)
    assert not ax.patches
    assert any(
        "spent brine" in t.get_text() and "6.941 kg Li/h" in t.get_text()
        for t in ax.texts
    )


@pytest.mark.parametrize(
    "key,value", [("gate", "other"), ("capacity_m3_h", 1000), ("reporting_year", 2019)]
)
def test_summary_basis(render, key, value):
    first = matrix()[0]
    e = first.economics
    other = (
        replace(e, gate=value)
        if key == "gate"
        else replace(e, basis=e.basis | {key: value})
    )
    for original in (first, {"economics": e}):
        with pytest.raises(ValueError, match="Incompatible comparison basis"):
            plots.plot_cost_breakdown(
                {"A": original, "B": {"economics": other}}, show=False
            )


def test_snapshot_control_order(render):
    first = matrix()[0]
    rows = [
        replace(first, controls={name: {"savings_usd_t": amount}})
        for name, amount in (("small", 5), ("large", 20), ("loss", -10))
    ]
    _, ax = plots.plot_control_sensitivity(rows, show=False)
    assert [tick.get_text() for tick in reversed(ax.get_yticklabels())] == [
        "large",
        "small",
        "loss",
    ]
    assert [bar.get_width() for bar in ax.patches] == [-10, 5, 20]
