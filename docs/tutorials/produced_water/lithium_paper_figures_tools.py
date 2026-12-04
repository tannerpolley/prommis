"""Plot the retained paper comparisons on their original feed, solvent and cost bases."""

import json

import lithium_solvent_comparison_tools as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from prommis.produced_water.lithium_extraction.paths import REPO_ROOT

STUDIES = REPO_ROOT / "analyses/prototypes"
PROCESS = STUDIES / "modular_process/results"
FIVE = PROCESS / "levelized_cost/second_draft/five_water"
FINISH = STUDIES / "end_to_end_battery_grade_sx/results"
PAPER = REPO_ROOT / "docs/scientific/latex/hbta_topo_lithium_extraction/shared"
BLUE, ORANGE, INK = "#0072B2", "#B54F00", "#303840"
COST = "Cost (2023 USD/t LCE)"
WATERS = ["45903", "MarsHill", "BR2", "MS2", "Westmoreland"]
LABELS = ["USGS 45903", "Mars Hill", "BR-2", "MS-2", "Westmoreland"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scenarios():
    return read_json(PROCESS / "softening_revenue.json")["price_scenarios"]


def softening():
    waters = pd.read_csv(PROCESS / "softening_revenue.csv")
    x, y = waters.cost_usd_kg_precipitated_ca_mg, waters.precipitated_ca_mg_per_feed_li
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    limits = np.linspace(0.95 * x.min(), 1.05 * x.max())
    for case, ls in zip(scenarios(), ["-", "--", ":"], strict=True):
        value = case["value_usd_kg_feed_li"]
        above = x * y > value
        assert (len(waters), above.sum()) == (
            case["water_count"],
            case["exceeds_all_feed_count"],
        )
        ax.plot(
            limits,
            value / limits,
            ls,
            color=INK,
            label=f"${case['carbonate_price_usd_t']:,.0f}/t · {above.sum()}/{len(x)} above",
        )
    above = waters.exceeds_all_feed_value_9000
    for mask, marker, color in ((above, "o", ORANGE), (~above, "s", BLUE)):
        ax.scatter(
            x[mask], y[mask], color=color, marker=marker, edgecolor=INK, zorder=3
        )
    mars = waters.loc[waters.water == "MarsHill"].iloc[0]
    ax.annotate(
        "Mars Hill",
        (mars.cost_usd_kg_precipitated_ca_mg, mars.precipitated_ca_mg_per_feed_li),
        xytext=(20, -35),
        textcoords="offset points",
        arrowprops={"arrowstyle": "-", "color": INK},
    )
    ax.set(
        yscale="log",
        xlabel="Softening cost (USD/kg Ca + Mg removed)",
        ylabel="Hardness removed (kg Ca + Mg/kg feed Li)",
    )
    ax.legend(title="Value of all feed lithium", loc="upper right")
    plt.show()


def parity():
    data = pd.DataFrame(
        read_json(STUDIES / "calibration_evidence/results/response_ledger.json")
    )
    data = data[~data.predicted.isin([None, "None"]) & ~data.limit.isin([None, "None"])]
    seo = data[(data.panel == "seo2025_figure2/forward") & (data.quantity == "D_Li")]
    scored = data[
        (data.fit == "Figiel")
        & data.panel.str.startswith("Raiguel/")
        & ~data.panel.str.contains("diagnostic|Fig11")
        & data.quantity.isin(["Li/Mg", "Li/Ca"])
    ]
    keys = set(zip(scored.quantity, scored.observed.astype(float).round(6)))
    all_data = pd.read_csv(
        STUDIES / "d2ehdtpa_buphen_ms2_prototype/results/all_data/parity.csv"
    )
    selected = all_data[
        [key in keys for key in zip(all_data.quantity, all_data.observed.round(6))]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    panels = [
        (seo[seo.fit == "set_C_low"], seo[seo.fit == "set_C_high"]),
        (
            selected[selected.quantity == "Li/Mg"],
            selected[selected.quantity == "Li/Ca"],
        ),
    ]
    assert (
        len(selected) == 44
        and (np.log10(selected.predicted / selected.observed).abs() <= 0.3).sum() == 36
    )
    for ax, groups, labels, title, limits in zip(
        axes,
        panels,
        [("Single-stage fit", "Cascade fit"), ("Li/Mg", "Li/Ca")],
        [
            "Independent · Seo lithium distribution",
            "Fitted · Raiguel metal selectivity",
        ],
        [(1e-4, 300), (0.1, 4500)],
    ):
        grid = np.asarray(limits)
        ax.fill_between(grid, grid / 10**0.3, grid * 10**0.3, color="0.9")
        ax.plot(grid, grid, color=INK, lw=1)
        for rows, label, marker, color in zip(
            groups, labels, ["o", "^"], [BLUE, ORANGE]
        ):
            x, y = rows.observed.astype(float), rows.predicted.astype(float)
            passed = (np.log10(y / x).abs() <= 0.3).sum()
            ax.scatter(
                x,
                y,
                marker=marker,
                edgecolor=color,
                facecolor="none",
                label=f"{label} · {passed}/{len(x)}",
            )
        ax.set(
            xlabel="Measured",
            ylabel="Predicted",
            xscale="log",
            yscale="log",
            xlim=limits,
            ylim=limits,
            title=title,
        )
        ax.legend(loc="upper left", fontsize=9)
    plt.show()


def screen(solved):
    rows = pd.read_csv(PAPER / "study_map_cells.csv")
    systems = rows[~rows.system.isin(["Count", "All systems"])]
    reached = (
        systems[~systems.outcome.isin(["not reached", "stopped"])]
        .groupby("step")
        .system.nunique()
    )
    counts = [
        systems.system.nunique(),
        *reached[["data and fit", "stage comparison", "process route"]],
    ]
    # Separate stage panels preserve exact abscissas when several recoveries approach 100%.
    fig = plt.figure(figsize=(11, 4.5), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1.4, 1, 1])
    left = fig.add_subplot(grid[:, 0])
    assert counts == [7, 5, 4, 2]
    bars = left.barh(
        ["Considered", "Fitted", "Staged", "Process routes"], counts, color=BLUE
    )
    left.invert_yaxis()
    left.bar_label(bars, padding=4)
    left.set(xlabel="Solvent systems", xlim=(0, 8), title="Screening")
    frame = pd.read_csv(sc.ROUND4 / "pmax_comparison.csv")
    for i, ((arm, (label, _)), style) in enumerate(
        zip(sc.SYSTEMS.items(), ["-", "--", "-.", ":"], strict=True)
    ):
        ax = fig.add_subplot(grid[i // 2, 1 + i % 2])
        family = frame[
            (frame.arm == arm) & (frame.comparison_set == "main comparison")
        ].sort_values("N")
        marker = sc.MARKERS[arm]
        ax.plot(
            family.N,
            family.recovery_pct,
            linestyle=style,
            marker=marker,
            color=sc.COLORS[arm],
            markerfacecolor="white",
            markeredgecolor=INK,
        )
        live = sc.reproduced_quantities(arm, solved[arm])["recovery_pct"]
        ax.plot(3, live, marker=marker, color=INK, markersize=7)
        ax.set(
            title=label,
            ylim=(0, 108),
            xlim=(0.8, 5.2),
            xticks=range(1, 6),
            yticks=[0, 50, 100],
        )
        if i >= 2:
            ax.set_xlabel("Countercurrent stages")
        if i % 2 == 0:
            ax.set_ylabel("Li extracted (%)")
    plt.show()


def solvent_gate(plants):
    rows = [plants["MarsHill", key][0] for key in ("all_data", "low", "high")]
    costs = [float(r["usd_t"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 2.7), layout="constrained")
    bars = ax.barh(
        ["D2EHDTPA/BuPhen", "HBTA/TOPO · single-stage fit", "HBTA/TOPO · cascade fit"],
        costs,
        color=[BLUE, "0.65", "0.65"],
    )
    ax.bar_label(bars, labels=[f"{round(v,-1):,.0f}" for v in costs], padding=4)
    ax.axvline(9000, color=INK, ls="--", label="2025 price · 9,000")
    ax.set(
        xlim=(0, 26000), xlabel=COST, title="Mars Hill · stand-alone crude carbonate"
    )
    ax.invert_yaxis()
    fig.legend(
        *ax.get_legend_handles_labels(), loc="outside lower center", frameon=False
    )
    plt.show()


def plant_costs(plants):
    phase = read_json(FIVE / "mars_hill_phase3_summary.json")
    shared = {r["water"]: r for r in phase["tier_1_3_softening_shared"]}
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.5), layout="constrained", sharey=True, sharex=True
    )
    for ax, allocation in zip(axes, ["Stand-alone", "Shared softening"]):
        for k, (fit, label, marker) in enumerate(
            [
                ("all_data", "D2/BuPhen", "o"),
                ("low", "HBTA single-stage fit", "s"),
                ("high", "HBTA cascade fit", "^"),
            ]
        ):
            costs = [float(plants[w, fit][0]["usd_t"]) for w in WATERS]
            if allocation.startswith("Shared") and k:
                key = "single_stage_fit" if fit == "low" else "cascade_fit"
                costs = [shared[w][key]["equipment_kept_usd_t"] for w in WATERS]
            ax.scatter(
                costs,
                np.arange(5) + 0.17 * (k - 1),
                marker=marker,
                color=BLUE if not k else ORANGE,
                label=label,
            )
        for case, ls in zip(scenarios(), ["-", "--", ":"]):
            ax.axvline(case["carbonate_price_usd_t"], color="0.45", ls=ls, lw=1)
        ax.set(
            yticks=range(5),
            yticklabels=LABELS,
            xlabel=COST,
            title=allocation,
            ylim=(4.6, -0.6),
        )
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    plt.show()


def accounts(plants):
    groups = {}
    for fit in ["all_data", "low", "high"]:
        row, plant = plants["MarsHill", fit]
        account = plant["levelized"]
        lines = (
            pd.Series(account["annual_cost_lines_usd"]) / account["annual_production_t"]
        )
        groups[fit] = {
            "BuPhen makeup": lines.get("BuPhen", 0),
            "HBTA makeup": lines.get("HBTA", 0),
            "Soda ash and sludge": lines.filter(regex="Na2CO3|^sludge$").sum(),
            "Equipment capital": lines.equipment_capital_recovery,
            "First fill": lines.first_fill_capital_recovery,
            "Chemical and waste overhead": lines.chemical_waste_overhead,
            "Fixed costs": lines.filter(
                regex="labor_cost|maintenance_and_material|quality_assurance|taxes_and_insurance|other_fixed|fixed_overhead"
            ).sum(),
        }
        groups[fit]["Other purchases and charges"] = lines.sum() - sum(
            groups[fit].values()
        )
        assert round(lines.sum(), -1) == round(float(row["usd_t"]), -1)
    table = pd.DataFrame(groups)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for k, (fit, label, marker) in enumerate(
        zip(table, ["D2/BuPhen", "HBTA single-stage fit", "HBTA cascade fit"], "os^")
    ):
        ax.scatter(
            table[fit],
            np.arange(len(table)) + 0.15 * (k - 1),
            marker=marker,
            label=label,
        )
    ax.set(
        yticks=range(len(table)),
        yticklabels=table.index,
        xlabel="Annual account / carbonate production (USD/t LCE)",
    )
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    plt.show()


def control_ladder():
    data = pd.read_csv(
        STUDIES / "modular_process/exploratory/mars_hill_uky_unfix/summary.csv"
    ).set_index("case")
    groups = [
        (
            "Individual releases",
            ["square", "O/A only", "BuPhen only", "S only", "strip A/O only"],
        ),
        (
            "Cumulative releases",
            ["square", "O/A only", "+ BuPhen", "+ S", "+ strip A/O"],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained", sharex=True)
    for ax, (title, names) in zip(axes, groups, strict=True):
        rows = data.loc[names]
        assert rows.status.eq("solved").all() and rows.strict_stage_certificate.all()
        for i, (name, row) in enumerate(rows.iterrows()):
            ax.plot(
                row.levelized_usd_t,
                i,
                marker="s" if name == "square" else "o",
                color=INK,
            )
            ax.text(
                row.levelized_usd_t + 320,
                i,
                f"{round(row.levelized_usd_t,-1):,.0f} · {row.recovery:.1%}",
                va="center",
                fontsize=9,
            )
        ax.set(
            yticks=range(len(names)),
            yticklabels=names,
            ylim=(len(names) - 0.5, -0.5),
            xlim=(14500, 29000),
            title=title,
            xlabel=COST,
        )
    plt.show()


def operating_sweeps():
    curve = pd.read_csv(FIVE / "mars_hill_deep_studies.csv")
    ladder = pd.read_csv(
        STUDIES / "modular_process/exploratory/mars_hill_uky_unfix/summary.csv"
    ).set_index("case")
    base = ladder.loc["retained n=4"]
    panels = [
        ("strip_ratio", "Strip aqueous/organic", "strip_aqueous_to_organic", 1),
        ("extraction", "Li extracted (%)", "extraction", 100),
        ("strip_yield", "Li stripped per pass (%)", None, 100),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), layout="constrained", sharey=True)
    for ax, (family, label, column, scale) in zip(axes, panels, strict=True):
        series = (
            curve.loc[curve.family == family, ["coordinate", "usd_t"]]
            .dropna()
            .astype(float)
        )
        if column:
            point = (base[column], base.levelized_usd_t)
            series.loc[len(curve)] = point
        else:
            point = tuple(series.loc[series.usd_t.idxmin()])
        series = series.sort_values("coordinate")
        ax.plot(
            scale * series.coordinate,
            series.usd_t,
            "o-",
            color=BLUE,
            markerfacecolor="white",
        )
        ax.plot(scale * point[0], point[1], "s", color=INK)
        ax.set_xlabel(label)
    axes[0].set_ylabel(COST)
    plt.show()


def sensitivity(plants):
    deep = pd.read_csv(FIVE / "mars_hill_deep_studies.csv", dtype={"coordinate": str})
    nominal = float(plants["MarsHill", "all_data"][0]["usd_t"])
    basis = read_json(FIVE / "mars_hill_phase3_summary.json")[
        "retained_mars_hill_basis"
    ]
    zero = basis["zero_buphen_price_usd_t"]
    slope = (
        basis["annualized_first_fill_kg_y"] + 1.2 * basis["buphen_makeup_kg_y"]
    ) / basis["annual_production_t"]
    price = (nominal - zero) / slope
    cases = {
        "BuPhen quote at 430 USD/kg": zero + 430 * slope,
        "No BuPhen makeup (first fill retained)": zero
        + price * basis["annualized_first_fill_kg_y"] / basis["annual_production_t"],
    }
    for family, coordinate, label in [
        ("strip_yield", "0.6", "Strip yield 60%"),
        ("capacity", "100", "Capacity 100 m³/h"),
        ("strip_ratio", "0.5", "Strip A/O 0.5"),
        ("extraction", "0.7", "Extraction target 70%"),
        ("fit_comparison", "fig7_exchange", "Three-response calibration"),
        ("heat_price", "0.0", "Free heat"),
    ]:
        cases[label] = deep.loc[
            (deep.family == family) & (deep.coordinate == coordinate), "usd_t"
        ].item()
    values = pd.Series(cases).sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.hlines(values.index, nominal, values, color="0.65", linewidth=3)
    ax.scatter(values, values.index, color=BLUE)
    ax.axvline(nominal, color=INK, label=f"Selected plant · {round(nominal,-1):,.0f}")
    ax.legend(loc="lower right")
    ax.set_xlabel(COST)
    plt.show()


def bridge_and_literature():
    phase = read_json(FIVE / "mars_hill_phase3_summary.json")
    fixed = next(
        r for r in phase["tier_1_1_bridge"] if r["label"] == "30 min conventional surge"
    )
    opt = pd.read_csv(FIVE / "mars_hill_optimistic_side_case.csv")
    best = opt[
        (opt.scenario == "conventional")
        & (opt.optimized_at_buphen_usd_kg == 430)
        & opt.least_cost_at_optimization_price
    ].iloc[0]
    costs = [
        fixed[k]
        for k in [
            "baseline_usd_t",
            "after_polishing_usd_t",
            "after_holdup_usd_t",
            "after_salting_out_usd_t",
            "after_reuse_usd_t",
        ]
    ] + [best.cost_at_430_usd_t]
    fig, (ax, lit) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    steps = [
        "Selected plant",
        "Polish to 10 mg/L",
        "30-minute surge",
        "Octanol salting-out",
        "Reuse condensate",
        "Reoptimize at 7 mg/L",
    ]
    basis = phase["retained_mars_hill_basis"]
    slope = (
        basis["annualized_first_fill_kg_y"] + 1.2 * basis["buphen_makeup_kg_y"]
    ) / basis["annual_production_t"]
    targets = (
        (9000 - basis["zero_buphen_price_usd_t"]) / slope,
        fixed["break_even_buphen_usd_kg"],
        best.break_even_buphen_usd_kg,
    )
    for index, target in zip((0, 4, 5), targets):
        steps[index] += f"\nBuPhen target {target:.0f} USD/kg"
    ax.barh(steps, costs, color=[BLUE, "0.73", "0.73", "0.73", BLUE, ORANGE])
    for y, cost in enumerate(costs):
        ax.text(cost + 200, y, f"{round(cost,-1):,.0f}", va="center", fontsize=9)
    ax.set(xlim=(0, 19000), title="Mars Hill · cumulative savings", xlabel=COST)
    ax.invert_yaxis()
    ax.axvline(9000, color=INK, ls=":")
    literature = pd.read_csv(PAPER / "literature_values.csv").set_index("macro")
    values = literature.value * literature.scale
    sources = [
        ("Kim · high-Mg SX, levelized", "KimIntegratedCost", "KimIntegratedCost"),
        ("Zhang · geothermal SX, reagents", "ZhangGeoCost", "ZhangGeoCost"),
        ("Leece & Jiang · IX, operating", "LeeceMontneyCost", "LeeceDuvernayCost"),
        (
            "Gallardo · cash to all-in sustaining",
            "SwaCashCost",
            "SwaAllInSustainingCost",
        ),
    ]
    for y, (_, lo, hi) in enumerate(sources):
        a, b = values[["Literature" + lo, "Literature" + hi]]
        lit.plot([a, b], [y, y], "o-", color=INK)
    lit.scatter([costs[0]], [len(sources)], marker="D", color=BLUE)
    lit.set(
        yticks=range(5),
        yticklabels=[s[0] for s in sources] + ["Mars Hill D2 · levelized"],
        title="Published processes",
        xlabel="USD/t LCE on each source’s basis",
    )
    lit.invert_yaxis()
    plt.show()


def finishing():
    results = pd.read_csv(FINISH / "five_water_battery_grade.csv")
    checks = read_json(FINISH / "end_to_end_summary.json")["diagnostics"]
    expected = {(c["water"], c["route"]) for c in checks if c["status"] == "optimal"}
    assert set(zip(results.water, results.route)) == expected
    for _, group in results.groupby("water"):
        assert list(group.sort_values("gate_usd_t").route) == list(
            group.sort_values("total_usd_t").route
        )
    mars = (
        results[results.water == "MarsHill"]
        .sort_values("gate_usd_t")
        .reset_index(drop=True)
    )
    fig, (ax, sites) = plt.subplots(1, 2, figsize=(12.6, 4.4), layout="constrained")
    ax.hlines(mars.index, mars.gate_usd_t, mars.total_usd_t, color="0.6")
    ax.scatter(
        mars.gate_usd_t,
        mars.index,
        marker="s",
        facecolor="none",
        edgecolor=BLUE,
        label="Crude plant gate",
    )
    ax.scatter(
        mars.total_usd_t, mars.index, marker="D", color=INK, label="Finished carbonate"
    )
    for i, cost in enumerate(mars.total_usd_t):
        ax.annotate(
            f"{cost:,.0f}",
            (cost, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    ax.set(
        yticks=mars.index,
        yticklabels=mars.route,
        xlabel="USD/t of respective carbonate product",
        xlim=(7500, 24500),
        title="Mars Hill · five-step finishing extension",
    )
    # Offset each route within a water so neighboring costs remain distinguishable.
    routes = [
        "D2",
        "HBTA single-stage",
        "HBTA cascade",
        "HBTA single-stage shared",
        "HBTA cascade shared",
    ]
    labels = ["D2", "HBTA single", "HBTA cascade", "Shared single", "Shared cascade"]
    for route, label, marker, shift in zip(
        routes,
        labels,
        ["o", "s", "^", "D", "v"],
        np.linspace(-0.28, 0.28, 5),
        strict=True,
    ):
        five = results[results.route == route].set_index("water").loc[WATERS]
        sites.scatter(
            five.total_usd_t,
            np.arange(5) + shift,
            marker=marker,
            facecolor="white",
            edgecolor=INK,
            label=label,
        )
    sites.set(
        yticks=range(5),
        yticklabels=LABELS,
        ylim=(4.6, -0.6),
        title="Five waters · finished carbonate",
        xlabel="USD/t finished LCE",
    )
    sites.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="upper left", fontsize=8)
    sites.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3, fontsize=8)
    plt.show()
