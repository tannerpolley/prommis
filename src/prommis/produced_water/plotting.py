#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Visualization helpers for the produced-water lithium extraction flowsheet and tutorial."""

import pyomo.environ as pe

LCE_BENCHMARKS = {
    "Low": 9000,
    "Medium": 17500,
    "High": 20900,
}

_PALETTE = {
    "capex": "#0072B2",
    "fom": "#56B4E9",
    "buphen": "#E69F00",
    "other_vom": "#009E73",
    "accent": "#D55E00",
    "slate": "#4D4D4D",
}


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def extraction_profile(cascade):
    """Return feed and stage-by-stage aqueous lithium depletion and Li/Na selectivity."""
    feed_li = float(cascade.case.feeds[0]["lithium-cation"])
    rows = [
        {
            "Stage": "Feed",
            "Aqueous Li (mol/L feed)": feed_li,
            "Cumulative Li extracted (%)": 0.0,
            "Li/Na selectivity": None,
        }
    ]
    for k in cascade.fs.stages:
        outlet = cascade.fs.stage[k].outlet
        li = pe.value(outlet["lithium-cation"])
        na = pe.value(outlet["sodium-cation"])
        selectivity = (pe.value(outlet["lib2a"]) / pe.value(outlet["naa"])) / (li / na)
        rows.append(
            {
                "Stage": f"Stage {k}",
                "Aqueous Li (mol/L feed)": li,
                "Cumulative Li extracted (%)": 100.0 * (1.0 - li / feed_li),
                "Li/Na selectivity": selectivity,
            }
        )
    return rows


def plot_extraction_profile(cascade, *, show=True):
    """Plot stage-by-stage aqueous lithium depletion and Li/Na selectivity."""
    import matplotlib.pyplot as plt

    rows = extraction_profile(cascade)
    stages = list(range(len(rows)))
    labels = [r["Stage"] for r in rows]
    aq_li = [r["Aqueous Li (mol/L feed)"] for r in rows]
    sel_stages = stages[1:]
    sel_labels = labels[1:]
    selectivities = [r["Li/Na selectivity"] for r in rows[1:]]

    fig, (ax_li, ax_sel) = plt.subplots(1, 2, figsize=(8.2, 3.2), layout="constrained")
    ax_li.plot(stages, aq_li, "o-", color=_PALETTE["capex"], lw=2, ms=6)
    ax_li.set(
        xticks=stages,
        xticklabels=labels,
        ylabel="Aqueous Li (mol/L feed)",
        title="Aqueous lithium depletion",
    )
    _style_axes(ax_li)

    ax_sel.plot(
        sel_stages, selectivities, "o-", color=_PALETTE["other_vom"], lw=2, ms=6
    )
    ax_sel.set(
        xticks=sel_stages,
        xticklabels=sel_labels,
        ylabel="Li/Na separation factor",
        title="Stage Li/Na selectivity",
    )
    _style_axes(ax_sel)

    if show:
        plt.show()
    return rows


def plot_cost_breakdown(
    cases,
    *,
    title="Delivered LCE cost breakdown (QGESS / REECosting)",
    benchmarks=None,
    show=True,
):
    """Plot stacked CAPEX, FOM, BuPhen makeup, and other VOM against LCE benchmarks."""
    import matplotlib.pyplot as plt

    benchmarks = LCE_BENCHMARKS if benchmarks is None else benchmarks
    labels = list(cases.keys())
    capex = [cases[k]["capex_usd_t"] for k in labels]
    fom = [cases[k]["fom_usd_t"] for k in labels]
    has_buphen = all("buphen_vom_usd_t" in cases[k] for k in labels)
    x = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(7.8, 3.8), layout="constrained")
    ax.bar(x, capex, width=0.50, color=_PALETTE["capex"], label="Annualized CAPEX")
    ax.bar(x, fom, width=0.50, bottom=capex, color=_PALETTE["fom"], label="Fixed O&M")
    base = [c + f for c, f in zip(capex, fom)]
    if has_buphen:
        buphen = [cases[k]["buphen_vom_usd_t"] for k in labels]
        other_vom = [cases[k]["other_vom_usd_t"] for k in labels]
        ax.bar(
            x,
            buphen,
            width=0.50,
            bottom=base,
            color=_PALETTE["buphen"],
            label="BuPhen makeup",
        )
        base_ov = [b + bp for b, bp in zip(base, buphen)]
        ax.bar(
            x,
            other_vom,
            width=0.50,
            bottom=base_ov,
            color=_PALETTE["other_vom"],
            label="Other variable O&M",
        )
        totals = [b + ov for b, ov in zip(base_ov, other_vom)]
    else:
        vom = [cases[k]["vom_usd_t"] for k in labels]
        ax.bar(
            x,
            vom,
            width=0.50,
            bottom=base,
            color=_PALETTE["other_vom"],
            label="Variable O&M",
        )
        totals = [b + v for b, v in zip(base, vom)]

    for i, total in enumerate(totals):
        ax.text(
            i,
            total + 380,
            f"${total:,.0f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9,
        )

    ymax = max(max(totals), max(benchmarks.values())) * 1.18
    for (name, price), ls in zip(benchmarks.items(), ("--", "-.", ":")):
        ax.axhline(price, color=_PALETTE["slate"], ls=ls, lw=1.15)
        ax.text(
            len(labels) - 0.52,
            price + 240,
            f"{name} ${price:,.0f}",
            ha="right",
            va="bottom",
            fontsize=8,
            color=_PALETTE["slate"],
        )

    ax.set(
        xticks=x,
        xticklabels=labels,
        ylabel="Delivered cost (USD/t LCE)",
        ylim=(0, ymax),
        title=title,
    )
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
    _style_axes(ax)
    if show:
        plt.show()
    return fig, ax


def plot_purge_tradeoff(rows, na_limit=100.0, *, show=True):
    """Plot delivered cost against product sodium across finishing-bleed settings."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
    xs = [r["Na (mg/kg carbonate)"] for r in rows]
    ys = [r["Cost (USD/t)"] for r in rows]
    ax.plot(xs, ys, "o-", color=_PALETTE["capex"], lw=2, ms=6)
    ax.axvline(
        na_limit,
        linestyle="--",
        color=_PALETTE["accent"],
        lw=1.4,
        label=f"Battery-grade Na limit ({na_limit:.0f} mg/kg)",
    )
    for r in rows:
        ax.annotate(
            f"{r['Bleed (%)']:.2g}% bleed",
            (r["Na (mg/kg carbonate)"], r["Cost (USD/t)"]),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax.margins(x=0.28, y=0.22)
    ax.set(
        xlabel="Product sodium (mg Na / kg Li2CO3)",
        ylabel="Delivered cost (USD/t LCE)",
        title="Finishing bleed vs. sodium specification",
    )
    ax.legend(frameon=False, loc="best")
    _style_axes(ax)
    if show:
        plt.show()
    return fig, ax


def plot_cost_uncertainty(
    samples,
    *,
    benchmarks=None,
    title="Delivered-cost uncertainty (Monte Carlo draws)",
    show=True,
):
    """Plot a histogram of Monte Carlo delivered costs against LCE market benchmarks."""
    import matplotlib.pyplot as plt

    benchmarks = LCE_BENCHMARKS if benchmarks is None else benchmarks
    fig, ax = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    ax.hist(samples, bins=35, color=_PALETTE["capex"], alpha=0.82, edgecolor="white")
    ymax = ax.get_ylim()[1]
    for (label, price), ls in zip(benchmarks.items(), ("--", "-.", ":")):
        color = _PALETTE["accent"] if label == "Medium" else _PALETTE["slate"]
        ax.axvline(price, color=color, ls=ls, lw=1.4)
        ax.text(
            price + 140,
            ymax * 0.86,
            f"{label}\n${price:,.0f}",
            fontsize=8,
            color=color,
        )
    ax.set(
        xlabel="Delivered cost (USD/t LCE)",
        ylabel="Monte Carlo draws",
        title=title,
    )
    _style_axes(ax)
    if show:
        plt.show()
    return fig, ax
