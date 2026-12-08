#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Visualization helpers for the produced-water lithium extraction flowsheet and tutorial."""

from dataclasses import dataclass

import pyomo.environ as pe

LCE_BENCHMARKS = {
    "Low": 9000,
    "Medium": 17500,
    "High": 20900,
}

_PALETTE = {
    "bg": "#FFFFFF",
    "ink": "#1E293B",
    "ink_secondary": "#475569",
    "muted": "#64748B",
    "rule": "#E2E8F0",
    "rule_strong": "#CBD5E1",
    "dim_fill": "#F8FAFC",
    "dim_border": "#DCE4EC",
    "dim_ink": "#94A3B8",
    "dim_sub": "#B0BCCB",
    "dim_pipe": "#CBD5E1",
    "eos_accent": "#1D5B8A",
    "eos_fill": "#EDF5FA",
    "eos_halo": "#2B74A8",
    "alg_accent": "#475569",
    "alg_fill": "#FFFFFF",
    "alg_border": "#94A3B8",
    "pipe_main": "#334155",
    "pipe_organic": "#B86B2B",
    "pipe_co2": "#2A7B88",
    "pipe_bleed": "#7C56A8",
    "capex": "#2A66AD",
    "fom": "#6AA8EC",
    "buphen": "#E8922A",
    "other_vom": "#16A085",
    "accent": "#D55E00",
    "band_fill": "#EEF1F5",
    "band_rule": "#8A94A3",
}

_COST_PARTS = (
    ("capex_usd_t", "Annualized CAPEX", _PALETTE["capex"]),
    ("fom_usd_t", "Fixed O&M", _PALETTE["fom"]),
    ("buphen_vom_usd_t", "BuPhen makeup", _PALETTE["buphen"]),
    ("other_vom_usd_t", "Other variable O&M", _PALETTE["other_vom"]),
)

# Retained Mars Hill one-at-a-time sensitivity highlights (33-input screening around $16,053/t).
MARS_HILL_SENSITIVITY_DRIVERS = (
    {
        "label": "Strip yield 60% vs. 94% (grade restored)",
        "low": 0.0,
        "high": 7144.0,
        "on_spec": True,
    },
    {
        "label": "Smaller plant scale (100 vs. 1,000 m³/h)",
        "low": 0.0,
        "high": 6058.0,
        "on_spec": True,
    },
    {
        "label": "BuPhen reagent price ($430–$700/kg)",
        "low": -1908.0,
        "high": 1798.0,
        "on_spec": True,
    },
    {
        "label": "Extractant supply ratio (S = 1.0)",
        "low": 0.0,
        "high": 3489.0,
        "on_spec": True,
    },
    {
        "label": "Entrained solvent loss (7 mg/L)",
        "low": -3022.0,
        "high": 0.0,
        "on_spec": False,
    },
    {
        "label": "BuPhen molarity (0.3–0.6 M)",
        "low": 0.0,
        "high": 2712.0,
        "on_spec": False,
    },
    {
        "label": "Strip A/O ratio (0.5 vs. 0.2)",
        "low": 0.0,
        "high": 2591.0,
        "on_spec": False,
    },
    {
        "label": "Li–HCO₃ ePC-SAFT kᵢⱼ (fit range)",
        "low": -8.4,
        "high": 8.2,
        "on_spec": True,
    },
)

# Retained Mars Hill gross engineering levers toward the $9,000/t Low benchmark.
MARS_HILL_ENGINEERING_LEVERS = (
    {"label": "Simultaneous optimum", "kind": "total", "value": 16053.0},
    {"label": "Polish outlets to 10 mg/L", "kind": "delta", "value": -2810.0},
    {"label": "Salt out octanol loss", "kind": "delta", "value": -1960.0},
    {"label": "30-min surge tank", "kind": "delta", "value": -170.0},
    {"label": "Reuse MVR condensate", "kind": "delta", "value": -150.0},
    {"label": "After all four levers", "kind": "subtotal", "value": 10959.0},
    {
        "label": "Re-optimized ($430/kg BuPhen)",
        "kind": "target",
        "value": 9575.0,
    },
)

_FONT_STACK = ["Inter", "DejaVu Sans", "Liberation Sans", "Arial", "sans-serif"]


@dataclass(frozen=True)
class _UnitSpec:
    key: str
    label: str
    subtitle: str
    row: int
    col: int
    kind: str
    icon: str


_UNITS = (
    _UnitSpec(
        "extract",
        "Extractor",
        "PrOMMiS SolventExtraction",
        0,
        0,
        "eos",
        "mixer_settler",
    ),
    _UnitSpec(
        "strip", "Stripper", "PrOMMiS SolventExtraction", 0, 1, "alg", "mixer_settler"
    ),
    _UnitSpec("clean", "Clarifier", "Pyomo Block", 0, 2, "alg", "clarifier"),
    _UnitSpec("evaporate", "Evaporator", "Pyomo Block", 0, 3, "alg", "evaporator"),
    _UnitSpec(
        "carbonate",
        "Precipitator",
        "Precipitator · Mixer · Sep.",
        0,
        4,
        "eos",
        "crystallizer",
    ),
    _UnitSpec("wash", "Cake Washer", "IDAES UnitModelBlock", 1, 0, "alg", "filter"),
    _UnitSpec(
        "cold_bicarb", "Bicarbonator", "IDAES UnitModelBlock", 1, 1, "eos", "bicarb"
    ),
    _UnitSpec("ix_resin", "IX Polisher", "IDAES UnitModelBlock", 1, 2, "alg", "column"),
    _UnitSpec(
        "hot_recryst",
        "Decarbonator",
        "IDAES UnitModelBlock",
        1,
        3,
        "eos",
        "crystallizer",
    ),
    _UnitSpec("dry_mill", "Dryer & Mill", "IDAES UnitModelBlock", 1, 4, "alg", "dryer"),
)

_UNIT_MAP = {u.key: u for u in _UNITS}


def _base_rc():
    return {
        "font.size": 9,
        "font.family": "sans-serif",
        "font.sans-serif": _FONT_STACK,
        "text.parse_math": False,
        "axes.edgecolor": _PALETTE["rule_strong"],
        "axes.linewidth": 0.9,
        "text.color": _PALETTE["ink"],
        "axes.labelcolor": _PALETTE["ink_secondary"],
        "xtick.color": _PALETTE["ink_secondary"],
        "ytick.color": _PALETTE["ink_secondary"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": _PALETTE["bg"],
        "axes.facecolor": _PALETTE["bg"],
    }


def _usd(val):
    return f"${val:,.0f}"


def _draw_equipment_icon(ax, icon, cx, cy, color, fill, lw=1.25, zorder=4):
    """Draw a minimalist engineering equipment glyph centered at (cx, cy)."""
    import matplotlib.patches as mpatches
    import numpy as np
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

    if icon == "mixer_settler":
        w, h = 0.68, 0.34
        x0, y0 = cx - w / 2, cy - h / 2 - 0.03
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.05",
                facecolor=fill,
                edgecolor=color,
                linewidth=lw,
                zorder=zorder,
            )
        )
        div_x = x0 + 0.25
        ax.plot(
            [div_x, div_x],
            [y0, y0 + h],
            color=color,
            lw=lw * 0.8,
            zorder=zorder + 0.2,
        )
        sx = x0 + 0.125
        ax.plot(
            [sx, sx],
            [y0 + 0.09, y0 + h + 0.10],
            color=color,
            lw=lw * 0.85,
            zorder=zorder + 0.3,
        )
        ax.add_patch(
            Rectangle(
                (sx - 0.045, y0 + h + 0.08),
                0.09,
                0.055,
                facecolor=fill,
                edgecolor=color,
                lw=lw * 0.85,
                zorder=zorder + 0.4,
            )
        )
        ax.plot(
            [sx - 0.07, sx + 0.07],
            [y0 + 0.06, y0 + 0.12],
            color=color,
            lw=lw * 0.9,
            zorder=zorder + 0.3,
        )
        ax.plot(
            [sx - 0.07, sx + 0.07],
            [y0 + 0.12, y0 + 0.06],
            color=color,
            lw=lw * 0.9,
            zorder=zorder + 0.3,
        )
        ax.plot(
            [div_x + 0.03, x0 + w - 0.03],
            [y0 + h * 0.42, y0 + h * 0.42],
            color=color,
            lw=lw * 0.75,
            alpha=0.7,
            zorder=zorder + 0.2,
        )
    elif icon == "clarifier":
        w, h = 0.46, 0.36
        x0, y0 = cx - w / 2, cy - h / 2 - 0.04
        verts = [
            (x0, y0 + h),
            (x0 + w, y0 + h),
            (x0 + w, y0 + 0.12),
            (cx, y0),
            (x0, y0 + 0.12),
        ]
        ax.add_patch(
            Polygon(
                verts,
                closed=True,
                facecolor=fill,
                edgecolor=color,
                lw=lw,
                zorder=zorder,
            )
        )
        ax.plot(
            [cx, cx],
            [y0 + 0.13, y0 + h + 0.10],
            color=color,
            lw=lw * 0.85,
            zorder=zorder + 0.3,
        )
        ax.add_patch(
            Rectangle(
                (cx - 0.045, y0 + h + 0.08),
                0.09,
                0.055,
                facecolor=fill,
                edgecolor=color,
                lw=lw * 0.85,
                zorder=zorder + 0.4,
            )
        )
        ax.plot(
            [cx - 0.08, cx + 0.08],
            [y0 + 0.11, y0 + 0.16],
            color=color,
            lw=lw * 0.9,
            zorder=zorder + 0.3,
        )
        ax.plot(
            [cx - 0.08, cx + 0.08],
            [y0 + 0.16, y0 + 0.11],
            color=color,
            lw=lw * 0.9,
            zorder=zorder + 0.3,
        )
    elif icon == "evaporator":
        w, h = 0.44, 0.42
        x0, y0 = cx - w / 2, cy - h / 2 - 0.01
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.11",
                facecolor=fill,
                edgecolor=color,
                lw=lw,
                zorder=zorder,
            )
        )
        ax.plot(
            [x0 + 0.03, x0 + w - 0.03],
            [y0 + 0.21, y0 + 0.21],
            color=color,
            lw=lw * 0.65,
            alpha=0.55,
            zorder=zorder + 0.2,
        )
        zx = np.linspace(x0 + 0.08, x0 + w - 0.08, 6)
        zy = y0 + 0.06 + np.array([0.0, 0.10, 0.0, 0.10, 0.0, 0.10])
        ax.plot(zx, zy, color=color, lw=lw * 0.8, zorder=zorder + 0.3)
    elif icon in ("crystallizer", "bicarb"):
        w, h = (0.48, 0.36) if icon == "crystallizer" else (0.46, 0.38)
        r_size = 0.08 if icon == "crystallizer" else 0.10
        x0, y0 = cx - w / 2, cy - h / 2 - 0.03
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle=f"round,pad=0.0,rounding_size={r_size}",
                facecolor=fill,
                edgecolor=color,
                lw=lw,
                zorder=zorder,
            )
        )
        ax.plot(
            [cx, cx],
            [y0 + 0.10, y0 + h + 0.10],
            color=color,
            lw=lw * 0.85,
            zorder=zorder + 0.3,
        )
        ax.add_patch(
            Rectangle(
                (cx - 0.045, y0 + h + 0.08),
                0.09,
                0.055,
                facecolor=fill,
                edgecolor=color,
                lw=lw * 0.85,
                zorder=zorder + 0.4,
            )
        )
        ax.plot(
            [cx - 0.08, cx + 0.08],
            [y0 + 0.08, y0 + 0.13],
            color=color,
            lw=lw * 0.9,
            zorder=zorder + 0.3,
        )
        ax.plot(
            [cx - 0.08, cx + 0.08],
            [y0 + 0.13, y0 + 0.08],
            color=color,
            lw=lw * 0.9,
            zorder=zorder + 0.3,
        )
        if icon == "crystallizer":
            for dx, dy in [(-0.14, 0.08), (0.14, 0.06), (0.09, 0.14)]:
                ax.plot(
                    cx + dx,
                    y0 + dy,
                    marker="D",
                    markersize=3.0,
                    markerfacecolor="none",
                    markeredgecolor=color,
                    markeredgewidth=0.85,
                    zorder=zorder + 0.4,
                )
        else:
            for dx, dy, rad in [
                (-0.13, 0.22, 0.024),
                (-0.09, 0.29, 0.018),
                (0.12, 0.25, 0.022),
            ]:
                ax.add_patch(
                    mpatches.Circle(
                        (cx + dx, y0 + dy),
                        rad,
                        facecolor="none",
                        edgecolor=color,
                        lw=0.8,
                        zorder=zorder + 0.4,
                    )
                )
    elif icon == "filter":
        w, h = 0.36, 0.42
        x0, y0 = cx - w / 2, cy - h / 2 - 0.01
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.05",
                facecolor=fill,
                edgecolor=color,
                lw=lw,
                zorder=zorder,
            )
        )
        for ox in (-0.08, 0.0, 0.08):
            ax.plot(
                [cx + ox - 0.03, cx + ox + 0.03],
                [y0 + 0.09, y0 + h - 0.09],
                color=color,
                lw=lw * 0.78,
                zorder=zorder + 0.2,
            )
        ax.plot(
            [x0 + 0.04, x0 + w - 0.04],
            [y0 + 0.09, y0 + 0.09],
            color=color,
            lw=lw * 0.65,
            alpha=0.6,
            zorder=zorder + 0.2,
        )
    elif icon == "column":
        w, h = 0.26, 0.46
        x0, y0 = cx - w / 2, cy - h / 2 - 0.01
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.11",
                facecolor=fill,
                edgecolor=color,
                lw=lw,
                zorder=zorder,
            )
        )
        y_lo, y_hi = y0 + 0.11, y0 + h - 0.11
        ax.plot(
            [x0, x0 + w], [y_lo, y_lo], color=color, lw=lw * 0.7, zorder=zorder + 0.2
        )
        ax.plot(
            [x0, x0 + w], [y_hi, y_hi], color=color, lw=lw * 0.7, zorder=zorder + 0.2
        )
        ax.plot(
            [x0 + 0.02, x0 + w - 0.02],
            [y_lo, y_hi],
            color=color,
            lw=lw * 0.7,
            zorder=zorder + 0.2,
        )
        ax.plot(
            [x0 + 0.02, x0 + w - 0.02],
            [y_hi, y_lo],
            color=color,
            lw=lw * 0.7,
            zorder=zorder + 0.2,
        )
    elif icon == "dryer":
        w, h = 0.64, 0.28
        x0, y0 = cx - w / 2, cy - h / 2 - 0.01
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.06",
                facecolor=fill,
                edgecolor=color,
                lw=lw,
                zorder=zorder,
            )
        )
        zx = np.linspace(x0 + 0.08, x0 + w - 0.08, 7)
        zy = cy - 0.01 + np.array([0.0, 0.07, -0.07, 0.07, -0.07, 0.07, 0.0])
        ax.plot(zx, zy, color=color, lw=lw * 0.85, zorder=zorder + 0.3)


def _draw_poly_arrow(ax, points, color, lw=1.6, ls="-", zorder=2, mutation_scale=12.0):
    """Draw a clean orthogonal polyline ending in a filled arrowhead."""
    from matplotlib.patches import FancyArrowPatch

    if len(points) >= 3:
        ax.plot(
            [p[0] for p in points[:-1]],
            [p[1] for p in points[:-1]],
            color=color,
            lw=lw,
            ls=ls,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            color=color,
            linewidth=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def plot_flowsheet(
    highlight=None,
    *,
    show_bleed_return=False,
    title=None,
    subtitle=None,
    feed_label="Produced water",
    product_label="Battery-grade\nLi₂CO₃",
    figsize=None,
    ax=None,
    show=True,
    model=None,
    row=None,
):
    """Render the unified 10-unit produced-water lithium PFD with optional spotlighting.

    Draws crisp equipment symbols directly on the flow lines with filled-blue unit pills
    for ePC-SAFT equilibrium units, outlined white pills for algebraic balance units, and
    a quiet dashed frame around the modular, extraction-agnostic finishing package.

    Pass a solved ``model`` (and optionally its ``row`` from ``solve_system``) to stamp the
    numbered streams S1-S12 of ``detailed_stream_table`` on the PFD with solved callouts.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    hl_set = set(highlight) if highlight is not None else None
    is_spotlight = bool(hl_set)
    draw_bleed = bool(show_bleed_return or (is_spotlight and "bleed_return" in hl_set))

    def unit_active(key):
        return (not is_spotlight) or (key in hl_set)

    def stream_active(*keys):
        return (not is_spotlight) or any(k in hl_set for k in keys)

    # Half-widths of the raw equipment glyphs so pipes connect cleanly to vessel walls
    icon_half_w = {
        "mixer_settler": 0.44,
        "clarifier": 0.30,
        "evaporator": 0.29,
        "crystallizer": 0.31,
        "bicarb": 0.30,
        "filter": 0.24,
        "column": 0.18,
        "dryer": 0.41,
    }

    x_min, x_max = 0.18, 13.02
    y_min = -0.05 if model is None else -1.55
    if model is None:
        y_max = 6.45 if title else 5.66
    else:
        y_max = 6.50 if title else 5.80

    with plt.rc_context(_base_rc()):
        if ax is None:
            fig_w = 11.2
            fig_h = round(fig_w * (y_max - y_min) / (x_max - x_min) + 0.04, 2)
            fig, ax = plt.subplots(figsize=figsize or (fig_w, fig_h), dpi=180)
        else:
            fig = ax.figure

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.axis("off")

        x_cols = [2.35, 4.45, 6.55, 8.65, 10.75]
        y_rows = [4.55, 1.48]
        pill_w, pill_h = 1.48, 0.38
        pill_dy = -0.58  # pill center below equipment center

        def center(key):
            u = _UNIT_MAP[key]
            return x_cols[u.col], y_rows[u.row]

        def hw(key):
            return icon_half_w[_UNIT_MAP[key].icon]

        if model is not None and title and subtitle is None and row:
            subtitle = (
                f"Delivered cost {_usd(row['total_usd_t'])}/t LCE  ·  "
                f"{row['purity_pct']:.3f} wt% Li₂CO₃  ·  {row['Na_ppm']:.1f} ppm Na"
            )
        if title:
            title_y = 6.22 if model is None else 6.28
            sub_y = 5.88 if model is None else 5.94
            ax.text(
                0.22,
                title_y,
                title,
                fontsize=12.6,
                fontweight="bold",
                color=_PALETTE["ink"],
                ha="left",
                va="center",
                parse_math=False,
            )
            if subtitle:
                ax.text(
                    0.22,
                    sub_y,
                    subtitle,
                    fontsize=8.6,
                    color=_PALETTE["muted"],
                    ha="left",
                    va="center",
                    parse_math=False,
                )

        # Clean pill-badge legend matching the unit pills directly (zero checkbox look)
        leg_y = y_rows[0] + (0.88 if model is None else 1.02)
        pw_eos, pw_alg, ph_leg = 2.48, 1.48, 0.28
        if draw_bleed:
            lx1, lx2, lx3 = 5.10, 7.82, 9.65
        else:
            lx1, lx2, lx3 = 7.12, 9.86, None

        ax.add_patch(
            FancyBboxPatch(
                (lx1, leg_y - ph_leg / 2),
                pw_eos,
                ph_leg,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor=_PALETTE["eos_accent"],
                edgecolor=_PALETTE["eos_accent"],
                lw=1.1,
            )
        )
        ax.text(
            lx1 + pw_eos / 2,
            leg_y,
            "ePC-SAFT (EpcsaftBlock)",
            fontsize=7.6,
            fontweight="bold",
            color="#FFFFFF",
            va="center",
            ha="center",
            parse_math=False,
        )
        ax.add_patch(
            FancyBboxPatch(
                (lx2, leg_y - ph_leg / 2),
                pw_alg,
                ph_leg,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor="#FFFFFF",
                edgecolor=_PALETTE["alg_border"],
                lw=1.1,
            )
        )
        ax.text(
            lx2 + pw_alg / 2,
            leg_y,
            "Algebraic",
            fontsize=7.6,
            fontweight="bold",
            color=_PALETTE["ink"],
            va="center",
            ha="center",
            parse_math=False,
        )
        if draw_bleed and lx3 is not None:
            ax.plot(
                [lx3, lx3 + 0.42],
                [leg_y, leg_y],
                color=_PALETTE["pipe_bleed"],
                lw=1.9,
                ls=(0, (4.5, 2.5)),
            )
            ax.text(
                lx3 + 0.52,
                leg_y,
                "Bleed return",
                fontsize=8.0,
                color=_PALETTE["pipe_bleed"],
                fontweight="bold",
                va="center",
                ha="left",
                parse_math=False,
            )

        # Quiet section eyebrow labels
        for row_idx, sec_label in enumerate(["UPSTREAM", "FINISHING"]):
            eyebrow_y = leg_y if row_idx == 0 else y_rows[row_idx] + 0.94
            ax.text(
                0.22,
                eyebrow_y,
                sec_label,
                fontsize=7.6,
                fontweight="bold",
                color=_PALETTE["muted"],
                ha="left",
                va="center",
                parse_math=False,
            )
            ax.plot(
                [0.22, 0.96],
                [eyebrow_y - 0.14, eyebrow_y - 0.14],
                color=_PALETTE["rule_strong"],
                lw=0.95,
            )

        # Quiet dashed frame grouping the modular, extraction-agnostic finishing package
        fin_keys = ("wash", "cold_bicarb", "ix_resin", "hot_recryst", "dry_mill")
        fin_active = (not is_spotlight) or any(k in hl_set for k in fin_keys)
        pkg_x0 = x_cols[0] - pill_w / 2 - 0.18
        pkg_x1 = x_cols[-1] + pill_w / 2 + 0.14
        pkg_y0 = y_rows[1] + pill_dy - pill_h / 2 - 0.30
        pkg_y1 = y_rows[1] + 0.62
        ax.add_patch(
            FancyBboxPatch(
                (pkg_x0, pkg_y0),
                pkg_x1 - pkg_x0,
                pkg_y1 - pkg_y0,
                boxstyle="round,pad=0.0,rounding_size=0.18",
                facecolor="#F8FAFC" if (is_spotlight and fin_active) else "none",
                edgecolor=(
                    _PALETTE["eos_accent"]
                    if (is_spotlight and fin_active)
                    else _PALETTE["rule_strong"]
                ),
                linewidth=1.25 if (is_spotlight and fin_active) else 1.0,
                linestyle=(0, (4.5, 3.0)),
                zorder=1.0,
            )
        )
        ax.text(
            pkg_x0 + 0.14,
            pkg_y0 - 0.14,
            "Modular battery-grade Li₂CO₃ finishing package (extraction-agnostic: SX, DLE, or NF)",
            fontsize=7.7,
            color=(
                _PALETTE["eos_accent"]
                if (is_spotlight and fin_active)
                else _PALETTE["muted"]
            ),
            ha="left",
            va="top",
            parse_math=False,
        )

        # Draw crisp equipment glyphs directly on the flow line + filled/outlined pills below
        for u in _UNITS:
            cx, cy = x_cols[u.col], y_rows[u.row]
            active = unit_active(u.key)
            if active:
                icon_col = _PALETTE["ink"]
                icon_fill = "#F8FAFC"
                if u.kind == "eos":
                    pill_fill = _PALETTE["eos_accent"]
                    pill_edge = _PALETTE["eos_accent"]
                    pill_txt = "#FFFFFF"
                    sub_col = _PALETTE["eos_accent"]
                else:
                    pill_fill = "#FFFFFF"
                    pill_edge = _PALETTE["alg_accent"]
                    pill_txt = _PALETTE["ink"]
                    sub_col = _PALETTE["muted"]
                lw = 1.45 if is_spotlight else 1.3
                if is_spotlight:
                    halo_col = (
                        _PALETTE["eos_halo"]
                        if u.kind == "eos"
                        else _PALETTE["alg_accent"]
                    )
                    ax.add_patch(
                        FancyBboxPatch(
                            (cx - pill_w / 2 - 0.10, cy + pill_dy - pill_h / 2 - 0.10),
                            pill_w + 0.20,
                            pill_h + 1.08,
                            boxstyle="round,pad=0.0,rounding_size=0.16",
                            facecolor=halo_col,
                            edgecolor="none",
                            alpha=0.09,
                            zorder=1.8,
                        )
                    )
            else:
                icon_col = _PALETTE["dim_ink"]
                icon_fill = _PALETTE["dim_fill"]
                pill_fill = _PALETTE["dim_fill"]
                pill_edge = _PALETTE["dim_border"]
                pill_txt = _PALETTE["dim_ink"]
                sub_col = _PALETTE["dim_sub"]
                lw = 1.0

            _draw_equipment_icon(
                ax,
                u.icon,
                cx,
                cy + 0.04,
                color=icon_col,
                fill=icon_fill,
                lw=lw,
                zorder=4,
            )
            ax.add_patch(
                FancyBboxPatch(
                    (cx - pill_w / 2, cy + pill_dy - pill_h / 2),
                    pill_w,
                    pill_h,
                    boxstyle="round,pad=0.0,rounding_size=0.09",
                    facecolor=pill_fill,
                    edgecolor=pill_edge,
                    linewidth=1.3 if active else 0.95,
                    zorder=4.5,
                )
            )
            ax.text(
                cx,
                cy + pill_dy,
                u.label,
                fontsize=8.6,
                fontweight="bold",
                color=pill_txt,
                ha="center",
                va="center",
                zorder=5,
                parse_math=False,
            )
            ax.text(
                cx,
                cy + pill_dy - pill_h / 2 - 0.15,
                u.subtitle,
                fontsize=6.8,
                color=sub_col,
                ha="center",
                va="center",
                zorder=5,
                parse_math=False,
            )

        # Feed & Raffinate (left of Extract)
        ex_x, ex_y = center("extract")
        feed_act = stream_active("extract", "feed")
        feed_col = _PALETTE["eos_accent"] if feed_act else _PALETTE["dim_pipe"]
        _draw_poly_arrow(
            ax,
            [(0.22, ex_y + 0.12), (ex_x - hw("extract") - 0.02, ex_y + 0.12)],
            color=feed_col,
            lw=2.1 if feed_act else 1.2,
            mutation_scale=13,
            zorder=2.5,
        )
        ax.text(
            0.22,
            ex_y + 0.34,
            feed_label,
            fontsize=8.5,
            fontweight="bold" if feed_act else "normal",
            color=_PALETTE["ink"] if feed_act else _PALETTE["dim_ink"],
            ha="left",
            va="center",
            parse_math=False,
        )
        _draw_poly_arrow(
            ax,
            [(ex_x - hw("extract") - 0.02, ex_y - 0.12), (0.22, ex_y - 0.12)],
            color=feed_col,
            lw=1.45 if feed_act else 1.0,
            mutation_scale=11,
            zorder=2.5,
        )
        ax.text(
            0.22,
            ex_y - 0.34,
            "Raffinate",
            fontsize=8.0,
            color=_PALETTE["ink_secondary"] if feed_act else _PALETTE["dim_ink"],
            ha="left",
            va="center",
            parse_math=False,
        )

        # Organic recycle loop between Extract & Strip
        st_x, st_y = center("strip")
        org_act = stream_active("extract", "strip", "organic_recycle")
        org_col = _PALETTE["pipe_organic"] if org_act else _PALETTE["dim_pipe"]
        x_l, x_r = ex_x + hw("extract") + 0.03, st_x - hw("strip") - 0.03
        _draw_poly_arrow(
            ax,
            [(x_l, ex_y + 0.11), (x_r, st_y + 0.11)],
            color=org_col,
            lw=1.65 if org_act else 1.1,
            ls=(0, (4, 2.2)),
            mutation_scale=11,
            zorder=2.5,
        )
        _draw_poly_arrow(
            ax,
            [(x_r, st_y - 0.11), (x_l, ex_y - 0.11)],
            color=org_col,
            lw=1.65 if org_act else 1.1,
            ls=(0, (4, 2.2)),
            mutation_scale=11,
            zorder=2.5,
        )
        ax.text(
            (x_l + x_r) / 2,
            ex_y + 0.30,
            "Organic\nrecycle",
            fontsize=7.3,
            color=org_col,
            ha="center",
            va="bottom",
            linespacing=1.10,
            parse_math=False,
        )

        # Horizontal forward pipes connecting directly to vessel walls
        for u1, u2 in [
            ("strip", "clean"),
            ("clean", "evaporate"),
            ("evaporate", "carbonate"),
            ("wash", "cold_bicarb"),
            ("cold_bicarb", "ix_resin"),
            ("ix_resin", "hot_recryst"),
            ("hot_recryst", "dry_mill"),
        ]:
            x1, y1 = center(u1)
            x2, y2 = center(u2)
            act = (not is_spotlight) or (unit_active(u1) and unit_active(u2))
            _draw_poly_arrow(
                ax,
                [(x1 + hw(u1) + 0.02, y1), (x2 - hw(u2) - 0.02, y2)],
                color=_PALETTE["pipe_main"] if act else _PALETTE["dim_pipe"],
                lw=1.65 if act else 1.1,
                mutation_scale=11.5,
                zorder=2.5,
            )

        # Product outlet (right of Dry & mill)
        dm_x, dm_y = center("dry_mill")
        prod_act = stream_active("dry_mill", "product")
        _draw_poly_arrow(
            ax,
            [(dm_x + hw("dry_mill") + 0.03, dm_y), (12.96, dm_y)],
            color=_PALETTE["eos_accent"] if prod_act else _PALETTE["dim_pipe"],
            lw=2.1 if prod_act else 1.2,
            mutation_scale=13,
            zorder=2.5,
        )
        ax.text(
            12.96,
            dm_y + 0.20,
            product_label,
            fontsize=8.3,
            fontweight="bold" if prod_act else "normal",
            color=_PALETTE["ink"] if prod_act else _PALETTE["dim_ink"],
            ha="right",
            va="bottom",
            linespacing=1.15,
            parse_math=False,
        )

        # Middle corridor: Crude Li2CO3 transfer, CO2/liquor recycle, optional Bleed return
        carb_x, carb_y = center("carbonate")
        wash_x, wash_y = center("wash")
        cb_x, cb_y = center("cold_bicarb")
        hr_x, hr_y = center("hot_recryst")

        crude_act = (not is_spotlight) or (
            ("carbonate" in hl_set and "wash" in hl_set) or "crude_transfer" in hl_set
        )
        crude_lane_y, crude_left_x = 3.12, 1.15
        _draw_poly_arrow(
            ax,
            [
                (carb_x + hw("carbonate") + 0.02, carb_y),
                (carb_x + 0.92, carb_y),
                (carb_x + 0.92, crude_lane_y),
                (crude_left_x, crude_lane_y),
                (crude_left_x, wash_y),
                (wash_x - hw("wash") - 0.03, wash_y),
            ],
            color=_PALETTE["pipe_main"] if crude_act else _PALETTE["dim_pipe"],
            lw=1.7 if crude_act else 1.1,
            mutation_scale=12,
            zorder=2.4,
        )
        ax.text(
            (crude_left_x + carb_x + 0.92) / 2,
            crude_lane_y,
            "  Crude Li₂CO₃  ",
            fontsize=8.2,
            color=_PALETTE["ink_secondary"] if crude_act else _PALETTE["dim_ink"],
            ha="center",
            va="center",
            parse_math=False,
            bbox=dict(
                boxstyle="round,pad=0.14", facecolor=_PALETTE["bg"], edgecolor="none"
            ),
            zorder=2.6,
        )

        co2_act = (not is_spotlight) or (
            ("cold_bicarb" in hl_set and "hot_recryst" in hl_set)
            or "co2_recycle" in hl_set
        )
        co2_col = _PALETTE["pipe_co2"] if co2_act else _PALETTE["dim_pipe"]
        co2_lane_y = 2.48
        _draw_poly_arrow(
            ax,
            [
                (hr_x, hr_y + 0.36),
                (hr_x, co2_lane_y),
                (cb_x, co2_lane_y),
                (cb_x, cb_y + 0.38),
            ],
            color=co2_col,
            lw=1.65 if co2_act else 1.1,
            ls=(0, (4.5, 2.5)),
            mutation_scale=11.5,
            zorder=2.5,
        )
        ax.text(
            (cb_x + hr_x) / 2,
            co2_lane_y,
            "  CO₂ / liquor recycle  ",
            fontsize=7.9,
            color=co2_col,
            ha="center",
            va="center",
            parse_math=False,
            bbox=dict(
                boxstyle="round,pad=0.14", facecolor=_PALETTE["bg"], edgecolor="none"
            ),
            zorder=2.6,
        )

        if draw_bleed:
            bleed_act = (not is_spotlight) or ("bleed_return" in hl_set)
            bleed_col = _PALETTE["pipe_bleed"] if bleed_act else _PALETTE["dim_pipe"]
            bleed_x_in = carb_x
            ax.scatter(
                [hr_x],
                [co2_lane_y],
                s=26,
                color=bleed_col,
                zorder=4.5,
                edgecolors=_PALETTE["bg"],
                linewidths=0.8,
            )
            _draw_poly_arrow(
                ax,
                [
                    (hr_x, co2_lane_y),
                    (bleed_x_in, co2_lane_y),
                    (bleed_x_in, carb_y + pill_dy - pill_h / 2 - 0.30),
                ],
                color=bleed_col,
                lw=1.9 if bleed_act else 1.2,
                ls=(0, (5, 2.5)),
                mutation_scale=12,
                zorder=2.6,
            )
            ax.text(
                (hr_x + bleed_x_in) / 2,
                co2_lane_y + 0.14,
                "Bleed return (cooled)",
                fontsize=7.6,
                fontweight="bold" if bleed_act else "normal",
                color=bleed_col,
                ha="center",
                va="bottom",
                parse_math=False,
                zorder=2.7,
            )

        if model is not None:
            _annotate_streams(ax, model, row, center, hw)

        fig.subplots_adjust(left=0.004, right=0.996, top=0.994, bottom=0.006)
        if show:
            plt.show()
        return fig, ax


def _annotate_streams(ax, model, row, center, hw):
    """Stamp numbered stream badges and a row of solved callout cards on the PFD."""
    from matplotlib.patches import FancyBboxPatch

    from prommis.produced_water.produced_water_flowsheet import detailed_stream_table

    table = detailed_stream_table(model, row)

    def badge_width(label):
        return 0.13 + 0.09 * len(label)

    data = {name.split()[0]: table[name] for name in table.columns}

    def badge(x, y, label):
        # A fixed-size patch: text bounding boxes undersize these bold glyphs.
        width, height = badge_width(label), 0.19
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle="round,pad=0.0,rounding_size=0.05",
                facecolor=_PALETTE["ink"],
                edgecolor=_PALETTE["bg"],
                linewidth=1.0,
                zorder=6,
            )
        )
        ax.text(
            x,
            y,
            label,
            fontsize=6.4,
            fontweight="bold",
            color="#FFFFFF",
            ha="center",
            va="center",
            zorder=7,
            parse_math=False,
        )

    ex_x, ex_y = center("extract")
    carb_x, carb_y = center("carbonate")
    hr_x, hr_y = center("hot_recryst")
    organic_x = (ex_x + hw("extract") + center("strip")[0] - hw("strip")) / 2
    pipe_mid = {
        u: (center(u)[0] + hw(u) + center(v)[0] - hw(v)) / 2
        for u, v in (
            ("strip", "clean"),
            ("clean", "evaporate"),
            ("evaporate", "carbonate"),
        )
    }

    # Unit outlets missing from the base PFD: the carbonation purge returned to the SX
    # feed and the finishing purge bled from the hot decarbonation liquor.
    purge_y, purge_x = 5.26, 1.80
    ax.plot(
        [carb_x, carb_x, purge_x],
        [carb_y + 0.42, purge_y, purge_y],
        color=_PALETTE["muted"],
        lw=1.2,
        ls=(0, (4, 2.2)),
        zorder=2.4,
    )
    _draw_poly_arrow(
        ax,
        [(purge_x, purge_y), (purge_x, ex_y + 0.14)],
        color=_PALETTE["muted"],
        lw=1.2,
        ls=(0, (4, 2.2)),
        mutation_scale=10,
        zorder=2.4,
    )
    bleed_x = hr_x + 0.34
    _draw_poly_arrow(
        ax,
        [(bleed_x, hr_y + 0.26), (bleed_x, 2.12)],
        color=_PALETTE["muted"],
        lw=1.2,
        mutation_scale=10,
        zorder=2.4,
    )
    for text, x, y in (
        ("Mother-liquor purge to SX feed", 5.80, purge_y),
        ("Purge", bleed_x + 0.26, 2.24),
    ):
        ax.text(
            x,
            y,
            text,
            fontsize=7.2,
            color=_PALETTE["muted"],
            ha="left",
            va="center",
            parse_math=False,
            bbox=dict(boxstyle="round,pad=0.1", facecolor=_PALETTE["bg"], lw=0),
            zorder=2.6,
        )

    for label, x, y in (
        ("S1", 1.02, ex_y + 0.12),
        ("S2", 1.38, ex_y - 0.12),
        ("S3", organic_x, ex_y + 0.11),
        ("S4", organic_x, ex_y - 0.11),
        ("S5", pipe_mid["strip"], ex_y),
        ("S6", pipe_mid["clean"], ex_y),
        ("S7", pipe_mid["evaporate"], ex_y),
        ("S8", 5.50, purge_y),
        ("S9", 9.20, 3.12),
        ("S10", (center("cold_bicarb")[0] + center("ix_resin")[0]) / 2, hr_y),
        ("S11", bleed_x, 2.24),
        ("S12", 12.20, hr_y),
    ):
        badge(x, y, label)

    li = {k: v["Li flow (kg/h)"] for k, v in data.items()}
    product = [f"{data['S12']['Li₂CO₃(s) (kg/h)']:,.0f} kg/h Li₂CO₃"]
    if row and "purity_pct" in row:
        product.append(f"{row['purity_pct']:.3f} wt% · {row['Na_ppm']:.1f} ppm Na")
    if row and "total_usd_t" in row:
        product.append(f"{_usd(row['total_usd_t'])}/t LCE delivered")
    s11 = data["S11"]
    cards = (
        (
            "S1",
            "Raw brine",
            [
                f"{data['S1']['Volumetric flow (m³/h)']:,.0f} m³/h",
                f"{li['S1']:,.1f} kg/h Li",
            ],
        ),
        (
            "S2",
            "Raffinate",
            [
                f"{100 * (1 - li['S2'] / li['S1']):.1f}% of feed Li extracted",
                f"{li['S2']:,.1f} kg/h Li",
            ],
        ),
        (
            "S5",
            "Strip liquor",
            [
                f"{li['S5']:,.1f} kg/h Li",
                f"{data['S5']['Li concentration (mg/L)']:,.0f} mg/L Li",
            ],
        ),
        (
            "S9",
            "Crude Li₂CO₃",
            [
                f"{data['S9']['Li₂CO₃(s) (kg/h)']:,.0f} kg/h",
                f"{li['S9']:,.1f} kg/h Li",
            ],
        ),
        (
            "S11",
            "Finishing purge",
            [
                f"{100 * pe.value(model.fs.decarbonation.bleed):.2f}% bleed",
                f"{s11['Volumetric flow (m³/h)']:,.2f} m³/h · {li['S11']:,.1f} kg/h Li",
            ],
        ),
        ("S12", "Battery-grade", product),
    )
    x0, x1, gap = 0.22, 12.96, 0.12
    width = (x1 - x0 - gap * (len(cards) - 1)) / len(cards)
    top, height = -0.28, 1.18
    for i, (label, name, lines) in enumerate(cards):
        left = x0 + i * (width + gap)
        ax.add_patch(
            FancyBboxPatch(
                (left, top - height),
                width,
                height,
                boxstyle="round,pad=0.0,rounding_size=0.10",
                facecolor="#F8FAFC",
                edgecolor=_PALETTE["rule_strong"],
                linewidth=0.9,
                zorder=3,
            )
        )
        badge_w = badge_width(label)
        badge(left + 0.14 + badge_w / 2, top - 0.22, label)
        ax.text(
            left + 0.26 + badge_w,
            top - 0.22,
            name,
            fontsize=7.8,
            fontweight="bold",
            color=_PALETTE["ink"],
            ha="left",
            va="center",
            zorder=4,
            parse_math=False,
        )
        for j, line in enumerate(lines):
            ax.text(
                left + 0.14,
                top - 0.52 - 0.25 * j,
                line,
                fontsize=7.3,
                color=_PALETTE["ink_secondary"],
                ha="left",
                va="center",
                zorder=4,
                parse_math=False,
            )


def _draw_benchmarks(ax, benchmarks):
    """Shade the Low-High market band, draw thin dashed rules, and label above the plot."""
    lo, hi = min(benchmarks.values()), max(benchmarks.values())
    ax.axvspan(lo, hi, color=_PALETTE["band_fill"], zorder=0, lw=0)
    for name, val in sorted(benchmarks.items(), key=lambda kv: kv[1]):
        ax.axvline(val, color=_PALETTE["band_rule"], lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.annotate(
            f"{name}\n{_usd(val)}",
            xy=(val, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=_PALETTE["ink_secondary"],
            linespacing=1.15,
            annotation_clip=False,
            parse_math=False,
        )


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

    with plt.rc_context(_base_rc()):
        fig, (ax_li, ax_sel) = plt.subplots(
            1, 2, figsize=(8.2, 3.1), layout="constrained"
        )
        ax_li.plot(stages, aq_li, "o-", color=_PALETTE["capex"], lw=2, ms=6)
        ax_li.set(
            xticks=stages,
            xticklabels=labels,
            ylabel="Aqueous Li (mol/L feed)",
            title="Aqueous lithium depletion",
        )
        ax_li.grid(axis="y", color=_PALETTE["rule"], lw=0.6)

        ax_sel.plot(
            sel_stages, selectivities, "o-", color=_PALETTE["other_vom"], lw=2, ms=6
        )
        ax_sel.set(
            xticks=sel_stages,
            xticklabels=sel_labels,
            ylabel="Li/Na separation factor",
            title="Stage Li/Na selectivity",
        )
        ax_sel.grid(axis="y", color=_PALETTE["rule"], lw=0.6)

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
    """Plot horizontal stacked CAPEX, FOM, BuPhen, and other VOM bars with right totals."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    benchmarks = LCE_BENCHMARKS if benchmarks is None else benchmarks
    names = [k.replace("\n", " ") for k in cases]
    values = list(cases.values())
    n = len(names)
    has_buphen = all("buphen_vom_usd_t" in c for c in values)
    parts = (
        _COST_PARTS
        if has_buphen
        else (
            ("capex_usd_t", "Annualized CAPEX", _PALETTE["capex"]),
            ("fom_usd_t", "Fixed O&M", _PALETTE["fom"]),
            ("vom_usd_t", "Variable O&M", _PALETTE["other_vom"]),
        )
    )
    totals = [
        c.get(
            "total_usd_t",
            sum(c[k] for k, _, _ in parts),
        )
        for c in values
    ]
    xmax = max(max(totals), max(benchmarks.values())) * 1.06

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(8.6, 1.05 + 0.64 * n + 1.15))
        y = np.arange(n)[::-1]
        _draw_benchmarks(ax, benchmarks)

        for yi, c, tot in zip(y, values, totals):
            left = 0.0
            for key, _, color in parts:
                width = c[key]
                ax.barh(
                    yi,
                    width,
                    left=left,
                    height=0.56,
                    color=color,
                    edgecolor=_PALETTE["bg"],
                    lw=1.2,
                    zorder=2,
                )
                left += width
            ax.annotate(
                _usd(tot),
                xy=(1.0, yi),
                xycoords=("axes fraction", "data"),
                xytext=(12, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=_PALETTE["ink"],
                annotation_clip=False,
                parse_math=False,
            )
        ax.annotate(
            "Total",
            xy=(1.0, 1.0),
            xycoords="axes fraction",
            xytext=(12, 5),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=7.8,
            color=_PALETTE["ink_secondary"],
            annotation_clip=False,
            parse_math=False,
        )

        ax.set_yticks(y, names, fontsize=9, color=_PALETTE["ink"])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        from matplotlib.ticker import MultipleLocator

        ax.xaxis.set_major_locator(MultipleLocator(5000))
        ax.xaxis.set_major_formatter(lambda v, _: f"${v / 1000:.0f}k")
        ax.set_xlabel("Delivered cost (USD/t LCE)")
        ax.grid(axis="x", color=_PALETTE["rule"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)

        handles = [Patch(fc=col, label=lab) for _, lab, col in parts]
        handles.append(
            Patch(
                fc=_PALETTE["band_fill"],
                ec=_PALETTE["band_rule"],
                ls=(0, (3, 2)),
                lw=0.9,
                label="LCE market band",
            )
        )
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.32 if n >= 3 else -0.46),
            ncol=len(handles),
            frameon=False,
            fontsize=8,
            handlelength=1.3,
            columnspacing=1.2,
            labelcolor=_PALETTE["ink_secondary"],
        )
        if title:
            fig.suptitle(title, x=0.02, ha="left", fontsize=11.5, color=_PALETTE["ink"])
        fig.tight_layout()
        fig.subplots_adjust(right=0.87, top=0.80 if n <= 2 else 0.84)
        if show:
            plt.show()
        return fig, ax


def plot_purge_tradeoff(rows, na_limit=100.0, *, show=True):
    """Plot delivered cost against product sodium across finishing-bleed settings."""
    import matplotlib.pyplot as plt

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(7.6, 3.35), layout="constrained")
        xs = [r["Na (mg/kg carbonate)"] for r in rows]
        ys = [r["Cost (USD/t)"] for r in rows]
        xmax = max(max(xs), na_limit) * 1.18
        ax.axvspan(0.0, na_limit, color="#EEF6F4", zorder=0, lw=0)
        ax.axvline(
            na_limit,
            linestyle=(0, (3.5, 2.5)),
            color=_PALETTE["accent"],
            lw=1.35,
            zorder=1,
        )
        ax.annotate(
            f"Battery-grade limit ({na_limit:.0f} mg/kg)",
            xy=(na_limit, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=_PALETTE["accent"],
            annotation_clip=False,
            parse_math=False,
        )
        ax.plot(xs, ys, "-", color=_PALETTE["capex"], lw=2.0, zorder=2)
        for r in rows:
            x, y = r["Na (mg/kg carbonate)"], r["Cost (USD/t)"]
            compliant = x <= na_limit + 0.5
            ax.scatter(
                [x],
                [y],
                s=46,
                color=_PALETTE["capex"] if compliant else _PALETTE["accent"],
                edgecolors=_PALETTE["bg"],
                linewidths=1.0,
                zorder=3,
            )
            at_opt = abs(x - na_limit) < 1.5
            tag = (
                f"{r['Bleed (%)']:.2g}% bleed (optimum)\n{_usd(y)}"
                if at_opt
                else f"{r['Bleed (%)']:.2g}% bleed\n{_usd(y)}"
            )
            if at_opt:
                dx, dy, ha = (-10, -20, "right")
            elif x > na_limit * 1.4:
                dx, dy, ha = (-4, 16, "right")
            else:
                dx, dy, ha = (10, 8, "left")
            ax.annotate(
                tag,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.2,
                fontweight="bold" if at_opt else "normal",
                color=_PALETTE["ink"] if compliant else _PALETTE["accent"],
                linespacing=1.2,
                parse_math=False,
            )
        ax.set_xlim(0.0, xmax)
        ax.margins(y=0.26)
        ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
        ax.set(
            xlabel="Product sodium (mg Na / kg Li₂CO₃)",
            ylabel="Delivered cost (USD/t LCE)",
        )
        ax.grid(color=_PALETTE["rule"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        fig.suptitle(
            "Finishing bleed vs. battery-grade sodium limit",
            x=0.02,
            ha="left",
            fontsize=11.0,
            color=_PALETTE["ink"],
        )
        if show:
            plt.show()
        return fig, ax


def plot_cost_sensitivity(
    drivers=None,
    *,
    title="One-at-a-time delivered-cost sensitivity (baseline $16,053/t)",
    show=True,
):
    """Plot a clean single-panel horizontal tornado of delivered-cost swings."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    rows = list(MARS_HILL_SENSITIVITY_DRIVERS if drivers is None else drivers)
    n = len(rows)
    y = np.arange(n)[::-1]
    min_x = min(min(r["low"] for r in rows), 0.0)
    max_x = max(max(r["high"] for r in rows), 0.0)
    span = max(max_x - min_x, 1000.0)
    xmin = min_x - 0.24 * span
    xmax = max_x + 0.24 * span

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(8.8, 1.35 + 0.48 * n))
        ax.axvline(0.0, color=_PALETTE["ink"], lw=1.0, zorder=2)

        for yi, r in zip(y, rows):
            lo, hi = float(r["low"]), float(r["high"])
            on_spec = bool(r.get("on_spec", True))
            fc = _PALETTE["capex"] if on_spec else "#E8EEF5"
            ec = _PALETTE["capex"] if on_spec else _PALETTE["muted"]
            lw = 0.0 if on_spec else 1.15
            if lo < 0.0:
                ax.barh(
                    yi,
                    -lo,
                    left=lo,
                    height=0.56,
                    color=fc,
                    edgecolor=ec,
                    lw=lw,
                    zorder=3,
                )
            if hi > 0.0:
                ax.barh(
                    yi,
                    hi,
                    left=0.0,
                    height=0.56,
                    color=fc,
                    edgecolor=ec,
                    lw=lw,
                    zorder=3,
                )
            txt_col = _PALETTE["ink"] if on_spec else _PALETTE["ink_secondary"]
            if abs(lo) < 50 and abs(hi) < 50:
                ax.text(
                    max(hi, 0.0) + 0.018 * span,
                    yi,
                    f"±${round(max(abs(lo), abs(hi))):,.0f}/t",
                    ha="left",
                    va="center",
                    fontsize=8.4,
                    fontweight="bold",
                    color=txt_col,
                    parse_math=False,
                )
            else:
                if lo < 0.0:
                    ax.text(
                        lo - 0.018 * span,
                        yi,
                        f"−${abs(lo):,.0f}",
                        ha="right",
                        va="center",
                        fontsize=8.4,
                        fontweight="bold" if on_spec else "normal",
                        color=txt_col,
                        parse_math=False,
                    )
                if hi > 0.0:
                    ax.text(
                        hi + 0.018 * span,
                        yi,
                        f"+${hi:,.0f}",
                        ha="left",
                        va="center",
                        fontsize=8.4,
                        fontweight="bold" if on_spec else "normal",
                        color=txt_col,
                        parse_math=False,
                    )

        ax.set_yticks(
            y, [r["label"] for r in rows], fontsize=8.8, color=_PALETTE["ink"]
        )
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        from matplotlib.ticker import MultipleLocator

        ax.xaxis.set_major_locator(MultipleLocator(2000))
        ax.xaxis.set_major_formatter(
            lambda v, _: (
                "$0"
                if abs(v) < 1
                else (f"+${v / 1000:.0f}k" if v > 0 else f"−${abs(v) / 1000:.0f}k")
            )
        )
        ax.set_xlabel("Change in finished LCE cost (USD/t LCE)")
        ax.grid(axis="x", color=_PALETTE["rule"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)

        handles = [
            Patch(
                fc=_PALETTE["capex"], label="Meets battery-grade Na limit (≤ 100 mg/kg)"
            ),
            Patch(
                fc="#E8EEF5",
                ec=_PALETTE["muted"],
                lw=1.1,
                label="Off-spec sodium or beyond model bounds",
            ),
        ]
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.22),
            ncol=2,
            frameon=False,
            fontsize=8.2,
            labelcolor=_PALETTE["ink_secondary"],
        )
        if title:
            fig.suptitle(title, x=0.02, ha="left", fontsize=11.2, color=_PALETTE["ink"])
        fig.tight_layout()
        fig.subplots_adjust(left=0.36, top=0.89, bottom=0.20)
        if show:
            plt.show()
        return fig, ax


def plot_cost_waterfall(
    steps=None,
    *,
    benchmarks=None,
    title="Engineering levers toward the $9,000/t benchmark",
    subtitle="Gross savings before added capital for outlet polishing and salting-out equipment",
    show=True,
):
    """Plot a calm horizontal cost-reduction waterfall against LCE market benchmarks."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    benchmarks = LCE_BENCHMARKS if benchmarks is None else benchmarks
    items = list(MARS_HILL_ENGINEERING_LEVERS if steps is None else steps)
    n = len(items)
    y = np.arange(n)[::-1]

    running = 0.0
    bars = []
    for item in items:
        kind = item["kind"]
        val = float(item["value"])
        if kind == "delta":
            start = running + val if val < 0 else running
            bars.append((start, abs(val), running + val, kind, val))
            running += val
        else:
            bars.append((0.0, val, val, kind, val))
            running = val

    xmax = max(max(b[0] + b[1] for b in bars), max(benchmarks.values())) * 1.06
    color_map = {
        "total": _PALETTE["capex"],
        "delta": _PALETTE["other_vom"],
        "subtotal": "#4D82B8",
        "target": "#167A6E",
    }

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(8.8, 1.55 + 0.50 * n))
        _draw_benchmarks(ax, benchmarks)

        prev_end = None
        for idx, (yi, item, (left, width, end, kind, val)) in enumerate(
            zip(y, items, bars)
        ):
            fc = color_map.get(kind, _PALETTE["capex"])
            ax.barh(
                yi,
                width,
                left=left,
                height=0.56,
                color=fc,
                edgecolor=_PALETTE["bg"],
                lw=1.1,
                zorder=2,
            )
            if idx > 0 and prev_end is not None and kind == "delta":
                ax.plot(
                    [prev_end, prev_end],
                    [yi + 0.28, yi + 0.72],
                    color=_PALETTE["rule_strong"],
                    lw=0.9,
                    ls=":",
                    zorder=1.5,
                )
            if kind == "delta":
                delta_str = f"−${abs(val):,.0f}" if val < 0 else f"+${val:,.0f}"
                ax.text(
                    left + width + xmax * 0.015,
                    yi,
                    delta_str,
                    ha="left",
                    va="center",
                    fontsize=8.4,
                    fontweight="bold",
                    color=_PALETTE["other_vom"],
                    parse_math=False,
                )
            else:
                ax.annotate(
                    _usd(end),
                    xy=(1.0, yi),
                    xycoords=("axes fraction", "data"),
                    xytext=(12, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold",
                    color=_PALETTE["ink"],
                    annotation_clip=False,
                    parse_math=False,
                )
            prev_end = end

        ax.annotate(
            "Total",
            xy=(1.0, 1.0),
            xycoords="axes fraction",
            xytext=(12, 5),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=7.8,
            color=_PALETTE["ink_secondary"],
            annotation_clip=False,
            parse_math=False,
        )

        ax.set_yticks(
            y, [it["label"] for it in items], fontsize=8.8, color=_PALETTE["ink"]
        )
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlim(0.0, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        from matplotlib.ticker import MultipleLocator

        ax.xaxis.set_major_locator(MultipleLocator(5000))
        ax.xaxis.set_major_formatter(lambda v, _: f"${v / 1000:.0f}k")
        ax.set_xlabel("Delivered cost (USD/t LCE)")
        ax.grid(axis="x", color=_PALETTE["rule"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)

        handles = [
            Patch(fc=_PALETTE["capex"], label="Delivered cost milestone"),
            Patch(fc=_PALETTE["other_vom"], label="Gross engineering saving"),
            Patch(
                fc=_PALETTE["band_fill"],
                ec=_PALETTE["band_rule"],
                ls=(0, (3, 2)),
                lw=0.9,
                label="LCE market band",
            ),
        ]
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.22),
            ncol=3,
            frameon=False,
            fontsize=8.1,
            labelcolor=_PALETTE["ink_secondary"],
        )
        if title:
            fig.text(
                0.02,
                0.96,
                title,
                ha="left",
                va="top",
                fontsize=11.2,
                fontweight="bold",
                color=_PALETTE["ink"],
                parse_math=False,
            )
        if subtitle:
            fig.text(
                0.02,
                0.91,
                subtitle,
                ha="left",
                va="top",
                fontsize=8.4,
                color=_PALETTE["muted"],
                parse_math=False,
            )
        fig.tight_layout()
        fig.subplots_adjust(right=0.87, top=0.79, bottom=0.19)
        if show:
            plt.show()
        return fig, ax


def plot_buphen_sensitivity(
    cost_summary,
    *,
    quote=None,
    benchmarks=None,
    price_range=(0.0, 1000.0),
    title="Finished LCE cost vs. BuPhen reagent price (live from solved plant)",
    show=True,
):
    """Plot delivered finished LCE cost against BuPhen price with live break-even points."""
    import matplotlib.pyplot as plt
    import numpy as np

    benchmarks = LCE_BENCHMARKS if benchmarks is None else benchmarks
    base_price = float(cost_summary["buphen_price_usd_kg"])
    kg_per_t = float(cost_summary["buphen_kg_per_t"])
    base_total = float(cost_summary["total_usd_t"])
    active_quote = base_price if quote is None else float(quote)
    active_cost = base_total + (active_quote - base_price) * kg_per_t

    p_lo, p_hi = float(price_range[0]), max(float(price_range[1]), active_quote * 1.1)
    prices = np.linspace(p_lo, p_hi, 200)
    costs = base_total + (prices - base_price) * kg_per_t

    lo_b, hi_b = min(benchmarks.values()), max(benchmarks.values())
    ymin = min(lo_b, float(costs.min()), active_cost) - 1800.0
    ymax = max(hi_b, float(costs.max()), active_cost) + 1800.0

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(8.6, 3.85))
        ax.axhspan(lo_b, hi_b, color=_PALETTE["band_fill"], zorder=0, lw=0)
        for name, val in sorted(benchmarks.items(), key=lambda kv: kv[1]):
            ax.axhline(
                val, color=_PALETTE["band_rule"], lw=0.9, ls=(0, (3, 2)), zorder=1
            )
            ax.annotate(
                f"{name} {_usd(val)}",
                xy=(1.0, val),
                xycoords=("axes fraction", "data"),
                xytext=(8, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.0,
                color=_PALETTE["ink_secondary"],
                annotation_clip=False,
                parse_math=False,
            )
            be_price = base_price + (val - base_total) / kg_per_t
            if p_lo <= be_price <= p_hi:
                ax.scatter(
                    [be_price],
                    [val],
                    s=34,
                    color=_PALETTE["eos_accent"],
                    edgecolors=_PALETTE["bg"],
                    linewidths=0.9,
                    zorder=4,
                )
                ax.annotate(
                    f"${be_price:,.0f}/kg",
                    xy=(be_price, val),
                    xytext=(4, -15) if name == "Low" else (-10, 12),
                    textcoords="offset points",
                    ha="left" if name == "Low" else "right",
                    va="center",
                    fontsize=8.1,
                    fontweight="bold",
                    color=_PALETTE["eos_accent"],
                    parse_math=False,
                )

        ax.plot(prices, costs, color=_PALETTE["capex"], lw=2.2, zorder=3)
        ax.scatter(
            [active_quote],
            [active_cost],
            s=62,
            color=_PALETTE["buphen"],
            edgecolors=_PALETTE["bg"],
            linewidths=1.2,
            zorder=5,
        )
        quote_label = (
            f"Baseline quote (${active_quote:,.0f}/kg → {_usd(active_cost)}/t)"
            if abs(active_quote - base_price) < 0.5
            else f"Your quote (${active_quote:,.0f}/kg → {_usd(active_cost)}/t)"
        )
        place_below_right = active_quote < 0.65 * p_hi
        ax.annotate(
            quote_label,
            xy=(active_quote, active_cost),
            xytext=(16, -26) if place_below_right else (-16, 24),
            textcoords="offset points",
            ha="left" if place_below_right else "right",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color=_PALETTE["ink"],
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor=_PALETTE["bg"],
                edgecolor=_PALETTE["buphen"],
                lw=0.95,
            ),
            arrowprops=dict(arrowstyle="-", color=_PALETTE["buphen"], lw=1.0),
            zorder=6,
            parse_math=False,
        )

        ax.set_xlim(p_lo, p_hi)
        ax.set_ylim(max(0.0, ymin), ymax)
        ax.xaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
        ax.yaxis.set_major_formatter(lambda v, _: f"${v / 1000:.0f}k")
        ax.set_xlabel("BuPhen supplier price (USD/kg)")
        ax.set_ylabel("Delivered finished LCE cost (USD/t)")
        ax.grid(axis="x", color=_PALETTE["rule"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        if title:
            fig.suptitle(title, x=0.02, ha="left", fontsize=11.2, color=_PALETTE["ink"])
        fig.tight_layout()
        fig.subplots_adjust(right=0.84, top=0.88)
        if show:
            plt.show()
        return fig, ax


def plot_cost_uncertainty(
    samples,
    *,
    benchmarks=None,
    title="Delivered-cost uncertainty (simultaneous optimum)",
    show=True,
):
    """Plot Monte Carlo delivered cost against the LCE market band with P5-P95 summary."""
    import matplotlib.pyplot as plt
    import numpy as np

    benchmarks = LCE_BENCHMARKS if benchmarks is None else benchmarks
    samples = np.asarray(samples)
    lo_b, hi_b = min(benchmarks.values()), max(benchmarks.values())
    xmin = min(lo_b, float(samples.min())) - 1000
    xmax = max(hi_b, float(samples.max())) + 1000

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(8.4, 3.7))
        _draw_benchmarks(ax, benchmarks)

        p5, p50, p95 = np.percentile(samples, [5, 50, 95])
        step = max(200.0, (float(samples.max()) - float(samples.min())) / 25.0)
        bins = np.arange(
            np.floor(float(samples.min()) / step) * step,
            float(samples.max()) + step,
            step,
        )
        if len(bins) < 4:
            bins = 10
        counts, _, _ = ax.hist(
            samples,
            bins=bins,
            color=_PALETTE["capex"],
            alpha=0.86,
            edgecolor=_PALETTE["bg"],
            lw=0.8,
            zorder=2,
        )
        top = float(counts.max()) * 1.14
        ax.hlines(top * 0.95, p5, p95, color=_PALETTE["ink"], lw=1.4, zorder=3)
        ax.vlines(
            [p5, p95],
            top * 0.92,
            top * 0.98,
            color=_PALETTE["ink"],
            lw=1.4,
            zorder=3,
        )
        ax.plot(p50, top * 0.95, "o", ms=5, color=_PALETTE["ink"], zorder=4)

        medium = benchmarks.get("Medium", float(np.median(list(benchmarks.values()))))
        below = float((samples < medium).mean())
        ax.text(
            lo_b + 500,
            top * 0.95,
            f"●  median  {_usd(p50)}\n"
            f"|–|  P5–P95  {_usd(p5)} – {_usd(p95)}\n"
            f"{below:.0%} of draws below Medium",
            ha="left",
            va="top",
            fontsize=8.5,
            color=_PALETTE["ink"],
            linespacing=1.5,
            zorder=4,
            parse_math=False,
        )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0, top)
        ax.xaxis.set_major_formatter(lambda v, _: f"${v / 1000:.0f}k")
        ax.set_xlabel("Delivered cost (USD/t LCE)")
        ax.set_ylabel(f"Draws (n = {samples.size:,})")
        ax.grid(axis="y", color=_PALETTE["rule"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        if title:
            fig.suptitle(title, x=0.02, ha="left", fontsize=11.5, color=_PALETTE["ink"])
        fig.tight_layout()
        fig.subplots_adjust(top=0.81)
        if show:
            plt.show()
        return fig, ax
