#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Visualization helpers for the produced-water lithium extraction flowsheet and tutorial."""

from dataclasses import dataclass, replace

import pyomo.environ as pe

from prommis.produced_water.process import reporting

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
    "new_unit": "#D97706",
    "new_unit_dim": "#EBC08A",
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
class PfdUnit:
    """How one unit model on ``m.fs`` is drawn on the process flow diagram.

    ``kind`` is ``"eos"`` or ``"alg"`` for process units drawn as equipment glyphs (with or
    without an ePC-SAFT equilibrium) and ``"mixer"``, ``"separator"`` or ``"translator"`` for
    M, S and T badges; ``icon`` names the glyph. ``y`` is the height of the flow line through
    the unit; ``caption`` places the label to the north, south, southwest, southeast or
    northwest. ``new_unit`` stars the generic unit models built for this flowsheet in
    ``prommis.produced_water.unit_models``.
    """

    label: str
    cls: str
    library: str
    group: str
    x: float
    y: float
    kind: str
    icon: str = ""
    caption: str = "s"
    new_unit: bool = False


@dataclass(frozen=True)
class PfdStream:
    """One stream drawn on the PFD: a Pyomo ``Arc`` when ``arc`` is true, else a boundary
    stream or an equality-linked connection. ``src``/``dst`` are unit paths (``None`` at the
    plant boundary) and ``path`` is the orthogonal polyline, ending at the arrowhead.
    ``ports`` names the unit-model ports that carry the stream without an ``Arc``."""

    key: str
    src: str | None
    dst: str | None
    style: str
    path: tuple
    arc: bool = True
    label: str = ""
    label_at: tuple | None = None
    ports: tuple = ()


# Flow-line heights: top return rail, upstream band, organic loop, plant gate, crude
# Li2CO3 lane, and the finishing train with its CO2, mother-liquor and slip lanes.
_Y_TOP, _Y_SX, _Y_ORG, _Y_GATE = 10.25, 8.4, 6.75, 5.62
_Y_CRUDE, _Y_GAS, _Y_FIN, _Y_LIQ, _Y_SLIP = 5.28, 4.55, 3.45, 2.42, 1.72
_GLYPH_R = 0.15
_FIN_FRAME = (0.3, 1.28, 17.25, 4.95)  # x0, y0, x1, y1 of the finishing-train frame

# Equipment body of each glyph: half width, height above and depth below the flow line.
# Streams meet a unit on this box; agitator motors and labels sit outside it.
_BODY = {
    "mixer_settler": (0.55, 0.21, 0.21),
    "softener": (0.27, 0.25, 0.33),
    "evaporator": (0.25, 0.38, 0.32),
    "crystallizer": (0.29, 0.26, 0.3),
    "washer": (0.62, 0.26, 0.3),
    "bicarb": (0.29, 0.26, 0.3),
    "ix": (0.33, 0.32, 0.32),
    "plate_hx": (0.17, 0.27, _Y_FIN - _Y_LIQ + 0.22),
    "dryer": (0.98, 0.22, 0.24),
}

# Every process unit model on ``m.fs`` (see ``test_pfd_unit_and_arc_parity``).
PFD_UNIT_REGISTRY = {
    "fs.feed_mixer": PfdUnit(
        "Feed Mixer", "Mixer", "IDAES", "extract", 1.65, _Y_SX, "mixer", caption="s"
    ),
    "fs.extraction": PfdUnit(
        "Extraction",
        "SolventExtraction",
        "PrOMMiS",
        "extract",
        3.15,
        _Y_SX,
        "eos",
        "mixer_settler",
        caption="sw",
    ),
    "fs.strip.unit": PfdUnit(
        "Acid Strip",
        "SolventExtraction",
        "PrOMMiS",
        "strip",
        8.65,
        _Y_SX,
        "alg",
        "mixer_settler",
        caption="sw",
    ),
    "fs.organic_recycle.splitter": PfdUnit(
        "Entrainment Splitter",
        "Separator",
        "IDAES",
        "strip",
        8.0,
        _Y_ORG,
        "separator",
        caption="n",
    ),
    "fs.organic_recycle.makeup_mixer": PfdUnit(
        "Make-up Mixer", "Mixer", "IDAES", "strip", 6.7, _Y_ORG, "mixer", caption="n"
    ),
    "fs.organic_recycle.regeneration": PfdUnit(
        "NaOH Regenerator",
        "SolventExtraction",
        "PrOMMiS",
        "strip",
        5.2,
        _Y_ORG,
        "alg",
        "mixer_settler",
        caption="n",
    ),
    "fs.organic_recycle.translator": PfdUnit(
        "Organic Translator",
        "Translator",
        "IDAES",
        "strip",
        4.05,
        _Y_ORG,
        "translator",
        caption="s",
    ),
    "fs.cleanup.mixer": PfdUnit(
        "Reagent Mixer", "Mixer", "IDAES", "clean", 9.95, _Y_SX, "mixer", caption="n"
    ),
    "fs.cleanup.precipitator": PfdUnit(
        "Softener",
        "Precipitator",
        "PrOMMiS",
        "clean",
        10.9,
        _Y_SX,
        "alg",
        "softener",
        caption="n",
    ),
    "fs.cleanup.wash": PfdUnit(
        "Wash Mixer", "Mixer", "IDAES", "clean", 11.9, _Y_SX, "mixer", caption="s"
    ),
    "fs.cleanup.filter": PfdUnit(
        "Cake Filter",
        "Separator",
        "IDAES",
        "clean",
        12.65,
        _Y_SX,
        "separator",
        caption="n",
    ),
    "fs.cleanup.translator": PfdUnit(
        "Liquor Translator",
        "Translator",
        "IDAES",
        "clean",
        13.45,
        _Y_SX,
        "translator",
        caption="s",
    ),
    "fs.concentration": PfdUnit(
        "MVR Evaporator",
        "Separator",
        "IDAES",
        "evaporate",
        14.55,
        _Y_SX,
        "alg",
        "evaporator",
        caption="s",
    ),
    "fs.carbonation.mixer": PfdUnit(
        "Soda Mixer",
        "Mixer",
        "IDAES",
        "carbonate",
        15.75,
        _Y_SX,
        "mixer",
        caption="nw",
    ),
    "fs.carbonation.reactor": PfdUnit(
        "Carbonation",
        "Flash",
        "IDAES",
        "carbonate",
        16.75,
        _Y_SX,
        "eos",
        "crystallizer",
        caption="n",
    ),
    "fs.carbonation.splitter": PfdUnit(
        "Recycle Splitter",
        "Separator",
        "IDAES",
        "carbonate",
        17.75,
        _Y_SX,
        "separator",
        caption="s",
    ),
    "fs.mother_liquor_return.splitter": PfdUnit(
        "Return Splitter",
        "Separator",
        "IDAES",
        "carbonate",
        16.75,
        _Y_TOP,
        "separator",
        caption="s",
    ),
    "fs.mother_liquor_return.conditioner": PfdUnit(
        "HCl Conditioner",
        "Translator",
        "IDAES",
        "carbonate",
        15.15,
        _Y_TOP,
        "translator",
        caption="s",
    ),
    "fs.hot_wash": PfdUnit(
        "Solid Washer",
        "SolidWasher",
        "PrOMMiS",
        "wash",
        1.45,
        _Y_FIN,
        "alg",
        "washer",
        caption="sw",
        new_unit=True,
    ),
    "fs.bicarbonation": PfdUnit(
        "Bicarbonation",
        "Flash",
        "IDAES",
        "cold_bicarb",
        4.05,
        _Y_FIN,
        "eos",
        "bicarb",
        caption="nw",
    ),
    "fs.ix_polishing": PfdUnit(
        "IX Polisher",
        "IonExchangePolisher",
        "PrOMMiS",
        "ix_resin",
        6.75,
        _Y_FIN,
        "alg",
        "ix",
        caption="n",
        new_unit=True,
    ),
    "fs.economizer": PfdUnit(
        "Economizer",
        "HeatExchanger",
        "IDAES",
        "economizer",
        9.0,
        _Y_FIN,
        "alg",
        "plate_hx",
        caption="n",
    ),
    "fs.decarbonation": PfdUnit(
        "Decarbonation",
        "Flash",
        "IDAES",
        "hot_recryst",
        11.6,
        _Y_FIN,
        "eos",
        "crystallizer",
        caption="e",
    ),
    "fs.product_handling": PfdUnit(
        "Solid Dryer",
        "SolidDryer",
        "PrOMMiS",
        "dry_mill",
        14.35,
        _Y_FIN,
        "alg",
        "dryer",
        caption="s",
        new_unit=True,
    ),
}

_FINISHING_GROUPS = (
    "wash",
    "cold_bicarb",
    "ix_resin",
    "economizer",
    "hot_recryst",
    "dry_mill",
)


def _box(u):
    """Return the (x0, y0, x1, y1) equipment box of a unit."""
    if u.icon in _BODY:
        hw, top, bottom = _BODY[u.icon]
    else:
        hw = top = bottom = _GLYPH_R
    return (u.x - hw, u.y - bottom, u.x + hw, u.y + top)


def _edge(path, side, offset=0.0):
    """Return the point where a stream meets unit ``path`` on side n, s, e or w.

    ``offset`` moves the point along the side: right of center on the north and south
    sides, up from the flow line on the east and west sides.
    """
    u = PFD_UNIT_REGISTRY[path]
    x0, y0, x1, y1 = _box(u)
    if side in ("e", "w"):
        return (x1 if side == "e" else x0, u.y + offset)
    return (u.x + offset, y1 if side == "n" else y0)


def _streams(draw_bleed=False):
    """Return every PFD stream: all 28 flowsheet Arcs plus boundary and linked streams.

    Make-up, wash, vent and conditioning streams that the model carries as expressions
    rather than ports are drawn as boundary streams too.
    """
    e = _edge
    S = PfdStream

    def run(src, dst):
        return (e(src, "e"), e(dst, "w"))

    def back(src, dst):
        return (e(src, "w"), e(dst, "e"))

    def x(path):
        return PFD_UNIT_REGISTRY[path].x

    sx, org, fin = _Y_SX, _Y_ORG, _Y_FIN
    up_stub, down_stub = sx + 1.05, sx - 0.95
    streams = [
        # Solvent extraction and the closed organic loop below it
        S(
            "raw_brine",
            None,
            "fs.feed_mixer",
            "feed",
            ((0.12, sx), e("fs.feed_mixer", "w")),
            False,
            ports=("fs.feed_mixer.raw_brine",),
        ),
        S(
            "fs.mixed_feed",
            "fs.feed_mixer",
            "fs.extraction",
            "main",
            run("fs.feed_mixer", "fs.extraction"),
        ),
        S(
            "raffinate",
            "fs.extraction",
            None,
            "main",
            (e("fs.extraction", "n", -0.3), (x("fs.extraction") - 0.3, up_stub)),
            False,
            "Raffinate",
            (x("fs.extraction") - 0.3, up_stub + 0.13),
            ports=("fs.extraction.aqueous_outlet",),
        ),
        S(
            "loaded_organic",
            "fs.extraction",
            "fs.strip.unit",
            "organic",
            run("fs.extraction", "fs.strip.unit"),
            False,
            "Loaded organic",
            (5.9, sx),
            ports=(
                "fs.extraction.organic_outlet",
                "fs.strip.unit.organic_inlet",
            ),
        ),
        S(
            "fs.organic_recycle.loaded_organic",
            "fs.strip.unit",
            "fs.organic_recycle.splitter",
            "organic",
            (
                e("fs.strip.unit", "s", 0.45),
                (x("fs.strip.unit") + 0.45, org),
                e("fs.organic_recycle.splitter", "e"),
            ),
        ),
        S(
            "fs.organic_recycle.returned_organic",
            "fs.organic_recycle.splitter",
            "fs.organic_recycle.makeup_mixer",
            "organic",
            back("fs.organic_recycle.splitter", "fs.organic_recycle.makeup_mixer"),
        ),
        S(
            "fs.organic_recycle.regeneration_feed",
            "fs.organic_recycle.makeup_mixer",
            "fs.organic_recycle.regeneration",
            "organic",
            back("fs.organic_recycle.makeup_mixer", "fs.organic_recycle.regeneration"),
        ),
        S(
            "fs.organic_recycle.regenerated_organic",
            "fs.organic_recycle.regeneration",
            "fs.organic_recycle.translator",
            "organic",
            back("fs.organic_recycle.regeneration", "fs.organic_recycle.translator"),
        ),
        S(
            "fs.organic_recycle.barren_organic",
            "fs.organic_recycle.translator",
            "fs.extraction",
            "organic",
            (
                e("fs.organic_recycle.translator", "w"),
                (x("fs.extraction") + 0.45, org),
                e("fs.extraction", "s", 0.45),
            ),
        ),
        S(
            "entrained_loss",
            "fs.organic_recycle.splitter",
            None,
            "utility",
            (
                e("fs.organic_recycle.splitter", "s"),
                (x("fs.organic_recycle.splitter"), org - 0.62),
            ),
            False,
            "Entrained loss",
            (x("fs.organic_recycle.splitter"), org - 0.74),
            ports=("fs.organic_recycle.splitter.entrained_loss",),
        ),
        S(
            "makeup_organic",
            None,
            "fs.organic_recycle.makeup_mixer",
            "utility",
            (
                (x("fs.organic_recycle.makeup_mixer"), org - 0.62),
                e("fs.organic_recycle.makeup_mixer", "s"),
            ),
            False,
            "Make-up organic",
            (x("fs.organic_recycle.makeup_mixer"), org - 0.74),
            ports=("fs.organic_recycle.makeup_mixer.makeup",),
        ),
        S(
            "naoh",
            None,
            "fs.organic_recycle.regeneration",
            "utility",
            (
                (x("fs.organic_recycle.regeneration") - 0.4, org - 0.62),
                e("fs.organic_recycle.regeneration", "s", -0.4),
            ),
            False,
            "NaOH",
            (x("fs.organic_recycle.regeneration") - 0.4, org - 0.74),
            ports=("fs.organic_recycle.regeneration.aqueous_inlet",),
        ),
        S(
            "reaction_water",
            "fs.organic_recycle.regeneration",
            None,
            "utility",
            (
                e("fs.organic_recycle.regeneration", "s", 0.3),
                (x("fs.organic_recycle.regeneration") + 0.3, org - 0.62),
            ),
            False,
            "Reaction water",
            (x("fs.organic_recycle.regeneration") + 0.3, org - 0.74),
            ports=("fs.organic_recycle.regeneration.aqueous_outlet",),
        ),
        S(
            "strip_acid",
            None,
            "fs.strip.unit",
            "utility",
            ((x("fs.strip.unit") - 0.3, up_stub), e("fs.strip.unit", "n", -0.3)),
            False,
            "HCl strip acid",
            (x("fs.strip.unit") - 0.3, up_stub + 0.13),
            ports=("fs.strip.unit.aqueous_inlet",),
        ),
        S(
            "strip_liquor",
            "fs.strip.unit",
            "fs.cleanup.mixer",
            "main",
            run("fs.strip.unit", "fs.cleanup.mixer"),
            False,
            ports=(
                "fs.strip.unit.aqueous_outlet",
                "fs.cleanup.mixer.strip_liquor",
            ),
        ),
        # Strip-liquor cleanup, MVR concentration and primary carbonation
        S(
            "reagents",
            None,
            "fs.cleanup.mixer",
            "utility",
            ((x("fs.cleanup.mixer"), down_stub), e("fs.cleanup.mixer", "s")),
            False,
            "NaOH + Na₂CO₃",
            (x("fs.cleanup.mixer"), down_stub - 0.12),
            ports=("fs.cleanup.mixer.reagents",),
        ),
        S(
            "fs.cleanup.feed",
            "fs.cleanup.mixer",
            "fs.cleanup.precipitator",
            "main",
            run("fs.cleanup.mixer", "fs.cleanup.precipitator"),
        ),
        S(
            "sludge",
            "fs.cleanup.precipitator",
            None,
            "utility",
            (
                e("fs.cleanup.precipitator", "s"),
                (x("fs.cleanup.precipitator"), down_stub - 0.3),
            ),
            False,
            "Sludge",
            (x("fs.cleanup.precipitator"), down_stub - 0.42),
            ports=("fs.cleanup.precipitator.precipitate_outlet",),
        ),
        S(
            "fs.cleanup.slurry_liquor",
            "fs.cleanup.precipitator",
            "fs.cleanup.wash",
            "main",
            run("fs.cleanup.precipitator", "fs.cleanup.wash"),
        ),
        S(
            "wash_water",
            None,
            "fs.cleanup.wash",
            "utility",
            ((x("fs.cleanup.wash"), up_stub), e("fs.cleanup.wash", "n")),
            False,
            "Wash water",
            (x("fs.cleanup.wash"), up_stub + 0.13),
            ports=("fs.cleanup.wash.wash_water",),
        ),
        S(
            "fs.cleanup.washed_slurry",
            "fs.cleanup.wash",
            "fs.cleanup.filter",
            "main",
            run("fs.cleanup.wash", "fs.cleanup.filter"),
        ),
        S(
            "filter_cake",
            "fs.cleanup.filter",
            None,
            "utility",
            (e("fs.cleanup.filter", "s"), (x("fs.cleanup.filter"), down_stub - 0.3)),
            False,
            "Cake",
            (x("fs.cleanup.filter"), down_stub - 0.42),
            ports=("fs.cleanup.filter.cake",),
        ),
        S(
            "fs.cleanup.filtrate",
            "fs.cleanup.filter",
            "fs.cleanup.translator",
            "main",
            run("fs.cleanup.filter", "fs.cleanup.translator"),
        ),
        S(
            "fs.cleanup.concentrator_feed",
            "fs.cleanup.translator",
            "fs.concentration",
            "main",
            run("fs.cleanup.translator", "fs.concentration"),
        ),
        S(
            "vapor",
            "fs.concentration",
            None,
            "utility",
            (e("fs.concentration", "n"), (x("fs.concentration"), up_stub)),
            False,
            "Water vapor",
            (x("fs.concentration"), up_stub + 0.13),
            ports=("fs.concentration.vapor",),
        ),
        S(
            "fs.carbonation.concentrate_feed",
            "fs.concentration",
            "fs.carbonation.mixer",
            "main",
            run("fs.concentration", "fs.carbonation.mixer"),
        ),
        S(
            "soda_ash",
            None,
            "fs.carbonation.mixer",
            "utility",
            (
                (x("fs.carbonation.mixer") - 0.07, down_stub),
                e("fs.carbonation.mixer", "s", -0.07),
            ),
            False,
            "Soda ash",
            (x("fs.carbonation.mixer") - 0.07, down_stub - 0.14),
            ports=("fs.carbonation.mixer.soda_ash",),
        ),
        S(
            "fs.carbonation.feed",
            "fs.carbonation.mixer",
            "fs.carbonation.reactor",
            "main",
            run("fs.carbonation.mixer", "fs.carbonation.reactor"),
        ),
        S(
            "fs.carbonation.mother_liquor",
            "fs.carbonation.reactor",
            "fs.carbonation.splitter",
            "main",
            run("fs.carbonation.reactor", "fs.carbonation.splitter"),
        ),
        S(
            "fs.carbonation.recycle",
            "fs.carbonation.splitter",
            "fs.carbonation.mixer",
            "main",
            (
                e("fs.carbonation.splitter", "n"),
                (x("fs.carbonation.splitter"), sx + 1.15),
                (x("fs.carbonation.mixer"), sx + 1.15),
                e("fs.carbonation.mixer", "n"),
            ),
            True,
            "Mother-liquor recycle",
            (16.75, sx + 1.15),
        ),
        S(
            "fs.mother_liquor_return.purge",
            "fs.carbonation.splitter",
            "fs.mother_liquor_return.splitter",
            "main",
            (
                e("fs.carbonation.splitter", "e"),
                (18.35, sx),
                (18.35, _Y_TOP),
                e("fs.mother_liquor_return.splitter", "e"),
            ),
            True,
            "Purge",
            (18.35, 9.35),
        ),
        S(
            "return_waste",
            "fs.mother_liquor_return.splitter",
            None,
            "utility",
            (
                e("fs.mother_liquor_return.splitter", "n"),
                (x("fs.mother_liquor_return.splitter"), _Y_TOP + 0.55),
            ),
            False,
            "Waste",
            (x("fs.mother_liquor_return.splitter"), _Y_TOP + 0.67),
            ports=("fs.mother_liquor_return.splitter.waste",),
        ),
        S(
            "fs.mother_liquor_return.returned_liquor",
            "fs.mother_liquor_return.splitter",
            "fs.mother_liquor_return.conditioner",
            "main",
            back(
                "fs.mother_liquor_return.splitter",
                "fs.mother_liquor_return.conditioner",
            ),
        ),
        S(
            "conditioner_acid",
            None,
            "fs.mother_liquor_return.conditioner",
            "utility",
            (
                (x("fs.mother_liquor_return.conditioner") - 0.08, _Y_TOP + 0.55),
                e("fs.mother_liquor_return.conditioner", "n", -0.08),
            ),
            False,
            "HCl",
            (x("fs.mother_liquor_return.conditioner") - 0.22, _Y_TOP + 0.67),
        ),
        S(
            "conditioner_co2",
            "fs.mother_liquor_return.conditioner",
            None,
            "utility",
            (
                e("fs.mother_liquor_return.conditioner", "n", 0.08),
                (x("fs.mother_liquor_return.conditioner") + 0.08, _Y_TOP + 0.55),
            ),
            False,
            "CO₂",
            (x("fs.mother_liquor_return.conditioner") + 0.22, _Y_TOP + 0.67),
        ),
        S(
            "fs.mother_liquor_return.conditioned_liquor",
            "fs.mother_liquor_return.conditioner",
            "fs.feed_mixer",
            "main",
            (
                e("fs.mother_liquor_return.conditioner", "w"),
                (x("fs.feed_mixer"), _Y_TOP),
                e("fs.feed_mixer", "n"),
            ),
            True,
            "Conditioned mother-liquor purge, returned to the extraction feed",
            (8.6, _Y_TOP),
        ),
        S(
            "fs.crude_feed",
            "fs.carbonation.reactor",
            "fs.hot_wash",
            "main",
            (
                e("fs.carbonation.reactor", "s"),
                (x("fs.carbonation.reactor"), _Y_CRUDE),
                (x("fs.hot_wash") - 0.25, _Y_CRUDE),
                e("fs.hot_wash", "n", -0.25),
            ),
            True,
            "Crude Li₂CO₃ (s)",
            (8.6, _Y_CRUDE),
            ports=("fs.carbonation.reactor.sol_outlet",),
        ),
        # Finishing train
        S(
            "cake_wash_water",
            None,
            "fs.hot_wash",
            "utility",
            ((x("fs.hot_wash") + 0.35, fin + 0.85), e("fs.hot_wash", "n", 0.35)),
            False,
            "Hot wash water",
            (x("fs.hot_wash") + 0.35, fin + 0.97),
        ),
        S(
            "wash_filtrate",
            "fs.hot_wash",
            None,
            "utility",
            (e("fs.hot_wash", "s", 0.55), (x("fs.hot_wash") + 0.55, _Y_SLIP)),
            False,
            "Wash filtrate",
            (x("fs.hot_wash") + 0.55, _Y_SLIP - 0.12),
        ),
        S(
            "fs.washed_cake",
            "fs.hot_wash",
            "fs.bicarbonation",
            "finish",
            run("fs.hot_wash", "fs.bicarbonation"),
        ),
        S(
            "finishing_makeup",
            None,
            "fs.bicarbonation",
            "utility",
            (
                (x("fs.bicarbonation") - 0.15, _Y_SLIP),
                e("fs.bicarbonation", "s", -0.15),
            ),
            False,
            "CO₂ + DI water make-up",
            (x("fs.bicarbonation") - 0.15, _Y_SLIP - 0.12),
        ),
        S(
            "fs.cold_filtrate",
            "fs.bicarbonation",
            "fs.ix_polishing",
            "finish",
            run("fs.bicarbonation", "fs.ix_polishing"),
        ),
        S(
            "fs.polished_liquor",
            "fs.ix_polishing",
            "fs.economizer",
            "finish",
            run("fs.ix_polishing", "fs.economizer"),
        ),
        S(
            "fs.preheated_liquor",
            "fs.economizer",
            "fs.decarbonation",
            "finish",
            run("fs.economizer", "fs.decarbonation"),
        ),
        S(
            "fs.crystal_cake",
            "fs.decarbonation",
            "fs.product_handling",
            "finish",
            run("fs.decarbonation", "fs.product_handling"),
        ),
        S(
            "fs.mother_liquor",
            "fs.decarbonation",
            "fs.economizer",
            "liquor",
            (
                e("fs.decarbonation", "s", -0.15),
                (x("fs.decarbonation") - 0.15, _Y_LIQ),
                e("fs.economizer", "e", _Y_LIQ - fin),
            ),
            True,
            "Hot mother liquor",
            (10.3, _Y_LIQ),
        ),
        S(
            "fs.cooled_mother",
            "fs.economizer",
            "fs.bicarbonation",
            "liquor",
            (
                e("fs.economizer", "w", _Y_LIQ - fin),
                (x("fs.bicarbonation") + 0.15, _Y_LIQ),
                e("fs.bicarbonation", "s", 0.15),
            ),
            True,
            "Mother-liquor recycle",
            (7.55, _Y_LIQ),
        ),
        S(
            "fs.co2_recycle",
            "fs.decarbonation",
            "fs.bicarbonation",
            "co2",
            (
                e("fs.decarbonation", "n", -0.15),
                (x("fs.decarbonation") - 0.15, _Y_GAS),
                (x("fs.bicarbonation") + 0.18, _Y_GAS),
                e("fs.bicarbonation", "n", 0.18),
            ),
            True,
            "CO₂ recycle",
            (9.9, _Y_GAS),
        ),
        S(
            "fs.hardness_slip",
            "fs.ix_polishing",
            "fs.product_handling",
            "slip",
            (
                e("fs.ix_polishing", "s"),
                (x("fs.ix_polishing"), _Y_SLIP),
                (x("fs.product_handling") - 0.78, _Y_SLIP),
                e("fs.product_handling", "s", -0.78),
            ),
            True,
            "Hardness slip",
            (10.3, _Y_SLIP),
        ),
        S(
            "co2_vent",
            "fs.decarbonation",
            None,
            "utility",
            (
                e("fs.decarbonation", "n", 0.15),
                (x("fs.decarbonation") + 0.15, fin + 0.85),
            ),
            False,
            "CO₂ vent",
            (x("fs.decarbonation") + 0.27, fin + 0.85),
        ),
        S(
            "dryer_vapor",
            "fs.product_handling",
            None,
            "utility",
            (e("fs.product_handling", "n"), (x("fs.product_handling"), fin + 0.85)),
            False,
            "Water vapor",
            (x("fs.product_handling"), fin + 0.97),
        ),
        S(
            "product",
            "fs.product_handling",
            None,
            "feed",
            (e("fs.product_handling", "e"), (17.65, fin)),
            False,
        ),
    ]
    if draw_bleed:
        streams.append(
            S(
                "bleed_return",
                "fs.decarbonation",
                "fs.carbonation.mixer",
                "bleed",
                (
                    e("fs.decarbonation", "s", 0.15),
                    (x("fs.decarbonation") + 0.15, _Y_LIQ - 0.3),
                    (16.4, _Y_LIQ - 0.3),
                    (16.4, 7.65),
                    (x("fs.carbonation.mixer") + 0.07, 7.65),
                    e("fs.carbonation.mixer", "s", 0.07),
                ),
                False,
                "Bleed return (cooled)",
                (16.28, 6.5),
                ports=("fs.carbonation.mixer.bleed_return",),
            )
        )
        # Excess CO₂ leaves the returned bleed as it is cooled.
        streams.append(
            S(
                "bleed_co2",
                "fs.decarbonation",
                None,
                "utility",
                ((16.4, 6.0), (16.05, 6.0)),
                False,
                "CO₂ degas",
                (15.95, 6.0),
            )
        )
    else:
        streams.append(
            S(
                "finishing_purge",
                "fs.decarbonation",
                None,
                "main",
                (
                    e("fs.decarbonation", "s", 0.15),
                    (x("fs.decarbonation") + 0.15, _Y_LIQ - 0.3),
                    (12.15, _Y_LIQ - 0.3),
                ),
                False,
                "Finishing purge",
                (12.23, _Y_LIQ - 0.3),
            )
        )
    return streams


PFD_STREAMS = {s.key: s for s in _streams()}


def _hbta_declarations():
    """Washed MS-2 feed through the recovery liquor handoff."""
    extraction = "fs.extraction"
    scrub = "fs.hbta_recovery.scrub.unit"
    strip = "fs.hbta_recovery.strip.unit"
    split = "fs.hbta_recovery.acid_recovery"
    receiver = "fs.hbta_recovery.strip_liquid"
    y = _Y_SX
    units = {
        extraction: PFD_UNIT_REGISTRY[extraction],
        scrub: replace(PFD_UNIT_REGISTRY["fs.strip.unit"], label="Acid scrub", x=6.4),
        strip: replace(PFD_UNIT_REGISTRY["fs.strip.unit"], x=9.65),
        split: PfdUnit(
            "Acid recovery", "Separator", "IDAES", "strip", 12.7, y, "separator"
        ),
        receiver: PfdUnit(
            "Liquor handoff", "Translator", "IDAES", "strip", 15.3, y, "translator"
        ),
    }

    def run(src, dst):
        return ((_box(units[src])[2], y), (_box(units[dst])[0], y))

    streams = [
        PfdStream(
            "washed_feed",
            None,
            extraction,
            "feed",
            ((0.15, y), (_box(units[extraction])[0], y)),
            False,
            ports=(extraction + ".aqueous_inlet",),
        ),
        PfdStream(
            "loaded_organic",
            extraction,
            scrub,
            "organic",
            run(extraction, scrub),
            False,
            "Loaded organic",
            (4.78, y),
            (extraction + ".organic_outlet", scrub + ".organic_inlet"),
        ),
        PfdStream(
            "fs.hbta_recovery.strip.scrubbed",
            scrub,
            strip,
            "organic",
            run(scrub, strip),
            label="Scrubbed organic",
            label_at=(8.025, y),
        ),
        PfdStream(
            split + ".feed",
            strip,
            split,
            "main",
            run(strip, split),
            label="Strip liquor",
            label_at=(11.4, y),
        ),
        PfdStream(receiver + ".feed", split, receiver, "main", run(split, receiver)),
        PfdStream(
            "recovery_liquor",
            receiver,
            None,
            "main",
            ((_box(units[receiver])[2], y), (16.55, y)),
            False,
            ports=(receiver + ".outlet",),
        ),
    ]
    for path, inlet, outlet, style in (
        (extraction, "HBTA/TOPO", "Raffinate", "organic"),
        (scrub, "Scrub HCl", "Spent scrub", "utility"),
        (strip, "Strip HCl", "Stripped organic", "utility"),
    ):
        x = units[path].x
        _, bottom, _, top = _box(units[path])
        streams.append(
            PfdStream(
                path + ".feed",
                None,
                path,
                style,
                ((x + 0.35, y + 1.05), (x + 0.35, top)),
                False,
                inlet,
                (x + 0.35, y + 1.22),
                (
                    path
                    + (".organic_inlet" if path == extraction else ".aqueous_inlet"),
                ),
            )
        )
        streams.append(
            PfdStream(
                path + ".discharge",
                path,
                None,
                "organic" if path == strip else "main",
                ((x + 0.45, bottom), (x + 0.45, y - 1.05)),
                False,
                outlet,
                (x + 0.45, y - 1.22),
                (path + (".organic_outlet" if path == strip else ".aqueous_outlet"),),
            )
        )
    x = units[split].x
    streams.append(
        PfdStream(
            "recovered_acid",
            split,
            None,
            "utility",
            ((x, _box(units[split])[3]), (x, y + 1.05)),
            False,
            "Recovered HCl",
            (x, y + 1.22),
            (split + ".recovered",),
        )
    )
    return units, {s.key: s for s in streams}


def _route_id(route):
    return {
        "D2EHDTPA/BuPhen SX": "d2",
        "HBTA/TOPO": "hbta",
        "Adsorption/Li-IX": "ix",
        "adsorption_ix": "ix",
        "adsorption": "ix",
    }.get(route, route)


def _ix_declarations(units, streams):
    # The periodic bed is an inventory ledger, not a steady-state Pyomo unit.
    units = {
        k: v
        for k, v in units.items()
        if v.group not in ("extract", "strip")
        and not k.startswith("fs.mother_liquor_return")
    }
    streams = {
        k: v
        for k, v in streams.items()
        if all(u is None or u in units for u in (v.src, v.dst))
    }
    y = _Y_SX
    for stream in (
        PfdStream("raw_brine", None, None, "feed", ((0.12, y), (2.1, y)), False),
        PfdStream(
            "liquor",
            None,
            "fs.cleanup.mixer",
            "main",
            ((7.8, y), (9.8, y)),
            False,
            "Eluate",
            (8.8, y),
            ("fs.cleanup.mixer.strip_liquor",),
        ),
        PfdStream(
            "purge",
            "fs.carbonation.splitter",
            None,
            "main",
            ((17.9, y), (18.55, y)),
            False,
            "Purge",
            (18.64, y),
            ("fs.carbonation.splitter.purge",),
        ),
    ):
        streams[stream.key] = stream
    return units, streams


def pfd_declarations(route="d2", *, native=True, show_bleed_return=False):
    """Return D2, periodic IX or HBTA/TOPO unit and stream declarations.

    Set ``native=False`` for D2 on IDAES without Flash phase routing.
    """
    route = _route_id(route)
    if route == "hbta":
        if show_bleed_return:
            raise ValueError("HBTA recovery has no finishing bleed")
        return _hbta_declarations()
    if route not in ("d2", "ix"):
        raise ValueError(f"Unknown PFD route {route!r}")
    units = PFD_UNIT_REGISTRY.copy()
    streams = {s.key: s for s in _streams(show_bleed_return)}
    if not native:
        for path, cls in {
            "fs.carbonation.reactor": "Precipitator",
            "fs.bicarbonation": "ReactiveElectrolyteFlash",
            "fs.decarbonation": "ReactiveElectrolyteFlash",
            "fs.economizer": "SensibleEconomizer",
        }.items():
            units[path] = replace(
                units[path], cls=cls, library="PrOMMiS", new_unit=cls != "Precipitator"
            )
        streams["fs.crude_feed"] = replace(
            streams["fs.crude_feed"],
            ports=("fs.carbonation.reactor.precipitate_outlet",),
        )
    return _ix_declarations(units, streams) if route == "ix" else (units, streams)


# Numbered streams of ``detailed_stream_table`` stamped on the solved PFD.
_STREAM_TAGS = {
    "S1": (0.6, _Y_SX),
    "S2": (2.55, 9.05),
    "S3": (4.45, _Y_SX),
    "S4": (3.2, _Y_ORG),
    "S5": (9.3, _Y_SX),
    "S6": (13.05, _Y_SX),
    "S7": (15.1, _Y_SX),
    "S8": (18.3, 8.95),
    "S9": (16.6, 6.2),
    "S10": (5.4, _Y_FIN),
    "S11": (12.05, _Y_LIQ - 0.3),
    "S12": (16.6, _Y_FIN),
}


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


class _Pen:
    """Draw equipment outlines in one stroke and fill colour."""

    def __init__(self, ax, color, fill, lw, zorder):
        self.ax, self.color, self.fill, self.lw, self.z = ax, color, fill, lw, zorder

    def poly(self, points, closed=True, fill=True, lw=1.0):
        from matplotlib.patches import Polygon

        self.ax.add_patch(
            Polygon(
                points,
                closed=closed,
                facecolor=self.fill if fill else "none",
                edgecolor=self.color,
                linewidth=self.lw * lw,
                joinstyle="round",
                zorder=self.z,
            )
        )

    def rect(self, x0, y0, x1, y1, radius=0.0, fill=True, lw=1.0):
        from matplotlib.patches import FancyBboxPatch

        self.ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                boxstyle=f"round,pad=0.0,rounding_size={radius}",
                facecolor=self.fill if fill else "none",
                edgecolor=self.color,
                linewidth=self.lw * lw,
                zorder=self.z,
            )
        )

    def circle(self, cx, cy, r, fill=True, lw=1.0):
        from matplotlib.patches import Circle

        self.ax.add_patch(
            Circle(
                (cx, cy),
                r,
                facecolor=self.fill if fill else "none",
                edgecolor=self.color,
                linewidth=self.lw * lw,
                zorder=self.z,
            )
        )

    def line(self, xs, ys, lw=0.85, alpha=1.0):
        self.ax.plot(
            xs,
            ys,
            color=self.color,
            lw=self.lw * lw,
            alpha=alpha,
            solid_capstyle="round",
            zorder=self.z + 0.2,
        )

    def agitator(self, cx, top, bottom):
        """Motor, shaft and impeller of a stirred vessel."""
        self.line([cx, cx], [bottom + 0.07, top + 0.12])
        self.rect(cx - 0.05, top + 0.1, cx + 0.05, top + 0.17)
        self.line([cx - 0.08, cx + 0.08], [bottom + 0.04, bottom + 0.1], lw=0.9)
        self.line([cx - 0.08, cx + 0.08], [bottom + 0.1, bottom + 0.04], lw=0.9)

    def tank(self, cx, x0, x1, y0, y1):
        """Vertical vessel with a dished bottom and an agitator."""
        self.rect(x0, y0, x1, y1, radius=0.09)
        self.agitator(cx, y1, y0)


def _draw_equipment_icon(ax, icon, cx, cy, color, fill, lw=1.1, zorder=4):
    """Draw a textbook equipment glyph on the flow line through (cx, cy)."""
    import numpy as np

    pen = _Pen(ax, color, fill, lw, zorder)
    hw, top, bottom = _BODY[icon]
    x0, x1, y0, y1 = cx - hw, cx + hw, cy - bottom, cy + top
    if icon == "mixer_settler":
        pen.rect(x0, y0, x1, y1, radius=0.05)
        div = x0 + 0.34
        pen.line([div, div], [y0, y1], lw=0.8)
        pen.line([div + 0.06, x1 - 0.06], [cy - 0.02, cy - 0.02], lw=0.7, alpha=0.7)
        pen.line([div + 0.06, x1 - 0.06], [cy + 0.07, cy + 0.07], lw=0.5, alpha=0.4)
        pen.agitator(x0 + 0.17, y1, y0)
    elif icon == "softener":
        pen.poly(
            [(x0, y1), (x1, y1), (x1, cy - 0.08), (cx, y0), (x0, cy - 0.08)],
        )
        pen.agitator(cx, y1, cy - 0.12)
    elif icon == "evaporator":
        pen.rect(x0, y0, x1, y1, radius=0.12)
        pen.line([x0 + 0.03, x1 - 0.03], [cy + 0.1, cy + 0.1], lw=0.6, alpha=0.6)
        zx = np.linspace(x0 + 0.06, x1 - 0.06, 7)
        zy = cy - 0.12 + 0.07 * np.array([0, 1, -1, 1, -1, 1, 0])
        pen.line(zx, zy, lw=0.85)
    elif icon in ("crystallizer", "bicarb"):
        pen.tank(cx, x0, x1, y0, y1)
        if icon == "crystallizer":
            for dx, dy in ((-0.17, -0.18), (0.16, -0.2), (0.13, -0.08)):
                ax.plot(
                    cx + dx,
                    cy + dy,
                    marker="D",
                    markersize=2.6,
                    markerfacecolor="none",
                    markeredgecolor=color,
                    markeredgewidth=0.8,
                    zorder=zorder + 0.4,
                )
        else:
            for dx, dy, r in (
                (-0.16, 0.08, 0.025),
                (-0.12, -0.02, 0.018),
                (0.15, 0.04, 0.022),
            ):
                pen.circle(cx + dx, cy + dy, r, fill=False, lw=0.7)
    elif icon == "washer":
        # Stirred repulp tank and a belt filter
        pen.tank(x0 + 0.21, x0, x0 + 0.42, y0, y1)
        bx0, bx1, by = x0 + 0.56, x1, cy - 0.02
        pen.rect(bx0, by - 0.09, bx1, by + 0.09, radius=0.09)
        pen.circle(bx0 + 0.09, by, 0.05, lw=0.8)
        pen.circle(bx1 - 0.09, by, 0.05, lw=0.8)
        for k in range(4):
            xx = bx0 + 0.2 + 0.07 * k
            pen.line([xx, xx - 0.03], [by + 0.07, by + 0.16], lw=0.6)
        pen.line([x0 + 0.42, bx0], [cy, cy], lw=0.9)
    elif icon == "ix":
        for c in (cx - 0.18, cx + 0.18):
            pen.rect(c - 0.12, y0, c + 0.12, y1, radius=0.1)
            lo, hi = y0 + 0.12, y1 - 0.12
            pen.line([c - 0.12, c + 0.12], [lo, lo], lw=0.6)
            pen.line([c - 0.12, c + 0.12], [hi, hi], lw=0.6)
            pen.line([c - 0.1, c + 0.1], [lo, hi], lw=0.6)
            pen.line([c - 0.1, c + 0.1], [hi, lo], lw=0.6)
        pen.line([cx - 0.06, cx + 0.06], [cy, cy], lw=0.9)
    elif icon == "plate_hx":
        pen.rect(x0, y0, x1, y1, radius=0.03)
        for k in range(1, 6):
            xx = x0 + k * (x1 - x0) / 6
            pen.line([xx, xx], [y0 + 0.05, y1 - 0.05], lw=0.55)
    elif icon == "dryer":
        # Centrifuge, indirect dryer with heating coil, and mill
        c0 = x0 + 0.2
        pen.poly([(x0, y1), (c0 + 0.2, y1), (c0 + 0.12, y0), (x0 + 0.08, y0)])
        pen.line([c0, c0], [y0 + 0.05, y1 + 0.1], lw=0.8)
        pen.rect(cx - 0.36, cy - 0.14, cx + 0.36, cy + 0.14, radius=0.07)
        zx = np.linspace(cx - 0.28, cx + 0.28, 9)
        zy = cy + 0.06 * np.array([0, 1, -1, 1, -1, 1, -1, 1, 0])
        pen.line(zx, zy, lw=0.8)
        pen.circle(x1 - 0.17, cy, 0.17)
        pen.line([x1 - 0.27, x1 - 0.07], [cy - 0.1, cy + 0.1], lw=0.7)
        pen.line([x1 - 0.27, x1 - 0.07], [cy + 0.1, cy - 0.1], lw=0.7)
        pen.line([c0 + 0.17, cx - 0.36], [cy, cy], lw=0.9)
        pen.line([cx + 0.36, x1 - 0.34], [cy, cy], lw=0.9)


def _draw_compressor(ax, x, y, color, fill):
    """Recycle compressor on a stream running right to left."""
    _Pen(ax, color, fill, 1.0, 4).poly(
        [
            (x + 0.22, y - 0.17),
            (x - 0.22, y - 0.09),
            (x - 0.22, y + 0.09),
            (x + 0.22, y + 0.17),
        ]
    )


def _draw_poly_arrow(
    ax, points, color, lw=1.6, ls="-", zorder=2, mutation_scale=12.0, gid=None
):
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
            gid=gid,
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
            gid=gid,
        )
    )


_FINISH = "#0F766E"
_STREAM_STYLE = {
    # style: (colour, line width, dash pattern)
    "feed": ("ink", 1.9, "-"),
    "main": ("ink", 1.35, "-"),
    "organic": ("pipe_organic", 1.3, (0, (4, 2.2))),
    "finish": ("finish", 1.35, "-"),
    "co2": ("finish", 1.2, (0, (1.2, 1.8))),
    "liquor": ("finish", 1.2, "-"),
    "slip": ("muted", 1.05, "-"),
    "utility": ("muted", 0.9, "-"),
    "bleed": ("pipe_bleed", 1.6, (0, (5, 2.5))),
}


def _color(key):
    return _FINISH if key == "finish" else _PALETTE[key]


def _spotlight(highlight, registry):
    """Return the highlighted unit paths and stream keys, or ``None`` for the full PFD.

    ``highlight`` may name unit paths, stream keys, the unit ``group`` keys of
    ``registry``, ``"finishing"`` or ``"upstream"``.
    """
    if not highlight:
        return None, None
    units, keys = set(), set(highlight)
    for name in highlight:
        groups = {
            "finishing": _FINISHING_GROUPS,
            "upstream": {u.group for u in registry.values()} - set(_FINISHING_GROUPS),
        }.get(name, {name})
        units |= {p for p, u in registry.items() if u.group in groups}
        if name in registry:
            units.add(name)
    return units, keys


def _draw_junction(ax, unit, x, y, active, gid):
    """Draw a compact mixer (circle), separator (diamond) or translator (square) glyph."""
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon

    edge = _PALETTE["ink"] if active else _PALETTE["dim_ink"]
    face = "#FFFFFF" if active else _PALETTE["dim_fill"]
    r = _GLYPH_R
    style = dict(facecolor=face, edgecolor=edge, linewidth=1.1, zorder=5, gid=gid)
    if unit.kind == "mixer":
        patch = Circle((x, y), r, **style)
    elif unit.kind == "separator":
        patch = Polygon(
            [(x - r, y), (x, y + r), (x + r, y), (x, y - r)], closed=True, **style
        )
    else:
        s = 0.82 * r
        patch = FancyBboxPatch(
            (x - s, y - s),
            2 * s,
            2 * s,
            boxstyle="round,pad=0.0,rounding_size=0.035",
            **style,
        )
    ax.add_patch(patch)
    ax.text(
        x,
        y - 0.005,
        unit.kind[0].upper(),
        fontsize=5.4,
        fontweight="bold",
        color=edge,
        ha="center",
        va="center",
        zorder=6,
        parse_math=False,
    )


def _draw_caption(ax, unit, active, eos):
    """Label a unit with its noun, unit-model class and new-unit star."""
    x0, y0, x1, y1 = _box(unit)
    card = unit.kind in ("eos", "alg")
    gap = 0.08
    # Agitator motors stand above the vessel tops.
    above = y1 + gap + (0.2 if card else 0.0)
    tx, ty, ha, va = {
        "n": (unit.x, above, "center", "bottom"),
        "nw": (x0 - 0.04, y1 + gap, "right", "bottom"),
        "s": (unit.x, y0 - gap, "center", "top"),
        "sw": (unit.x + 0.3, y0 - gap, "right", "top"),
        "se": (unit.x - 0.05, y0 - gap, "left", "top"),
        "e": (x1 + 0.1, unit.y - 0.1, "left", "top"),
    }[unit.caption]
    noun_color = _PALETTE["ink"] if active else _PALETTE["dim_ink"]
    accent = _PALETTE["eos_accent"] if eos else _PALETTE["muted"]
    lines = [
        (unit.label, 7.2 if card else 6.3, "bold", noun_color),
        (
            unit.cls,
            6.0 if card else 5.6,
            "normal",
            accent if active else _PALETTE["dim_sub"],
        ),
    ]
    if va == "bottom":
        lines.reverse()
    anchor = None
    for text, size, weight, color in lines:
        kw = dict(
            fontsize=size,
            fontweight=weight,
            color=color,
            ha=ha,
            va=va,
            zorder=6,
            annotation_clip=False,
        )
        if anchor is None:
            artist = ax.annotate(text, (tx, ty), **kw)
        else:
            x = {"center": 0.5, "left": 0.0, "right": 1.0}[ha]
            artist = ax.annotate(
                text,
                (x, 0.0 if va == "top" else 1.0),
                xycoords=anchor,
                xytext=(0, -1.2 if va == "top" else 1.2),
                textcoords="offset points",
                **kw,
            )
        if text == unit.label and unit.new_unit:
            ax.annotate(
                "★",
                (1.0, 0.5),
                xycoords=artist,
                xytext=(2.5, 0.5),
                textcoords="offset points",
                fontsize=8.6,
                color=_PALETTE["new_unit" if active else "new_unit_dim"],
                ha="left",
                va="center",
                zorder=6,
            )
        anchor = artist


def _draw_unit(ax, path, unit, active, spotlight):
    """Draw a process unit glyph with its caption; the body box carries the unit gid."""
    from matplotlib.patches import Rectangle

    eos = unit.kind == "eos"
    if active:
        color = _PALETTE["eos_accent"] if eos else _PALETTE["ink"]
        fill = _PALETTE["eos_fill"] if eos else "#F1F4F5"
    else:
        color, fill = _PALETTE["dim_ink"], _PALETTE["dim_fill"]
    x0, y0, x1, y1 = _box(unit)
    if active and spotlight:
        ax.add_patch(
            Rectangle(
                (x0 - 0.12, y0 - 0.1),
                x1 - x0 + 0.24,
                y1 - y0 + 0.2,
                facecolor=_PALETTE["eos_fill"] if eos else "#EEF2F6",
                edgecolor="none",
                zorder=1.5,
            )
        )
    ax.add_patch(
        Rectangle(
            (x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor="none", gid=path
        )
    )
    _draw_equipment_icon(ax, unit.icon, unit.x, unit.y, color, fill, lw=1.1, zorder=4)
    _draw_caption(ax, unit, active, eos)


def _draw_star(ax, x, y, color):
    """Mark a unit model built for this flowsheet."""
    ax.text(
        x,
        y,
        "★",
        fontsize=9,
        color=color,
        ha="center",
        va="center",
        zorder=5,
        parse_math=False,
    )


def _draw_legend(ax, x0, y0, draw_bleed, recovery_only, organic=True):
    """One-row legend: unit styles, junction badges and stream kinds."""
    from matplotlib.patches import Rectangle

    def label(x, text, color=None, bold=False):
        t = ax.text(
            x,
            y0,
            text,
            fontsize=6.6,
            color=color or _PALETTE["ink_secondary"],
            fontweight="bold" if bold else "normal",
            ha="left",
            va="center",
            parse_math=False,
        )
        return t

    x = x0
    for color, fill, text in (
        (_PALETTE["eos_accent"], _PALETTE["eos_fill"], "ePC-SAFT equilibrium"),
        (_PALETTE["ink"], "#F1F4F5", "Stock IDAES / PrOMMiS unit"),
    ):
        ax.add_patch(
            Rectangle((x, y0 - 0.1), 0.3, 0.2, facecolor=fill, edgecolor=color, lw=1.0)
        )
        label(x + 0.4, text)
        x += 0.4 + 0.075 * len(text) + 0.3
    if not recovery_only:
        _draw_star(ax, x + 0.08, y0, _PALETTE["new_unit"])
        label(x + 0.25, "New generic PrOMMiS unit")
        x += 0.25 + 0.075 * 25 + 0.3
    for kind, text in (
        ("mixer", "Mixer"),
        ("separator", "Separator"),
        ("translator", "Translator"),
    ):
        if recovery_only and kind == "mixer":
            continue
        _draw_junction(
            ax, PfdUnit("", "", "", "", 0, 0, kind), x + 0.15, y0, True, None
        )
        label(x + 0.38, text)
        x += 0.38 + 0.075 * len(text) + 0.25
    streams = [
        ("main", "Aqueous" if recovery_only else "Shared backbone"),
    ]
    if organic:
        streams.append(("organic", "Organic"))
    if not recovery_only:
        streams.append(("finish", "Finishing train"))
    if draw_bleed:
        streams.append(("bleed", "Bleed return"))
    for style, text in streams:
        key, lw, dash = _STREAM_STYLE[style]
        ax.plot([x, x + 0.45], [y0, y0], color=_color(key), lw=lw, ls=dash)
        label(
            x + 0.55, text, _color(key) if style == "bleed" else None, style == "bleed"
        )
        x += 0.55 + 0.075 * len(text) + 0.25


def _snapshot(row):
    if isinstance(row, reporting.SiteRouteResult):
        return row
    return getattr(row, "result", None) or (
        row.get("result") if isinstance(row, dict) else None
    )


def _summary_plot(title, lines, show, ax=None):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 1 + 0.38 * len(lines)), layout="constrained")
    ax.axis("off")
    ax.set_title(title, loc="left")
    for i, line in enumerate(lines):
        ax.text(
            0,
            (len(lines) - i - 0.5) / len(lines),
            line,
            transform=ax.transAxes,
            va="center",
            fontsize=9,
            parse_math=False,
        )
    if show:
        plt.show()
    return ax.figure, ax


def _stream_lines(result):
    lines = []
    if result:
        for stream in result.streams.values():
            rate = stream.volume_l_h
            li = stream.kg_h.get("Li")
            parts = [stream.label, stream.phase, stream.destination]
            if rate is not None:
                parts.append(f"{rate:,.4g} L/h")
            if stream.kg_h.get("Li2CO3") is not None:
                parts.append(f"{stream.kg_h['Li2CO3']:,.4g} kg Li₂CO₃/h")
            if li is not None:
                parts.append(f"{li:,.4g} kg Li/h")
            lines.append("  ·  ".join(filter(None, parts)))
        if result.product:
            lines.extend(_grade_lines(result.product))
    return lines or ["Stream data unavailable"]


def plot_flowsheet(
    highlight=None,
    *,
    show_bleed_return=False,
    route=None,
    native=True,
    title=None,
    subtitle=None,
    feed_label="Raw produced\nwater",
    product_label="Battery-grade\nLi₂CO₃ (s)",
    figsize=None,
    ax=None,
    show=True,
    model=None,
    row=None,
):
    """Render D2, adsorption/IX or HBTA/TOPO, or summarize undeclared streams.

    Use ``route="hbta"`` for the washed-feed recovery diagram. A built HBTA
    model selects this diagram automatically. For D2 without a model, use
    ``native=False`` to show the released IDAES substitutions.

    In D2 the upstream plant runs left to right above the plant gate and the finishing train
    left to right below it. Every unit model on ``m.fs`` is drawn from
    ``PFD_UNIT_REGISTRY`` as an equipment glyph (blue for ePC-SAFT equilibrium units) or,
    for IDAES mixers, separators and translators, as an M, S or T badge. A gold star marks
    the generic unit models of ``prommis.produced_water.unit_models``. Every flowsheet
    ``Arc`` and every material stream the flowsheet models across the plant boundary is
    drawn from ``PFD_STREAMS``; artists carry the unit path or stream key as their ``gid``.
    ``highlight`` spotlights unit paths, stream keys, unit groups (``"extract"``,
    ``"strip"``, ``"clean"``, ``"evaporate"``, ``"carbonate"``, ``"wash"``,
    ``"cold_bicarb"``, ``"ix_resin"``, ``"economizer"``, ``"hot_recryst"``,
    ``"dry_mill"``), ``"upstream"`` or ``"finishing"``.

    Pass a solved ``model`` (and optionally its ``row`` from ``solve_system``) to stamp the
    numbered streams S1-S12 of ``detailed_stream_table`` on the PFD with solved callouts.
    Each unit then shows the class of the unit model built on ``model``, starred when that
    class comes from ``prommis.produced_water.unit_models``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    result = _snapshot(row) or _snapshot(model)
    if isinstance(model, reporting.SiteRouteResult):
        model = None
    route = _route_id(route)
    built = getattr(getattr(model, "recovery", None), "applicability", None)
    selected = built.route if built else result.route_id if result else None
    if model is not None and not selected:
        selected = (
            "hbta"
            if hasattr(getattr(model, "fs", None), "hbta_recovery")
            else (
                "d2"
                if hasattr(getattr(model, "fs", None), "organic_recycle")
                else "unknown"
            )
        )
    if selected and route and route != _route_id(selected):
        raise ValueError("PFD route does not match the built model")
    route = _route_id(selected) or route or "d2"
    if result and _route_id(result.route_id) != route:
        raise ValueError("Snapshot route does not match the built model")
    if (
        model is not None
        and not result
        and route != "hbta"
        and built is not None
        and hasattr(model.recovery, "liquor")
    ):
        from prommis.produced_water.produced_water_flowsheet import flowsheet_result

        result = flowsheet_result(model)
    if (
        route not in ("d2", "hbta", "ix")
        or (result and result.solve_state != "solved" and model is None)
        or (model is not None and not hasattr(model, "fs"))
    ):
        return _summary_plot(
            title or f"{route} • Stream summary", _stream_lines(result), show, ax
        )
    recovery_only = route == "hbta"
    draw_bleed = bool(show_bleed_return or (highlight and "bleed_return" in highlight))
    if model is not None and not recovery_only:
        from prommis.produced_water import native_flowsheet

        native = native_flowsheet.SUPPORTED
        draw_bleed = hasattr(model.fs, "finishing_return") or hasattr(
            getattr(model.fs, "finishing_bleed_link", None), "link"
        )
        if hasattr(getattr(model.fs, "finishing_return", None), "conditioned"):
            return _summary_plot(
                title or "Extraction return • Stream summary",
                _stream_lines(result),
                show,
                ax,
            )
    registry, streams = pfd_declarations(
        route, native=native, show_bleed_return=draw_bleed
    )
    if model is not None and any(model.find_component(k) is None for k in registry):
        return _summary_plot(
            title or f"{route} • Stream summary", _stream_lines(result), show, ax
        )
    product = result.product if result else None
    if product and product.compliant is not True:
        product_label = "Dry product"
    grade = _grade_lines(product) if product else []
    if route == "ix":
        product_label = "Dry product" if not product else product_label
        if result:
            grade = _stream_lines(result)
    elif recovery_only and result:
        grade = _stream_lines(result)
    hl_units, hl_keys = _spotlight(highlight, registry)
    spotlight = hl_units is not None

    def unit_active(path):
        return not spotlight or path in hl_units

    def stream_active(s):
        return (
            not spotlight or s.key in hl_keys or s.src in hl_units or s.dst in hl_units
        )

    x_min, x_max = 0.0, 19.35
    y_min = -0.75 if result and route == "d2" else 0.55
    line_count = (
        (len(grade) + 1) // 2
        if len(grade) > 6 and max(map(len, grade)) <= 100
        else len(grade)
    )
    y_min -= 0.25 * line_count
    y_max = 10.15 if route == "ix" else 11.15
    if recovery_only:
        y_min, y_max = 6.1 - 0.25 * line_count, 10.05
        feed_label = "Softened, washed\nMS-2 brine"
        product_label = "Recovery liquor\nfs.strip_liquid.outlet"
    elif title and subtitle is None and product and product.compliant:
        sodium = product.mg_kg_solids.get("Na")
        if sodium is not None and product.passes("Na"):
            subtitle = f"{sodium:.1f} ppm Na in dry solids • governing assays below"
    if title:
        y_max += 0.75

    with plt.rc_context(_base_rc()):
        if ax is None:
            fig_w = 14.0
            fig_h = round(fig_w * (y_max - y_min) / (x_max - x_min), 2)
            fig, ax = plt.subplots(figsize=figsize or (fig_w, fig_h), dpi=180)
        else:
            fig = ax.figure
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.axis("off")

        if title:
            ax.text(
                0.1,
                y_max - 0.3,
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
                    0.1,
                    y_max - 0.65,
                    subtitle,
                    fontsize=8.6,
                    color=_PALETTE["muted"],
                    ha="left",
                    va="center",
                    parse_math=False,
                )

        if not recovery_only:
            # Plant gate between the upstream plant and the finishing train
            ax.plot(
                [x_min + 0.05, x_max - 0.05],
                [_Y_GATE, _Y_GATE],
                color=_PALETTE["ink"],
                lw=1.0,
                ls=(0, (7, 3, 1.5, 3)),
                zorder=1.2,
            )
            ax.text(
                0.12,
                _Y_GATE + 0.1,
                "Plant gate",
                fontsize=7.6,
                fontweight="bold",
                color=_PALETTE["ink"],
                ha="left",
                va="bottom",
                parse_math=False,
            )

            # Tinted frame around the extraction-agnostic finishing train
            fin_units = {
                p for p, u in PFD_UNIT_REGISTRY.items() if u.group in _FINISHING_GROUPS
            }
            fin_on = not spotlight or bool(fin_units & hl_units)
            fx0, fy0, fx1, fy1 = _FIN_FRAME
            ax.add_patch(
                FancyBboxPatch(
                    (fx0, fy0),
                    fx1 - fx0,
                    fy1 - fy0,
                    boxstyle="round,pad=0.0,rounding_size=0.14",
                    facecolor="#F1F7F6",
                    edgecolor=_FINISH if fin_on else _PALETTE["rule_strong"],
                    linewidth=0.9,
                    linestyle=(0, (4, 3)),
                    zorder=1.0,
                )
            )
            ax.text(
                fx1 - 0.12,
                fy0 + 0.12,
                "Finishing train (extraction-agnostic)",
                fontsize=7.2,
                fontweight="bold",
                color=_FINISH if fin_on else _PALETTE["dim_ink"],
                ha="right",
                va="bottom",
                parse_math=False,
            )

        for path, unit in registry.items():
            if model is not None:
                unit = _as_built(unit, model.find_component(path))
            active = unit_active(path)
            if unit.kind in ("eos", "alg"):
                _draw_unit(ax, path, unit, active, spotlight)
            else:
                _draw_junction(ax, unit, unit.x, unit.y, active, path)
                _draw_caption(ax, unit, active, False)

        if not recovery_only:
            gas_on = not spotlight or stream_active(PFD_STREAMS["fs.co2_recycle"])
            _draw_compressor(
                ax,
                7.85,
                _Y_GAS,
                _FINISH if gas_on else _PALETTE["dim_ink"],
                "#F1F4F5" if gas_on else _PALETTE["dim_fill"],
            )

        for s in streams.values():
            active = stream_active(s)
            color_key, lw, dash = _STREAM_STYLE[s.style]
            color = _color(color_key) if active else _PALETTE["dim_pipe"]
            _draw_poly_arrow(
                ax,
                list(s.path),
                color=color,
                lw=lw if active else min(lw, 1.0),
                ls=dash,
                mutation_scale=8.0 if s.style == "utility" else 10.0,
                zorder=2.5,
                gid=s.key,
            )
            if s.label:
                lx, ly = s.label_at
                on_line = any(
                    (
                        abs(ly - a[1]) < 1e-9
                        and abs(ly - b[1]) < 1e-9
                        and min(a[0], b[0]) - 1e-9 <= lx <= max(a[0], b[0]) + 1e-9
                    )
                    or (
                        abs(lx - a[0]) < 1e-9
                        and abs(lx - b[0]) < 1e-9
                        and min(a[1], b[1]) - 1e-9 <= ly <= max(a[1], b[1]) + 1e-9
                    )
                    for a, b in zip(s.path, s.path[1:])
                )
                # Align the label away from the nearest bend or end of its stream.
                end = min(s.path, key=lambda p: (p[0] - lx) ** 2 + (p[1] - ly) ** 2)
                utility = s.style == "utility"
                ax.text(
                    lx,
                    ly,
                    f" {s.label} " if on_line else s.label,
                    fontsize=6.3 if utility else 6.8,
                    color=(
                        (_PALETTE["muted"] if utility else color)
                        if active
                        else _PALETTE["dim_ink"]
                    ),
                    fontweight="bold" if s.style == "bleed" and active else "normal",
                    ha=(
                        "center"
                        if on_line or abs(lx - end[0]) < 1e-9
                        else ("left" if lx > end[0] else "right")
                    ),
                    va="center",
                    parse_math=False,
                    bbox=(
                        dict(boxstyle="square,pad=0.05", facecolor=_PALETTE["bg"], lw=0)
                        if on_line
                        else None
                    ),
                    zorder=2.7,
                )

        labels = (
            (feed_label, 0.12, _Y_SX + 0.12, "left", "bottom", "raw_brine"),
            (product_label, 17.75, _Y_FIN, "left", "center", "product"),
        )
        if recovery_only:
            labels = (
                (feed_label, 0.15, _Y_SX + 0.12, "left", "bottom", "washed_feed"),
                (product_label, 16.65, _Y_SX, "left", "center", "recovery_liquor"),
            )
        for text, x, y, ha, va, key in labels:
            active = stream_active(streams[key])
            ax.text(
                x,
                y,
                text,
                fontsize=7.6,
                fontweight="bold" if active else "normal",
                color=_PALETTE["ink"] if active else _PALETTE["dim_ink"],
                ha=ha,
                va=va,
                linespacing=1.15,
                parse_math=False,
            )

        _draw_legend(
            ax,
            0.3,
            6.45 if recovery_only else 0.85,
            draw_bleed,
            recovery_only,
            organic=route != "ix",
        )

        if route == "ix":
            ax.add_patch(
                FancyBboxPatch(
                    (2.1, _Y_SX - 0.4),
                    5.7,
                    0.8,
                    boxstyle="round,pad=0",
                    fc=_PALETTE["alg_fill"],
                    ec=_PALETTE["alg_border"],
                )
            )
            cycle = getattr(model, "ix_cycle", None)
            stages = (
                " → ".join(stage.name.capitalize() for stage in cycle.stages)
                if cycle
                else "Loading → Displacement → Elution → Regeneration"
            )
            ax.text(
                4.95,
                _Y_SX,
                f"Adsorption / Li-IX cycle\n{stages}",
                ha="center",
                va="center",
                fontsize=8,
            )
        if result and route == "d2" and product and result.streams:
            _annotate_streams(ax, result)
        for index, line in enumerate(grade):
            column, position = divmod(index, line_count)
            ax.text(
                0.35 + 9.5 * column,
                y_min + 0.14 + (line_count - position - 1) * 0.25,
                line,
                fontsize=7,
                va="center",
                parse_math=False,
            )

        fig.subplots_adjust(left=0.004, right=0.996, top=0.994, bottom=0.006)
        if show:
            plt.show()
        return fig, ax


def _as_built(unit, block):
    """Read a unit's class and new-unit star from the unit model built on the flowsheet."""
    if block is None:
        return unit
    module = type(block).__module__.split(".")[0]
    return replace(
        unit,
        cls=type(block).__name__.removeprefix("_Scalar"),
        library={"prommis": "PrOMMiS", "idaes": "IDAES"}.get(module, unit.library),
        new_unit=any(
            c.__module__.startswith("prommis.produced_water.unit_models.")
            for c in type(block).__mro__
        ),
    )


def _annotate_streams(ax, result):
    """Stamp numbered stream badges and a row of solved callout cards on the PFD."""
    from matplotlib.patches import FancyBboxPatch

    from prommis.produced_water.produced_water_flowsheet import detailed_stream_table

    table = detailed_stream_table(result)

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

    if not _STREAM_TAGS.keys() <= data.keys():
        return
    for label, (x, y) in _STREAM_TAGS.items():
        badge(x, y, label)

    li = {k: v["Li flow (kg/h)"] for k, v in data.items()}
    product = [f"{data['S12']['Li₂CO₃(s) (kg/h)']:,.0f} kg/h Li₂CO₃"]
    if result.economics and result.economics.usd_t is not None:
        product.append(f"{_usd(result.economics.usd_t)}/t LCE delivered")
    bleed = result.controls.get("bleed_fraction", {}).get("value")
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
                (
                    f"{100 * bleed:.2f}% bleed"
                    if bleed is not None
                    else "Bleed unavailable"
                ),
                f"{s11['Volumetric flow (m³/h)']:,.2f} m³/h · {li['S11']:,.1f} kg/h Li",
            ],
        ),
        ("S12", "Dry product", product),
    )
    x0, x1, gap = 0.3, 18.3, 0.14
    width = (x1 - x0 - gap * (len(cards) - 1)) / len(cards)
    top, height = 0.42, 1.12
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


def _economics(value):
    if isinstance(value, reporting.Economics):
        return value
    result = _snapshot(value)
    return (
        result.economics
        if result
        else value.get("economics") if isinstance(value, dict) else None
    )


def _charges(value):
    economics = _economics(value)
    if economics:
        if (
            economics.usd_t is None
            or not economics.accounts
            or not economics.saleable_t_y
            or economics.withheld_reason
        ):
            return {}, None
        groups = {}
        for account in economics.accounts.values():
            if account.annual_usd is None:
                return {}, None
            key = account.category.replace("_", " ").title()
            groups[key] = (
                groups.get(key, 0) + account.annual_usd / economics.saleable_t_y
            )
        return groups, economics.usd_t
    if (
        not isinstance(value, dict)
        or "economics" in value
        or value.get("withheld_reason")
    ):
        return {}, None
    parts = {label: value[k] for k, label, _ in _COST_PARTS if k in value}
    if "vom_usd_t" in value and "other_vom_usd_t" not in value:
        if "buphen_vom_usd_t" in value:
            parts["Other variable O&M"] = value["vom_usd_t"] - value["buphen_vom_usd_t"]
        else:
            parts["Variable O&M"] = value["vom_usd_t"]
    return parts, value.get("total_usd_t", sum(parts.values()) if parts else None)


def _validate_cost_summaries(cases):
    """Compare shared financial fields even when a summary omits the product."""
    economics = [_economics(v) for v in cases.values()]
    if not any(economics):
        return
    reference = None
    specification = None
    for (name, value), e in zip(cases.items(), economics):
        if not e or _charges(value)[1] is None:
            raise ValueError(f"Incomplete comparison basis for {name}")
        basis = (
            e.gate,
            e.product_definition,
            *(
                e.basis.get(k)
                for k in (
                    "reporting_year",
                    "capacity_m3_h",
                    "operating_hours",
                    "capacity_factor",
                    "discount_rate",
                    "operating_life",
                    "crf",
                )
            ),
        )
        if None in basis:
            raise ValueError(f"Incomplete comparison basis for {name}")
        if reference is not None and reference != basis:
            raise ValueError(f"Incompatible comparison basis for {name}")
        reference = basis
        result = _snapshot(value)
        product = (
            result.product
            if result
            else value.get("product") if isinstance(value, dict) else None
        )
        if isinstance(product, reporting.Product):
            if specification is not None and specification != product.specification:
                raise ValueError(f"Incompatible comparison basis for {name}")
            specification = product.specification


def plot_cost_breakdown(
    cases, *, title="Delivered LCE cost breakdown", benchmarks=None, show=True
):
    """Group signed annual accounts once per tonne of saleable product."""
    import matplotlib.pyplot as plt

    if not isinstance(cases, dict) or {
        "economics",
        "capex_usd_t",
        "vom_usd_t",
        "result",
    }.intersection(cases):
        cases = {"Plant": cases}
    if len(cases) > 1:
        snapshots = [r for v in cases.values() if (r := _snapshot(v))]
        if snapshots:
            reporting.validate_comparison(snapshots)
        if len(snapshots) < len(cases):
            _validate_cost_summaries(cases)
    values = [_charges(v) for v in cases.values()]
    groups = list(dict.fromkeys(k for parts, _ in values for k in parts))
    colors = ("#234C70", "#68AEC1", "#F2C65B", "#765492", "#D98245", "#36947D")
    fig, ax = plt.subplots(figsize=(10, 2.6 + 0.5 * len(values)), layout="constrained")
    if benchmarks:
        _draw_benchmarks(ax, benchmarks)
    for i, (parts, total) in enumerate(values):
        positive = negative = 0
        for k, amount in parts.items():
            ax.barh(
                i,
                amount,
                left=negative if amount < 0 else positive,
                label=k,
                color=(
                    "#913C16" if amount < 0 else colors[groups.index(k) % len(colors)]
                ),
                hatch="////" if amount < 0 else None,
                edgecolor="white",
                linewidth=0.4,
                height=0.55,
            )
            positive += max(0, amount)
            negative += min(0, amount)
        label = _usd(total) if total is not None else "Withheld"
        if negative < 0 and total is not None:
            ax.plot(
                total,
                i,
                "D",
                color="black",
                mec="white",
                ms=8,
                zorder=4,
                label="Net cost",
            )
            label = f"Net {label}"
        ax.annotate(
            label,
            (positive, i),
            bbox=dict(fc="white", ec="none", pad=1),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
        )
    ax.axvline(0, color=_PALETTE["ink"], lw=0.8)
    ax.set_yticks(range(len(cases)), list(cases))
    ax.invert_yaxis()
    ax.set_xlabel("USD/t LCE")
    ax.margins(x=0.18, y=0.35)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(
            dict(zip(labels, handles)).values(),
            dict.fromkeys(labels),
            loc="outside lower center",
            ncol=min(5, len(set(labels))),
            frameon=False,
            fontsize=9,
        )
    fig.suptitle(title)
    if show:
        plt.show()
    return fig, ax


def _grade_lines(product):
    status = {True: "on-spec", False: "off-spec", None: "unknown"}[product.compliant]
    minimum = product.specification.min_purity
    return [
        f"Product {status}  ·  {product.purity_pct} wt% Li₂CO₃  ·  minimum mass fraction {minimum}",
        *(reporting.format_grade(product, k) for k in product.specification.limits),
    ]


def _point_grade(row, na_limit=100.0):
    result = _snapshot(row)
    data = row if isinstance(row, dict) else {}
    if result:
        return result.product
    if isinstance(data.get("product"), reporting.Product):
        return data["product"]
    if isinstance(data.get("product"), dict):
        data = data["product"]
    spec = data.get("specification")
    if isinstance(spec, dict):
        spec = reporting.GradeSpecification(**spec)
    spec = spec or reporting.GradeSpecification(
        data.get("limits", {"Na": data.get("na_limit", na_limit)}),
        data.get("min_purity"),
        data.get(
            "denominator",
            (
                reporting.CARBONATE
                if "Na (mg/kg carbonate)" in data or "mg_kg_lce" in data
                else reporting.SOLIDS
            ),
        ),
    )
    carbonate = data.get(
        "mg_kg_lce", {k: data.get(f"{k} (mg/kg carbonate)") for k in spec.limits}
    )
    solids = data.get(
        "mg_kg_solids",
        {k: data.get(f"{k} (ppm solids)", data.get(f"{k}_ppm")) for k in spec.limits},
    )
    product = reporting.Product(
        None, None, {}, data.get("purity_pct"), carbonate, solids, spec, False, None
    )
    checks = [product.passes(k) for k in spec.limits]
    if spec.min_purity is not None:
        checks.append(
            None
            if product.purity_pct is None
            else product.purity_pct >= 100 * spec.min_purity
        )
    return replace(
        product,
        compliant=(
            False if False in checks else None if None in checks or not checks else True
        ),
    )


def _readout(product):
    if not product:
        return "Grade unavailable"
    lines = _grade_lines(product)
    return "\n".join(
        [
            (
                lines[0].split("  ·")[0]
                if product.specification.min_purity is None
                else lines[0]
            ),
            *lines[1:],
        ]
    )


def _panels(rows, na_limit=100.0):
    groups = []
    for row in rows:
        product = _point_grade(row, na_limit)
        spec = product.specification if product else None
        for previous, points in groups:
            if spec == previous:
                break
        else:
            points = []
            groups.append((spec, points))
        points.append((row, product))
    return groups


def _label_bleeds(ax, labels):
    """Reserve space around markers and stagger neighboring bleed labels."""
    from matplotlib.transforms import Bbox

    pixels = ax.figure.dpi / 72
    positions = [ax.transData.transform((x, y)) for x, y, _ in labels]
    occupied = [
        Bbox.from_bounds(x - 6 * pixels, y - 6 * pixels, 12 * pixels, 12 * pixels)
        for x, y in positions
    ]
    for (x, y, tag), (px, py) in zip(labels, positions):
        width = (6 * len(tag) + 5) * pixels
        for dx, dy in ((19, 7), (-19, 7), (19, -10), (-19, -10), (0, 24), (0, -24)):
            box = Bbox.from_bounds(
                px + dx * pixels - width / 2, py + (dy - 7) * pixels, width, 14 * pixels
            )
            if not any(box.overlaps(other) for other in occupied):
                break
        occupied.append(box)
        ax.annotate(
            tag,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            va="center",
            ha="center",
            fontsize=9,
            arrowprops=dict(arrowstyle="-", color=_PALETTE["muted"], shrinkB=6),
        )


def plot_purge_tradeoff(rows, na_limit=100.0, *, show=True):
    """Compare finishing bleed points on their governing sodium and grade bases."""
    import matplotlib.pyplot as plt

    groups = _panels(rows, na_limit)
    if not groups:
        return _summary_plot("Purge tradeoff", ["No operating points"], show)
    heights = [
        3.6
        + 0.26
        * len(points)
        * (2 if spec and (len(spec.limits) > 1 or spec.min_purity is not None) else 1)
        for spec, points in groups
    ]
    panel_labels = []
    fig, axes = plt.subplots(
        len(groups),
        1,
        figsize=(12, sum(heights)),
        height_ratios=heights,
        layout="constrained",
        squeeze=False,
    )
    for ax, (spec, points) in zip(axes[:, 0], groups):
        limit = spec.limits.get("Na") if spec else None
        keys = {}
        readouts = []
        labels = []
        if limit is not None:
            keys[f"Na limit: {limit} mg/kg"] = ax.axvline(
                limit, ls="--", color=_PALETTE["muted"], lw=1
            )
        for index, (row, product) in enumerate(points, 1):
            data = row if isinstance(row, dict) else {}
            result = _snapshot(row)
            e = _economics(row)
            cost = data.get("Cost (USD/t)", data.get("total_usd_t"))
            if e:
                cost = e.usd_t if e.usd_t is not None else e.hypothetical_usd_t
            bleed = data.get("Bleed (%)")
            if bleed is None and result:
                value = result.controls.get("bleed_fraction", {}).get("value")
                bleed = None if value is None else 100 * value
            x = product.assays.get("Na") if product else None
            status = product.compliant if product else None
            marker, color = {
                True: ("o", "#126758"),
                False: ("X", "#B44112"),
                None: ("s", "#536477"),
            }[status]
            tag = f"P{index}" if bleed is None else f"{bleed:g}%"
            label = f"{tag} • "
            if cost is None:
                label += "Cost withheld • "
            elif status is False:
                label += "Hypothetical • "
            if data.get("is_optimum") is True or (
                result and result.diagnostics.get("is_optimum") is True
            ):
                marker = "*"
                label += "Optimum • "
            (line,) = ax.plot(
                [x],
                [cost],
                marker=marker,
                ls="none",
                ms=9,
                color=color,
                label=label + _readout(product),
            )
            key = {True: "On-spec", False: "Off-spec", None: "Unknown"}[status]
            keys["Optimum" if marker == "*" else key] = line
            if x is not None and cost is not None:
                labels.append((x, cost, tag))
            assay = reporting.format_grade(product) if product else "Grade unavailable"
            description = f"{label}Product {key.lower()}  •  {assay}"
            if product and spec:
                more = [
                    reporting.format_grade(product, k) for k in spec.limits if k != "Na"
                ]
                if spec.min_purity is not None:
                    more.append(
                        f"{product.purity_pct} wt% Li₂CO₃ (minimum mass fraction {spec.min_purity})"
                    )
                if more:
                    description += "\n      " + "  •  ".join(more)
            readouts.append(description)
        ax.legend(
            keys.values(),
            keys,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncol=len(keys),
            frameon=False,
            fontsize=9,
        )
        ax.annotate(
            "\n".join(readouts),
            (0, 0),
            xycoords="axes fraction",
            xytext=(0, -39),
            textcoords="offset points",
            va="top",
            fontsize=9,
            linespacing=1.5,
        )
        ax.margins(x=0.1, y=0.22)
        panel_labels.append((ax, labels))
        ax.set_xlabel(f"Na (mg/kg {spec.denominator})" if spec else "Na unavailable")
        ax.set_ylabel("Cost (USD/t LCE)")
        ax.ticklabel_format(useOffset=False)
        if limit is not None and ax.get_xlim()[1] - ax.get_xlim()[0] < 1e-8:
            ax.set_xlim(limit - 0.01, limit + 0.01)
        ax.grid(color=_PALETTE["rule"])
    fig.draw_without_rendering()
    for ax, labels in panel_labels:
        _label_bleeds(ax, labels)
    if show:
        plt.show()
    return fig, axes[0, 0]


def _scenario_series(data, key):
    result = _snapshot(data)
    if result:
        return _scenario_series(dict(result.recipe) | dict(result.diagnostics), key)
    if isinstance(data, reporting.Economics):
        return None
    if isinstance(data, dict):
        return data.get(
            key,
            data.get(
                {"drivers": "sensitivity_drivers", "levers": "engineering_levers"}[key]
            ),
        )
    return data


def plot_cost_sensitivity(
    drivers=None,
    *,
    scenario=None,
    title=None,
    show=True,
):
    """Plot a clean single-panel horizontal tornado of delivered-cost swings."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    replay = drivers is None and scenario is None
    rows = list(
        MARS_HILL_SENSITIVITY_DRIVERS
        if replay
        else _scenario_series(drivers if drivers is not None else scenario, "drivers")
        or ()
    )
    if not rows:
        return _summary_plot("Cost sensitivity", ["Scenario drivers unavailable"], show)
    if title is None:
        title = (
            "Mars Hill sensitivity (baseline $16,053/t)"
            if replay
            else "Scenario cost sensitivity"
        )

    n = len(rows)
    y = np.arange(n)[::-1]
    min_x = min(min(r["low"] for r in rows), 0.0)
    max_x = max(max(r["high"] for r in rows), 0.0)
    span = max_x - min_x or 1.0
    xmin = min_x - 0.24 * span
    xmax = max_x + 0.24 * span

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(8.8, max(3.6, 1.35 + 0.48 * n)))
        ax.axvline(0.0, color=_PALETTE["ink"], lw=1.0, zorder=2)

        for yi, r in zip(y, rows):
            lo, hi = float(r["low"]), float(r["high"])
            on_spec = r.get("on_spec")
            if on_spec is None:
                on_spec = _point_grade(r).compliant
            fc = (
                _PALETTE["capex"]
                if on_spec
                else "#E8EEF5" if on_spec is False else "#9BAFC0"
            )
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
            if lo == -hi and abs(lo) < 50:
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

        if replay:
            ax.xaxis.set_major_locator(MultipleLocator(2000))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.set_xlabel("Change in finished LCE cost (USD/t LCE)")
        ax.grid(axis="x", color=_PALETTE["rule"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)

        handles = [
            Patch(fc=_PALETTE["capex"], label="Meets specification"),
            Patch(
                fc="#E8EEF5",
                ec=_PALETTE["muted"],
                lw=1.1,
                label="Off-spec or beyond model bounds",
            ),
        ]
        if any(
            r.get("on_spec") is None and _point_grade(r).compliant is None for r in rows
        ):
            handles.append(Patch(fc="#9BAFC0", label="Grade unavailable"))
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=2,
            frameon=False,
            fontsize=8.2,
            labelcolor=_PALETTE["ink_secondary"],
        )
        if title:
            fig.suptitle(title, x=0.02, ha="left", fontsize=11.2, color=_PALETTE["ink"])
        fig.tight_layout()
        fig.subplots_adjust(top=0.86, bottom=0.24 if n < 4 else 0.20)
        if show:
            plt.show()
        return fig, ax


_CONTROL_LABELS = {
    "O_A": "Organic-to-aqueous ratio (O/A)",
    "B": "BuPhen molarity (B)",
    "S": "Extractant supply ratio (S)",
    "strip_aqueous_to_organic": "Strip aqueous-to-organic ratio",
    "cold_C": "Bicarbonation temperature",
    "cold_total_bar": "Bicarbonation pressure",
    "hot_C": "Decarbonation temperature",
    "hot_excess_bar": "Decarbonation CO₂ excess pressure",
    "bleed_fraction": "Finishing bleed fraction",
    "sensible_recovery": "Economizer heat recovery",
}


def _control_data(row):
    result = _snapshot(row)
    data = row if isinstance(row, dict) else {}
    controls = result.controls if result else data.get("controls", {})
    name = data.get("control")
    if name is None and result and "/control/" in result.scenario_id:
        name = result.scenario_id.rsplit("/", 1)[-1]
    if name is None and len(controls) == 1:
        name = next(iter(controls))
    meta = controls.get(name, {})
    return (
        result,
        data,
        name,
        meta,
        data.get("savings_usd_t", meta.get("savings_usd_t")),
    )


def plot_control_sensitivity(rows, *, simultaneous_usd_t=None, title=None, show=True):
    """Rank individual control savings, retaining the solved grade for each point."""
    import matplotlib.pyplot as plt

    rows = list(rows)
    groups = _panels(rows)
    if not groups:
        return _summary_plot("Control sensitivity", ["No operating points"], show)
    legacy = all(
        isinstance(row, dict)
        and not _snapshot(row)
        and "Na_ppm" in row
        and not {
            "limits",
            "product",
            "specification",
            "na_limit",
            "controls",
        }.intersection(row)
        for row in rows
    )
    heights = [
        1.6 + sum(0.21 * (2 + _readout(p).count("\n")) for _, p in points)
        for _, points in groups
    ]
    fig, axes = plt.subplots(
        len(groups),
        1,
        figsize=(13, sum(heights)),
        height_ratios=heights,
        squeeze=False,
        layout="constrained",
    )
    for ax, (_, points) in zip(axes[:, 0], groups):
        points.sort(key=lambda pair: _control_data(pair[0])[-1] or 0)
        categories = {}
        labels = []
        for i, (row, product) in enumerate(points):
            result, data, name, meta, saving = _control_data(row)
            label = (
                meta.get("label")
                or _CONTROL_LABELS.get(name, name)
                or "Control unavailable"
            )
            value = data.get("optimum", meta.get("value"))
            baseline = data.get("base")
            if baseline is None and result:
                baseline = result.recipe.get("operating_basis", {}).get(name)
            if value is not None:
                setting = f"{value:g}"
                if baseline is not None:
                    setting = f"{baseline:g} → {setting}"
                if meta.get("units"):
                    setting += f" {meta['units']}"
                if value in (
                    meta.get("lower", data.get("lower")),
                    meta.get("upper", data.get("upper")),
                ):
                    setting += "  (at bound)"
                elif legacy and name == "bleed_fraction" and product.compliant:
                    # Tutorial shorthand for the purpose of the bleed control.
                    setting += "  (Na limit)"
                ax.annotate(
                    setting,
                    (0, i),
                    xycoords=ax.get_yaxis_transform(),
                    xytext=(-8, -9),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=8,
                    color=_PALETTE["ink_secondary"],
                )
            labels.append(label)
            if saving is not None:
                status = product.compliant if product else None
                category, color, hatch = {
                    True: ("On-spec", "#126758", None),
                    False: ("Off-spec", "#B44112", "///"),
                    None: ("Unknown", "#536477", "xx"),
                }[status]
                categories[category] = ax.barh(
                    i,
                    saving,
                    color=color,
                    hatch=hatch,
                    edgecolor="white",
                    linewidth=0,
                    height=0.45,
                )
                ax.annotate(
                    f"{'−' if saving>=0 else '+'}{_usd(abs(saving))}/t",
                    (saving, i),
                    xytext=(5 if saving >= 0 else -5, 0),
                    ha="left" if saving >= 0 else "right",
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    bbox=dict(fc="white", ec="none", pad=1),
                )
            ax.text(
                1.02,
                i,
                ("Savings unavailable • " if saving is None else "")
                + _readout(product),
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8,
            )
        ax.set_yticks(range(len(labels)), labels, va="bottom", fontsize=9)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.set_xlabel("One-control saving (USD/t LCE)")
        ax.margins(x=0.25)
        if categories:
            ax.legend(
                categories.values(),
                categories,
                loc="lower center",
                bbox_to_anchor=(0.5, 1),
                ncol=3,
                frameon=False,
                fontsize=9,
            )
        if simultaneous_usd_t is not None:
            bases = {
                r.get("base_usd_t") if isinstance(r, dict) else None for r, _ in points
            }
            if len(bases) == 1 and None not in bases and len(groups) == 1:
                together = bases.pop() - simultaneous_usd_t
                caption = "All ten together" if legacy else "All controls together"
                line = ax.axvline(
                    together,
                    color=_PALETTE["accent"],
                    ls="--",
                    label=f"{caption}: −{_usd(together)}/t ({_usd(simultaneous_usd_t)}/t)",
                )
                fig.legend(
                    handles=[line],
                    loc="outside lower center",
                    frameon=False,
                    fontsize=9,
                )
    if title:
        fig.suptitle(title)
    if show:
        plt.show()
    return fig, axes[0, 0]


def plot_cost_waterfall(
    steps=None,
    *,
    benchmarks=None,
    scenario=None,
    title=None,
    subtitle=None,
    show=True,
):
    """Plot a calm horizontal cost-reduction waterfall against LCE market benchmarks."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    replay = steps is None and scenario is None
    items = list(
        MARS_HILL_ENGINEERING_LEVERS
        if replay
        else _scenario_series(steps if steps is not None else scenario, "levers") or ()
    )
    if not items:
        return _summary_plot("Cost waterfall", ["Scenario levers unavailable"], show)
    if replay:
        title = title or "Mars Hill engineering levers toward the $9,000/t benchmark"
        subtitle = (
            subtitle
            or "Gross savings before added capital for outlet polishing and salting-out equipment"
        )
    elif title is None:
        title = "Scenario cost waterfall"
    benchmarks = LCE_BENCHMARKS if replay and benchmarks is None else benchmarks or {}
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

    xmax = max(
        max(b[0] + b[1] for b in bars) * 1.23,
        max(benchmarks.values(), default=0) * 1.06,
    )
    color_map = {
        "total": _PALETTE["capex"],
        "delta": _PALETTE["other_vom"],
        "subtotal": "#4D82B8",
        "target": "#167A6E",
    }

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(8.8, max(4, 1.55 + 0.50 * n)))
        if benchmarks:
            _draw_benchmarks(ax, benchmarks)

        prev_end = None
        for idx, (yi, item, (left, width, end, kind, val)) in enumerate(
            zip(y, items, bars)
        ):
            increase = kind == "delta" and val > 0
            fc = "#B44112" if increase else color_map.get(kind, _PALETTE["capex"])
            ax.barh(
                yi,
                width,
                left=left,
                height=0.56,
                color=fc,
                hatch="///" if increase else None,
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
                    color=fc,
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

        if replay:
            ax.xaxis.set_major_locator(MultipleLocator(5000))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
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
        if not benchmarks:
            handles.pop()
        if any(kind == "delta" and val > 0 for _, _, _, kind, val in bars):
            handles.append(
                Patch(fc="#B44112", ec="white", hatch="///", label="Cost increase")
            )
        fig.legend(
            handles=handles,
            loc="lower center",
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
        fig.subplots_adjust(
            right=0.87, top=0.79 if title or benchmarks else 0.91, bottom=0.22
        )
        if show:
            plt.show()
        return fig, ax


def plot_purchase_sensitivity(
    purchase_id,
    summary_or_result,
    *,
    quote=None,
    benchmarks=None,
    price_range=(0.0, 1000.0),
    title=None,
    reprice=None,
    show=True,
):
    """Show linked exposure. Numeric benchmarks must share the gate and dollar basis."""
    import matplotlib.pyplot as plt
    import numpy as np

    e = _economics(summary_or_result)
    title = title or f"Delivered cost vs. {purchase_id} price"
    if not e:
        return _summary_plot(title, ["Purchase exposure unavailable"], show)
    lo, hi = price_range
    if not 0 <= lo < hi or not np.isfinite(hi):
        raise ValueError("Expected a finite positive-width price range")
    curves = []
    for name, benchmark in (benchmarks or {"": None}).items():
        if isinstance(benchmark, reporting.SiteRouteResult):
            source = _snapshot(summary_or_result)
            if not source:
                raise ValueError("Benchmark comparison requires a scenario snapshot")
            reporting.validate_comparison([source, benchmark])
            benchmark = benchmark.economics.usd_t
        response = reporting.purchase_sensitivity(
            e, purchase_id, benchmark, price_range, reprice=reprice
        )
        if response.status == "unavailable":
            return _summary_plot(title, ["Purchase exposure unavailable"], show)
        curves.append((name, benchmark, response))
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    prices = np.linspace(lo, hi, 201)
    cost = reprice or response.cost_at
    ax.plot(
        prices,
        [cost(p) for p in prices],
        color=_PALETTE["capex"],
        label="Nonlinear repricing" if reprice else f"Exposure {response.kg_t:g} kg/t",
    )
    active = response.price_usd_kg if quote is None else quote
    if lo <= active <= hi:
        ax.scatter(
            active,
            cost(active),
            color="#12594C",
            label=f"Quote {active:g} USD/kg • {_usd(cost(active))}/t",
            zorder=4,
        )
    styles = (("#765492", "--"), ("#58636D", "-."), ("#99702C", ":"))
    marked = False
    for index, (name, benchmark, response) in enumerate(curves):
        if benchmark is None:
            continue
        crossing = response.break_even_usd_kg
        text = response.status
        if crossing is not None:
            text = f"break-even {crossing:,.4g} USD/kg"
            ax.scatter(
                crossing,
                benchmark,
                color="#B44112",
                marker="D",
                zorder=4,
                label=None if marked else "Break-even (p*)",
            )
            marked = True
            ax.annotate(
                "p*",
                (crossing, benchmark),
                bbox=dict(fc="white", ec="none", pad=0.6),
                xytext=(-7, 6) if crossing > lo + 0.05 * (hi - lo) else (7, -14),
                ha="right" if crossing > lo + 0.05 * (hi - lo) else "left",
                textcoords="offset points",
                fontsize=9,
            )
        color, style = styles[index % len(styles)]
        ax.axhline(
            benchmark,
            color=color,
            ls=style,
            lw=1,
            label=f"{name} • {_usd(benchmark)}/t\n{text}",
        )
    ax.set(
        xlim=price_range,
        xlabel=f"{purchase_id} price (USD/kg)",
        ylabel="Delivered cost (USD/t LCE)",
        title=title,
    )
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=9)
    if show:
        plt.show()
    return fig, ax


def plot_buphen_sensitivity(
    cost_summary,
    *,
    quote=None,
    benchmarks=None,
    price_range=(0.0, 1000.0),
    title=None,
    show=True,
):
    """Adapt legacy tutorial prices and effective kg/t to the purchase ledger."""
    source = cost_summary
    if (
        isinstance(source, dict)
        and "economics" not in source
        and source.get("total_usd_t") is not None
    ):
        account = reporting.Account(
            "chemical",
            None,
            source.get("buphen_kg_per_t"),
            "kg/t",
            source.get("buphen_price_usd_kg"),
            "USD/kg",
            "BuPhen",
            1,
        )
        source = reporting.Economics(
            {"operating_hours": 1, "crf": 1},
            "tutorial",
            "finished dry Li2CO3",
            {"BuPhen": account},
            None,
            None,
            1,
            1,
            source["total_usd_t"],
            None,
            None,
        )
    if quote is not None:
        price_range = (price_range[0], max(price_range[1], quote * 1.1))
    return plot_purchase_sensitivity(
        "BuPhen",
        source,
        quote=quote,
        benchmarks=LCE_BENCHMARKS if benchmarks is None else benchmarks,
        price_range=price_range,
        title=title,
        show=show,
    )


def plot_site_map(rows=None, *, show=True):
    """Keep admission, solve outcome and cost release visible for every assay."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from prommis.produced_water.process import site_map

    table = site_map.site_route_table(
        site_map.build_site_map() if rows is None else rows
    )
    if not table:
        return _summary_plot("Site map", ["No site records"], show)
    sites = sorted(table, key=site_map._site_order)
    routes = [
        k for k in site_map.ROUTE_IDS if any(k in site for site in table.values())
    ]
    routes += sorted({k for site in table.values() for k in site} - set(routes))
    colors = {
        "inside_domain": "#D4EEE5",
        "exploratory": "#FCE5BA",
        "outside_domain": "#F5DCD6",
        "data_limited": "#E7EBF1",
    }
    fig, ax = plt.subplots(
        figsize=(2 + 2.5 * len(routes), 1 + 1.15 * len(sites)), layout="constrained"
    )
    for i, site in enumerate(sites):
        for j, route in enumerate(routes):
            row = table[site].get(route)
            if row is None:
                ax.text(j, i, "No record", ha="center", va="center")
                continue
            cost = "Cost withheld"
            if (
                row.solve_state == "solved"
                and row.cost_release == "available"
                and not row.economics.withheld_reason
            ):
                cost = f"{row.economics.usd_t:,.0f} USD/t"
            ax.add_patch(
                Rectangle(
                    (j - 0.49, i - 0.48),
                    0.98,
                    0.96,
                    fc=colors.get(row.disposition, "#F3F4F5"),
                )
            )
            ax.text(
                j,
                i,
                f"{row.disposition}\n{row.execution_reason or row.solve_state}\n{cost}",
                ha="center",
                va="center",
                linespacing=1.45,
                fontsize=9,
                color=_PALETTE["ink"],
            )
    ax.set_xticks(range(len(routes)), routes)
    ax.set_yticks(
        range(len(sites)), [next(iter(table[k].values())).site_name for k in sites]
    )
    ax.set(xlim=(-0.5, len(routes) - 0.5), ylim=(len(sites) - 0.5, -0.5))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    ax.set_frame_on(False)
    if show:
        plt.show()
    return fig, ax


def plot_comparative_costs(rows, *, separate=False, show=True):
    """Refuse unlike comparisons or explicitly split them into independent axes."""
    import matplotlib.pyplot as plt
    from prommis.produced_water.process.site_map import comparative_costs

    groups = []
    for row in rows:
        reporting.validate_comparison([row])
        for group in groups:
            try:
                reporting.validate_comparison([group[0], row])
            except ValueError:
                if not separate:
                    raise
            else:
                group.append(row)
                break
        else:
            groups.append([row])
    if not groups:
        return _summary_plot("Cost comparison", ["No comparable sites"], show)
    fig, axes = plt.subplots(
        len(groups),
        1,
        figsize=(10, 2 * len(groups) + 0.5 * sum(map(len, groups))),
        layout="constrained",
        squeeze=False,
    )
    for ax, group in zip(axes[:, 0], groups):
        e = group[0].economics
        basis = e.basis
        spec = group[0].product.specification
        limits = ", ".join(f"{k} {v}" for k, v in spec.limits.items())
        ax.set_title(
            f"{basis['capacity_m3_h']} m³/h • {basis['operating_hours']} h/y • capacity factor {basis['capacity_factor']} • {basis['operating_life']} y • discount {basis['discount_rate']} • CRF {basis['crf']}\nMinimum purity {spec.min_purity} • {limits} mg/kg {spec.denominator}",
            fontsize=8,
        )
        for i, (_, disposition, cost) in enumerate(comparative_costs(group)):
            bar = ax.barh(
                i,
                cost,
                color="#B96A16" if disposition == "exploratory" else "#21639C",
                height=0.55,
            )
            ax.bar_label(bar, labels=[_usd(cost)], padding=5, fontsize=9)
        ax.margins(x=0.18)
        ax.set_yticks(
            range(len(group)),
            [f"{r.site_name} • {r.route_id} ({r.disposition})" for r in group],
        )
        ax.invert_yaxis()
        ax.set_xlabel(
            f"{e.product_definition} • {e.gate} • {e.basis['reporting_year']} USD/t"
        )
    if show:
        plt.show()
    return fig, axes[0, 0]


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
