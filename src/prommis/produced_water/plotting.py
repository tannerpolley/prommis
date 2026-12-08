#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Visualization helpers for the produced-water lithium extraction flowsheet and tutorial."""

from dataclasses import dataclass, replace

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

    ``kind`` is ``"eos"`` or ``"alg"`` for process units drawn as cards (ePC-SAFT backed or
    algebraic) and ``"mixer"``, ``"separator"`` or ``"translator"`` for junction glyphs. ``y``
    is the height of the flow line through the unit; ``caption`` places a junction label on
    the north, south, southwest or east side of its glyph. ``new_unit`` stars the cards whose
    unit model was built for this flowsheet in ``prommis.produced_water.unit_models``.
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


_Y_ORG, _Y_SX, _Y_CARB, _Y_FIN = 10.9, 9.2, 6.6, 2.8
_CARD_HW, _CARD_TOP, _CARD_BOTTOM = 0.93, 0.35, 0.75
_GLYPH_R = 0.15

# Every process unit model on ``m.fs`` (see ``test_pfd_unit_and_arc_parity``).
PFD_UNIT_REGISTRY = {
    "fs.feed_mixer": PfdUnit(
        "Feed Mixer", "Mixer", "IDAES", "extract", 1.85, _Y_SX, "mixer", caption="n"
    ),
    "fs.extraction": PfdUnit(
        "Extraction Cascade",
        "SolventExtraction",
        "PrOMMiS",
        "extract",
        3.6,
        _Y_SX,
        "eos",
        "mixer_settler",
    ),
    "fs.strip.unit": PfdUnit(
        "Acid Stripper",
        "SolventExtraction",
        "PrOMMiS",
        "strip",
        8.6,
        _Y_SX,
        "alg",
        "mixer_settler",
    ),
    "fs.organic_recycle.splitter": PfdUnit(
        "Entrainment Splitter",
        "Separator",
        "IDAES",
        "strip",
        7.4,
        _Y_ORG,
        "separator",
        caption="n",
    ),
    "fs.organic_recycle.makeup_mixer": PfdUnit(
        "Make-up Mixer", "Mixer", "IDAES", "strip", 6.5, _Y_ORG, "mixer", caption="s"
    ),
    "fs.organic_recycle.regeneration": PfdUnit(
        "NaOH Regenerator",
        "SolventExtraction",
        "PrOMMiS",
        "strip",
        5.0,
        _Y_ORG,
        "alg",
        "mixer_settler",
    ),
    "fs.organic_recycle.translator": PfdUnit(
        "Organic Translator",
        "Translator",
        "IDAES",
        "strip",
        3.0,
        _Y_ORG,
        "translator",
        caption="n",
    ),
    "fs.cleanup.mixer": PfdUnit(
        "Reagent Mixer", "Mixer", "IDAES", "clean", 12.85, _Y_CARB, "mixer", caption="n"
    ),
    "fs.cleanup.precipitator": PfdUnit(
        "Softener",
        "Precipitator",
        "PrOMMiS",
        "clean",
        11.3,
        _Y_CARB,
        "alg",
        "clarifier",
    ),
    "fs.cleanup.wash": PfdUnit(
        "Wash Mixer", "Mixer", "IDAES", "clean", 9.7, _Y_CARB, "mixer", caption="s"
    ),
    "fs.cleanup.filter": PfdUnit(
        "Cake Filter",
        "Separator",
        "IDAES",
        "clean",
        8.9,
        _Y_CARB,
        "separator",
        caption="n",
    ),
    "fs.cleanup.translator": PfdUnit(
        "Liquor Translator",
        "Translator",
        "IDAES",
        "clean",
        8.1,
        _Y_CARB,
        "translator",
        caption="s",
    ),
    "fs.concentration": PfdUnit(
        "MVR Evaporator",
        "Separator",
        "IDAES",
        "evaporate",
        6.5,
        _Y_CARB,
        "alg",
        "evaporator",
    ),
    "fs.carbonation.mixer": PfdUnit(
        "Soda Mixer",
        "Mixer",
        "IDAES",
        "carbonate",
        4.88,
        _Y_CARB,
        "mixer",
        caption="sw",
    ),
    "fs.carbonation.reactor": PfdUnit(
        "Carbonator",
        "Precipitator",
        "PrOMMiS",
        "carbonate",
        3.1,
        _Y_CARB,
        "eos",
        "crystallizer",
    ),
    "fs.carbonation.splitter": PfdUnit(
        "Recycle Splitter",
        "Separator",
        "IDAES",
        "carbonate",
        1.55,
        _Y_CARB,
        "separator",
    ),
    "fs.mother_liquor_return.splitter": PfdUnit(
        "Return Splitter",
        "Separator",
        "IDAES",
        "carbonate",
        0.75,
        7.65,
        "separator",
        caption="e",
    ),
    "fs.mother_liquor_return.conditioner": PfdUnit(
        "HCl Conditioner",
        "Translator",
        "IDAES",
        "carbonate",
        0.75,
        8.35,
        "translator",
        caption="e",
    ),
    "fs.hot_wash": PfdUnit(
        "Cake Washer",
        "CakeWasher",
        "PrOMMiS",
        "wash",
        1.6,
        _Y_FIN,
        "alg",
        "filter",
        new_unit=True,
    ),
    "fs.bicarbonation": PfdUnit(
        "Bicarbonator",
        "ReactiveElectrolyteFlash",
        "PrOMMiS",
        "cold_bicarb",
        4.0,
        _Y_FIN,
        "eos",
        "bicarb",
        new_unit=True,
    ),
    "fs.ix_polishing": PfdUnit(
        "IX Polisher",
        "IonExchangePolisher",
        "PrOMMiS",
        "ix_resin",
        6.4,
        _Y_FIN,
        "alg",
        "column",
        new_unit=True,
    ),
    "fs.economizer": PfdUnit(
        "Economizer",
        "SensibleEconomizer",
        "PrOMMiS",
        "economizer",
        8.8,
        _Y_FIN,
        "alg",
        "exchanger",
        new_unit=True,
    ),
    "fs.decarbonation": PfdUnit(
        "Decarbonator",
        "ReactiveElectrolyteFlash",
        "PrOMMiS",
        "hot_recryst",
        11.2,
        _Y_FIN,
        "eos",
        "crystallizer",
        new_unit=True,
    ),
    "fs.product_handling": PfdUnit(
        "Dryer & Mill",
        "CarbonateProductDryer",
        "PrOMMiS",
        "dry_mill",
        13.6,
        _Y_FIN,
        "alg",
        "dryer",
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


def _edge(path, side, offset=0.0):
    """Return the point where a stream meets unit ``path`` on side n, s, e or w."""
    u = PFD_UNIT_REGISTRY[path]
    card = u.kind in ("eos", "alg")
    if side in ("e", "w"):
        half = _CARD_HW if card else _GLYPH_R
        return (u.x + half if side == "e" else u.x - half, u.y + offset)
    if side == "n":
        return (u.x + offset, u.y + (_CARD_TOP if card else _GLYPH_R))
    return (u.x + offset, u.y - (_CARD_BOTTOM if card else _GLYPH_R))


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

    sx, carb = _Y_SX, _Y_CARB
    streams = [
        # Solvent extraction and the closed organic loop
        S(
            "raw_brine",
            None,
            "fs.feed_mixer",
            "feed",
            ((0.15, sx), e("fs.feed_mixer", "w")),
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
            (e("fs.extraction", "s"), (3.6, 7.8)),
            False,
            "Raffinate",
            (3.72, 7.86),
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
            (6.1, sx + 0.2),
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
                e("fs.strip.unit", "n"),
                (8.6, _Y_ORG),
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
            (e("fs.organic_recycle.translator", "s"), (3.0, sx + _CARD_TOP)),
        ),
        S(
            "entrained_loss",
            "fs.organic_recycle.splitter",
            None,
            "utility",
            (e("fs.organic_recycle.splitter", "s"), (7.4, 10.38)),
            False,
            "Entrained loss",
            (7.5, 10.44),
            ports=("fs.organic_recycle.splitter.entrained_loss",),
        ),
        S(
            "makeup_organic",
            None,
            "fs.organic_recycle.makeup_mixer",
            "utility",
            ((6.5, 11.5), e("fs.organic_recycle.makeup_mixer", "n")),
            False,
            "Make-up organic",
            (6.5, 11.6),
            ports=("fs.organic_recycle.makeup_mixer.makeup",),
        ),
        S(
            "naoh",
            None,
            "fs.organic_recycle.regeneration",
            "utility",
            ((5.0, 11.68), e("fs.organic_recycle.regeneration", "n")),
            False,
            "NaOH",
            (5.0, 11.78),
            ports=("fs.organic_recycle.regeneration.aqueous_inlet",),
        ),
        S(
            "strip_liquor",
            "fs.strip.unit",
            "fs.cleanup.mixer",
            "main",
            (
                e("fs.strip.unit", "e"),
                (13.6, sx),
                (13.6, carb),
                e("fs.cleanup.mixer", "e"),
            ),
            False,
            "Strip liquor",
            (12.35, sx + 0.2),
            ports=(
                "fs.strip.unit.aqueous_outlet",
                "fs.cleanup.mixer.strip_liquor",
            ),
        ),
        # Cleanup, MVR concentration and primary carbonation (drawn right to left)
        S(
            "reagents",
            None,
            "fs.cleanup.mixer",
            "utility",
            ((12.85, 6.0), e("fs.cleanup.mixer", "s")),
            False,
            "NaOH + Na₂CO₃",
            (12.85, 5.9),
            ports=("fs.cleanup.mixer.reagents",),
        ),
        S(
            "fs.cleanup.feed",
            "fs.cleanup.mixer",
            "fs.cleanup.precipitator",
            "main",
            back("fs.cleanup.mixer", "fs.cleanup.precipitator"),
        ),
        S(
            "sludge",
            "fs.cleanup.precipitator",
            None,
            "utility",
            (e("fs.cleanup.precipitator", "s"), (11.3, 5.42)),
            False,
            "Sludge",
            (11.4, 5.47),
            ports=("fs.cleanup.precipitator.precipitate_outlet",),
        ),
        S(
            "fs.cleanup.slurry_liquor",
            "fs.cleanup.precipitator",
            "fs.cleanup.wash",
            "main",
            back("fs.cleanup.precipitator", "fs.cleanup.wash"),
        ),
        S(
            "wash_water",
            None,
            "fs.cleanup.wash",
            "utility",
            ((9.7, 7.3), e("fs.cleanup.wash", "n")),
            False,
            "Wash water",
            (9.7, 7.4),
            ports=("fs.cleanup.wash.wash_water",),
        ),
        S(
            "fs.cleanup.washed_slurry",
            "fs.cleanup.wash",
            "fs.cleanup.filter",
            "main",
            back("fs.cleanup.wash", "fs.cleanup.filter"),
        ),
        S(
            "filter_cake",
            "fs.cleanup.filter",
            None,
            "utility",
            (e("fs.cleanup.filter", "s"), (8.9, 6.05)),
            False,
            "Cake",
            (8.9, 5.95),
            ports=("fs.cleanup.filter.cake",),
        ),
        S(
            "fs.cleanup.filtrate",
            "fs.cleanup.filter",
            "fs.cleanup.translator",
            "main",
            back("fs.cleanup.filter", "fs.cleanup.translator"),
        ),
        S(
            "fs.cleanup.concentrator_feed",
            "fs.cleanup.translator",
            "fs.concentration",
            "main",
            back("fs.cleanup.translator", "fs.concentration"),
        ),
        S(
            "vapor",
            "fs.concentration",
            None,
            "utility",
            (e("fs.concentration", "n"), (6.5, 7.42)),
            False,
            "Vapor",
            (6.5, 7.52),
            ports=("fs.concentration.vapor",),
        ),
        S(
            "fs.carbonation.concentrate_feed",
            "fs.concentration",
            "fs.carbonation.mixer",
            "main",
            back("fs.concentration", "fs.carbonation.mixer"),
        ),
        S(
            "fs.carbonation.feed",
            "fs.carbonation.mixer",
            "fs.carbonation.reactor",
            "main",
            back("fs.carbonation.mixer", "fs.carbonation.reactor"),
        ),
        S(
            "fs.carbonation.mother_liquor",
            "fs.carbonation.reactor",
            "fs.carbonation.splitter",
            "main",
            back("fs.carbonation.reactor", "fs.carbonation.splitter"),
        ),
        S(
            "fs.carbonation.recycle",
            "fs.carbonation.splitter",
            "fs.carbonation.mixer",
            "main",
            (
                e("fs.carbonation.splitter", "n"),
                (1.55, 7.25),
                (4.88, 7.25),
                e("fs.carbonation.mixer", "n"),
            ),
            True,
            "Mother-liquor recycle",
            (3.15, 7.25),
        ),
        S(
            "fs.mother_liquor_return.purge",
            "fs.carbonation.splitter",
            "fs.mother_liquor_return.splitter",
            "main",
            (
                e("fs.carbonation.splitter", "w"),
                (0.75, carb),
                e("fs.mother_liquor_return.splitter", "s"),
            ),
        ),
        S(
            "return_waste",
            "fs.mother_liquor_return.splitter",
            None,
            "utility",
            (e("fs.mother_liquor_return.splitter", "w"), (0.22, 7.65)),
            False,
            "Waste",
            (0.36, 7.8),
            ports=("fs.mother_liquor_return.splitter.waste",),
        ),
        S(
            "fs.mother_liquor_return.returned_liquor",
            "fs.mother_liquor_return.splitter",
            "fs.mother_liquor_return.conditioner",
            "main",
            (
                e("fs.mother_liquor_return.splitter", "n"),
                e("fs.mother_liquor_return.conditioner", "s"),
            ),
        ),
        S(
            "fs.mother_liquor_return.conditioned_liquor",
            "fs.mother_liquor_return.conditioner",
            "fs.feed_mixer",
            "main",
            (
                e("fs.mother_liquor_return.conditioner", "n"),
                (0.75, 8.75),
                (1.85, 8.75),
                e("fs.feed_mixer", "s"),
            ),
        ),
        S(
            "fs.crude_feed",
            "fs.carbonation.reactor",
            "fs.hot_wash",
            "main",
            (
                e("fs.carbonation.reactor", "s"),
                (3.1, 4.6),
                (1.6, 4.6),
                e("fs.hot_wash", "n"),
            ),
            True,
            "Crude Li₂CO₃",
            (3.34, 5.25),
            ports=("fs.carbonation.reactor.precipitate_outlet",),
        ),
        # Modular finishing package
        S(
            "fs.washed_cake",
            "fs.hot_wash",
            "fs.bicarbonation",
            "main",
            run("fs.hot_wash", "fs.bicarbonation"),
        ),
        S(
            "fs.cold_filtrate",
            "fs.bicarbonation",
            "fs.ix_polishing",
            "main",
            run("fs.bicarbonation", "fs.ix_polishing"),
        ),
        S(
            "fs.polished_liquor",
            "fs.ix_polishing",
            "fs.economizer",
            "main",
            run("fs.ix_polishing", "fs.economizer"),
        ),
        S(
            "fs.preheated_liquor",
            "fs.economizer",
            "fs.decarbonation",
            "main",
            run("fs.economizer", "fs.decarbonation"),
        ),
        S(
            "fs.crystal_cake",
            "fs.decarbonation",
            "fs.product_handling",
            "main",
            run("fs.decarbonation", "fs.product_handling"),
        ),
        S(
            "fs.mother_liquor",
            "fs.decarbonation",
            "fs.economizer",
            "liquor",
            (
                e("fs.decarbonation", "n", -0.35),
                (10.85, 3.55),
                (9.05, 3.55),
                e("fs.economizer", "n", 0.25),
            ),
            True,
            "Hot mother liquor",
            (9.95, 3.55),
        ),
        S(
            "fs.cooled_mother",
            "fs.economizer",
            "fs.bicarbonation",
            "liquor",
            (
                e("fs.economizer", "n", -0.25),
                (8.55, 3.55),
                (4.25, 3.55),
                e("fs.bicarbonation", "n", 0.25),
            ),
            True,
            "Cooled mother liquor",
            (6.4, 3.55),
        ),
        S(
            "fs.co2_recycle",
            "fs.decarbonation",
            "fs.bicarbonation",
            "co2",
            (
                e("fs.decarbonation", "n"),
                (11.2, 3.95),
                (3.75, 3.95),
                e("fs.bicarbonation", "n", -0.25),
            ),
            True,
            "CO₂ recycle",
            (7.6, 3.95),
        ),
        S(
            "fs.hardness_slip",
            "fs.ix_polishing",
            "fs.product_handling",
            "slip",
            (
                e("fs.ix_polishing", "s"),
                (6.4, 1.72),
                (13.6, 1.72),
                e("fs.product_handling", "s"),
            ),
            True,
            "Hardness slip",
            (10.0, 1.72),
        ),
        S(
            "product",
            "fs.product_handling",
            None,
            "feed",
            (e("fs.product_handling", "e"), (15.85, _Y_FIN)),
            False,
        ),
        # Acid, alkali and utility streams that cross the plant boundary
        S(
            "strip_acid",
            None,
            "fs.strip.unit",
            "utility",
            ((8.6, 7.95), e("fs.strip.unit", "s")),
            False,
            "HCl strip acid",
            (8.6, 7.83),
            ports=("fs.strip.unit.aqueous_inlet",),
        ),
        S(
            "reaction_water",
            "fs.organic_recycle.regeneration",
            None,
            "utility",
            (e("fs.organic_recycle.regeneration", "s"), (5.0, 9.78)),
            False,
            "Reaction water",
            (5.0, 9.66),
            ports=("fs.organic_recycle.regeneration.aqueous_outlet",),
        ),
        S(
            "soda_ash",
            None,
            "fs.carbonation.mixer",
            "utility",
            ((4.88, 5.6), e("fs.carbonation.mixer", "s")),
            False,
            "Soda ash",
            (4.88, 5.48),
            ports=("fs.carbonation.mixer.soda_ash",),
        ),
        S(
            "conditioner_acid",
            None,
            "fs.mother_liquor_return.conditioner",
            "utility",
            ((0.15, 8.42), e("fs.mother_liquor_return.conditioner", "w", 0.07)),
            False,
            "HCl",
            (0.17, 8.55),
        ),
        S(
            "conditioner_co2",
            "fs.mother_liquor_return.conditioner",
            None,
            "utility",
            (e("fs.mother_liquor_return.conditioner", "w", -0.07), (0.15, 8.28)),
            False,
            "CO₂",
            (0.17, 8.14),
        ),
        S(
            "cake_wash_water",
            None,
            "fs.hot_wash",
            "utility",
            ((1.05, 3.55), e("fs.hot_wash", "n", -0.55)),
            False,
            "Wash water",
            (1.05, 3.66),
        ),
        S(
            "wash_filtrate",
            "fs.hot_wash",
            None,
            "utility",
            (e("fs.hot_wash", "s"), (1.6, 1.72)),
            False,
            "Wash filtrate",
            (1.7, 1.77),
        ),
        S(
            "finishing_makeup",
            None,
            "fs.bicarbonation",
            "utility",
            ((4.0, 1.75), e("fs.bicarbonation", "s")),
            False,
            "CO₂ + DI water make-up",
            (4.0, 1.63),
        ),
        S(
            "co2_vent",
            "fs.decarbonation",
            None,
            "utility",
            (e("fs.decarbonation", "n", 0.8), (12.0, 3.55)),
            False,
            "CO₂ vent",
            (12.07, 3.43),
        ),
        S(
            "dryer_vapor",
            "fs.product_handling",
            None,
            "utility",
            (e("fs.product_handling", "n"), (13.6, 3.55)),
            False,
            "Water vapor",
            (13.6, 3.68),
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
                    e("fs.decarbonation", "n", 0.4),
                    (11.6, 5.0),
                    (5.18, 5.0),
                    (5.18, carb),
                ),
                False,
                "Bleed return (cooled)",
                (8.4, 5.0),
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
                ((10.0, 5.0), (10.0, 5.42)),
                False,
                "CO₂ degas",
                (10.0, 5.54),
            )
        )
    else:
        streams.append(
            S(
                "finishing_purge",
                "fs.decarbonation",
                None,
                "main",
                (e("fs.decarbonation", "n", 0.4), (11.6, 4.08)),
                False,
                "Finishing purge",
                (11.72, 3.99),
            )
        )
    return streams


PFD_STREAMS = {s.key: s for s in _streams()}

# Numbered streams of ``detailed_stream_table`` stamped on the solved PFD.
_STREAM_TAGS = {
    "S1": (0.75, _Y_SX),
    "S2": (3.6, 8.14),
    "S3": (6.1, _Y_SX),
    "S4": (3.0, 10.17),
    "S5": (11.3, _Y_SX),
    "S6": (7.69, _Y_CARB),
    "S7": (5.4, _Y_CARB),
    "S8": (0.75, 7.08),
    "S9": (3.1, 5.25),
    "S10": (5.2, _Y_FIN),
    "S11": (11.6, 3.6),
    "S12": (15.25, _Y_FIN),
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
    elif icon == "exchanger":
        ax.add_patch(
            mpatches.Circle(
                (cx, cy + 0.03),
                0.21,
                facecolor=fill,
                edgecolor=color,
                lw=lw,
                zorder=zorder,
            )
        )
        zx = np.array([-0.21, -0.09, -0.03, 0.03, 0.09, 0.21])
        zy = np.array([-0.0, 0.0, 0.08, -0.08, 0.0, 0.0])
        ax.plot(cx + zx, cy + 0.03 + zy, color=color, lw=lw * 0.85, zorder=zorder + 0.3)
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


_STREAM_STYLE = {
    # style: (color key, line width, dash pattern)
    "feed": ("eos_accent", 2.0, "-"),
    "main": ("pipe_main", 1.5, "-"),
    "organic": ("pipe_organic", 1.5, (0, (4, 2.2))),
    "co2": ("pipe_co2", 1.5, (0, (4.5, 2.5))),
    "liquor": ("pipe_main", 1.3, "-"),
    "slip": ("muted", 1.2, "-"),
    "utility": ("muted", 1.0, "-"),
    "bleed": ("pipe_bleed", 1.8, (0, (5, 2.5))),
}


def _spotlight(highlight):
    """Return the highlighted unit paths and stream keys, or ``None`` for the full PFD.

    ``highlight`` may name unit paths, stream keys, the unit ``group`` keys of
    ``PFD_UNIT_REGISTRY``, ``"finishing"`` or ``"upstream"``.
    """
    if not highlight:
        return None, None
    units, keys = set(), set(highlight)
    for name in highlight:
        groups = {
            "finishing": _FINISHING_GROUPS,
            "upstream": {u.group for u in PFD_UNIT_REGISTRY.values()}
            - set(_FINISHING_GROUPS),
        }.get(name, {name})
        units |= {p for p, u in PFD_UNIT_REGISTRY.items() if u.group in groups}
        if name in PFD_UNIT_REGISTRY:
            units.add(name)
    return units, keys


def _draw_junction(ax, unit, x, y, active, gid):
    """Draw a compact mixer (circle), separator (diamond) or translator (square) glyph."""
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon

    edge = _PALETTE["ink"] if active else _PALETTE["dim_ink"]
    face = "#FFFFFF" if active else _PALETTE["dim_fill"]
    r = _GLYPH_R
    style = dict(facecolor=face, edgecolor=edge, linewidth=1.2, zorder=5, gid=gid)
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
        fontsize=5.6,
        fontweight="bold",
        color=edge,
        ha="center",
        va="center",
        zorder=6,
        parse_math=False,
    )


def _draw_junction_caption(ax, unit, active):
    """Label a junction glyph with its noun and unit-model class."""
    noun_col = _PALETTE["ink"] if active else _PALETTE["dim_ink"]
    cls_col = _PALETTE["muted"] if active else _PALETTE["dim_sub"]
    x, y = unit.x, unit.y
    if unit.caption == "e":
        spots = ((x + 0.22, y + 0.08, "left"), (x + 0.22, y - 0.08, "left"))
    elif unit.caption == "sw":
        spots = ((x - 0.08, y - 0.27, "right"), (x - 0.08, y - 0.42, "right"))
    elif unit.caption == "n":
        spots = ((x, y + 0.42, "center"), (x, y + 0.27, "center"))
    else:
        spots = ((x, y - 0.27, "center"), (x, y - 0.42, "center"))
    for (tx, ty, ha), text, col, size, weight in zip(
        spots,
        (unit.label, unit.cls),
        (noun_col, cls_col),
        (6.6, 6.2),
        ("bold", "normal"),
    ):
        ax.text(
            tx,
            ty,
            text,
            fontsize=size,
            fontweight=weight,
            color=col,
            ha=ha,
            va="center",
            zorder=6,
            parse_math=False,
        )


def _draw_card(ax, path, unit, active, spotlight):
    """Draw a process unit card: equipment glyph, noun label pill, and class subtitle."""
    from matplotlib.patches import FancyBboxPatch

    x, y = unit.x, unit.y
    eos = unit.kind == "eos"
    if active:
        icon_col, icon_fill = _PALETTE["ink"], "#F8FAFC"
        card_face = "#FFFFFF"
        card_edge = _PALETTE["rule_strong"]
        if eos:
            pill_face = pill_edge = _PALETTE["eos_accent"]
            pill_txt, sub_col = "#FFFFFF", _PALETTE["eos_accent"]
        else:
            pill_face, pill_edge = "#FFFFFF", _PALETTE["alg_accent"]
            pill_txt, sub_col = _PALETTE["ink"], _PALETTE["muted"]
        if spotlight:
            card_face = _PALETTE["eos_fill"] if eos else "#F1F5F9"
            card_edge = _PALETTE["eos_halo"] if eos else _PALETTE["alg_accent"]
    else:
        icon_col, icon_fill = _PALETTE["dim_ink"], _PALETTE["dim_fill"]
        card_face, card_edge = _PALETTE["bg"], _PALETTE["dim_border"]
        pill_face, pill_edge = _PALETTE["dim_fill"], _PALETTE["dim_border"]
        pill_txt, sub_col = _PALETTE["dim_ink"], _PALETTE["dim_sub"]
    ax.add_patch(
        FancyBboxPatch(
            (x - _CARD_HW, y - _CARD_BOTTOM),
            2 * _CARD_HW,
            _CARD_TOP + _CARD_BOTTOM,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=card_face,
            edgecolor=card_edge,
            linewidth=1.3 if (active and spotlight) else 0.9,
            zorder=3,
            gid=path,
        )
    )
    _draw_equipment_icon(
        ax, unit.icon, x, y - 0.02, color=icon_col, fill=icon_fill, lw=1.15, zorder=4
    )
    pill_w, pill_h, pill_y = 1.70, 0.28, y - 0.42
    ax.add_patch(
        FancyBboxPatch(
            (x - pill_w / 2, pill_y - pill_h / 2),
            pill_w,
            pill_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=pill_face,
            edgecolor=pill_edge,
            linewidth=1.2 if active else 0.9,
            zorder=4.5,
        )
    )
    if unit.new_unit:
        # Top-left corner: streams enter and leave the top-right corners of these cards.
        _draw_star(
            ax,
            x - _CARD_HW + 0.15,
            y + _CARD_TOP - 0.15,
            _PALETTE["new_unit" if active else "new_unit_dim"],
        )
    for text, ty, size, weight, col in (
        (unit.label, pill_y, 8.2, "bold", pill_txt),
        (unit.cls, y - 0.655, 6.6, "normal", sub_col),
    ):
        ax.text(
            x,
            ty,
            text,
            fontsize=size,
            fontweight=weight,
            color=col,
            ha="center",
            va="center",
            zorder=5,
            parse_math=False,
        )


def _draw_star(ax, x, y, color):
    """Mark a unit model built for this flowsheet."""
    ax.text(
        x,
        y,
        "★",
        fontsize=9.5,
        color=color,
        ha="center",
        va="center",
        zorder=5,
        parse_math=False,
    )


def _draw_legend(ax, x0, y0, draw_bleed):
    """Unit-kind legend: card kinds, the three junction glyphs, then the new-unit star."""
    from matplotlib.patches import FancyBboxPatch

    for left, width, text, face, edge, ink in (
        (
            x0,
            2.15,
            "ePC-SAFT (EpcsaftBlock)",
            _PALETTE["eos_accent"],
            _PALETTE["eos_accent"],
            "#FFFFFF",
        ),
        (
            x0 + 2.3,
            1.2,
            "Algebraic",
            "#FFFFFF",
            _PALETTE["alg_border"],
            _PALETTE["ink"],
        ),
    ):
        ax.add_patch(
            FancyBboxPatch(
                (left, y0 - 0.14),
                width,
                0.28,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor=face,
                edgecolor=edge,
                lw=1.1,
            )
        )
        ax.text(
            left + width / 2,
            y0,
            text,
            fontsize=7.4,
            fontweight="bold",
            color=ink,
            ha="center",
            va="center",
            parse_math=False,
        )
    ax.text(
        x0 + 3.65,
        y0,
        "Cards: PrOMMiS or IDAES unit-model class",
        fontsize=6.8,
        color=_PALETTE["muted"],
        ha="left",
        va="center",
        parse_math=False,
    )
    y1 = y0 - 0.42
    x = x0 + _GLYPH_R
    for kind, text in (
        ("mixer", "Mixer"),
        ("separator", "Separator"),
        ("translator", "Translator"),
    ):
        _draw_junction(ax, PfdUnit("", "", "", "", x, y1, kind), x, y1, True, None)
        ax.text(
            x + 0.24,
            y1,
            f"IDAES {text}",
            fontsize=6.8,
            color=_PALETTE["ink_secondary"],
            ha="left",
            va="center",
            parse_math=False,
        )
        x += 1.55
    if draw_bleed:
        ax.plot(
            [x - _GLYPH_R, x + 0.32],
            [y1, y1],
            color=_PALETTE["pipe_bleed"],
            lw=1.8,
            ls=(0, (4.5, 2.5)),
        )
        ax.text(
            x + 0.42,
            y1,
            "Bleed return",
            fontsize=6.8,
            fontweight="bold",
            color=_PALETTE["pipe_bleed"],
            ha="left",
            va="center",
            parse_math=False,
        )
    y2 = y1 - 0.42
    _draw_star(ax, x0 + _GLYPH_R, y2, _PALETTE["new_unit"])
    ax.text(
        x0 + _GLYPH_R + 0.24,
        y2,
        "New unit model",
        fontsize=6.8,
        color=_PALETTE["ink_secondary"],
        ha="left",
        va="center",
        parse_math=False,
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
    """Render the 24-unit produced-water lithium PFD with optional spotlighting.

    Every unit model on ``m.fs`` is drawn from ``PFD_UNIT_REGISTRY``: process units as cards
    (filled blue label for ePC-SAFT-backed units, outlined for algebraic units) and IDAES
    mixers, separators and translators as compact junction glyphs. Every flowsheet ``Arc``
    and every material stream the flowsheet models across the plant boundary, with or without
    a port, is drawn from ``PFD_STREAMS``; artists carry the unit path or stream key as their
    ``gid``. ``highlight`` spotlights unit paths, stream keys, unit groups
    (``"extract"``, ``"strip"``, ``"clean"``, ``"evaporate"``, ``"carbonate"``, ``"wash"``,
    ``"cold_bicarb"``, ``"ix_resin"``, ``"economizer"``, ``"hot_recryst"``, ``"dry_mill"``),
    ``"upstream"`` or ``"finishing"``.

    Pass a solved ``model`` (and optionally its ``row`` from ``solve_system``) to stamp the
    numbered streams S1-S12 of ``detailed_stream_table`` on the PFD with solved callouts.
    Each card then shows the class of the unit model built on ``model``, starred when that
    class comes from ``prommis.produced_water.unit_models``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    hl_units, hl_keys = _spotlight(highlight)
    spotlight = hl_units is not None
    draw_bleed = bool(show_bleed_return or (spotlight and "bleed_return" in hl_keys))

    def unit_active(path):
        return not spotlight or path in hl_units

    def stream_active(s):
        return (
            not spotlight or s.key in hl_keys or s.src in hl_units or s.dst in hl_units
        )

    x_min, x_max = 0.05, 15.95
    y_min = 1.18 if model is None else -0.28
    y_max = 12.02
    if model is not None and title and subtitle is None and row:
        subtitle = (
            f"Delivered cost {_usd(row['total_usd_t'])}/t LCE  ·  "
            f"{row['purity_pct']:.3f} wt% Li₂CO₃  ·  {row['Na_ppm']:.1f} ppm Na"
        )
    if title:
        y_max += 0.75

    with plt.rc_context(_base_rc()):
        if ax is None:
            fig_w = 13.2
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
                0.15,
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
                    0.15,
                    y_max - 0.65,
                    subtitle,
                    fontsize=8.6,
                    color=_PALETTE["muted"],
                    ha="left",
                    va="center",
                    parse_math=False,
                )
        _draw_legend(ax, 9.9, 11.82, draw_bleed)

        # Dashed frame around the modular, extraction-agnostic finishing package
        fin_units = {
            p for p, u in PFD_UNIT_REGISTRY.items() if u.group in _FINISHING_GROUPS
        }
        fin_spot = spotlight and bool(fin_units & hl_units)
        frame_col = _PALETTE["eos_accent"] if fin_spot else _PALETTE["rule_strong"]
        ax.add_patch(
            FancyBboxPatch(
                (0.45, 1.45),
                14.16,
                2.85,
                boxstyle="round,pad=0.0,rounding_size=0.18",
                facecolor="#F8FAFC" if fin_spot else "none",
                edgecolor=frame_col,
                linewidth=1.25 if fin_spot else 1.0,
                linestyle=(0, (4.5, 3.0)),
                zorder=1.0,
            )
        )
        ax.text(
            0.6,
            1.36,
            "Modular battery-grade Li₂CO₃ finishing package "
            "(extraction-agnostic: SX, DLE, or NF)",
            fontsize=7.6,
            color=_PALETTE["eos_accent"] if fin_spot else _PALETTE["muted"],
            ha="left",
            va="top",
            parse_math=False,
        )

        for path, unit in PFD_UNIT_REGISTRY.items():
            if model is not None:
                unit = _as_built(unit, model.find_component(path))
            active = unit_active(path)
            if unit.kind in ("eos", "alg"):
                _draw_card(ax, path, unit, active, spotlight)
            else:
                _draw_junction(ax, unit, unit.x, unit.y, active, path)
                _draw_junction_caption(ax, unit, active)

        for s in _streams(draw_bleed):
            active = stream_active(s)
            color_key, lw, dash = _STREAM_STYLE[s.style]
            color = _PALETTE[color_key] if active else _PALETTE["dim_pipe"]
            _draw_poly_arrow(
                ax,
                list(s.path),
                color=color,
                lw=lw if active else min(lw, 1.0),
                ls=dash,
                mutation_scale=9.0 if s.style == "utility" else 11.0,
                zorder=2.5,
                gid=s.key,
            )
            if s.label:
                lx, ly = s.label_at
                on_line = any(
                    abs(ly - a[1]) < 1e-9 and abs(ly - b[1]) < 1e-9
                    for a, b in zip(s.path, s.path[1:])
                )
                utility = s.style == "utility"
                ax.text(
                    lx,
                    ly,
                    f" {s.label} " if on_line else s.label,
                    fontsize=6.5 if utility else 7.2,
                    color=(
                        (_PALETTE["muted"] if utility else color)
                        if active
                        else _PALETTE["dim_ink"]
                    ),
                    fontweight="bold" if s.style == "bleed" and active else "normal",
                    ha="center" if on_line or lx == s.path[-1][0] else "left",
                    va="center",
                    parse_math=False,
                    bbox=(
                        dict(boxstyle="round,pad=0.1", facecolor=_PALETTE["bg"], lw=0)
                        if on_line
                        else None
                    ),
                    zorder=2.7,
                )

        for text, x, y, ha, va, act in (
            (feed_label, 0.15, _Y_SX + 0.22, "left", "bottom", "raw_brine"),
            (product_label, 15.25, _Y_FIN + 0.16, "center", "bottom", "product"),
        ):
            active = stream_active(PFD_STREAMS[act])
            ax.text(
                x,
                y,
                text,
                fontsize=8.2,
                fontweight="bold" if active else "normal",
                color=_PALETTE["ink"] if active else _PALETTE["dim_ink"],
                ha=ha,
                va=va,
                linespacing=1.15,
                parse_math=False,
            )

        if model is not None:
            _annotate_streams(ax, model, row)

        fig.subplots_adjust(left=0.004, right=0.996, top=0.994, bottom=0.006)
        if show:
            plt.show()
        return fig, ax


def _as_built(unit, block):
    """Read a card's class and new-unit star from the unit model built on the flowsheet."""
    if block is None:
        return unit
    return replace(
        unit,
        cls=type(block).__name__.removeprefix("_Scalar"),
        new_unit=any(
            c.__module__.startswith("prommis.produced_water.unit_models.")
            for c in type(block).__mro__
        ),
    )


def _annotate_streams(ax, model, row):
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

    for label, (x, y) in _STREAM_TAGS.items():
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
    x0, x1, gap = 0.15, 15.85, 0.12
    width = (x1 - x0 - gap * (len(cards) - 1)) / len(cards)
    top, height = 1.02, 1.18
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
_UPSTREAM_CONTROLS = ("O_A", "B", "S", "strip_aqueous_to_organic")


def plot_control_sensitivity(rows, *, simultaneous_usd_t=None, title=None, show=True):
    """Rank the cost saving each operating control reaches when optimized on its own.

    ``rows`` come from ``screen_operating_controls``. Pass the simultaneous optimum's
    delivered cost as ``simultaneous_usd_t`` to mark it as a dashed reference line.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    rows = sorted(rows, key=lambda r: r["savings_usd_t"])
    n = len(rows)
    y = np.arange(n)
    base = rows[0]["base_usd_t"]
    reach = max(r["savings_usd_t"] for r in rows)
    if simultaneous_usd_t is not None:
        reach = max(reach, base - simultaneous_usd_t)

    with plt.rc_context(_base_rc()):
        fig, ax = plt.subplots(figsize=(8.8, 1.5 + 0.42 * n), layout="constrained")
        for yi, r in zip(y, rows):
            upstream = r["control"] in _UPSTREAM_CONTROLS
            saving = r["savings_usd_t"]
            ax.barh(
                yi,
                saving,
                height=0.58,
                color=_PALETTE["capex" if upstream else "other_vom"],
                zorder=3,
            )
            at_bound = any(
                b is not None and abs(r["optimum"] - b) <= 1e-6 * max(1.0, abs(b))
                for b in (r["lower"], r["upper"])
            )
            value = ax.annotate(
                f"−{_usd(saving)}/t",
                xy=(saving, yi),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color=_PALETTE["ink"],
                bbox=dict(boxstyle="square,pad=0.1", fc=_PALETTE["bg"], lw=0),
                parse_math=False,
            )
            if at_bound:
                tag = "  (at bound)"
            elif r["Na_ppm"] >= 99.5:
                tag = "  (Na limit)"
            else:
                tag = ""
            ax.annotate(
                f"{r['base']:.3g} → {r['optimum']:.3g}{tag}",
                xy=(1.0, 0.5),
                xycoords=value,
                xytext=(6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7.8,
                color=_PALETTE["muted"],
                bbox=dict(boxstyle="square,pad=0.1", fc=_PALETTE["bg"], lw=0),
                parse_math=False,
            )

        handles = [
            Patch(fc=_PALETTE["capex"], label="Extraction and stripping"),
            Patch(fc=_PALETTE["other_vom"], label="Carbonate finishing"),
        ]
        if simultaneous_usd_t is not None:
            together = base - simultaneous_usd_t
            ax.axvline(
                together,
                color=_PALETTE["accent"],
                linestyle=(0, (3.5, 2.5)),
                lw=1.35,
                zorder=2,
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    color=_PALETTE["accent"],
                    linestyle=(0, (3.5, 2.5)),
                    lw=1.35,
                    label=f"All ten together: −{_usd(together)}/t "
                    f"({_usd(simultaneous_usd_t)}/t)",
                )
            )

        ax.set_yticks(
            y,
            [_CONTROL_LABELS.get(r["control"], r["control"]) for r in rows],
            fontsize=8.8,
            color=_PALETTE["ink"],
        )
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlim(0.0, 1.3 * reach)
        ax.set_ylim(-0.6, n - 0.4)
        ax.xaxis.set_major_formatter(lambda v, _: _usd(v))
        ax.set_xlabel(f"Saving from the {_usd(base)}/t square baseline (USD/t LCE)")
        ax.grid(axis="x", color=_PALETTE["rule"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=len(handles),
            frameon=False,
            fontsize=8.2,
            labelcolor=_PALETTE["ink_secondary"],
        )
        if title:
            fig.suptitle(title, x=0.02, ha="left", fontsize=11.2, color=_PALETTE["ink"])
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
