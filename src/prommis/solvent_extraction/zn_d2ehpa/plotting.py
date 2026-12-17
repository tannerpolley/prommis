#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Process flow diagram for the EFCE row 41 zinc extraction example."""

from typing import NamedTuple


class Equipment(NamedTuple):
    label: str
    model: str
    library: str


class Stream(NamedTuple):
    source: str
    outlet: str
    destination: str
    inlet: str
    phase: str
    label: str


PFD_UNIT_REGISTRY = {
    "aqueous_feed": Equipment("Aqueous feed", "Feed", "IDAES"),
    "organic_feed": Equipment("Organic feed", "Feed", "IDAES"),
    "extraction": Equipment("Extraction", "SolventExtraction", "PrOMMiS"),
    "raffinate": Equipment("Raffinate", "Product", "IDAES"),
    "loaded_organic": Equipment("Loaded organic", "Product", "IDAES"),
}
PFD_STREAM_REGISTRY = {
    "aqueous_in": Stream(
        "aqueous_feed", "outlet", "extraction", "aqueous_inlet", "aqueous", "Aqueous in"
    ),
    "aqueous_out": Stream(
        "extraction", "aqueous_outlet", "raffinate", "inlet", "aqueous", "Aqueous out"
    ),
    "organic_in": Stream(
        "organic_feed", "outlet", "extraction", "organic_inlet", "organic", "Organic in"
    ),
    "organic_out": Stream(
        "extraction",
        "organic_outlet",
        "loaded_organic",
        "inlet",
        "organic",
        "Organic out",
    ),
}

_INK = "#173247"
_PHASES = {"aqueous": (2.95, "#0072B2"), "organic": (1.55, "#BC4B00")}
# Horizontal bounds of each symbol, in diagram coordinates.
_BOUNDS = {
    "aqueous_feed": (0.2, 2.35),
    "loaded_organic": (0.2, 2.35),
    "extraction": (4.15, 7.85),
    "raffinate": (9.65, 11.8),
    "organic_feed": (9.65, 11.8),
}


def draw_pfd(stages=3, *, ax=None, save_path=None, solved_report=None):
    """Return the diagram axes, optionally annotating a certify_flowsheet report.

    The diagram shows the nominal row 41 feed rates. Use a report from the
    same recipe and number of stages. No thermodynamics or solver is invoked.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    if type(stages) is not int or stages < 1:
        raise ValueError("Expected a positive integer stage count")
    if solved_report is not None and len(solved_report["stages"]) != stages:
        raise ValueError("Report stage count differs from diagram")
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 4.6))
    ax.set_axis_off()

    def label(x, y, text, size=11, color=_INK, weight="normal"):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=size,
            color=color,
            weight=weight,
        )

    label(6, 4.28, "Countercurrent zinc extraction", 19, weight="bold")
    label(
        6,
        3.88,
        "EFCE row 41   •   Zn(II) / D2EHPA in isododecane   •   298 K   •   1 L/h per phase",
        12,
    )
    for name, unit in PFD_UNIT_REGISTRY.items():
        left, right = _BOUNDS[name]
        x = (left + right) / 2
        central = name == "extraction"
        y = (
            2.25
            if central
            else _PHASES[
                "aqueous" if name in ("aqueous_feed", "raffinate") else "organic"
            ][0]
        )
        height = 2.4 if central else 0.94
        ax.add_patch(
            FancyBboxPatch(
                (left, y - height / 2),
                right - left,
                height,
                boxstyle="round,pad=0,rounding_size=0.10",
                facecolor=_INK if central else "#F1F5F8",
                edgecolor=_INK,
                lw=1.3,
                gid=name,
            )
        )
        color = "white" if central else _INK
        label(
            x,
            y + (0.77 if central else 0.14),
            unit.label,
            15 if central else 12,
            color,
            "bold",
        )
        label(
            x,
            y + (0.4 if central else -0.17),
            f"{unit.library} · {unit.model}",
            11,
            color,
        )
    label(6, 2.17, "Native ePC-SAFT reactions", 11, "white")
    label(
        6,
        1.76,
        f"{stages} equilibrium stage{'s' if stages != 1 else ''}",
        13,
        "white",
        "bold",
    )
    if solved_report is not None:
        label(
            6, 1.36, f"Zinc extraction {solved_report['E_overall']:.1f}%", 11, "white"
        )

    for name, stream in PFD_STREAM_REGISTRY.items():
        y, color = _PHASES[stream.phase]
        forward = stream.phase == "aqueous"
        start = _BOUNDS[stream.source][int(forward)]
        end = _BOUNDS[stream.destination][int(not forward)]
        ax.add_patch(
            FancyArrowPatch(
                (start, y),
                (end, y),
                arrowstyle="-|>",
                mutation_scale=18,
                lw=2.2,
                color=color,
                gid=name,
            )
        )
        label((start + end) / 2, y + 0.21, stream.label, 10, color, "bold")

    label(
        6,
        0.53,
        "illustrative_limited   •   Numerical software demonstration only. No process design qualification.",
        11,
    )
    if save_path is not None:
        ax.figure.savefig(save_path, dpi=300, facecolor="white")
    return ax
