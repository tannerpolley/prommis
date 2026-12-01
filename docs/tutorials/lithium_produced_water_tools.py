"""Display the retained whole-process comparison in the tutorial."""

import pandas as pd

from prommis.lithium_extraction.process.levelized_designs import (
    FITS,
    RESULTS,
    selected_designs,
)

WATERS = {"MS2": "MS-2", "MarsHill": "Mars Hill", "BR2": "BR-2"}


def water_name(water):
    """The reported name of a water from its study key."""
    return f"USGS {water}" if water.isdecimal() else WATERS.get(water, water)


def paper_headline():
    """Display the retained fourteen-water comparison at the paper's precision."""
    return pd.DataFrame(
        [
            {
                "Water": water_name(row["water"]),
                "Calibration": FITS[row["constants"]],
                "Stages": int(row["n"]) if row["n"] else pd.NA,
                "Li extraction (%)": (
                    f"{100 * float(row['extraction']):.1f}" if row["n"] else ""
                ),
                "Raw Li recovery (%)": (
                    f"{100 * float(row['recovery']):.1f}" if row["n"] else ""
                ),
                "Levelized cost (USD/t LCE)": (
                    f"{int(row['usd_t']):,}" if row["n"] else ""
                ),
                "Disposition": row["reason"] or row["status"],
            }
            for row in selected_designs()
        ]
    )


def lithium_trace(water):
    """Lithium in each stream of the selected HBTA/TOPO plants on one water, from the retained plant ledger
    (mol per m³ of raw water)."""
    ledger = pd.read_csv(RESULTS / "selected_plant_design.csv")
    rows = ledger[
        ledger["section"].eq("stream")
        & ledger["quantity"].str.endswith(": Li")
        & ledger["plant"].str.startswith(f"{water}-")
    ]
    rows = rows.assign(
        stream=rows["quantity"].str.removesuffix(": Li"),
        fit=rows["plant"].str.split("-").str[1],
    )
    table = rows.pivot(index="stream", columns="fit", values="value").reindex(
        rows["stream"].unique()
    )
    return table.rename(columns=FITS).rename_axis(
        index="Lithium (mol/m³ raw water)", columns=None
    )
