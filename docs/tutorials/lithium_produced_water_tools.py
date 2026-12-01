"""Display the retained five-water whole-process comparison in the tutorial."""

import pandas as pd

from prommis.lithium_extraction.paths import REPO_ROOT
from prommis.lithium_extraction.process.levelized_designs import FITS, selected_plants

WATERS = {"MS2": "MS-2", "MarsHill": "Mars Hill", "BR2": "BR-2"}


def reported_cost(usd_t):
    """Report the cost to the nearest 10 USD/t LCE, as in the paper."""
    return f"{round(usd_t, -1):,.0f}"


def paper_headline(plants):
    """Display the retained five-water comparison at the paper's precision."""
    return pd.DataFrame(
        [
            {
                "Water": (
                    f"USGS {water}" if water.isdecimal() else WATERS.get(water, water)
                ),
                "Calibration": FITS[fit],
                "Stages": int(row["n"]),
                "Raw Li recovery (%)": f"{float(row['recovery']):.1%}".removesuffix(
                    "%"
                ),
                "Levelized cost (USD/t LCE)": reported_cost(float(row["usd_t"])),
                "Disposition": row["selection_status"],
            }
            for (water, fit), (row, _) in plants.items()
        ]
    )


def lithium_trace(plants, water):
    """Lithium in the selected HBTA/TOPO plants in mol per m³ of raw water."""
    columns = {}
    for fit in ("low", "high"):
        _, record = plants[water, fit]
        softening = record["softening_streams_elements_mol_per_raw_l"]
        streams = record["physical_streams_mol_per_raw_l"]
        columns[FITS[fit]] = {
            "Raw water": softening["raw_mol"]["Li"],
            "Softening cake": softening["cake_mol"]["Li"],
            "Raffinate": streams["physical raffinate"]["Li"],
            "Organic loss": streams["organic loss"]["Li"],
            "Carbonate product": streams["Li2CO3 product"]["Li"],
            "Conditioned mother liquor returned": streams["mother liquor returned"][
                "Li"
            ],
            "Scrub liquor returned": streams["scrub liquor returned"]["Li"],
        }
    return pd.DataFrame(columns).mul(1000).rename_axis("Lithium (mol/m³ raw water)")


def cost_basis():
    """Read the plant throughput and financial assumptions used by the campaign."""
    table = pd.read_csv(
        REPO_ROOT / "data/reference/tea/levelized_cost_inputs.csv", index_col="quantity"
    )
    return table["value"]
