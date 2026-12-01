"""Display the retained five-water whole-process comparison in the tutorial."""

import csv
import json
import tarfile

import pandas as pd

from prommis.lithium_extraction.paths import REPO_ROOT

RESULTS = (
    REPO_ROOT
    / "analyses/prototypes/modular_process/results/levelized_cost/second_draft/five_water"
)
FITS = {
    "all_data": "D2EHDTPA/BuPhen (all-data fit)",
    "low": "HBTA/TOPO (single-stage fit)",
    "high": "HBTA/TOPO (cascade fit)",
}
WATERS = {"MS2": "MS-2", "MarsHill": "Mars Hill", "BR2": "BR-2"}


def selected_plants():
    """Read the selection table and the corresponding archived plant records."""
    with (RESULTS / "base_cost_table.csv").open(encoding="utf-8", newline="") as stream:
        selections = list(csv.DictReader(stream))
    checks = json.loads((RESULTS / "result_checks.json").read_text(encoding="utf-8"))
    folders = {p["record"]: p["result_folder"] for p in checks["selected_plants"]}
    members = {
        f"{folders[row['record']]}/records/{row['record']}.json": row
        for row in selections
    }
    with tarfile.open(RESULTS / "attempt_records.tar.gz") as archive:
        # Read wanted members in archive order to decompress the campaign only once.
        plants = {
            member.name: json.load(archive.extractfile(member))
            for member in archive
            if member.name in members
        }
    return {
        (row["water"], row["fit"]): (row, plants[member])
        for member, row in members.items()
    }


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
