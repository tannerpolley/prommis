"""Display the retained five-water whole-process comparison in the tutorial."""

import logging
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from unittest.mock import patch

import pandas as pd

from prommis.produced_water.lithium_extraction.paths import REPO_ROOT
from prommis.produced_water.lithium_extraction.process import carbonation as carbonation
from prommis.produced_water.lithium_extraction.process.levelized_designs import FITS
from prommis.produced_water.lithium_extraction.process.levelized_designs import (
    selected_plants as selected_plants,
)

__all__ = [
    "carbonation",
    "selected_plants",
    "paper_headline",
    "cost_basis",
    "replay_mars_hill",
    "reported_cost",
    "lithium_trace",
    "FITS",
]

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


@contextmanager
def costing_output():
    # REECosting prints its parameter register on construction. IDAES also warns about loose
    # symbolic bounds on purchase expressions; check their actual solved rates below.
    logger = logging.getLogger("idaes.core.base.costing_base")

    def bounds_notice(record):
        return not record.getMessage().startswith(
            "flow_expr is an expression with a lower bound"
        )

    logger.addFilter(bounds_notice)
    currency_logger = logging.getLogger(
        "idaes.prommis.costing.ree_costing_dictionaries"
    )

    def repeated_currency(record):
        return "already appear in Pyomo unit registry" not in record.getMessage()

    currency_logger.addFilter(repeated_currency)
    try:
        # IDAES QGESS retains the output stream it imported when the kernel started.
        with StringIO() as sink, redirect_stdout(sink), patch(
            "idaes.models.costing.QGESS.stdout", sink
        ):
            yield
    finally:
        logger.removeFilter(bounds_notice)
        currency_logger.removeFilter(repeated_currency)


def replay_mars_hill(plants):
    """Solve the four-stage Mars Hill D2 plant with the selected controls and installed equipment."""
    from pyomo.environ import Var, assert_optimal_termination, value

    from idaes.core.solvers import get_solver
    from idaes.core.util.model_statistics import degrees_of_freedom

    from prommis.produced_water.lithium_extraction.process import (
        candidate,
        levelized_costing,
    )
    from prommis.produced_water.lithium_extraction.process import (
        whole_process as full_process,
    )

    selected, start = plants["MarsHill", "all_data"]
    job = start["candidate"]
    with costing_output():
        model, raw, _, assumptions = candidate.build_d2(
            job, retained=start, replay=True
        )
        full_process.connect_units(
            model, initial=start["full_process"], assumptions=assumptions
        )
        levelized_costing.attach(model, job["objective"])
    # Warm-start the connected recycle and cost equations; design variables stay at the selected settings.
    for variable in model.component_data_objects(Var):
        if not variable.fixed and variable.name in start["state_at_release"]:
            variable.set_value(
                start["state_at_release"][variable.name], skip_validation=True
            )
    assert degrees_of_freedom(model) == 0
    solver = get_solver(
        "ipopt",
        solver_options={
            "bound_relax_factor": 0,
            "bound_push": 1e-10,
            "tol": 1e-10,
            "constr_viol_tol": 1e-10,
        },
    )
    assert_optimal_termination(solver.solve(model))
    assert all(
        value(rate) >= -1e-10
        for rate, _ in model.case.plant_inputs["purchases"].values()
    )
    cost = 1000 * value(model.fs.plant_costing.cost_of_production)
    recovery = 2 * value(model.fs.carbonation.product_mol) / raw["mol"]["Li"]
    assert reported_cost(cost) == reported_cost(float(selected["usd_t"]))
    assert abs(recovery - float(selected["recovery"])) < 1e-8
    return pd.DataFrame(
        {
            "Live": [cost, recovery * 100],
            "Retained": [float(selected["usd_t"]), float(selected["recovery"]) * 100],
        },
        index=["Plant-gate cost (USD/t LCE)", "Raw Li to crude carbonate (%)"],
    )
