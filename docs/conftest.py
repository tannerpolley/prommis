#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
import importlib.util
from typing import List

from idaes.models.unit_models.flash import FlashData

import pytest

NOTEBOOK_MARKERS = {
    "tutorial": "Notebook implementing a tutorial",
    "solution": "Notebook for the solution part of a tutorial",
}


def pytest_configure(config: pytest.Config):
    config.pluginmanager.set_blocked("python")

    for name, descr in NOTEBOOK_MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {descr}")


def pytest_collection_modifyitems(items: List[pytest.Item]):
    has_epcsaft = (
        importlib.util.find_spec("epcsaft") is not None
        and importlib.util.find_spec("epcsaft_pse") is not None
    )
    has_flash_routing = "phase_outlet_map" in FlashData.CONFIG
    for item in items:
        if "tutorials" in item.path.parts:
            item.add_marker("tutorial")
            if item.path.stem.endswith("-solution"):
                item.add_marker("solution")
            if "produced_water" in item.path.parts and not has_epcsaft:
                item.add_marker(
                    pytest.mark.skip(
                        reason="Requires optional epcsaft and epcsaft-pse packages (see lithium_setup.md)"
                    )
                )
            if item.path.stem.startswith("lithium_produced_water_native_props"):
                if not has_flash_routing:
                    item.add_marker(
                        pytest.mark.skip(
                            reason="Requires IDAES Flash phase_outlet_map (see lithium_setup.md)"
                        )
                    )
