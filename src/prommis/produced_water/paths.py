#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Data root and native library name for produced-water lithium extraction models."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent / "data"
# Native AMPL external-function library installed alongside the epcsaft package.
ENGINE_ASL_LIBRARY = "epcsaft_asl.dll" if os.name == "nt" else "libepcsaft_asl.so"
