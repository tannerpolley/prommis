#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Process design basis, retained Mars Hill record, reagent lookup, and D2 builder."""

import csv
import functools
import importlib.metadata
import json
import math
from pathlib import Path
from urllib.parse import unquote, urlparse

from prommis.produced_water.paths import REPO_ROOT

# --- Retained Mars Hill design record ---


MARS_HILL_RECORD = REPO_ROOT / "mars_hill/mars_hill_design_record.json"


def mars_hill_replay():
    """Read the attained Mars Hill benchmark state and installed equipment."""
    return json.loads(MARS_HILL_RECORD.read_text(encoding="utf-8"))


def d2_case():
    """Read the named Mars Hill D2 recipe and its integrated aqueous fit."""
    from prommis.produced_water.extraction.d2ehdtpa_buphen_accounts import (
        CALIBRATED_RANGE,
    )

    candidate = json.loads(
        (REPO_ROOT / "mars_hill/d2_case.json").read_text(encoding="utf-8")
    )
    candidate["design_range"] = (
        CALIBRATED_RANGE
        | candidate["design_range"]
        | {
            "strip_aqueous_to_organic_bounds": candidate[
                "strip_aqueous_to_organic_bounds"
            ],
        }
    )
    return candidate


# --- Balance residual checks ---


RELATIVE_CLOSURE_TOLERANCE = 1e-12


def relative_residual(residual, *terms):
    magnitude = math.fsum(map(abs, terms))
    if not math.isfinite(residual) or not math.isfinite(magnitude):
        return math.inf
    return abs(residual) / magnitude if magnitude else (math.inf if residual else 0.0)


def closure_residuals(rows, *, inventories=None):
    """Return signed closures and relative errors using supplied stream inventories where available."""
    raw = {name: math.fsum(terms) for name, terms in rows.items()}
    inventories = {} if inventories is None else inventories
    return raw, {
        name: relative_residual(raw[name], *inventories.get(name, terms))
        for name, terms in rows.items()
    }


# --- Reagent stock and Engine provenance ---


# Source commits of the public native packages supported by the tutorial.
ENGINE_CONDA_RELEASES = {
    "0.2.0": "52bb717c04ddd1cf4c6464e13ab57bd7b2dc32e7",
    "0.2.1": "bee4ae80054cc9945d45eeaa47087c015d921b5c",
}

ENGINE_COMMITS = {
    "211b37e30d67cb87f6b08ec0c64622a9f5bfb6690385d5a5bddaa298e396b5dc": "548fd08e72346700dc3745ed941b6944d7673f9f",
    "a31ee478b29bc86f45e345d9b9c0c252004e997b84d8dd191c047b56609d9a77": "a30fb90db7e4000efd99affc01570f878714ae40",
    "393e2f0f36e037cba039c5ceb21d6bd2b3786af490a6ba5baeeb33646200a7a1": "80e7ae869f4a82764dc70b4f324f7462a17240b0",
    "e2668bb17d6e3468586802f77b30dc2e8953b38a9b3603cbce02ed9a6ebe5860": "5cb4867fd9e690bff74043a32eaec4a0ec97306d",
    "e904494fbc17fb18837e2d9725a2f685bc484fb03e45db5c56a62d83237efdb3": "d180b2e24f9f71b0cd103eea13fbc307c90904cd",
    "16f8d54caf704d235db6dd093634161c4c1028c96285be44ad247a0ba2f08025": "ce6b4fcbd91d77de638089b1631b0b53b1322fc1",
    "7e7ef16f989913a4618b0eb50a345a71e645fe4d648c2556df9e07ea55663bba": "7316df21d03dc406e235e92d1abf14353a7a2e02",
}


def hcl_stock_fraction():
    return float(
        _row(
            "mars_hill/ligand_prices/revision_prices.csv",
            "component",
            "HCl",
        )["active_mass_fraction"]
    )


HCL_MOLAR_MASS_KG = 0.036461
MASS_KG_PER_MOL = {
    "NaOH": 0.039997,
    "Na2CO3": 0.105988,
    "HCl31": HCL_MOLAR_MASS_KG / 0.31,
}


def installed_engine():
    """Identify a declared wheel or a conda release allowed by the tutorial export."""
    from prommis.produced_water.thermodynamics.reaction_topology import (
        _sha256,
        _verify_wheel,
    )

    distribution = importlib.metadata.distribution("epcsaft")
    direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    if "archive_info" in direct:  # installed from a wheel file
        wheel = Path(unquote(urlparse(direct["url"]).path))
        sha256 = _sha256(wheel)
        if sha256 not in ENGINE_COMMITS:
            raise ValueError(
                f"Installed Engine wheel {wheel} ({sha256}) is not a declared wheel; older "
                "wheels, including epcsaft 1.2.0, lack the (T, P, *controls) equilibrium "
                "callback this code calls"
            )
        return _verify_wheel(wheel, sha256, ENGINE_COMMITS[sha256]) | {
            "identified_by": "wheel sha256"
        }
    version = distribution.version
    # A conda package's direct URL points to its source build directory.
    if (
        distribution.read_text("INSTALLER") or ""
    ).strip() == "conda" and version in ENGINE_CONDA_RELEASES:
        return {
            "filename": f"epcsaft-{version}",
            "version": version,
            "source_commit": ENGINE_CONDA_RELEASES[version],
            "identified_by": "conda release version",
        }
    raise ValueError(
        f"Installed epcsaft {version} needs a wheel declared by SHA-256 or a supported conda release. "
        f"Allowed conda versions: {sorted(ENGINE_CONDA_RELEASES)}"
    )


def _row(path, key, value):
    with (REPO_ROOT / path).open() as stream:
        return next(r for r in csv.DictReader(stream) if r[key] == value)


# --- Process assumptions and D2 extraction builder ---


@functools.cache
def case_assumptions(case):
    """Read the shared cleanup and carbonation process inputs for a case."""
    source = REPO_ROOT / "reference/thermodynamics/carbonation_process_inputs.json"
    inputs = json.loads(source.read_text(encoding="utf-8"))
    return inputs["shared"] | inputs[case]
