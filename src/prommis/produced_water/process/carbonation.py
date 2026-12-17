#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Retained ePC-SAFT fit and applicability reporting for Li2CO3 carbonation."""

import json
from dataclasses import replace
from functools import cache

from pyomo.environ import value

from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.process.routes import (
    DomainCheck,
    MaterialApplicabilityError,
    RouteApplicability,
)

RESULTS = REPO_ROOT / "thermodynamics"
ASSUMPTIONS = json.loads(
    (REPO_ROOT / "reference/thermodynamics/li2co3_carbonation.json").read_text()
)
PRESSURE_PA = 1e5  # Wang and the sweep


def backend():
    """Load the optional property tools only when building the carbonation circuit."""
    try:
        import epcsaft_pse
    except ModuleNotFoundError as exc:
        package = (exc.name or "").partition(".")[0]
        if package not in {"epcsaft", "epcsaft_pse"}:
            raise
        raise ModuleNotFoundError(
            "Carbonation requires the optional epcsaft and epcsaft-pse packages "
            "(see lithium_setup.md).",
            name=package,
        ) from exc
    return epcsaft_pse


def assessment_for(fs):
    """Keep standalone carbonation refusals on the same basis as connected runs."""
    return getattr(fs.model(), "carbonation_applicability", None) or RouteApplicability(
        "carbonation", "supplied concentrate", "inside_domain"
    )


def check_salt_domain(salt, assessment, basis):
    """Report the shared salt admission limit on the route's applicability record."""
    properties = backend()
    check = DomainCheck(
        "nacl_equivalent",
        value(salt),
        0,
        properties.MAX_NACL_MOL_KG,
        "mol/kg water",
        basis,
    )
    try:
        properties.check_salt_domain(salt, basis)
    except ValueError as error:
        assessment = assessment or RouteApplicability(
            "carbonation", basis, "inside_domain"
        )
        raise MaterialApplicabilityError(
            replace(assessment, checks=(*assessment.checks, check)).refusal(
                "carbonation",
                "carbonation_nacl_outside_domain",
                actual=check.value,
                units=check.unit,
                basis=basis,
                limit=(check.lower, check.upper),
                evidence=(ASSUMPTIONS["carbonation_fit"],),
            )
        ) from error
    return check


def fit_filename(assumptions):
    return assumptions.get("carbonation_fit", ASSUMPTIONS["carbonation_fit"])


@cache
def fitted_model(filename):
    """Return the retained mixture and solid law for the carbonation temperature."""
    # pylint: disable-next=import-error
    from epcsaft import Mixture

    from prommis.produced_water.thermodynamics import li2co3_solubility as sle

    record = json.loads((RESULTS / filename).read_text())
    values = record["parameter_values"]
    li_pair = values.get("k_Li_CO3", record.get("fixed_k_Li_CO3") or 0.0)
    params = sle.parameters(
        lithium_carbonate_pair=li_pair, sodium_carbonate_pair=values["k_Na_CO3"]
    )
    slope = values.get("b_K", record.get("fixed_b_K", sle.LI2CO3_B))
    return Mixture(params), sle.solid(sle.LI2CO3, sle.li2co3_law(values["a"], slope))
