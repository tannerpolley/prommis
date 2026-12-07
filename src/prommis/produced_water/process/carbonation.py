#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Lithium carbonate solid–liquid equilibrium."""

import json
from functools import cache

from pyomo.environ import value

try:
    from epcsaft import Mixture
except ModuleNotFoundError as exc:
    if exc.name != "epcsaft":
        raise
    raise ModuleNotFoundError(
        "Install the lithium tutorial environment (lithium_setup.md)."
    ) from exc
try:
    from epcsaft import equilibrium as eq
except ModuleNotFoundError as exc:
    if exc.name != "epcsaft":
        raise
    raise ModuleNotFoundError(
        "Install the lithium tutorial environment (lithium_setup.md)."
    ) from exc
try:
    from epcsaft_pse import EpcsaftBlock
except ModuleNotFoundError as exc:
    if exc.name not in {"epcsaft", "epcsaft_pse"}:
        raise
    raise ModuleNotFoundError(
        "Install the lithium tutorial environment (lithium_setup.md)."
    ) from exc

from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.thermodynamics import li2co3_solubility as sle

RESULTS = REPO_ROOT / "thermodynamics"
ASSUMPTIONS = json.loads(
    (REPO_ROOT / "reference/thermodynamics/li2co3_carbonation.json").read_text()
)
PRESSURE_PA = 1e5  # Wang and the sweep
EXCESS_CARBONATE_MOL_KG = sle.EXCESS_CARBONATE_MOL_KG
FEED_LI2CO3_MOL_KG = sle.LI2CO3_FEED_MOL_KG
MAX_NACL_MOL_KG = (
    6.0  # Last 0.1 mol/kg grid point below halite saturation at 343.15 K in.
)


def fit_filename(assumptions):
    return assumptions.get("carbonation_fit", ASSUMPTIONS["carbonation_fit"])


@cache
def _model(filename):
    record = json.loads((RESULTS / filename).read_text())
    values = record["parameter_values"]
    li_pair = values.get("k_Li_CO3", record.get("fixed_k_Li_CO3") or 0.0)
    params = sle.parameters(
        lithium_carbonate_pair=li_pair, sodium_carbonate_pair=values["k_Na_CO3"]
    )
    slope = values.get("b_K", record.get("fixed_b_K", sle.LI2CO3_B))
    return Mixture(params), sle.solid(sle.LI2CO3, sle.li2co3_law(values["a"], slope))


def solid_amount_block(nacl_mol_kg, temperature_k, assumptions):
    """EpcsaftBlock returning the Li2CO3 solid amount (mol/kg water) at the NaCl molality."""
    # Feed amounts are per kg water. Holding excess carbonate and total Li2CO3
    # fixed lets the solid amount determine the saturated dissolved Li2CO3.
    model, solid = _model(fit_filename(assumptions))
    excess, li2co3 = EXCESS_CARBONATE_MOL_KG, sle.LI2CO3_FEED_MOL_KG
    return EpcsaftBlock(
        mode="equilibrium",
        model=model,
        problem=sle.problem(
            temperature_k, PRESSURE_PA, value(nacl_mol_kg), excess, [solid]
        ),
        state={"temperature": temperature_k, "pressure": PRESSURE_PA},
        feed_controls=[nacl_mol_kg],
        feed_offset=(
            1 / model.parameters.molar_masses[0],
            2 * li2co3,
            2 * excess,
            0.0,
            excess + li2co3,
        ),
        feed_matrix=[[0.0], [0.0], [1.0], [1.0], [0.0]],
        continuation=eq.Continuation(
            initial_step=0.25, minimum_step=1 / 64, max_steps=64, max_retries_per_step=4
        ),
        identity_component=0,
        minimum_gap=0.0,
        # NaCl enters as a neutral pair, so the affine feed map closes charge.
        _allow_uneliminated_charge=True,
        outputs={("solid_amount", sle.LI2CO3): None},
    )
