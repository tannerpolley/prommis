#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Countercurrent PrOMMiS SolventExtraction stages on the chemistry's declared species and balances.

Flows are mol/h at 1 L/h of the chemistry's nominal aqueous feed: raw brine in extraction-only scope and
washed feed in full-process scope, so each flow equals today's mol per nominal litre. The Engine record
is affine in those amounts, so the basis is never rescaled inside the stages.
"""

import math
from functools import partial

from pyomo.environ import Expression, Param, units, value

from prommis.produced_water.process import design as references
from prommis.produced_water.process import feeds as records
from prommis.solvent_extraction import epcsaft

EXTRACTION_WALL_SECONDS = epcsaft.EXTRACTION_WALL_SECONDS
UNITS = epcsaft.UNITS
Chemistry = epcsaft.Chemistry
MolarFlowParameters = epcsaft.MolarFlowParameters
MolarFlowParametersData = epcsaft.MolarFlowParametersData
MolarFlowState = epcsaft.MolarFlowState
MolarFlowStateData = epcsaft.MolarFlowStateData
ExtentReactions = epcsaft.ExtentReactions
ExtentReactionsData = epcsaft.ExtentReactionsData
ExtentReactionBlock = epcsaft.ExtentReactionBlock
ExtentReactionBlockData = epcsaft.ExtentReactionBlockData
EpcsaftExtractionReactions = epcsaft.EpcsaftExtractionReactions
EpcsaftExtractionReactionsData = epcsaft.EpcsaftExtractionReactionsData
EpcsaftExtractionReactionBlock = epcsaft.EpcsaftExtractionReactionBlock
EpcsaftExtractionReactionBlockData = epcsaft.EpcsaftExtractionReactionBlockData
SolventExtractionScaler = epcsaft.SolventExtractionScaler
initialize = epcsaft.initialize
configure_asl = epcsaft.configure_asl
solved_values = epcsaft.solved_values


def _entrainment(
    unit, flows, parameters, feeds, stages, incoming, *, loss, water_basis
):
    fs = unit.flowsheet()
    last = stages.last()
    organic = fs.organic_properties.component_list
    scale = feeds["water"] / water_basis if water_basis is not None else 1.0
    fs.raffinate_entrained_fraction = Expression(expr=scale * loss / feeds["diluent"])
    fs.raffinate_entrained_organic = Expression(
        organic,
        rule=lambda _, s: fs.raffinate_entrained_fraction * flows[last, s],
    )
    if last > 1:
        for s in organic:
            balance = unit.organic_material_balance[0, last - 1, s]
            balance.set_value(
                balance.body
                - fs.raffinate_entrained_organic[s] * units.mol / units.hour
                == balance.lower
            )

    def effective(k, s):
        amount = incoming(k, s)
        if s in parameters and k < last:
            return amount * (1 - fs.raffinate_entrained_fraction)
        if s in organic and k == last - 1:
            return amount - fs.raffinate_entrained_organic[s]
        return amount

    return effective


def build_stages(
    chemistry,
    aqueous_feed,
    organic_feed,
    stages,
    *,
    model=None,
    maximum_stages=5,
    raffinate_diluent_loss=0.0,
    raffinate_water_basis=None,
    first_order=False,
    profiles=None,
):
    """Aqueous flows forward from stage 1, organic backward from stage N; Engine outlets close each stage."""
    if not math.isfinite(raffinate_diluent_loss) or raffinate_diluent_loss < 0:
        raise ValueError("Raffinate diluent loss must be finite and nonnegative")
    model = epcsaft.build_stages(
        chemistry,
        aqueous_feed,
        organic_feed,
        stages,
        model=model,
        maximum_stages=maximum_stages,
        case=records.Case(),
        entrainment=(
            partial(
                _entrainment,
                loss=raffinate_diluent_loss,
                water_basis=raffinate_water_basis,
            )
            if raffinate_diluent_loss
            else None
        ),
        first_order=first_order,
        profiles=profiles,
    )
    model.fs.washed_feed_l_per_raw_l = Param(initialize=1.0, mutable=True)
    return model


def solve(
    model,
    directory,
    *,
    wall_seconds=EXTRACTION_WALL_SECONDS,
    hessian="exact",
    max_iterations=50,
):
    """Run IPOPT once on the model scaled by the IDAES suffixes."""
    previous = model.case.solution
    try:
        return epcsaft.solve(
            model,
            directory,
            closure_tolerance=references.RELATIVE_CLOSURE_TOLERANCE,
            throughput_normalization=value(model.fs.washed_feed_l_per_raw_l),
            wall_seconds=wall_seconds,
            hessian=hessian,
            max_iterations=max_iterations,
        )
    finally:
        # Keep the carbon diagnostic on a returned IPOPT point even if optimality failed.
        result = model.case.solution
        if result is not previous and result.get("kkt") is not None:
            carbon = model.find_component("fs.neutral_projection.mapping[C]")
            if carbon is not None:
                result["neutral_projection_C_residual_mol_per_raw_l"] = value(
                    carbon.body - carbon.lower
                )
