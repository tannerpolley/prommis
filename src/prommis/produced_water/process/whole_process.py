#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Connect a recovery liquor to shared cleanup, concentration and carbonation."""

import math

from pyomo.environ import is_fixed, value
from pyomo.network import Arc as Arc

from idaes.models.unit_models import Mixer as Mixer
from idaes.models.unit_models import Separator as Separator
from idaes.models.unit_models import Translator as Translator

from prommis.produced_water.process import cleanup_and_evaporation
from prommis.produced_water.process import strip_and_carbonation as downstream
from prommis.produced_water.process.liquor_properties import CATION_CHARGES
from prommis.solvent_extraction.solvent_extraction import (
    SolventExtraction as SolventExtraction,
)

# The developer walkthrough supplies the strip and regeneration constructors here.


__all__ = [
    "Arc",
    "Mixer",
    "Separator",
    "SolventExtraction",
    "Translator",
    "connect_cleanup",
]


def connect_cleanup(fs, recovery, assumptions):
    """Translate hourly amounts to the cleanup units' per-raw-litre basis."""
    liquor = recovery.liquor
    species = liquor.species_mol_h
    optional = (*cleanup_and_evaporation.HARDNESS, "C")
    supported = {"Li", "Na", "Cl", "H", *optional}
    missing = {"Li", "Na", "Cl", "H"} - species.keys()
    missing.update(
        key
        for key in optional
        if key not in species and key not in liquor.absent_species
    )
    unsupported = {
        key
        for key in species.keys() - supported
        if not is_fixed(species[key]) or value(species[key]) != 0
    }
    if missing or unsupported:
        raise ValueError(
            f"Cleanup liquor mapping has missing species {sorted(missing)} "
            f"and unsupported species without a fixed zero flow {sorted(unsupported)}"
        )
    amounts = {
        key: species.get(key, 0) / liquor.raw_l_h
        for key in cleanup_and_evaporation.SPECIES
        if key != "H2O"
    }
    # The existing neutralization model infers free acid on this chloride liquor basis.
    equivalents = amounts["Cl"] - sum(
        CATION_CHARGES[key] * amounts[key] for key in CATION_CHARGES
    )
    if not math.isclose(
        value(equivalents),
        value(species["H"]) / liquor.raw_l_h,
        rel_tol=1e-8,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Cleanup requires free H to agree with chloride minus metal equivalents"
        )
    amounts["H2O"] = liquor.water_mol_h / liquor.raw_l_h
    cleanup_and_evaporation.connect_cleanup_and_evaporation(fs, amounts, assumptions)
    initial = recovery.carbonation_start
    downstream.connect(fs, assumptions, initial)
    concentrate = fs.concentration.concentrate_state[0].flow_mol_comp
    for e, n in fs.carbonation.mixer.concentrate_state[0].flow_mol_comp.items():
        n.set_value(value(concentrate[e]))
    downstream.initialize(fs, initial, assumptions["mother_recycle"])
    if recovery.connect_return is not None:
        purge = fs.carbonation.splitter.purge_state[0].flow_mol_comp
        recovery.connect_return({e: value(n) for e, n in purge.items()})
    if fs.component("mother_liquor_return") is not None:
        downstream.split(fs)
