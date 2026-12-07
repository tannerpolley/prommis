#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""unsoftened MS-2 option: strict reactive stages and one-cycle reagent/loss accounts."""

import json

from prommis.produced_water.paths import REPO_ROOT
from prommis.produced_water.thermodynamics import d2ehdtpa_buphen_reactions as rc

ANALYSIS = REPO_ROOT / "d2ehdtpa_buphen"

BASIS = json.loads((ANALYSIS / "inputs/stage2_basis.json").read_text())

MASSES = json.loads((ANALYSIS / "inputs/reaction_basis.json").read_text())[
    "molar_masses_kg_mol"
]

BUPHEN_ORGANIC_AQUEOUS_PARTITION = 1.4e4

HISTORICAL_OCTANOL_FRACTIONS = {
    k: BASIS[k]["vol_fraction"] for k in ("octanol_1", "octanol_2")
}

MOLAR_MASS_KG_MOL = {"BuPhen": 0.29242, "D2EHDTPA": 0.35456, "dodecane": 0.17033484}


class OutsideDomain(ValueError):
    """A design or feed outside the fixed design domain."""


def site_supply(
    buphen, S, v, stage_count, *, site_basis_li_mol_l=None, design_range=None
):
    """The fixed design domain and site supply, also used by the generic simulation."""
    basis = (
        BASIS["site_basis_li_mol_L"]
        if site_basis_li_mol_l is None
        else site_basis_li_mol_l
    )
    sites = S * basis / v
    if design_range is not None:
        valid = all(
            lo <= x <= hi
            for x, (lo, hi) in zip(
                (buphen, S, v, sites),
                (
                    *(design_range["bounds"][k] for k in ("B", "S", "O_A")),
                    design_range["sites_mol_l"],
                ),
                strict=True,
            )
        )
        if not valid or stage_count not in design_range["stages"]:
            raise OutsideDomain(
                f"Outside explicit design range: B={buphen}, S={S}, O/A={v}, N={stage_count}, A={sites}"
            )
        return sites
    if not (
        0.25 <= buphen <= 1
        and 0.9 <= S <= 1.5
        and 0.5 <= v <= 2
        and 0.020 <= sites <= 0.060
        and stage_count in BASIS["stage_counts"]
    ):
        raise OutsideDomain(
            f"Outside #188 domain: B={buphen}, S={S}, O/A={v}, N={stage_count}, A={sites}"
        )
    return sites


def separated_losses(
    raffinate,
    strip,
    free_b_concentration,
    entrained,
    *,
    modifier_fractions=HISTORICAL_OCTANOL_FRACTIONS,
    aqueous_volume=1.0,
    buphen_partition=BUPHEN_ORGANIC_AQUEOUS_PARTITION,
    octanol_dissolution_fraction=1.0,
):
    """Losses in kg/raw L from the actual separated species and nominal diluent formulation."""
    masses = MOLAR_MASS_KG_MOL
    lost = {s: (raffinate[s] if s in raffinate else 0.0) + n for s, n in strip.items()}
    losses = {
        "BuPhen_dissolution": aqueous_volume
        * free_b_concentration
        / buphen_partition
        * masses["BuPhen"],
        "BuPhen_entrainment": sum(
            rc.MOIETIES["B"].get(s, 0) * n for s, n in lost.items()
        )
        * masses["BuPhen"],
        "D2EHDTPA_entrainment": sum(
            rc.MOIETIES["A"].get(s, int(s == "ha")) * n for s, n in lost.items()
        )
        * masses["D2EHDTPA"],
        "diluent": (1 - sum(modifier_fractions.values()))
        * lost["diluent"]
        * masses["dodecane"],
    }
    for k in ("octanol_1", "octanol_2"):
        row = BASIS[k]
        losses[k + "_dissolution"] = (
            aqueous_volume
            * row["pure_water_solubility_kg_m3"]
            * octanol_dissolution_fraction
            / 1000
        )
        losses[k + "_entrainment"] = (
            entrained * modifier_fractions[k] * row["density_kg_L"]
        )
    return losses | {
        f"octanol_{key}": sum(losses[k + "_" + key] for k in ("octanol_1", "octanol_2"))
        for key in ("dissolution", "entrainment")
    }
