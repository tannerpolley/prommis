#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Pitzer speciation and mineral equilibria for fixed-dose produced-water softening."""

from functools import lru_cache
from importlib import import_module

from scipy.optimize import brentq

from prommis.produced_water.paths import REPO_ROOT


class SofteningEquilibrium:
    """Reaktoro inputs for the softening reactors and cake-wash balances."""

    PHASES = (
        "Brucite",
        "Calcite",
        "Portlandite",
        "Strontianite",
        "Witherite",
        "Celestite",
        "Barite",
        "Gypsum",
        "Anhydrite",
        "Halite",
        "Pirssonite",
        "Gaylussite",
        "Li2CO3",
    )
    ION = {
        "Na": "Na+",
        "K": "K+",
        "Mg": "Mg+2",
        "Ca": "Ca+2",
        "Sr": "Sr+2",
        "Ba": "Ba+2",
        "Li": "Li+",
        "Cl": "Cl-",
        "Br": "Br-",
        "SO4": "SO4-2",
        "B": "B(OH)3",
        "HCO3": "HCO3-",
    }
    REAGENT = {
        "NaOH": {"Na+": 1, "OH-": 1},
        "Na2CO3": {"Na+": 2, "CO3-2": 1},
        "HCl": {"H+": 1, "Cl-": 1},
    }
    REAGENT_ELEMENTS = {
        "NaOH": {"Na": 1, "O": 1, "H": 1},
        "Na2CO3": {"Na": 2, "C": 1, "O": 3},
        "HCl": {"H": 1, "Cl": 1},
    }
    CLOSURE_MOL = 1e-9

    def __init__(self):
        self.rkt = import_module("reaktoro")
        self.db = _database(self.rkt)

    def system(self):
        aqueous = self.rkt.AqueousPhase(
            self.rkt.speciate("H O C Na K Mg Ca Sr Ba Li Cl Br S B")
        )
        aqueous.set(self.rkt.ActivityModelPitzer())
        system = self.rkt.ChemicalSystem(
            self.db, aqueous, *(self.rkt.MineralPhase(n) for n in self.PHASES)
        )
        return system, self.rkt.EquilibriumSolver(system)

    def state(self, system, water_kg, mol):
        state = self.rkt.ChemicalState(system)
        state.temperature(25.0, "celsius")
        state.pressure(1.0, "atm")
        state.set("H2O", water_kg, "kg")
        for key, amount in mol.items():
            if amount:
                state.set(self.ION.get(key, key), amount, "mol")
        return state

    @staticmethod
    def elements(system, vector):
        return {
            e.symbol(): float(v) for e, v in zip(system.elements(), vector, strict=True)
        }

    def dosed(self, solver, state, reagent, amount):
        trial = self.rkt.ChemicalState(state)
        for species, nu in self.REAGENT[reagent].items():
            trial.add(species, nu * amount, "mol")
        if not solver.solve(trial).succeeded():
            raise RuntimeError(
                f"Reaktoro equilibrium did not converge after adding {amount:g} mol {reagent}"
            )
        return trial

    def to_ph(self, solver, state, target, upper):
        def miss(amount):
            return (
                float(
                    self.rkt.AqueousProps(self.dosed(solver, state, "HCl", amount)).pH()
                )
                - target
            )

        dose = brentq(miss, 0.0, upper, xtol=1e-13, rtol=1e-12)
        return dose, self.dosed(solver, state, "HCl", dose)

    def record(self, system, state):
        props = self.rkt.ChemicalProps(state)
        phase = props.phaseProps("AqueousPhase")
        solids = {n: float(state.speciesAmount(n)) for n in self.PHASES}
        return {
            "pH": float(self.rkt.AqueousProps(state).pH()),
            "aq": self.elements(system, props.elementAmountsInPhase("AqueousPhase")),
            "solids_mol": {n: amount for n, amount in solids.items() if amount > 1e-12},
            "liquor_kg": float(phase.mass()),
            "liquor_l": float(phase.volume()) * 1000,
            "charge_mol": float(props.chargeInPhase("AqueousPhase")),
        }

    @staticmethod
    def strip(state, phases):
        for name in phases:
            state.setSpeciesAmount(name, 0.0, "mol")


@lru_cache(maxsize=1)
def _database(reaktoro):
    db = reaktoro.PhreeqcDatabase
    lines = db.contents("pitzer.dat").splitlines()
    extension = (REPO_ROOT / "hbta_topo/li2co3_pitzer_extension.dat").read_text(
        encoding="utf-8"
    )
    end = next(i for i, line in enumerate(lines) if line.strip() == "END")
    lines.insert(end, extension.strip())
    source = db.contents("phreeqc.dat").splitlines()
    minerals = []
    for name in ("Strontianite", "Witherite"):
        start = next(i for i, line in enumerate(source) if line.strip() == name)
        end = start + 1
        while source[end].startswith(("\t", " ")):
            end += 1
        minerals.extend(source[start:end])
    phases = next(i for i, line in enumerate(lines) if line.strip() == "PHASES")
    lines[phases + 1 : phases + 1] = minerals
    return db.fromContents("\n".join(lines) + "\n")
