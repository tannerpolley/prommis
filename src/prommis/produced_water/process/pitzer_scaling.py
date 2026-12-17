#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Aqueous-only fixed-pH Pitzer speciation and no-precipitation screens."""

import json
import math
from importlib import import_module

from prommis.produced_water.process.preconcentration_screening import ASSAY_CHARGE

BALANCE_LIMIT = 1e-9  # mol per evaluation basis
MASS_BALANCE_LIMIT = 1e-9  # kg per evaluation basis
PH_LIMIT = 1e-6
# The 630-state raffinate replay reached 7.9374 mol/kg water. The rounded
# screening boundary bounds coverage; parameter validity depends on composition.
SCALING_IONIC_STRENGTH_LIMIT_MOL_KG = 8.0

PHASE_REQUIREMENTS = {
    "Gypsum": ("Ca", "SO4"),
    "Anhydrite": ("Ca", "SO4"),
    "Barite": ("Ba", "SO4"),
    "Calcite": ("Ca", "carbon"),
}
_AQUEOUS_SPECIES = {
    "H2O": "H2O",
    "H": "H+",
    "OH": "OH-",
    "CO2": "CO2",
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
# Aqueous Li/Na/Cl/carbonate interactions from Cheng et al. (2013),
# J. Chem. Thermodynamics 67, 74–82, doi:10.1016/j.jct.2013.07.024.
_CARBONATE_INTERACTIONS = """PITZER
-B0
    Li+    CO3-2    0.421037    2.642263    0    -0.00868
-B1
    Li+    CO3-2   -0.78283    51.96328    0    -0.19517
-C0
    Li+    CO3-2   -0.10123    0    0    0
-THETA
    Na+    Li+      0.02016
    Cl-    CO3-2   -0.02
-PSI
    Na+    Li+    Cl-      -0.007416
    Na+    Li+    CO3-2    0.202563
    Cl-    CO3-2  Na+      0.03
    Cl-    CO3-2  Li+      0.135066
"""


class Pitzer:
    """Fixed-pH aqueous speciation using embedded PHREEQC Pitzer data."""

    def __init__(self, sulfate):
        rkt = import_module("reaktoro")

        self.rkt = rkt
        lines = rkt.PhreeqcDatabase.contents("pitzer.dat").splitlines()
        end = lines.index("END")
        lines.insert(end, _CARBONATE_INTERACTIONS)
        database = rkt.PhreeqcDatabase.fromContents("\n".join(lines) + "\n")
        elements = "H O C Na K Mg Ca Sr Ba Li Cl Br B" + (" S" if sulfate else "")
        phase = rkt.AqueousPhase(rkt.speciate(elements))
        phase.set(rkt.ActivityModelPitzer())
        self.system = rkt.ChemicalSystem(database, phase)
        self.elements = [item.symbol() for item in self.system.elements()]
        self.molar_masses = {
            item.name(): float(item.molarMass()) for item in self.system.species()
        }
        self.sulfate = sulfate
        self.specs = rkt.EquilibriumSpecs(self.system)
        self.specs.temperature()
        self.specs.pressure()
        self.specs.pH()
        self.specs.charge()
        self.specs.openTo("Cl-")
        self.solver = rkt.EquilibriumSolver(self.specs)
        options = rkt.EquilibriumOptions()
        options.optima.convergence.tolerance = 1e-11
        self.solver.setOptions(options)

    def evaluate(self, species, pH, temperature_c, pressure_pa):
        rkt = self.rkt
        state = rkt.ChemicalState(self.system)
        state.temperature(temperature_c, "celsius")
        state.pressure(pressure_pa, "Pa")
        for name, amount in species.items():
            state.set(name, amount, "mol")
        before = dict(
            zip(self.elements, map(float, state.elementAmounts()), strict=True)
        )
        initial_mass = math.fsum(
            float(state.speciesAmount(name)) * mw
            for name, mw in self.molar_masses.items()
        )
        input_charge = float(state.charge())
        conditions = rkt.EquilibriumConditions(self.specs)
        conditions.temperature(temperature_c, "celsius")
        conditions.pressure(pressure_pa, "Pa")
        conditions.pH(pH)
        conditions.charge(0.0)
        result = self.solver.solve(state, conditions)
        solver_result = dict(
            succeeded=result.succeeded(),
            iterations=result.iterations(),
            solver_failure_reason=str(result.optima.failure_reason),
        )
        try:
            values = self.properties(state, before, initial_mass, input_charge, pH)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            return solver_result | dict(
                accepted=False, error=f"{type(exc).__name__}: {exc}"
            )
        return (
            values
            | solver_result
            | dict(accepted=solver_result["succeeded"] and not values["failed_checks"])
        )

    def properties(self, state, before, initial_mass, input_charge, pH):
        rkt = self.rkt
        aqueous = rkt.AqueousProps(state)
        props = state.props()
        titrants = {
            e: float(state.equilibrium().titrantAmount(name))
            for e, name in (("H", "H+"), ("Cl", "Cl-"))
        }
        after = dict(
            zip(self.elements, map(float, props.elementAmounts()), strict=True)
        )
        residuals = {
            e: after[e] - (before[e] + titrants.get(e, 0.0)) for e in self.elements
        }
        aw = float(props.speciesActivity("H2O"))
        charge = float(props.charge())
        charge_residual = charge - (input_charge + titrants["H"] - titrants["Cl"])
        achieved_ph = float(aqueous.pH())
        solution_kg = float(props.mass())
        mass_residual = solution_kg - (
            initial_mass
            + titrants["H"] * self.molar_masses["H+"]
            + titrants["Cl"] * self.molar_masses["Cl-"]
        )
        indices = {
            mineral: (
                None
                if not self.sulfate and "SO4" in required
                else float(aqueous.saturationIndex(mineral))
            )
            for mineral, required in PHASE_REQUIREMENTS.items()
        }
        values = dict(
            pH_achieved=achieved_ph,
            water_activity=aw,
            water_kg_per_raw_l=float(aqueous.waterMass()),
            charge_eq_per_raw_l=charge,
            input_charge_eq_per_raw_l=input_charge,
            charge_residual_eq_per_raw_l=charge_residual,
            mass_residual_kg_per_raw_l=mass_residual,
            proton_titrant_mol_per_raw_l=titrants["H"],
            chloride_titrant_mol_per_raw_l=titrants["Cl"],
            max_element_residual_mol_per_raw_l=max(map(abs, residuals.values())),
            **indices,
        )
        finite = all(
            math.isfinite(value) for value in values.values() if value is not None
        )
        checks = {
            "finite": finite,
            "water_activity": 0 < aw <= 1,
            "pH": abs(achieved_ph - pH) <= PH_LIMIT,
            "charge": max(abs(charge), abs(charge_residual)) <= BALANCE_LIMIT,
            "mass_closure": abs(mass_residual) <= MASS_BALANCE_LIMIT,
            "element_closure": values["max_element_residual_mol_per_raw_l"]
            <= BALANCE_LIMIT,
        }
        values = {
            key: value if value is None or math.isfinite(value) else str(value)
            for key, value in values.items()
        }
        ionic_strength = float(aqueous.ionicStrength())
        values["pitzer_applicability"] = {
            "ionic_strength_mol_kg_water": (
                ionic_strength if math.isfinite(ionic_strength) else str(ionic_strength)
            ),
            "max_ionic_strength_mol_kg_water": SCALING_IONIC_STRENGTH_LIMIT_MOL_KG,
            "within_ionic_strength_range": 0
            <= ionic_strength
            <= SCALING_IONIC_STRENGTH_LIMIT_MOL_KG,
        }
        return values | dict(
            failed_checks=[key for key, passed in checks.items() if not passed],
            element_residuals_mol_per_raw_l=json.dumps(residuals, sort_keys=True),
        )


def scaling_state(
    location, mol, *, temperature_c, pressure_pa, carbonate, amount_basis
):
    """Return a local aqueous inventory; absent components remain absent."""
    return dict(
        location=location,
        mol=mol,
        temperature_c=temperature_c,
        pressure_pa=pressure_pa,
        pH=carbonate.ph,
        pH_basis=carbonate.ph_basis,
        carbon_basis=carbonate.carbon,
        amount_basis=amount_basis,
    )


def liquid_scaling_state(location, liquid):
    # One litre of this solution is the Pitzer calculation basis for a flow.
    mol = (
        liquid.mol_h
        if liquid.volume_l_h is None
        else {e: n / liquid.volume_l_h for e, n in liquid.mol_h.items()}
    )
    basis = (
        "mol per litre of local solution"
        if liquid.volume_l_h is not None
        else "mol per hour"
    )
    return scaling_state(
        location,
        mol,
        temperature_c=liquid.temperature_c,
        pressure_pa=liquid.pressure_pa,
        carbonate=liquid.carbonate,
        amount_basis=basis,
    ) | {
        "closure_only_analytes": liquid.closure_only_analytes,
        "component_charge": liquid.component_charge,
        "charge_basis": liquid.charge_basis,
    }


class ScalingScreen:
    """Evaluate shared phase requirements on bulk and equipment limiting states."""

    def __init__(self):
        self.models = {}

    def _model(self, sulfate):
        if sulfate not in self.models:
            self.models[sulfate] = Pitzer(sulfate)
        return self.models[sulfate]

    def evaluate(self, state):
        mol = state["mol"]
        carbon_species = {"dic": "CO2", "closed_hco3": "HCO3"}.get(
            state["carbon_basis"]
        )
        carbon = mol.get(carbon_species)
        if carbon_species == "CO2" and carbon is not None:
            carbon += mol.get("HCO3", 0.0)
        inventory = mol | {"carbon": carbon}
        closure_only = state.get("closure_only_analytes", {})
        gaps = [q for q in ("temperature_c", "pressure_pa", "pH") if state[q] is None]
        if not mol.get("H2O"):
            gaps.append("solvent water")
        phases = {}
        for phase, required in PHASE_REQUIREMENTS.items():
            missing = [q for q in required if inventory.get(q) is None]
            analytes = (
                "HCO3" if q == "carbon" and carbon_species == "HCO3" else q
                for q in required
            )
            unquantified = {q: closure_only[q] for q in analytes if q in closure_only}
            if unquantified:
                phases[phase] = {
                    "state": "data_limited",
                    "si": None,
                    "missing": gaps + missing,
                    "closure_only_analytes": unquantified,
                }
            elif any(inventory.get(q) == 0 for q in required):
                phases[phase] = {
                    "state": "below_saturation",
                    "si": None,
                    "reason": "Zero reactant; SI tends to -inf",
                }
            elif missing or gaps:
                phases[phase] = {
                    "state": "data_limited",
                    "si": None,
                    "missing": gaps + missing,
                }
        to_evaluate = PHASE_REQUIREMENTS.keys() - phases.keys()
        diagnostics = None
        if to_evaluate:
            try:
                # When DIC is selected, CO2 is the total-C balance after represented HCO3.
                carbon_inputs = (
                    {"CO2", "HCO3"} if carbon_species == "CO2" else {carbon_species}
                )
                species = {
                    _AQUEOUS_SPECIES[e]: n
                    for e, n in mol.items()
                    if n is not None
                    and n > 0
                    and e in _AQUEOUS_SPECIES
                    and (e not in {"CO2", "HCO3"} or e in carbon_inputs)
                }
                diagnostics = self._model(mol.get("SO4") is not None).evaluate(
                    species,
                    state["pH"],
                    state["temperature_c"],
                    state["pressure_pa"],
                )
                diagnostics["unsupported_components"] = sorted(
                    mol.keys() - _AQUEOUS_SPECIES.keys()
                )
                diagnostics["projected_charge_eq"] = math.fsum(
                    state.get("component_charge", ASSAY_CHARGE)[e] * n
                    for e, n in mol.items()
                    if _AQUEOUS_SPECIES.get(e) in species
                )
            except ModuleNotFoundError as exc:
                if exc.name != "reaktoro":
                    raise
                diagnostics = {
                    "accepted": False,
                    "disposition": "missing_dependency",
                    "reason": "Install optional Reaktoro 2.13",
                }
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                diagnostics = {
                    "accepted": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            applicability = diagnostics.get("pitzer_applicability")
            for phase in PHASE_REQUIREMENTS:
                if phase not in to_evaluate:
                    continue
                if (
                    applicability is not None
                    and not applicability["within_ionic_strength_range"]
                ):
                    phases[phase] = {
                        "state": "data_limited",
                        "si": None,
                        "reason": "Ionic strength outside Pitzer screening coverage",
                    }
                    continue
                si = diagnostics.get(phase)
                status = "data_limited"
                if (
                    diagnostics["accepted"]
                    and isinstance(si, (int, float))
                    and math.isfinite(si)
                ):
                    status = "blocked" if si >= 0 else "below_saturation"
                phases[phase] = {"state": status, "si": si}
        # The extracted kernel retains the audit keys. Here values refer to amount_basis.
        return state | {
            "phases": phases,
            "diagnostics": diagnostics,
            "diagnostic_amount_basis": state["amount_basis"],
        }

    def stage(self, *, bulk, limiting=()):
        results = [self.evaluate(state) for state in (*bulk, *limiting)]
        return _scaling_result(results, limiting)


def _merge_findings(derived, supplied):
    """Keep one finding per location and mineral, including screen diagnostics."""
    findings = {}
    for item in (*derived, *supplied):
        phase = item.get("phase")
        key = (item["location"], phase, None if phase else item.get("reason"))
        findings.setdefault(key, {}).update(item)
    return list(findings.values())


def _scaling_result(results, limiting, *, bulk=(), unresolved=(), blocked=()):
    blocks = [
        {"location": result["location"], "phase": phase, "si": check["si"]}
        for result in results
        for phase, check in result["phases"].items()
        if check["state"] == "blocked"
    ]
    gaps = [
        {"location": result["location"], "phase": phase}
        for result in results
        for phase, check in result["phases"].items()
        if check["state"] == "data_limited"
    ]
    evaluated = {result["location"] for result in results if result["phases"]}
    for state in (*bulk, *limiting):
        if state["location"] not in evaluated:
            gaps.append(
                {"location": state["location"], "reason": "Missing scaling state"}
            )
    if not limiting:
        gaps.append(
            {
                "location": "equipment limit",
                "reason": "No specified local limiting state",
            }
        )
    gaps = _merge_findings(gaps, unresolved)
    blocks = _merge_findings(blocks, blocked)
    return {
        "disposition": (
            "blocked" if blocks else "data_limited" if gaps else "below_saturation"
        ),
        "states": results,
        "blocks": blocks,
        "unresolved": gaps,
    }


def screen_stage(screen, *, bulk, limiting):
    """Apply the same unrounded saturation criterion to an injected screen."""
    result = screen.stage(bulk=bulk, limiting=limiting)
    if type(screen) is ScalingScreen:
        return result
    states = []
    for state in result["states"]:
        phases = {}
        for mineral, check in state["phases"].items():
            status = check.get("status", check.get("state"))
            si = check.get("si")
            if status == "zero_reactant" or (
                status == "below_saturation"
                and si is None
                and check.get("reason") == "zero_reactant"
            ):
                check = check | {"state": "below_saturation", "si": None}
            elif (
                status in ("resolved", "ok", "success", "blocked", "below_saturation")
                and si is not None
                and math.isfinite(si)
            ):
                check = check | {"state": "blocked" if si >= 0 else "below_saturation"}
            else:
                check = check | {"state": "data_limited"}
            phases[mineral] = check
        states.append(state | {"phases": phases})
    summary = _scaling_result(
        states,
        limiting,
        bulk=bulk,
        unresolved=result["unresolved"],
        blocked=result["blocks"],
    )
    return result | summary
