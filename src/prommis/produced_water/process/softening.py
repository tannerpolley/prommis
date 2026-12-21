#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Whole-water precipitation, cake washing and water-service accounting per raw litre."""

import math
from importlib import import_module

from pyomo.core.expr.visitor import identify_variables
from pyomo.environ import ConcreteModel, Constraint, Set, Var
from pyomo.environ import units as u
from pyomo.environ import value
from pyomo.repn import generate_standard_repn
from pyomo.util.check_units import assert_units_consistent

from idaes.core import FlowsheetBlock, MaterialFlowBasis, MomentumBalanceType
from idaes.models.unit_models import Mixer, Separator
from idaes.models.unit_models.mixer import MixingType, MomentumMixingType
from idaes.models.unit_models.separator import EnergySplittingType, SplittingType

import numpy as np

from prommis.produced_water.process.design import MASS_KG_PER_MOL
from prommis.produced_water.process.preconcentration_screening import (
    CLOSURE_RTOL,
    CarbonateBasis,
    FeedHandoff,
    Liquid,
    charge_record,
)
from prommis.produced_water.process.waters import (
    MOLAR_MASS,
    PROCESS_PH,
    BrineFeed,
    charge_closure,
)
from prommis.produced_water.thermodynamics.softening_equilibrium import (
    SofteningEquilibrium as _SofteningEquilibrium,
)


def components(ps, elements):
    """Analytical H is distinct from free H+; the negative branch is OH minus water."""
    species = {
        "H": "H+",
        "H2O": "H2O",
        "C": "CO3-2",
        "B": "B(OH)4-",
        "S": "SO4-2",
        **{e: ps.ION[e] for e in elements if e not in ("H", "O", "C", "B", "S")},
    }
    matrix = np.array(
        [
            [ps.db.species(s).elements().coefficient(e) for s in species.values()]
            for e in elements
        ]
    )
    amounts = dict(
        zip(
            species,
            map(float, np.linalg.solve(matrix, list(elements.values()))),
            strict=True,
        )
    )
    amounts["OH"] = max(-amounts["H"], 0.0)
    amounts["H"] = max(amounts["H"], 0.0)
    amounts["H2O"] -= amounts["OH"]
    return amounts, species | {"OH": "OH-"}


def _reactive_properties(species, masses, charges):
    properties = import_module("watertap.property_models.multicomp_aq_sol_prop_pack")
    return properties.MCASParameterBlock(
        solute_list=[s for s in species if s != "H2O"],
        mw_data=masses,
        charge={s: charges[s] for s in species if s != "H2O"},
        material_flow_basis=MaterialFlowBasis.molar,
    )


def inherent_reaction(p):
    p._has_inherent_reactions = True
    p.inherent_reaction_idx = Set(initialize=["H_OH"])
    p.inherent_reaction_stoichiometry = {
        ("H_OH", "Liq", j): {"H": -1, "OH": -1, "H2O": 1}.get(j, 0.0)
        for j in p.component_list
    }


def set_state(state, amounts, density):
    for j in state.params.component_list:
        state.flow_mol_phase_comp["Liq", j].fix(amounts.get(j, 0.0) / 3600)
    state.temperature.fix(298.15)
    state.pressure.fix(101325)
    state.dens_mass_phase["Liq"].fix(density)
    state.eq_dens_mass_phase["Liq"].deactivate()
    state.flow_vol_phase["Liq"].unfix()


def evaluate(block):
    """Evaluate square scalar unit/property equations; fixed Reaktoro balances retain their residuals."""
    equations = list(block.component_data_objects(Constraint, active=True))
    while True:
        changed = False
        for c in equations:
            variables = list(identify_variables(c.body, include_fixed=False))
            if c.equality and len(variables) == 1:
                repn = generate_standard_repn(c.body - c.lower)
                if not repn.is_linear():
                    raise RuntimeError(
                        f"Nonlinear fixed-state property equation: {c.name}"
                    )
                variables[0].fix(-repn.constant / repn.linear_coefs[0])
                changed = True
        if not changed:
            break
    remaining = [v.name for v in block.component_data_objects(Var) if not v.fixed]
    if remaining:
        raise RuntimeError(f"Unspecified fixed-state unit quantities: {remaining}")


class _SofteningUnits:
    """One raw L/h; equilibrium chemistry stays in ps, wash operations read native unit outlets."""

    def __init__(self, ps, initial, model=None):
        self.ps = ps
        self.model = model if model is not None else ConcreteModel()
        self.model.fs = FlowsheetBlock(dynamic=False)
        _, self.species = components(ps, initial)
        self.mass = {
            j: float(ps.db.species(s).molarMass()) for j, s in self.species.items()
        }
        self.charge = {j: ps.db.species(s).charge() for j, s in self.species.items()}
        self.model.fs.properties = _reactive_properties(
            self.species, self.mass, self.charge
        )
        inherent_reaction(self.model.fs.properties)
        self.stages = []
        self.cakes = {}

    def amounts(self, state):
        return {j: value(n) * 3600 for (_, j), n in state.flow_mol_phase_comp.items()}

    def stage(
        self,
        name,
        before,
        after,
        reagent,
        dose,
        moisture,
        washes,
        actual_water,
    ):
        reactors = import_module("watertap.unit_models.stoichiometric_reactor")

        ps, fs = self.ps, self.model.fs
        incoming, _ = components(ps, before["aq"])
        liquid, _ = components(ps, after["aq"])

        def coefficients(elements):
            return components(ps, {e: elements.coefficient(e) for e in before["aq"]})[0]

        precipitates = {
            p: {
                "mw": float(ps.db.species(p).molarMass()) * u.kg / u.mol,
                "precipitation_stoichiometric": coefficients(
                    ps.db.species(p).elements()
                ),
            }
            for p in after["solids_mol"]
        }
        reagent_stoich = {
            dict((s, j) for j, s in self.species.items())[s]: n
            for s, n in ps.REAGENT[reagent].items()
        }
        fs.add_component(
            name,
            reactors.StoichiometricReactor(
                property_package=fs.properties,
                reagent={
                    reagent: {
                        "mw": sum(self.mass[j] * n for j, n in reagent_stoich.items())
                        * u.kg
                        / u.mol,
                        "density_reagent": 1000 * u.kg / u.m**3,
                        "dissolution_stoichiometric": reagent_stoich,
                    }
                },
                precipitate=precipitates,
                momentum_balance_type=MomentumBalanceType.none,
            ),
        )
        unit = getattr(fs, name)
        rho_in = before["liquor_kg"] / (before["liquor_l"] / 1000)
        rho = after["liquor_kg"] / (after["liquor_l"] / 1000)
        dissolved = {
            j: incoming[j] + dose * reagent_stoich.get(j, 0.0) for j in incoming
        }
        xi = min(dissolved["H"], dissolved["OH"])
        for j, nu in {"H": -1, "OH": -1, "H2O": 1}.items():
            dissolved[j] += nu * xi
        cv = unit.dissolution_reactor
        set_state(cv.properties_in[0], incoming, rho_in)
        set_state(
            cv.properties_out[0],
            dissolved if precipitates else liquid,
            rho_in if precipitates else rho,
        )
        cv.inherent_reaction_extent[0, "H_OH"].fix(xi / 3600)
        unit.flow_mol_reagent[reagent].fix(dose / 3600)
        if not precipitates:
            evaluate(unit)
            self.stages.append(unit)
            return unit, self.amounts(cv.properties_out[0]), {}, 0.0
        cv = unit.precipitation_reactor
        set_state(cv.properties_in[0], dissolved, rho_in)
        set_state(cv.properties_out[0], liquid, rho)
        provisional = {
            j: dissolved[j]
            - sum(
                after["solids_mol"][p]
                * precipitates[p]["precipitation_stoichiometric"][j]
                for p in precipitates
            )
            for j in incoming
        }
        cv.inherent_reaction_extent[0, "H_OH"].fix(
            min(provisional["H"], provisional["OH"]) / 3600
        )
        for p, n in after["solids_mol"].items():
            unit.flow_mol_precipitate[p].fix(n / 3600)
        unit.waste_mass_frac_precipitate.fix(1 - moisture)
        dry = sum(
            value(unit.flow_mol_precipitate[p])
            * 3600
            * float(ps.db.species(p).molarMass())
            for p in precipitates
        )
        held = dry * moisture / (1 - moisture)
        f = held / after["liquor_kg"]
        if not 0 <= f < 1:
            raise ValueError("Cake liquid exceeds available stage liquor")
        unit.separator.split_fraction[0, "waste", "Liq"].fix(f)
        for state, fraction in (
            (unit.separator.mixed_state[0], 1.0),
            (unit.separator.waste_state[0], f),
            (unit.separator.treated_state[0], 1 - f),
        ):
            set_state(state, {j: fraction * n for j, n in liquid.items()}, rho)
        evaluate(unit)
        fs.add_component(
            name + "_wash",
            Mixer(
                property_package=fs.properties,
                inlet_list=["cake", "water"],
                energy_mixing_type=MixingType.none,
                momentum_mixing_type=MomentumMixingType.none,
            ),
        )
        mixer = getattr(fs, name + "_wash")
        wash = washes * held * after["liquor_l"] / after["liquor_kg"] / self.mass["H2O"]
        prewash = self.amounts(unit.separator.waste_state[0])
        set_state(mixer.cake_state[0], prewash, rho)
        set_state(mixer.water_state[0], {"H2O": wash}, 1000.0)
        mixer.inherent_reaction_extent[0, "H_OH"].fix(0.0)
        mixer.mixed_state[0].temperature.fix(298.15)
        mixer.mixed_state[0].pressure.fix(101325)
        evaluate(mixer)
        fs.add_component(
            name + "_filter",
            Separator(
                property_package=fs.properties,
                outlet_list=["cake", "recovered"],
                split_basis=SplittingType.componentFlow,
                energy_split_basis=EnergySplittingType.none,
                momentum_balance_type=MomentumBalanceType.none,
            ),
        )
        splitter = getattr(fs, name + "_filter")
        set_state(splitter.mixed_state[0], self.amounts(mixer.mixed_state[0]), rho)
        ell = f * math.exp(-washes)
        for j in fs.properties.component_list:
            fraction = (
                math.exp(-washes)
                if j != "H2O"
                else (
                    (ell * liquid[j] + (f - ell) * actual_water)
                    / (f * liquid[j] + wash)
                    if f * liquid[j] + wash
                    else 0.0
                )
            )
            splitter.split_fraction[0, "cake", j].fix(fraction)
        splitter.inherent_reaction_extent.fix(0.0)
        for state in (splitter.cake_state[0], splitter.recovered_state[0]):
            state.temperature.fix(298.15)
            state.pressure.fix(101325)
        evaluate(splitter)
        fs.add_component(
            name + "_recombine",
            Mixer(
                property_package=fs.properties,
                inlet_list=["treated", "wash"],
                energy_mixing_type=MixingType.none,
                momentum_mixing_type=MomentumMixingType.none,
            ),
        )
        mix = getattr(fs, name + "_recombine")
        set_state(
            mix.treated_state[0], self.amounts(unit.separator.treated_state[0]), rho
        )
        set_state(mix.wash_state[0], self.amounts(splitter.recovered_state[0]), rho)
        mix.inherent_reaction_extent[0, "H_OH"].fix(0.0)
        mix.mixed_state[0].temperature.fix(298.15)
        mix.mixed_state[0].pressure.fix(101325)
        evaluate(mix)
        cake = self.amounts(splitter.cake_state[0])
        minerals = {p: value(unit.flow_mol_precipitate[p]) * 3600 for p in precipitates}
        self.cakes[name] = {
            "aqueous_component_mol": cake,
            # Only the retained solute fraction carries the process liquor's speciation offset.
            "actual_water_mol": cake["H2O"] - ell * (liquid["H2O"] - actual_water),
            "mineral_mol": minerals,
            "dry_kg": dry,
            "liquor_kg": math.fsum(n * self.mass[j] for j, n in cake.items()),
            "prewash_liquor_kg": math.fsum(
                n * self.mass[j] for j, n in prewash.items()
            ),
        }
        self.stages.append(unit)
        return unit, self.amounts(mix.mixed_state[0]), cake, wash

    def check(self):
        evaluate(self.model)
        assert_units_consistent(self.model)
        residuals = {}
        for unit in self.stages:
            for name in ("dissolution_reactor", "precipitation_reactor"):
                if not hasattr(unit, name):
                    continue
                for key, c in getattr(unit, name).material_balances.items():
                    residuals[f"{unit.name}/{name}/{key}"] = (
                        value(u.convert(c.body - c.lower, to_units=u.mol / u.s)) * 3600
                    )
        if max(map(abs, residuals.values()), default=0.0) > self.ps.CLOSURE_MOL:
            raise RuntimeError(f"Softening unit balances: {residuals}")
        return residuals


def soften_water(
    feed: BrineFeed,
    *,
    process_ph=PROCESS_PH,
    moisture=0.70,
    wash_volumes=1.0,
    soda_multiple=1.20,
):
    """Condition one raw litre by fixed NaOH and soda doses, cake washing and HCl adjustment."""
    water_kg = feed.water_kg_per_l
    if water_kg is None or not math.isfinite(water_kg) or water_kg <= 0:
        raise ValueError("Softening requires finite positive feed water")
    if not (
        0 <= moisture < 1
        and 0 <= wash_volumes < math.inf
        and 0 < soda_multiple < math.inf
        and math.isfinite(process_ph)
    ):
        raise ValueError("Invalid softening dose, pH or cake wash settings")
    closed = charge_closure(feed).closed_mol_l
    if not {"Ca", "Mg", "Sr", "Ba"} <= closed.keys():
        raise ValueError("Softening requires measured Ca, Mg, Sr and Ba")
    ps = _SofteningEquilibrium()
    system, solver = ps.system()
    state = ps.state(system, water_kg, closed)
    initial = ps.elements(system, state.elementAmounts())
    tracked = tuple(initial)  # The Reaktoro state owns the complete element support.
    species = system.phases().get("AqueousPhase").species()
    water_atoms = {"H": 2, "O": 1}
    nonwater_atoms = {
        e: [
            (s.name(), s.elements().coefficient(e))
            for s in species
            if s.name() != "H2O"
        ]
        for e in water_atoms
    }

    def nonwater_elements(state):
        return {
            e: math.fsum(
                float(state.speciesAmount(name)) * atoms
                for name, atoms in composition
                if atoms
            )
            for e, composition in nonwater_atoms.items()
        }

    raw_water = float(state.speciesAmount("H2O"))
    raw_nonwater = nonwater_elements(state)
    cake_nonwater = dict.fromkeys(water_atoms, 0.0)
    units = _SofteningUnits(ps, initial)
    reagent_mol = {
        "NaOH": 2.4 * closed["Mg"],
        "Na2CO3": soda_multiple * sum(closed[e] for e in ("Ca", "Sr", "Ba")),
    }
    cake, solid = {e: 0.0 for e in tracked}, {e: 0.0 for e in tracked}
    wash_water_mol = 0.0
    for reagent in (*reagent_mol, "HCl"):
        before = ps.record(system, state)
        if reagent == "HCl":
            unconditioned = state
            dose, state = ps.to_ph(
                solver, unconditioned, process_ph, upper=2 * before["aq"]["C"] + 1
            )
        else:
            dose = reagent_mol[reagent]
            state = ps.dosed(solver, state, reagent, dose)
        step = ps.record(system, state)
        water_before = float(state.speciesAmount("H2O"))
        unit, next_liquid, cake_liquid, wash = units.stage(
            reagent,
            before,
            step,
            reagent,
            dose,
            moisture,
            0.0 if reagent == "HCl" else wash_volumes,
            water_before,
        )
        reagent_mol[reagent] = value(unit.flow_mol_reagent[reagent]) * 3600
        if not hasattr(unit, "flow_mass_precipitate"):
            continue  # No equilibrium solids: the native dissolution outlet is the next inlet, with no cake wash.
        for mineral, amount in units.cakes[reagent]["mineral_mol"].items():
            composition = ps.db.species(mineral).elements()
            for e in tracked:
                solid[e] += amount * composition.coefficient(e)
        for e in tracked:
            cake[e] += sum(
                n * ps.db.species(units.species[j]).elements().coefficient(e)
                for j, n in cake_liquid.items()
            )
        wash_water_mol += wash
        fs = units.model.fs
        cake_fraction = value(unit.separator.split_fraction[0, "waste", "Liq"]) * value(
            getattr(fs, reagent + "_filter").split_fraction[0, "cake", "Li"]
        )
        # Wash allocates the same fraction of each dissolved species to the final cake.
        for e, amount in nonwater_elements(state).items():
            cake_nonwater[e] += cake_fraction * amount
        retained = 1 - cake_fraction
        analytical, _ = components(ps, step["aq"])
        ps.strip(state, ps.PHASES)
        for component in species:
            name = component.name()
            state.set(name, float(state.speciesAmount(name)) * retained, "mol")
        state.set(
            "H2O",
            next_liquid["H2O"] - retained * (analytical["H2O"] - water_before),
            "mol",
        )
        post = ps.record(system, state)
        set_state(
            getattr(fs, reagent + "_recombine").mixed_state[0],
            next_liquid,
            post["liquor_kg"] / (post["liquor_l"] / 1000),
        )
    fin = ps.record(system, state)
    outlet = (
        units.model.fs.HCl_recombine.mixed_state[0]
        if hasattr(units.model.fs, "HCl_recombine")
        else units.model.fs.HCl.dissolution_reactor.properties_out[0]
    )
    units.check()
    aqueous = {e: fin["aq"][e] for e in tracked}
    reagent = {
        e: sum(n * ps.REAGENT_ELEMENTS[k].get(e, 0) for k, n in reagent_mol.items())
        for e in tracked
    }
    wash = {
        e: wash_water_mol * ps.db.species("H2O").elements().coefficient(e)
        for e in tracked
    }
    closure = {
        e: initial[e] + reagent[e] + wash[e] - aqueous[e] - cake[e] - solid[e]
        for e in tracked
    }
    if (
        max(map(abs, closure.values())) > ps.CLOSURE_MOL
        or min(aqueous.values()) < 0
        or abs(fin["charge_mol"]) > ps.CLOSURE_MOL
    ):
        raise RuntimeError(f"Washed softening balance: {closure}")
    actual_water = float(state.speciesAmount("H2O"))
    dry_kg = math.fsum(stage["dry_kg"] for stage in units.cakes.values())
    cake_liquor_kg = math.fsum(stage["liquor_kg"] for stage in units.cakes.values())
    cake_water = math.fsum(stage["actual_water_mol"] for stage in units.cakes.values())
    reagent_water = math.fsum(
        n * ps.REAGENT[k].get("H2O", 0.0) for k, n in reagent_mol.items()
    )
    washed_nonwater = nonwater_elements(state)
    nonwater_change = {
        e: math.fsum((washed_nonwater[e], cake_nonwater[e], -raw_nonwater[e]))
        for e in water_atoms
    }
    reagent_nonwater = {
        e: reagent[e] - atoms * reagent_water for e, atoms in water_atoms.items()
    }
    water_residuals = {
        e: math.fsum(
            (
                atoms
                * math.fsum(
                    (
                        raw_water,
                        reagent_water,
                        wash_water_mol,
                        -actual_water,
                        -cake_water,
                    )
                ),
                reagent_nonwater[e],
                -nonwater_change[e],
                -solid[e],
            )
        )
        for e, atoms in water_atoms.items()
    }
    if max(map(abs, water_residuals.values())) > ps.CLOSURE_MOL:
        raise RuntimeError(
            f"Reactive water balance (mol atoms/raw L): {water_residuals}"
        )
    water = {
        "raw_mol": raw_water,
        "native_reagent_water_mol": reagent_water,
        "wash_mol": wash_water_mol,
        "washed_mol": actual_water,
        "cake_liquor_mol": cake_water,
        "reagent_basis": "Native doses are solutes. Commercial acid carrier is outside the replay chemistry.",
        "aqueous_nonwater_element_change_mol": nonwater_change,
        "mineral_elements_mol": {e: solid[e] for e in water_atoms},
        "reagent_elements_mol": reagent_nonwater,
        "element_residuals_mol": water_residuals,
    }
    physical, mapped_species = components(ps, aqueous)
    physical["water"] = physical.pop("H2O")
    if physical["OH"] == 0.0:
        physical.pop("OH")
    component_species = {
        ("water" if j == "H2O" else j): name for j, name in mapped_species.items()
    }
    reported_species = {j: name for j, name in component_species.items() if j != "OH"}
    component_charge = {
        j: ps.db.species(component_species[j]).charge() for j in physical
    }
    reconstruction = {
        e: sum(
            physical[k] * ps.db.species(s).elements().coefficient(e)
            for k, s in component_species.items()
            if k in physical
        )
        - aqueous[e]
        for e in tracked
    }
    if min(physical.values()) < 0 or max(map(abs, reconstruction.values())) > 1e-9:
        raise RuntimeError(f"Washed aqueous component reconstruction: {reconstruction}")
    return {
        "aqueous_mol": aqueous,
        "feed_l": value(outlet.flow_vol_phase["Liq"]) * 3600 * 1000,
        "cake_mol": cake,
        "solid_mol": solid,
        "raw_mol": {e: initial[e] for e in tracked},
        "reagent_mol": reagent_mol,
        "wash_water_mol": wash_water_mol,
        "wash_elements_mol": wash,
        "aqueous_species_mol": {
            s.name(): float(state.speciesAmount(s.name())) for s in species
        },
        "aqueous_species_charge": {s.name(): s.charge() for s in species},
        "physical_component_mol": physical,
        "physical_component_charge": component_charge,
        "component_species": reported_species | {"OH": "OH-"},
        "component_reconstruction_mol": reconstruction,
        "aqueous_charge_eq_per_raw_l": fin["charge_mol"],
        "aqueous_charge_tolerance_eq_per_raw_l": ps.CLOSURE_MOL,
        "closure_mol": closure,
        "reagent_elements_mol": reagent,
        "cake_outlets": units.cakes,
        "cake_liquor_kg": cake_liquor_kg,
        "aqueous_component_molar_masses_kg": dict(units.mass),
        "water": water,
        "dry_sludge_kg": dry_kg,
        "wet_sludge_kg": dry_kg + cake_liquor_kg,
        "moisture": moisture,
        "wash_volumes": wash_volumes,
        "pH": fin["pH"],
        "ca_mg_mg_l": (
            fin["aq"]["Ca"] * MOLAR_MASS["Ca"] + fin["aq"]["Mg"] * MOLAR_MASS["Mg"]
        )
        * 1000,
    }


def softening_masses(feed):
    """Reagent and disposed sludge masses in kg per raw litre."""
    dose = feed["reagent_mol"]
    return {
        "softening_NaOH": dose["NaOH"] * MASS_KG_PER_MOL["NaOH"],
        "softening_Na2CO3": dose["Na2CO3"] * MASS_KG_PER_MOL["Na2CO3"],
        "softening_HCl31": dose["HCl"] * MASS_KG_PER_MOL["HCl31"],
        "sludge": feed["wet_sludge_kg"],
    }


def softening_prices(unit_prices=None):
    """Resolve purchase prices for pure reagents, 31% HCl and post-wash wet waste."""
    from prommis.produced_water.process.costing import (
        load_screening_cost_assumptions,
        purchase_price,
    )

    prices = load_screening_cost_assumptions()
    defaults = {
        "softening_NaOH": prices.naoh_price,
        "softening_Na2CO3": 0.35,
        "softening_HCl31": prices.hcl_31pct_solution_price,
        "sludge": 0.05,
    }
    return {
        key: purchase_price(
            "softening_sludge" if key == "sludge" else key,
            unit_prices,
            defaults=defaults,
        )
        for key in defaults
    }


def split_washed(washed, service_fraction):
    """Allocate the same washed outlet to water service and extraction, per raw L."""
    if not 0 <= service_fraction <= 1:
        raise ValueError("Water-service fraction must be between zero and one")
    charges = washed["physical_component_charge"]
    physical = washed["physical_component_mol"]
    charge = charge_record(physical, charges)
    if abs(charge["relative"]) > CLOSURE_RTOL:
        raise ValueError("Washed physical components are not electroneutral")
    inventories = ("aqueous_mol", "physical_component_mol", "aqueous_species_mol")
    sx, service = (
        {
            key: {j: amount * fraction for j, amount in washed[key].items()}
            for key in inventories
        }
        | {
            "feed_l": fraction * washed["feed_l"],
            "actual_water_mol": fraction * washed["water"]["washed_mol"],
        }
        for fraction in (1 - service_fraction, service_fraction)
    )
    for branch in (sx, service):
        branch["charge_eq_per_raw_l"] = charge_record(
            branch["physical_component_mol"], charges
        )["eq_h"]
    elements = ("Li", "Ca", "Mg", "Sr", "Ba")
    inlet = {e: washed["aqueous_mol"][e] for e in elements}
    inlet.update(
        actual_water_mol=washed["water"]["washed_mol"],
        feed_l=washed["feed_l"],
        charge_eq_per_raw_l=charge["eq_h"],
    )
    ionic_equivalents = math.fsum(
        abs(n * washed["physical_component_charge"][j])
        for j, n in washed["physical_component_mol"].items()
    )
    split = {}
    for e, amount in inlet.items():
        left, right = (
            branch["aqueous_mol"][e] if e in elements else branch[e]
            for branch in (sx, service)
        )
        residual = math.fsum((amount, -left, -right))
        scale = ionic_equivalents if e == "charge_eq_per_raw_l" else abs(amount)
        split[e] = {
            "signed": residual,
            "relative": abs(residual) / scale if scale else 0.0,
        }
    for e, amount in physical.items():
        residual = math.fsum(
            (
                amount,
                -sx["physical_component_mol"][e],
                -service["physical_component_mol"][e],
            )
        )
        split[f"physical_{e}"] = {
            "signed": residual,
            "relative": abs(residual) / amount if amount else 0.0,
        }
    if any(item["relative"] > CLOSURE_RTOL for item in split.values()):
        raise ValueError(f"Washed outlet split does not close: {split}")
    boundary = {}
    for e in (*elements, "H", "O"):
        incoming = math.fsum(
            (
                washed["raw_mol"][e],
                washed["reagent_elements_mol"][e],
                washed["wash_elements_mol"][e],
            )
        )
        residual = math.fsum(
            (
                incoming,
                -sx["aqueous_mol"][e],
                -service["aqueous_mol"][e],
                -washed["cake_mol"][e],
                -washed["solid_mol"][e],
            )
        )
        boundary[e] = {
            "signed": residual,
            "relative": abs(residual) / max(abs(incoming), 1e-30),
        }
    return {
        "sx": sx,
        "water_service": service,
        "split_residuals": split,
        "boundary_residuals_mol": boundary,
    }


def qualified_volume_m3(volume, qualification):
    """Only a passed receiving-use assay can qualify the delivered water."""
    record = qualification or {}
    if (
        record.get("passed") is True
        and record.get("receiving_use")
        and record.get("quality_evidence")
    ):
        return volume
    return 0.0


def water_service_accounts(
    washed,
    service,
    *,
    raw_l_h,
    period_h=1.0,
    requested_offtake_m3=0.0,
    unit_value_usd_m3=0.0,
    qualification=None,
    host_paid=False,
    unit_prices=None,
):
    """Treatment is booked once. Reuse is a separate receiving-use account."""
    if any(not math.isfinite(x) or x <= 0 for x in (raw_l_h, period_h)) or any(
        not math.isfinite(x) or x < 0 for x in (requested_offtake_m3, unit_value_usd_m3)
    ):
        raise ValueError(
            "Use positive raw flow and period and nonnegative finite offtake and value"
        )
    dry, liquor, wet = (
        washed.get(key, math.nan)
        for key in ("dry_sludge_kg", "cake_liquor_kg", "wet_sludge_kg")
    )
    outlets, masses = washed.get("cake_outlets"), washed.get(
        "aqueous_component_molar_masses_kg"
    )
    solid_mol, cake_mol = washed.get("solid_mol"), washed.get("cake_mol")
    if (
        not isinstance(outlets, dict)
        or not outlets
        or not isinstance(masses, dict)
        or not isinstance(solid_mol, dict)
        or not isinstance(cake_mol, dict)
    ):
        raise ValueError(
            "Final cake outlet and elemental inventories are required to reconcile disposal mass"
        )
    try:
        outlet_dry = math.fsum(stage["dry_kg"] for stage in outlets.values())
        element_dry = math.fsum(n * MOLAR_MASS[e] / 1000 for e, n in solid_mol.items())
        outlet_liquor = math.fsum(
            n * masses[j]
            for stage in outlets.values()
            for j, n in stage["aqueous_component_mol"].items()
        )
        element_liquor = math.fsum(
            n * MOLAR_MASS[e] / 1000 for e, n in cake_mol.items()
        )
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"Final cake outlet inventories are incomplete: {error}"
        ) from error
    if (
        any(
            not math.isfinite(mass) or mass < 0
            for mass in (
                dry,
                liquor,
                wet,
                outlet_dry,
                element_dry,
                outlet_liquor,
                element_liquor,
            )
        )
        or not math.isclose(dry, outlet_dry, rel_tol=1e-9, abs_tol=1e-9)
        or not math.isclose(dry, element_dry, rel_tol=1e-6, abs_tol=1e-9)
        or not math.isclose(liquor, outlet_liquor, rel_tol=1e-9, abs_tol=1e-9)
        or not math.isclose(liquor, element_liquor, rel_tol=1e-6, abs_tol=1e-9)
        or not math.isclose(wet, outlet_dry + outlet_liquor, rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise ValueError(
            f"Wet disposal mass {wet:.5f} kg/raw L does not reconcile with dry minerals plus "
            f"final cake liquor ({outlet_dry + outlet_liquor:.5f} kg/raw L)"
        )
    raw_l = raw_l_h * period_h
    duties = {k: n * raw_l for k, n in softening_masses(washed).items()}
    volume = service["feed_l"] * raw_l / 1000
    qualified_volume = qualified_volume_m3(volume, qualification)
    credited_volume = min(requested_offtake_m3, qualified_volume)
    prices = softening_prices(unit_prices)
    return {
        "period_h": period_h,
        "gross_treatment_kg": duties,
        "treatment_prices_usd_kg": prices,
        "wash_water_mol": washed["wash_water_mol"] * raw_l,
        "gross_treatment_usd": math.fsum(n * prices[k] for k, n in duties.items()),
        "treatment_payer": "host" if host_paid else "project",
        "receiving_use_qualification": qualification,
        "water_service_m3": volume,
        "qualified_m3": qualified_volume,
        "requested_eligible_offtake_m3": requested_offtake_m3,
        "credited_m3": credited_volume,
        "unit_value_usd_m3": unit_value_usd_m3,
        "credit_usd": credited_volume * unit_value_usd_m3,
        "unqualified_to_disposal_m3": volume - qualified_volume,
        "unclaimed_qualified_to_disposal_m3": qualified_volume - credited_volume,
    }


def softened_handoff(
    feed,
    raw_l_h,
    *,
    service_fraction=0.0,
    process_ph=PROCESS_PH,
    moisture=0.70,
    wash_volumes=1.0,
    soda_multiple=1.20,
    **service_options,
):
    """Treat the whole feed once and deliver the washed extraction share in mol/h."""
    if not 0 <= service_fraction < 1:
        raise ValueError("Recovery requires a water-service fraction in [0, 1)")
    washed = soften_water(
        feed,
        process_ph=process_ph,
        moisture=moisture,
        wash_volumes=wash_volumes,
        soda_multiple=soda_multiple,
    )
    allocation = split_washed(washed, service_fraction)
    service = water_service_accounts(
        washed, allocation["water_service"], raw_l_h=raw_l_h, **service_options
    )
    masses = washed["aqueous_component_molar_masses_kg"]

    def liquid(name, branch):
        amounts = branch["physical_component_mol"]
        return Liquid(
            name,
            {e: n * raw_l_h for e, n in amounts.items()},
            branch["feed_l"] * raw_l_h,
            "washed solution volume",
            25.0,
            101325.0,
            CarbonateBasis("dic", washed["pH"], "washed aqueous equilibrium"),
            "Physical components reconstructed from washed aqueous elements",
            molar_mass_g_mol={
                e: 1000 * masses["H2O" if e == "water" else e] for e in amounts
            },
            component_charge=washed["physical_component_charge"],
            charge_basis="washed physical components",
            solvent_water_mol_h=branch["actual_water_mol"] * raw_l_h,
        )

    sides = {}
    if service_fraction:
        sides["water_service"] = liquid(
            "Washed water service", allocation["water_service"]
        )
    return FeedHandoff(
        feed,
        charge_closure(feed),
        liquid("Washed extraction feed", allocation["sx"]),
        (
            "Physical water component and speciated solvent water are separate inventories.",
        ),
        raw_l_h,
        conditioning_operations=("softening",),
        side_streams=sides,
        qualification_findings=(
            (service["receiving_use_qualification"],)
            if service["receiving_use_qualification"]
            else ()
        ),
        treatment_accounts={
            "washed": washed,
            "allocation": allocation,
            "water_service": service,
        },
    )
