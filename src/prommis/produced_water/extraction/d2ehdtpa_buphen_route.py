#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Build the D2EHDTPA/BuPhen recovery route and its live recovery accounts."""

import warnings

import pyomo.environ as pe
from pyomo.common.collections import ComponentSet
from pyomo.contrib.incidence_analysis import solve_strongly_connected_components
from pyomo.environ import (
    Block,
    Constraint,
    Expression,
    Reference,
    SolverFactory,
    TransformationFactory,
    Var,
)
from pyomo.environ import units as pyunits
from pyomo.environ import value
from pyomo.network import Port
from pyomo.util.calc_var_value import calculate_variable_from_constraint
from pyomo.util.subsystems import TemporarySubsystemManager, create_subsystem_block

from idaes.core import FlowDirection, MomentumBalanceType
from idaes.core.util.misc import add_object_reference
from idaes.models.unit_models.mixer import MixingType, MomentumMixingType
from idaes.models.unit_models.separator import EnergySplittingType, SplittingType

from prommis.produced_water.extraction import d2ehdtpa_buphen_accounts as d2
from prommis.produced_water.extraction import stage
from prommis.produced_water.native_flowsheet import finishing_warm_start
from prommis.produced_water.process import costing
from prommis.produced_water.process import design as flowsheet
from prommis.produced_water.process import strip_and_carbonation as downstream
from prommis.produced_water.process import waters as brines
from prommis.produced_water.process import whole_process as process_units
from prommis.produced_water.process.routes import (
    Equipment,
    FirstFill,
    LiquorState,
    Purchase,
    RecoveryBuild,
    RecoveryCosting,
    SideStream,
    UtilityDuty,
)


def strip_preparation(acid, volume_l):
    """Prepared dilute HCl at the nominal density of 1 kg/L."""
    active = acid * flowsheet.HCL_MOLAR_MASS_KG
    stock = active / flowsheet.hcl_stock_fraction()
    dilution = volume_l - stock
    if value(dilution) < 0:
        raise ValueError("HCl stock mass exceeds prepared strip solution mass")
    return {
        "feed_volume_l": volume_l,
        "outlet_volume_l": volume_l,
        "acid_mol": acid,
        "hcl_mol_l": acid / volume_l,
        "active_hcl_kg": active,
        "hcl_stock_kg": stock,
        "stock_water_kg": stock - active,
        "fresh_dilution_water_kg": dilution,
        "strip_liquor_water_kg": dilution + stock - active,
    }


def connect_strip(model, assumptions, ratio_bounds):
    """Strip the loaded organic and return the residual complexes."""
    from prommis.produced_water.thermodynamics import d2ehdtpa_buphen_reactions as rc

    d2.validate_entrainment(assumptions["entrainment_l_per_l"])
    fs = model.fs
    n = len(fs.stages)
    org = fs.stage[1].outlet
    complexes = {e: s for e, s in dict(rc.COMPLEX, Na="naa").items() if s in org}
    ions = {e: rc.ION[e][0] for e in complexes}
    charges = {e: rc.ION[e][2] for e in complexes}
    released = {
        e: {
            "ha": rc.MOIETIES["A"][s],
            **({"buphen": rc.MOIETIES["B"][s]} if e == "Li" else {}),
        }
        for e, s in complexes.items()
    }
    fractions = assumptions["strip_fractions"]
    strip = downstream.fixed_fraction_strip(
        fs,
        "strip",
        complexes,
        ions,
        charges,
        released,
        fractions,
        spectators=("diluent",),
    )
    raffinate_loss = getattr(
        fs,
        "raffinate_entrained_organic",
        dict.fromkeys(model.case.chemistry.supports[1], 0.0),
    )
    strip_feed = {
        s: org[s] - (raffinate_loss[s] if n == 1 else 0.0)
        for s in model.case.chemistry.supports[1]
    }
    inlet = strip.unit.mscontactor.organic_inlet_state[0].flow_mol_comp
    strip.loaded = Constraint(
        fs.loaded_properties.component_list,
        rule=lambda b, s: inlet[s] == strip_feed.get(s, 0.0),
    )
    strip.acid_mol = Expression(
        expr=sum(charges[e] * strip_feed[s] for e, s in complexes.items())
    )
    strip.acid = Constraint(
        ("hydrogen-cation", "chloride-anion"),
        rule=lambda b, s: strip.unit.mscontactor.aqueous_inlet_state[0].flow_mol_comp[s]
        == strip.acid_mol,
    )
    strip.metals = Expression(
        tuple(complexes), rule=lambda b, e: strip.aqueous_out[ions[e]]
    )
    # Strip precedes the cleanup expressions, so initialize its linear acid exchange first.
    _solve_subsystem(
        [
            c
            for c in strip.component_data_objects(Constraint, active=True)
            if c.equality
        ],
        [v for v in strip.component_data_objects(Var) if not v.fixed],
    )
    fs.organic_recycle = recycle = Block()
    entrainment = assumptions["entrainment_l_per_l"]
    raffinate_l = entrainment * fs.aqueous_volume
    volume = fs.design.organic_volume - raffinate_l
    recycle.loaded_volume_l = Expression(expr=volume)
    ratio_name = "strip_aqueous_to_organic"
    ratio = assumptions[ratio_name]
    if not 0 < ratio_bounds[0] <= ratio <= ratio_bounds[1]:
        raise ValueError("Initial strip A/O must lie within its positive bounds")
    recycle.strip_aqueous_to_organic = Var(bounds=ratio_bounds, initialize=ratio)
    recycle.strip_aqueous_to_organic.fix()
    ratio = model.case.decisions[ratio_name] = recycle.strip_aqueous_to_organic
    outlet_l = volume * ratio
    recycle.strip_entrained_volume_l = Expression(expr=entrainment * outlet_l)
    strip_l = recycle.strip_entrained_volume_l
    model.case.process_assumptions = assumptions
    prepared = strip_preparation(strip.acid_mol, outlet_l)
    strip.preparation = Expression(tuple(prepared), initialize=prepared)
    strip.dilution_nonnegative = Constraint(
        expr=strip.preparation["fresh_dilution_water_kg"] >= 0.0
    )
    if limit := assumptions.get("strip_hcl_limit_mol_l"):
        strip.acid_strength = Constraint(expr=strip.acid_mol <= limit * outlet_l)
    recycle.entrainment_feasible = Constraint(expr=strip_l <= volume)
    _organic_loop(fs, recycle, strip, tuple(complexes.values()))
    recirculated = [s for e, s in complexes.items() if e != "Na" and fractions[e] < 1]
    _close_organic_loop(fs, recycle, recirculated)


def _organic_loop(fs, recycle, strip, complexes):
    """Stripped organic: entrainment Separator, make-up Mixer and NaOH saponification contactor."""
    recycle.splitter = process_units.Separator(
        property_package=fs.loaded_properties,
        outlet_list=["returned", "entrained_loss"],
        split_basis=SplittingType.totalFlow,
        energy_split_basis=EnergySplittingType.none,
        momentum_balance_type=MomentumBalanceType.none,
    )
    recycle.entrainment = Constraint(
        expr=recycle.splitter.split_fraction[0, "entrained_loss"]
        * recycle.loaded_volume_l
        == recycle.strip_entrained_volume_l
    )
    recycle.makeup_mixer = process_units.Mixer(
        property_package=fs.loaded_properties,
        inlet_list=["returned", "makeup"],
        energy_mixing_type=MixingType.none,
        momentum_mixing_type=MomentumMixingType.none,
    )
    makeup = recycle.makeup_mixer.makeup_state[0].flow_mol_comp
    # Fresh D2EHDTPA enters in acid form with BuPhen and diluent; it carries no metal or sodium.
    for s in complexes:
        makeup[s].fix(0.0)
    recycle.caustic_properties = stage.MolarFlowParameters(
        phase="aqueous",
        species=("sodium-cation", "hydroxide-anion", "water"),
    )
    recycle.saponification = stage.ExtentReactions(
        stoichiometry={
            ("saponification", "organic", "ha"): -1.0,
            ("saponification", "aqueous", "sodium-cation"): -1.0,
            ("saponification", "aqueous", "hydroxide-anion"): -1.0,
            ("saponification", "organic", "naa"): 1.0,
            ("saponification", "aqueous", "water"): 1.0,
        }
    )
    recycle.regeneration = process_units.SolventExtraction(
        number_of_finite_elements=1,
        heterogeneous_reaction_package=recycle.saponification,
        aqueous_stream={"property_package": recycle.caustic_properties},
        organic_stream={
            "property_package": fs.loaded_properties,
            "flow_direction": FlowDirection.backward,
        },
    )
    contactor = recycle.regeneration.mscontactor
    extent = contactor.heterogeneous_reaction_extent[0, 1, "saponification"]
    caustic = contactor.aqueous_inlet_state[0]
    caustic.flow_mol_comp["water"].fix(0.0)
    recycle.caustic = Constraint(
        ("sodium-cation", "hydroxide-anion"),
        rule=lambda b, s: caustic.get_material_flow_terms("aqueous", s) == extent,
    )
    # Every acid-form site leaves regeneration as the sodium salt the extraction cascade loads.
    recycle.complete_saponification = Constraint(
        expr=contactor.organic[0, 1].flow_mol_comp["ha"] == 0.0
    )
    recycle.translator = process_units.Translator(
        inlet_property_package=fs.loaded_properties,
        outlet_property_package=fs.organic_properties,
    )
    recycle.loaded_organic = process_units.Arc(
        source=strip.unit.organic_outlet, destination=recycle.splitter.inlet
    )
    recycle.returned_organic = process_units.Arc(
        source=recycle.splitter.returned, destination=recycle.makeup_mixer.returned
    )
    recycle.regeneration_feed = process_units.Arc(
        source=recycle.makeup_mixer.outlet,
        destination=recycle.regeneration.organic_inlet,
    )
    recycle.regenerated_organic = process_units.Arc(
        source=recycle.regeneration.organic_outlet, destination=recycle.translator.inlet
    )
    recycle.barren_organic = process_units.Arc(
        source=recycle.translator.outlet, destination=fs.extraction.organic_inlet
    )
    TransformationFactory("network.expand_arcs").apply_to(recycle)
    # Accounts read by plant duties, costing and the stream table.
    recycle.strip_loss = Reference(
        recycle.splitter.entrained_loss_state[0].flow_mol_comp
    )
    recycle.returned = Reference(recycle.splitter.returned_state[0].flow_mol_comp)
    recycle.regeneration_naoh = Expression(expr=caustic.flow_mol_comp["sodium-cation"])
    recycle.fresh_acid_form_sites = Expression(expr=makeup["ha"])
    recycle.regeneration_water_kg = Expression(
        expr=contactor.aqueous[0, 1].flow_mol_comp["water"] * brines.WATER_MOLAR_MASS_KG
    )


def _close_organic_loop(fs, recycle, recirculated):
    """Carry the regenerated organic into the extraction inlet and initialize the loop."""
    translated = recycle.translator.properties_in[0].flow_mol_comp
    barren = recycle.translator.properties_out[0].flow_mol_comp
    # Retained complexes and the design-set NaA, BuPhen and diluent inlet close the loop; a metal-free
    # inlet stays a fixed constant at the extraction boundary, so its translated amount is not equated.
    closed = (*fs.design.organic_inlet.keys(), *recirculated)
    for s in recirculated:
        fs.boundary[s].unfix()
    recycle.translator.organic = Constraint(
        closed, rule=lambda b, s: barren[s] == translated[s]
    )
    equations = [
        *recycle.component_data_objects(Constraint, active=True, descend_into=True),
        *fs.design.organic_inlet.values(),
    ]
    variables = [
        *(
            v
            for v in recycle.component_data_objects(Var, descend_into=True)
            if not v.fixed
        ),
        *(fs.boundary[s] for s in closed),
    ]
    _solve_subsystem([c for c in equations if c.equality], variables)


def _solve_subsystem(equations, variables):
    """Solve a square subsystem with its other variables held at their current values."""
    block = create_subsystem_block(equations, list(ComponentSet(variables)))
    with TemporarySubsystemManager(to_fix=list(block.input_vars.values())):
        solve_strongly_connected_components(block, solver=SolverFactory("ipopt"))


# Taylor & Jansen organic bed range and Laitala storage-tank residence (p. 242).
GEOMETRY = {"low": (0.15, 0.50), "central": (0.225, 0.75), "high": (0.30, 1.0)}


def organic_volume(contacts, organic_m3_h, geometry):
    """Working cubic metres by contact and surge; contacts map name to (count, aq, org) m³/h."""
    depth, residence = GEOMETRY[geometry]
    volumes = {}
    for name, (count, aq, org) in contacts.items():
        sizes = costing.hydraulics(aq, org)
        volumes[name] = count * (
            org * costing.mixing_time_h() + depth * sizes["settler_area_m2"]
        )
    volumes["surge"] = organic_m3_h * residence
    return volumes


def formulation(model):
    """kg purchased per nominal cubic metre of charged organic, including startup base."""
    fs, d = model.fs, model.case.decisions
    volume = fs.design.organic_volume
    sites = fs.parameters["sites_total_mol"] / volume
    modifiers = model.case.process_assumptions.get(
        "modifier_volume_fractions", d2.HISTORICAL_OCTANOL_FRACTIONS
    )
    masses = {
        "BuPhen": d["B"] * d2.MOLAR_MASS_KG_MOL["BuPhen"],
        "D2EHDTPA": sites * d2.MOLAR_MASS_KG_MOL["D2EHDTPA"],
        "NaOH": sites * flowsheet.MASS_KG_PER_MOL["NaOH"],
        "n_dodecane": (1 - sum(modifiers.values()))
        * fs.boundary["diluent"]
        / volume
        * d2.MOLAR_MASS_KG_MOL["dodecane"],
    }
    for species, fraction in modifiers.items():
        masses[{"octanol_1": "1_octanol", "octanol_2": "2_octanol"}[species]] = (
            fraction * d2.BASIS[species]["density_kg_L"]
        )
    return {name: 1000 * m for name, m in masses.items()}


def recovery_accounts(model, assumptions, raw_l_h, unit_prices):
    """Live purchases and contactor duties on the installed plant's hourly basis."""
    fs, strip, recycle = model.fs, model.fs.strip, model.fs.organic_recycle
    u = pyunits
    q = raw_l_h / 1000
    preparation = strip.preparation
    free_b = fs.stage[len(fs.stages)].outlet["buphen"] / fs.design.organic_volume
    lost = d2.separated_losses(
        getattr(fs, "raffinate_entrained_organic", {}),
        recycle.strip_loss,
        free_b,
        assumptions["entrainment_l_per_l"] * fs.aqueous_volume
        + recycle.strip_entrained_volume_l,
        aqueous_volume=fs.aqueous_volume,
        buphen_partition=assumptions.get(
            "buphen_partition", d2.BUPHEN_ORGANIC_AQUEOUS_PARTITION
        ),
        octanol_dissolution_fraction=assumptions.get(
            "octanol_dissolution_fraction", 1.0
        ),
        modifier_fractions=assumptions.get(
            "modifier_volume_fractions",
            d2.HISTORICAL_OCTANOL_FRACTIONS,
        ),
    )
    fs.losses = Expression(tuple(lost), rule=lambda b, k: lost[k])
    rates = {
        "regeneration_NaOH": recycle.regeneration_naoh
        * flowsheet.MASS_KG_PER_MOL["NaOH"],
        "strip_HCl31": preparation["hcl_stock_kg"],
        "octanol_dissolution": fs.losses["octanol_dissolution"],
        "octanol_entrainment": fs.losses["octanol_entrainment"],
        "diluent": fs.losses["diluent"],
        "BuPhen": fs.losses["BuPhen_dissolution"] + fs.losses["BuPhen_entrainment"],
        "D2EHDTPA": fs.losses["D2EHDTPA_entrainment"],
    }
    prices = costing.PRICES | dict(unit_prices)
    fs.recovery_duties = duties = Block()
    duties.prices = pe.Param(tuple(prices), initialize=prices, mutable=True)
    purchase_prices = {}
    for name in rates:
        if name in prices:
            purchase_prices[name] = duties.prices[name]
        else:
            octanol_masses = None
            if name.startswith("octanol_"):
                mechanism = name.removeprefix("octanol_")
                octanol_masses = tuple(
                    value(fs.losses[f"octanol_{i}_{mechanism}"]) for i in (1, 2)
                )
            purchase_prices[name] = costing.purchase_price(
                name,
                duties.prices if octanol_masses is None else prices,
                octanol_masses=octanol_masses,
            )
    buys = {
        name: Purchase(
            raw_l_h * n * u.kg / u.hr, purchase_prices[name] * costing.usd_per(u.kg)
        )
        for name, n in rates.items()
    }
    # The conveyor correlation has a fractional exponent at zero duty.
    caustic = buys["regeneration_NaOH"].rate / (q * u.kg / u.hr)
    duties.regeneration_caustic_kg_h = Var(
        bounds=(1e-6, None), initialize=value(caustic)
    )
    duties.caustic_balance = Constraint(
        expr=duties.regeneration_caustic_kg_h == caustic
    )
    equipment = {
        "regeneration_caustic": Equipment(
            "8.5", q * duties.regeneration_caustic_kg_h * u.kg / u.hr
        )
    }
    org = q * fs.design.organic_volume
    loaded = q * recycle.loaded_volume_l
    contacts = {
        "extraction": (len(fs.stages), q * fs.aqueous_volume, org),
        "strip": (1, q * preparation["feed_volume_l"], loaded),
        "regeneration": (
            1,
            q * recycle.regeneration_water_kg,
            loaded - q * recycle.strip_entrained_volume_l,
        ),
    }
    power = 0
    for (name, (count, aq, organic)), code in zip(
        contacts.items(), ("5", "6", "7"), strict=True
    ):
        h = costing.hydraulics(aq, organic)
        equipment[name + "_stage"] = Equipment(
            code + ".4", h["active_volume_m3"] * u.m**3, count
        )
        equipment[name + "_pump"] = Equipment(
            code + ".3", h["throughput_m3_h"] * u.m**3 / u.hr, count
        )
        power += count * (h["pump_power_kw"] + h["mixer_power_kw"])
    volumes = organic_volume(contacts, org, "central")
    equipment["surge"] = Equipment("5.1", volumes["surge"] * u.m**3)
    fill = {
        name: FirstFill(
            n * sum(volumes.values()),
            duties.prices[
                f"first_fill_{name}" if f"first_fill_{name}" in prices else name
            ],
        )
        for name, n in formulation(model).items()
    }
    dissolved = {"BuPhen": fs.losses["BuPhen_dissolution"] * raw_l_h * u.kg / u.hr}
    return RecoveryCosting(equipment, buys, fill, volumes, dissolved), {
        "power": UtilityDuty(power, u.kW),
        "fresh_water": UtilityDuty(
            q * preparation["fresh_dilution_water_kg"], u.m**3 / u.hr
        ),
    }


def optimize(model, solve_system):
    """Warm start released solvent loading at constant site concentration when needed."""
    controls = model.operating_controls
    ratio, supply = (controls[key] for key in ("O_A", "S"))
    seed_ratio = None
    if not model.fs.bicarbonation.k.is_variable_type() and all(
        var.fixed for var in controls.values()
    ):
        # Raise organic flow and site supply at constant square-recipe S/O/A.
        # Potassium-free finishing can select
        # a higher-cost basin when released directly from the square recipe.
        seed_ratio = min(ratio.ub, pe.value(ratio) * supply.ub / pe.value(supply))
    for var in controls.values():
        var.unfix()
    if seed_ratio is None or seed_ratio <= pe.value(ratio):
        return solve_system(model)

    start = [(var, var.value) for var in model.component_data_objects(pe.Var)]
    ratio.fix(seed_ratio)
    cost_limit = None
    try:
        with finishing_warm_start(model.fs):
            solve_system(model)
        cost_limit = pe.value(model.obj)
    except (RuntimeError, ValueError) as exc:
        for var, value in start:
            var.set_value(value, skip_validation=True)
        warnings.warn(
            f"Solvent loading warm start failed: {exc}", UserWarning, stacklevel=2
        )
    finally:
        ratio.unfix()

    if cost_limit is None:
        return solve_system(model)
    # The feasible warm solve supplies a valid upper bound on minimum cost.
    ceiling = pe.Constraint(expr=model.obj.expr <= cost_limit)
    model.add_component("_optimization_cost_ceiling", ceiling)
    try:
        return solve_system(model)
    finally:
        model.del_component(ceiling)


def build(route, model, admission, *, square=False, square_solver=None):
    """Assemble the existing cascade, strip and solvent recycle."""
    from prommis.produced_water.extraction import d2ehdtpa_buphen_stage as d2_stage
    from prommis.produced_water.produced_water_flowsheet import _square_solver

    applicability = admission.applicability
    projected = admission.accepted_inputs["projected"]
    raw_l_h = admission.raw_l_h
    record = admission.accepted_inputs["replay"]
    reference = record["full_process"] if record is not None else None
    settings = admission.recipe
    recipe = applicability.details["square_recipe"]
    chemistry = projected["recovery_chemistry"]
    design_range = projected["recovery_design_range"]
    fresh_li = projected["raw_brine"]["mol"]["Li"]
    assumptions = projected["recovery_assumptions"] | {
        "strip_aqueous_to_organic": settings["strip_aqueous_to_organic"],
    }
    fixed = {k: settings[k] for k in ("B", "S", "O_A")}
    site_basis = fresh_li
    if record is None:
        site_basis /= 1 - d2.RECYCLED_LI_FRACTION
    else:
        low, high = design_range["sites_mol_l"]
        if not low <= fixed["S"] * fresh_li / fixed["O_A"] <= high:
            site_basis = record["sites_mol_l_organic"] * fixed["O_A"] / fixed["S"]
    anchor = fixed | dict(
        Sr_decade=0.0,
        site_basis_li_mol_l=site_basis,
        ln_K_Li_Mg_Ca=chemistry["ln_k"],
    )
    model = d2_stage.build_flowsheet(
        projected,
        solvent=route.solvent,
        scope="full_process",
        stages=route.stages,
        scenario=anchor,
        design_range=design_range,
        packet_id=chemistry["packet"],
        raffinate_entrainment_l=assumptions["entrainment_l_per_l"],
        aqueous_return=True,
        model=model,
        physical_water=route.physical_water,
    )
    model.case.name = route.case
    model.case.design["site_basis_li_mol_l"] = fresh_li
    if record is not None:
        profiles = [row["outlet_mol_per_raw_l"] for row in record["stages"]]
    else:
        profiles = [d2_stage.single_contact_profile(model, anchor)] * route.stages
    stage.initialize(model, profiles)
    d2_stage.decisions(model, organic_recycle=True)
    connect_strip(model, assumptions, design_range["strip_aqueous_to_organic_bounds"])
    stage.initialize(model, profiles)
    fs = model.fs
    strip, recycle = fs.strip, fs.organic_recycle
    controls = model.case.decisions

    def connect_return(purge):
        downstream.mix(model, assumptions["mother_liquor_return"], purge)
        # Organic inventories were charged on the estimated mixed-feed lithium basis.
        for name, equation in fs.design.ligand_totals.items():
            calculate_variable_from_constraint(fs.parameters[name], equation)
        for species, equation in fs.design.organic_inlet.items():
            calculate_variable_from_constraint(fs.boundary[species], equation)

    if record is not None:
        connect_return(
            reference["mother_purge_mol"]
            | {
                "H2O": reference["fresh_water_kg"] / brines.WATER_MOLAR_MASS_KG,
                "Cl": reference["mother_nacl_mol_kg"] * reference["fresh_water_kg"],
            }
        )

    def initialize():
        if record is not None:
            for var in model.component_data_objects(Var):
                if not var.fixed and var.name in record["state_at_release"]:
                    var.set_value(
                        record["state_at_release"][var.name], skip_validation=True
                    )
        else:
            # Get consistent duties before selecting discrete equipment.
            solver = (
                square_solver
                if square_solver is not None
                else SolverFactory(
                    "ipopt",
                    options=dict(
                        tol=1e-9,
                        max_iter=180,
                        bound_push=1e-11,
                        bound_frac=1e-11,
                        bound_relax_factor=0,
                    ),
                )
            )
            pe.assert_optimal_termination(solver.solve(model))
        calculate_variable_from_constraint(
            duty_block.regeneration_caustic_kg_h, duty_block.caustic_balance
        )

    def initialize_costing():
        if square or record is None:
            d2_stage.release(
                model, model.unified_candidate["objective"], minimum_li_extraction=0
            )
            fs.design.li_target.deactivate()
            for key, var in controls.items():
                var.fix(recipe[key])
            solver = _square_solver() if square_solver is None else square_solver
            pe.assert_optimal_termination(solver.solve(model))
        model.case.plant_inputs = model.plant_inputs
        # Preserve the operating account view at 1 m³/h for D2 reports.
        purchases = model.plant_inputs["purchases"]
        q = raw_l_h / 1000
        active = {name: purchases[name][0] / q for name in ("BuPhen", "D2EHDTPA")}
        costing.attach(
            fs,
            {
                name: (purchases[name][0] / q, purchases[name][1])
                for name in (
                    *model.plant_inputs["chemicals"],
                    *model.plant_inputs["waste"],
                )
                if name not in active
            },
            2
            * fs.carbonation.product_mol
            * costing.RAW_L_H
            * brines.MOLAR_MASS["Li"]
            / 1000
            * pyunits.kg,
            active=active,
        )
        # Retain the existing public cost reporting view.
        add_object_reference(fs.plant_sizing, "solvent_prices", duty_block.prices)
        add_object_reference(
            fs.plant_sizing,
            "regeneration_caustic_kg_h",
            duty_block.regeneration_caustic_kg_h,
        )

    def hourly(stream):
        return {key: n * raw_l_h for key, n in stream.items()}

    converted = {
        **dict(strip.metals.items()),
        "Cl": strip.aqueous_out["chloride-anion"],
        "H": strip.aqueous_out["hydrogen-cation"],
    }
    absent = tuple(
        e
        for e in ("Ca", "Mg", "Sr")
        if e not in converted and projected["model_feed"].get(e, 0) == 0
    )
    mol_h = pyunits.mol / pyunits.hr
    sides = {
        "raffinate": SideStream(
            "aqueous",
            hourly(
                {
                    key: fs.stage[route.stages].outlet[key]
                    for key in model.case.chemistry.supports[0]
                }
            ),
            mol_h,
        ),
        "raffinate_entrained_organic": SideStream(
            "organic",
            hourly(
                getattr(
                    fs,
                    "raffinate_entrained_organic",
                    dict.fromkeys(model.case.chemistry.supports[1], 0.0),
                )
            ),
            mol_h,
        ),
        "strip_entrained_organic": SideStream(
            "organic", hourly(recycle.strip_loss), mol_h
        ),
        "regeneration_discharge": SideStream(
            "aqueous",
            hourly(recycle.regeneration.mscontactor.aqueous[0, 1].flow_mol_comp),
            mol_h,
        ),
    }
    prices = route.unit_prices or {}
    contribution, duties = recovery_accounts(model, assumptions, raw_l_h, prices)
    duty_block = fs.recovery_duties
    rating = record["candidate"]["objective"] if record is not None else {}
    reference_equipment = (
        rating if raw_l_h / 1000 == rating.get("capacity_m3_h") else {}
    )
    outlet = hourly(converted)
    outlet["H2O"] = (
        strip.preparation["strip_liquor_water_kg"]
        * raw_l_h
        / brines.WATER_MOLAR_MASS_KG
    )
    strip.liquor_mol_h = Expression(
        fs.time, tuple(outlet), rule=lambda b, t, e: outlet[e]
    )
    strip.liquor_outlet = Port(initialize={"flow_mol_comp": strip.liquor_mol_h})
    return RecoveryBuild(
        applicability=applicability,
        liquor_port=strip.liquor_outlet,
        liquor=LiquorState.from_port(
            strip.liquor_outlet,
            volume_m3_h=strip.preparation["outlet_volume_l"] * raw_l_h / 1000,
            # Nominal ambient strip conditioning; the strip has no energy or momentum balance.
            temperature_k=298.15,
            pressure_pa=101325.0,
            raw_l_h=raw_l_h,
            species_basis=projected["route_projection"].calibration["package"],
            # The fresh acid and stripped complexes supply no K or carbon.
            absent_species=(*absent, "C", "K"),
        ),
        controls=controls,
        side_streams=sides,
        duties=duties,
        costing=contribution,
        process_case=route.case,
        unit_prices=prices
        | {"NaOH": duty_block.prices["NaOH"], "HCl": duty_block.prices["HCl"]},
        carbonation_start=reference,
        reference_equipment=reference_equipment,
        connect_return=connect_return if record is None else None,
        initialize=initialize,
        initialize_costing=initialize_costing,
        optimize=optimize,
    )
