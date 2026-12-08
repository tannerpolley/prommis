#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################

"""Connect D2EHDTPA/BuPhen acid strip, organic recycle, hardness removal, and carbonation."""

from pyomo.common.collections import ComponentSet
from pyomo.contrib.incidence_analysis import solve_strongly_connected_components
from pyomo.environ import Block, Constraint, Expression, Var
from pyomo.environ import units as pyunits
from pyomo.environ import value
from pyomo.util.calc_var_value import calculate_variable_from_constraint
from pyomo.util.subsystems import TemporarySubsystemManager, create_subsystem_block

from prommis.produced_water.extraction import d2ehdtpa_buphen_stage as d2_stage
from prommis.produced_water.process import cleanup_and_evaporation, costing
from prommis.produced_water.process import design as flowsheet
from prommis.produced_water.process import strip_and_carbonation as downstream
from prommis.produced_water.process import strip_and_carbonation as mother_liquor_return
from prommis.produced_water.process import waters as brines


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


def connect_strip(model, case, assumptions, ratio_bounds):
    """Strip the loaded organic and return the residual complexes."""
    fs, rc = model.fs, d2_stage.rc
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
    fractions = d2_stage.owner.BASIS["strip_fractions"][case] | assumptions.get(
        "strip_fractions", {}
    )
    if any(not 0 <= f <= 1 for f in fractions.values()):
        raise ValueError("Strip transfer fractions must be between zero and one")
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
    variables = ComponentSet(
        v for v in strip.component_data_objects(Var) if not v.fixed
    )
    equations = [
        c for c in strip.component_data_objects(Constraint, active=True) if c.equality
    ]
    block = create_subsystem_block(equations, list(variables))
    with TemporarySubsystemManager(to_fix=list(block.input_vars.values())):
        solve_strongly_connected_components(block)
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
    recycle.strip_loss = Expression(
        strip.organic_out.index_set(),
        rule=lambda b, s: strip.organic_out[s] * strip_l / volume,
    )
    recycle.returned = Expression(
        strip.organic_out.index_set(),
        rule=lambda b, s: strip.organic_out[s] - b.strip_loss[s],
    )
    recycle.regeneration_naoh = Expression(
        expr=fs.boundary["naa"] - recycle.returned["naa"]
    )
    recycle.fresh_acid_form_sites = Expression(
        expr=sum(
            rc.MOIETIES["A"].get(s, 0.0) * fs.boundary[s]
            for s in model.case.chemistry.supports[1]
        )
        - recycle.returned["ha"]
        - sum(charges[e] * recycle.returned[s] for e, s in complexes.items())
    )
    recycle.regeneration_water_kg = Expression(
        expr=recycle.regeneration_naoh * brines.WATER_MOLAR_MASS_KG
    )
    recirculated = [s for e, s in complexes.items() if e != "Na" and fractions[e] < 1]
    for s in recirculated:
        fs.boundary[s].unfix()
        fs.boundary[s].set_value(value(recycle.returned[s]))
    recycle.metals = Constraint(
        recirculated, rule=lambda b, s: fs.boundary[s] == b.returned[s]
    )
    for s in ("naa", "buphen"):
        calculate_variable_from_constraint(fs.boundary[s], fs.design.organic_inlet[s])


def connect_cleanup(model, initial, assumptions):
    """Connect softening cleanup, MVR concentration and carbonation to the D2EHDTPA/BuPhen strip."""
    fs, strip = model.fs, model.fs.strip
    if model.case.returns_aqueous:
        mother_liquor_return.mix(
            model,
            assumptions["mother_liquor_return"],
            initial,
        )
        # Retained organic profiles were charged against mixed-feed lithium.
        for name, equation in fs.design.ligand_totals.items():
            calculate_variable_from_constraint(fs.parameters[name], equation)
        for species, equation in fs.design.organic_inlet.items():
            calculate_variable_from_constraint(fs.boundary[species], equation)
    amounts = d2_stage.strip_accounts(
        {f"strip_{e}_mol_L_feed": n for e, n in strip.metals.items()},
        model.case.solvent,
    )
    preparation = strip.preparation
    strip_liquor = {
        **{e: amounts[f"strip_{e}_mol_L_feed"] for e in ("Li", "Na", "Mg", "Ca", "Sr")},
        "H2O": preparation["strip_liquor_water_kg"] / brines.WATER_MOLAR_MASS_KG,
        "Cl": strip.acid_mol,
        "C": 0.0,
    }
    cleanup_and_evaporation.connect_cleanup_and_evaporation(
        fs, strip_liquor, assumptions
    )
    model.case.process_assumptions = assumptions
    downstream.connect(fs, assumptions, initial)
    if model.case.returns_aqueous:
        mother_liquor_return.split(fs)
    concentrate = fs.concentration.concentrate_state[0].flow_mol_comp
    for e, n in fs.carbonation.mixer.concentrate_state[0].flow_mol_comp.items():
        n.set_value(value(concentrate[e]))
    downstream.initialize(fs, initial, assumptions["mother_recycle"])
    # Design-dependent accounts: the shared entrainment on raffinate and strip liquor, octanol, BuPhen,
    # D2EHDTPA and dodecane losses and the saponification NaOH follow the solved design and stage outlets.
    recycle = fs.organic_recycle
    free_b = fs.stage[len(fs.stages)].outlet["buphen"] / fs.design.organic_volume
    lost = d2_stage.owner.separated_losses(
        getattr(fs, "raffinate_entrained_organic", {}),
        recycle.strip_loss,
        free_b,
        assumptions["entrainment_l_per_l"] * fs.aqueous_volume
        + recycle.strip_entrained_volume_l,
        aqueous_volume=fs.aqueous_volume,
        buphen_partition=assumptions.get(
            "buphen_partition", d2_stage.owner.BUPHEN_ORGANIC_AQUEOUS_PARTITION
        ),
        octanol_dissolution_fraction=assumptions.get(
            "octanol_dissolution_fraction", 1.0
        ),
        modifier_fractions=assumptions.get(
            "modifier_volume_fractions", d2_stage.owner.HISTORICAL_OCTANOL_FRACTIONS
        ),
    )
    fs.losses = Expression(tuple(lost), rule=lambda b, k: lost[k])
    live = {
        "regeneration_NaOH": recycle.regeneration_naoh
        * flowsheet.MASS_KG_PER_MOL["NaOH"],
        "strip_HCl31": preparation["hcl_stock_kg"],
        "octanol_dissolution": fs.losses["octanol_dissolution"],
        "octanol_entrainment": fs.losses["octanol_entrainment"],
        "diluent": fs.losses["diluent"],
        "cleanup_NaOH": fs.cleanup.naoh_mol * flowsheet.MASS_KG_PER_MOL["NaOH"],
        "cleanup_Na2CO3": fs.cleanup.na2co3_mol * flowsheet.MASS_KG_PER_MOL["Na2CO3"],
        "sludge": fs.cleanup.wet_sludge_kg,
        "carbonation_Na2CO3": fs.carbonation.carbonate_mol
        * flowsheet.MASS_KG_PER_MOL["Na2CO3"],
    }
    if model.case.returns_aqueous:
        live["mother_conditioning_HCl31"] = fs.mother_liquor_return.conditioned[
            "HCl31_kg"
        ]
        initial = initial | {
            "mass_kg_per_l": initial["mass_kg_per_l"]
            | {"mother_conditioning_HCl31": 0.0},
            "prices_usd_kg": initial["prices_usd_kg"]
            | {"mother_conditioning_HCl31": initial["prices_usd_kg"]["strip_HCl31"]},
        }
    active = {
        "BuPhen": fs.losses["BuPhen_dissolution"] + fs.losses["BuPhen_entrainment"],
        "D2EHDTPA": fs.losses["D2EHDTPA_entrainment"],
    }
    if set(live) != set(initial["mass_kg_per_l"]):
        raise ValueError("every account must be a live expression")
    kg = costing.RAW_L_H * pyunits.kg
    costing.attach(
        fs,
        {
            k: (m * kg, initial["prices_usd_kg"][k] * costing.usd_per(pyunits.kg))
            for k, m in live.items()
        },
        2 * fs.carbonation.product_mol * d2_stage.owner.MASSES["Li"] * kg,
        active={k: m * kg for k, m in active.items()},
    )
