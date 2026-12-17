#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Shared fixed-fraction acid strip and ePC-SAFT carbonation, per raw litre."""

from dataclasses import replace

from pyomo.environ import (
    Block,
    Constraint,
    Expression,
    Param,
    Reference,
    TransformationFactory,
    UnitInterval,
    Var,
    units,
    value,
)
from pyomo.network import Arc, Port

from idaes.core import EnergyBalanceType, FlowDirection, MomentumBalanceType
from idaes.core.util.misc import add_object_reference
from idaes.models.unit_models import Flash, Mixer, Separator, Translator
from idaes.models.unit_models.flash import FlashData
from idaes.models.unit_models.mixer import MixingType, MomentumMixingType
from idaes.models.unit_models.separator import EnergySplittingType, SplittingType

from prommis.precipitate.precipitator import Precipitator
from prommis.produced_water.extraction import stage
from prommis.produced_water.process import carbonation
from prommis.produced_water.process import design as flowsheet
from prommis.produced_water.process import feeds as records
from prommis.produced_water.process import waters as brines
from prommis.produced_water.process.costing import CARBONATE_KG_MOL
from prommis.produced_water.process.liquor_properties import LIQUOR, liquor_properties
from prommis.produced_water.process.routes import (
    CrudeCakeState,
    MaterialApplicabilityError,
    SideStream,
    split_return,
)
from prommis.solvent_extraction.solvent_extraction import SolventExtraction

# True when the installed IDAES Flash can route each phase to its own outlet.
FLASH = "phase_outlet_map" in FlashData.CONFIG
RATE = units.mol / units.s


def connect(fs, assumptions, retained):
    """``fs.concentration`` concentrate → Mixer/reactor/Separator at the ePC-SAFT Li2CO3 equilibrium.

    Concentrate, soda ash and recycled mother liquor enter the reactor; 2 mol Li and 1 mol C
    leave per mol Li2CO3; the purge closes steady-state Li, Na, Cl, C and water. The reactor is
    an IDAES ``Flash`` on ``fs.carbonation_properties`` when the installed IDAES routes each
    phase to its own outlet, else a ``Precipitator`` whose split follows a state of that package.
    """
    assessment = carbonation.assessment_for(fs)
    assessment.require_admissible()
    temperature = float(assumptions["carbonation_temperature_k"])
    filename = carbonation.fit_filename(assumptions)
    for quantity, actual, qualified, unit in (
        (
            "temperature",
            temperature,
            flowsheet.case_assumptions("base")["carbonation_temperature_k"],
            "K",
        ),
        (
            "pressure",
            assumptions.get("carbonation_pressure_pa", carbonation.PRESSURE_PA),
            carbonation.PRESSURE_PA,
            "Pa",
        ),
        ("fit", filename, carbonation.ASSUMPTIONS["carbonation_fit"], "fit file"),
    ):
        if actual != qualified:
            _refuse_carbonation(
                fs, f"unsupported_carbonation_{quantity}", actual, qualified, unit
            )
    properties = carbonation.backend()
    from prommis.produced_water.thermodynamics.li2co3_solubility import (
        EXCESS_CARBONATE_MOL_KG,
    )

    model, solid = carbonation.fitted_model(filename)
    water = model.parameters.molar_masses[model.component_ids.index("water")]
    liquor_properties(fs)
    concentrate = fs.concentration.concentrate_state[0].flow_mol_comp
    salt = _check_liquor_salt(fs, concentrate, "evaporator concentrate", water)
    if retained is not None:
        carbonation.check_salt_domain(
            retained["mother_nacl_mol_kg"], assessment, "retained reactor mixed inlet"
        )
    options = properties.carbonation_sle(
        model,
        solid,
        temperature=temperature,
        pressure=carbonation.PRESSURE_PA,
        anchor_mol_kg={"Cl": max(1.0, salt.value)},
    )
    fs.carbonation_properties = params = properties.ConservedEquilibriumParameterBlock(
        **options
    )
    fs.carbonation = Block()
    carbon = fs.carbonation
    carbon.mixer = Mixer(
        property_package=fs.liquor_properties,
        inlet_list=["concentrate", "soda_ash", "recycle", "bleed_return"],
        energy_mixing_type=MixingType.none,
        momentum_mixing_type=MomentumMixingType.none,
    )
    if FLASH:
        carbon.reactor = Flash(
            property_package=params,
            phase_outlet_map={"Liq": "liq_outlet", "Sol": "sol_outlet"},
            energy_balance_type=EnergyBalanceType.none,
            energy_split_basis=EnergySplittingType.none,
            momentum_balance_type=MomentumBalanceType.none,
            has_heat_transfer=False,
            has_pressure_change=False,
        )
        inlet, liquid = carbon.reactor.inlet, carbon.reactor.liq_outlet
        cv = carbon.reactor.control_volume
        equilibrium_states = (cv.properties_in[0], cv.properties_out[0])
        product = carbon.reactor.sol_outlet.flow_mol_comp[0, "C"] / RATE
    else:
        carbon.reactor = Precipitator(
            property_package_aqueous=fs.liquor_properties,
            property_package_precipitate=fs.product_properties,
        )
        inlet, liquid = carbon.reactor.aqueous_inlet, carbon.reactor.aqueous_outlet
        carbon.equilibrium = params.build_state_block(
            [0], has_phase_equilibrium=True, defined_state=False
        )
        state = carbon.equilibrium[0]
        equilibrium_states = (state,)
        charge = carbon.reactor.cv_aqueous.properties_in[0].flow_mol_comp
        mother = carbon.reactor.cv_aqueous.properties_out[0].flow_mol_comp
        carbon.charge = Constraint(
            LIQUOR, rule=lambda _, e: state.flow_mol_comp[e] / RATE == charge[e]
        )
        carbon.precipitation = Constraint(
            ("Li", "C"),
            rule=lambda _, e: mother[e] == state.flow_mol_phase_comp["Liq", e] / RATE,
        )
        product = carbon.reactor.precipitate_state_block[0].flow_mol_comp["Li2CO3"]
    for state in equilibrium_states:
        for amount in state.flow_mol_phase_comp_true.values():
            amount.setlb(0)
    carbon.splitter = Separator(
        property_package=fs.liquor_properties,
        outlet_list=["purge", "recycle"],
        split_basis=SplittingType.totalFlow,
        energy_split_basis=EnergySplittingType.none,
        momentum_balance_type=MomentumBalanceType.none,
    )
    carbon.feed = Arc(source=carbon.mixer.outlet, destination=inlet)
    carbon.mother_liquor = Arc(source=liquid, destination=carbon.splitter.inlet)
    carbon.recycle = Arc(
        source=carbon.splitter.recycle, destination=carbon.mixer.recycle
    )
    carbon.splitter.split_fraction[0, "recycle"].fix(assumptions["mother_recycle"])
    carbon.concentrate_feed = Arc(
        source=fs.concentration.concentrate, destination=carbon.mixer.concentrate
    )
    soda = carbon.mixer.soda_ash_state[0].flow_mol_comp
    for e in ("H2O", "Li", "Cl"):
        soda[e].fix(0.0)
    # Closed unless a finishing bleed is returned here (see ``return_bleed``).
    carbon.mixer.bleed_return_state[0].flow_mol_comp.fix(0.0)
    carbon.soda_ash = Constraint(expr=soda["Na"] == 2 * soda["C"])
    mother = carbon.splitter.mixed_state[0].flow_mol_comp
    carbon.water_molar_mass_kg = Param(initialize=water)
    carbon.water_kg = Expression(expr=mother["H2O"] * carbon.water_molar_mass_kg)
    carbon.nacl_mol_kg = Expression(
        expr=properties.salt_coordinate(mother["Cl"], carbon.water_kg)
    )
    carbon.solubility_mol_kg = Expression(expr=mother["Li"] / (2 * carbon.water_kg))
    # The soda dose is specified on the concentrate mass accounting basis.
    carbon.excess_carbonate_per_mol_water = Param(
        initialize=EXCESS_CARBONATE_MOL_KG * brines.WATER_MOLAR_MASS_KG
    )
    carbon.excess_carbonate = Constraint(
        expr=mother["C"] - mother["Li"] / 2
        == carbon.excess_carbonate_per_mol_water * mother["H2O"]
    )
    carbon.product_mol = Expression(expr=product)
    carbon.carbonate_mol = Expression(expr=soda["C"])
    carbon.mother = Expression(("Li", "Na", "C"), rule=lambda b, e: mother[e])
    carbon.purge = Expression(
        ("Li", "Na", "C"),
        rule=lambda b, e: carbon.splitter.purge_state[0].flow_mol_comp[e],
    )
    TransformationFactory("network.expand_arcs").apply_to(fs)
    if FLASH:
        # The Flash uses a reference feed of one raw litre per second. Its
        # mol/s rates carry the same numerical amounts as the per-litre liquor.
        for e in LIQUOR:
            carbon.feed.expanded_block.flow_mol_comp_equality[0, e].set_value(
                carbon.mixer.outlet.flow_mol_comp[0, e]
                == inlet.flow_mol_comp[0, e] / RATE
            )
            carbon.mother_liquor.expanded_block.flow_mol_comp_equality[0, e].set_value(
                liquid.flow_mol_comp[0, e] / RATE
                == carbon.splitter.inlet.flow_mol_comp[0, e]
            )


def _refuse_carbonation(fs, reason, actual, limit, units_label, **details):
    assessment = carbonation.assessment_for(fs)
    raise MaterialApplicabilityError(
        replace(assessment, details=dict(assessment.details) | details).refusal(
            "carbonation",
            reason,
            actual=actual,
            units=units_label,
            basis="crude carbonate reactor",
            limit=limit,
            evidence=(carbonation.ASSUMPTIONS["carbonation_fit"],),
        )
    )


def _equilibrium_states(carbon):
    if FLASH:
        cv = carbon.reactor.control_volume
        return cv.properties_in[0], cv.properties_out[0]
    return (carbon.equilibrium[0],)


def _check_liquor_salt(fs, flows, basis, water_mass):
    water = value(flows["H2O"] * water_mass)
    if water <= 0:
        _refuse_carbonation(
            fs, "nonpositive_solvent_water", water, "> 0", "kg/raw L", stream=basis
        )
    return carbonation.check_salt_domain(
        carbonation.backend().salt_coordinate(flows["Cl"], water),
        carbonation.assessment_for(fs),
        basis,
    )


def check_carbonation_domain(fs):
    """Check both fresh and circulating inventories before evaluating the fit."""
    assessment = carbonation.assessment_for(fs)
    carbon = fs.carbonation
    mixer = carbon.mixer
    checks = []
    for state, basis in (
        (fs.concentration.concentrate_state[0], "evaporator concentrate"),
        (mixer.mixed_state[0], "reactor mixed inlet"),
        (carbon.splitter.mixed_state[0], "mother liquor"),
        (carbon.splitter.purge_state[0], "mother liquor purge"),
        (carbon.splitter.recycle_state[0], "mother liquor recycle"),
        (mixer.recycle_state[0], "reactor recycle inlet"),
    ):
        n = state.flow_mol_comp
        if state in (carbon.splitter.recycle_state[0], mixer.recycle_state[0]) and all(
            value(flow) == 0 for flow in n.values()
        ):
            continue
        checks.append(_check_liquor_salt(fs, n, basis, carbon.water_molar_mass_kg))
    # The equilibrium state can still hold a different initial guess from
    # the mixer until the connecting balances close.
    for state in _equilibrium_states(carbon):
        _check_liquor_salt(
            fs, state.flow_mol_comp, state.name, carbon.water_molar_mass_kg
        )
    # The two feed checks are part of the public inlet assay. Retain discharge
    # and recycle checks separately from those coordinates.
    fs.model().carbonation_applicability = replace(
        assessment,
        checks=tuple(c for c in assessment.checks if c.quantity != "nacl_equivalent")
        + tuple(checks[:2]),
        details=dict(assessment.details) | {"mother_liquor_checks": tuple(checks[2:])},
    )


def check_carbonation_solution(fs):
    """Validate the dissolved-salt domain and the initialized phase branch."""
    check_carbonation_domain(fs)
    carbonation.backend().check_saturation_branch(fs.carbonation)


def partition_cake(fs, liquor, moisture, reference, destination, return_fraction):
    """Allocate crystalline LCE and proportional mother liquor to the wet cake."""
    carbon = fs.carbonation
    raw_l_h = liquor.raw_l_h
    water = brines.WATER_MOLAR_MASS_KG
    replay = reference is not None
    carbon.cake_moisture = Param(initialize=moisture, mutable=True, within=UnitInterval)
    carbon.crystal_kg_h = Expression(
        expr=carbon.product_mol * raw_l_h * CARBONATE_KG_MOL
    )
    carbon.cake_water_kg_h = Expression(
        expr=carbon.crystal_kg_h * carbon.cake_moisture / (1 - carbon.cake_moisture)
    )
    purge = carbon.splitter.purge_state[0].flow_mol_comp
    carbon.gross_mother_mol_h = Expression(LIQUOR, rule=lambda b, e: purge[e] * raw_l_h)
    carbon.cake_draw_fraction = Expression(
        expr=(
            0
            if replay
            else carbon.cake_water_kg_h / (water * carbon.gross_mother_mol_h["H2O"])
        )
    )
    if not replay:
        if value(carbon.cake_draw_fraction) > 1:
            _refuse_carbonation(
                fs,
                "crude_cake_exceeds_available_water",
                value(carbon.cake_draw_fraction),
                1,
                "fraction",
                cake_draw_fraction=value(carbon.cake_draw_fraction),
            )
        carbon.available_mother_water = Constraint(expr=carbon.cake_draw_fraction <= 1)
    carbon.cake_liquor_mol_h = Expression(
        LIQUOR, rule=lambda b, e: b.cake_draw_fraction * b.gross_mother_mol_h[e]
    )
    carbon.net_mother_mol_h = Expression(
        LIQUOR, rule=lambda b, e: b.gross_mother_mol_h[e] - b.cake_liquor_mol_h[e]
    )
    fs.model().carbonation_discharge = split_return(
        fs,
        "carbonation_mother_link",
        carbon.net_mother_mol_h,
        destination,
        return_fraction,
    )
    fs.model().carbonation_discharge["cake_liquor"] = SideStream(
        "aqueous", carbon.cake_liquor_mol_h, units.mol / units.hr
    )
    if not replay:
        carbon.external_purge_mol = Expression(
            fs.time, LIQUOR, rule=lambda b, t, e: b.net_mother_mol_h[e] / raw_l_h
        )
        carbon.external_purge = Port(
            initialize={"flow_mol_comp": carbon.external_purge_mol}
        )
    mother = {
        e: carbon.gross_mother_mol_h[e] / (water * carbon.gross_mother_mol_h["H2O"])
        for e in ("Li", "Na", "Cl")
    }
    solids = {}
    if replay:
        mother.update(Li=0, K=0.01, Cl=carbon.nacl_mol_kg + 0.01)
        solids = {
            e: carbon.crystal_kg_h * x for e, x in (("Ca", 0.00012), ("Mg", 0.00008))
        }
    return CrudeCakeState(
        carbon.crystal_kg_h,
        carbon.cake_water_kg_h,
        mother,
        solids,
        source=reference.name if replay else "carbonation material cake",
    )


def seed_equilibrium(fs):
    """Start the carbonation equilibrium at the Engine value for the current flows."""
    check_carbonation_domain(fs)
    carbon = fs.carbonation
    for state in _equilibrium_states(carbon):
        # The upstream solve can leave a finite balance residual in the free
        # Na guess. Its port balance still determines Na in the coupled solve.
        sodium = state.flow_mol_comp["Na"]
        if not sodium.fixed:
            sodium.set_value(value(sodium) - state.charge_residuals()["Na"])
        state.initialize_state()


def initialize(fs, recycle):
    """Initialize the common recycle loop from its closed-form material balance."""
    carbon = fs.carbonation
    concentrate = {
        e: value(v) for e, v in carbon.mixer.concentrate_state[0].flow_mol_comp.items()
    }
    # Precipitation removes Li and C in a 2:1 ratio, so soda demand is
    # independent of the solid yield. A fresh-charge equilibrium gives the
    # purge liquor, which is then recycled at the specified split.
    carbonate = (
        value(carbon.excess_carbonate_per_mol_water) * concentrate["H2O"]
        + concentrate["Li"] / 2
        - concentrate["C"]
    )
    if carbonate < 0:
        _refuse_carbonation(
            fs,
            "negative_carbonate_reagent",
            carbonate,
            ">= 0",
            "mol/raw L",
            soda_ash_mol_raw_l=carbonate,
        )
    soda = {"H2O": 0.0, "Li": 0.0, "Na": 2 * carbonate, "Cl": 0.0, "C": carbonate}
    state = _equilibrium_states(carbon)[-1]
    _check_liquor_salt(
        fs, concentrate, "reactor concentrate inlet", carbon.water_molar_mass_kg
    )
    for e in LIQUOR:
        state.flow_mol_comp[e].set_value(concentrate[e] + soda[e])
    state.initialize_state()
    purge = {e: value(state.flow_mol_phase_comp["Liq", e] / RATE) for e in LIQUOR}
    product = value(state.flow_mol_phase_comp["Sol", "C"] / RATE)
    if product <= 0:
        _refuse_carbonation(
            fs,
            "insufficient_lithium_for_precipitation",
            product,
            "> 0",
            "mol/raw L",
            product_mol_raw_l=product,
            fresh_li_mol_raw_l=concentrate["Li"],
            dissolved_li_mol_raw_l=purge["Li"],
        )
    mother = {e: n / (1 - recycle) for e, n in purge.items()}
    feed = {e: concentrate[e] + soda[e] + recycle * mother[e] for e in LIQUOR}
    if FLASH:
        cv = carbon.reactor.control_volume
        reactor = [(cv.properties_in, feed), (cv.properties_out, feed)]
    else:
        reactor = [
            (carbon.reactor.cv_aqueous.properties_in, feed),
            (carbon.reactor.cv_aqueous.properties_out, mother),
            (carbon.equilibrium, feed),
        ]
        carbon.reactor.precipitate_state_block[0].flow_mol_comp["Li2CO3"].set_value(
            product
        )
        for e in ("Li", "C"):
            fs.liquor_properties.split[e].set_value(100 * (1 - mother[e] / feed[e]))
    for state, amounts in (
        (carbon.mixer.soda_ash_state, soda),
        (carbon.mixer.mixed_state, feed),
        *reactor,
        (carbon.splitter.mixed_state, mother),
        (carbon.mixer.recycle_state, {e: recycle * n for e, n in mother.items()}),
        (carbon.splitter.recycle_state, {e: recycle * n for e, n in mother.items()}),
        (
            carbon.splitter.purge_state,
            {e: (1 - recycle) * n for e, n in mother.items()},
        ),
    ):
        for e, n in amounts.items():
            state[0].flow_mol_comp[e].set_value(n)
    carbon.splitter.split_fraction[0, "purge"].set_value(1 - recycle)
    seed_equilibrium(fs)


def fixed_fraction_strip(
    fs, name, complexes, ions, charges, released, fractions, spectators=()
):
    """One acid-exchange stage; the chemistry supplies charge and released ligand stoichiometry."""
    if not hasattr(fs, "acid_properties"):
        fs.acid_properties = stage.MolarFlowParameters(
            phase="aqueous",
            species=("hydrogen-cation", *ions.values(), "chloride-anion"),
        )
        organic = tuple(
            dict.fromkeys(
                (
                    *complexes.values(),
                    *(s for r in released.values() for s in r),
                    *spectators,
                )
            )
        )
        fs.loaded_properties = stage.MolarFlowParameters(
            phase="organic", species=organic
        )
        stoich = {(e, "organic", c): -1.0 for e, c in complexes.items()}
        for e in complexes:
            stoich.update(
                {
                    (e, "aqueous", ions[e]): 1.0,
                    (e, "aqueous", "hydrogen-cation"): -charges[e],
                }
            )
            stoich.update({(e, "organic", s): n for s, n in released[e].items()})
        fs.acid_exchange = stage.ExtentReactions(stoichiometry=stoich)
    fs.add_component(name, Block())
    b = getattr(fs, name)
    b.unit = SolventExtraction(
        number_of_finite_elements=1,
        heterogeneous_reaction_package=fs.acid_exchange,
        aqueous_stream={"property_package": fs.acid_properties},
        organic_stream={
            "property_package": fs.loaded_properties,
            "flow_direction": FlowDirection.backward,
        },
    )
    unit = b.unit.mscontactor
    for s in ions.values():
        unit.aqueous_inlet_state[0].flow_mol_comp[s].fix(0.0)
    b.fixed_fraction = Constraint(
        tuple(complexes),
        rule=lambda b, e: unit.heterogeneous_reaction_extent[0, 1, e]
        == fractions[e]
        * unit.organic_inlet_state[0].get_material_flow_terms("organic", complexes[e]),
    )
    b.aqueous_out = Reference(unit.aqueous[0, 1].flow_mol_comp)
    b.organic_out = Reference(unit.organic[0, 1].flow_mol_comp)
    return b


# --- Mother-liquor return ---


def condition(stream):
    """Per raw litre. Dissolved carbon is reported as carbonate equivalents."""
    acid = 2 * stream["C"]
    stock_kg = acid * flowsheet.HCL_MOLAR_MASS_KG / flowsheet.hcl_stock_fraction()
    water = (
        stream["H2O"]
        + stream["C"]
        + (stock_kg - acid * flowsheet.HCL_MOLAR_MASS_KG) / brines.WATER_MOLAR_MASS_KG
    )
    return {
        "H2O": water,
        "Li": stream["Li"],
        "Na": stream["Na"],
        "Cl": stream["Cl"] + acid,
        "CO2": stream["C"],
        "HCl31_kg": stock_kg,
    }


def mix(model, fraction, purge):
    """Return part of the carbonation purge, acidified with HCl, to the raw brine feed.

    The Separator takes the returned fraction, the Translator carries the HCl conditioning from
    liquor to extraction species, and ``fs.feed_mixer`` blends it into the extraction feed.
    The purge-to-Separator Arc is added by ``split`` once carbonation exists.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("Mother-liquor return fraction must lie in [0, 1]")
    fs = model.fs
    liquor_properties(fs)
    fs.mother_liquor_return = loop = Block()
    loop.fraction = Var(bounds=(0.0, 1.0), initialize=fraction)
    loop.fraction.fix()
    loop.splitter = Separator(
        property_package=fs.liquor_properties,
        outlet_list=["returned", "waste"],
        split_basis=SplittingType.totalFlow,
        energy_split_basis=EnergySplittingType.none,
        momentum_balance_type=MomentumBalanceType.none,
    )
    loop.return_fraction = Constraint(
        expr=loop.splitter.split_fraction[0, "returned"] == loop.fraction
    )
    loop.returned = Reference(loop.splitter.returned_state[0].flow_mol_comp)
    loop.conditioner = Translator(
        inlet_property_package=fs.liquor_properties,
        outlet_property_package=fs.aqueous_properties,
    )
    conditioner_in = loop.conditioner.properties_in[0].flow_mol_comp
    conditioner_out = loop.conditioner.properties_out[0].flow_mol_comp
    pretreated = condition(conditioner_in)
    loop.conditioned = Expression(tuple(pretreated), initialize=pretreated)
    # All liquor acidified for the extraction feed, which sizes the conditioning tanks and acid.
    # A finishing bleed returned to extraction adds its share in ``return_bleed``.
    # Use the specified split directly for equipment sizing. At zero return
    # the tank load is identically zero, even during infeasible solver trials
    # where the translated inlet can be negative under a fractional cost power.
    incoming = condition(loop.splitter.mixed_state[0].flow_mol_comp)
    loop.conditioning_load = Expression(
        tuple(incoming), initialize=lambda _, k: loop.fraction * incoming[k]
    )
    element = _liquor_element(fs)
    loop.conditioner.acidified = Constraint(
        fs.aqueous_properties.component_list,
        rule=lambda _, s: conditioner_out[s]
        == (loop.conditioned[element[s]] if element[s] in LIQUOR else 0),
    )
    fs.feed_mixer = Mixer(
        property_package=fs.aqueous_properties,
        inlet_list=["raw_brine", "conditioned_return", "bleed_return"],
        energy_mixing_type=MixingType.none,
        momentum_mixing_type=MomentumMixingType.none,
    )
    # Closed unless a finishing bleed is returned here (see ``return_bleed``).
    fs.feed_mixer.bleed_return_state[0].flow_mol_comp.fix(0.0)
    add_object_reference(loop, "feed_mixer", fs.feed_mixer)
    loop.returned_liquor = Arc(
        source=loop.splitter.returned, destination=loop.conditioner.inlet
    )
    loop.conditioned_liquor = Arc(
        source=loop.conditioner.outlet, destination=fs.feed_mixer.conditioned_return
    )
    fs.mixed_feed = Arc(
        source=fs.feed_mixer.outlet, destination=fs.extraction.mscontactor.aqueous_inlet
    )

    splitter = loop.splitter
    splitter.split_fraction[0, "returned"].set_value(fraction)
    splitter.split_fraction[0, "waste"].set_value(1 - fraction)
    for e, n in purge.items():
        splitter.mixed_state[0].flow_mol_comp[e].set_value(n)
        splitter.returned_state[0].flow_mol_comp[e].set_value(fraction * n)
        splitter.waste_state[0].flow_mol_comp[e].set_value((1 - fraction) * n)
        conditioner_in[e].set_value(fraction * n)
    feed = model.case.feeds[0]
    for s in fs.aqueous_properties.component_list:
        returned = value(loop.conditioned[element[s]]) if element[s] in LIQUOR else 0.0
        fs.feed_mixer.raw_brine_state[0].flow_mol_comp[s].fix(feed.get(s, 0.0))
        for state, n in (
            (fs.feed_mixer.conditioned_return_state, returned),
            (loop.conditioner.properties_out, returned),
            (fs.feed_mixer.mixed_state, feed.get(s, 0.0) + returned),
            (
                fs.extraction.mscontactor.aqueous_inlet_state,
                feed.get(s, 0.0) + returned,
            ),
        ):
            state[0].flow_mol_comp[s].set_value(n)
        fs.boundary[s].unfix()


def _liquor_element(fs):
    """Carbonation-liquor element carried by each extraction aqueous species."""
    return {
        s: {"water": "H2O"}.get(s, records.SPECIES_LABELS[s])
        for s in fs.aqueous_properties.component_list
    }


def return_bleed(fs, block, stream, destination):
    """Feed a finishing bleed ``stream`` (per raw litre) to its upstream bleed-return inlet.

    ``destination`` is ``"extraction"``, where the bleed is acidified like the returned mother
    liquor and enters ``fs.feed_mixer.bleed_return``, or ``"carbonation"``, where it enters
    ``fs.carbonation.mixer.bleed_return`` as is. The link constraint is added to ``block``.
    """
    if destination == "extraction":
        loop = fs.mother_liquor_return
        state = fs.feed_mixer.bleed_return_state[0].flow_mol_comp
        conditioned = condition(stream)
        block.conditioned = Expression(tuple(conditioned), initialize=conditioned)
        element = _liquor_element(fs)
        block.bleed_link = Constraint(
            fs.aqueous_properties.component_list,
            rule=lambda _, s: state[s]
            == (block.conditioned[element[s]] if element[s] in LIQUOR else 0),
        )
        for k, load in loop.conditioning_load.items():
            load.set_value(load.expr + block.conditioned[k])
    elif destination == "carbonation":
        state = fs.carbonation.mixer.bleed_return_state[0].flow_mol_comp
        block.bleed_link = Constraint(LIQUOR, rule=lambda _, e: state[e] == stream[e])
    else:
        raise ValueError(f"Unknown finishing bleed destination: {destination!r}")
    state.unfix()


def split(fs):
    """Connect the carbonation purge to the mother-liquor return Separator."""
    loop = fs.mother_liquor_return
    carbon = fs.carbonation
    source = carbon.component("external_purge")
    loop.purge = Arc(
        source=carbon.splitter.purge if source is None else source,
        destination=loop.splitter.inlet,
    )
    TransformationFactory("network.expand_arcs").apply_to(fs)
