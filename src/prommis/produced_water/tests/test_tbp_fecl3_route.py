#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""TBP admission, steady-state Li attribution and illustrative purchase accounts."""

from dataclasses import replace

import pyomo.environ as pe
from pyomo.network import Port
from pyomo.util.check_units import assert_units_consistent

from idaes.core.util.model_statistics import degrees_of_freedom

import pytest

from prommis.produced_water.extraction import tbp_fecl3_accounts as accounts
from prommis.produced_water.extraction import tbp_fecl3_stages as stages
from prommis.produced_water.extraction.tbp_fecl3_route import TBPFeCl3Route
from prommis.produced_water.process.preconcentration_screening import (
    CarbonateBasis,
    prepare_feed,
)
from prommis.produced_water.process.routes import (
    MaterialApplicabilityError,
    ReturnDestination,
)
from prommis.produced_water.process.waters import (
    MOLAR_MASS,
    WATER_MOLAR_MASS_KG,
    BrineFeed,
)
from prommis.produced_water.process.whole_process import qualify_liquor


def _feed(mg=1, li=0.2, na=0):
    mol = dict(Li=li, Mg=mg, Na=na, K=0, Ca=0, Cl=2 * mg + li + na)
    return BrineFeed(
        "synthetic",
        {e: n * MOLAR_MASS[e] * 1000 for e, n in mol.items()},
        water_kg_per_l=50 * WATER_MOLAR_MASS_KG,
        temperature_c=25,
        ph=6,
    )


def _delivery(feed=None):
    feed = feed or _feed()
    return prepare_feed(
        feed,
        1,
        temperature_c=feed.temperature_c,
        pressure_pa=101325,
        carbonate=CarbonateBasis.from_assay(feed),
    )


def _section(ions, **extents):
    return stages.TBPSection({"H2O_aq": 50, **ions}, 1, extents=(extents,))


@pytest.fixture
def route():
    circuit = stages.TBPCircuitRecipe(
        sections={
            "extraction": stages.TBPSection({}, 1, extents=({"exchange_na": 0.125},)),
            "scrub": _section({"Li_aq": 0.25, "Cl_aq": 0.25}, exchange_na=0.03125),
            "strip": _section({"H_aq": 0.125, "Cl_aq": 0.125}, strip_li=0.125),
            "regeneration": _section(
                {"Na_aq": 0.25, "OH_aq": 0.25, "H_aq": 0.0625, "Cl_aq": 0.0625},
                regenerate=0.125,
                neutralize=0.0625,
            ),
        },
        organic_l_h=1,
        organic_mol_l={"Na_R_org": 0.5, "TBP_org": 1.19, "diluent_org": 2},
        recycle_fraction=0.5,
        scrub_recycle_fraction=0.5,
    )
    basis = accounts.TBPCostBasis(
        prices={
            name: accounts.Quote(2, 2020, 1.25)
            for name in (*accounts.MANDATORY, "water", "LiCl", "NaCl", "Fe(OH)3")
        },
        diluent_kg_mol=0.17,
        material="fluoropolymer lining",
        exposure_basis=dict.fromkeys(
            ("HCl", "FeCl3", "concentrated chloride"), "fixture only"
        ),
        material_factor=1.5,
        lining_usd_2023=1000,
        replacement_years=5,
        annual_maintenance_fraction=0.05,
        operating_hours_year=8000,
    )
    return TBPFeCl3Route(
        mode="exploratory",
        feed_h_mol_l=0,
        feed_fe_mol_l=0,
        fecl3_mol_l=0.25,
        pressure_pa=101325,
        circuit=circuit,
        evidence_ids=("fixed algebraic extents",),
        cost_basis=basis,
    )


def _build(route, handoff=None, **kwargs):
    model = pe.ConcreteModel()
    result = route.build(model, route.admit(handoff or _delivery()), **kwargs)
    return model, result


def _refusal(route, handoff, match=None, disposition="outside_domain"):
    model = pe.ConcreteModel()
    with pytest.raises(MaterialApplicabilityError, match=match) as error:
        route.build(model, route.admit(handoff))
    assert not model.component_map()
    result = error.value.applicability
    assert result.disposition == disposition
    assert result.evidence
    return result


@pytest.mark.unit
def test_projection_and_unknowns(route):
    feed = _feed()
    screen = route.screen(feed)
    assert screen.disposition == "exploratory"
    assert set(screen.details["measured_zero"]) == {"Ca", "K", "Na"}
    assert screen.closure.adjustment_mol_l == pytest.approx(0)
    p = route.project(feed)
    assert p.feed_mol_l["Cl"] == pytest.approx(2.2)
    assert p.model_mol_l["Cl"] == pytest.approx(2.95)
    assert p.conditioning["FeCl3"]["Fe"] == 0.25
    assert p.feed_water_mol_l == 50
    assert p.process_ph == 6 and p.calibration["evidence"] == screen.evidence
    del feed.ions_mg_l["K"]
    assert route.screen(feed).missing_analytes == ("K",)
    _refusal(route, _delivery(feed), "Missing", "data_limited")
    feed.below_detection["K"] = 1
    assert route.screen(feed).details["below_detection_mg_l"] == {"K": 1}
    feed = _feed()
    feed.ions_mg_l["Cl"] *= 0.9
    check = _refusal(route, _delivery(feed), "adjustment")
    assert check.projection.adjustment_mol_l["Cl"] == pytest.approx(0.22)


@pytest.mark.unit
@pytest.mark.parametrize("mg", [1, 2, 3, 4, 2.5, 3.00001])
def test_exact_grid_and_unqualified_outcome(route, mg):
    case = replace(route, mode="conditional")
    result = _refusal(case, _delivery(_feed(mg)), "Screening only")
    check = next(c for c in result.checks if c.quantity == "MgCl2")
    assert check.permitted == (1, 2, 3, 4)
    assert check.inside == (mg in check.permitted)
    if not check.inside:
        assert result.actual == pytest.approx(mg)
        _refusal(route, _delivery(_feed(mg)), "MgCl2")


@pytest.mark.unit
@pytest.mark.parametrize(
    "change,reason,disposition",
    [
        ({"mode": "shi_2019"}, "Shi 2019", "data_limited"),
        ({"mode": "thermodynamic"}, "not determined", "data_limited"),
        (
            {"packet_id": "iron-iii-chloride-fixed-geometry/1"},
            "Barred",
            "outside_domain",
        ),
        ({"feed_fe_mol_l": None}, "Missing", "data_limited"),
        ({"feed_h_mol_l": None}, "Missing", "data_limited"),
        ({"evidence_ids": ()}, "evidence", "data_limited"),
        ({"fecl3_mol_l": 0.4}, "Fe/Li", "outside_domain"),
        (
            {"mode": "conditional", "fresh_solvent": False},
            "Fresh solvent",
            "outside_domain",
        ),
        ({"tbp_volume_fraction": 0.7}, "TBP", "outside_domain"),
    ],
)
def test_evidence_gates(route, change, reason, disposition):
    _refusal(replace(route, **change), _delivery(), reason, disposition)


@pytest.mark.unit
def test_chloride_and_third_phase(route):
    for feed in (_feed(0, 0.001), _feed(0, 0.001, 5.999)):
        _refusal(route, _delivery(feed), "MgCl2")
    zhou = replace(
        route, diluent="Mextral DT100", fecl3_mol_l=20 / 55.845, feed_h_mol_l=0.05
    )
    result = _refusal(
        zhou, _delivery(replace(_feed(), temperature_c=20)), "third phase"
    )
    assert result.details["fe_g_l"] == pytest.approx(20)
    assert result.details["acidity_mol_l"] == 0.05


@pytest.mark.unit
@pytest.mark.parametrize("raw", [0, -1, None, float("nan"), float("inf"), True])
def test_invalid_raw(route, raw):
    _refusal(
        route,
        replace(_delivery(), raw_l_h=raw),
        "raw_l_h",
        "data_limited" if raw is None else "outside_domain",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "field,x",
    [
        ("temperature_c", 20),
        ("pressure_pa", None),
        ("pressure_pa", 0),
        ("temperature_c", float("nan")),
        ("volume_l_h", -1),
        ("volume_l_h", None),
    ],
)
def test_invalid_delivery(route, field, x):
    handoff = _delivery()
    object.__setattr__(handoff.liquid, field, x)
    _refusal(
        route, handoff, disposition="data_limited" if x is None else "outside_domain"
    )


@pytest.mark.unit
def test_live_charge_and_water(route):
    handoff = _delivery()
    handoff.liquid.mol_h["Cl"] += 1
    _refusal(route, handoff, "charge")
    handoff = _delivery()
    del handoff.liquid.mol_h["H2O"]
    _refusal(route, handoff, "Missing", "data_limited")
    handoff = _delivery()
    handoff.liquid.mol_h["B"] = 0.1
    _refusal(route, handoff, "Unsupported impurity")


@pytest.mark.unit
def test_stale_admission(route):
    model = pe.ConcreteModel()
    admission = route.admit(_delivery())
    refused = replace(
        admission,
        applicability=replace(admission.applicability, disposition="data_limited"),
    )
    for invalid in (
        refused,
        replace(admission, accepted_inputs={}),
        replace(
            admission, applicability=replace(admission.applicability, route="other")
        ),
    ):
        with pytest.raises(MaterialApplicabilityError):
            route.build(model, invalid)
    route.circuit.sections["scrub"].extents[0]["exchange_na"] = 0.015625
    with pytest.raises(MaterialApplicabilityError, match="stale"):
        route.build(model, admission)
    admission.handoff.liquid.mol_h["Li"] *= 2
    with pytest.raises(MaterialApplicabilityError):
        route.build(model, admission)
    assert not model.component_map()


@pytest.mark.unit
@pytest.mark.parametrize("contaminant", ["Fe_aq", "H_aq", "TBP_org", "Mg_aq", "Ca_aq"])
def test_unpolished_outlet(route, contaminant):
    aq = route.circuit.sections["strip"].aqueous_mol_l
    aq[contaminant] = aq.get(contaminant, 0) + 0.125
    aq["Cl_aq"] += stages.CHARGES.get(contaminant, 0) * 0.125
    _refusal(route, _delivery(), "impurity|acid|Unsupported")


@pytest.mark.component
@pytest.mark.solver
def test_square_fixture(route):
    solver = pe.SolverFactory("ipopt")
    if not solver.available(False):
        pytest.skip("IPOPT required")
    model, result = _build(route, square=True, square_solver=solver)
    assert degrees_of_freedom(model) == 0
    assert_units_consistent(model)
    model.tbp_train.verify_conservation()
    stages.assert_no_duplicate_equilibrium_wrappers(model)
    assert (
        max(
            abs(pe.value(row.body - row.lower))
            for row in model.component_data_objects(pe.Constraint, active=True)
        )
        <= 1e-7
    )
    assert result.liquor_port is model.fs.tbp.liquor_port
    assert result.liquor.volume_m3_h == 0.001
    assert result.liquor.temperature_k == 298.15
    assert result.liquor.pressure_pa == 101325
    assert pe.value(result.liquor.water_mol_h) == pytest.approx(50)
    assert pe.value(result.liquor.species_mol_h["Li"]) == pytest.approx(0.125)
    qualify_liquor(result.liquor, {"concentrate_li_mol_kg": 1}).require_admissible()
    assert result.process_case == "exploratory" and result.controls
    assert result.duties["power"].quantity > 0


@pytest.mark.unit
def test_conditioned_provenance(route):
    # Concentrate two raw litres into one, retaining all Li and removing water.
    raw = _delivery(_feed(0.5, 0.1))
    conditioned = replace(
        raw,
        raw_l_h=2,
        liquid=_delivery().liquid,
        conditioning_operations=("water removal",),
    )
    model, result = _build(route, conditioned)
    assert result.liquor.raw_l_h == 2
    b = model.fs.tbp
    assert pe.value(b.fresh_li) == pytest.approx(0.2)
    assert model.tbp_train.ledgers["extraction_fresh"]["Li_aq"] == pytest.approx(0.2)
    assert pe.value(b.gross_scrub_li) == pytest.approx(0.21875)
    assert pe.value(b.external_licl) == pytest.approx(0.125)
    assert pe.value(b.product_feed_li) == pytest.approx(0.1)
    assert pe.value(b.product_scrub_li) == pytest.approx(0.025)
    assert pe.value(b.R_feed) == pytest.approx(0.5)
    assert pe.value(b.R_net) == pytest.approx(0)
    assert pe.value(b.purge_li) == pytest.approx(0.03125)
    assert pe.value(
        b.product_feed_li + b.purge_feed_li + b.raffinate_li
    ) == pytest.approx(0.2)
    assert pe.value(b.product_scrub_li + b.purge_scrub_li) == pytest.approx(0.03125)
    assert pe.value(b.raffinate_li) == pytest.approx(0.075)
    assert pe.value(
        b.fresh_li
        + b.external_licl
        - b.product_li
        - b.purge_li
        - b.raffinate_li
        - result.side_streams["aqueous_bleed"].components["Li"]
    ) == pytest.approx(0)
    assert result.applicability.projection.conditioning["FeCl3"]["Fe"] == 0.125
    assert result.applicability.details["delivered_l_per_raw_l"] == 0.5


@pytest.mark.unit
def test_return(route):
    model, result = _build(route)
    with pytest.raises(ValueError, match="destination"):
        result.connect_return(fraction=0.5)
    with pytest.raises(ValueError, match="fraction"):
        result.connect_return(fraction=1.1)
    fs = model.fs
    amounts = result.side_streams["aqueous_bleed"].components
    fs.wash_in = pe.Var(fs.time, tuple(amounts), units=pe.units.mol / pe.units.hr)
    fs.receiver = Port(initialize={"flow_mol_comp": fs.wash_in})
    destination = ReturnDestination("wash", fs.receiver, tuple(amounts))
    split = result.connect_return(destination=destination, fraction=0.25)
    assert degrees_of_freedom(model) == 0
    assert pe.value(fs.wash_in[0, "Li"]) == pytest.approx(0.25 * 0.09375)
    fs.tbp_wash_split.fraction.set_value(0.75)
    assert pe.value(split["purged"].components["Li"]) == pytest.approx(0.25 * 0.09375)
    assert pe.value(split["returned"].components["Li"]) == pytest.approx(0.75 * 0.09375)


def _cost(result):
    return sum(pe.value(p.rate * p.price) for p in result.costing.purchases.values())


@pytest.mark.unit
def test_prices_and_purchases(route):
    route = replace(
        route,
        circuit=replace(
            route.circuit,
            entrainment_fraction=0.03125,
            loss_fraction=0.03125,
            dissolution_fraction=0.015625,
        ),
    )
    model, result = _build(route)
    costs = result.costing
    assert len(costs.equipment) == 8
    assert pe.value(costs.purchases["HCl"].rate) == pytest.approx(0.1875 * 0.036461)
    assert pe.value(costs.purchases["NaOH"].rate) == pytest.approx(0.25 * 0.039997)
    assert pe.value(costs.purchases["FeCl3"].rate) == pytest.approx(0.5 * 0.16220)
    assert pe.value(costs.purchases["LiCl"].rate) == pytest.approx(0.125 * 0.042394)
    for name in ("TBP", "diluent"):
        assert costs.first_fill[name].mass_kg > 0
        assert costs.first_fill[name].price_usd_kg == 2.5
        assert pe.value(costs.aqueous_dissolution_kg_h[name]) > 0
        assert pe.value(costs.purchases[name].rate) > pe.value(
            costs.aqueous_dissolution_kg_h[name]
        )
    u = pe.units
    assert pe.value(u.convert(costs.purchases["HCl"].price, u.USD_2023 / u.kg)) == 2.5
    lining = costs.purchases["tbp_lining"]
    assert pe.value(lining.rate * lining.price) == pytest.approx(1500 * 0.25 / 8000)
    burdens = accounts.reagent_burdens(
        costs, pe.value(model.fs.tbp.product_feed_li) * 0.006941, 0.003
    )
    assert burdens["HCl"] == pytest.approx(
        (0.1875 * 0.036461 / 0.0006941, 0.1875 * 0.036461 / 0.003 * 1000)
    )
    assert accounts.STOICHIOMETRIC_KG_KG_LI == pytest.approx(
        {"HCl": 5.25, "NaOH": 5.76}, abs=0.01
    )
    assert accounts.fe_replacement(20, 17.2, 0.75) == pytest.approx(
        (2.8, 10.8), abs=0.05
    )
    assert accounts.fe_replacement(17, 17.2, 0.75) == pytest.approx((-0.2, 0))


@pytest.mark.unit
def test_makeup_sensitivity(route):
    base, result = _build(route)
    for field, name in (
        ("scrub_recycle_fraction", "LiCl"),
        ("recycle_fraction", "TBP"),
    ):
        circuit = replace(route.circuit, **{field: 0.75})
        case, higher = _build(replace(route, circuit=circuit))
        assert pe.value(case.fs.tbp.R_feed) == pytest.approx(
            pe.value(base.fs.tbp.R_feed)
        )
        assert pe.value(higher.costing.purchases[name].rate) < pe.value(
            result.costing.purchases[name].rate
        )
        assert _cost(higher) < _cost(result)
        if name == "LiCl":
            assert pe.value(case.fs.tbp.R_net) > pe.value(base.fs.tbp.R_net)
            assert (
                pe.value(higher.side_streams["aqueous_bleed"].components["Li"])
                < 0.09375
            )
        else:
            assert pe.value(
                higher.side_streams["organic_purge"].components["TBP_org"]
            ) < pe.value(result.side_streams["organic_purge"].components["TBP_org"])
    _, higher = _build(replace(route, fecl3_mol_l=0.30))
    assert _cost(higher) - _cost(result) == pytest.approx(0.05 * 0.16220 * 2.5)


@pytest.mark.unit
@pytest.mark.parametrize("chemical", (*accounts.MANDATORY, "LiCl", "water", "NaCl"))
def test_mandatory_price(route, chemical):
    prices = route.cost_basis.prices
    rates = dict.fromkeys(prices, 1)
    if chemical in accounts.MANDATORY:
        with pytest.raises(ValueError, match=chemical):
            accounts.purchases(
                {k: v for k, v in rates.items() if k != chemical}, route.cost_basis
            )
    del prices[chemical]
    with pytest.raises(ValueError, match=chemical):
        accounts.purchases(rates, route.cost_basis)
    for price in (None, -1, 0, float("nan"), float("inf")):
        prices[chemical] = accounts.Quote(price, 2023, 1)
        with pytest.raises(ValueError, match=chemical):
            accounts.purchases(rates, route.cost_basis)


@pytest.mark.unit
@pytest.mark.parametrize(
    "change",
    [
        {"material": "carbon steel"},
        {"material": "carbon-steel"},
        {"material": "Carbon   Steel A36"},
        {"material": "mild steel"},
        {"material": "MILD_STEEL"},
        {"replacement_years": None},
        {"exposure_basis": {}},
        {"material_factor": 0},
    ],
)
def test_corrosion_basis(route, change):
    with pytest.raises(ValueError, match="material"):
        replace(route.cost_basis, **change).validate()


@pytest.mark.unit
def test_incomplete_delivery_and_conditioning(route):
    handoff = _delivery()
    del handoff.liquid.mol_h["Mg"]
    _refusal(route, handoff, "Missing", "data_limited")
    handoff = _delivery()
    handoff.liquid.mol_h["Mg"] = float("nan")
    _refusal(route, handoff, "Invalid delivered")
    conditioned = replace(_delivery(), conditioning_operations=("concentration",))
    _refusal(route, replace(conditioned, raw_l_h=0.5), "cannot create")
    _refusal(
        route,
        replace(conditioned, qualification_findings=({"closure": {"passed": False}},)),
        "failed closure",
    )
    _refusal(route, replace(_delivery(), raw_l_h=2), "Direct delivery")


@pytest.mark.unit
def test_fixed_fixture_only(route):
    extraction = route.circuit.sections["extraction"]
    route.circuit.sections["extraction"] = replace(
        extraction, aqueous_mol_l={"Li_aq": 1}
    )
    _refusal(route, _delivery(), "live delivery")
    route.circuit.sections["extraction"] = replace(extraction, extents=())
    _refusal(route, _delivery(), "extents")
    route.circuit.sections["extraction"] = replace(
        extraction, extents=({"exchange_na": 0.3},)
    )
    _refusal(route, _delivery(), "exceeds available Li")


@pytest.mark.unit
def test_carrier_replacement_and_solids(route):
    # Feed FeCl3 and NaOH to the regeneration section and reject the solid.
    regen = route.circuit.sections["regeneration"]
    regen.aqueous_mol_l.update(Fe_aq=0.03125, Cl_aq=0.15625)
    regen.extents[0]["precipitate"] = 0.03125
    _refusal(route, _delivery(), "solids route")
    circuit = replace(route.circuit, solids_route=True)
    _refusal(replace(route, circuit=circuit), _delivery(), "exceeds available OH")
    regen.aqueous_mol_l.update(Na_aq=0.28125, OH_aq=0.28125)
    _, result = _build(replace(route, circuit=circuit))
    solid = result.costing.purchases["Fe(OH)3"]
    assert solid.classification == "waste"
    assert pe.value(solid.rate) == pytest.approx(0.03125 * 0.106869)
    assert pe.value(result.costing.purchases["FeCl3"].rate) == pytest.approx(
        0.53125 * 0.1622
    )
    with pytest.raises(ValueError, match="makeup"):
        accounts.purchases(
            dict.fromkeys(accounts.MANDATORY, 1) | {"FeCl3": -0.2}, route.cost_basis
        )


@pytest.mark.unit
def test_no_scrub_li_credit(route):
    original, _ = _build(route)
    route.circuit.sections["scrub"] = _section({})
    clean, result = _build(route)
    assert "LiCl" not in result.costing.purchases
    assert pe.value(clean.fs.tbp.R_feed) == pytest.approx(0.625)
    assert pe.value(clean.fs.tbp.R_feed) == pytest.approx(pe.value(clean.fs.tbp.R_net))
    assert pe.value(original.fs.tbp.R_feed) < pe.value(clean.fs.tbp.R_feed)


@pytest.mark.unit
def test_alternative_regenerant_costs(route):
    prices = route.cost_basis.prices
    for name, mass in (("Mg(OH)2", 0.058321), ("MgCO3", 0.0843161)):
        prices[name] = accounts.Quote(1, 2023, 1)
        purchases = accounts.purchases(
            dict.fromkeys(accounts.MANDATORY, 0) | {name: 1}, route.cost_basis
        )
        assert pe.value(purchases[name].rate) == pytest.approx(mass)


@pytest.mark.unit
@pytest.mark.parametrize("recycle", [0, 0.5])
@pytest.mark.parametrize("carrier", [0.10, 0.15])
def test_carrier_required_before_regeneration(route, recycle, carrier):
    circuit = replace(route.circuit, recycle_fraction=recycle)
    circuit.organic_mol_l.update(Na_R_org=carrier, TBP_org=2.19 - 2 * carrier)
    _refusal(replace(route, circuit=circuit), _delivery(), "exceeds available Na_R_org")


@pytest.mark.unit
@pytest.mark.parametrize("free", [0.75 * 3.65 - 1, 50])
def test_tbp_inventory_gate(route, free):
    route.circuit.organic_mol_l["TBP_org"] = free
    _refusal(route, _delivery(), "TBP from inventory")


@pytest.mark.component
@pytest.mark.solver
@pytest.mark.parametrize(
    "ratio,amount,count", [(3, 0.07, 3), (7, 0.13, 2), (15, 0.11, 1)]
)
def test_decimal_strip_exhaustion(route, ratio, amount, count):
    if not pe.SolverFactory("ipopt").available(False):
        pytest.skip("IPOPT required")
    sections = route.circuit.sections
    sections["strip"] = stages.TBPSection(
        {"H2O_aq": 50, "H_aq": amount * ratio, "Cl_aq": amount * ratio},
        ratio,
        stages=count,
        extents=({"strip_li": amount / count},) * count,
    )
    sections["regeneration"].extents[0]["regenerate"] = amount
    model, result = _build(route, square=True)
    model.tbp_train.verify_conservation()
    assert pe.value(result.liquor.species_mol_h["Li"]) == pytest.approx(amount)
    assert pe.value(result.liquor.species_mol_h["H"]) == pytest.approx(0, abs=1e-10)
