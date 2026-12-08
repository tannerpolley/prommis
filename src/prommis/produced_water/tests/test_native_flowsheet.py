#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Phase routing, element conservation and coupled produced-water benchmarks."""

from dataclasses import replace

import pyomo.environ as pe
from pyomo.util.check_units import assert_units_consistent

from idaes.core import EnergyBalanceType, FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.unit_models import Flash
from idaes.models.unit_models.flash import FlashData

import pytest

from prommis.produced_water import native_flowsheet as native
from prommis.produced_water import produced_water_flowsheet as plant
from prommis.produced_water.finishing.finishing import K_FIT
from prommis.produced_water.native_properties import EpcsaftElectrolyteParameterBlock

pytest.importorskip("epcsaft.examples.li_bicarbonate.model")
pytest.importorskip("epcsaft_pse")
pytestmark = pytest.mark.skipif(
    "phase_outlet_map" not in FlashData.CONFIG,
    reason="requires configurable IDAES Flash outlets",
)


@pytest.mark.component
def test_flash_initialize_and_report(capsys):
    # pylint: disable-next=import-error
    from epcsaft.examples.li_bicarbonate.model import case

    m = pe.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    engine, problem = case(
        293.15,
        5e5,
        interaction=K_FIT,
        nacl=0.025,
        kcl=0.0002,
        extended_temperature=True,
    )
    m.fs.params = EpcsaftElectrolyteParameterBlock(engine=engine, problem=problem)
    m.fs.flash = f = Flash(
        property_package=m.fs.params,
        phase_outlet_map=native.PHASE_OUTLETS,
        energy_balance_type=EnergyBalanceType.none,
        has_heat_transfer=False,
        has_pressure_change=False,
    )
    state = f.control_volume.properties_in[0]
    state.flow_mol_comp.fix()
    state.flow_mol_comp["chloride"].fix(0.015)
    state.flow_mol_comp["carbon"].fix(5.0051)
    state.temperature.fix(293.15)
    state.pressure.fix(5)
    f.control_volume.properties_out[0].temperature.fix(293.15)
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 0
    f.initialize()
    f.report()
    output = capsys.readouterr().out
    assert all(name in output for name in native.PHASE_OUTLETS.values())
    assert pe.value(f.liq_outlet.flow_mol_comp[0, "lithium"]) == pytest.approx(
        2.029739693, abs=1e-7
    )
    assert pe.value(f.sol_outlet.flow_mol_comp[0, "lithium"]) / 2 == pytest.approx(
        0.985130154, abs=1e-7
    )
    for key in ("lithium", "sodium", "potassium", "chloride"):
        assert pe.value(f.vap_outlet.flow_mol_comp[0, key]) == 0
    for key in m.fs.params.component_list:
        total = sum(
            pe.value(getattr(f, name).flow_mol_comp[0, key])
            for name in native.PHASE_OUTLETS.values()
        )
        assert total == pytest.approx(pe.value(f.inlet.flow_mol_comp[0, key]), abs=1e-8)


def check_flash_balances(unit):
    # Atom and charge accounting on actual inlet and outlet species, independent
    # of the six projected coordinates used by the IDAES material balances.
    # pylint: disable-next=import-error
    from epcsaft.examples.li_bicarbonate.model import CL, GAS, LI, NA, OH, B, C, H, K, W

    formula = {
        W: {"H": 2, "O": 1},
        LI: {"Li": 1, "charge": 1},
        C: {"C": 1, "O": 3, "charge": -2},
        GAS: {"C": 1, "O": 2},
        B: {"H": 1, "C": 1, "O": 3, "charge": -1},
        H: {"H": 3, "O": 1, "charge": 1},
        OH: {"H": 1, "O": 1, "charge": -1},
        NA: {"Na": 1, "charge": 1},
        K: {"K": 1, "charge": 1},
        CL: {"Cl": 1, "charge": -1},
        "Li2CO3": {"Li": 2, "C": 1, "O": 3},
    }
    species_out = unit.control_volume.properties_out[0].flow_mol_phase_comp_true
    residual = {}
    for element in ("Li", "Na", "K", "Cl", "C", "H", "O", "charge"):
        answer = sum(
            pe.value(v) * formula[j].get(element, 0)
            for (_, j), v in species_out.items()
        )
        feed = sum(
            pe.value(v) * formula[j].get(element, 0)
            for j, v in unit.feed_mol_comp.items()
        )
        residual[element] = answer - feed
        assert abs(residual[element]) < 1e-8
    masses = {
        "H": 1.008,
        "O": 15.999,
        "Li": 6.94,
        "C": 12.011,
        "Na": 22.99,
        "K": 39.098,
        "Cl": 35.453,
    }
    assert abs(sum(masses[j] * residual[j] for j in masses) / 1000) < 1e-9


@pytest.mark.component
@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("square", (26638.94, 99.993, 26.3, 92.01)),
        ("optimum", (16052.79, 99.975, 100.0, 89.34)),
        ("return", (15873.10, 99.975, 100.0, 90.69)),
        ("custom", (8270.82, 99.975, 100.0, 96.28)),
    ],
)
def test_full_plant(scenario, expected):
    options = {"square_start": scenario == "square"}
    if scenario == "return":
        options["bleed_return"] = "carbonation"
    if scenario == "custom":
        assay = plant.BrineFeed.from_site("MarsHill").ions_mg_l | {"Li": 380.0}
        options.update(
            brine=plant.BrineFeed("CustomSite", assay),
            solvent=replace(plant.D2EHDTPA_BUPHEN, unit_prices={"BuPhen": 35.0}),
        )
    model = native.build(**options)
    plant.set_operating_conditions(model)
    plant.set_scaling(model)
    plant.initialize_system(model)
    assert degrees_of_freedom(model) == 0
    row = plant.solve_system(model)
    plant.add_costing(model)
    if scenario != "square":
        row = plant.optimize_model(
            model, bleed_return_fraction=float(scenario == "return")
        )
        assert degrees_of_freedom(model) == 10
    for col, target, precision in zip(
        ("total_usd_t", "purity_pct", "Na_ppm", "overall_pct"),
        expected,
        (0.005, 0.0005, 0.05, 0.005),
        strict=True,
    ):
        assert row[col] == pytest.approx(target, abs=precision)
    assert pe.value(
        model.fs.delivered_cost_usd_y / model.fs.finished_t_y
    ) == pytest.approx(expected[0], abs=0.005)
    assert abs(row["li_closure_kg_h"]) < 1e-6
    for unit in (model.fs.bicarbonation, model.fs.decarbonation):
        assert isinstance(unit, Flash)
        check_flash_balances(unit)
