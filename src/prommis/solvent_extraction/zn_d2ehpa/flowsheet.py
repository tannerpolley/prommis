#####################################################################################################
# “PrOMMiS” was produced under the DOE Process Optimization and Modeling for Minerals Sustainability
# (“PrOMMiS”) initiative, and is copyright (c) 2023-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory, et al. All rights reserved.
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license information.
#####################################################################################################
"""Countercurrent zinc extraction at the fixed temperature and pressure of EFCE row 41."""

from pathlib import Path
from tempfile import TemporaryDirectory

from pyomo.environ import TransformationFactory, value
from pyomo.network import Arc

from idaes.models.unit_models import Feed, Product

import numpy as np

from prommis.solvent_extraction import epcsaft
from prommis.solvent_extraction.zn_d2ehpa import chemistry

NOMINAL_AQUEOUS_FLOW_L_H = 1.0
# At 0.05 mol/h Zn, half a reporting increment in extraction (0.05 percentage
# point) allows 2.5e-5 mol/h. Resolve scaled balances to IPOPT's 1e-11 target
# and check D, pH and density independently against direct contacts.
CLOSURE_TOLERANCE = 1e-11


def _profiles(stages, aqueous, organic, packet):
    """Sweep aqueous forward using the preceding sweep's backward organic flow."""
    previous = [organic] * stages
    # Allow up to 100 full backward transits before reporting a stalled sweep.
    for _ in range(100 * stages):
        inlet = aqueous
        profiles = []
        for k in range(stages):
            outlet = chemistry.solve_contact(inlet, previous[k], packet=packet)[
                "amounts"
            ]
            profiles.append(outlet)
            inlet = {s: outlet[s] for s in aqueous}
        updated = [{s: row[s] for s in organic} for row in profiles[1:]] + [organic]
        error = (
            max(
                abs(new[s] - old[s]) / new[s]
                for new, old in zip(updated[:-1], previous[:-1], strict=True)
                for s in organic
            )
            if stages > 1
            else 0
        )
        if error <= CLOSURE_TOLERANCE:
            return profiles
        previous = updated
    raise RuntimeError(
        f"Organic profile failed to reconcile, relative change {error:g}"
    )


def build_flowsheet(
    stages=3, *, aqueous_flow_l_h=1.0, organic_flow_l_h=1.0, profiles=None
):
    """Build and initialize the native fresh-feed cascade.

    Profiles are outlet maps in mol/h. Zero-valued boundary species are fixed
    constants with deactivated feed-arc equalities, so loaded-solvent feeds are
    outside this fresh-feed model's scope.
    """
    if type(stages) is not int or stages < 1:
        raise ValueError("A positive integer stage count is required")
    packet = chemistry.load_packet()
    recipe = chemistry.packet_metadata(packet)["reference_cases"][41]
    recipe.update(aqueous_flow_l_h=aqueous_flow_l_h, organic_flow_l_h=organic_flow_l_h)
    aqueous, organic = chemistry.feed_inventory(**recipe, packet=packet)
    if profiles is None:
        profiles = _profiles(stages, aqueous, organic, packet)
    model = epcsaft.build_stages(
        chemistry.build_chemistry(packet=packet),
        aqueous,
        organic,
        stages,
        maximum_stages=stages,
        first_order=True,
        profiles=profiles,
    )
    model.case.packet = packet
    model.case.throughput = aqueous_flow_l_h / NOMINAL_AQUEOUS_FLOW_L_H
    fs = model.fs
    fs.aqueous_feed = Feed(property_package=fs.aqueous_properties)
    fs.organic_feed = Feed(property_package=fs.organic_properties)
    fs.raffinate = Product(property_package=fs.aqueous_properties)
    fs.loaded_organic = Product(property_package=fs.organic_properties)
    fs.aqueous_in = Arc(
        source=fs.aqueous_feed.outlet, destination=fs.extraction.aqueous_inlet
    )
    fs.organic_in = Arc(
        source=fs.organic_feed.outlet, destination=fs.extraction.organic_inlet
    )
    fs.aqueous_out = Arc(
        source=fs.extraction.aqueous_outlet, destination=fs.raffinate.inlet
    )
    fs.organic_out = Arc(
        source=fs.extraction.organic_outlet, destination=fs.loaded_organic.inlet
    )
    TransformationFactory("network.expand_arcs").apply_to(model)
    for arc, feed in ((fs.aqueous_in, aqueous), (fs.organic_in, organic)):
        for s, amount in feed.items():
            arc.source.flow_mol_comp[0, s].fix(amount)
            if amount:
                fs.boundary[s].unfix()
            else:
                # Both endpoints are fixed zeros, including unloaded solvent.
                arc.expanded_block.flow_mol_comp_equality[0, s].deactivate()
    for arc in (fs.aqueous_out, fs.organic_out):
        for index, flow in arc.destination.flow_mol_comp.items():
            flow.set_value(value(arc.source.flow_mol_comp[index]))
    return model


def solve_flowsheet(model, directory):
    """Solve the initialized model and retain the IPOPT log in directory."""
    epcsaft.configure_asl()
    return epcsaft.solve(
        model,
        directory,
        closure_tolerance=CLOSURE_TOLERANCE,
        throughput_normalization=model.case.throughput,
        hessian="limited-memory",
    )


def certify_flowsheet(model):
    """Audit each contact and the external streams in mol/h (charge in eq/h).

    Stage E_Zn is the organic fraction of all incoming zinc. E_overall is
    percent recovery from fresh feed. Stage D_Zn is an amount ratio and
    D_eos accounts for the calculated outlet volumes.
    """
    case, fs = model.case, model.fs
    if getattr(case, "solved_values", None) != epcsaft.solved_values(model):
        raise ValueError("An unchanged optimal solution is required")
    stages = []
    ids = case.chemistry.species
    for k in fs.stages:
        feed = {s: value(case.incoming(k, s)) for s in ids}
        amounts = {s: value(fs.stage[k].outlet[s]) for s in ids}
        native = chemistry.certify_contact(feed, amounts, packet=case.packet)
        direct = chemistry.solve_contact(
            *({s: feed[s] for s in group} for group in case.chemistry.supports),
            packet=case.packet,
        )
        native["direct"] = direct
        native["max_outlet_difference"] = max(
            abs(amounts[s] - direct["amounts"][s]) for s in ids
        )
        stages.append(native)
    streams = {
        unit.local_name: {s: value(flow) for (_, s), flow in unit.flow_mol_comp.items()}
        for unit in (fs.aqueous_feed, fs.organic_feed, fs.raffinate, fs.loaded_organic)
    }
    fresh = {**streams["aqueous_feed"], **streams["organic_feed"]}
    products = {**streams["raffinate"], **streams["loaded_organic"]}
    basis = case.packet["conservation"]["sodium_free"]
    matrix = np.array(basis["B"])
    delta = matrix @ [products[s] - fresh[s] for s in ids]
    scale = abs(matrix) @ [fresh[s] for s in ids]
    return dict(
        stages=stages,
        streams=streams,
        E_overall=100 * products["x"] / fresh["zn"],
        closure=dict(zip(basis["rows"], delta, strict=True)),
        relative_closure=dict(zip(basis["rows"], delta / scale, strict=True)),
        solution=case.solution,
    )


def main():
    """Run the one- and three-stage EFCE examples."""
    info = chemistry.packet_metadata()
    print(info["release_disposition"], info["limitations"])
    with TemporaryDirectory() as directory:
        for count in (1, 3):
            model = build_flowsheet(count)
            solve_flowsheet(model, Path(directory) / str(count))
            report = certify_flowsheet(model)
            print(
                f"{count} stage(s), overall zinc extraction {report['E_overall']:.1f}%"
            )
            for k, row in enumerate(report["stages"], 1):
                print(
                    f"Stage {k}  D_Zn {row['D_Zn']:.3f}  D_eos {row['D_eos']:.3f}  "
                    f"E_Zn {row['E_Zn']:.1%}  pH {row['pH']:.2f}  "
                    f"aqueous/organic density {row['density']['aqueous']:.1f}/{row['density']['organic']:.1f} kg/m³"
                )


if __name__ == "__main__":
    main()
