# Lithium solvent-extraction tutorial: setup

`lithium_produced_water_solvent_extraction-solution.ipynb` walks unit-by-unit through a 24-unit produced-water lithium plant—explicitly marking which units embed live ePC-SAFT equilibria and which use algebraic balances—then solves, costs, and optimizes the flowsheet for a given brine and solvent. Explore sodium grade limits, bleed return, BuPhen pricing, cost uncertainty, and plug-in `BrineFeed` / `SolventSystem` overrides.

The route screen compares solvent extraction with adsorption and ion exchange. The washed MS-2 HBTA/TOPO example uses Reaktoro for softening and stops when the water balance around acid recovery is incomplete. The Mars Hill D2 case continues through finishing and optimization.

The staged API and visualization helpers live in `prommis.produced_water.produced_water_flowsheet`, with supporting models, source data, and fitted parameters under `prommis.produced_water`. Figures under `assets/` provide the reusable flowsheet locators (`plot_flowsheet`), 33-input sensitivity, and engineering cost targets.

## Environment (64-bit Windows or Linux)

Public `epcsaft` 0.2.2 packages ship for `linux-64` and `win-64`. On macOS, use an x86-64 Linux VM, Linux container (`linux/amd64`), or a remote Linux host, and follow the Linux steps there.

Use Python 3.13. Both IDAES paths use `epcsaft` 0.2.2 and `epcsaft-pse` 0.3.0. From a Miniforge prompt in the root of the PrOMMiS Git checkout, run:

```sh
conda create -n prommis-lithium -c conda-forge -c tannerwpolley python=3.13 epcsaft=0.2.2 reaktoro
conda env config vars set -n prommis-lithium PYTHONUTF8=1
conda activate prommis-lithium
pip install -e . "epcsaft-pse==0.3.0" "watertap>=1.8,<1.9" jupyterlab
idaes get-extensions
```

On Ubuntu 24.04 derivatives, IDAES may report an unsupported distribution; run `idaes get-extensions --distro ubuntu2404` in the active environment.

The Miniforge installer refuses a folder whose path contains a space; if your Windows user name has one, install Miniforge to `C:\miniforge3`. Clone the repository with git rather than downloading a zip so `setuptools_scm` can read the version from git history. `PYTHONUTF8=1` ensures Python reads the retained data files as UTF-8 on Windows.

## Run

```sh
cd docs/tutorials/produced_water
jupyter lab
```

Open `lithium_produced_water_solvent_extraction-solution.ipynb` and choose **Run All**. To run it from the command line:

```sh
jupyter nbconvert --to notebook --execute --inplace lithium_produced_water_solvent_extraction-solution.ipynb
```

## Native IDAES unit models

On the native path, IDAES units use property and reaction packages for the 24-unit flowsheet. The shared `epcsaft-pse` property package uses `EpcsaftBlock` internally to evaluate equilibrium and liquid density.

| Unit | Unit model | ePC-SAFT package |
| :--- | :--- | :--- |
| Extraction | PrOMMiS `SolventExtraction` | heterogeneous reaction package `EpcsaftExtractionReactions` |
| Carbonation (solid-liquid) | IDAES `Flash` | `ConservedEquilibriumParameterBlock` (SLE) |
| Bicarbonation (three-phase) | IDAES `Flash` | `ConservedEquilibriumParameterBlock` (VLSE) |
| Decarbonation (three-phase) | IDAES `Flash` | `ConservedEquilibriumParameterBlock` (VLSE) |
| Economizer | IDAES `HeatExchanger` | `ConservedEquilibriumParameterBlock` (liquid states with sensible enthalpy) |

The three flashes route their phases to separate outlets with the `Flash` option `phase_outlet_map`. Put the IDAES checkout first on `PYTHONPATH` and start Jupyter from the same shell. [IDAES branch with phase outlet routing](https://github.com/tannerpolley/idaes-pse/tree/flash_phase_outlet_map)

```sh
export PYTHONPATH=/path/to/idaes-pse   # PowerShell: $env:PYTHONPATH="C:\path\to\idaes-pse"
export OMP_NUM_THREADS=1               # PowerShell: $env:OMP_NUM_THREADS="1"
python -c "from idaes.models.unit_models.flash import FlashData; print('phase_outlet_map' in FlashData.CONFIG)"
cd docs/tutorials/produced_water
jupyter lab
```

The check prints `True` when the branch is active.

### Released idaes-pse

With released IDAES 2.13.0, the PrOMMiS `Precipitator` takes its phase split from the conserved SLE property package. Finishing uses the PrOMMiS `ReactiveElectrolyteFlash` with the shared conserved VLSE property package and the `SensibleEconomizer`. Use the same Miniforge environment with `epcsaft=0.2.2`, leave the IDAES checkout off `PYTHONPATH`, and install the released IDAES and property packages.

```sh
pip install "idaes-pse==2.13.0" "epcsaft-pse==0.3.0"
```
