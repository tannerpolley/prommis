# Lithium solvent-extraction tutorial: setup

`lithium_produced_water_solvent_extraction-solution.ipynb` walks through a 3-stage solvent-extraction cascade, two coupled $\text{CO}_2$ bicarbonation–decarbonation flashes, and a 10-unit produced-water plant from oilfield brine to battery-grade lithium carbonate. Solve the square baseline, optimize all ten controls simultaneously, explore sodium grade limits, bleed return, BuPhen pricing, and cost uncertainty, then plug in a custom brine and solvent.

The staged API and visualization helpers live in `prommis.produced_water.produced_water_flowsheet`, with supporting models, source data, and fitted parameters under `prommis.produced_water`. Four summary figures under `assets/` show the process flowsheet, LCE market benchmarks, 33-input sensitivity, and engineering cost targets.

## Environment (64-bit Windows or Linux)

Public `epcsaft` 0.2.1 packages ship for `linux-64` and `win-64`. On macOS, use an x86-64 Linux VM, Linux container (`linux/amd64`), or a remote Linux host, and follow the Linux steps there.

Use Python 3.13 for `epcsaft-pse` 0.2.0. From a Miniforge prompt in the root of the PrOMMiS Git checkout, run:

```sh
conda create -n prommis-lithium -c conda-forge -c tannerwpolley python=3.13 epcsaft=0.2.1 reaktoro=2.13.0
conda env config vars set -n prommis-lithium PYTHONUTF8=1
conda activate prommis-lithium
pip install -e . "epcsaft-pse==0.2.0" "watertap>=1.8,<1.9" jupyterlab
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
