# Lithium solvent-extraction tutorial: setup

`lithium_produced_water_solvent_extraction-solution.ipynb` follows six decisions from produced-water selection through optimization against the Low, Medium and High carbonate prices. The tutorial compares separation technologies and thermodynamic models before selecting a solvent, solves four extraction cascades, and follows the selected Mars Hill D2EHDTPA/BuPhen plant through stripping, crude carbonation, bicarbonation and recrystallization. It solves the ten-control plant live, including an optional finishing-bleed return. Sensitivities and resource-recovery comparisons use retained study records.

The staged API is in `prommis.produced_water.produced_water_flowsheet`. Its unit models are in `prommis.produced_water.lithium_extraction`, with the source data, fitted parameters and retained results they read
under its `data/` folder. The notebook checks its stage results and annual-cost reconciliations against those retained
results, which come from the [Lithium_Extraction](https://github.com/tannerpolley/Lithium_Extraction) project,
and stops with an error if one is outside its limit. The exported five-water campaign archive keeps the selected
records’ stream quantities and annual cost and production accounts. That project owns the models and data; this copy is written by its
`scripts/export_prommis.py`.

## Run All

Open the notebook in a 64-bit Linux or Windows conda kernel and choose **Run All**. The first cell checks the active kernel, installs missing dependencies into that environment, and locates IPOPT. Initial downloads require network access. In [Google Colab](https://colab.research.google.com/github/tannerpolley/prommis/blob/lithium-extraction-tutorials/docs/tutorials/produced_water/lithium_produced_water_solvent_extraction-solution.ipynb), the first conda installation can restart the kernel. Choose **Run All** again after the restart. An already configured kernel uses its local packages.

## Environment (64-bit Windows or Linux)

Public Engine 0.2.1 packages ship for `linux-64` and `win-64`. On macOS, use an x86-64 Linux VM, Linux container (linux/amd64), or a remote Linux host, and follow the Linux steps there.

Use Python 3.13 for epcsaft-pse 0.2.0. From a Miniforge prompt in the root of the PrOMMiS Git checkout, run

```sh
conda create -n prommis-lithium -c conda-forge -c tannerwpolley python=3.13 epcsaft=0.2.1 reaktoro=2.13.0
conda env config vars set -n prommis-lithium PYTHONUTF8=1
conda activate prommis-lithium
pip install -e . "epcsaft-pse==0.2.0" "watertap>=1.8,<1.9" jupyterlab
idaes get-extensions
```

On Ubuntu 24.04 derivatives such as Zorin OS 18, IDAES may report an unsupported distribution. Run `idaes get-extensions --distro ubuntu2404` in the active environment.

The Miniforge installer refuses a folder whose path contains a space; if your Windows user name has one, install
Miniforge to `C:\miniforge3`. Clone the repository with git rather than downloading a zip: PrOMMiS reads its version
from the git history. `PYTHONUTF8=1` makes Python read the retained data files as UTF-8 on Windows.

## Run

```sh
cd docs/tutorials/produced_water
jupyter lab
```

Open the notebook and choose *Run All*. To run it without opening it:

```sh
jupyter nbconvert --to notebook --execute --inplace lithium_produced_water_solvent_extraction-solution.ipynb
```

The helper functions the notebook calls are the `lithium_*_tools.py` files beside it. The public epcsaft 0.2.1
conda release was built from Engine commit `bee4ae80`.
