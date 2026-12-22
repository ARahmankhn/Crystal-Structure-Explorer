# AlloyPhase | Computational materials laboratory

## Launch the local platform

Use Python 3.12 and install the base environment as described below, or run
`docker compose up --build` from this directory and open http://localhost:8501.
The container binds to the local machine and keeps results in the research volume.
Optional engines require additional dependencies and operator configuration.

Start in **Binary phase diagrams** and run the educational Cu–Ni example.
Open **Research projects** to save the latest equilibrium or kinetics result
with a project name and notes. Return to download a verified ZIP containing
the inputs and output tables. SQLite stores archives under runs/library.
Back up the runs directory while the app is stopped. All sessions share this
library. Keep the service private. There is no user authentication or tenant isolation.

To create a standalone private snapshot from the platform branch, sign into
GitHub CLI as ARahmankhn, configure Git author details and run
`python publish_private.py` from the cloned branch. It publishes the committed
HEAD tree to a new private AlloyPhase repository and leaves the original
repository unchanged. Local run data and uncommitted changes are excluded.


A Streamlit materials laboratory developed from the Crystal Structure Explorer scaffold.
Version 0.7 adds a generalized binary multiphase Gibbs-field pilot, scoped kinetic databases,
MLIP trajectory acquisition and interface mobility fitting, precipitation/coarsening,
CALPHAD-gated TTT/CCT and experimental rate holdout with conditional uncertainty.
See [v0.7 kinetics documentation](docs/kinetics-v07.md) and the new Kinetics, TTT/CCT & UQ workspace.
Version 0.5 adds automated pair-correlation SQS, restartable multi-model calculation
campaigns, active-learning acquisition, classical MACE reference thermodynamic
integration, Slurm/PBS job staging and a Gibbs-to-TDB prediction workflow. It
retains v0.4 thermodynamic assessment and v0.3 finite-temperature workflows.
Version 0.6 extends the optional OpenPhase integration to grain growth,
binary solidification, local eutectic and NiTi precipitation; includes CALPHAD
constitutive handoffs, MACE/CHGNet material evidence, native VTS analysis and
actual short native driver tests.
Version 0.5.1 added an optional OpenPhase phase-field pilot downstream of
thermodynamics: stable tie-line linearisation, verified native input staging,
operator-owned execution and serial VTS phase-field means.

## Run locally

Python 3.12 is the tested environment. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. No account, API key or GPU is needed for the basic CALPHAD and crystal workspaces. Optional calculation engines may need downloaded models, local executables or HPC resources.

### Binary phase diagrams

1. Choose the bundled **educational Cu–Ni demonstration** or upload an authorised TDB.
2. Select two distinct elements contained in the database; compatible phases are
   filtered automatically and all are included by default.
3. Set temperature, pressure and mesh resolution. Calculate the equilibrium diagram.
4. Explore coloured stability fields and calculated coexistence endpoints. Inspect
   a sampled temperature/composition to obtain equilibrium phase fractions,
   individual phase compositions and Gibbs energy. Optionally map conventional
   boundary lines and download the mapped PNG.
5. Download the mesh CSV, phase-vertex CSV, input TDB and provenance JSON.

The database's Gibbs energy model determines the result. The bundled Cu–Ni TDB is
an original ideal-solution educational model using rounded illustrative melting
parameters, not a literature assessment. The separate v0.4 assessment workspace demonstrates comparison against
published Cu–Ni observations, but the bundled educational database is not validated. Other binary systems require
a compatible, trusted thermodynamic database. The solver cannot predict arbitrary
element pairs from elemental identities alone.

### Crystal structures

Select the bundled ideal FCC copper structure or upload a single CIF. Inspect
formula, density, lattice parameters, volume, sites/occupancies, symmetry and a
rotatable Cartesian unit cell; export CIF or site CSV. Reported crystallographic
symmetry is inferred at the selected numerical tolerance. Partial occupancy is
shown as a site species mixture, not converted to an explicit atomistic configuration.

## Atomistic phase stability (v0.2)

Select **Atomistic phase stability** in the sidebar. Choose two supported metals,
candidate prototypes, compositions, optional ordered CIFs, a calculator and
relaxation settings. The program creates pure endmembers and alloy configurations,
evaluates energies/forces/stress and computes a model-specific sampled 0 K hull.
Select the same candidate set and relaxation settings for another model to
compare independent formation-energy hulls. Download the energy table, hull,
provenance and initial/final structures together.

### Install optional ML interatomic potentials

Use Python 3.12 and a virtual environment. On a CPU-only machine install the
compatible CPU PyTorch wheel first:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-mlip.txt
```

For a GPU, use the official PyTorch installation selector for a compatible CUDA
build of 2.7.1 before installing requirements-mlip.txt. MACE and CHGNet may also
be installed separately using requirements-mace.txt and requirements-chgnet.txt.
No model weights are committed. MACE uses its official checkpoint cache/download,
while CHGNet loads packaged checkpoints. Only use trusted model files.

### DFT calculations

Install Quantum ESPRESSO separately (Linux/WSL or an HPC node recommended).
Configure the operator-owned executable and UPF paths. See
[atomistic workflow instructions](docs/atomistic-workflow.md) for setup,
convergence and the CLI. PBE and PBEsol are supported; use pseudopotentials
appropriate to the selected functional. Do not reuse inconsistent energies.

The 0 K atomistic engine alone is not a finite-temperature phase-diagram predictor.
See [scientific assumptions and verification](docs/atomistic-workflow.md).

## Finite-temperature thermodynamics (v0.3)

Choose **Finite-temperature thermodynamics** in the sidebar. Calculate harmonic
Helmholtz energies from actual MACE/CHGNet/DFT displaced forces; fit ICET cluster
expansions and integrate canonical Monte Carlo samples; stage and execute
LAMMPS/Calphy ordered-solid and liquid classical free-energy jobs; combine
compatible Gibbs samples to construct a temperature–composition phase map.
The interface includes a synthetic illustration and a computed, constrained
Cu–Ni Monte Carlo benchmark. The CLI supports independent local/HPC jobs and
staging or executing Calphy grids.

Install and configure optional engines using [the finite-temperature guide](docs/finite-temperature.md).
Actual execution records are in [v0.3 benchmarks](data/benchmarks/cuni_thermal/README.md).
Constrained Helmholtz calculations and incomplete occupational solid basins are
not assessed Gibbs models. A quantitative solid/liquid phase diagram requires
complete, consistently referenced free energies of all relevant phases and
independent convergence and experimental validation.

## Verification

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests include the analytic ideal-solution tie line and lever rule, pure-endmember
phase stability, reversal of element order, fraction and composition balance,
same-phase miscibility gaps, input validation, phase mapping, CIF geometry and
Streamlit end-to-end smoke tests.

See [scientific methods and limitations](docs/scientific-method.md) for the model
equations and evidence requirements, and [development roadmap](docs/roadmap.md)
for the DFT/MLIP integration sequence.

## Project layout

- `app.py`: Streamlit entry point and workspace navigation
- `components/`: views, plots and interactive controls
- `utils/`: reusable crystal and equilibrium routines
- `data/`: original demonstration inputs; no commercial thermodynamic databases
- `tests/`: scientific regression and UI smoke tests
- `docs/`: algorithm assumptions, validation criteria and research roadmap

### Actual v0.2 smoke benchmarks

See [relaxed FCC MACE/CHGNet outputs](data/benchmarks/cuni_mlip/) and
[three-engine fixed-geometry integration test](data/benchmarks/cuni_compact_single_point/).
These are actual computation records, **not** experimentally or numerically
convergence-validated reference phase diagrams.

## Thermodynamic assessment (v0.4)

Choose **Finite-temperature thermodynamics** for QHA and MACE–LAMMPS MD,
and **Thermodynamic assessment** to fit complete Gibbs-energy samples and
export a pycalphad-readable TDB, stage or execute native ESPEI, score
experimental holdouts and propagate parameter uncertainties into phase
boundary bands. Install optional requirements-assessment.txt and
requirements-mace-lammps.txt (plus Phonopy and trusted model weights).

See the [v0.4 guide](docs/assessment-workflow.md) for commands and assumptions,
[experimental data sources](data/experimental/README.md), and
[actual pilot artifacts](data/benchmarks/cuni_v04/README.md).
The synthetic Gibbs fixture is not DFT/MLIP-derived or a literature-assessed
Cu–Ni database; no production-grade assessment or MACE thermodynamic
integration is claimed. Native MACE LAMMPS plugins are staged, not executed.

## High-throughput predictive research campaigns (v0.5)

Use **High-throughput research campaigns** in the navigation to generate
optimised periodic pair SQS and ordered candidates, stage or run independent
MACE/CHGNet/QE tasks, collect per-model sampled hulls, select DFT calculations
through active learning and stage Slurm/PBS jobs. Single-state and explicit
TI grids transfer MACE free-energy differences from verified reference
Hamiltonians; only compatible absolute isobaric energies feed the CALPHAD
fit and phase diagram.

See [complete campaign and HPC guide](docs/campaign-workflow.md),
[actual v0.5 pilots](data/benchmarks/cuni_v05/README.md) and
`python campaign_cli.py --help`. Converged composition- and temperature-resolved
absolute solid/liquid Gibbs grids and independent validation remain necessary
for a predictive binary assessment. No remote cluster submission or MLIP
fine-tuning is performed automatically.

## OpenPhase phase-field microstructure (v0.5.1)

Open [the phase-field workflow](docs/openphase-workflow.md) for the pinned
OpenPhase dependency, narrow equilibrium handoff, Al–Cu benchmark and experimental
local binary adaptation. Native installation and calibrated kinetics are required;
this is not an equilibrium solver or a validated microstructure prediction.

## Multiscale phase-field transformations (v0.6)

See [native OpenPhase and CALPHAD/MLIP coupling](docs/phasefield-v06.md)
for all supported drivers, exact build and runtime instructions, native numerical
evidence and scientific limitations. The Streamlit workspace also provides actual
benchmark snapshot slices and supports serial VTS/metrics upload.
