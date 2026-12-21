# OpenPhase phase-field pilots (v0.5.1)

AlloyPhase uses [OpenPhase](https://github.com/ICAMS/OpenPhase) only as an
**external** microstructure evolution engine downstream of thermodynamics.
It does not replace pycalphad, DFT, MLIPs, vibrational/configurational free
energies, ESPEI or CALPHAD assessment. The interface targets the academic
OpenPhase 2.1 directional-solidification benchmark at commit
[`f201751168f55eb5bd9539aa925fb8d61e5c3649`](https://github.com/ICAMS/OpenPhase/tree/f201751168f55eb5bd9539aa925fb8d61e5c3649).
OpenPhase is GPL-3.0 licensed; obtain and build it separately under its
upstream license. No OpenPhase source, binaries or templates are vendored here.

## 1. Thermodynamics to local kinetics

Choose **Phase-field microstructure** in Streamlit. Select an authorised
TDB, the active v0.4 assessment or v0.5 campaign fit, or the explicitly
synthetic Cu–Ni demonstration. Identify LIQUID and the relevant solid
solution, choose a narrow positive Kelvin interval and an interior **atomic
fraction of element B** that is inside that two-phase field at every sampled
temperature. The equilibrium solver includes **all compatible phases** in
the supplied database (not just the two selected), rejects unresolved or
ambiguous equilibria, and checks composition balance. Fitted models must
stay within their fixed pressure and temperature domain. For a directly
uploaded TDB the user must verify the database validity range and phase
identities. Ordered phases, line compounds, ternaries, eutectics/invariants
and general multiphase CALPHAD coupling are not supported by this adapter.

The handoff fits each equilibrium endpoint as
`x_B(T) = x_ref + k (T - T_ref)` using least squares and rejects excessive
maximum absolute atomic-fraction residual, zero slopes, crossing boundaries
within the window and numerically parallel branch lines. OpenPhase's
binary partition diffusion model uses
`x_B(T) = Cs_0_1 + (T - Ts_0_1)/ML_i_j`.
The adapter computes the common intersection of the two fitted straight
lines, sets `ML_0_1 = 1/k_liquid`, `ML_1_0 = 1/k_solid` in K per
**atomic fraction**, and sets the reference element to A and tracked
component 0 to B (verified against the pinned
[`EquilibriumPartitionDiffusionBinary.cpp`](https://github.com/ICAMS/OpenPhase/blob/f201751168f55eb5bd9539aa925fb8d61e5c3649/src/EquilibriumPartitionDiffusionBinary.cpp)).
The shared intersection may fall outside [0,1] or the fitted temperature
domain: it is a mathematical reference, not a validated melting point.
Only the local temperature interval is supported. The fitted slopes and
sampled errors are conditional on the supplied thermodynamic model;
residuals are **not** parameter uncertainty estimates. The adapter does
not yet propagate ESPEI posterior samples or kinetic uncertainty.

Example (synthetic numerical fixture, not an assessed Cu–Ni diagram):

```bash
python phasefield_cli.py handoff \
  --fit-model data/benchmarks/cuni_v04/synthetic_atmospheric/fit/model.json \
  --liquid LIQUID --solid FCC_A1 --bulk-x-b 0.39 \
  --t-min 1540 --t-max 1560 --out runs/openphase/cuni-handoff
```

For an authorised independent TDB use `--tdb /path/model.tdb --elements A B
--pressure-pa 101325` instead of `--fit-model` (replace A and B with
symbols). Outputs are `handoff.json` with database hash, pressure,
all phases, local slope, reference, accuracy and limitations, plus
`tie_lines.csv` containing exact solver coexistence vertices and fitted
endpoints. This source does not furnish diffusion, interfacial energies,
mobilities, entropy of fusion per volume, or nucleation parameters.

## 2. Obtain OpenPhase separately

Linux/WSL/HPC is recommended. Install a C++17-capable compiler (upstream
specifies GCC 9+), make/CMake and FFTW3 development libraries; MPI is
optional and this adapter uses a **serial/OpenMP build**. Consult the
pinned upstream README and build configuration for system-specific
dependencies. Example, to be verified on your machine:

```bash
git clone https://github.com/ICAMS/OpenPhase.git
cd OpenPhase
git checkout f201751168f55eb5bd9539aa925fb8d61e5c3649
cmake -S . -B build -DENABLE_MPI=OFF -DENABLE_OPENMP=ON \
  -DENABLE_ACADEMIC=ON -DENABLE_BENCHMARKS=ON -DENABLE_EXAMPLES=OFF
cmake --build build --target SolidificationAlCu -j 4
find "$PWD/build" -type f -name SolidificationAlCu -executable
# Set the absolute path to the resulting executable, as found above.
export OPENPHASE_SOLIDIFICATION_EXE=/absolute/path/to/SolidificationAlCu
```

On the AlloyPhase machine, use the exact file from the pinned checkout:
`OpenPhase/benchmarks/SolidificationAlCu/ProjectInput.opi`. The stage
command verifies its original Git blob hash
`2b8f0435fae92aa62817f0c42c11cf0e5953da55` (LF endings). The executable
hash is recorded at launch, but a hash alone cannot prove it was built
from the stated revision; the operator must verify this.

## 3. Native benchmark and coupled pilot

First reproduce the upstream Al–Cu driver with its original material,
grid, initial nucleus and boundaries. The adapter reduces runtime and
output cadence, not the underlying material model.

```bash
python phasefield_cli.py stage \
  --template /path/OpenPhase/benchmarks/SolidificationAlCu/ProjectInput.opi \
  --steps 20 --output-every 10 --threads 1 --out runs/openphase/alcu-pilot
python phasefield_cli.py run runs/openphase/alcu-pilot --timeout 600
python phasefield_cli.py collect runs/openphase/alcu-pilot
```

This short run is a smoke pilot, not the upstream long steady-state
benchmark. Once the benchmark has been verified, the optional experimental
adaptation can replace its thermodynamic line model. The native
`SolidificationAlCu.cpp` uses a fixed initial nucleus, moving frame,
fixed composition and other boundary conditions, and a particular
dendrite-analysis geometry. This adapter retains the 2D benchmark
geometry (70 × 450 active points, 1 µm grid), uses isotropic interfaces
and uniform temperature with a nonpositive cooling rate, and retains
the driver-specific moving frame. These are **not general alloy processing
conditions** and do not model general grain growth or eutectics.

Prepare a material JSON with **all nine calibrated values** (replace every
null, no generic defaults are provided):

```json
{
  "diffusion_liquid_m2_s": null,
  "diffusion_solid_m2_s": null,
  "entropy_fusion_J_m3_K": null,
  "sigma_ls_J_m2": null,
  "sigma_ll_J_m2": null,
  "sigma_ss_J_m2": null,
  "mobility_ls_m4_J_s": null,
  "mobility_ll_m4_J_s": null,
  "mobility_ss_m4_J_s": null
}
```

The diffusion coefficients are constant (activation energies set to zero).
The entropy of fusion is supplied as a positive volumetric magnitude,
then mapped to EF_0=0, EF_1=-magnitude as the upstream convention.
Interfacial energy and mobility are required for all three pair types
(ls liquid–solid, ll liquid–liquid, ss solid–solid). Source these inputs
from experiments, separately validated atomistic calculations or literature.
Initial melt composition is the bulk composition and the seed composition
is the linearised solid endpoint at the initial temperature; it is not a
lever-rule initial equilibrium. A valid handoff is necessary but not
sufficient to establish thermodynamic driving-force accuracy.

```bash
python phasefield_cli.py stage \
  --template /path/OpenPhase/benchmarks/SolidificationAlCu/ProjectInput.opi \
  --out runs/openphase/cuni-pilot --steps 20 --output-every 10 \
  --handoff runs/openphase/cuni-handoff/handoff.json --material /path/material.json \
  --initial-k 1550 --cooling-k-s -0.4 --confirm-adaptation
python phasefield_cli.py run runs/openphase/cuni-pilot --timeout 600
python phasefield_cli.py collect runs/openphase/cuni-pilot
```

Stage checks exact template, physical branch/bulk compositions, explicit
2D diffusion time-step limit, local temperature history and material values.
It cannot guarantee local composition trajectories, stability or
convergence; inspect all native output. The web app stages/downloads
inputs only. The CLI launches only an operator-installed executable in
a fresh job directory, with a timeout, no shell interpolation and no
automatic scheduler submission. Use a trusted job generated by this tool.

On HPC, request a single Slurm task with CPUs matching `--threads`,
load the required modules, activate AlloyPhase's Python environment and
set `OPENPHASE_SOLIDIFICATION_EXE`. Run the same CLI from an allocated
compute node (for example `srun python phasefield_cli.py run
runs/openphase/alcu-pilot --timeout 3600`). GPU/MPI orchestration is not
implemented by this adapter.

## 4. Results and validation

The native driver writes VTK outputs and its benchmark-specific diagnostic
files. Open `VTK/PhaseField_*.vts`, composition and temperature outputs in
[ParaView](https://www.paraview.org/). The collector accepts serial ASCII
VTS structured-grid phase-fraction arrays and exports `phase_field_means.csv`
with spatial mean field values and nominal step × dt times, not equilibrium
mole fractions, experimental microstructure predictions or grain-size
statistics. Unsupported compressed or parallel outputs need ParaView.
Inspect `job.json`, `execution.json`, `launcher.log` and native files;
an exit code of zero is not evidence of a converged simulation.
Check reported time-step stability limits; a missing limit is not a pass.
Confirm diffusion, interface thickness, mesh/time-step convergence,
compositional conservation, boundary effects, nucleation, model dependence
and independent experimental validation before scientific use.

Verification in this development environment: inspected the pinned upstream
source and exact OPI; exercised real pycalphad tie-line calculations and
staged both upstream and adapted input against the exact upstream template.
Unit tests use synthetic VTS and a test-only executable for the wrapper
contract; these do **not** verify a native simulation. Native build/run
not completed here (direct upstream clone blocked by the environment's
certificate trust failure; CMake and FFTW3 development headers absent).
No predicted microstructure, validated universal CALPHAD coupling,
or native runtime performance is claimed.
