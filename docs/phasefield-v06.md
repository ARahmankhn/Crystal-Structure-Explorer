# AlloyPhase v0.6 · Multiscale phase-field transformations

v0.6 builds on the v0.5.1 external OpenPhase integration, retaining the
previous atomistic, finite-temperature and CALPHAD workspaces. It does **not**
replace Gibbs minimisation with a phase-field simulation. Use
**Phase-field microstructure → v0.6 transformations** in Streamlit or
`microstructure_cli.py` locally/on HPC.

## Native drivers and supported physics

All executable/source interfaces target the academic OpenPhase edition at
[`f201751168f55eb5bd9539aa925fb8d61e5c3649`](https://github.com/ICAMS/OpenPhase/tree/f201751168f55eb5bd9539aa925fb8d61e5c3649).
OpenPhase is external GPL-3.0 software; no source, binaries, model checkpoint
weights or upstream example input files are distributed here.

| Mode | Exact upstream driver/template directory | Implemented coupling | Important restriction |
|---|---|---|---|
| grain-growth | examples/NormalGG | Single-phase CALPHAD applicability gate; isotropic energy/mobility, optional MLIP GB excess | Curvature-driven 200-grain Voronoi initialisation; no evolving chemistry or temperature inside this driver |
| solidification | benchmarks/SolidificationAlCu | Stable two-phase CALPHAD liquidus/solidus local lines, optional solid-solid MLIP energy | Existing 2D seeded moving-frame driver; fixed geometry, no general multiphase solidification |
| eutectic | examples/EutecticII | Checked invariant and three pairwise local lines; optional alpha-beta static MLIP excess | Isothermal near-eutectic, inherited seed geometry; solution branches only |
| precipitation | examples/PrecipitationNiTi | Stable B2/Ni4Ti3 solvus, stoichiometric precipitate, explicit nucleation and kinetic inputs, optional coherent MLIP excess and B2 stiffness | Specific Ni-rich B2 to Ni4Ti3, not arbitrary precipitation; native variants, precipitate tensor, eigenstrain and molar volume inherited |

## 1. Installation (native external engine)

Install a C++17 compiler (GCC 9+), GNU make, FFTW3 development headers and
libraries, and optional `bc` for Make's elapsed-time printout. Linux/WSL is
recommended. The three example targets are not all registered in CMake at
the pinned revision, so the verified path uses the upstream Makefiles.

```bash
git clone https://github.com/ICAMS/OpenPhase.git
cd OpenPhase
git checkout f201751168f55eb5bd9539aa925fb8d61e5c3649
make -j 4 SETTINGS=academic
make -C examples/NormalGG SETTINGS=academic
make -C benchmarks/SolidificationAlCu SETTINGS=academic
make -C examples/EutecticII SETTINGS=academic
make -C examples/PrecipitationNiTi SETTINGS=academic
export OPENPHASE_GRAIN_GROWTH_EXE="$PWD/examples/NormalGG/NormalGG"
export OPENPHASE_SOLIDIFICATION_EXE="$PWD/benchmarks/SolidificationAlCu/SolidificationAlCu"
export OPENPHASE_EUTECTIC_EXE="$PWD/examples/EutecticII/EutecticII"
export OPENPHASE_PRECIPITATION_EXE="$PWD/examples/PrecipitationNiTi/PrecipitationNiTi"
```

The executable is chosen by scenario. Staging checks the exact Git blob hash
of the pinned template with LF line endings. The launcher uses a trusted
absolute executable, isolated job directory, hashes, timeout, no shell
interpolation and no automatic cluster submission. The hash records the
executable, but cannot by itself attest its source or build flags.

In this development environment direct git clone failed certificate trust.
The pinned GitHub source archive succeeded over verified HTTPS; FFTW3
development files were obtained from Debian and linked against compatible
local FFTW3 runtime. All four drivers compiled using GNU make, GCC 14,
`SETTINGS=academic` and an explicit `-O0 -DACADEMIC -DNDEBUG` test build.
The source archive SHA256 was
`6565571426d0e13cf6420a043cd4328f4b35b251b93fcaaef75d70e8c96a65e0`.
No claim is made about optimized builds, MPI, GPU acceleration or native
performance on other machines.

Install AlloyPhase base requirements, and optionally the MACE/CHGNet
requirements using the compatible CPU/CUDA PyTorch wheel as described in
the main README. The normal thermodynamic and native job workflows do not
need either MLIP engine.

## 2. Thermodynamic coupling

The inputs below are original numerical fixtures only, **not** assessed
Al–Cu or Ni–Ti datasets. Upload an authorised TDB with the actual phases
and a validated temperature range. Alternatively provide `--fit-model`
from v0.4/v0.5, which enforces its fixed pressure and training interval.
With a fit, omit `elements` and `pressure` in the request.

```bash
python microstructure_cli.py handoff eutectic \
  --tdb data/benchmarks/openphase_v06/synthetic_eutectic.tdb \
  --config data/benchmarks/openphase_v06/eutectic_request.json \
  --out runs/v06/eutectic-handoff
python microstructure_cli.py material-schema eutectic > material.json
```

The request examples in the benchmark directory cover all four scenarios.
Compositions are atomic fractions of element B; temperature K; pressure Pa.
Solidification accepts the v0.5.1 JSON handoff. Grain growth checks unique
single-phase stability at the requested state. The native NormalGG driver
does not consume temperature/composition fields, and uses energy/mobility
calibrated for that state.

For eutectic, phases 0,1,2 are liquid, B-poor alpha and B-rich beta.
Specify three bulk composition probes (L-alpha, alpha-beta, L-beta);
the requested invariant bracket lies above the narrow isothermal
simulation interval (total bracket/window no wider than 50 K).
The code locates the common liquid composition by restricted two-phase
pycalphad equilibria and checks consistency with alpha-beta endpoints,
all-phase solid-solid equilibrium below, and all-phase liquid and two
liquid-solid regions above. A competing phase in those checks prevents
acceptance. Below the invariant the liquid/solid fits are deliberately
**restricted metastable** equilibria; alpha-beta is globally stable
conditional on the database. They use a local common-intersection
parameterisation for three pairs, not a global multiline thermodynamic
potential. The pairwise results must fit within the allowed atomic-fraction
error, and physical endpoints must remain within the selected interval.
This supplies local native chemical driving-force inputs; it is not
a general invariant/CEF/multicomponent model.

Precipitation is deliberately restricted to Ti (A), Ni (B). The B2 matrix
solvus is fitted locally from all-phase coexistence with Ni4Ti3, whose
Ni fraction must be 4/7. The precipitate slope is exactly zero, its
stoichiometric flag stays enabled, and the matrix must initially be Ni-rich
and supersaturated. The inherited NiTi concentration and temperature bounds
are checked. The native driver consumes a linear solvus, not the
pointwise Gibbs free-energy difference. A realistic assessment needs
ordered B2/precipitate models, elastic coherency and experimentally
validated interfacial/nucleation physics.

Every handoff records database SHA256, phases, scope of fits, pressure,
temperature limits, approximations and errors. The local line anchor
may be a mathematical extrapolation outside the physical composition
range; it is not necessarily a melting point. Fit residuals are not
total uncertainty. Propagating CALPHAD posterior draws/kinetic UQ is
future research.

## 3. MACE/CHGNet material evidence

### Static interface or grain-boundary excess

```bash
python microstructure_cli.py interface --engine MACE --model small \
  --interface bicrystal.extxyz --references strained_bulk.extxyz \
  --phases FCC_A1 FCC_A1 --normal-axis 2 --interface-count 2 \
  --relax --out runs/v06/gb-evidence
```

Use true periodic bicrystal/coherent interface geometry and matched strained
bulk reference cells. For two phases supply two references in phase order;
the sum of their species counts must equal the interface cell, and in-plane
vectors must be identical. One reference is allowed for a same-phase
boundary. The result is
`gamma=(E_interface - sum(E_bulk))/(N_interfaces*A)`, converted to J/m².
The calculator loads one actual MACE or CHGNet checkpoint, records the
tensor hash, energy, force and structure provenance, and can perform
fixed-cell ionic relaxation. Convergence, positive excess, composition
and phase identity are checked before optional substitution.
Different phases or boundary orientations need distinct calculations.

### Cubic B2 elastic stiffness

```bash
python microstructure_cli.py elastic --engine MACE --model small \
  --structure relaxed_B2.extxyz --phase B2 --strain 0.003 \
  --out runs/v06/B2-stiffness
```

The estimator uses central stress differences for six small engineering
strain components at a stress-qualified, Cartesian cubic reference,
symmetry/projection residual and cubic Born criteria. It computes clamped-ion
static C11/C12/C44; tensor values in GPa become Pa in the OpenPhase
elastic properties. The precipitation adapter will accept only
checkpoint-provenanced, near-equiatomic NiTi B2 stiffness. The full
Ni4Ti3 anisotropic tensor, eigenstrains and variants remain native.
A stable static stiffness is not proof of thermal stability.
Report selection in the staging UI is explicit, not silent fallback.

### Scope of MLIP coupling

Static interface excess is **not** finite-temperature interface free
energy; using it requires a physical applicability acknowledgement.
The adapter maps it to the same-phase grain-growth sigma, solid-solid
sigma in the directional solidification driver, alpha-beta sigma for
eutectic, or matrix-precipitate sigma for the NiTi driver.
It does not infer liquid-solid energy from static snapshots, nor
infer interfacial mobility, chemical interdiffusivity, nucleation rate,
thermal entropy or activation barriers from formation energy alone.
Supply all remaining coefficients from adequately converged experiments
or independent atomistic/thermodynamic modelling. This is sequential
multiscale coupling, not simultaneous MLIP evaluation on every voxel.

## 4. Stage and execute

Fill the material schema (SI units); all material values are explicit.
For eutectic and precipitation, entropy offsets are relative to phase 0
which must equal zero, the remaining phases have distinct negative
offsets in J/(m³ K) using the inspected OpenPhase signed driving-force
convention; do not treat these as arbitrary fit constants without
validation. Pair indexing is i_j with i≤j. Diffusion coefficients are
constant, activation energies zero. Nucleation density is m⁻³, radius
mean and standard deviation in m. Native geometry and boundary conditions
are preserved, except optional smaller cubic grids for NormalGG/NiTi.

```bash
python microstructure_cli.py stage eutectic \
  --template /path/OpenPhase/examples/EutecticII/ProjectInput.opi \
  --handoff runs/v06/eutectic-handoff/handoff.json --material material.json \
  --steps 1 --output-every 1 --confirm --out runs/v06/eutectic-job
python microstructure_cli.py run runs/v06/eutectic-job --timeout 600
python microstructure_cli.py collect runs/v06/eutectic-job
```

Remove handoff/material flags for the original upstream benchmark.
Optional `--mlip-report` and NiTi `--elastic-report` import typed report
JSON; `--confirm` is required. Precipitation **overrides the input dt at
runtime** using its explicit diffusion limit; passing a user dt is
rejected. The collector uses the native reported time step, or marks time
unresolved; other drivers use nominal step × dt. Output step zero is the
native writer's labeled step, not guaranteed a pre-integration snapshot.
Diffusion and isotropic interface time-step checks are necessary, not
sufficient for numerical stability, especially in dual-resolution
elastic precipitation. Keep log and run convergence study.

The web UI stages jobs without running OpenPhase on the web server.
Use the operator CLI on the local machine or allocation, e.g. Slurm
single task, cpus-per-task matching `--threads`; set the driver
environment variable and activate the Python environment before
`srun python microstructure_cli.py run <job> --timeout 3600`.
No scheduler submission or MPI orchestration is automatic.

## 5. Native visualization and validation

The collector reads the actual academic serial ASCII VTS form (including
the direct StructuredGrid/PointData layout) and checks finite physical
fractions and unity sum. It exports `transformation_metrics.csv` with
per-phase spatial field means and, for grain growth, majority-grain IDs
and count/mean grid points. These are not equilibrium phase mole fractions
nor precipitate number distributions. UI native-result tab plots these
metrics and scalar slices (upload a VTS or use actual benchmark-slice data).
For dimensional 3D and stress/composition visualization, inspect the native
VTS in ParaView. Native nucleation statistics and grain-statistics files
are independent diagnostics.

Verification: all four native drivers built and exited 0 in the local
one-step smoke runs (outputs labeled steps 0 and 1). They used synthetic
thermodynamic and illustrative kinetic parameters, not calibrated alloys.
The grain job kept 200 dominant grain IDs; eutectic showed a small field
change; solidification showed minimal seed fraction evolution; NiTi
generated two candidate nucleation sites but no resolved precipitate
fraction at the saved steps. The precipitation run consumed a real
MACE B2 stiffness estimate. CHGNet's separate B2 estimate was rejected
by the cubic/Born check. The MACE estimate had C11-C12 ≈ 0.266 GPa,
near the stability threshold: treat as a technical pilot only.
Both real static displaced-Cu energy estimates failed the force threshold
and cannot be substituted as interface energies.

See [benchmark evidence](../data/benchmarks/openphase_v06/README.md).
Production predictions require assessed CALPHAD and mobility data,
cell/interface/strain/model convergence, nucleation and orientation
validation, validation against cooling curves/micrographs, and
systematic uncertainty propagation. Do not claim predictive kinetics
from short native smoke tests.
