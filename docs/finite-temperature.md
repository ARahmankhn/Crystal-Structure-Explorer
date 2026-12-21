# Finite-temperature thermodynamics (AlloyPhase v0.3)

This module performs real calculations through optional scientific engines. It
does **not** generate an assessed phase diagram from two symbols alone. Predictive
accuracy depends on the potential, electronic structure settings, structural
candidates, thermodynamic reference conventions, temperature/composition
sampling and convergence. Short smoke jobs are not scientific assessments.

## Installation (Python 3.12, Linux/WSL or HPC recommended)

From the repo root, activate your Python virtual environment, install the usual
requirements, then install only the engines you intend to use:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-phonons.txt
# ICET may need a C++ compiler; e.g. on Debian/Ubuntu install build-essential.
CC=gcc CXX=g++ python -m pip install -r requirements-icet.txt
python -m pip install -r requirements-calphy.txt
# For LAMMPS pip wheel, install its compatible MPI runtime if missing.
# Tested here with the mpich 5.0.3 pip distribution supplying libmpi.so.12.
python -m pip install mpich==5.0.3
lmp -help
calphy_kernel --help
python -m streamlit run app.py
```

On a system where the MPI wheel's libraries are outside the loader path,
configure that path (e.g. the environment lib directory; verify linkage on this
host). Do not install or mix unrelated MPI implementations into an HPC environment.
In a single-process restricted sandbox only, the tested command also used
`UCX_TLS=self`; do not apply that setting to a multinode MPI job. A separately
installed compatible LAMMPS executable can be selected with
`CALPHY_LAMMPS_EXECUTABLE=/absolute/path/to/lmp`. The tested Calphy version is
2.3.1 (its CLI launches LAMMPS as an executable). The Python LAMMPS package is not
used to execute commands embedded in arbitrary user input. For MACE or CHGNet
install the corresponding v0.2 optional requirements. DFT configuration is
described in [atomistic-workflow.md](atomistic-workflow.md).

## A. Harmonic lattice dynamics: Phonopy

Upload an ordered relaxed CIF or choose a completed atomistic geometry.
Choose MACE, CHGNet or configured Quantum ESPRESSO (PBE/PBEsol), a symmetric
finite-displacement supercell, displacement amplitude, q mesh, and temperatures.
Supports T = 0, including zero-point energy. Force constants are made from actual
displaced ASE forces, removing net translational force and symmetrising. The
fixed-volume cell must have sufficiently small residual forces. Substantial
sampled imaginary frequencies cause rejection; tiny acoustic numerical modes
below the documented cutoff are excluded. No absolute-value "repair" of an
unstable spectrum.

For independent harmonic modes:

```
F_vib(T,V) = Σ_qν w_q [ħω_qν/2 + kBT ln(1-exp(-ħω_qν/kBT))]
F(T,V) = E_static(V) + F_vib(T,V)
```

The Phonopy result (kJ/mol per primitive cell) is divided by 96.4853321233
kJ/mol per eV and the number of primitive-cell atoms. Entropy and heat capacity
are exported per mole of atoms. The primitive basis is the supplied ordered cell.
Harmonic free energies exclude configurational, electronic, magnetic and
anharmonic terms. They are Helmholtz energies, not automatically Gibbs energies.
Converge supercell size, electronic settings, displacement and q mesh. For
pressure-dependent solid Gibbs free energies use quasi-harmonic volume sampling
and minimise F(T,V)+PV; QHA is not implemented in this milestone.

CLI example, with a locally relaxed Cu CIF and model.json containing
`{"engine":"MACE","model":"small","device":"cpu"}`:

```bash
python thermo_cli.py phonopy --elements Cu Ni --phase FCC-Cu \
  --structure relaxed_cu.cif --model-json model.json \
  --temperatures 0 300 600 900 --repeat 2 --mesh 12
```

## B. Configuration thermodynamics: ICET + mchammer

Generate fixed common FCC, BCC or HCP lattices with a user-set scale and
different binary occupations. Train a nearest-neighbour-pair cluster expansion
on actual same-model single-point energies per atom. The pure-element
occupations are included in training and seeded interior configurations are
held out. Report rank, holdout RMSE, data split and predicted versus calculated
energies. Do not interpret a small random holdout error as proof of transferability.

Use canonical Monte Carlo swaps at fixed number of B atoms on a larger periodic
lattice. At each inverse temperature beta = 1/(kBT), discard burn-in sweeps,
average production energies over trial swaps, and repeat independent seeded
cooling runs. The infinite-temperature integration starts with the exact finite
lattice configuration multiplicity Ω = binomial(N, N_B), independent random
occupations for the beta=0 energy, then trapezoidal integration of the sampled
mean energy:

```
F_config+static(beta)/N =
    -ln(Ω)/(N beta) + (1/beta) ∫₀^beta <E_total>/N dβ'
```

The second term includes static energy; never add E_static again. This is a
fixed lattice and finite-size calculation, not a fully relaxed alloy free
energy. Composition is quantised to N_B/N; pure endpoints are exact occupations
with no mixing entropy. The replicas' standard error does NOT account for
cluster-fit uncertainty, correlated samples, slow equilibration, finite-size
bias or quadrature error. Near transitions, verify heating/cooling hysteresis,
replica agreement, autocorrelation and convergence. Extend the cluster basis
and training set with ordered structures/active learning for quantitative work.
No vibrational, electronic or magnetic entropy is included.

```bash
python thermo_cli.py icet --elements Cu Ni --phase FCC --prototype FCC \
  --model-json model.json --temperatures 400 800 1200 \
  --compositions 0 .25 .5 .75 1 --n-train 24 --mc-repeat 4 \
  --burn 30 --production 100 --replicas 2 --beta-steps 12
```

## C. Classical anharmonic energies: LAMMPS + Calphy

Set the trusted, local, licensed binary EAM potential file and style.
Both elements must be parameterised **together** in the same setfl file; separate
elemental potentials cannot establish alloy energetics. Only eam/alloy and eam/fs
are supported in v0.3. MACE/CHGNet are not yet deployed as LAMMPS pair styles in
this route. The potential is copied only to local run folders, never committed or
offered as a browser download. Read its citation and applicability to solids,
liquids, compositions and temperatures. The benchmark used the Cu–Ni EAM from
the official LAMMPS distribution, Onat & Durukanoğlu (2014), J. Phys.: Condens.
Matter 26, 035404.

```bash
export ALLOYPHASE_EAM_FILE=/absolute/path/to/verified/CuNi.eam.alloy
export ALLOYPHASE_EAM_STYLE=eam/alloy
export CALPHY_LAMMPS_EXECUTABLE=/absolute/path/to/lmp
python thermo_cli.py calphy --elements Cu Ni --phase FCC-Cu \
  --structure relaxed_cu.cif --repeat 3 --reference-phase solid \
  --temperature 300 --pressure 0 --execute
```

The adapter writes atomic LAMMPS data with explicit species/type mapping and a
Calphy v2 input, runs the trusted CLI from an isolated job folder, and checks the
report units, temperature, composition, pressure convergence in native logs,
dissipation and error. An explicit requested pressure is passed to Calphy; the
Gibbs result already includes the pV term, so it is not added again. The input,
potential and structure hashes, actual LAMMPS version, Calphy version, reference
convention, raw report and pressure diagnostics are retained. Calphy performs
Einstein-crystal switching for an ordered solid and liquid reference switching
for a liquid. Phase checks are enabled, but monitor trajectories and structural
identity throughout all switching paths; a successful job does not guarantee
metastable phase integrity or thermodynamic convergence.

**Critical configurational limitation:** the ordered-solid Einstein reference
describes a fixed occupational basin including classical vibrations/anharmonic
motion. It does not establish the configurational entropy of a substitutionally
disordered solid; random substitutions are not automatically an equilibrated
solid solution. Add a separately justified and consistently referenced
configuration free-energy contribution before using it for disordered solid
solution thermodynamics. Liquid reference already includes the relevant
classical mixing contribution. Never simply sum Calphy and Phonopy/ICET total
free energies: this would double-count terms and/or mix different reference models.
Calphy's isotropic pressure equilibration is not an anisotropic optimisation of
every crystal's shape.

Without `--execute` the job is staged only. For HPC run the executable in the
job folder and collect its validated report afterwards:

```bash
cd runs/thermodynamics/<job-id>
calphy_kernel -i input.yaml -k 0 --validate
cd ../../..
python thermo_cli.py collect runs/thermodynamics/<job-id>
```

For repeated jobs, use an explicit JSON manifest of states (different structures
and compositions) and temperatures to stage a grid. Paths are local to the
calling host. Use ordered crystal input for solid basins and suitable liquid
initial states; phase stability checks may reject temperatures at which a
candidate cannot remain metastable. Example manifest:

```json
{
  "elements": ["Cu", "Ni"],
  "temperatures_K": [1200, 1250, 1300],
  "pressure_bar": 0,
  "states": [
    {"phase": "FCC-Cu", "structure": "cu.cif", "repeat": 3, "reference_phase": "solid"},
    {"phase": "FCC-Ni", "structure": "ni.cif", "repeat": 3, "reference_phase": "solid"}
  ],
  "settings": {"equil": 25000, "switch": 50000, "iterations": 3, "seed": 42}
}
```

These two states alone are not a Cu–Ni phase diagram; add scientifically justified
alloy solid and liquid states. Execute serially on a local machine or stage for
a scheduler. Only when all supplied jobs succeed and both endpoints exist does
the executable grid route publish a validated combined CSV.

```bash
python thermo_cli.py calphy-grid --manifest states.json
python thermo_cli.py calphy-grid --manifest states.json --execute
```

## D. Sampled temperature–composition phase map

Select the synthetic illustration, the computed MACE/ICET Cu–Ni constrained
screening benchmark, your own uploaded CSVs or multiple completed session
calculations. Data columns:

| Column | Meaning |
|---|---|
| element_A, element_B | consistent ordered binary elements |
| phase | distinct phase identity; ordered line compounds use separate names |
| x_B | B atom fraction (0–1, not wt.% or at.%) |
| temperature_K | absolute temperature in K |
| free_energy_eV_atom | complete free energy per atom under the declared method |
| kind | gibbs or helmholtz |
| pressure_bar | a common finite pressure for Gibbs; blank for Helmholtz |
| reference_id | shared energy-reference/model convention verified by researcher |
| method | consistent method per phase; no mixing incomplete Helmholtz methods |

Both pure endpoints, consistent reference IDs, species, pressure and energy
type are mandatory. A reference ID is an identity check, not a scientific
validation of external CSV data. For each phase/composition sample use linear
temperature interpolation only within the **common** temperature interval.
At each T construct the lower convex hull of the sampled free energies. The
lower line joining two stable points yields the tie-line endpoints and lever-rule
phase fractions. The isotherm can subtract the linear combination of the sampled
stable pure-element free energies at that temperature; formation free energies
are exported alongside absolute energies without changing hull membership.
At an exactly degenerate hull, phase fractions may not be
unique, so the output flags degeneracy rather than assigning a unique mixture.
Same phase names imply a continuous piecewise-linear model between their
composition nodes; a skipped higher-energy state of that phase identifies a
sampled miscibility gap. Discrete compounds require distinct phase labels.
Refine the composition sampling especially near coexistence; this is NOT a
continuous fitted CALPHAD minimisation. No extrapolated liquidus, solidus,
critical temperature or invariant reaction is fabricated.

```bash
python thermo_cli.py map run1/free_energy.csv run2/free_energy.csv --out results/map01
```

For the actual predictive T–x map, supply complete compatible Gibbs samples
for all relevant competing phases, including liquid and solid-solution entropy
and volume effects. Helmholtz inputs are labelled constrained screening, never
isobaric predictions. A map is always relative to included phase candidates.
Temperature interpolation and discrete composition resolution may miss narrow
phase fields or transitions. Quantitative use requires convergence studies and
experimental or independent assessed reference validation.

## Verification and next milestone

- Actual software smoke runs: MACE and CHGNet + Phonopy, MACE + ICET canonical
  MC, LAMMPS/Calphy for pure Cu and equiatomic Cu–Ni liquid; see
  [benchmark data](../data/benchmarks/cuni_thermal/README.md).
- Tests cover harmonic unit conversion/thermal trends, finite-size analytic
  entropy, real ICET and Phonopy calls, Calphy report/staging validation,
  compatible-data enforcement, lever rule, miscibility, degenerate slopes,
  interpolation and Streamlit workflows.
- Optional real execution tests:
  `RUN_MLIP_SMOKE=1 RUN_CALPHY_SMOKE=1 python -m pytest -q` after installing
  the dependencies and configuring the potential/MPI linkage.

Next research step: convergence and comparison with experimental phase
boundaries; QHA and configurational-vibrational coupling, disordered-solid
absolute free energies, continuous CALPHAD parameter fitting/uncertainty (ESPEI),
and TDB export. Production execution requires a resource-limited job queue
and independent worker processes.

## Upstream documentation

- Phonopy: https://phonopy.github.io/phonopy/
- ICET and mchammer: https://icet.materialsmodeling.org/
- LAMMPS: https://docs.lammps.org/
- Calphy: https://calphy.org/
