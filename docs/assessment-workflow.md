# AlloyPhase v0.4 — thermodynamic assessment

This release adds numerical research workflows to the existing v0.3 calculators.
It is **not** a validated thermodynamic database or automatic predictor of every
binary system. Use consistent calculations, assess all relevant candidate phases,
and validate before using predictions quantitatively.

## Installation

Python 3.12, Linux/WSL or HPC is recommended. In a virtual environment:
```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-assessment.txt
python -m pip install -r requirements-phonons.txt
# Install a compatible torch==2.7.1 CPU/GPU wheel first for MLIP use.
python -m pip install -r requirements-mace-lammps.txt
python -m streamlit run app.py
```
ESPEI 0.9.1 was tested with pycalphad 0.11.2. The QHA and regression core
also work without ESPEI. The LAMMPS wheel needs a compatible MPI runtime
and shared-library search path (on Linux, a matching MPICH library providing
libmpi.so.12); verify `python -c "from lammps import lammps; l=lammps(); l.close()"`.
The callback path is strictly single MPI rank. In the sandbox only, UCX_TLS=self
was needed; do not apply that restriction to a parallel HPC job.

## 1. Quasi-harmonic approximation

At each ordered configuration and sampled isotropic volume, calculate
static energy (optional fixed-volume internal relaxation) plus lattice free energy
from real Phonopy displacements, including zero-point energy. Fit the local
volume dependence and minimize

    G(T,P) = min_V [ E_static(V) + F_vib(T,V) + P V ]

The minimum is bracketed, mechanically convex, and not extrapolated. The
program returns G, equilibrium volume, bulk modulus, volumetric thermal
expansion and fit residual at every temperature. QHA excludes explicit
anharmonicity, shape changes, electronic/magnetic contributions and
configuration-dependent occupational entropy. Reject imaginary modes and
converge supercell, q mesh, displacement, fit interval and relaxation.
Do not add the total QHA and total ICET free energies: their static energies
overlap. Composition-resolved vibrational corrections need their own
consistent configurational sampling and reference scheme.

Example using the included actual Cu pilot geometry:
```bash
printf '{"engine":"MACE","model":"small","device":"cpu"}' > mace.json
python assessment_cli.py qha --elements Cu Ni --phase FCC_CU --structure data/benchmarks/cuni_v04/qha/input.extxyz --model-json mace.json --temperatures 0 300 600 900
```
For fitting, select positive-temperature samples in the common valid domain;
QHA can calculate 0 K for physical comparison.

## 2. MACE–LAMMPS

Two deliberately separate paths:
- `mace-md`: real LAMMPS integrator; `fix external` uses an ASE MACE
  calculator at every step with periodic cell, species order and positions
  reconstructed from LAMMPS. Energy, forces and stress (converted to virial)
  are transferred. Run-0 checks compare energies, forces and pressures.
  NVE/NVT/isotropic NPT pilot trajectories; not thermodynamic integration.
  Start from a relaxed ordered cell; run a timestep/size/conservation study
  and verify diffusion/order parameters before doing liquid calculations.
- `native-mace`: prepares a trusted locally exported checkpoint and native
  `pair_style mace no_domain_decomposition` or `pair_style mliap unified`
  script. Set ALLOYPHASE_MACE_LAMMPS_MODEL to the matching model file.
  Compile a compatible LAMMPS per official MACE documentation; export using
  the matching backend and verify native run-0 results against ASE. Native
  plugin execution is not tested here. No potential is redistributed.

```bash
python assessment_cli.py mace-md --elements Cu Ni --structure data/benchmarks/cuni_v04/mace_md/final.extxyz --model-json mace.json --temperature 600 --ensemble NVE --steps 100
python assessment_cli.py native-mace --elements Cu Ni --structure data/benchmarks/cuni_v04/mace_md/final.extxyz --mode mace
# In the staged native job directory, using a compatible compiled executable:
lmp -in in.mace
```
The existing v0.3 Calphy path remains classical potential-based. MACE
thermodynamic integration and native GPU equivalence are future work.

## 3. Fit Gibbs energies and generate TDB

Input CSV schema: element_A, element_B, phase, x_B (atomic fraction),
temperature_K, free_energy_eV_atom, kind=gibbs, pressure_bar, reference_id,
method. Optional positive `sigma_eV_atom` (independent 1σ), optional
`role=train|holdout`. All observations must share pressure, reference and
elements. Whole Gibbs energies (not corrections), both pure endpoints,
shared positive temperature range, and adequate rank are required.
Solution phases must include both pure endmembers; otherwise do not force
a narrow solubility phase into this approximation. A single-composition
phase becomes a line compound with rational site ratios.

For a solution phase the model is

    G = (1-x) G_A(T) + x G_B(T) + k_B T [x ln x + (1-x) ln(1-x)]
        + x(1-x) Σ L_k(T)(1-2x)^k

Each G_A, G_B, L_k uses a + b T/T_scale. Order 0–3; weighted least squares
with rank and conditioning diagnostics, held-out residuals, parameter
covariance (known sample variances not shrunk), numeric and symbolic TDB
converted to J/mol atoms. Line compounds are normalized by formula-site
count. No advanced constituent ordering, magnetic model, unary SGTE
reference data, pressure-dependent model or high-temperature extrapolation.
TDB consumers must respect the stated pressure and temperature range.
The generated TDB is pycalphad-parsed before publishing.

```bash
python assessment_cli.py fit data/benchmarks/cuni_v04/synthetic_vacuum/synthetic_training.csv --order 1 --out runs/fit
```
Use **Thermodynamic assessment → Fit and export TDB** in the UI to fit,
inspect residuals, calculate equilibrium, export numeric/symbolic TDB and
model metadata. The existing Binary phase diagrams workspace can read exported
TDBs. Reference IDs alone cannot guarantee numerical thermodynamic compatibility;
the operator must verify physical contributions and energy zeros.

## 4. ESPEI and experiments

Experimental CSVs use atomic fractions, kelvin, bar, citation and explicit
calibration/validation role. Kinds: pure melting (same pure composition,
two phases), tie_line (two measured phase compositions at one T), solidus
or liquidus (same measured bulk composition in both fields, measured phase
first, competing phase second). Unknown counterpart composition is encoded
as null in ESPEI ZPF data. Calibration records go into ESPEI only; validation
coordinates are not reused. Do not mix standard-pressure and vacuum data.

```bash
python assessment_cli.py espei runs/fit/model.json combined_observations.csv --out runs/espei --symbols VV0012 VV0014 --iterations 200 --execute
# Remove --execute to stage files without launching ESPEI.
python assessment_cli.py validate runs/fit/model.json combined_observations.csv --out runs/validation --draws 20 --posterior runs/espei/JOB_ID
python assessment_cli.py bands runs/fit/model.json --out runs/bands --phases FCC_A1 LIQUID --draws 50 --posterior runs/espei/JOB_ID
```
The included vacuum example uses two observations at nominal 34.84 wt.% Ni
for calibration and eight other observations from the same article for
holdout. Combine the included espei/calibration.csv and excluded_validation.csv
for this exact split. Pure-element NIST values are reserved for a separate
atmospheric-pressure model. User-supplied source uncertainties are retained
as reported; ESPEI's default ZPF error model does not automatically use
those values as standard deviations. Document such weighting assumptions.

ESPEI uses the symbolic fitted TDB as its starting model and runs native
MCMC over selected VV symbols, with explicit priors, fixed random seed
mode, native datasets and trace/probability files. The CLI and UI support
stage-only or actual execution. Use physically motivated priors,
multiple independent chains, mixing, effective sample size/autocorrelation
and sensitivity tests. Short traces do not establish posterior convergence.

## 5. Uncertainty and independent validation

Validation returns observed/predicted values, residual, status, conditional
95% parameter interval, resolved draw fraction, and separate RMSE/MAE/bias
for temperature and composition. Pure melting is solved by energy crossing
with competing-phase checks; fixed-composition boundaries use common tangents
with sampled global-stability checks; ties use pycalphad equilibrium.
No observed temperature is used as a boundary solver initial guess.
Parameter uncertainty comes from regression covariance or a native ESPEI
trace after chosen burn-in. Boundary bands use a dense sampled composition
envelope; they exclude unresolved draws, report resolved fraction, and have
finite grid resolution. These intervals are not total prediction uncertainty:
they omit model discrepancy, correlated MLIP/DFT errors, phase omission,
and uncertain experimental composition unless modeled independently.
Measured errors are not inferred from absent uncertainty metadata.

## Verification

See [actual v0.4 artifacts](../data/benchmarks/cuni_v04/README.md).
Run `python -m pytest`; with optional packages set
RUN_V04_MACE_SMOKE=1 and RUN_ESPEI_SMOKE=1 for actual runtime tests.
Test actual engines and perform convergence studies on your CPU/GPU/HPC.

Upstream technical references:
- [Phonopy QHA](https://phonopy.github.io/phonopy/qha.html)
- [MACE LAMMPS](https://mace-docs.readthedocs.io/en/latest/guide/lammps.html)
- [LAMMPS fix external](https://docs.lammps.org/fix_external.html)
- [ESPEI documentation](https://espei.org/)
- [pycalphad documentation](https://pycalphad.org/)
