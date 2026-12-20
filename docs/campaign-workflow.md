# AlloyPhase v0.5 — predictive research campaigns

This release adds actual numerical workflows, not a validated universal phase
diagram generator. For a quantitative phase diagram, converge a common
thermodynamic reference, include all competing solution/ordered/liquid phases,
and validate against independent measurements.

## Install

Linux/WSL or a Linux HPC host with Python 3.12 is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-campaign.txt
# Install the appropriate official torch==2.7.1 CPU or CUDA wheel first.
python -m pip install -r requirements-mlip.txt
python -m pip install -r requirements-assessment.txt
python -m streamlit run app.py
```

No model weights, UPFs, EAM files or scheduler credentials are bundled.
For Quantum ESPRESSO install a compatible executable, MPI environment and verified
UPFs. See [atomistic-workflow.md](atomistic-workflow.md). Example shell variables:

```bash
export ALLOYPHASE_QE_COMMAND=pw.x
export ALLOYPHASE_QE_PSEUDO_DIR=/path/to/verified/upfs
export ALLOYPHASE_QE_PSEUDOS='{"Cu":"Cu.pbe-dn-kjpaw_psl.1.0.0.UPF","Ni":"Ni.pbe-spn-kjpaw_psl.1.0.0.UPF"}'
```

Confirm XC/UPF compatibility and convergence of energy, force, stress, k-points,
smearing, magnetic configurations, cell size, and candidate structures.
Staging a campaign does not require an installed QE or MLIP; running a job does.

## 1. Automated pair-correlation SQS

The native optimiser builds FCC/BCC/HCP primitive supercells and selects an exact
integer number of B atoms. It enumerates periodic neighbour-image pairs,
groups radial shells and minimises

    J = mean_s [ <sigma_i sigma_j>_s - (2 x_B - 1)^2 ]^2

where spins are -1/+1 occupations and the target is the infinite random alloy
pair correlation. Composition-preserving A/B swaps are annealed with a fixed
seed and geometric cooling. Multiple starts are scored; the lowest-error
candidate is retained. Both endpoint cells have the same supercell size.
Additional B2, L1_0 and L1_2 candidates may be included. Repeated composition
roundings are rejected rather than silently overwritten. Actual fractions,
initial/final pair RMSE, shell distances, multiplicities, self-image fraction,
and per-seed errors are recorded. Cell size is limited to 128 atoms for atomistic
campaigns (e.g. 3×3×3 FCC = 27 atoms, HCP = 54).

This is a pair-only SQS method, not full many-body cluster-space optimization
or ICET's SQS routine. For research, use composition-exact supercells,
supercell-shape and higher-order cluster convergence, and multiple independent
representative configurations. SQS energies are not configurational free energies.

## 2. High-throughput calculation campaigns

The sidebar **High-throughput research campaigns** has generation, run/collect,
active learning, HPC, single TI, TI grid/HPC and Gibbs prediction workflows.
The CLI supports equivalent reproducible local/HPC operations. Models file:

```json
[
  {"engine":"MACE","model":"small","device":"cpu"},
  {"engine":"CHGNet","model":"0.3.0","device":"cpu"},
  {"engine":"DFT (Quantum ESPRESSO)","model":"PBE","ecutwfc_Ry":80,
   "ecutrho_Ry":640,"kspacing":0.08,"spin":true,"spin_B":0.3,
   "pseudopotentials_acknowledged":true}
]
```

These settings are starting values, not universal convergence recommendations.
Generate and execute only the inexpensive screening models first:

```bash
python campaign_cli.py create --elements Cu Ni --prototypes FCC BCC \
  --compositions .25 .5 .75 --repeat 4 --shells 3 --seeds 3 \
  --steps 3000 --models-json models.json --out runs/cuni_campaign
python campaign_cli.py run runs/cuni_campaign --model-index 0
python campaign_cli.py run runs/cuni_campaign --model-index 1
python campaign_cli.py collect runs/cuni_campaign
```

Default mode is fixed-geometry single-point, necessary for fair cross-model
active acquisition. Use a separate campaign with --relax-json specifying
`{"mode":"cell+positions","max_steps":120,"fmax_eV_A":0.05,"stress_tol_eV_A3":0.01}`
for independent structural relaxation. The output is a model-specific 0 K hull,
not an isobaric finite-T diagram.

Each task has a deterministic ID and its own directory/attempt logs, input hash,
actual model tensor or UPF hashes, convergence/status, energy, stress, forces and
final structure. The manifest and immutable structure files are checksummed.
Atomic result publication and process-scoped POSIX locks prevent concurrent
writes to the same task. Interrupted jobs are rerun from their starting
structure, not resumed halfway through SCF/relaxation. Completed jobs are
skipped, failed/unconverged jobs require --retry. No incomplete job contributes
a valid formation-energy row. Collected per-model hulls use separate pure
references and refuse mixed checkpoint/UPF identities. A provisional hull
can be calculated from completed candidates only. Never mix absolute energies
from different Hamiltonians.

Portable input archive contains structures + manifest/checksum; workers create
task directories on execution. Do not edit existing manifests; create a new
campaign for changed settings. Use an HPC shared filesystem with working
POSIX flock and atomic rename semantics. Do not run simultaneous collectors
writing the same CSV. Linux/WSL is required for workers (fcntl).

## 3. Active learning and DFT acquisition

```bash
python campaign_cli.py acquire runs/cuni_campaign --dft-model-index 2 \
  --budget 5 --out runs/cuni_campaign/acquisition.csv
# Inspect selected rows and pass task indices to worker/run/hpc explicitly.
python campaign_cli.py run runs/cuni_campaign --indices 2 5 8
python campaign_cli.py collect runs/cuni_campaign
```

The example indices are illustrative; use actual ranked IDs.
Rank only candidates with successful identical-geometry MLIP data and complete
pure references for each MLIP. Pure DFT reference states are prioritised
before interiors. Acquisition uses MLIP formation-energy disagreement,
proximity to sampled hull (characteristic 0.05 eV/atom), greedy diversity
based on composition, phase one-hot, volume, size and pair descriptors,
and optional GP residual uncertainty. After at least four compatible DFT
labels and all pure DFT references, a fixed RBF Gaussian process fits
DFT formation energy minus mean MLIP formation energy. The GP has a simple
descriptor/kernel and fixed noise/length scale; this is a screening surrogate,
not a calibrated uncertainty measure, an on-the-fly force-field trainer,
or a guarantee of phase inclusion. Repeat acquisition after obtaining
new DFT labels. Never use the crude v0.5 benchmark settings as accurate
DFT training labels before convergence. True MLIP fine-tuning and force/stress
acquisition based on independently trained ensembles are future features.

## 4. MACE thermodynamic integration

The engine samples a linearly coupled classical Hamiltonian

    U_lambda = (1-lambda) U_reference + lambda U_MACE
    Delta F or Delta G = integral_0^1 <U_MACE - U_reference>_lambda d lambda

Each lambda window uses independent replicas with Metropolis atom displacement,
optional composition-preserving species swaps, and for isobaric sampling
symmetric log-volume proposals. NPT acceptance includes PV and (N+1) log(V'/V);
the extra 1 is the log-volume proposal Jacobian. It preserves an isotropic
cell shape. NVT gives Delta F; NPT gives Delta G. This is a genuine
equilibrium-statistical-mechanics TI path, not an unrelated MD trajectory
or switching work. At each accepted/rejected proposal actual reference and
MACE energies are evaluated; lambda means are integrated using trapezoidal
quadrature. Replicate-mean standard error and coarse/fine quadrature discrepancy
are separate diagnostics. Dumped state/acceptance/sample records enable
convergence checks, but there is no automatic phase identification,
autocorrelation correction, overlap test or metastability repair.

Reference options: ASE EMT (limited metals, useful to test delta calculations)
or trusted ASE-readable EAM (environment ALLOYPHASE_TI_EAM_FILE).
Example single job using the pilot structure and a short **unconverged** schedule:

```bash
printf '{"engine":"MACE","model":"small","device":"cpu"}' > mace.json
printf '{"temperature_K":900,"ensemble":"NPT","pressure_bar":1.01325,"lambda_count":3,"burn_steps":10,"production_steps":20,"sample_interval":2,"replicas":2}' > ti.json
python campaign_cli.py ti --elements Cu Ni --phase FCC_A1 \
  --structure data/benchmarks/cuni_v05/ti/NPT/initial.extxyz \
  --model-json mace.json --settings-json ti.json --reference EMT
```

This prints only Delta G. Energy zeros of unrelated potentials differ;
large correction magnitudes do not prove phase stability. For production
use equilibrated liquid and relaxed solid structures, longer chains, window
and size convergence, phase analysis, occupational partition conventions,
and an appropriate overlapping reference potential. Strongly differing models
may require intermediate or soft-core paths. NPT pressure must be positive.

### Absolute reference

A reference JSON must match reference model fingerprint, composition, phase,
particle number, temperature, ensemble and cell shape/pressure, occupational
sampling convention, and include physical source, reference F/G, uncertainty,
a shared partition-convention identifier and explicit acknowledgement.
Run correction-only first or inspect its request.json for the matching
reference_conditions. The UI exports a template. No absolute Gibbs row is
published without a compatible record. Input sigma is combined in quadrature
with empirical replica sampling SE (assuming independent errors); the
quadrature indicator is separate, not a total statistical uncertainty.

For compatible completed **Calphy** EAM Gibbs results v0.3, use
the explicit bridge. Confirm ASE EAM and LAMMPS run-0 energies/forces,
identical kinetic/occupational basins, identical cell shape constraints and
consistent particle labels/indistinguishability:

```bash
export ALLOYPHASE_TI_EAM_FILE=/path/to/same/potential.eam.alloy
python campaign_cli.py ti-reference /path/to/calphy/run \
  --structure /path/to/calphy/run/structure.extxyz --settings-json ti.json \
  --partition-convention classical-compatible-v1 \
  --acknowledge-equivalent-reference --out reference.json
python campaign_cli.py ti --elements Cu Ni --phase FCC_A1 \
  --structure /path/to/calphy/run/structure.extxyz --model-json mace.json \
  --settings-json ti.json --reference EAM --absolute-reference-json reference.json
```

The bridge checks Calphy report/logs and potential bytes, reference conditions
and species ordering, and refuses occupational swaps for an ordered-solid
Calphy reference. An actual, very short pure-Cu Calphy-to-MACE absolute pilot is included in
the benchmark directory; this interface has not been exercised with a
converged Calphy-MACE production free-energy state. Ordered SQS/Einstein solid basins do
not supply solution configurational entropy; do not equate a single occupational
pattern with a full solution partition function. Liquid and solid references
must belong to the same physical convention. The operator is responsible for
that compatibility; a label or file hash is not a physical proof.

### Explicit TI grids

Manifest example (each state contains its own optional absolute reference):

```json
{
  "elements":["Cu","Ni"],
  "model":{"engine":"MACE","model":"small","device":"cpu"},
  "reference":"EMT",
  "settings":{"ensemble":"NPT","pressure_bar":1.01325,"lambda_count":5,
              "temperature_K":900,"burn_steps":1000,"production_steps":5000,
              "sample_interval":10,"replicas":3},
  "states":[
    {"structure":"cu_fcc.extxyz","phase":"FCC_A1"},
    {"structure":"cu_fcc.extxyz","phase":"FCC_A1","settings":{"temperature_K":1200}},
    {"structure":"liquid_cu.extxyz","phase":"LIQUID"}
  ]
}
```

```bash
python campaign_cli.py ti-grid ti_states.json --out runs/ti_grid
python campaign_cli.py ti-worker runs/ti_grid --index 0
python campaign_cli.py ti-collect runs/ti_grid
```

One job per explicit state, independent windows/replicas, task-level
restart. UI accepts matching uploaded crystal/liquid structures by filename.
Correction-only or incomplete grids never export Gibbs samples. A complete
grid of absolute, consistently referenced NPT data (both pure endpoints)
can be exported as gibbs_grid.csv. For a fitted solution phase, both endmembers
and sufficient composition/temperature samples per phase are required.

## 5. HPC staging (Slurm and PBS Pro/OpenPBS)

```bash
python campaign_cli.py hpc runs/cuni_campaign --scheduler slurm \
  --indices 2 5 8 --out runs/dft_array --cpus 2 --mpi-ranks 4 \
  --walltime 04:00:00 --memory-gb 32 --concurrency 3
# Configure environment on cluster, then submit explicitly:
sbatch runs/dft_array/job.slurm

python campaign_cli.py hpc runs/ti_grid --scheduler pbs \
  --out runs/ti_array --cpus 4 --walltime 08:00:00 --concurrency 4
qsub runs/ti_array/job.pbs
```

Task mappings are zero-indexed, independent of original sparse task IDs.
Scripts request one node, resources and concurrency; separate CPU and GPU
arrays, use --gpus for CUDA models and --mpi-ranks for DFT only.
For multi-rank QE, configure e.g. ALLOYPHASE_QE_COMMAND="srun -n 4 pw.x"
(Slurm) or "mpirun -np 4 pw.x" (PBS), with matching site MPI settings.
Adjust module load, accounts/QOS, filesystem, launcher, GPU binding and
PBS dialect to local cluster policy. Generate scripts on the target shared
filesystem; they contain absolute paths. Run bash -n and inspect before
submission. No remote cluster or scheduler submission occurs automatically.
Use squeue/sacct or qstat and site-specific cancellation commands; interrupted
tasks have no successful result and can be rescheduled. The worker lock is
released when a process exits; HPC filesystem must support flock. Per-window
TI restart and multi-node orchestration are not yet implemented.

## 6. Predict from complete Gibbs data

```bash
python campaign_cli.py predict runs/ti_grid/gibbs_grid.csv \
  --out runs/prediction --order 1 --acknowledge-complete-gibbs
```

This invokes v0.4 weighted CALPHAD fit, checked TDB export and pycalphad
equilibrium, without extrapolating past the fit domain. UI displays phase
regions. Result TDB and model JSON can be used for v0.4 ESPEI calibration,
experimental validation and uncertainty propagation. A working software
pipeline does not imply a scientifically complete model: Gibbs samples must
include all relevant energy/entropy terms, phase candidates, composition
coverage and converged thermodynamics. No automated summation of total
QHA, ICET and TI energies is attempted.

See [actual benchmark artifacts](../data/benchmarks/cuni_v05/README.md).
Official technical references: [ICET SQS discussion](https://icet.materialsmodeling.org/advanced_topics/sqs_generation.html)
for broader cluster-space methods, [Slurm arrays](https://slurm.schedmd.com/job_array.html),
[ASE calculators](https://ase-lib.org/ase/calculators/calculators.html),
[Quantum ESPRESSO](https://www.quantum-espresso.org/), and
[MACE](https://mace-docs.readthedocs.io/).
