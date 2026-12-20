# Atomistic phase stability — v0.2

## Supported backends

| Engine | Explicit selections | Calculation |
| --- | --- | --- |
| MACE-MP | small, medium, medium-mpa-0 | ASE energy, forces and stress, float64 |
| CHGNet | 0.3.0, r2scan | ASE energy, forces and stress |
| Quantum ESPRESSO | PBE, PBEsol | Plane-wave pseudopotential SCF, optional collinear spin, ASE relaxation |

The program imports optional model packages lazily. PyTorch 2.7.1 is pinned
for the tested MACE 0.3.17/CHGNet 0.4.2 environment; a newer runtime may no
longer have APIs needed by the e3nn dependency. Install the correct CPU or
CUDA wheel from PyTorch first. Check model licences and cite model authors
before distributing weights/results. Model weights are not embedded in this repository.

## Candidate generation and thermodynamics

Select from the supported metallic element list; a model must in addition
support the elements. Each selected FCC, BCC or HCP prototype provides both
pure-component references and seeded random substitution configurations.
The requested composition is rounded to an integer site count and the actual
composition is reported. B2, L12-A3B, L12-AB3 and L10 can be included.
Seeded substitution is not an SQS and does not reproduce a random alloy
thermodynamic limit. Custom ordered binary CIFs may extend the finite candidate
set. Initial lattice sizes are estimated by interpolating nearest-neighbour
distances; relaxed geometry, not the prototype name, determines the final structure.
Relaxed structures may reconstruct. No automatic structure reclassification or
vibrational/dynamical stability test is yet implemented.

With x = N_B/N, compute E_atom = E_total/N, and
Delta E_f = E_atom - [(1-x) E_A + x E_B].
Within each run, E_A and E_B are the lowest eligible energy per atom among its
pure endmember candidates. A pure element may possess omitted ground-state
structures, so additional prototypes or custom CIFs and validation are required.
The hull connects minima using a lower convex-envelope algorithm. E_above_hull
is the vertical energy difference to the envelope at the same actual composition.
Distinct competing structures are retained, including equal-stoichiometry entries.
A 1e-6 eV/atom numerical threshold defines sampled hull membership; this is not
a physical stability confidence interval.

FIRE optimises atomic positions, or atoms and cell via ASE FrechetCellFilter
(nominal zero external pressure). Candidate energy is eligible only when the
chosen optimisation converges, final forces/stress meet the relevant criteria
and all required results are finite. Nonconverged/failed candidates are reported
but excluded. A missing pure reference prevents hull construction. A partial
hull is provisional. Single-point calculations are explicitly unrelaxed;
positions-only calculations are constrained to a fixed cell. Neither is a
fully relaxed zero-pressure hull.

All outputs are electronic/atomistic potential-energy estimates, not Gibbs
free energies. Phonon zero-point and thermal vibrational, configurational,
magnetic, liquid and electronic thermal corrections are omitted. DFT uses
cold smearing; the reported finite-smearing energy requires smearing
convergence for a 0 K estimate. MACE/CHGNet may not describe magnetic states
or alloy configurations accurately; validate on relevant independent data.

## Running Quantum ESPRESSO

Install `pw.x` and a consistent pseudopotential library (e.g. PSLibrary or
SSSP), with both selected elements. Operator-managed environment variables
are used instead of arbitrary browser-provided executables or files.

Linux/WSL example (replace paths and filenames with the actual installed files):

```bash
export ALLOYPHASE_QE_COMMAND="pw.x"
export ALLOYPHASE_QE_PSEUDO_DIR="$HOME/pseudopotentials"
export ALLOYPHASE_QE_PSEUDOS='{"Cu":"Cu.pbe-dn-kjpaw_psl.1.0.0.UPF","Ni":"Ni.pbe-spn-kjpaw_psl.1.0.0.UPF"}'
python -m streamlit run app.py
```

For an allocated MPI job, the trusted operator may configure, for instance,
`ALLOYPHASE_QE_COMMAND="mpirun -np 4 pw.x"` (only if compatible with the
cluster scheduler). Configure environment variables in the same shell that
launches the CLI/app. For Windows, Linux/WSL is the preferred QE environment.

The model settings expose wavefunction/charge-density cutoffs (Ry), k-point
spacing (ASE reciprocal-cell convention), cold smearing, SCF mixing beta and SCF convergence.
Choose PBE or PBEsol only with matching UPFs; the operator must acknowledge
compatibility. UPF file SHA-256 hashes and available UPF v2 header data are
recorded. The program checks the header element if available; it does not
automatically prove functional/cutoff suitability. Check the UPF recommended
cutoffs and perform cutoff, k-point, smearing and supercell convergence.
The GUI/CLI collinear spin starting values are fractional spin polarisations
in [-1,1] passed through ASE to QE starting_magnetization, not measured
magnetic moments. Alternative magnetic orderings and spin-orbit effects
require dedicated calculations; current uniform element-wise spin seeds
cannot enumerate antiferromagnetism.

For each SCF invocation ASE writes espresso.pwi, calculates with pw.x,
parses energy, force and stress and checks for an electronically converged
completion message. Relaxation can issue many separate SCF calculations;
the latest QE inputs/outputs and optimisation log are retained. Raw wavefunctions
and scratch/restart files are omitted from the downloadable archive.

### CLI examples

A minimal batch with three FCC geometries (pure Cu, pure Ni, x_Ni=0.5):

```bash
python atomistic_cli.py Cu Ni --engine MACE --model small --prototypes FCC --compositions .5 --no-ordered
python atomistic_cli.py Cu Ni --engine CHGNet --model 0.3.0 --prototypes FCC --compositions .5 --no-ordered
```

After configuring QE, a deliberately coarse, spin-polarised single-point smoke
calculation with FCC elemental references and a compact two-atom B2 candidate
(not converged production settings):

```bash
python atomistic_cli.py Cu Ni --engine "DFT (Quantum ESPRESSO)" --model PBE --prototypes FCC --compositions .5 --only-candidate FCC-Cu --only-candidate FCC-Ni --only-candidate B2-AB --mode single-point --ecutwfc 80 --ecutrho 520 --kspacing .45 --conv-thr 1e-6 --spin --spin-b .3 --acknowledge-qe-pseudos
```

Use `--list-candidates` to see available candidate IDs and repeat `--only-candidate` to limit the calculation. Use `--mode cell+positions` for geometry relaxation with converged electronic
settings; it can be much more expensive. Add `--cif file.cif` for each ordered
custom structure. Use `--help` for all options. CLI runs write persistent data
to runs/<run_id>; a partial/invalid run exits with status 2.

## Comparison and reproducibility

Every run has its own pure references and independent checkpoint identity.
The comparable-run overlay requires matching element order, relaxation
settings and SHA-256 hashes of all initial candidate structures, with
complete eligible batches. Never subtract raw total energies across calculators.
Model disagreement is not a calibrated measure of uncertainty. Export
energies.csv, hull.csv, provenance.json and initial/final extended XYZ files,
plus logs and available QE inputs/outputs. The checkpoint parameter/buffer
hash represents the actual model loaded at calculation precision, not a hash
of the serialized checkpoint file.

## Runtime and scope

The Streamlit runner is synchronous and intended for a trusted local user;
large full-cell DFT batches can take hours or days, use the CLI within a
scheduled HPC allocation. Limit batches to 100 candidates of at most 128 atoms.
A production multi-user service needs asynchronous worker isolation, cancellation,
resource quotas, job recovery, authentication and storage controls. No public
deployment or remote compute provisioning is performed by this release.

## References

- MACE foundation models: https://mace-docs.readthedocs.io/en/latest/guide/foundation_models.html
- MACE model distribution: https://github.com/ACEsuit/mace-mp
- CHGNet API and checkpoints: https://chgnet.lbl.gov/api
- ASE Quantum ESPRESSO calculator: https://ase-lib.org/ase/calculators/espresso.html
- Quantum ESPRESSO pseudopotential library: https://pseudopotentials.quantum-espresso.org/
- QE documentation: https://www.quantum-espresso.org/Doc/INPUT_PW.html
