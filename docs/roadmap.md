# Research development roadmap

## Milestone 1 — foundation (implemented)

Validated software execution of TDB-based Gibbs minimisation, phase-vertex export,
model provenance and crystal exploration. The Cu–Ni ideal model is a numerical
verification fixture only. Experimental reference validation remains outstanding.

## Milestone 2 — atomistic screening (implemented in v0.2)

- Implement a modular ASE calculator interface with explicit model ID/version,
  supported element set, checkpoint licence and energy-reference convention.
- Implemented FCC/BCC/HCP, ordered B2/L12/L10, seeded random substitution and custom CIFs. v0.5 adds a separately documented pair-correlation SQS optimiser. More prototypes and higher-order SQS remain future work.
- Implemented MACE and CHGNet as optional backends with pinned dependencies;
  calculate total energy, atomic forces and stress; relax cells/positions.
- Carry input/output structures, composition, convergence, energy per atom,
  elemental reference energies and computational provenance with each result.
- Compute formation energies and lower convex hulls, always separating distinct
  models and preserving energy units. Hulls describe 0 K candidate stability.
- Compare independently calculated formation-energy hulls for identical candidate sets. Independent DFT/experimental convergence benchmarks remain needed.

## Milestone 3 — DFT (initial local/CLI adapter implemented)

Use ASE plus Quantum ESPRESSO with compatible pseudopotentials, explicit
exchange-correlation functional, k-point and cutoff convergence, and magnetic
configuration choices. A local/CLI adapter is available, including input/output provenance and SCF completion checks. For large calculations run the CLI within an HPC allocation. v0.5 adds restartable task manifests and Slurm/PBS staging. A hosted queue and remote worker APIs remain future work.
Import existing outputs with consistent reference conventions before attempting
a model comparison. VASP can be optional for users with a valid licence.

## Milestone 4 — finite-temperature thermodynamics (v0.3 initial implementation)

Implemented harmonic Phonopy forces/free energies, fixed-lattice ICET canonical
Monte Carlo integration, local LAMMPS/Calphy classical absolute free energies
for ordered solids and liquids, and a sampled common-tangent phase map.
See [the implementation guide](finite-temperature.md) for scope and benchmarks.
QHA and CALPHAD fitting/ESPEI were implemented in v0.4. Still needed: complete
solid-solution Gibbs free energies and robust compositional and thermal sampling; validate melting and coexistence properties, then fit
appropriate Gibbs models (Redlich–Kister or sublattice/compound energy formalism).
Use ESPEI for parameter fitting and uncertainty analysis, export a traceable TDB,
and feed it into the existing equilibrium module. Do not double-count entropy
already included in an underlying model.

## Milestone 5 — cross-model validation

Add independent assessed or experimental Cu–Ni, Ag–Cu and Al–Cu reference
datasets with documented permissions. Quantify phase-boundary and invariant
reaction errors, model validity, energy/force error, and simulation cost. Only
then attempt multi-model prediction, active-learning selection of DFT data,
uncertainty propagation and inverse alloy design.

Separate frontend, scientific core and computational workers before production
hosting. Each job must be cancellable, reproducible, resource-limited and retain
model version, structure, relaxation and simulation parameters.

## Milestone 6 — v0.5 implemented research campaign workflows

Pair-correlation SQS generation; immutable, restartable multi-model calculation
tasks; active-learning DFT acquisition and optional GP discrepancy surrogate;
MACE reference-Hamiltonian NVT/NPT TI, state grids, explicit Calphy reference
bridge, Slurm/PBS staging and Gibbs-to-TDB predictor. See
[campaign workflow](campaign-workflow.md).

Remaining priority: converged physical solution/liquid free-energy grids with
consistent reference partition, advanced sublattice/magnetic models, true
MLIP force-field training and calibrated uncertainty, independent alloy
validation, and multi-node/remote orchestration with cancellation.
