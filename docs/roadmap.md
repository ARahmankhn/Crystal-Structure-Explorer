# Research development roadmap

## Milestone 1 — foundation (implemented)

Validated software execution of TDB-based Gibbs minimisation, phase-vertex export,
model provenance and crystal exploration. The Cu–Ni ideal model is a numerical
verification fixture only. Experimental reference validation remains outstanding.

## Milestone 2 — atomistic screening

- Implement a modular ASE calculator interface with explicit model ID/version,
  supported element set, checkpoint licence and energy-reference convention.
- Generate FCC/BCC/HCP, ordered prototypes and disordered SQS configurations.
- Add MACE and CHGNet as optional backends in separate dependency environments;
  calculate total energy, atomic forces and stress; relax cells/positions.
- Carry input/output structures, composition, convergence, energy per atom,
  elemental reference energies and computational provenance with each result.
- Compute formation energies and lower convex hulls, always separating distinct
  models and preserving energy units. Hulls describe 0 K candidate stability.
- Compare locally computed and independently sourced DFT reference energies.

## Milestone 3 — DFT

Use ASE plus Quantum ESPRESSO with compatible pseudopotentials, explicit
exchange-correlation functional, k-point and cutoff convergence, and magnetic
configuration choices. Queue remote/HPC jobs, do not execute DFT in a web request.
Import existing outputs with consistent reference conventions before attempting
a model comparison. VASP can be optional for users with a valid licence.

## Milestone 4 — finite-temperature thermodynamics

Add phonon/QHA calculations for solids, configuration sampling or cluster
expansion/Monte Carlo for disorder, and liquid/anharmonic free energies via
thermodynamic integration. Validate melting and coexistence properties, then fit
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
