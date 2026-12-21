# Three-engine technical single-point benchmark

Actual CPU run on the same three unrelaxed structures: primitive FCC Cu,
primitive FCC Ni and a two-atom B2 CuNi structure. Each engine uses its own
pure elemental references. The input structures are included.

QE uses PBE, QE 6.7MaX, PSLibrary PAW PBE UPFs, 80 Ry wavefunction and
520 Ry charge-density cutoffs, 0.45 inverse-angstrom ASE k-point spacing,
0.02 Ry cold smearing, 1e-6 Ry SCF threshold, mixing beta 0.3, and a 0.3 Ni
starting spin-polarisation fraction. All three SCF jobs finished with
electronic convergence, forces and stress. The very coarse reciprocal-space
sampling (including Gamma-only B2), unrelaxed geometries and single magnetic
initialisation produce unreliable formation energies; in particular the QE
B2 energy is far more negative than the MLIP estimates. This is deliberately
an integration smoke test, **not** an accuracy benchmark. Do not use these
outputs to infer actual Cu-Ni phase stability or calibrate MLIPs.

The original input settings, UPF names/header/hash and model tensor hashes
are in the provenance files. No pseudopotentials, QE executable or pretrained
checkpoints are redistributed. Official pseudopotential sources:

- https://pseudopotentials.quantum-espresso.org/legacy_tables/ps-library/cu
- https://pseudopotentials.quantum-espresso.org/legacy_tables/ps-library/ni

Compare against the separate relaxed FCC MLIP demonstration in cuni_mlip.
