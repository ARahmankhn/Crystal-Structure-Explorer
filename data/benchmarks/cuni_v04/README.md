# v0.4 reproducible pilot results

These artifacts record actual execution of MACE/Phonopy, MACE/LAMMPS and
ESPEI, **not a single end-to-end predictive Cu–Ni assessment**. The QHA and
MD pilots use the same official MACE small checkpoint; the CALPHAD fitting
fixture is original synthetic Gibbs data, deliberately separate from these
atomistic results and from genuine measured observations.

## Cu FCC isotropic QHA (actual)

MACE 0.3.17 small, double precision, CPU, 7 volume ratios 0.92–1.16,
Phonopy 3.5.1, 2×2×2 primitive-cell supercell, 8×8×8 q mesh,
0.01 Å displacement, pressure 1.01325 bar. Internal positions relaxed
with fixed cell. See qha/free_energy.csv, volume_samples.csv and provenance.
T=0/300/600/900 K: equilibrium volumes 11.876/12.004/12.191/12.387 Å³/atom;
bulk moduli 145.78/140.61/134.05/126.16 GPa. Gibbs energies include static
+ harmonic phonons + PV. These are unconverged pilot predictions, not
validated thermal expansion or elastic constants; gradients use only four
temperatures. No alloy configurational entropy or electronic contribution.

## Cu7Ni MACE–LAMMPS MD (actual)

8 atoms, 600 K initial velocity distribution, NVE, 20 steps at 1 fs;
single-rank LAMMPS July 2025 update 4 Python callback. Actual run-0
coupling checks: energy and force mismatch zero at reported precision;
maximum virial-pressure mismatch 0.00118 bar. Between steps 5 and 20,
total energy changed about 4.02e-6 eV/atom. Tiny time/size pilot, not a
melting, liquid stability, or free-energy calculation. Native MACE plugin
not exercised; no checkpoint redistributed.

## Synthetic Gibbs model, real measurement comparisons

108 fixture rows per pressure, two withheld Gibbs-energy samples, one FCC
and one liquid solution, linear-T coefficients and RK order 1.
The two model fits are independent fixed-isobar fixtures; no functional
pressure dependence is implied. The TDBs are numerical demonstrations.

- Atmospheric case: NIST TN 2312 two measured/reference pure endpoint
  temperatures, held out: RMSE 9.825 K. See synthetic_atmospheric/nist_*.
- Vacuum case: Rukmangathan and Vijayan (2008), spot-technique selected
  nominal-composition solidus/liquidus measurements; 10 resolved points,
  uncalibrated RMSE 21.671 K. For the exact 8-point holdout split before
  ESPEI, RMSE 23.692 K.
- Native ESPEI 0.9.1 ran 20 iterations, four walkers on two liquid
  interaction coefficients VV0012 and VV0014 (normal prior width 0.01
  eV/atom; relative walker spread 0.02). Two measurements at 34.84 wt.% Ni
  used for calibration; eight other rows from the same study held out.
  Best sampled posterior state, after 50% burn-in: holdout RMSE 23.990 K,
  i.e. **no improvement**. Four walkers × 10 post-burn steps = 40 finite
  correlated states, not 40 independent samples. No convergence claim.
  See synthetic_vacuum/espei (native TDB, input datasets, log, trace
  exported to CSV), and posterior_* files. The posterior map uses the
  best sampled state post-burn; the native optimized TDB is separately
  retained. Conditional uncertainty bands omit systematic model errors,
  and are not calibrated prediction intervals. DOE and independent
  experiments are needed before quantitative use.

Source and measurement limitations: [experimental data README](../../experimental/README.md).
No empirical Gibbs fit from atomistic results is claimed. Solid-liquid
free energies over the full composition/temperature grid remain to be computed.
