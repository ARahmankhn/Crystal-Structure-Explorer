# v0.5 actual research workflow pilots

All data here are technical integration checks, not converged binary phase
assessment results. No pretrained weights, UPFs or EAM potential files are
redistributed. The prior v0.4 synthetic thermodynamic fit remains a separate
numerical example.

## Pair SQS and MLIP campaign

Five FCC Cu–Ni 27-site cells (two pure endpoints and three interior points);
3 neighbour shells, 1500 swap attempts per start, 3 starts, seeds 42–44.
The actual fractions are rounded to the finite site count.

| Requested Ni at.% | Actual Ni at.% | Initial pair RMSE | Optimised pair RMSE |
|---:|---:|---:|---:|
| 25 | 25.926 | 0.10436 | 0.03027 |
| 50 | 51.852 | 0.11771 | 0.03841 |
| 75 | 74.074 | 0.05240 | 0.03027 |

All ten actual fixed-geometry MACE-small and CHGNet-0.3.0 tasks succeeded.
Independent endmember references give these sampled formation energies:

| Ni at.% | MACE eV/atom | CHGNet eV/atom |
|---:|---:|---:|
| 0 | 0 | 0 |
| 25.926 | 0.017516 | 0.008275 |
| 51.852 | 0.015920 | 0.004287 |
| 74.074 | 0.002241 | 0.001672 |
| 100 | 0 | 0 |

These are unrelaxed finite size cells and candidate-limited 0 K values,
not experimental validation or a finite-temperature prediction.
The 15-task manifest included five pending DFT labels. A budget of three
selected the Cu and Ni reference cells and FCC-14of27-SQS. The latter was selected
by actual MLIP disagreement, hull proximity and diversity; there were no DFT
labels available in this SQS campaign, so GP residual refinement was disabled.
The bundled acquisition CSV records ranking and selection. GP update and
repeat selection are separately tested using labelled numerical fixtures.

Files under sqs_campaign include original immutable manifest and inputs,
compact actual model results and tensor provenance, and the active-learning
ranking. A fresh worker recomputes them from the original inputs; full local
attempt scratch directories are intentionally not committed.

## Quantum ESPRESSO compact campaign

Three actual independent QE tasks (not the expensive SQS labels above) on
the small FCC Cu, FCC Ni and two-site ordered B2 CuNi geometries from v0.2.
QE 6.7MaX, PBE, PSLibrary PAW Cu/Ni, 80/520 Ry, k-spacing 0.45 Å^-1,
cold smearing 0.02 Ry, spin initialisation Ni 0.3, SCF tolerance 1e-6 Ry.
All 3 tasks gave converged SCF status, forces and stress. Original ASE inputs,
native espresso.pwi/pwo and actual UPF SHA256 provenance are in qe_campaign.
The coarse k-point settings, fixed unrelaxed geometry and magnetic initialization
produce unphysical sampled B2 formation energy (about -4.65 eV/atom).
This is deliberately a software test, **not a usable DFT training dataset**.
Converge all parameters and magnetic states before using data as labels.

## MACE reference-Hamiltonian TI (actual corrections)

Cu7Ni, 8 atoms, official MACE small + ASE EMT, 900 K, lambda=0/0.5/1,
2 replicas each, 10 burn-in + 20 production single-proposal steps, sample
every 2 steps. Isobaric run: 1.01325 bar. Raw integrands, samples, actual model
and reference provenance, initial/final geometries and acceptance diagnostics
are included in ti/NVT and ti/NPT.

| Ensemble | Free-energy correction (eV/atom) | Replica SE (eV/atom) | Coarse quadrature difference (eV/atom) |
|---|---:|---:|---:|
| NVT | -4.311616 | 0.002308 | 0.001426 |
| NPT | -4.307015 | 0.001548 | 0.003190 |

These are differences between two unrelated potential energy references,
not absolute values. No reference free energy was known in these two
runs, so no absolute sample was published. The schedules are far too short
for meaningful physical convergence; SE and quadrature error omit correlation,
phase stability and model uncertainty.

## HPC

Slurm and PBS scripts were generated from the actual selected SQS DFT tasks;
they contain the source host's absolute paths and must be regenerated on
the target host. Both scripts passed shell syntax checks; separate single-task
Slurm/PBS worker scripts were executed locally with array environment emulation
and correctly skipped a completed actual QE job. No real external scheduler
or MPI/GPU cluster was contacted.

## Actual pure Cu Calphy-to-MACE absolute reference pilot

A separate 32-atom FCC Cu solid at 300 K and 1.01325 bar used the trusted
CuNi.eam.alloy potential shipped with the tested LAMMPS wheel. ASE EAM and
LAMMPS on the same displaced structure agreed to 2.399e-7 eV/atom in energy
and 8.092e-5 eV/Å maximum force. Calphy 2.3.1/LAMMPS produced an absolute
classical ordered-solid reference of -3.573753 eV/atom (reported error
0.000830 eV/atom; dissipation -0.001693 eV/atom; average pressure 52.75 bar
against the permissive pilot tolerance of 1500 bar). Settings: 2000
equilibration steps, 4000 switching steps, two iterations, 2000 small steps.
A matching source/partition/conditions record was constructed and fed into
the MACE NPT TI bridge.

The MACE coupling used only three lambda windows and two replicas, each
with one burn-in and four production proposals (30 total proposals).
The exported MACE classical Gibbs sample is -4.124184 eV/atom.
This tiny pilot and the EAM equivalence check establish data flow and
unit conventions, not ensemble convergence or quantitative reliability.
Reference partition and isotropic basin compatibility were assumed for
this pure FCC solid demonstration. Even the reported combined reference/
replicate SE is not a convergence or model-error interval. No full binary
absolute Gibbs grid, liquid phase, occupational entropy or assessed
phase diagram is claimed.

See absolute_cu_pilot for actual Calphy input/report/logs, reference
record, equivalence check and MACE samples. Supply the potential separately
using its recorded SHA256 to reproduce. The original potential is not bundled.

## Full local regression

60 tests passed, one skipped (ICET optional runtime not installed in this
environment); includes real QE, MACE, CHGNet, Phonopy, ESPEI,
LAMMPS/Calphy and v0.5 MACE TI, plus Streamlit workflow tests. Scheduler
shell dispatch tested locally, not on an actual Slurm/PBS cluster.
