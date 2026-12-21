# Verification record: v0.1 foundation

Development validation performed on Linux, Python 3.12.16, with:

- Streamlit 1.68.0
- Pymatgen 2026.10.24 / pymatgen-core 2026.12.15
- ASE 3.30.0
- PyCalphad 0.11.2
- NumPy 2.3.5, Pandas 3.1.2, Plotly 6.9.0, xarray 2026.12.0
- Matplotlib 3.10.8, pytest 9.2.0

The default Cu–Ni demonstration mesh (41 temperatures, 61 compositions,
1200–1800 K, 101325 Pa) returned 2,501 resolved equilibrium points:
1,404 FCC_A1, 1,025 LIQUID and 72 FCC_A1 + LIQUID.
Maximum absolute atomic-fraction balance residual was 8.50e-9 (rounded up).
The native mapping solver generated liquid/FCC coexistence lines from the
same database. This was a numerical verification of the educational model,
not comparison against experimental phase-diagram measurements.

Run the regression suite using `python -m pytest -q`. Tests include
actual Streamlit reruns and equilibrium calculations. No remote deployment,
DFT, MLIP, commercial TDB, or independent experimental validation was performed.

## v0.2 atomistic verification

CPU/Linux, Python 3.12.16, ASE 3.30.0, PyTorch 2.7.1+cpu,
MACE-Torch 0.3.17, CHGNet 0.4.2 and Quantum ESPRESSO 6.7MaX.
MACE-MP small was loaded from the official distribution; CHGNet 0.3.0
from the installed pretrained model. Both actual checkpoint tensor hashes
are recorded in the benchmark provenance.

Relaxed Cu–Ni FCC smoke (three candidates including eight-site equiatomic
random cell, seed 0, same geometry protocol):

| Model | Pure Cu (eV/atom) | Pure Ni (eV/atom) | Alloy formation energy (meV/atom) | Eligible |
| --- | ---: | ---: | ---: | ---: |
| MACE small | -4.090394 | -5.732349 | +9.367 | 3/3 |
| CHGNet 0.3.0 | -4.083444 | -5.746619 | +7.555 | 3/3 |

Both runs used FIRE cell/position relaxation, fmax 0.05 eV/angstrom,
stress tolerance 0.01 eV/angstrom^3 and 120 steps maximum. The predicted
positive formation energies place the sampled equiatomic candidates above
the elemental tie line **within this small sampled set only**.

Three-engine technical smoke: pure FCC Cu, pure FCC Ni, and compact,
unrelaxed two-atom B2 CuNi. All three MACE, CHGNet and QE-PBE runs resolved
all three candidates. QE used licensed/public PSLibrary PBE PAW files
listed in the provenance and coarse electronic settings; the SCF outputs
reported convergence and JOB DONE. The PBE energy difference is not
physically trustworthy at the deliberately coarse k-point spacing.
A first larger eight-atom DFT run was stopped after its elemental SCFs
finished because the alloy SCF was too expensive for this integration test.
A fully relaxed DFT batch, dense k-point and cutoff convergence,
PBEsol, other checkpoints, GPU execution and experimental validation
remain untested. The actual numerical output files are in data/benchmarks.

The v0.2 regression suite includes the v0.1 tests, analytic convex-envelope
and reference selection tests, candidate generation, CIF validation,
QE input generation and completion checks, real ASE test-fixture execution,
and opt-in real MACE/CHGNet/QE execution plus a Streamlit comparison test.
Enable with RUN_MLIP_SMOKE=1 RUN_QE_SMOKE=1 once configured; normal tests
skip optional genuine model computations when those variables are absent.

Final run with all optional engine tests enabled: **29 passed in 46.29 s**.
Four dependency warnings were emitted (pytest/anyio deprecation and trusted
MACE/e3nn checkpoint loading); no test failed or was skipped.
