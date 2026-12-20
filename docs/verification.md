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
