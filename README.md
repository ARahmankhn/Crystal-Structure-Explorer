# AlloyPhase | Crystal Structure Explorer

A Streamlit materials laboratory developed from the Crystal Structure Explorer scaffold.
This first development milestone implements real CALPHAD equilibrium calculations and
crystal analysis; it does **not** yet perform DFT or machine-learning interatomic-potential simulations.

## Run locally

Python 3.12 is the tested environment. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. No account, API key or GPU is needed for this release.

### Binary phase diagrams

1. Choose the bundled **educational Cu–Ni demonstration** or upload an authorised TDB.
2. Select two distinct elements contained in the database; compatible phases are
   filtered automatically and all are included by default.
3. Set temperature, pressure and mesh resolution. Calculate the equilibrium diagram.
4. Explore coloured stability fields and calculated coexistence endpoints. Inspect
   a sampled temperature/composition to obtain equilibrium phase fractions,
   individual phase compositions and Gibbs energy. Optionally map conventional
   boundary lines and download the mapped PNG.
5. Download the mesh CSV, phase-vertex CSV, input TDB and provenance JSON.

The database's Gibbs energy model determines the result. The bundled Cu–Ni TDB is
an original ideal-solution educational model using rounded illustrative melting
parameters, not a literature assessment. No real Cu–Ni phase diagram has been
validated against experimental data in this release. Other binary systems require
a compatible, trusted thermodynamic database. The solver cannot predict arbitrary
element pairs from elemental identities alone.

### Crystal structures

Select the bundled ideal FCC copper structure or upload a single CIF. Inspect
formula, density, lattice parameters, volume, sites/occupancies, symmetry and a
rotatable Cartesian unit cell; export CIF or site CSV. Reported crystallographic
symmetry is inferred at the selected numerical tolerance. Partial occupancy is
shown as a site species mixture, not converted to an explicit atomistic configuration.

## Verification

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests include the analytic ideal-solution tie line and lever rule, pure-endmember
phase stability, reversal of element order, fraction and composition balance,
same-phase miscibility gaps, input validation, phase mapping, CIF geometry and
Streamlit end-to-end smoke tests.

See [scientific methods and limitations](docs/scientific-method.md) for the model
equations and evidence requirements, and [development roadmap](docs/roadmap.md)
for the DFT/MLIP integration sequence.

## Project layout

- `app.py`: Streamlit entry point and workspace navigation
- `components/`: views, plots and interactive controls
- `utils/`: reusable crystal and equilibrium routines
- `data/`: original demonstration inputs; no commercial thermodynamic databases
- `tests/`: scientific regression and UI smoke tests
- `docs/`: algorithm assumptions, validation criteria and research roadmap
