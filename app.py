"""AlloyPhase: CALPHAD equilibrium and crystal structure exploration."""
import streamlit as st
from components.sidebar import render_sidebar
from components.results import display_results
from components.phase_diagram import render_binary
from components.atomistic import render_atomistic
from components.finite_temperature import render_finite_temperature
from components.assessment import render_assessment
from components.campaign import render_campaign
from components.microstructure import render_microstructure
from components.kinetics import render_kinetics

st.set_page_config(page_title="AlloyPhase | Materials Laboratory",page_icon="⚛",layout="wide")
page = render_sidebar()
if page == "Research projects":
    from components.projects import render_projects
    render_projects()
elif page == "Binary phase diagrams":
    render_binary()
elif page == "Crystal structures":
    display_results()
elif page == "Atomistic phase stability":
    render_atomistic()
elif page == "Finite-temperature thermodynamics":
    render_finite_temperature()
elif page == "Thermodynamic assessment":
    render_assessment()
elif page == "High-throughput research campaigns":
    render_campaign()
elif page == "Phase-field microstructure":
    render_microstructure()
elif page == "Kinetics, TTT/CCT & UQ":
    render_kinetics()
else:
    st.title("Research roadmap")
    st.write("Current release: thermodynamic equilibrium solver, crystal analysis, atomistic phase-stability screening and finite-temperature free-energy workflows.")
    st.markdown("""
| Capability | Status |
|---|---|
| Crystal parsing, symmetry, 3D cell | Implemented |
| Binary equilibrium from supplied TDB | Implemented |
| MLIP/DFT calculator adapters | Implemented (optional runtime dependencies) |
| Atomistic formation energy and convex hull | Implemented |
| Phonopy harmonic solids, ICET configurational Monte Carlo, LAMMPS/Calphy integration | Implemented (optional engines; convergence required) |
| Sampled finite-temperature Gibbs phase map | Implemented (compatible free-energy input required) |
| Isotropic QHA and MACE-driven LAMMPS pilots | Implemented |
| CALPHAD Redlich–Kister fitting and TDB export | Implemented |
| ESPEI calibration, holdout experimental validation and conditional UQ | Implemented; assessment remains incomplete |
| Pair-correlation SQS, restartable multi-model grids and HPC task arrays | Implemented |
| MACE reference Hamiltonian TI and active-learning DFT acquisition | Implemented; converged absolute alloy dataset required |
| OpenPhase grain growth, solidification, eutectic and NiTi precipitation | External native pilots; local CALPHAD and MLIP evidence bridges; validation required |
| Multiphase Gibbs-field, kinetic databases, precipitation/coarsening, interface mobility, TTT/CCT and kinetic UQ | Implemented scoped binary pilots; independent experimental rate holdout; broader validation required |

DFT and MLIPs calculate energies, forces and stresses; they do not by themselves yield finite-temperature phase equilibria.
Atomistic adapters generate consistently referenced energies. Finite-temperature modules provide constrained screening or absolute free energies; comprehensive assessed models and convergence across independent experiments remain future work.
""")
