"""AlloyPhase: CALPHAD equilibrium and crystal structure exploration."""
import streamlit as st
from components.sidebar import render_sidebar
from components.results import display_results
from components.phase_diagram import render_binary
from components.atomistic import render_atomistic

st.set_page_config(page_title="AlloyPhase | Materials Laboratory",page_icon="⚛",layout="wide")
page = render_sidebar()
if page == "Binary phase diagrams":
    render_binary()
elif page == "Crystal structures":
    display_results()
elif page == "Atomistic phase stability":
    render_atomistic()
else:
    st.title("Research roadmap")
    st.write("Current release: thermodynamic equilibrium solver, crystal analysis and atomistic phase-stability screening.")
    st.markdown("""
| Capability | Status |
|---|---|
| Crystal parsing, symmetry, 3D cell | Implemented |
| Binary equilibrium from supplied TDB | Implemented |
| MLIP/DFT calculator adapters | Implemented (optional runtime dependencies) |
| Atomistic formation energy and convex hull | Implemented |
| Finite-temperature solid and liquid free energies | Planned |
| CALPHAD parameter fitting and TDB export | Planned |
| Cross-model and experimental validation | Planned |

DFT and MLIPs calculate energies, forces and stresses; they do not by themselves yield finite-temperature phase equilibria.
Atomistic adapters generate consistently referenced energies. Finite-temperature free-energy calculations and validation remain future work.
""")
