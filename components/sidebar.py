"""Main navigation."""
import streamlit as st


def render_sidebar():
    st.sidebar.title("AlloyPhase")
    st.sidebar.caption("Computational materials laboratory")
    page = st.sidebar.radio("Workspace", ["Binary phase diagrams", "Crystal structures", "Atomistic phase stability", "Finite-temperature thermodynamics", "Thermodynamic assessment", "High-throughput research campaigns", "Phase-field microstructure", "Research roadmap"])
    st.sidebar.divider()
    st.sidebar.caption("v0.6 • Multiscale phase-field transformations")
    st.sidebar.caption("All predictions depend on the supplied thermodynamic model and candidate phases.")
    return page
