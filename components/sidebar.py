"""Main navigation."""
import streamlit as st


def render_sidebar():
    st.sidebar.title("AlloyPhase")
    st.sidebar.caption("Computational materials laboratory")
    page = st.sidebar.radio("Workspace", ["Binary phase diagrams", "Crystal structures", "Atomistic phase stability", "Finite-temperature thermodynamics", "Research roadmap"])
    st.sidebar.divider()
    st.sidebar.caption("v0.3 • Finite-temperature thermodynamics")
    st.sidebar.caption("All predictions depend on the supplied thermodynamic model and candidate phases.")
    return page
