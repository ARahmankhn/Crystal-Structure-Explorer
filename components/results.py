"""Crystal analysis view and downloadable structure data."""
from pathlib import Path
import pandas as pd
import streamlit as st
from utils.structure_parser import load_structure
from utils.symmetry import get_space_group
from utils.visualization import plot_structure

ROOT = Path(__file__).resolve().parents[1]


def display_results():
    st.title("Crystal structure explorer")
    st.caption("Inspect a periodic crystal, its unit cell, composition and inferred symmetry.")
    source = st.radio("Structure source", ["Example: FCC copper", "Upload CIF"], horizontal=True)
    if source == "Upload CIF":
        upload = st.file_uploader("Crystallographic information file", type="cif")
        if upload is None:
            st.info("Select a CIF to inspect the structure.")
            return
        raw = upload.getvalue()
    else:
        raw = (ROOT / "data/sample_structures/copper.cif").read_bytes()
    prec = st.slider("Symmetry distance tolerance (Å)", 0.001, 0.100, 0.010, 0.001, format="%.3f")
    try:
        structure = load_structure(raw)
    except Exception as exc:
        st.error(f"Could not read the structure: {exc}")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Formula", structure.composition.reduced_formula)
    c2.metric("Sites", len(structure))
    c3.metric("Cell volume", f"{structure.volume:.2f} Å³")
    c4.metric("Density", f"{float(structure.density):.3f} g/cm³")
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(plot_structure(structure), use_container_width=True)
        st.caption("Site markers depict reported occupancies and positions; they are not to atomic-radius scale.")
    with right:
        st.subheader("Unit cell")
        a, b, c = structure.lattice.abc
        alpha, beta, gamma = structure.lattice.angles
        st.dataframe(pd.DataFrame({"Parameter":["a","b","c","α","β","γ"],
                                  "Value":[f"{x:.4f} Å" for x in (a,b,c)]+[f"{x:.3f}°" for x in (alpha,beta,gamma)]}),
                     hide_index=True, use_container_width=True)
        st.subheader("Inferred symmetry")
        try:
            sg = get_space_group(structure, prec)
            st.metric("Space group", f"{sg['symbol']} ({sg['number']})")
            st.write(f"Crystal system: **{sg['crystal_system']}**")
            st.write(f"Point group: **{sg['point_group']}**")
        except Exception as exc:
            st.warning(f"Symmetry could not be determined: {exc}")
        if not structure.is_ordered:
            st.warning("Partial occupancies detected. Atomistic calculations require explicit ordered configurations.")
    st.subheader("Atomic sites")
    sites = pd.DataFrame([{"site": n+1, "species / occupancy": site.species_string,
                          "fractional_x": site.frac_coords[0], "fractional_y": site.frac_coords[1],
                          "fractional_z": site.frac_coords[2]}
                         for n,site in enumerate(structure)])
    st.dataframe(sites, hide_index=True, use_container_width=True)
    st.download_button("Download site table", sites.to_csv(index=False), "atomic_sites.csv", "text/csv")
    st.download_button("Download canonical CIF", structure.to(fmt="cif"), "structure.cif", "chemical/x-cif")
