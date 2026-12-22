import io
import json
import zipfile
from importlib.util import find_spec
from pathlib import Path
import streamlit as st
from utils.projects import records,retrieve,save

ROOT=Path(__file__).resolve().parents[1]/"runs"/"library"

def navigate(name):
    st.session_state.workspace=name

def current():
    result=st.session_state.get("binary_result")
    if result is not None and "project_tdb" in st.session_state:
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
            z.writestr("input.tdb",st.session_state.project_tdb)
            z.writestr("conditions.csv",result.conditions.to_csv(index=False))
            z.writestr("vertices.csv",result.vertices.to_csv(index=False))
            z.writestr("manifest.json",json.dumps(result.provenance,indent=2))
        yield "Equilibrium • "+"–".join(result.provenance["elements"]),buf.getvalue()
    saved=st.session_state.get("kinetics_result")
    if saved:
        yield "Kinetics • "+saved[0]+" • "+saved[1],saved[-1]

def render_projects():
    st.title("Research projects")
    st.caption("Choose a calculation or organise results from this session.")
    for col,(group,tools) in zip(st.columns(3),[
        ("Structure and energy",["Crystal structures","Atomistic phase stability","Finite-temperature thermodynamics"]),
        ("Phase equilibria",["Binary phase diagrams","Thermodynamic assessment","High-throughput research campaigns"]),
        ("Transformation kinetics",["Phase-field microstructure","Kinetics, TTT/CCT & UQ"]) ]):
        with col.container(border=True):
            st.subheader(group)
            for name in tools:
                st.button(name,on_click=navigate,args=(name,),use_container_width=True)
    st.subheader("Local project library")
    st.caption("Saved archives are shared by everyone using this server. Use a private installation for research data.")
    choices=dict(current())
    if choices:
        with st.form("save_run"):
            selection=st.selectbox("Latest available calculation",list(choices))
            project=st.text_input("Project name",max_chars=100)
            notes=st.text_area("Sample, assumptions and observations",max_chars=4000)
            if st.form_submit_button("Save calculation"):
                try:
                    digest=save(ROOT,project,selection,notes,choices[selection])
                    st.success("Saved and indexed under SHA-256 "+digest[:12])
                except ValueError as exc:
                    st.error(str(exc))
    else:
        st.info("Run a binary equilibrium or kinetics calculation, then return here to save the inputs and results.")
    rows=records(ROOT)
    if rows:
        project=st.selectbox("Browse saved projects",sorted({r[1] for r in rows}))
        items={r[0]:r for r in rows if r[1]==project}
        key=st.selectbox("Calculation",list(items),format_func=lambda k:f"#{k} · {items[k][2]} · {items[k][4]} UTC")
        st.text(items[key][3])
        st.caption("SHA-256 "+items[key][5])
        st.download_button("Download verified result bundle",retrieve(ROOT,key),f"alloyphase-{key}.zip","application/zip")
    with st.expander("Installed Python modules"):
        st.caption("Package discovery only. External executables and model checkpoints require separate checks.")
        st.table([{"Module":p,"Installed":find_spec(p) is not None} for p in
                  ["pycalphad","ase","mace","chgnet","phonopy","icet","calphy","espei"]])
