"""Phase-field preparation UI; native execution is a CLI/operator responsibility."""
import io
import json
from pathlib import Path
import tempfile
from uuid import uuid4
import zipfile
import plotly.graph_objects as go
import streamlit as st
from utils.phasefield.handoff import from_fit,linearize
from utils.phasefield.openphase import stage,UPSTREAM,REVISION,TEMPLATE_PATH,MATERIAL_KEYS
from utils.equilibrium import read_database,database_elements,available_phases

ROOT=Path(__file__).resolve().parents[1]/"runs"/"openphase"


def render_microstructure():
    st.title("Phase-field microstructure")
    st.caption("Thermodynamic handoff · [OpenPhase academic edition]("+UPSTREAM+")")
    st.info("CALPHAD determines thermodynamic equilibrium. OpenPhase evolves spatial phase fields under specified kinetics, initial and boundary conditions. This pilot is not a validated microstructure predictor.")
    v6,hand,job=st.tabs(["v0.6 transformations","v0.5.1 local equilibrium handoff","v0.5.1 native job"])
    with v6:
        from components.microstructure_v6 import render_v6
        render_v6()
    with hand:
        try:
            stored=st.session_state.get("assessment")
            campaign=st.session_state.get("campaign_prediction")
            options=["Synthetic Cu–Ni fixture","Upload trusted TDB"]
            if stored: options.append("Active thermodynamic assessment")
            if campaign: options.append("Active campaign prediction")
            source=st.selectbox("Thermodynamic model",options)
            fit=None;raw=None
            if source=="Synthetic Cu–Ni fixture":
                from utils.assessment.fitting import load_fit
                fit=load_fit(Path(__file__).resolve().parents[1]/"data/benchmarks/cuni_v04/synthetic_atmospheric/fit/model.json")
                st.warning("Synthetic numerical fixture, not assessed Cu–Ni data.")
            elif source=="Active thermodynamic assessment":
                fit=stored[0]
                if stored[2]: st.warning("The active assessment uses synthetic training data.")
            elif source=="Active campaign prediction":
                fit=campaign[1]
                st.warning("Campaign fit is conditional on its candidate phases and converged input data.")
            else:
                up=st.file_uploader("TDB",type=["tdb"])
                if up:
                    raw=up.getvalue();db=read_database(raw)
                    choices=database_elements(db)
                    a=st.selectbox("Element A",choices)
                    b=st.selectbox("Element B",[e for e in choices if e!=a])
                    phases=available_phases(db,a,b)
            if fit is not None:
                a,b=fit.elements
                phases=[p["name"] for p in fit.phases if p["type"]=="solution"]
                lo,hi=fit.temperature_range_K
                st.caption(f"{a}–{b} · {fit.pressure_bar:g} bar · model domain {lo:g}–{hi:g} K")
            if fit is not None or raw is not None:
                if len(phases)<2: raise ValueError("At least two compatible phases are needed.")
                l=st.selectbox("Liquid phase",phases,index=phases.index("LIQUID") if "LIQUID" in phases else 0)
                s=st.selectbox("Solid solution",[p for p in phases if p!=l])
                d,e,f=st.columns(3)
                bulk=d.number_input(f"Bulk atomic fraction {b}",0.0001,.9999,.39,format="%.4f")
                default_min=1540. if source=="Synthetic Cu–Ni fixture" else 1000.
                default_max=1560. if source=="Synthetic Cu–Ni fixture" else 1020.
                t_min=e.number_input("Window min (K)",min_value=1.,value=default_min)
                t_max=f.number_input("Window max (K)",min_value=1.,value=default_max)
                pressure=st.number_input("Pressure (Pa)",min_value=1e-6,value=101325.) if raw is not None else None
                tolerance=st.number_input("Max absolute composition fit error",.00001,.01,.002,format="%.5f")
                st.caption("The selected bulk composition must be in the same stable liquid + solid field throughout the window. All eligible TDB phases are included in Gibbs minimisation.")
                ack=st.checkbox("I verified the phase identities, model applicability, temperature range and pressure.")
                if st.button("Calculate local linear handoff",disabled=not ack):
                    with st.spinner("Solving equilibrium tie-lines…"):
                        st.session_state.pop("openphase_handoff",None)
                        if fit is not None:
                            meta,table=from_fit(fit,l,s,bulk,t_min,t_max,max_error=tolerance)
                        else:
                            meta,table=linearize(raw,a,b,l,s,bulk,t_min,t_max,pressure_pa=pressure,max_error=tolerance)
                        meta["source_description"]=source
                        st.session_state.openphase_handoff=(meta,table)
            saved=st.session_state.get("openphase_handoff")
            if saved:
                meta,table=saved
                st.caption("Last computed handoff: "+"–".join(meta["elements"])+" · "+meta["source_description"])
                fig=go.Figure()
                for name,color in (("liquid","#d97706"),("solid","#2563eb")):
                    fig.add_scatter(x=table[f"x_B_{name}"],y=table.temperature_K,name=name+" equilibrium",mode="markers",marker_color=color)
                    fig.add_scatter(x=table[f"x_B_{name}_linear"],y=table.temperature_K,name=name+" local fit",mode="lines",line={"color":color})
                fig.update_layout(xaxis_title=f"Atomic fraction {meta['elements'][1]}",yaxis_title="Temperature (K)")
                st.plotly_chart(fig,use_container_width=True)
                st.dataframe(table)
                st.json(meta["openphase"])
                st.warning("Intersection can lie outside the physical composition range; it is a mathematical anchor, not a predicted melting point. Local approximation only, no kinetic or propagated uncertainty claim.")
                st.download_button("Download handoff JSON",json.dumps(meta,indent=2),"handoff.json")
                st.download_button("Download equilibrium tie-lines",table.to_csv(index=False),"tie_lines.csv")
        except Exception as exc: st.error(str(exc))
    with job:
        st.write("Stage the exact verified upstream input template; no code is executed in this web workspace.")
        st.markdown(f"[Pinned template]({UPSTREAM}/blob/{REVISION}/{TEMPLATE_PATH}) · [Installation and pilot workflow](https://github.com/ARahmankhn/Crystal-Structure-Explorer/blob/feature/alloyphase-foundation-v0.1/docs/openphase-workflow.md)")
        up=st.file_uploader("Pinned ProjectInput.opi",type=["opi"],key="openphase_template")
        mode=st.radio("Scenario",["Upstream Al–Cu benchmark","Experimental local binary adaptation"])
        c,d,e=st.columns(3)
        steps=c.number_input("Steps",1,1000000,20);interval=d.number_input("Output interval",1,1000000,10)
        threads=e.number_input("OpenMP threads",1,64,1)
        dt=st.number_input("Time step (s)",1e-9,5e-5,5e-5,format="%.2e")
        adaptation=mode.startswith("Experimental")
        material=None;meta=None;initial=None;rate=0.;ack=False
        if adaptation:
            previous=st.session_state.get("openphase_handoff")
            if previous:
                meta=previous[0]
                st.caption("Last handoff: "+"–".join(meta["elements"])+" · "+meta["source_description"])
                initial=st.number_input("Initial temperature (K)",min_value=1.,value=meta["T_ref_K"])
                rate=st.number_input("Uniform cooling rate (K/s)",max_value=0.,value=0.)
                st.write("Supply explicit material parameters in JSON (no default physical coefficients).")
                st.download_button("Download parameter schema (replace nulls)",json.dumps(dict.fromkeys(sorted(MATERIAL_KEYS)),indent=2),"material_schema.json")
                m=st.file_uploader("Material parameters JSON",type=["json"])
                if m:
                    try: material=json.loads(m.getvalue())
                    except ValueError: st.error("Invalid material JSON.")
                ack=st.checkbox("I acknowledge the unvalidated two-phase adaptation, inherited fixed geometry, moving frame and boundary conditions.")
            else: st.info("Calculate a handoff first.")
        if st.button("Stage OpenPhase input",disabled=up is None or (adaptation and (meta is None or material is None or not ack))):
            try:
                with tempfile.TemporaryDirectory() as temp:
                    p=Path(temp)/"ProjectInput.opi";p.write_bytes(up.getvalue())
                    root=stage(p,ROOT/uuid4().hex,steps=steps,output_every=interval,threads=threads,dt=dt,
                               handoff=meta,material=material,initial_K=initial,cooling_K_s=rate,confirm_adaptation=ack)
                st.session_state.openphase_job=root
            except Exception as exc: st.error(str(exc))
        root=st.session_state.get("openphase_job")
        if root:
            job_meta=json.loads((root/"job.json").read_text())
            st.json(job_meta)
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
                for p in root.iterdir():
                    if p.is_file():z.write(p,p.name)
            st.download_button("Download staged job archive",buf.getvalue(),"openphase_job.zip")
            st.code("python phasefield_cli.py run /path/to/extracted/job\npython phasefield_cli.py collect /path/to/extracted/job",language="bash")
