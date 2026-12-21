"""v0.6 transformation workspace: separate thermodynamics, material evidence and native jobs."""
import io
import json
from pathlib import Path
import tempfile
from uuid import uuid4
import zipfile
import streamlit as st
from microstructure_cli import prepare_thermo
from utils.phasefield.transformations import SCENARIOS,material_schema,stage_scenario
from utils.phasefield import openphase as op
from utils.phasefield.mlip import interface_excess,cubic_elastic
from utils.atomistics.calculators import ModelSpec,MACE_MODELS,CHGNET_MODELS

ROOT=Path(__file__).resolve().parents[1]/"runs"/"phasefield_v06"
DATA=Path(__file__).resolve().parents[1]/"data"/"benchmarks"/"openphase_v06"
LABELS={"grain-growth":"Normal grain growth","solidification":"Binary solidification","eutectic":"Eutectic solidification","precipitation":"NiTi precipitation"}
CONFIGS={
 "grain-growth":{"elements":["Al","Cu"],"phase":"ALPHA","x":.005,"temperature":550},
 "solidification":{"liquid":"LIQUID","solid":"FCC_A1","bulk_x_B":.39,"t_min":1540,"t_max":1560},
 "eutectic":{"elements":["Al","Cu"],"liquid":"LIQUID","alpha":"ALPHA","beta":"BETA","probes":[.25,.5,.75],"t_min":550,"t_max":555,"invariant_bracket":[560,575]},
 "precipitation":{"elements":["Ti","Ni"],"matrix":"B2","precipitate":"NI4TI3","x":.51,"t_min":770,"t_max":775}
}


def _download_json(label,obj,name,key):
    st.download_button(label,json.dumps(obj,indent=2),name,key=key)


def _archive(root):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for p in root.iterdir():
            if p.is_file():z.write(p,p.name)
    return buf.getvalue()


def _upload_path(upload,folder,name):
    suffix=Path(upload.name).suffix.lower()
    if suffix not in (".cif",".xyz",".extxyz",".traj",".vasp"):raise ValueError("Unsupported structure file type.")
    p=Path(folder)/(name+suffix);p.write_bytes(upload.getvalue());return p


def render_v6():
    st.subheader("v0.6 · Transformation simulations")
    mode=st.selectbox("Transformation",list(SCENARIOS),format_func=lambda x:LABELS[x],key="v6_mode")
    cfg=SCENARIOS[mode]
    st.caption("Native driver: "+cfg["driver"]+" · pinned OpenPhase academic edition")
    st.warning("External native solver pilots. CALPHAD phase boundaries and static MLIP parameters are local approximations; kinetics and validation remain essential.")
    therm,ml,job,results=st.tabs(["1 · CALPHAD coupling","2 · MLIP material evidence","3 · Stage native job","4 · Native results"])
    with therm:
        options=["Synthetic demonstration","Upload trusted TDB"]
        if st.session_state.get("assessment"):options.append("Active assessment fit")
        if st.session_state.get("campaign_prediction"):options.append("Active campaign fit")
        source=st.selectbox("v0.6 thermodynamic source",options,key="v6_source")
        default=dict(CONFIGS[mode]);fit=None;raw=None
        if source=="Synthetic demonstration":
            st.warning("Illustrative numerical database, not assessed experimental alloy data.")
            if mode=="solidification":
                from utils.assessment.fitting import load_fit
                fit=load_fit(DATA.parent/"cuni_v04/synthetic_atmospheric/fit/model.json")
            else:raw=(DATA/("synthetic_precipitation.tdb" if mode=="precipitation" else "synthetic_eutectic.tdb")).read_bytes()
        elif source=="Upload trusted TDB":
            db=st.file_uploader("v0.6 database",type=["tdb"],key="v6_tdb")
            if db:raw=db.getvalue()
            if mode=="solidification":default["elements"]=["Cu","Ni"]
        else:
            fit=st.session_state.assessment[0] if source.startswith("Active assessment") else st.session_state.campaign_prediction[1]
            default.pop("elements",None)
            st.caption("Fit elements: "+"–".join(fit.elements)+f"; {fit.temperature_range_K} K")
        config=st.text_area("Thermodynamic request (JSON; composition = atomic fraction B, T in K)",json.dumps(default,indent=2),height=230,key=f"v6_cfg_{mode}_{source}")
        st.caption("Eutectic probes are liquid–alpha, alpha–beta, liquid–beta. NiTi requires Ti as A and Ni as B. A fitted model supplies its own pressure and elements.")
        ack=st.checkbox("I verified the selected phase identities, model validity and local temperature window.",key="v6_ack")
        if st.button("Calculate transformation handoff",disabled=not ack or (raw is None and fit is None),key="v6_calc"):
            try:
                with st.spinner("Checking equilibria and fitting local constitutive lines…"):
                    meta,table=prepare_thermo(mode,json.loads(config),raw=raw,fit=fit)
                    meta["source_description"]=source
                    st.session_state[f"v6_handoff_{mode}"]=(meta,table)
            except Exception as exc:st.error(str(exc))
        result=st.session_state.get(f"v6_handoff_{mode}")
        if result:
            m,t=result
            st.caption("Last calculated: "+"–".join(m["elements"])+" · "+m["source_description"])
            if "invariant" in m:st.metric("Computed candidate eutectic temperature",f"{m['invariant']['temperature_K']:.3f} K")
            st.dataframe(t,use_container_width=True)
            if "pair" in t.columns:
                import plotly.express as px
                data=t.melt(id_vars=["pair","temperature_K"],value_vars=["x_B_first","x_B_second"],var_name="branch",value_name="x_B")
                st.plotly_chart(px.line(data,x="x_B",y="temperature_K",color="pair",line_dash="branch",markers=True),use_container_width=True)
            elif "x_Ni_matrix" in t.columns:st.line_chart(t.set_index("temperature_K")[["x_Ni_matrix","x_Ni_precipitate"]])
            elif "x_B_liquid" in t.columns:st.line_chart(t.set_index("temperature_K")[["x_B_liquid","x_B_solid"]])
            _download_json("Download handoff",m,"handoff.json","v6_handoff_dl")
            st.download_button("Download source tie-lines",t.to_csv(index=False),"tie_lines.csv",key="v6_ties_dl")
    with ml:
        st.caption("Build parameter evidence using MACE or CHGNet on matched periodic structures. Static excess energy is not interfacial free energy at the thermal processing temperature.")
        kind=st.radio("Atomistic property",["Static interface excess energy","Cubic elastic stiffness"],key="v6_ml_kind")
        engine=st.selectbox("MLIP model engine",["MACE","CHGNet"],key="v6_ml_engine")
        model=st.selectbox("MLIP checkpoint",MACE_MODELS if engine=="MACE" else CHGNET_MODELS,key="v6_ml_model")
        device=st.selectbox("Execution device",["cpu","cuda"],key="v6_ml_device")
        types=["cif","xyz","extxyz","traj","vasp"]
        struct=st.file_uploader("Periodic structure",type=types,key="v6_ml_structure")
        phase=st.text_input("Phase label",value="B2" if mode=="precipitation" else "FCC_A1",key="v6_ml_phase")
        if kind.startswith("Static"):
            other=st.text_input("Second phase label",value=phase,key="v6_ml_other")
            refs=st.file_uploader("Matched bulk references (one or two, in phase order)",type=types,accept_multiple_files=True,key="v6_ml_refs")
            axis=st.selectbox("Interface normal cell axis",[0,1,2],index=2,key="v6_ml_axis")
            count=st.selectbox("Number of periodic interfaces",[1,2],index=1,key="v6_ml_count")
            relax=st.checkbox("Relax ions at fixed cell shape before evaluating",key="v6_ml_relax")
        else:refs=[]
        ack_ml=st.checkbox("I verified structure identity, reference cell/coherency and the calculation assumptions.",key="v6_ml_ack")
        if st.button("Calculate MLIP material evidence",disabled=not ack_ml or struct is None or (kind.startswith("Static") and not refs),key="v6_ml_calc"):
            try:
                ROOT.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory() as tmp,st.spinner("Evaluating requested MLIP structures…"):
                    p=_upload_path(struct,tmp,"structure")
                    spec=ModelSpec(engine,model,device)
                    if kind.startswith("Static"):
                        r=interface_excess(spec,p,[_upload_path(q,tmp,f"ref{i}") for i,q in enumerate(refs)],
                                           [phase,other],axis,count,ROOT/uuid4().hex,relax=relax)
                    else:r=cubic_elastic(spec,p,phase,ROOT/uuid4().hex)
                    st.session_state["v6_ml_report"]=r
            except Exception as exc:st.error(str(exc))
        if st.session_state.get("v6_ml_report"):
            r=st.session_state.v6_ml_report
            st.json(r)
            _download_json("Download MLIP evidence",r,"material_report.json","v6_ml_dl")
    with job:
        st.markdown(f"[Exact upstream template]({op.UPSTREAM}/blob/{op.REVISION}/{cfg['path']})")
        temp=st.file_uploader("Pinned native ProjectInput.opi",type=["opi"],key=f"v6_template_{mode}")
        coupled=st.checkbox("Use calculated thermodynamic handoff",key="v6_stage_coupled")
        m=None;mat=None;report=None;elastic=None
        if coupled:
            state=st.session_state.get(f"v6_handoff_{mode}")
            if state:m=state[0];st.caption("Handoff: "+"–".join(m["elements"])+" · "+m["source_description"])
            else:st.info("Calculate this transformation handoff first.")
            schema=material_schema(mode)
            _download_json("Download required kinetic material schema",schema,"material_schema.json","v6_mat_schema")
            txt=st.text_area("Material coefficients JSON (SI; fill every required value)",json.dumps(schema,indent=2),height=220,key=f"v6_mat_{mode}")
            try:mat=json.loads(txt)
            except ValueError:st.error("Invalid material JSON.")
            up=st.file_uploader("Optional MLIP static interface evidence",type=["json"],key="v6_static_evidence")
            if up:
                try:report=json.loads(up.getvalue())
                except ValueError:st.error("Invalid evidence JSON.")
            if mode=="precipitation":
                ep=st.file_uploader("Optional MLIP B2 cubic stiffness evidence",type=["json"],key="v6_elastic_evidence")
                if ep:
                    try:elastic=json.loads(ep.getvalue())
                    except ValueError:st.error("Invalid stiffness JSON.")
        cols=st.columns(3);steps=cols[0].number_input("v0.6 native steps",1,100000,10);every=cols[1].number_input("v0.6 output interval",1,100000,5);threads=cols[2].number_input("OpenMP threads",1,64,1,key="v6_threads")
        grid=None
        if mode in ("grain-growth","precipitation"):
            if st.checkbox("Use smaller cubic grid for pilot",value=True,key=f"v6_grid_switch_{mode}"):
                grid=st.number_input("Cubic grid points per axis",32,101 if mode=="grain-growth" else 64,32,key=f"v6_grid_{mode}")
        if mode=="precipitation":st.warning("Native precipitation driver overrides dt using its diffusion bound; collector uses the reported time step.")
        ack=st.checkbox("I confirm the experimental model, static parameter applicability, native geometry and independent kinetic inputs.",key="v6_stage_ack")
        if st.button("Stage transformation job",disabled=temp is None or (coupled and (not m or not mat or not ack)),key="v6_stage"):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    p=Path(tmp)/"ProjectInput.opi";p.write_bytes(temp.getvalue())
                    root=stage_scenario(mode,p,ROOT/uuid4().hex,steps=steps,output_every=every,threads=threads,
                                        handoff=m,material=mat,mlip_report=report,elastic_report=elastic,confirm=ack,grid=grid)
                st.session_state[f"v6_job_{mode}"]=root
            except Exception as exc:st.error(str(exc))
        root=st.session_state.get(f"v6_job_{mode}")
        if root:
            st.json(json.loads((root/"job.json").read_text()))
            st.download_button("Download native job archive",_archive(root),"openphase_job.zip",key="v6_job_dl")
            st.code("python microstructure_cli.py run /path/to/extracted/job\npython microstructure_cli.py collect /path/to/extracted/job",language="bash")

    with results:
        import pandas as pd
        import numpy as np
        import plotly.graph_objects as go
        from utils.phasefield.snapshot import read_slice
        st.caption("Inspect computed phase fields. The bundled results are short, real native solver smoke pilots using illustrative parameters, not validated predictions.")
        sample=DATA/"native"/mode
        choice=st.radio("Native output source",["Bundled native smoke test","My collected native results"],key="v6_results_source")
        table=None;slice_data=None
        if choice.startswith("Bundled"):
            table=pd.read_csv(sample/"transformation_metrics.csv")
            slice_data=json.loads((sample/"snapshot_slice.json").read_text())
            meta=json.loads((sample/"job.json").read_text())
            st.caption("Phase indices: "+", ".join(f"{i}: {p}" for i,p in meta["phase_index"].items()))
        else:
            metrics=st.file_uploader("Collected transformation_metrics.csv",type=["csv"],key="v6_native_metrics")
            vts=st.file_uploader("Serial native PhaseField VTS snapshot",type=["vts"],key="v6_native_vts")
            field=st.selectbox("Scalar field",["PhaseFields"]+[f"PhaseFraction_{i}" for i in range(len(cfg["labels"]))],key="v6_native_scalar")
            try:
                if metrics:table=pd.read_csv(metrics)
                if vts:
                    with tempfile.TemporaryDirectory() as tmp:
                        p=Path(tmp)/"native.vts";p.write_bytes(vts.getvalue());slice_data=read_slice(p,field)
            except Exception as exc:st.error(str(exc))
        if table is not None:
            cols=[f"mean_phase_{i}" for i in range(len(cfg["labels"]))]
            if set(["step",*cols])<=set(table.columns):
                vals=table[cols].apply(pd.to_numeric,errors="coerce").to_numpy()
                if np.isfinite(vals).all() and np.all((vals>=-1e-5)&(vals<=1+1e-5)) and np.allclose(vals.sum(axis=1),1,atol=2e-5):
                    st.line_chart(table.set_index("step")[cols])
                    if "dominant_grain_count" in table:st.line_chart(table.set_index("step")[["dominant_grain_count"]])
                    st.dataframe(table,use_container_width=True)
                else:st.error("Nonphysical or unresolved mean phase fields.")
            else:st.error("Missing phase-field metrics for this scenario.")
        if slice_data:
            p=slice_data
            values=np.asarray(p["values"])
            custom=p["field"]=="PhaseFields"
            # Categorical grain IDs, mapped only for display; physical phase fractions retain [0,1].
            colors="Turbo" if custom else "Viridis"
            fig=go.Figure(go.Heatmap(z=values,colorscale=colors,zmin=None if custom else 0,zmax=None if custom else 1,
                colorbar={"title":"Grain ID" if custom else "Phase fraction"}))
            fig.update_layout(title=f"{p['field']} · {p['axis']} slice {p['index']} · sampling stride {p['stride']}",
                              xaxis_title=p["horizontal_axis"]+" sampled grid index",yaxis_title=p["vertical_axis"]+" sampled grid index")
            fig.update_yaxes(scaleanchor="x",scaleratio=1)
            st.plotly_chart(fig,use_container_width=True,key="v6_slice")
            st.caption("Actual scalar data, not interpolated microstructure; for dimensional/3D visualisation use the original VTS in ParaView.")
