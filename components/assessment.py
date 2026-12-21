"""CALPHAD model assessment, experimental validation and uncertainty workspace."""
from pathlib import Path
from uuid import uuid4
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from components.phase_diagram import phase_figure
from utils.assessment.fitting import fit_gibbs, save_fit,tdb_text
from utils.assessment.examples import synthetic_gibbs,real_observations
from utils.assessment.validation import coefficient_draws,validate_experiment,boundary_bands
from utils.equilibrium import calculate_binary

ROOT=Path(__file__).resolve().parents[1]/"runs"/"assessment"

def download(path,label=None,key=None):
    st.download_button(label or f"Download {path.name}",path.read_bytes(),path.name,key=key or str(path))

def observations_panel(fit,demo):
    upload=st.file_uploader("Experimental observations CSV",type=["csv"])
    st.caption("Required columns: element_A, element_B, kind, phase_1, phase_2, x_B_phase_1, x_B_phase_2, temperature_K, pressure_bar, source, role. Use calibration or validation; for solidus/liquidus use the bulk x in both fields.")
    if upload: return pd.read_csv(upload)
    if demo:
        df=real_observations(fit.pressure_bar)
        if fit.pressure_bar==1e-9 and st.checkbox("Reserve the 34.84 wt.% Ni measurements for calibration",value=True):
            df.loc[df.nominal_wt_percent_Ni==34.84,"role"]="calibration"
        st.caption("Published measurements, not synthetic observations. See data/experimental/README.md for source and limitations.")
        st.dataframe(df,use_container_width=True)
        st.download_button("Download observation CSV",df.to_csv(index=False),"observations.csv")
        return df
    return None

def render_assessment():
    st.title("Thermodynamic assessment")
    st.caption("Gibbs-energy fitting · TDB export · ESPEI calibration · experimental validation · uncertainty")
    action=st.radio("Assessment workflow",["Fit and export TDB","ESPEI calibration","Experimental validation","Uncertainty phase bands"],horizontal=True)
    try:
        if action=="Fit and export TDB":
            source=st.radio("Training free energies",["Synthetic Cu–Ni (atmospheric)","Synthetic Cu–Ni (vacuum)","My compatible Gibbs CSV / calculations"])
            demo=source.startswith("Synthetic")
            if demo:
                df=synthetic_gibbs(1e-9 if "vacuum" in source else 1.01325)
                st.warning("Original numerical fixture, not DFT/MLIP-derived or an assessed Cu–Ni database.")
            else:
                files=st.file_uploader("Gibbs-energy CSVs",type=["csv"],accept_multiple_files=True)
                hist=st.session_state.get("thermal_history",{})
                keys=[k for k,r in hist.items() if set(r[0].kind)=={"gibbs"}]
                selected=st.multiselect("Completed Gibbs calculations",keys,format_func=lambda k:f"{k[:8]} · {hist[k][0].phase.iloc[0]} · {hist[k][0].method.iloc[0]}")
                tables=[pd.read_csv(f) for f in files]+[hist[k][0] for k in selected]
                df=pd.concat(tables,ignore_index=True) if tables else None
                st.download_button("Download sample schema",synthetic_gibbs().head(10).to_csv(index=False),"gibbs_schema.csv")
            order=st.selectbox("Redlich–Kister interaction order",[0,1,2,3],index=1)
            ack=demo or st.checkbox("I verified complete Gibbs energies, a common energy reference and pressure, all relevant phases, and no double-counting of entropy.")
            if st.button("Fit Gibbs-energy model",disabled=df is None or not ack):
                fit=fit_gibbs(df,order); path=save_fit(fit,ROOT/uuid4().hex)
                st.session_state.assessment=(fit,path,demo)
                for k in ("assessment_equilibrium","assessment_espei","assessment_validation","assessment_bands"):
                    st.session_state.pop(k,None)
        stored=st.session_state.get("assessment")
        if stored is None:
            st.info("Fit a compatible Gibbs dataset first."); return
        fit,path,demo=stored
        lo,hi=fit.temperature_range_K
        st.caption(f"Active model: {'–'.join(fit.elements)} · {fit.pressure_bar:g} bar · {lo:g}–{hi:g} K · {path.name[:8]}")
        if demo: st.warning("Active model uses synthetic training data, not an assessed alloy model.")
        if action=="Fit and export TDB":
            st.dataframe(fit.diagnostics,use_container_width=True)
            st.caption("Fitted parameters (eV/atom; linear temperature coefficient uses T / scale_K)")
            st.dataframe(pd.DataFrame({"symbol":[f"VV{i:04d}" for i in range(len(fit.coefficients))],"coefficient":fit.coefficients,"std":np.sqrt(np.maximum(np.diag(fit.covariance),0))}))
            for name in ("fitted.tdb","symbolic.tdb","model.json","fit_residuals.csv","fit_diagnostics.csv"): download(path/name)
            if st.button("Calculate fitted phase diagram"):
                with st.spinner("Solving CALPHAD equilibria…"):
                    st.session_state.assessment_equilibrium=calculate_binary(tdb_text(fit).encode(),*fit.elements,[p["name"] for p in fit.phases],np.linspace(lo,hi,31),np.linspace(0,1,31),max(fit.pressure_bar*1e5,1e-6))
            if "assessment_equilibrium" in st.session_state:
                result=st.session_state.assessment_equilibrium
                st.plotly_chart(phase_figure(result),use_container_width=True)
                st.download_button("Download fitted equilibrium mesh",result.conditions.to_csv(index=False),"equilibrium.csv")
        elif action=="ESPEI calibration":
            from utils.assessment.espei_bridge import stage_espei,execute_espei
            data=observations_panel(fit,demo)
            names=[f"VV{i:04d}" for i,c in enumerate(fit.coefficients) if abs(c)>1e-12]
            default=[f"VV{p['start']+4+2*k:04d}" for p in fit.phases[-1:] if p["type"]=="solution" for k in range(p["order"]+1)]
            selected=st.multiselect("Coefficient symbols to refine",names,default=[s for s in default if s in names][:2] or names[:2])
            c,d,e=st.columns(3)
            iterations=c.number_input("MCMC iterations",2,100000,200)
            chains=d.selectbox("Walkers per parameter",[2,4,6,8])
            prior=e.number_input("Prior standard deviation (eV/atom)",.00001,1.,.01,format="%.5f")
            execute=st.checkbox("Execute native ESPEI locally",value=False)
            if st.button("Prepare ESPEI assessment",disabled=data is None or len(selected)<2):
                with st.spinner("Preparing / running ESPEI…"):
                    folder=stage_espei(fit,data,ROOT/"espei",iterations,selected,chains,prior)
                    if execute: execute_espei(folder)
                    st.session_state.assessment_espei=folder
            folder=st.session_state.get("assessment_espei")
            if folder:
                meta=json.loads((folder/"provenance.json").read_text())
                st.json(meta)
                for file in ("run.yaml","phase_models.json","initial.tdb","calibration.csv","excluded_validation.csv","optimized.tdb","trace.npy","lnprob.npy","launcher.log"):
                    if (folder/file).is_file(): download(folder/file)
                import io,zipfile
                buf=io.BytesIO()
                with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
                    for p in folder.rglob("*"):
                        if p.is_file(): z.write(p,p.relative_to(folder))
                st.download_button("Download ESPEI job archive",buf.getvalue(),"espei_job.zip")
                st.warning("Finite chains do not establish convergence. ESPEI likelihood uses its default experimental error model.")
        else:
            folder=st.session_state.get("assessment_espei")
            can_posterior=folder is not None and (folder/"trace.npy").is_file()
            method=st.radio("Parameter distribution",["Regression covariance"]+(["ESPEI posterior"] if can_posterior else []))
            n=st.slider("Parameter draws",10,100,20,10)
            seed=st.number_input("Random seed",0,999999,42)
            burn=st.slider("Discard initial ESPEI fraction",0.,.8,.5,.1) if method=="ESPEI posterior" else .5
            def model_draws():
                if method=="ESPEI posterior":
                    from utils.assessment.espei_bridge import posterior_model
                    return posterior_model(fit,folder,n,burn,seed)
                return fit,coefficient_draws(fit,n,seed),{"method":"Gaussian regression covariance"}
            st.info("95% intervals are conditional on fitted parameters, model form and resolved phase equilibria, not total predictive uncertainty.")
            if action=="Experimental validation":
                data=observations_panel(fit,demo)
                if st.button("Validate independent observations",disabled=data is None):
                    f,draws,meta=model_draws()
                    if method=="ESPEI posterior":
                        from utils.assessment.validation import exclude_calibration_overlap
                        exclude_calibration_overlap(data,pd.read_csv(folder/"calibration.csv"))
                    with st.spinner("Solving observed equilibria and propagating uncertainty…"):
                        result,summary=validate_experiment(f,data,draws)
                    st.session_state.assessment_validation=(result,summary,meta,method)
                if "assessment_validation" in st.session_state:
                    result,summary,meta,method_used=st.session_state.assessment_validation
                    st.caption(f"Last calculation: {method_used}"); st.dataframe(summary); st.dataframe(result)
                    fig=go.Figure()
                    for kind,g in result[result.quantity=="temperature_K"].groupby("kind"):
                        fig.add_trace(go.Scatter(x=g.x_B_phase_1*100,y=g.observed,mode="markers",name=f"{kind}: experiment"))
                        fig.add_trace(go.Scatter(x=g.x_B_phase_1*100,y=g.predicted,mode="markers",name=f"{kind}: model",marker_symbol="x"))
                    fig.update_layout(xaxis_title=f"{fit.elements[1]} (at.%)",yaxis_title="Temperature (K)")
                    if fig.data: st.plotly_chart(fig,use_container_width=True)
                    st.download_button("Download experimental residuals",result.to_csv(index=False),"experimental_validation.csv")
                    st.download_button("Download validation summary",summary.to_csv(index=False),"validation_summary.csv")
                    with st.expander("Sampling diagnostics"): st.json(meta)
            else:
                phases=[p["name"] for p in fit.phases]
                if len(phases)<2: st.info("At least two phases required."); return
                p=st.selectbox("Phase 1",phases); q=st.selectbox("Phase 2",[s for s in phases if s!=p])
                nt=st.slider("Temperature samples",11,51,21,10)
                if st.button("Calculate uncertainty bands"):
                    f,draws,meta=model_draws()
                    with st.spinner("Propagating parameter draws through sampled phase equilibria…"):
                        bands=boundary_bands(f,p,q,np.linspace(lo,hi,nt),draws)
                    st.session_state.assessment_bands=(bands,meta,method,tdb_text(f))
                if "assessment_bands" in st.session_state:
                    bands,meta,used,raw=st.session_state.assessment_bands
                    st.caption(f"Last calculation: {used}; composition grid spacing 0.25 at.%.")
                    fig=go.Figure()
                    for (phase,g),color in zip(bands.groupby("phase"),["#196c88","#b77926"]):
                        t=g.temperature_K
                        fig.add_trace(go.Scatter(x=g.lower_95*100,y=t,mode="lines",line={"width":0},showlegend=False,connectgaps=False))
                        fig.add_trace(go.Scatter(x=g.upper_95*100,y=t,mode="lines",fill="tonextx",line={"width":0,"color":color},name=f"{phase} conditional 95%",connectgaps=False))
                        fig.add_trace(go.Scatter(x=g.nominal_x_B*100,y=t,mode="lines+markers",line={"color":color},name=f"{phase} nominal"))
                    fig.update_layout(xaxis_title=f"{fit.elements[1]} (at.%)",yaxis_title="Temperature (K)",xaxis_range=[0,100])
                    st.plotly_chart(fig,use_container_width=True); st.dataframe(bands)
                    st.download_button("Download uncertainty bands",bands.to_csv(index=False),"boundary_bands.csv")
                    st.download_button("Download nominal / posterior MAP TDB",raw,"assessment_nominal.tdb")
                    with st.expander("Sampling diagnostics"): st.json(meta)
    except Exception as exc:
        st.error(f"Assessment not completed: {type(exc).__name__}: {exc}")
