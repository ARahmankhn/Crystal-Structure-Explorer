"""v0.7 kinetics laboratory with reproducible input/output downloads."""
from pathlib import Path
import json
import io
import zipfile
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils.kinetics.database import KineticDatabase
from utils.kinetics.workflows import run,fitted_tdb

ROOT=Path(__file__).resolve().parents[1]/"data"/"benchmarks"
DEMO=ROOT/"kinetics_v07"
TASKS={"Multiphase Gibbs field":"field","Precipitation and coarsening":"precipitation",
       "TTT and CCT diagrams":"ttt-cct","MLIP interface mobility":"mobility",
       "Experimental coarsening validation":"validation","Native OpenPhase material bridge":"native-material"}
OBS={"ttt-cct":"jmak.csv","mobility":"mobility.csv","validation":"al_sc_experimental.csv"}


def show(task,m,t):
    st.caption(m.get("qualification",m.get("provenance",{}).get("qualification","")))
    if task=="field":
        h=t["history"];s=t["snapshots"];phases=m["phases"]
        a,b,c=st.columns(3);a.metric("Final mass error",f"{h.max_mass_error.max():.2e}");b.metric("Accepted steps",m["accepted_steps"]);c.metric("Final time (s)",f"{h.time_s.iloc[-1]:.3g}")
        st.plotly_chart(px.line(t["gibbs_J_mol"],x="x_B",y=phases,labels={"value":"Gibbs energy (J/mol)"}),use_container_width=True)
        st.plotly_chart(px.line(h,x="time_s",y=[f"mean_{p}" for p in phases],labels={"value":"Mean phase fraction"}),use_container_width=True)
        st.plotly_chart(px.line(s[s.step==s.step.max()],x="position_m",y=phases+["x_B"],labels={"value":"Local fraction"}),use_container_width=True)
    elif task=="precipitation":
        h=t["history"];u=m["coarsening_UQ"];a,b,c=st.columns(3)
        a.metric("Final mean radius (nm)",f"{h.mean_radius_m.iloc[-1]*1e9:.3g}")
        b.metric("Final volume fraction",f"{h.volume_fraction.iloc[-1]:.4f}")
        c.metric("Coarsening K (m³/s)",f"{u['nominal_K_m3_s']:.3e}")
        st.plotly_chart(px.line(h.assign(mean_radius_nm=h.mean_radius_m*1e9),x="time_s",y="mean_radius_nm"),use_container_width=True)
        st.plotly_chart(px.line(h,x="time_s",y="volume_fraction"),use_container_width=True)
        st.plotly_chart(px.line(h,x="time_s",y="number_density_m3"),use_container_width=True)
        st.write("Conditional 95% interval for K:",f"{u['q025']:.3e} – {u['q975']:.3e} m³/s")
    elif task=="ttt-cct":
        fig=go.Figure()
        for f,g in t["ttt"].groupby("fraction"):
            fig.add_scatter(x=g.time_q025_s,y=g.T_K,mode="lines",line={"width":0},showlegend=False)
            fig.add_scatter(x=g.time_q975_s,y=g.T_K,mode="lines",line={"width":0},fill="tonextx",opacity=.2,showlegend=False)
            fig.add_scatter(x=g.time_s,y=g.T_K,name=f"{f:.0%} transformed",mode="lines")
        fig.update_layout(title="TTT with conditional 95% intervals",xaxis_type="log",xaxis_title="Time (s)",yaxis_title="T (K)")
        st.plotly_chart(fig,use_container_width=True)
        c=t["cct"];fig=px.line(c.dropna(subset=["time_s"]),x="time_s",y="T_K",color="fraction",markers=True,log_x=True,title="CCT threshold crossings (censored results omitted)")
        for rate,g in t["cooling_curves"].groupby("cooling_rate_K_s"):
            g=g[g.time_s>0];fig.add_scatter(x=g.time_s,y=g.T_K,name=f"{rate:g} K/s",line={"dash":"dot"})
        st.plotly_chart(fig,use_container_width=True)
        st.plotly_chart(px.line(t["cooling_curves"],x="time_s",y="fraction",color="cooling_rate_K_s",title="Relative transformed fraction along cooling paths"),use_container_width=True)
    elif task=="mobility":
        d=t["mobility"];st.plotly_chart(px.scatter(d.assign(error_plus=d.q975-d.M_m4_J_s,error_minus=d.M_m4_J_s-d.q025),x="T_K",y="M_m4_J_s",error_y="error_plus",error_y_minus="error_minus",log_y=True),use_container_width=True)
        st.warning("Interface tracking and independent trajectories must be independently verified. The demo is synthetic, not a measured MLIP interface mobility.")
    elif task=="validation":
        d=t["validation"];a,b=st.columns(2);a.metric("Holdout relative RMSE",f"{m['relative_rmse']:.1%}");b.metric("Holdout points inside interval",f"{m['predictive_coverage']:.0%} ({m['validation_rows']} points)")
        fig=px.scatter(t["observations"],x="T_K",y="K_m3_s",color="role",error_y="sigma_K_m3_s",log_y=True)
        fig.add_scatter(x=d.T_K,y=d.predicted_K_m3_s,error_y={"type":"data","symmetric":False,"array":d.predictive_q975-d.predicted_K_m3_s,"arrayminus":d.predicted_K_m3_s-d.predictive_q025},mode="markers",name="Held-out prediction, 95% PI")
        st.plotly_chart(fig,use_container_width=True)
    for name,df in t.items():
        with st.expander(name.replace("_"," ").title()):
            st.dataframe(df,use_container_width=True)
            st.download_button("Download "+name,df.to_csv(index=False),name+".csv",key="kinetics_download_"+name)
    with st.expander("Model parameters, provenance and limitations"):st.json(m)


def render_kinetics():
    st.title("Kinetics, TTT/CCT & uncertainty")
    st.caption("CALPHAD driving forces · kinetic assessments · transformation pathways")
    st.info("Kinetics cannot be inferred from equilibrium alone. The synthetic examples verify numerical workflows, not material-specific predictive accuracy.")
    task=TASKS[st.selectbox("Kinetics workflow",list(TASKS))]
    sources=["Bundled benchmark","Upload research inputs"] if task!="native-material" else ["Upload research inputs"]
    if task in ("field","precipitation","ttt-cct"):
        if st.session_state.get("assessment"):sources.append("Active thermodynamic assessment")
        if st.session_state.get("campaign_prediction"):sources.append("Active campaign prediction")
    source=st.radio("Input source",sources,horizontal=True,key="kinetics_source_"+task)
    demo=source=="Bundled benchmark";raw=None;db=None;obs=None;fit=None;ready=True
    if demo:
        cfg=(DEMO/(task+".json")).read_text()
        if task=="validation":st.success("Published Al–Sc coarsening rates: Marquis & Seidman (2001), Table 3; 400 °C withheld. This validates only an empirical rate interpolation.")
        else:st.warning("Synthetic illustrative data — not an assessed alloy or measured interface kinetics.")
        if task in ("field","precipitation","ttt-cct"):
            raw=(ROOT/"openphase_v06"/("synthetic_eutectic.tdb" if task=="field" else "synthetic_precipitation.tdb")).read_bytes()
        if task in ("field","precipitation"):db=KineticDatabase.read((DEMO/"kinetics.csv").read_bytes())
        if task in OBS:obs=pd.read_csv(DEMO/OBS[task])
    else:
        cfg=(DEMO/(task+".json")).read_text() if task!="native-material" else json.dumps({"mode":"precipitation","handoff":{},"temperature_K":773,"bulk_x_B":.51,"phase_x_B":[],"other":{}},indent=2)
        if task in ("field","precipitation","ttt-cct"):
            if source=="Active thermodynamic assessment":fit=st.session_state.assessment[0]
            elif source=="Active campaign prediction":fit=st.session_state.campaign_prediction[1]
            else:
                up=st.file_uploader("Thermodynamic TDB",type=["tdb"],key="kinetics_tdb");ready &= up is not None
                if up:raw=up.getvalue()
        if task in ("field","precipitation","native-material"):
            up=st.file_uploader("Kinetic database CSV (SI)",type=["csv"],key="kinetics_coeff");ready &= up is not None
            if up:
                try:db=KineticDatabase.read(up.getvalue())
                except ValueError as error:st.error(str(error));ready=False
        if task in OBS:
            up=st.file_uploader("Measurements or classified trajectory CSV",type=["csv"],key="kinetics_obs");ready &= up is not None
            if up:
                try:obs=pd.read_csv(up)
                except ValueError as error:st.error(str(error));ready=False
    config=st.text_area("Workflow configuration (JSON; SI units)",cfg,height=245,key="kinetics_config_"+task+source)
    if task=="mobility":st.caption("For actual MACE/CHGNet trajectory acquisition, use kinetics_cli.py mlip-md; upload unwrapped interface traces from a calibrated classifier. The fitter never invents measured mobility.")
    if task=="native-material":st.caption("Supply the v0.6 handoff JSON as handoff and all remaining material parameters as other. Exports frozen local coefficients for native staging.")
    if st.button("Run kinetics workflow",disabled=not ready):
        st.session_state.pop("kinetics_result",None)
        try:
            c=json.loads(config)
            if fit is not None:raw=fitted_tdb(fit,c,obs)
            with st.spinner("Calculating…"):
                m,t=run(task,c,raw,db,obs)
            archive=io.BytesIO()
            with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
                z.writestr("manifest.json",json.dumps(m,indent=2,allow_nan=False));z.writestr("config.json",config)
                if raw:z.writestr("input.tdb",raw)
                if db is not None:z.writestr("kinetic_input.csv",db.table.to_csv(index=False))
                if obs is not None:z.writestr("observations_input.csv",obs.to_csv(index=False))
                for k,d in t.items():z.writestr(k+".csv",d.to_csv(index=False))
            st.session_state.kinetics_result=(task,source,m,t,archive.getvalue())
        except Exception as error:st.error(str(error))
    saved=st.session_state.get("kinetics_result")
    if saved and saved[:2]==(task,source):
        _,_,m,t,archive=saved
        st.caption("Last completed calculation (rerun after changing inputs).")
        show(task,m,t)
        st.download_button("Download complete reproducibility bundle",archive,"alloyphase_kinetics.zip",mime="application/zip")
