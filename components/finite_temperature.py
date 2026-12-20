"""Finite-temperature research workspace; operate on explicit inputs and references."""
from pathlib import Path
from importlib.util import find_spec
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ase.io import read
from utils.atomistics.calculators import ModelSpec,MACE_MODELS,CHGNET_MODELS,QE_FUNCTIONALS
from utils.atomistics.structures import METALS,from_cif
from utils.thermodynamics.common import KB,row
from utils.thermodynamics.envelope import phase_map,validate_samples,temperature_range

ROOT=Path(__file__).resolve().parents[1]/"runs"/"thermodynamics"

def example_samples():
    """Original illustrative model, not evaluated Cu–Ni thermodynamics."""
    records=[]
    for t in np.arange(600,1801,100):
        for x in np.linspace(0,1,41):
            s=0 if x in (0,1) else KB*(x*np.log(x)+(1-x)*np.log(1-x))
            for p,f in [("SOLID",t*s+.045*x*(1-x)),
                        ("LIQUID",t*s+.01*x*(1-x)+.00012*(1200+400*x-t))]:
                records.append(row("Cu","Ni",p,x,t,f,"gibbs",0,"illustration-v1","synthetic_demo"))
    return pd.DataFrame(records)

def elements():
    c,d=st.columns(2)
    a=c.selectbox("Element A",METALS,index=METALS.index("Cu"),key="thermal_a")
    opts=[e for e in METALS if e!=a]
    b=d.selectbox("Element B",opts,index=opts.index("Ni") if "Ni" in opts else 0,key="thermal_b_"+a)
    return a,b

def model_settings():
    engine=st.selectbox("Energy / forces engine",["MACE","CHGNet","DFT (Quantum ESPRESSO)"])
    opts=MACE_MODELS if engine=="MACE" else CHGNET_MODELS if engine=="CHGNet" else QE_FUNCTIONALS
    model=st.selectbox("Checkpoint / functional",opts,key="thermal_model")
    if engine.startswith("DFT"):
        st.caption("Uses the operator-configured QE command and UPFs from the atomistic workspace. Verify convergence for displaced supercells.")
        c,d,e=st.columns(3)
        w=c.number_input("ecutwfc (Ry)",10.,300.,80.)
        rho=d.number_input("ecutrho (Ry)",40.,3600.,640.)
        k=e.number_input("k-spacing (Å⁻¹)",.02,1.,.08)
        spin=st.checkbox("Spin-polarised DFT")
        ma=mb=0.
        if spin:
            c,d=st.columns(2)
            ma=c.number_input("A spin fraction",-1.,1.,.3)
            mb=d.number_input("B spin fraction",-1.,1.,.3)
        ack=st.checkbox("I verified UPF/functional compatibility and numerical settings.")
        return ModelSpec(engine,model,ecutwfc_Ry=w,ecutrho_Ry=rho,kspacing=k,spin=spin,spin_A=ma,spin_B=mb,pseudopotentials_acknowledged=ack)
    package="mace" if engine=="MACE" else "chgnet"
    if find_spec(package) is None: st.warning(f"Install the optional {package} requirements first.")
    return ModelSpec(engine,model,device=st.radio("Device",["cpu","cuda"],horizontal=True,key="thermal_device"))

def structure(a,b,tag):
    uploads=st.file_uploader("Ordered crystal CIF",type=["cif"],key=tag+"_cif")
    available={}
    for run in st.session_state.get("atomistic_runs",[]):
        if run.provenance["elements"]!=[a,b] and tuple(run.provenance["elements"])!=(a,b): continue
        for r in run.table.itertuples():
            p=run.directory/r.artifact/"final.extxyz"
            if r.status=="ok" and p.is_file(): available[f"{run.provenance['run_id'][:6]} · {r.candidate}"]=p
    if uploads: return from_cif(uploads.getvalue(),"uploaded",a,b).atoms
    if available:
        choice=st.selectbox("Or use a completed atomistic geometry",["Select geometry"]+list(available),key=tag+"_geometry")
        if choice in available: return read(available[choice])
    st.caption("Upload an ordered structure or calculate and relax a candidate in Atomistic phase stability first.")
    return None

def temp_range(minimum=1):
    c,d,e=st.columns(3)
    start=c.number_input("Minimum T (K)",min_value=minimum,value=max(minimum,300),max_value=5000)
    stop=d.number_input("Maximum T (K)",min_value=minimum,value=1200,max_value=5000)
    count=e.number_input("Temperature samples",1,21,5)
    if stop<start: raise ValueError("Maximum temperature must not be below minimum.")
    return np.linspace(start,stop,count)

def progress_report():
    bar=st.progress(0,text="Preparing calculation")
    def report(i,n,message):
        bar.progress(min(1.,(i+1)/n),text=message)
    return report

def remember(key,result):
    st.session_state[key]=result
    history=st.session_state.get("thermal_history",{})
    history[result[2].name]=result
    st.session_state.thermal_history=dict(list(history.items())[-50:])

def result_view(key):
    result=st.session_state.get(key)
    if result is None: return
    table,meta,path=result
    st.subheader("Completed free-energy samples")
    st.caption(f"Run {path.name} · {table.kind.iloc[0]} · {table.method.iloc[0]}")
    st.warning(meta["limitation"])
    st.dataframe(table,use_container_width=True)
    fig=go.Figure()
    for (phase,x),g in table.groupby(["phase","x_B"]):
        fig.add_trace(go.Scatter(x=g.temperature_K,y=g.free_energy_eV_atom,mode="lines+markers",name=f"{phase}, xB={x:.3f}"))
    fig.update_layout(height=400,xaxis_title="Temperature (K)",yaxis_title="Free energy (eV/atom)")
    st.plotly_chart(fig,use_container_width=True)
    st.download_button("Download free-energy CSV",table.to_csv(index=False),"free_energy.csv","text/csv",key=key+"_csv")
    st.download_button("Download provenance JSON",json.dumps(meta,indent=2),"provenance.json","application/json",key=key+"_meta")
    with st.expander("Provenance and diagnostics"): st.json(meta)
    st.caption("Samples can be selected in the phase map workspace. Verify convergence and thermodynamic compatibility first.")

def phonon_panel(a,b):
    from utils.thermodynamics.phonons import harmonic_free_energy
    st.subheader("Phonopy · harmonic lattice dynamics")
    st.info("Computes displaced forces, force constants, phonon mesh, zero-point energy, Fvib, entropy and heat capacity. Returns Estatic + Fvib at fixed volume, not Gibbs energy.")
    if find_spec("phonopy") is None: st.warning("Install requirements-phonons.txt.")
    atoms=structure(a,b,"phonon")
    phase=st.text_input("Phase name",value="FCC")
    model=model_settings(); ts=temp_range(0)
    c,d,e=st.columns(3)
    repeat=c.selectbox("Supercell repeat",[1,2,3,4],index=1)
    mesh=d.number_input("q-mesh per axis",2,30,12)
    displacement=e.number_input("Displacement (Å)",.001,.05,.01,step=.001,format="%.3f")
    if st.button("Calculate harmonic free energy",disabled=atoms is None or not phase.strip()):
        with st.spinner("Calculating displaced forces and thermal properties…"):
            remember("thermal_phonon",harmonic_free_energy(a,b,phase,atoms,model,ts,ROOT,repeat,mesh,displacement,progress=progress_report()))
    result_view("thermal_phonon")

def ce_panel(a,b):
    from utils.thermodynamics.configurational import configurational_free_energy
    st.subheader("ICET · canonical Monte Carlo")
    st.info("Fits a nearest-neighbour cluster expansion on a common unrelaxed lattice and integrates canonical energy samples from infinite temperature. This is fixed-lattice configurational screening, not an assessed Gibbs model.")
    if find_spec("icet") is None: st.warning("Install requirements-icet.txt (C++ compiler may be required).")
    proto=st.selectbox("Parent lattice",["FCC","BCC","HCP"])
    model=model_settings(); ts=temp_range(1)
    c,d,e=st.columns(3)
    scale=c.number_input("Common lattice scale",.8,1.2,1.,step=.01)
    ntrain=d.number_input("Training configurations",12,100,24)
    repeat=e.selectbox("MC repeat",[4,5,6,7,8])
    numbers=st.multiselect("Target B atomic fractions",[0.,.125,.25,.375,.5,.625,.75,.875,1.],default=[0.,.25,.5,.75,1.])
    c,d,e=st.columns(3)
    burn=c.number_input("Burn-in sweeps",5,10000,30)
    prod=d.number_input("Production sweeps",10,100000,100)
    beta=e.number_input("Beta integration intervals",4,100,12)
    reps=st.number_input("Independent replicas",2,5,2)
    if st.button("Fit ICET and sample free energies"):
        with st.spinner("Fitting cluster expansion and sampling occupancies…"):
            remember("thermal_ce",configurational_free_energy(a,b,proto,proto,model,ts,ROOT,
                scale=scale,n_train=ntrain,mc_repeat=repeat,compositions=numbers,burn_sweeps=burn,production_sweeps=prod,replicas=reps,beta_steps=beta,progress=progress_report()))
    result_view("thermal_ce")

def calphy_panel(a,b):
    from utils.thermodynamics.calphy import configured_potential,stage_calphy,execute_calphy
    st.subheader("LAMMPS · Calphy absolute free energy")
    st.info("Runs an NPT classical thermodynamic-integration job at one composition, temperature and pressure. Solid calculations require an ordered basin; disordered solid-solution entropy is not supplied by the Einstein crystal.")
    try:
        path,style=configured_potential(); st.success(f"Operator potential: {path.name} · {style}")
        ready=find_spec("calphy") is not None
    except Exception as exc:
        st.warning(str(exc)); ready=False
    atoms=structure(a,b,"calphy")
    phase=st.text_input("Phase name",value="FCC-ordered")
    ref=st.radio("Reference phase",["solid","liquid"],horizontal=True)
    rep=st.number_input("Structure repeat per axis",1,8,3)
    c,d=st.columns(2)
    t=c.number_input("Temperature (K)",1,5000,1000)
    p=d.number_input("Pressure (bar)",value=0.)
    c,d,e=st.columns(3)
    equil=c.number_input("Equilibration steps",100,1000000,25000,step=1000)
    switch=d.number_input("Switching steps",100,1000000,50000,step=1000)
    it=e.number_input("Independent switching cycles",1,20,3)
    agree=st.checkbox("I have checked the potential, initial structure, reference phase and occupational ordering.")
    execute=st.checkbox("Execute on this local computation host (may take hours)",value=False)
    if st.button("Prepare Calphy job",disabled=not ready or atoms is None or not agree or not phase.strip()):
        job,meta=stage_calphy(a,b,phase,atoms.repeat((rep,)*3),t,p,ref,ROOT,equil,switch,it)
        st.session_state.thermal_calphy_job=(job,meta)
        if execute:
            with st.spinner("Executing LAMMPS thermodynamic integration; inspect local logs if interrupted…"):
                remember("thermal_calphy",execute_calphy(job,meta))
    if "thermal_calphy_job" in st.session_state:
        job,meta=st.session_state.thermal_calphy_job
        st.caption(f"Staged job: {job} · CLI: cd to directory and run calphy_kernel -i input.yaml -k 0 --validate")
        # Do not redistribute potential files through the browser; operator already has a local licensed copy.
        st.download_button("Download Calphy input YAML",(job/"input.yaml").read_bytes(),"input.yaml","text/yaml")
        st.download_button("Download LAMMPS structure data",(job/"structure.data").read_bytes(),"structure.data","text/plain")
    result_view("thermal_calphy")

def phase_panel():
    st.subheader("Temperature–composition phase map")
    st.caption("Lower convex envelope at each temperature; tie lines and lever-rule fractions computed from explicit free energies, with no extrapolation.")
    source=st.radio("Free-energy data source",["Synthetic demonstration","Computed Cu–Ni MC benchmark","My calculations / CSV"],horizontal=True)
    demo=source=="Synthetic demonstration"
    uploads=st.file_uploader("Free-energy CSV files",type=["csv"],accept_multiple_files=True)
    history=st.session_state.get("thermal_history",{})
    def label(key):
        df=history[key][0]
        return f"{key[:8]} · {df.phase.iloc[0]} · {df.method.iloc[0]} · {df.temperature_K.min():g}–{df.temperature_K.max():g} K"
    selected=st.multiselect("Use completed session calculations",list(history),format_func=label)
    tables=[pd.read_csv(f) for f in uploads]+[history[k][0] for k in selected]
    if source!="My calculations / CSV" and tables:
        st.error("Select My calculations / CSV to combine your own data."); return
    if demo: tables=[example_samples()]
    elif source=="Computed Cu–Ni MC benchmark":
        benchmark=Path(__file__).resolve().parents[1]/"data"/"benchmarks"/"cuni_thermal"/"mace_icet_free_energy.csv"
        tables=[pd.read_csv(benchmark)]
    if not tables:
        st.download_button("Download CSV schema/example",example_samples().head(10).to_csv(index=False),"free_energy_example.csv","text/csv")
        return
    data=validate_samples(pd.concat(tables,ignore_index=True)); lo,hi=temperature_range(data)
    st.caption(f"Common temperature coverage: {lo:g}–{hi:g} K · {data.element_A.iloc[0]}–{data.element_B.iloc[0]} · {data.kind.iloc[0]}")
    if demo: st.warning("Illustrative synthetic Gibbs curves; no material model or experimental data are used.")
    elif data.kind.iloc[0]=="helmholtz": st.warning("Constrained fixed-volume screening only: not an isobaric equilibrium phase diagram or volume-balanced coexistence.")
    else: st.warning("Candidate-limited, sampled Gibbs prediction. Ordered Calphy solids exclude solid-solution configurational entropy; validate all competing phases, numerical convergence and reference conventions.")
    if lo==hi: ts=[lo]
    else: ts=np.linspace(lo,hi,st.slider("Temperature grid points",2,101,51))
    nx=st.slider("Composition grid points",21,201,101,step=20)
    if st.button("Construct sampled phase map"):
        st.session_state.thermal_map=(phase_map(data,ts,nx),data.kind.iloc[0],data.element_A.iloc[0],data.element_B.iloc[0],demo)
    stored=st.session_state.get("thermal_map")
    if stored is None: return
    (grid,ties,nodes),kind,a,b,was_demo=stored
    st.caption(f"Last calculated map: {a}–{b} · {kind}"+(" · SYNTHETIC DEMO" if was_demo else " · uploaded/computed data"))
    fig=go.Figure()
    for region,g in grid.groupby("region"):
        fig.add_trace(go.Scattergl(x=g.x_B*100,y=g.temperature_K,mode="markers",marker={"size":6,"symbol":"square"},name=region,
            customdata=g[["x_left","x_right","fraction_right"]].to_numpy(),
            hovertemplate="%{x:.1f} at.% B<br>%{y:.1f} K<br>Left %{customdata[0]:.3f}; right %{customdata[1]:.3f}<br>Right fraction %{customdata[2]:.3f}<extra>%{fullData.name}</extra>"))
    fig.update_layout(height=560,xaxis_title=f"{b} (at.%) · 0 = {a}",yaxis_title="Temperature (K)",title="Sampled phase regions"+(" — synthetic illustration" if was_demo else ""),legend_orientation="h")
    st.plotly_chart(fig,use_container_width=True)
    options=sorted(grid.temperature_K.unique().tolist())
    temp=options[0] if len(options)==1 else st.select_slider("Inspect free-energy isotherm (K)",options=options)
    formation=st.checkbox("Reference isotherm to stable pure-element endpoints",value=True)
    energy_col="formation_free_energy_eV_atom" if formation else "free_energy_eV_atom"
    fig=go.Figure()
    for phase,g in nodes[nodes.temperature_K==temp].groupby("phase"):
        fig.add_trace(go.Scatter(x=g.x_B*100,y=g[energy_col],mode="lines+markers",name=phase))
    g=grid[grid.temperature_K==temp].sort_values("x_B")
    fig.add_trace(go.Scatter(x=g.x_B*100,y=g[energy_col],mode="lines",name="Lower envelope",line={"color":"black","dash":"dash"}))
    fig.update_layout(height=400,xaxis_title=f"{b} (at.%)",yaxis_title="Formation free energy (eV/atom)" if formation else "Free energy (eV/atom)")
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(ties,use_container_width=True)
    st.download_button("Download equilibrium grid",grid.to_csv(index=False),"phase_map.csv","text/csv")
    st.download_button("Download tie lines",ties.to_csv(index=False),"tie_lines.csv","text/csv")

def render_finite_temperature():
    st.title("Finite-temperature thermodynamics")
    st.caption("Phonopy · ICET / mchammer · LAMMPS / Calphy · free-energy equilibrium")
    work=st.radio("Workflow",["Phase map","Harmonic phonons","Configurational Monte Carlo","Absolute free energy","Quasi-harmonic approximation","MACE–LAMMPS MD"],horizontal=True)
    try:
        if work=="Phase map": phase_panel()
        else:
            a,b=elements()
            {"Harmonic phonons":phonon_panel,"Configurational Monte Carlo":ce_panel,"Absolute free energy":calphy_panel,"Quasi-harmonic approximation":qha_panel,"MACE–LAMMPS MD":mace_md_panel}[work](a,b)
    except Exception as exc:
        st.error(f"Calculation not completed: {type(exc).__name__}: {exc}")

def qha_panel(a,b):
    from utils.thermodynamics.qha import qha_free_energy
    st.subheader("Quasi-harmonic approximation")
    st.info("Ordered solids: compute static + harmonic energies across cell volumes, minimize F + PV and estimate volumetric expansion and bulk modulus.")
    atoms=structure(a,b,"qha"); phase=st.text_input("Phase name","FCC_A1")
    model=model_settings(); ts=temp_range(0)
    c,d,e=st.columns(3)
    lower=c.number_input("Minimum V/V0",.75,.99,.92)
    upper=d.number_input("Maximum V/V0",1.01,1.30,1.12)
    count=e.selectbox("Volume samples",[5,7,9,11,13,15],index=1)
    c,d,e=st.columns(3)
    pressure=c.number_input("Pressure (bar)",value=1.01325,format="%.8f")
    repeat=d.selectbox("Supercell repeat",[1,2,3],index=1)
    mesh=e.number_input("q-mesh per axis",2,30,8)
    relax=st.checkbox("Relax internal coordinates at each fixed volume",value=True)
    if st.button("Calculate quasi-harmonic Gibbs energies",disabled=atoms is None or not phase.strip()):
        with st.spinner("Computing volume-dependent phonons…"):
            remember("thermal_qha",qha_free_energy(a,b,phase,atoms,model,ts,ROOT,pressure,np.linspace(lower,upper,count),repeat,mesh,relax_positions=relax,progress=progress_report()))
    result_view("thermal_qha")
    if "thermal_qha" in st.session_state:
        table,_,path=st.session_state.thermal_qha
        st.line_chart(table.set_index("temperature_K")[["equilibrium_volume_A3_atom"]])
        st.line_chart(table.set_index("temperature_K")[["bulk_modulus_GPa"]])
        st.download_button("Download volume-dependent phonon samples",(path/"volume_samples.csv").read_bytes(),"volume_samples.csv")

def mace_md_panel(a,b):
    from utils.thermodynamics.mace_lammps import run_mace_md,stage_native_mace
    st.subheader("MACE–LAMMPS molecular dynamics")
    st.warning("Pilot trajectories, not absolute free energies. Single-rank callback transfers real energies, forces and stress; native pair-style jobs are staged separately.")
    atoms=structure(a,b,"mace_md")
    checkpoint=st.selectbox("MACE checkpoint",MACE_MODELS)
    device=st.radio("Device",["cpu","cuda"],horizontal=True,key="mace_md_device")
    c,d,e=st.columns(3)
    t=c.number_input("Temperature (K)",1.,5000.,600.)
    steps=d.number_input("MD steps",1,100000,100)
    repeat=e.number_input("Structure repeat per axis",1,8,2)
    c,d,e=st.columns(3)
    ensemble=c.selectbox("Ensemble",["NVE","NVT","NPT"],index=1)
    dt=d.number_input("Time step (ps)",.00005,.005,.001,format="%.5f")
    pressure=e.number_input("Pressure (bar)",value=1.01325)
    if st.button("Run MACE-driven LAMMPS trajectory",disabled=atoms is None):
        with st.spinner("Running MACE force callbacks…"):
            st.session_state.thermal_mace_md=run_mace_md(a,b,atoms.repeat((repeat,)*3),ModelSpec("MACE",checkpoint,device=device),ROOT,t,steps,dt,ensemble,pressure,sample_interval=min(10,steps),progress=progress_report())
    if "thermal_mace_md" in st.session_state:
        table,meta,path=st.session_state.thermal_mace_md
        st.json(meta["initial_coupling_check"]); st.dataframe(table)
        st.line_chart(table.set_index("time_ps")[["total_eV_atom","potential_eV_atom","kinetic_eV_atom"]])
        st.download_button("Download MD trajectory CSV",table.to_csv(index=False),"trajectory.csv")
        st.download_button("Download MD provenance",json.dumps(meta,indent=2),"provenance.json")
    mode=st.selectbox("Native plugin target",["mace","mliap"])
    st.caption("Operator must configure ALLOYPHASE_MACE_LAMMPS_MODEL and a compatible compiled LAMMPS. Native execution is not verified by staging.")
    if st.button("Stage native MACE input",disabled=atoms is None):
        st.session_state.native_mace=stage_native_mace(a,b,atoms.repeat((repeat,)*3),ROOT,t,steps,mode)
    if "native_mace" in st.session_state:
        path=st.session_state.native_mace
        st.caption(f"Native job directory: {path}")
        for file in ("in.mace","structure.data","provenance.json"):
            st.download_button(f"Download {file}",(path/file).read_bytes(),file,key="native_"+file)
