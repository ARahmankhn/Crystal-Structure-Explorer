"""High-throughput research workspace: stage, run, acquire and transfer jobs."""
import io,json,zipfile
from pathlib import Path
from uuid import uuid4
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ase.io import read
from utils.atomistics.structures import METALS,SUPPORTED_PROTOTYPES
from utils.atomistics.calculators import ModelSpec,MACE_MODELS,CHGNET_MODELS,QE_FUNCTIONALS
from utils.atomistics.runner import RelaxSpec
from utils.campaigns.campaign import create_campaign,load_campaign,collect,run_local
from utils.campaigns.sqs import generate_sqs_grid
from utils.campaigns.active import rank_candidates
from utils.campaigns.hpc import stage_hpc
from utils.thermodynamics.mace_ti import TISettings,run_ti
from components.phase_diagram import phase_figure
from components.finite_temperature import remember,progress_report

ROOT=Path(__file__).resolve().parents[1]/"runs"/"campaigns"
def choose_elements(key):
    c,d=st.columns(2)
    a=c.selectbox("Element A",METALS,index=METALS.index("Cu"),key=key+"a")
    metals=[e for e in METALS if e!=a]
    b=d.selectbox("Element B",metals,index=metals.index("Ni") if "Ni" in metals else 0,key=key+"b"+a)
    return a,b
def archive(directory,include_results=False):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for p in directory.rglob("*"):
            rel=p.relative_to(directory)
            if not p.is_file() or p.is_symlink() or "scratch" in rel.parts:continue
            if not include_results and rel.parts[0] not in ("structures","manifest.json","manifest.sha256"):continue
            if include_results and p.suffix not in (".csv",".json",".extxyz",".txt",".log",".pwi",".pwo",".sha256",".slurm",".pbs"):continue
            z.write(p,rel)
    return buf.getvalue()
def model_label(m,i): return f"{i} · {m['engine']} / {m['model']} · {m['device']}"

def generate_panel():
    a,b=choose_elements("sqs")
    prototypes=st.multiselect("Candidate lattices",SUPPORTED_PROTOTYPES,default=["FCC","BCC"])
    x=st.multiselect("Requested interior compositions (at.% B)",[10,12.5,20,25,33.333,37.5,50,62.5,66.667,75,80,87.5,90],default=[25,50,75])
    c,d,e=st.columns(3)
    repeat=c.selectbox("Primitive-cell repeat",[2,3,4,5],index=1)
    shells=d.slider("Pair shells",1,6,3)
    seeds=e.number_input("Independent starts",1,8,2)
    c,d=st.columns(2)
    steps=c.number_input("Swap attempts per start",10,100000,1500,step=100)
    seed=d.number_input("Random seed",0,999999,42)
    ordered=st.checkbox("Include B2, L1₀ and L1₂ ordered prototypes",value=True)
    st.caption("Actual atomic fractions are rounded to available sites. This optimiser targets pair correlations, not higher-order clusters.")
    engines=st.multiselect("Calculation models",["MACE","CHGNet","DFT (Quantum ESPRESSO)"],default=["MACE","CHGNet"])
    models=[]
    if "MACE" in engines:
        c,d=st.columns(2); models.append(ModelSpec("MACE",c.selectbox("MACE model",MACE_MODELS),device=d.selectbox("MACE device",["cpu","cuda"])))
    if "CHGNet" in engines:
        c,d=st.columns(2); models.append(ModelSpec("CHGNet",c.selectbox("CHGNet checkpoint",CHGNET_MODELS),device=d.selectbox("CHGNet device",["cpu","cuda"])))
    ack=True
    if "DFT (Quantum ESPRESSO)" in engines:
        fn=st.selectbox("Exchange-correlation functional",QE_FUNCTIONALS)
        c,d,e=st.columns(3); ecut=c.number_input("ecutwfc (Ry)",10.,300.,80.);rho=d.number_input("ecutrho (Ry)",40.,3000.,640.);k=e.number_input("k-spacing (Å⁻¹)",.02,1.,.08)
        spin=st.checkbox("Spin-polarised DFT")
        ma=mb=0.
        if spin:
            c,d=st.columns(2);ma=c.number_input("A initial spin", -1.,1.,.3);mb=d.number_input("B initial spin",-1.,1.,.3)
        ack=st.checkbox("I verified UPFs and convergence settings; local operator will configure QE.")
        models.append(ModelSpec("DFT (Quantum ESPRESSO)",fn,ecutwfc_Ry=ecut,ecutrho_Ry=rho,kspacing=k,spin=spin,spin_A=ma,spin_B=mb,pseudopotentials_acknowledged=ack))
    mode=st.selectbox("Geometry calculation mode",["single-point","positions","cell+positions"])
    if mode!="single-point":st.warning("Relax each model independently; these results cannot be used as identical-geometry active-learning labels.")
    if st.button("Generate SQS and calculation manifest",disabled=not models or not prototypes or not ack):
        with st.spinner("Optimising periodic shell correlations…"):
            cs,diags=generate_sqs_grid(a,b,prototypes,[n/100 for n in x],repeat,shells,steps,seeds,seed,ordered)
            root=create_campaign(ROOT/uuid4().hex,a,b,cs,models,RelaxSpec(mode=mode),diags)
            st.session_state.campaign_path=root
            st.session_state.pop("acquisition",None);st.session_state.pop("hpc_job",None)

def current_campaign():
    ROOT.mkdir(parents=True,exist_ok=True)
    options=sorted([p for p in ROOT.iterdir() if p.is_dir() and (p/"manifest.sha256").is_file()],key=lambda p:p.stat().st_mtime,reverse=True)
    if not options:return None
    current=st.session_state.get("campaign_path")
    p=st.selectbox("Saved calculation campaign",options,index=options.index(current) if current in options else 0,format_func=lambda p:p.name[:12])
    st.session_state.campaign_path=p
    return load_campaign(p)

def campaign_panel(action):
    if action=="Generate SQS":generate_panel()
    found=current_campaign()
    if not found:
        st.info("Generate a campaign first.");return
    root,m=found
    table,hulls=collect(root)
    st.caption(f"Campaign {root.name[:12]} · {'–'.join(m['elements'])} · {len(m['structures'])} structures · {len(m['tasks'])} tasks")
    if action=="Generate SQS":
        rows=[]
        for s in m["structures"]:
            diag=s["diagnostics"]; rows.append({"candidate":s["candidate"],"n_atoms":s["n_atoms"],"x_B":s["n_B"]/s["n_atoms"],
                                             "initial_pair_rmse":diag.get("initial_rmse"),"optimised_pair_rmse":diag.get("pair_rmse")})
        st.dataframe(pd.DataFrame(rows),use_container_width=True)
        sel=st.selectbox("Inspect candidate",range(len(m["structures"])),format_func=lambda i:m["structures"][i]["candidate"])
        s=m["structures"][sel]
        st.json(s["diagnostics"]);st.download_button("Download structure", (root/s["file"]).read_bytes(),s["candidate"]+".extxyz")
        st.download_button("Download portable campaign inputs",archive(root),"campaign_inputs.zip")
    elif action=="Run and collect":
        mi=st.selectbox("Model",range(len(m["models"])),format_func=lambda i:model_label(m["models"][i],i))
        sub=table[table.model_index==mi]
        if m["models"][mi]["engine"].startswith("DFT"):st.warning("DFT needs operator-configured Quantum ESPRESSO and compatible verified UPFs. Local runs may be very expensive.")
        candidates=sub[sub.status!="ok"].task.tolist()
        indices=st.multiselect("Task indices",candidates,default=candidates[:min(3,len(candidates))],format_func=lambda i:f"{i} · {table[table.task==i].candidate.iloc[0]}")
        retry=st.checkbox("Retry previously failed / unconverged jobs")
        if st.button("Run selected tasks locally",disabled=not indices):
            with st.spinner("Running tasks; each task saves its own result…"):run_local(root,indices,retry)
            table,hulls=collect(root,True);sub=table[table.model_index==mi]
        st.dataframe(sub.drop(columns=["model_provenance"],errors="ignore"),use_container_width=True)
        h=hulls[mi]
        plot=go.Figure(); eligible=h["table"][h["table"].status=="ok"]
        if not h["hull"].empty:
            plot.add_trace(go.Scatter(x=eligible.x_B*100,y=eligible.formation_eV_atom,mode="markers",text=eligible.candidate,name="Candidates"))
            plot.add_trace(go.Scatter(x=h["hull"].x_B*100,y=h["hull"].formation_eV_atom,mode="lines+markers",name="Sampled hull"))
            plot.update_layout(xaxis_title="B (at.%)",yaxis_title="Formation energy (eV/atom)")
            st.plotly_chart(plot,use_container_width=True)
        st.caption("Hull is provisional until all model tasks and pure references are completed; no energy is mixed across models.")
        st.download_button("Download campaign status CSV",table.drop(columns=["model_provenance"],errors="ignore").to_csv(index=False),"campaign_results.csv")
        st.download_button("Download result archive",archive(root,True),"campaign_artifacts.zip")
    elif action=="Active learning":
        dfts=[i for i,s in enumerate(m["models"]) if s["engine"].startswith("DFT")]
        if not dfts:st.info("Include a DFT model in the fixed-geometry campaign to select expensive labels.");return
        mi=st.selectbox("DFT label model",dfts,format_func=lambda i:model_label(m["models"][i],i))
        budget=st.number_input("DFT task budget",1,500,5)
        st.caption("Pure references are prioritised. Subsequent selections use MLIP formation-energy disagreement, sampled-hull proximity, descriptor diversity and optional GP residual uncertainty after sufficient DFT labels.")
        if st.button("Rank pending DFT tasks"):
            result=rank_candidates(root,mi,budget);st.session_state.acquisition=(root,result)
        if "acquisition" in st.session_state and st.session_state.acquisition[0]==root:
            df=st.session_state.acquisition[1];st.dataframe(df)
            st.download_button("Download DFT acquisition CSV",df.to_csv(index=False),"acquisition.csv")
        st.warning("Acquisition scores are heuristics, not calibrated epistemic uncertainty or a trained interatomic potential.")
    elif action=="HPC jobs":
        mi=st.selectbox("Model for task array",range(len(m["models"])),format_func=lambda i:model_label(m["models"][i],i))
        pending=table[(table.model_index==mi)&(table.status!="ok")].task.tolist()
        default=pending
        if "acquisition" in st.session_state and st.session_state.acquisition[0]==root:
            df=st.session_state.acquisition[1]
            if not df.empty:
                chosen=[int(i) for i in df[df.selected].task if i in pending]
                if chosen:default=chosen
        indices=st.multiselect("Task indices",pending,default=default)
        scheduler=st.selectbox("Scheduler",["slurm","pbs"])
        c,d,e=st.columns(3);cpu=c.number_input("CPUs per job",1,128,4);mem=d.number_input("Memory (GB)",1,512,8);con=e.number_input("Concurrent jobs",1,1000,4)
        time=st.text_input("Walltime (HH:MM:SS)","02:00:00")
        queue=st.text_input("Partition / queue (optional)")
        ranks=st.number_input("MPI ranks per QE task",1,128,1) if m["models"][mi]["engine"].startswith("DFT") else 1
        gpus=1 if m["models"][mi]["device"]=="cuda" else 0
        retry=st.checkbox("Retry failed jobs",value=False)
        if st.button("Generate scheduler script",disabled=not indices):
            path=stage_hpc(root,ROOT/"hpc"/uuid4().hex,scheduler,indices,cpu,time,mem,con,gpus,queue or None,retry=retry,mpi_ranks=ranks)
            st.session_state.hpc_job=(root,path)
        if "hpc_job" in st.session_state and st.session_state.hpc_job[0]==root:
            job=st.session_state.hpc_job[1];st.code(job.read_text(),language="bash")
            st.download_button("Download scheduler script",job.read_bytes(),job.name)
            st.download_button("Download task index mapping",(job.parent/"task_indices.txt").read_bytes(),"task_indices.txt")
        st.caption("Scripts use this host’s paths; transfer input archive and regenerate on the target cluster using campaign_cli.py hpc. No external job is submitted.")

def ti_panel():
    a,b=choose_elements("ti")
    atoms=None
    uploaded=st.file_uploader("Periodic CIF or extxyz structure",type=["cif","xyz","extxyz"])
    if uploaded:
        text=uploaded.getvalue()
        if uploaded.name.endswith(".cif"):atoms=read(io.BytesIO(text),format="cif")
        else:atoms=read(io.StringIO(text.decode()),format="extxyz")
    elif st.session_state.get("campaign_path"):
        r,m=load_campaign(st.session_state.campaign_path)
        if m["elements"]==[a,b]:
            idx=st.selectbox("Campaign starting structure",range(len(m["structures"])),format_func=lambda i:m["structures"][i]["candidate"])
            atoms=read(r/m["structures"][idx]["file"])
    phase=st.text_input("Phase label","FCC_A1")
    c,d,e=st.columns(3); model=c.selectbox("MACE checkpoint",MACE_MODELS);dev=d.selectbox("Device",["cpu","cuda"]);ref=e.selectbox("Reference Hamiltonian",["EMT","EAM"])
    ens=st.radio("Ensemble",["NPT","NVT"],horizontal=True)
    c,d,e=st.columns(3);t=c.number_input("Temperature (K)",1.,5000.,900.);p=d.number_input("Pressure (bar)",.000001,1e6,1.01325,format="%.6f");nw=e.selectbox("Lambda windows",[3,5,7,9,13,17],index=2)
    c,d,e=st.columns(3);burn=c.number_input("Burn-in proposals",1,1000000,200);prod=d.number_input("Production proposals",4,10000000,1000);reps=e.number_input("Replicas",2,10,3)
    c,d,e=st.columns(3);interval=c.number_input("Sample interval",1,max(1,prod//4),min(10,max(1,prod//4)));disp=d.number_input("Displacement (Å)",.001,1.,.08);swap=e.number_input("Species-swap probability",0.,.5,0.)
    reference=st.file_uploader("Compatible absolute reference JSON (optional)",type=["json"])
    st.info("Without an absolute reference, only ΔF or ΔG is returned. Absolute reference must match composition, phase, ensemble, temperature, cell/pressure, partition convention and potential identity.")
    if st.button("Run MACE thermodynamic integration",disabled=atoms is None):
        setting=TISettings(temperature_K=t,ensemble=ens,pressure_bar=p,lambda_count=nw,burn_steps=burn,production_steps=prod,sample_interval=interval,replicas=reps,displacement_A=disp,swap_probability=swap)
        result=run_ti(a,b,phase,atoms,ModelSpec("MACE",model,device=dev),setting,ROOT/"ti",ref,json.loads(reference.getvalue()) if reference else None,progress=progress_report())
        st.session_state.ti_result=result
        if result[3] is not None:remember("mace_ti",(result[3],result[1],result[2]))
    if "ti_result" in st.session_state:
        df,meta,path,free=st.session_state.ti_result
        st.caption(f"Last run: {path.name[:12]}")
        st.metric("Coupling free-energy difference (eV/atom)",f"{meta['delta_free_energy_eV_atom']:.6f}")
        st.dataframe(df);fig=go.Figure(go.Scatter(x=df["lambda"],y=df.mean_delta_eV_atom,error_y={"type":"data","array":df.replica_standard_error_eV_atom},mode="lines+markers"))
        fig.update_layout(xaxis_title="Coupling λ",yaxis_title="Mean energy difference (eV/atom)");st.plotly_chart(fig,use_container_width=True)
        st.warning(meta["limitation"]);st.download_button("Download TI samples",(path/"samples.csv").read_bytes(),"samples.csv")
        st.download_button("Download TI provenance",(path/"provenance.json").read_bytes(),"provenance.json")
        template={**meta["reference_conditions"],"source":"","partition_convention":"","compatible_classical_partition_function_acknowledged":False,"free_energy_eV_atom":None,"sigma_eV_atom":None}
        st.download_button("Download matching reference JSON template",json.dumps(template,indent=2),"reference_template.json")
        if free is not None:st.dataframe(free);st.download_button("Download absolute free-energy CSV",free.to_csv(index=False),"free_energy.csv")

def predict_panel():
    from utils.campaigns.predict import predict
    uploads=st.file_uploader("Compatible complete Gibbs-energy CSV files",type=["csv"],accept_multiple_files=True)
    h=st.session_state.get("thermal_history",{})
    keys=[k for k,v in h.items() if set(v[0].kind)=={"gibbs"}]
    selected=st.multiselect("Completed session Gibbs calculations",keys,format_func=lambda k:f"{k[:8]} · {h[k][0].phase.iloc[0]} · {h[k][0].method.iloc[0]}")
    frames=[pd.read_csv(f) for f in uploads]+[h[k][0] for k in selected]
    ack=st.checkbox("I verified consistent absolute Gibbs and configurational contributions, pressure, convergence and competing phase coverage.")
    order=st.selectbox("Redlich–Kister order",[0,1,2,3],index=1)
    if st.button("Fit and predict binary equilibrium",disabled=not frames or not ack):
        result,fit,path=predict(pd.concat(frames,ignore_index=True),ROOT/"predictions"/uuid4().hex,order)
        st.session_state.campaign_prediction=(result,fit,path)
    if "campaign_prediction" in st.session_state:
        result,fit,path=st.session_state.campaign_prediction
        st.warning("Candidate-limited model fit, not a validated phase assessment.");st.plotly_chart(phase_figure(result),use_container_width=True)
        st.dataframe(fit.diagnostics)
        for name in ("fitted.tdb","equilibrium.csv","vertices.csv","model.json"):st.download_button("Download "+name,(path/name).read_bytes(),name)

def ti_grid_panel():
    from utils.campaigns.ti_grid import create_ti_grid,load_ti_grid,collect_ti_grid,run_ti_task
    st.subheader("Restartable thermodynamic-integration state grid")
    st.caption("Each explicit structure/phase/temperature state is a separate task, including its own lambda windows and replicas. Prepare absolute reference records separately.")
    example={"elements":["Cu","Ni"],"model":{"engine":"MACE","model":"small","device":"cpu"},"reference":"EMT",
             "settings":{"temperature_K":900,"ensemble":"NPT","lambda_count":3,"burn_steps":100,"production_steps":400,"sample_interval":10,"replicas":2},
             "states":[{"structure":"starting.extxyz","phase":"FCC_A1"},{"structure":"starting.extxyz","phase":"FCC_A1","settings":{"temperature_K":1200}}]}
    st.download_button("Download TI grid manifest example",json.dumps(example,indent=2),"ti_grid_example.json")
    spec=st.file_uploader("TI state grid JSON",type=["json"])
    uploads=st.file_uploader("Upload all referenced structure files",type=["cif","extxyz","xyz"],accept_multiple_files=True)
    if st.button("Prepare TI grid",disabled=not spec or not uploads):
        manifest=json.loads(spec.getvalue())
        inp=ROOT/"ti-grid-inputs"/uuid4().hex;inp.mkdir(parents=True)
        files={}
        for f in uploads:
            name=Path(f.name).name
            if name!=f.name or name in files:raise ValueError("Use distinct simple filenames for input structures.")
            dest=inp/name;dest.write_bytes(f.getvalue());files[name]=dest
        for state in manifest["states"]:
            if state["structure"] not in files:raise ValueError("Every state must reference an uploaded filename, not a server path.")
            state["structure"]=str(files[state["structure"]])
        root=create_ti_grid(manifest,ROOT/"ti-grids"/uuid4().hex);st.session_state.ti_grid_path=root
    base=ROOT/"ti-grids"
    options=sorted([p for p in base.iterdir() if (p/"manifest.sha256").is_file()]) if base.exists() else []
    if not options:return
    active=st.session_state.get("ti_grid_path")
    root=st.selectbox("Saved TI grid",options,index=options.index(active) if active in options else 0,format_func=lambda p:p.name[:12])
    st.session_state.ti_grid_path=root
    _,m=load_ti_grid(root)
    table,data=collect_ti_grid(root)
    st.dataframe(table)
    st.download_button("Download portable TI grid inputs",archive(root),"ti_grid_inputs.zip")
    pending=table[table.status!="ok"].task.tolist()
    tasks=st.multiselect("TI tasks to run or stage",pending,default=pending[:1])
    retry=st.checkbox("Retry failed states")
    if st.button("Run selected TI states locally",disabled=not tasks):
        with st.spinner("Running state integrations…"):
            for i in tasks:run_ti_task(root,int(i),retry)
        table,data=collect_ti_grid(root,True);st.dataframe(table)
    scheduler=st.selectbox("TI scheduler",["slurm","pbs"])
    c,d,e=st.columns(3);cpu=c.number_input("CPUs",1,128,4);mem=d.number_input("Memory (GB)",1,512,8);conc=e.number_input("Concurrent jobs",1,1000,4)
    wall=st.text_input("Walltime","04:00:00")
    if st.button("Stage TI scheduler array",disabled=not tasks):
        path=stage_hpc(root,ROOT/"hpc"/uuid4().hex,scheduler,tasks,cpu,wall,mem,conc,1 if m["model"]["device"]=="cuda" else 0,retry=retry)
        st.session_state.ti_hpc=(root,path)
    if "ti_hpc" in st.session_state and st.session_state.ti_hpc[0]==root:
        p=st.session_state.ti_hpc[1];st.code(p.read_text(),language="bash");st.download_button("Download TI scheduler script",p.read_bytes(),p.name)
        st.download_button("Download TI task mapping",(p.parent/"task_indices.txt").read_bytes(),"task_indices.txt")
    if data is not None:
        st.success("Complete compatible Gibbs grid: inspect convergence before assessment.")
        st.download_button("Download absolute Gibbs grid",data.to_csv(index=False),"gibbs_grid.csv")
    else:st.info("A partial, correction-only or fixed-volume TI grid is not published as absolute Gibbs data.")

def render_campaign():
    st.title("High-throughput research campaigns")
    st.caption("SQS · DFT/MLIP task arrays · active learning · MACE thermodynamic integration")
    action=st.radio("Campaign workflow",["Generate SQS","Run and collect","Active learning","HPC jobs","MACE thermodynamic integration","TI grid and HPC","Predict from Gibbs data"],horizontal=True)
    try:
        if action=="MACE thermodynamic integration":ti_panel()
        elif action=="TI grid and HPC":ti_grid_panel()
        elif action=="Predict from Gibbs data":predict_panel()
        else:campaign_panel(action)
    except Exception as exc:st.error(f"{type(exc).__name__}: {exc}")
