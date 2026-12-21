"""MLIP molecular dynamics acquisition and evidence-based interface mobility fitting."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.constants import Boltzmann
from utils.kinetics.database import KineticDatabase,R


def acquire_md(spec,structure,out,T_K,steps=1000,dt_fs=1.,sample_every=10,seed=42):
    """Real ASE fixed-cell Langevin MD, not automatic interface classification."""
    from ase.io import read,write
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution,Stationary
    from ase.units import fs
    from utils.atomistics.calculators import Backend
    if spec.engine not in ("MACE","CHGNet") or not 0<T_K<=3000 or not 0<dt_fs<=2 or not 1<=steps<=100000 or not 1<=sample_every<=steps or steps//sample_every>10000:
        raise ValueError("Use valid MLIP MD acquisition settings.")
    p=Path(structure);a=read(p,index=-1)
    if len(a)<2 or len(a)>4000 or not all(a.pbc) or a.constraints:raise ValueError("Use a bounded, unconstrained periodic structure.")
    el=sorted(set(a.get_chemical_symbols()))
    if len(el)>2:raise ValueError("Binary/elemental structures only.")
    root=Path(out);root.mkdir(parents=True,exist_ok=False)
    be=Backend(spec,el[0],el[-1]);be.prepare(a,root)
    rng=np.random.RandomState(seed);MaxwellBoltzmannDistribution(a,temperature_K=T_K,rng=rng);Stationary(a)
    dynamics=Langevin(a,dt_fs*fs,temperature_K=T_K,friction=.01/fs,rng=rng)
    rows=[]
    def emit():
        E=float(a.get_potential_energy());temp=float(a.get_temperature())
        if not np.isfinite([E,temp]).all() or np.max(np.linalg.norm(a.get_forces(),axis=1))>100:
            raise RuntimeError("Nonfinite or excessive force: abort MD.")
        write(root/"trajectory.extxyz",a,append=True)
        rows.append({"step":dynamics.nsteps,"time_s":dynamics.nsteps*dt_fs*1e-15,"temperature_K":temp,"energy_eV":E})
    dynamics.attach(emit,interval=sample_every);dynamics.run(steps)
    pd.DataFrame(rows).to_csv(root/"md_samples.csv",index=False)
    meta={"schema":"alloyphase-interface-md-v7","backend":be.provenance,"elements":el,"T_K":T_K,"steps":steps,
          "dt_fs":dt_fs,"sample_every":sample_every,"seed":seed,"structure_sha256":sha256(p.read_bytes()).hexdigest(),
          "trajectory_sha256":sha256((root/"trajectory.extxyz").read_bytes()).hexdigest(),
          "qualification":"Fixed-cell unbiased MLIP MD. A calibrated structural classifier/dividing surface and independent long replicates are needed; this is not a mobility measurement."}
    (root/"md_manifest.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    return meta


def _traces(df,metadata,method):
    columns=["run_id","T_K","time_s","position_m","driving_force_J_m3"] if method=="driven" else ["run_id","T_K","time_s","position_m","area_m2"]
    if not set(columns)<=set(df.columns):raise ValueError(f"Require trace columns {columns}.")
    d=df[columns].copy()
    for c in columns[1:]:d[c]=pd.to_numeric(d[c],errors="raise")
    if not 30<=len(d)<=100000 or not np.isfinite(d[columns[1:]]).all().all() or (d.T_K<=0).any() or d.run_id.isna().any():
        raise ValueError("Invalid finite trace data.")
    if metadata.get("method")!=method or metadata.get("acknowledged_tracking") is not True:
        raise ValueError("Acknowledge validated unwrapped single-interface tracking and driving/area assumptions.")
    a,b=metadata["elements"];x=float(metadata["x_B"])
    if not 0<=x<=1 or not metadata.get("phase_pair") or len(metadata["phase_pair"])!=2:
        raise ValueError("Supply interface chemistry and phase pair.")
    status=metadata.get("data_status")
    if status not in ("synthetic","mlip_trajectory"):raise ValueError("Explicit data_status required: synthetic or mlip_trajectory.")
    model=metadata["backend"]
    if status=="mlip_trajectory":
        import re
        if not re.fullmatch(r"[a-f0-9]{64}",model.get("checkpoint_tensor_sha256","")):
            raise ValueError("Real MLIP records require a SHA256 checkpoint fingerprint.")
    if model.get("engine") not in ("MACE","CHGNet") or not model.get("checkpoint_tensor_sha256"):
        raise ValueError("Supply actual checkpoint provenance or explicitly labelled synthetic test metadata.")
    run_sources=metadata.get("run_sources",{})
    if any(not str(run_sources.get(str(k),"")).strip() for k in d.run_id.unique()):
        raise ValueError("Every independent run requires a trajectory/source reference.")
    return d


def fit_mobility(df,metadata,*,burn_fraction=.2,bootstrap=500,seed=42):
    """Drift-response v=M Delta g_v or equilibrium interface fluctuation slope."""
    method=metadata.get("method")
    if method not in ("driven","fluctuation") or not 0<=burn_fraction<=.5 or not 100<=bootstrap<=5000:
        raise ValueError("Choose supported mobility method, transient and bootstrap settings.")
    d=_traces(df,metadata,method);rows=[];rng=np.random.default_rng(seed)
    for run,g in d.groupby("run_id"):
        g=g.sort_values("time_s").iloc[int(len(g)*burn_fraction):]
        t=g.time_s.to_numpy();x=g.position_m.to_numpy()
        if len(g)<20 or np.any(np.diff(t)<=0) or g.T_K.nunique()!=1:raise ValueError("Each run needs at least 20 unique post-transient points at a fixed T.")
        t=t-t[0];x=x-x[0];slope,offset=np.polyfit(t,x,1)
        pred=slope*t+offset;den=np.sum((x-x.mean())**2)
        r2=1-np.sum((pred-x)**2)/den if den>0 else 0.
        T=float(g.T_K.iloc[0])
        if method=="driven":
            if g.driving_force_J_m3.nunique()!=1 or r2<.8:raise ValueError("Driven trace fails constant-force or linear-velocity check.")
            drive=float(g.driving_force_J_m3.iloc[0])
            if drive==0 or slope*drive<=0:raise ValueError("Migration velocity sign inconsistent with driving force.")
            rows.append({"run_id":str(run),"T_K":T,"drive":drive,"velocity_m_s":float(slope),"r2":float(r2),"M_m4_J_s":float(slope/drive)})
        else:
            if g.area_m2.nunique()!=1 or g.area_m2.iloc[0]<=0 or not np.allclose(np.diff(t),np.diff(t)[0],rtol=1e-3):raise ValueError("Fluctuation traces need fixed area and regular sampling.")
            if abs(slope*t[-1])>2*np.std(x):raise ValueError("Excessive interface drift; fluctuation method requires coexistence.")
            lags=np.unique(np.linspace(1,max(4,len(g)//8),8).astype(int));msd=np.array([np.mean((x[k:]-x[:-k])**2) for k in lags])
            lag=lags*(t[1]-t[0]);m,c=np.polyfit(lag,msd,1);den=np.sum((msd-msd.mean())**2)
            r2=1-np.sum((m*lag+c-msd)**2)/den if den>0 else 0.
            if m<=0 or r2<.85:raise ValueError("No qualified diffusive interface-position fluctuation regime.")
            M=float(g.area_m2.iloc[0])*m/(2*Boltzmann*T)
            rows.append({"run_id":str(run),"T_K":T,"msd_slope_m2_s":m,"r2":r2,"M_m4_J_s":M})
    runs=pd.DataFrame(rows);est=[];samples_by_T=[]
    for T,g in runs.groupby("T_K"):
        if len(g)<4:raise ValueError("At least four independent replicates per temperature.")
        if method=="driven":
            F=g.drive.to_numpy();v=g.velocity_m_s.to_numpy()
            if not (np.any(F<0) and np.any(F>0)) or len(np.unique(F))<3:raise ValueError("Need both driving signs and at least three forcing levels.")
            estimate=lambda ii:float(np.dot(F[ii],v[ii])/np.dot(F[ii],F[ii]))
            m=estimate(np.arange(len(g)))
            if np.max(np.abs(v-m*F)/np.maximum(np.abs(v),1e-30))>.35:raise ValueError("No consistent low-force linear-response regime.")
        else:
            vals=g.M_m4_J_s.to_numpy();estimate=lambda ii:float(np.mean(vals[ii]));m=estimate(np.arange(len(g)))
        samples=np.array([estimate(rng.integers(0,len(g),len(g))) for _ in range(bootstrap)])
        lo,hi=np.quantile(samples,[.025,.975]);samples_by_T.append(samples)
        est.append({"T_K":float(T),"M_m4_J_s":m,"q025":float(lo),"q975":float(hi),"independent_runs":len(g)})
    mobility=pd.DataFrame(est)
    report={"schema":"alloyphase-interface-mobility-v7","metadata":metadata,"method":method,
            "input_sha256":sha256(d.to_csv(index=False).encode()).hexdigest(),"bootstrap":bootstrap,"seed":seed,
            "qualification":"Conditional interface-tracking, model and independent-replicate estimates; finite-size, driving bias, structural classifier and convergence must be validated."}
    return report,runs,mobility,np.asarray(samples_by_T)


def mobility_assessment(report,estimates,samples,x_min,x_max,source):
    """Fit Arrhenius mobility and covariance from per-T independent-run bootstraps."""
    if len(estimates)<3 or not 0<=x_min<x_max<=1 or not source.strip():raise ValueError("Need ≥3 temperatures, scoped composition domain and source.")
    meta=report["metadata"];x=float(meta["x_B"])
    if not x_min<=x<=x_max:raise ValueError("Composition interval excludes measured state.")
    T=estimates.T_K.to_numpy();A=np.column_stack([np.ones(len(T)),-1/(R*T)])
    y=np.log(estimates.M_m4_J_s);p=np.linalg.lstsq(A,y,rcond=None)[0]
    if p[1]<0:raise ValueError("Negative activation energy is excluded by this database convention.")
    draws=np.linalg.lstsq(A,np.log(samples),rcond=None)[0].T
    C=np.cov(draws,rowvar=False);sig=np.sqrt(np.maximum(np.diag(C),0))
    rho=C[0,1]/(sig[0]*sig[1]) if min(sig)>0 else 0
    if meta["data_status"]=="synthetic":source="SYNTHETIC fixture; "+source
    a,b=meta["elements"];p0,p1=meta["phase_pair"]
    d=dict(element_A=a,element_B=b,kind="interface_mobility",phase_a=p0,phase_b=p1,x_min=x_min,x_max=x_max,
           T_min_K=float(T.min()),T_max_K=float(T.max()),prefactor_SI=float(np.exp(p[0])),Q_J_mol=float(p[1]),
           sigma_ln_prefactor=float(sig[0]),sigma_Q_J_mol=float(sig[1]),rho=float(np.clip(rho,-1,1)),source=source)
    return KineticDatabase(pd.DataFrame([d])).table
