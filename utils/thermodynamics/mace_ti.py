"""Classical reference-Hamiltonian TI using exact Metropolis acceptance.

NVT integrates Helmholtz differences; isotropic NPT integrates Gibbs
differences. No absolute energy is invented when the reference is unknown.
"""
from pathlib import Path
from dataclasses import dataclass,asdict
from hashlib import sha256
import json,os
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from ase.io import write
from utils.atomistics.calculators import Backend,ModelSpec
from utils.thermodynamics.common import KB,validate_binary,reference_id,row,run_directory
from utils.campaigns.campaign import atomic_json

BAR_A3_PER_EV=1602176.634
@dataclass(frozen=True)
class TISettings:
    temperature_K: float=1000.
    ensemble: str="NPT"
    pressure_bar: float=1.01325
    lambda_count: int=9
    burn_steps: int=1000
    production_steps: int=5000
    sample_interval: int=10
    replicas: int=3
    displacement_A: float=.10
    log_volume_step: float=.01
    volume_move_probability: float=.15
    swap_probability: float=0.
    seed: int=42

def validate_settings(s):
    if s.ensemble not in ("NVT","NPT") or not np.isfinite([s.temperature_K,s.pressure_bar,s.displacement_A,s.log_volume_step,s.volume_move_probability,s.swap_probability]).all():
        raise ValueError("Invalid thermodynamic integration settings.")
    if not 0<s.temperature_K<=5000 or s.ensemble=="NPT" and not 0<s.pressure_bar<=1e6:
        raise ValueError("Positive temperature and, for NPT, positive pressure required.")
    if not 3<=s.lambda_count<=51 or s.lambda_count%2!=1 or not 2<=s.replicas<=10 or not 1<=s.burn_steps<=1000000 or not 4<=s.production_steps<=10000000 or not 1<=s.sample_interval<=s.production_steps//4:
        raise ValueError("Use odd lambda count 3–51, at least two replicas and at least four samples per replica.")
    if not .001<=s.displacement_A<=1 or not .0001<=s.log_volume_step<=.2 or not 0<s.volume_move_probability<=.5 or not 0<=s.swap_probability<=.5 or s.swap_probability+(s.volume_move_probability if s.ensemble=="NPT" else 0)>=.9 or not 0<=s.seed<2**32:
        raise ValueError("Invalid Monte Carlo proposal schedule.")

def reference_calculator(kind):
    if kind=="EMT":
        from ase.calculators.emt import EMT
        from importlib.metadata import version
        return EMT(),{"engine":"ASE EMT","ase_version":version("ase")}
    if kind=="EAM":
        from ase.calculators.eam import EAM
        from importlib.metadata import version
        raw=os.environ.get("ALLOYPHASE_TI_EAM_FILE","")
        p=Path(raw).expanduser()
        if not raw or not p.is_file() or p.suffix.lower() not in (".alloy",".fs",".eam"):
            raise ValueError("Set ALLOYPHASE_TI_EAM_FILE to a trusted ASE-readable EAM potential (.alloy, .fs, .eam).")
        # EAM format is inferred by ASE; filename is not the identity.
        return EAM(potential=str(p)),{"engine":"ASE EAM","potential_sha256":sha256(p.read_bytes()).hexdigest(),"ase_version":version("ase"),"format":p.suffix.lower()}
    raise ValueError("Reference model must be EMT or EAM.")

def backend_evaluator(backend,path):
    def get(atoms):
        backend.prepare(atoms,path)
        return float(atoms.get_potential_energy())
    return get
def reference_evaluator(calc):
    def get(atoms):
        atoms.calc=calc
        return float(atoms.get_potential_energy())
    return get

def normalized_shape(atoms):
    return np.asarray(atoms.cell.array)/atoms.cell.volume**(1/3)

def reference_conditions(a,b,phase,atoms,s,ref_meta):
    return {"elements":[a,b],"phase":phase,"n_atoms":len(atoms),"n_B":atoms.get_chemical_symbols().count(b),
            "temperature_K":s.temperature_K,"ensemble":s.ensemble,
            "pressure_bar":s.pressure_bar if s.ensemble=="NPT" else None,
            "cell_A":atoms.cell.array.tolist() if s.ensemble=="NVT" else None,
            "normalized_cell_shape":normalized_shape(atoms).tolist(),"swap_probability_nonzero":s.swap_probability>0,
            "reference_model_id":reference_id(ref_meta)}

def check_reference(record,conditions):
    if not isinstance(record,dict) or not record.get("source") or not record.get("partition_convention") or record.get("compatible_classical_partition_function_acknowledged") is not True:
        raise ValueError("Reference source, partition convention and explicit compatible classical partition-function/basin acknowledgement required.")
    if set(conditions)-set(record): raise ValueError("Reference record lacks required thermodynamic conditions.")
    for k,v in conditions.items():
        if isinstance(v,list) and k in ("cell_A","normalized_cell_shape"):
            if not np.allclose(np.asarray(v),np.asarray(record[k]),rtol=1e-7,atol=1e-7): raise ValueError(f"Reference mismatch: {k}")
        elif record[k]!=v: raise ValueError(f"Reference mismatch: {k}")
    f=float(record["free_energy_eV_atom"]); sigma=float(record["sigma_eV_atom"])
    if not np.isfinite([f,sigma]).all() or sigma<0: raise ValueError("Finite reference energy and nonnegative uncertainty required.")
    return f,sigma

def log_acceptance(delta_energy_eV,temperature_K,n_atoms,old_volume,new_volume,pressure_bar=None):
    """Symmetric atom/swap proposal or symmetric log-volume proposal.
    NPT volume moves include N+1 Jacobian because proposal is uniform in log V.
    """
    if pressure_bar is None: return -delta_energy_eV/(KB*temperature_K)
    return -(delta_energy_eV+pressure_bar*(new_volume-old_volume)/BAR_A3_PER_EV)/(KB*temperature_K)+(n_atoms+1)*np.log(new_volume/old_volume)

def sample_window(atoms,target,reference,lam,s,seed):
    rng=np.random.default_rng(seed); at=atoms.copy(); n=len(at)
    e0,e1=reference(at),target(at)
    if not np.isfinite([e0,e1]).all(): raise ValueError("Invalid initial Hamiltonian energies.")
    accepted={"position":0,"volume":0,"swap":0}; attempted=accepted.copy(); rows=[]
    pv=s.volume_move_probability if s.ensemble=="NPT" else 0.
    for step in range(s.burn_steps+s.production_steps):
        trial=at.copy(); u=rng.random(); v0=at.cell.volume
        if u<pv:
            move="volume"; trial.set_cell(at.cell*np.exp(rng.uniform(-s.log_volume_step,s.log_volume_step)/3),scale_atoms=True)
        elif u<pv+s.swap_probability and len(set(at.numbers))==2:
            move="swap"; p,q=np.unique(at.numbers); i=int(rng.choice(np.flatnonzero(at.numbers==p)));j=int(rng.choice(np.flatnonzero(at.numbers==q)))
            trial.numbers[i],trial.numbers[j]=trial.numbers[j],trial.numbers[i]
        else:
            move="position"; i=int(rng.integers(n)); trial.positions[i]+=rng.normal(0,s.displacement_A,3);trial.wrap()
        attempted[move]+=1
        v1=trial.cell.volume
        # Guard numerical pathologies explicitly instead of treating calculator
        # errors as valid rejections; rejected paths are not silently biased.
        if not np.isfinite(v1) or v1<=0: raise RuntimeError("Invalid trial volume.")
        f0,f1=reference(trial),target(trial)
        if not np.isfinite([f0,f1]).all(): raise RuntimeError("Nonfinite trial Hamiltonian energy.")
        de=(1-lam)*(f0-e0)+lam*(f1-e1)
        loga=log_acceptance(de,s.temperature_K,n,v0,v1,s.pressure_bar if move=="volume" else None)
        if np.log(rng.random())<min(0.,loga):
            at=trial;e0,e1=f0,f1;accepted[move]+=1
        if step>=s.burn_steps and (step-s.burn_steps+1)%s.sample_interval==0:
            rows.append({"step":step+1,"delta_energy_eV_atom":(e1-e0)/n,"reference_eV_atom":e0/n,
                         "mace_eV_atom":e1/n,"volume_A3_atom":at.cell.volume/n})
    return pd.DataFrame(rows),at,{"attempted":attempted,"accepted":accepted}

def integrate_windows(windows):
    required={"lambda","replica","delta_energy_eV_atom"}
    if not required<=set(windows.columns) or not np.isfinite(windows.delta_energy_eV_atom).all(): raise ValueError("Invalid TI samples.")
    replica=windows.groupby(["lambda","replica"]).delta_energy_eV_atom.mean().unstack()
    lam=replica.index.to_numpy(float)
    if len(lam)<3 or len(lam)%2!=1 or lam[0]!=0 or lam[-1]!=1 or np.any(np.diff(lam)<=0) or replica.shape[1]<2 or replica.isna().any().any():
        raise ValueError("Every ordered lambda endpoint/window must have all replicas.")
    means=replica.mean(axis=1).to_numpy(); se=replica.std(axis=1,ddof=1).to_numpy()/np.sqrt(replica.shape[1])
    weights=np.zeros(len(lam)); weights[:-1]+=np.diff(lam)/2;weights[1:]+=np.diff(lam)/2
    delta=float(weights@means); stderr=float(np.sqrt(np.sum((weights*se)**2)))
    coarse=float(trapezoid(means[::2],lam[::2])); quadrature=abs(delta-coarse)
    table=pd.DataFrame({"lambda":lam,"mean_delta_eV_atom":means,"replica_standard_error_eV_atom":se,
                        "replicas":replica.shape[1]})
    return table,{"delta_free_energy_eV_atom":delta,"replica_sampling_se_eV_atom":stderr,
                  "coarse_grid_difference_eV_atom":quadrature}

def run_ti(a,b,phase,atoms,model,settings,root,reference_kind="EAM",absolute_reference=None,
           backend_factory=Backend,reference_factory=reference_calculator,progress=None):
    validate_binary(a,b,atoms); validate_settings(settings)
    if model.engine!="MACE" or not 2<=len(atoms)<=256 or not phase.strip(): raise ValueError("MACE target, 2–256 atoms and phase label required.")
    path=run_directory(root)
    backend=backend_factory(model,a,b);calc,ref_meta=reference_factory(reference_kind)
    conditions=reference_conditions(a,b,phase,atoms,settings,ref_meta)
    ref=check_reference(absolute_reference,conditions) if absolute_reference is not None else None
    target=backend_evaluator(backend,path); reference=reference_evaluator(calc)
    atomic_json(path/"request.json",{"settings":asdict(settings),"reference_model":ref_meta,"target_model":backend.provenance,
                                     "reference_conditions":conditions,"absolute_reference":absolute_reference})
    write(path/"initial.extxyz",atoms.copy())
    tables=[]; acceptance=[]
    lambdas=np.linspace(0,1,settings.lambda_count)
    for i,lam in enumerate(lambdas):
        for r in range(settings.replicas):
            if progress: progress(i*settings.replicas+r,len(lambdas)*settings.replicas,f"Lambda {lam:.3f}, replica {r+1}")
            seed=int(np.random.SeedSequence([settings.seed,i,r]).generate_state(1)[0])
            w,final,stats=sample_window(atoms,target,reference,float(lam),settings,seed)
            w=w.assign(**{"lambda":float(lam),"replica":r})
            w.to_csv(path/f"window-{i:03d}-{r:02d}.csv",index=False);write(path/f"final-{i:03d}-{r:02d}.extxyz",final.copy())
            acceptance.append({"lambda":float(lam),"replica":r,"seed":seed,**stats})
            tables.append(w)
    samples=pd.concat(tables,ignore_index=True); samples.to_csv(path/"samples.csv",index=False)
    summary,result=integrate_windows(samples); summary.to_csv(path/"integrand.csv",index=False)
    metadata={"settings":asdict(settings),"reference_model":ref_meta,"target_model":backend.provenance,"reference_conditions":conditions,
              "acceptance":acceptance,**result,"absolute":ref is not None,
              "limitation":"Classical isotropic NPT/NVT Metropolis TI, linear coupling; validate phase/basin, overlaps, finite-size, convergence, autocorrelation and lambda quadrature. Replicate error is not total uncertainty. No quantum, electronic or magnetic corrections."}
    free=None
    if ref is not None:
        f,sigma=ref; kind="gibbs" if settings.ensemble=="NPT" else "helmholtz"
        # Include the declared partition convention in the identity. Mixing
        # independently referenced physical partitions requires user validation.
        target_id=reference_id({"target":backend.provenance,"partition_convention":absolute_reference.get("partition_convention","classical-compatible-v1"),
                                "occupational_swaps":settings.swap_probability>0})
        free=pd.DataFrame([row(a,b,phase,conditions["n_B"]/len(atoms),settings.temperature_K,
              f+result["delta_free_energy_eV_atom"],kind,settings.pressure_bar if kind=="gibbs" else None,target_id,
              "MACE_classical_reference_TI",sigma_eV_atom=max(1e-12,float(np.hypot(sigma,result["replica_sampling_se_eV_atom"]))),
              volume_A3_atom=float(samples[samples["lambda"]==1].volume_A3_atom.mean()),
              quadrature_indicator_eV_atom=result["coarse_grid_difference_eV_atom"])])
        free.to_csv(path/"free_energy.csv",index=False)
    atomic_json(path/"provenance.json",metadata)
    return summary,metadata,path,free

def reference_from_calphy(calphy_directory,atoms,settings,partition_convention,acknowledge=False):
    """Build an explicit EAM reference record from a verified native Calphy report.
    
    The operator must confirm ASE/LAMMPS potential equivalence and identical
    classical ensemble, kinetic/occupational and phase basin conventions.
    """
    if not acknowledge or not isinstance(partition_convention,str) or not partition_convention.strip():
        raise ValueError("Explicit reference equivalence and partition convention required.")
    if settings.ensemble!="NPT":raise ValueError("Calphy Gibbs reports are not fixed-volume Helmholtz references.")
    validate_settings(settings)
    from .calphy import collect_report
    from ase.io import read
    p=Path(calphy_directory);request=json.loads((p/"request.json").read_text())
    table,meta,_=collect_report(p,request)
    a,b=meta["element_A"],meta["element_B"];validate_binary(a,b,atoms)
    _,ref_meta=reference_calculator("EAM")
    if ref_meta["potential_sha256"]!=meta["model"]["potential_sha256"]:
        raise ValueError("ASE EAM file differs from Calphy potential.")
    expected_format=".fs" if meta["model"]["pair_style"]=="eam/fs" else ".alloy"
    if ref_meta["format"]!=expected_format:raise ValueError("ASE EAM format differs from Calphy pair style.")
    original=read(p/"structure.extxyz")
    if len(atoms)!=len(original) or not np.array_equal(atoms.numbers,original.numbers) or not np.allclose(normalized_shape(atoms),normalized_shape(original),rtol=1e-6,atol=1e-6):
        raise ValueError("Calphy and TI must use the same species ordering, size and normalized cell shape.")
    if meta["reference_phase"]=="solid" and settings.swap_probability>0:
        raise ValueError("A Calphy ordered-solid reference does not include occupational swaps.")
    r=table.iloc[0]
    cond=reference_conditions(a,b,meta["phase"],atoms,settings,ref_meta)
    if not np.isclose(r.x_B,cond["n_B"]/cond["n_atoms"],rtol=0,atol=1e-8) or r.temperature_K!=settings.temperature_K or r.pressure_bar!=settings.pressure_bar:
        raise ValueError("Calphy reference composition, pressure or temperature mismatch.")
    return {**cond,"source":f"Calphy verified report SHA256 {meta['report_sha256']}",
            "partition_convention":partition_convention,"compatible_classical_partition_function_acknowledged":True,
            "free_energy_eV_atom":float(r.free_energy_eV_atom),"sigma_eV_atom":float(r.reported_error_eV_atom)}
