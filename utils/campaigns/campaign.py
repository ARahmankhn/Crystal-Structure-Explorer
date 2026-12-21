"""Immutable manifest + independently restartable calculation tasks.

Each task writes its own result atomically; no shared writable global table.
Run workers on a filesystem supporting POSIX advisory locks.
"""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
from contextlib import contextmanager
import json,os,time,uuid,traceback
import numpy as np
import pandas as pd
from ase.io import read,write
from utils.atomistics.calculators import Backend,ModelSpec,validate_model
from utils.atomistics.runner import RelaxSpec,run_batch
from utils.atomistics.structures import Candidate,validate_candidate
from utils.atomistics.hull import formation_hull
from utils.thermodynamics.common import reference_id

def digest(data): return sha256(data).hexdigest()
def canonical(value): return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def atomic_json(path,value):
    path=Path(path); tmp=path.with_name("."+path.name+"."+uuid.uuid4().hex)
    tmp.write_bytes(canonical(value)); os.replace(tmp,path)

def file_hash(path): return digest(Path(path).read_bytes())

def create_campaign(root,a,b,candidates,models,relax=RelaxSpec(mode="single-point"),diagnostics=None):
    if not 1<=len(candidates)<=500 or not 1<=len(models)<=12 or len(candidates)*len(models)>3000:
        raise ValueError("Campaign limits: 1–500 structures, 1–12 models, at most 3000 tasks.")
    if a==b or len(set(c.name for c in candidates))!=len(candidates): raise ValueError("Distinct elements and unique candidate labels required.")
    if relax.mode not in ("single-point","positions","cell+positions") or not 1<=relax.max_steps<=1000 or min(relax.fmax_eV_A,relax.stress_tol_eV_A3)<=0 or not np.isfinite([relax.fmax_eV_A,relax.stress_tol_eV_A3]).all(): raise ValueError("Invalid relaxation settings.")
    if len(set(canonical(asdict(m)) for m in models))!=len(models): raise ValueError("Duplicate model settings.")
    for m in models: validate_model(m)
    for c in candidates: validate_candidate(c,a,b)
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=False); (root/"structures").mkdir(); (root/"tasks").mkdir()
    structures=[]
    for i,c in enumerate(candidates):
        fname=f"structures/{i:04d}.extxyz"; p=root/fname
        write(p,c.atoms.copy(),format="extxyz")
        structures.append({"index":i,"candidate":c.name,"prototype":c.prototype,"file":fname,"sha256":file_hash(p),
                           "n_atoms":len(c.atoms),"n_B":c.atoms.get_chemical_symbols().count(b),"diagnostics":(diagnostics or {}).get(c.name,{})})
    settings=[asdict(m) for m in models]; tasks=[]
    for index,s in enumerate(structures):
        for mi,m in enumerate(settings):
            payload={"structure_sha256":s["sha256"],"structure_index":index,"model":m,"relaxation":asdict(relax),"elements":[a,b]}
            tasks.append({"index":len(tasks),"id":digest(canonical(payload))[:24],"structure_index":index,"model_index":mi})
    manifest={"schema":1,"elements":[a,b],"structures":structures,"models":settings,"relaxation":asdict(relax),"tasks":tasks}
    atomic_json(root/"manifest.json",manifest); (root/"manifest.sha256").write_text(file_hash(root/"manifest.json")+"\n")
    return root

def load_campaign(root,check_structures=False):
    root=Path(root).resolve()
    if file_hash(root/"manifest.json")!=(root/"manifest.sha256").read_text().strip(): raise ValueError("Manifest checksum mismatch; do not edit an existing campaign.")
    m=json.loads((root/"manifest.json").read_text())
    if m.get("schema")!=1: raise ValueError("Unsupported campaign schema.")
    if check_structures:
        for s in m["structures"]:
            if file_hash(root/s["file"])!=s["sha256"]: raise ValueError("Structure checksum mismatch.")
    return root,m

@contextmanager
def task_lock(path):
    # POSIX advisory lock is released by the OS after process exit/preemption.
    # On Windows, use the Linux/WSL worker as documented.
    import fcntl
    with path.open("a+") as handle:
        try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: yield False; return
        try: yield True
        finally: fcntl.flock(handle,fcntl.LOCK_UN)

def task_directory(root,task): return root/"tasks"/task["id"]

def run_task(root,index,retry=False,backend_factory=Backend):
    root,m=load_campaign(root)
    if not isinstance(index,int) or not 0<=index<len(m["tasks"]): raise ValueError("Task index outside manifest.")
    t=m["tasks"][index]; s=m["structures"][t["structure_index"]]
    if file_hash(root/s["file"])!=s["sha256"]: raise ValueError("Structure checksum mismatch.")
    path=task_directory(root,t); path.mkdir(parents=True,exist_ok=True)
    with task_lock(path/"worker.lock") as own:
        if not own: return {"status":"busy","task":index}
        result_path=path/"result.json"
        if result_path.exists():
            previous=json.loads(result_path.read_text())
            if previous["status"]=="ok" or not retry: return previous
        # Each attempt creates an audit directory. An interrupted run leaves no
        # final result; a new worker can safely recompute after lock release.
        atomic_json(path/"running.json",{"task":index,"pid":os.getpid(),"started_unix":time.time()})
        attempt=path/("attempt-"+uuid.uuid4().hex);attempt.mkdir()
        result={"task":index,"task_id":t["id"],"model_index":t["model_index"],"candidate":s["candidate"],"prototype":s["prototype"],
                "n_atoms":s["n_atoms"],"n_B":s["n_B"],"x_B":s["n_B"]/s["n_atoms"],"status":"failed","attempt":attempt.name,
                "manifest_sha256":file_hash(root/"manifest.json"),"input_sha256":s["sha256"]}
        try:
            c=Candidate(s["candidate"],s["prototype"],read(root/s["file"]))
            r=run_batch(*m["elements"],[c],ModelSpec(**m["models"][t["model_index"]]),RelaxSpec(**m["relaxation"]),attempt,backend_factory=backend_factory)
            record=r.table.iloc[0].to_dict()
            result.update({k:v for k,v in record.items() if k not in ("artifact","formation_eV_atom","above_hull_eV_atom","on_sampled_hull")})
            result["model_provenance"]=r.provenance["model"]
            result["reference_id"]=reference_id(r.provenance["model"])
            final=r.directory/record["artifact"]/"final.extxyz"
            if final.is_file(): result["final_structure"]=str(final.relative_to(root));result["final_sha256"]=file_hash(final)
        except Exception as e:
            result.update(status="failed",message=f"{type(e).__name__}: {e}")
            (attempt/"error.log").write_text(traceback.format_exc())
        # JSON null rather than invalid floating-point NaN for failed results.
        result={k:(None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v.item() if isinstance(v,np.generic) else v) for k,v in result.items()}
        atomic_json(result_path,result);(path/"running.json").unlink(missing_ok=True)
        return result

def run_local(root,indices=None,retry=False,backend_factory=Backend):
    root,m=load_campaign(root)
    indices=range(len(m["tasks"])) if indices is None else indices
    return [run_task(root,int(i),retry,backend_factory) for i in indices]

def collect(root,export=False):
    root,m=load_campaign(root); records=[]; sha=file_hash(root/"manifest.json")
    for t in m["tasks"]:
        s=m["structures"][t["structure_index"]]; d=task_directory(root,t); p=d/"result.json"
        if p.is_file():
            r=json.loads(p.read_text())
            if r["manifest_sha256"]!=sha or r["task_id"]!=t["id"] or r["input_sha256"]!=s["sha256"]: raise ValueError("Task result does not belong to manifest.")
            if "final_structure" in r and file_hash(root/r["final_structure"])!=r["final_sha256"]: raise ValueError("Final structure checksum mismatch.")
            records.append(r)
        else: records.append({"task":t["index"],"task_id":t["id"],"model_index":t["model_index"],"candidate":s["candidate"],"prototype":s["prototype"],
                              "n_atoms":s["n_atoms"],"n_B":s["n_B"],"x_B":s["n_B"]/s["n_atoms"],"status":"pending_or_interrupted","energy_eV_atom":np.nan})
    table=pd.DataFrame(records)
    if "energy_eV_atom" not in table: table["energy_eV_atom"]=np.nan
    hulls={}
    for mi,g in table.groupby("model_index"):
        good=g[g.status=="ok"]
        if len(good) and good.reference_id.nunique()!=1: raise ValueError(f"Model {mi} changed actual checkpoint/provenance during campaign; cannot mix references.")
        detail,hull,refs,complete=formation_hull(g.to_dict("records"))
        hulls[int(mi)]={"table":detail,"hull":hull,"references":refs,"complete":complete}
    if export:
        table.drop(columns=["model_provenance"],errors="ignore").to_csv(root/"campaign_results.csv",index=False)
        for mi,info in hulls.items():
            info["table"].drop(columns=["model_provenance"],errors="ignore").to_csv(root/f"model-{mi}-energies.csv",index=False)
            info["hull"].to_csv(root/f"model-{mi}-hull.csv",index=False)
    return table,hulls
