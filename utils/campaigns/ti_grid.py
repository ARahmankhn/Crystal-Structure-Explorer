"""Explicit, immutable TI state grid with independently restartable state jobs."""
from pathlib import Path
from dataclasses import asdict
import json,uuid,traceback
import numpy as np
import pandas as pd
from ase.io import read,write
from utils.atomistics.calculators import ModelSpec,validate_model,Backend
from utils.thermodynamics.common import validate_binary
from utils.thermodynamics.mace_ti import TISettings,validate_settings,run_ti,reference_calculator
from utils.thermodynamics.envelope import validate_samples
from .campaign import atomic_json,file_hash,canonical,digest,task_lock

def create_ti_grid(manifest,root):
    a,b=manifest["elements"]; model=ModelSpec(**manifest["model"]);validate_model(model)
    if model.engine!="MACE": raise ValueError("TI target must be MACE.")
    states=manifest["states"]
    if not 1<=len(states)<=500: raise ValueError("Use 1–500 explicit TI states.")
    prepared=[]; keys=set()
    for s in states:
        atoms=read(s["structure"]);validate_binary(a,b,atoms)
        if not 2<=len(atoms)<=256 or not s["phase"].strip(): raise ValueError("Invalid TI structure/phase.")
        setting=TISettings(**{**manifest.get("settings",{}),**s.get("settings",{})});validate_settings(setting)
        kind=s.get("reference",manifest.get("reference","EAM"))
        if kind not in ("EAM","EMT"):raise ValueError("Unsupported reference potential.")
        absolute=s.get("absolute_reference")
        if absolute is not None and not isinstance(absolute,dict):raise ValueError("Embed reference record as JSON object.")
        key=(s["phase"],atoms.get_chemical_symbols().count(b)/len(atoms),setting.temperature_K,setting.ensemble,setting.pressure_bar if setting.ensemble=="NPT" else None)
        if key in keys:raise ValueError("Duplicate phase/composition/temperature/ensemble/pressure state; use internal replicas.")
        keys.add(key);prepared.append((atoms,s["phase"],setting,kind,absolute))
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False);(root/"structures").mkdir();(root/"tasks").mkdir()
    tasks=[]
    for i,(atoms,phase,setting,kind,absolute) in enumerate(prepared):
        f=f"structures/{i:04d}.extxyz";write(root/f,atoms.copy())
        t={"index":i,"file":f,"sha256":file_hash(root/f),"phase":phase,"x_B":atoms.get_chemical_symbols().count(b)/len(atoms),
           "settings":asdict(setting),"reference":kind,"absolute_reference":absolute}
        t["id"]=digest(canonical(t))[:24];tasks.append(t)
    atomic_json(root/"manifest.json",{"schema":"ti-grid-v1","elements":[a,b],"model":asdict(model),"tasks":tasks})
    (root/"manifest.sha256").write_text(file_hash(root/"manifest.json")+"\n")
    return root

def load_ti_grid(root):
    root=Path(root).resolve()
    if file_hash(root/"manifest.json")!=(root/"manifest.sha256").read_text().strip():raise ValueError("TI manifest checksum mismatch.")
    m=json.loads((root/"manifest.json").read_text())
    if m["schema"]!="ti-grid-v1":raise ValueError("Not a TI grid.")
    return root,m

def run_ti_task(root,index,retry=False,backend_factory=Backend,reference_factory=reference_calculator):
    root,m=load_ti_grid(root)
    if not isinstance(index,int) or not 0<=index<len(m["tasks"]):raise ValueError("Invalid TI task index.")
    t=m["tasks"][index];p=root/"tasks"/t["id"];p.mkdir(parents=True,exist_ok=True)
    if file_hash(root/t["file"])!=t["sha256"]:raise ValueError("TI structure checksum mismatch.")
    with task_lock(p/"worker.lock") as own:
        if not own:return {"task":index,"status":"busy"}
        result_path=p/"result.json"
        if result_path.exists():
            r=json.loads(result_path.read_text())
            if r["status"]=="ok" or not retry:return r
        attempt=p/("attempt-"+uuid.uuid4().hex);attempt.mkdir()
        r={"task":index,"task_id":t["id"],"manifest_sha256":file_hash(root/"manifest.json"),"status":"failed"}
        try:
            _,meta,path,free=run_ti(*m["elements"],t["phase"],read(root/t["file"]),ModelSpec(**m["model"]),TISettings(**t["settings"]),attempt,
                       t["reference"],t["absolute_reference"],backend_factory,reference_factory)
            r.update(status="ok",path=str(path.relative_to(root)),delta_free_energy_eV_atom=meta["delta_free_energy_eV_atom"],
                    absolute=free is not None,provenance_sha256=file_hash(path/"provenance.json"))
            if free is not None:r["free_energy_sha256"]=file_hash(path/"free_energy.csv")
        except Exception as exc:
            r["message"]=f"{type(exc).__name__}: {exc}";(attempt/"error.log").write_text(traceback.format_exc())
        atomic_json(result_path,r);return r

def collect_ti_grid(root,export=False):
    root,m=load_ti_grid(root); records=[]; samples=[]
    for t in m["tasks"]:
        p=root/"tasks"/t["id"]/"result.json"
        r=json.loads(p.read_text()) if p.exists() else {"task":t["index"],"status":"pending_or_interrupted"}
        if p.exists():
            if r["task_id"]!=t["id"] or r["manifest_sha256"]!=file_hash(root/"manifest.json"):raise ValueError("TI result mismatch.")
            if r["status"]=="ok":
                if file_hash(root/r["path"]/"provenance.json")!=r["provenance_sha256"]:raise ValueError("TI provenance checksum mismatch.")
                if r["absolute"]:
                    f=root/r["path"]/"free_energy.csv"
                    if file_hash(f)!=r["free_energy_sha256"]:raise ValueError("TI free energy checksum mismatch.")
                    samples.append(pd.read_csv(f))
        records.append({**r,"phase":t["phase"],"x_B":t["x_B"],"temperature_K":t["settings"]["temperature_K"]})
    table=pd.DataFrame(records);complete=len(samples)==len(m["tasks"])
    combined=None
    if complete:
        combined=validate_samples(pd.concat(samples,ignore_index=True))
        if combined.kind.iloc[0]!="gibbs":combined=None
    if export:
        table.to_csv(root/"ti_grid_status.csv",index=False)
        # Never publish partial or fixed-volume data as a predictive Gibbs grid.
        out=root/"gibbs_grid.csv"
        if combined is not None:combined.to_csv(out,index=False)
        else:out.unlink(missing_ok=True)
    return table,combined
