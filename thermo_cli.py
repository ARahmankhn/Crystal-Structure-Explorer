"""Local/HPC CLI for the finite-temperature integrations."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ase.io import read
from utils.atomistics.calculators import ModelSpec
from utils.thermodynamics.envelope import phase_map,validate_samples,temperature_range

def model_file(filename):
    return ModelSpec(**json.loads(Path(filename).read_text()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    def common(name,structure=False,model=False):
        s=sub.add_parser(name)
        s.add_argument("--elements",nargs=2,required=True,metavar=("A","B"))
        s.add_argument("--phase",required=True)
        s.add_argument("--root",default="runs/thermodynamics")
        if structure: s.add_argument("--structure",required=True,help="Ordered periodic ASE-readable CIF or extxyz")
        if model: s.add_argument("--model-json",required=True,help="JSON ModelSpec settings")
        return s
    ph=common("phonopy",True,True)
    ph.add_argument("--temperatures",type=float,nargs="+",required=True)
    ph.add_argument("--repeat",type=int,default=2)
    ph.add_argument("--mesh",type=int,default=12)
    ph.add_argument("--displacement",type=float,default=.01)
    ce=common("icet",False,True)
    ce.add_argument("--prototype",choices=["FCC","BCC","HCP"],default="FCC")
    ce.add_argument("--temperatures",type=float,nargs="+",required=True)
    ce.add_argument("--compositions",type=float,nargs="+",default=[0,.25,.5,.75,1])
    ce.add_argument("--scale",type=float,default=1.)
    ce.add_argument("--training-repeat",type=int,default=3)
    ce.add_argument("--n-train",type=int,default=24)
    ce.add_argument("--mc-repeat",type=int,default=4)
    ce.add_argument("--burn",type=int,default=30)
    ce.add_argument("--production",type=int,default=100)
    ce.add_argument("--replicas",type=int,default=2)
    ce.add_argument("--beta-steps",type=int,default=12)
    ce.add_argument("--seed",type=int,default=42)
    ca=common("calphy",True)
    ca.add_argument("--reference-phase",choices=["solid","liquid"],required=True)
    ca.add_argument("--temperature",type=int,required=True)
    ca.add_argument("--pressure",type=float,default=0.)
    ca.add_argument("--repeat",type=int,default=3)
    ca.add_argument("--equil",type=int,default=25000)
    ca.add_argument("--switch",type=int,default=50000)
    ca.add_argument("--iterations",type=int,default=3)
    ca.add_argument("--seed",type=int,default=42)
    ca.add_argument("--execute",action="store_true")
    batch=sub.add_parser("calphy-grid",help="Stage or run an explicit pressure/phase/composition/temperature grid")
    batch.add_argument("--manifest",required=True)
    batch.add_argument("--root",default="runs/thermodynamics")
    batch.add_argument("--execute",action="store_true")
    co=sub.add_parser("collect",help="Collect a completed staged Calphy job")
    co.add_argument("job")
    em=sub.add_parser("map")
    em.add_argument("csvs",nargs="+")
    em.add_argument("--out",required=True)
    em.add_argument("--temperature-count",type=int,default=51)
    em.add_argument("--composition-count",type=int,default=101)
    a=p.parse_args()
    if a.command=="map":
        data=validate_samples(pd.concat([pd.read_csv(f) for f in a.csvs],ignore_index=True))
        lo,hi=temperature_range(data)
        if not 2<=a.temperature_count<=101: p.error("--temperature-count must be 2–101")
        grid,ties,nodes=phase_map(data,np.linspace(lo,hi,a.temperature_count),a.composition_count)
        out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
        for name,table in [("phase_map",grid),("tie_lines",ties),("free_energy_nodes",nodes)]:
            table.to_csv(out/(name+".csv"),index=False)
        print(f"{data.kind.iloc[0]} sampled map: {out}"); return
    if a.command=="calphy-grid":
        from utils.thermodynamics.calphy import run_calphy_grid
        path=run_calphy_grid(json.loads(Path(a.manifest).read_text()),a.root,a.execute,progress=lambda i,n,m:print(f"{i+1}/{n}: {m}",flush=True))
        print(f"Grid artifacts: {path}"); return
    if a.command=="collect":
        from utils.thermodynamics.calphy import collect_report
        job=Path(a.job)
        result=collect_report(job,json.loads((job/"request.json").read_text()))
    elif a.command=="phonopy":
        from utils.thermodynamics.phonons import harmonic_free_energy
        result=harmonic_free_energy(*a.elements,a.phase,read(a.structure),model_file(a.model_json),a.temperatures,a.root,a.repeat,a.mesh,a.displacement)
    elif a.command=="icet":
        from utils.thermodynamics.configurational import configurational_free_energy
        result=configurational_free_energy(*a.elements,a.phase,a.prototype,model_file(a.model_json),a.temperatures,a.root,
            scale=a.scale,training_repeat=a.training_repeat,n_train=a.n_train,mc_repeat=a.mc_repeat,compositions=a.compositions,
            burn_sweeps=a.burn,production_sweeps=a.production,replicas=a.replicas,beta_steps=a.beta_steps,seed=a.seed)
    else:
        from utils.thermodynamics.calphy import stage_calphy,execute_calphy
        if not 1<=a.repeat<=8: p.error("--repeat must be 1–8")
        job,meta=stage_calphy(*a.elements,a.phase,read(a.structure).repeat((a.repeat,)*3),a.temperature,a.pressure,
            a.reference_phase,a.root,a.equil,a.switch,a.iterations,a.seed)
        print(f"Staged: {job}",flush=True)
        if not a.execute: return
        result=execute_calphy(job,meta)
    print(result[0].to_string(index=False))
    print(f"Artifacts: {result[2]}")

if __name__=="__main__": main()
