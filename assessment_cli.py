"""v0.4 local/HPC workflows. All outputs have explicit references and provenance."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from ase.io import read
from utils.atomistics.calculators import ModelSpec
from utils.assessment.fitting import fit_gibbs,save_fit,load_fit,tdb_text
from utils.assessment.validation import coefficient_draws,validate_experiment,boundary_bands,exclude_calibration_overlap

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="cmd",required=True)
    f=sub.add_parser("fit"); f.add_argument("csvs",nargs="+"); f.add_argument("--order",type=int,default=1); f.add_argument("--out",required=True)
    for name in ("validate","bands","espei"):
        s=sub.add_parser(name); s.add_argument("model",help="model.json from fit"); s.add_argument("--out",required=True)
        if name in ("validate","espei"): s.add_argument("observations")
        if name in ("validate","bands"):
            s.add_argument("--draws",type=int,default=20); s.add_argument("--seed",type=int,default=42)
            s.add_argument("--posterior",help="Executed ESPEI job directory"); s.add_argument("--burn-fraction",type=float,default=.5)
        if name=="bands":
            s.add_argument("--phases",nargs=2,required=True); s.add_argument("--temperature-count",type=int,default=21); s.add_argument("--composition-count",type=int,default=401)
        if name=="espei":
            s.add_argument("--iterations",type=int,default=200); s.add_argument("--symbols",nargs="+",required=True)
            s.add_argument("--chains-per-parameter",type=int,default=2); s.add_argument("--prior-scale",type=float,default=.01)
            s.add_argument("--execute",action="store_true")
    for name in ("qha","mace-md","native-mace"):
        s=sub.add_parser(name); s.add_argument("--elements",nargs=2,required=True); s.add_argument("--structure",required=True)
        s.add_argument("--root",default="runs/thermodynamics")
        if name!="native-mace": s.add_argument("--model-json",required=True)
        if name=="qha":
            s.add_argument("--phase",required=True); s.add_argument("--temperatures",type=float,nargs="+",required=True)
            s.add_argument("--volume-factors",type=float,nargs="+",default=[.92,.96,1.,1.04,1.08,1.12,1.16])
            s.add_argument("--repeat",type=int,default=2); s.add_argument("--mesh",type=int,default=8)
            s.add_argument("--pressure",type=float,default=1.01325); s.add_argument("--no-relax",action="store_true")
        else:
            s.add_argument("--temperature",type=float,default=600.); s.add_argument("--steps",type=int,default=100)
            if name=="mace-md":
                s.add_argument("--ensemble",choices=["NVE","NVT","NPT"],default="NVT"); s.add_argument("--pressure",type=float,default=1.01325)
                s.add_argument("--timestep",type=float,default=.001); s.add_argument("--sample-interval",type=int,default=10)
            else: s.add_argument("--mode",choices=["mace","mliap"],default="mace")
    a=p.parse_args()
    if a.cmd=="fit":
        f=fit_gibbs(pd.concat([pd.read_csv(file) for file in a.csvs],ignore_index=True),a.order)
        out=Path(a.out); out.mkdir(parents=True,exist_ok=False); save_fit(f,out); print(f.diagnostics.to_string(index=False)); return
    if a.cmd in ("validate","bands","espei"):
        f=load_fit(Path(a.model))
        if a.cmd=="espei":
            from utils.assessment.espei_bridge import stage_espei,execute_espei
            path=stage_espei(f,pd.read_csv(a.observations),Path(a.out),a.iterations,a.symbols,a.chains_per_parameter,a.prior_scale)
            if a.execute: execute_espei(path)
            print(path); return
        if a.posterior:
            from utils.assessment.espei_bridge import posterior_model
            f,draws,meta=posterior_model(f,Path(a.posterior),a.draws,a.burn_fraction,a.seed)
        else: draws=coefficient_draws(f,a.draws,a.seed); meta={"method":"Gaussian regression covariance"}
        if a.cmd=="validate":
            data=pd.read_csv(a.observations)
            if a.posterior: exclude_calibration_overlap(data,pd.read_csv(Path(a.posterior)/"calibration.csv"))
            result,summary=validate_experiment(f,data,draws)
        else:
            if not 2<=a.temperature_count<=201: p.error("Temperature count must be 2–201")
            result=boundary_bands(f,*a.phases,np.linspace(*f.temperature_range_K,a.temperature_count),draws,a.composition_count)
        out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
        result.to_csv(out/("validation.csv" if a.cmd=="validate" else "boundary_bands.csv"),index=False)
        if a.cmd=="validate": summary.to_csv(out/"summary.csv",index=False); print(summary.to_string(index=False))
        (out/"nominal.tdb").write_text(tdb_text(f)); (out/"sampling.json").write_text(json.dumps({**meta,"seed":a.seed,"draws":a.draws,"source_sha256":f.source_sha256},indent=2))
        return
    atoms=read(a.structure)
    if a.cmd=="native-mace":
        from utils.thermodynamics.mace_lammps import stage_native_mace
        print(stage_native_mace(*a.elements,atoms,a.root,a.temperature,a.steps,a.mode)); return
    model=ModelSpec(**json.loads(Path(a.model_json).read_text()))
    if a.cmd=="qha":
        from utils.thermodynamics.qha import qha_free_energy
        result=qha_free_energy(*a.elements,a.phase,atoms,model,a.temperatures,a.root,a.pressure,a.volume_factors,a.repeat,a.mesh,relax_positions=not a.no_relax)
    else:
        from utils.thermodynamics.mace_lammps import run_mace_md
        result=run_mace_md(*a.elements,atoms,model,a.root,a.temperature,a.steps,a.timestep,a.ensemble,a.pressure,sample_interval=a.sample_interval)
    print(result[0].to_string(index=False)); print(f"Artifacts: {result[2]}")
if __name__=="__main__": main()
