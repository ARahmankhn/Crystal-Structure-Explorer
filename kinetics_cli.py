"""Reproducible v0.7 kinetics workflows, including optional real MLIP MD."""
import argparse,json
from pathlib import Path
import pandas as pd
from utils.kinetics.database import KineticDatabase
from utils.kinetics.workflows import run,fitted_tdb
from utils.kinetics.mobility import acquire_md
from utils.atomistics.calculators import ModelSpec


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="task",required=True)
    for task in ("field","precipitation","ttt-cct","mobility","validation","native-material"):
        q=sub.add_parser(task);q.add_argument("--config",required=True);q.add_argument("--out",required=True)
        g=q.add_mutually_exclusive_group();g.add_argument("--tdb");g.add_argument("--fit-model")
        q.add_argument("--kinetics");q.add_argument("--observations")
    q=sub.add_parser("mlip-md");q.add_argument("--structure",required=True);q.add_argument("--out",required=True)
    q.add_argument("--engine",choices=["MACE","CHGNet"],required=True);q.add_argument("--model",required=True)
    q.add_argument("--device",default="cpu");q.add_argument("--temperature",type=float,required=True)
    q.add_argument("--steps",type=int,default=1000);q.add_argument("--dt-fs",type=float,default=1.)
    q.add_argument("--sample-every",type=int,default=10);q.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.task=="mlip-md":
        acquire_md(ModelSpec(a.engine,a.model,a.device),a.structure,a.out,a.temperature,a.steps,a.dt_fs,a.sample_every,a.seed);return
    c=json.loads(Path(a.config).read_text())
    obs=pd.read_csv(a.observations) if a.observations else None
    raw=Path(a.tdb).read_bytes() if a.tdb else None
    if a.fit_model:
        from utils.assessment.fitting import load_fit
        raw=fitted_tdb(load_fit(a.fit_model),c,obs)
    db=KineticDatabase.read(Path(a.kinetics).read_bytes()) if a.kinetics else None
    m,tables=run(a.task,c,raw,db,obs)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    (out/"manifest.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    (out/"config.json").write_text(json.dumps(c,indent=2,allow_nan=False)+"\n")
    if raw:(out/"input.tdb").write_bytes(raw)
    if db is not None:db.table.to_csv(out/"kinetic_input.csv",index=False)
    if obs is not None:obs.to_csv(out/"observations_input.csv",index=False)
    for k,d in tables.items():d.to_csv(out/(k+".csv"),index=False)

if __name__=="__main__":main()
