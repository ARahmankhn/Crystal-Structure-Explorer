"""High-throughput SQS, calculation, acquisition, thermodynamic integration and HPC CLI."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import pandas as pd
from ase.io import read
from utils.atomistics.calculators import ModelSpec
from utils.atomistics.runner import RelaxSpec
from utils.campaigns.sqs import generate_sqs_grid
from utils.campaigns.campaign import create_campaign,run_task,run_local,collect,load_campaign
from utils.campaigns.active import rank_candidates
from utils.campaigns.hpc import stage_hpc

def load_json(path): return json.loads(Path(path).read_text())

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("create");s.add_argument("--elements",nargs=2,required=True)
    s.add_argument("--prototypes",nargs="+",default=["FCC","BCC"]);s.add_argument("--compositions",nargs="+",type=float,default=[.25,.5,.75])
    s.add_argument("--repeat",type=int,default=3);s.add_argument("--shells",type=int,default=3)
    s.add_argument("--steps",type=int,default=3000);s.add_argument("--seeds",type=int,default=2);s.add_argument("--seed",type=int,default=42)
    s.add_argument("--models-json",required=True,help="JSON list of ModelSpec dictionaries");s.add_argument("--relax-json")
    s.add_argument("--no-ordered",action="store_true");s.add_argument("--out",required=True)
    for name in ("worker","run","collect","acquire","hpc"):
        s=sub.add_parser(name);s.add_argument("campaign")
        if name=="worker":s.add_argument("--index",required=True,type=int)
        if name=="run":s.add_argument("--indices",nargs="+",type=int);s.add_argument("--model-index",type=int)
        if name in ("worker","run","hpc"):s.add_argument("--retry",action="store_true")
        if name=="acquire":
            s.add_argument("--dft-model-index",type=int,required=True);s.add_argument("--budget",type=int,default=10);s.add_argument("--out",required=True)
        if name=="hpc":
            s.add_argument("--out",required=True);s.add_argument("--scheduler",choices=["slurm","pbs"],default="slurm");s.add_argument("--indices",nargs="+",type=int)
            s.add_argument("--cpus",type=int,default=4);s.add_argument("--memory-gb",type=int,default=8);s.add_argument("--walltime",default="02:00:00")
            s.add_argument("--mpi-ranks",type=int,default=1);s.add_argument("--concurrency",type=int,default=4);s.add_argument("--gpus",type=int,default=0);s.add_argument("--queue");s.add_argument("--repo-dir");s.add_argument("--python",default="python")
    s=sub.add_parser("ti");s.add_argument("--elements",nargs=2,required=True);s.add_argument("--phase",required=True);s.add_argument("--structure",required=True)
    s.add_argument("--model-json",required=True);s.add_argument("--settings-json",required=True);s.add_argument("--reference",choices=["EAM","EMT"],default="EAM")
    s.add_argument("--absolute-reference-json");s.add_argument("--root",default="runs/ti")
    s=sub.add_parser("ti-reference");s.add_argument("calphy_directory");s.add_argument("--structure",required=True);s.add_argument("--settings-json",required=True)
    s.add_argument("--partition-convention",required=True);s.add_argument("--acknowledge-equivalent-reference",action="store_true");s.add_argument("--out",required=True)
    s=sub.add_parser("ti-grid");s.add_argument("manifest");s.add_argument("--out",required=True)
    s=sub.add_parser("ti-worker");s.add_argument("campaign");s.add_argument("--index",type=int,required=True);s.add_argument("--retry",action="store_true")
    s=sub.add_parser("ti-collect");s.add_argument("campaign")
    s=sub.add_parser("predict");s.add_argument("free_energy_csvs",nargs="+");s.add_argument("--out",required=True);s.add_argument("--order",type=int,default=1)
    s.add_argument("--temperature-count",type=int,default=31);s.add_argument("--composition-count",type=int,default=51)
    s.add_argument("--acknowledge-complete-gibbs",action="store_true")
    a=p.parse_args(argv)
    if a.cmd=="create":
        candidates,diag=generate_sqs_grid(*a.elements,a.prototypes,a.compositions,a.repeat,a.shells,a.steps,a.seeds,a.seed,not a.no_ordered)
        models=[ModelSpec(**m) for m in load_json(a.models_json)]
        relax=RelaxSpec(**load_json(a.relax_json)) if a.relax_json else RelaxSpec(mode="single-point")
        root=create_campaign(a.out,*a.elements,candidates,models,relax,diag)
        print(f"{len(candidates)} structures, {len(candidates)*len(models)} tasks: {root}");return 0
    if a.cmd=="worker":
        r=run_task(a.campaign,a.index,a.retry)
        print(json.dumps(r,indent=2));return 0 if r["status"]=="ok" else 1
    if a.cmd=="run":
        _,m=load_campaign(a.campaign)
        indices=a.indices if a.indices is not None else [t["index"] for t in m["tasks"] if a.model_index is None or t["model_index"]==a.model_index]
        if a.model_index is not None and a.indices is not None:p.error("Use --indices or --model-index, not both.")
        results=run_local(a.campaign,indices,a.retry);print(pd.DataFrame(results).drop(columns=["model_provenance"],errors="ignore").to_string(index=False))
        return 0 if results and all(r["status"]=="ok" for r in results) else 1
    if a.cmd=="collect":
        table,hulls=collect(a.campaign,True);print(table.groupby(["model_index","status"]).size().to_string());return 0
    if a.cmd=="acquire":
        df=rank_candidates(a.campaign,a.dft_model_index,a.budget);df.to_csv(a.out,index=False);print(df.to_string(index=False));return 0
    if a.cmd=="hpc":
        print(stage_hpc(a.campaign,a.out,a.scheduler,a.indices,a.cpus,a.walltime,a.memory_gb,a.concurrency,a.gpus,a.queue,a.repo_dir,a.python,a.retry,a.mpi_ranks));return 0
    if a.cmd=="ti":
        from utils.thermodynamics.mace_ti import run_ti,TISettings
        table,meta,path,free=run_ti(*a.elements,a.phase,read(a.structure),ModelSpec(**load_json(a.model_json)),TISettings(**load_json(a.settings_json)),a.root,a.reference,
             load_json(a.absolute_reference_json) if a.absolute_reference_json else None,progress=lambda i,n,m:print(f"{i+1}/{n}: {m}",flush=True))
        print(table.to_string(index=False));print(json.dumps({k:v for k,v in meta.items() if k not in ("acceptance",)},indent=2));print(path);return 0
    if a.cmd=="ti-reference":
        from utils.thermodynamics.mace_ti import reference_from_calphy,TISettings
        r=reference_from_calphy(a.calphy_directory,read(a.structure),TISettings(**load_json(a.settings_json)),a.partition_convention,a.acknowledge_equivalent_reference)
        Path(a.out).write_text(json.dumps(r,indent=2));print(a.out);return 0
    if a.cmd in ("ti-grid","ti-worker","ti-collect"):
        from utils.campaigns.ti_grid import create_ti_grid,run_ti_task,collect_ti_grid
        if a.cmd=="ti-grid":print(create_ti_grid(load_json(a.manifest),a.out));return 0
        if a.cmd=="ti-worker":
            r=run_ti_task(a.campaign,a.index,a.retry);print(json.dumps(r,indent=2));return 0 if r["status"]=="ok" else 1
        table,combined=collect_ti_grid(a.campaign,True);print(table.to_string(index=False))
        print("Complete Gibbs grid exported." if combined is not None else "No complete compatible Gibbs grid exported.")
        return 0
    if a.cmd=="predict":
        if not a.acknowledge_complete_gibbs:p.error("Acknowledge complete compatible Gibbs samples and candidate phase coverage.")
        from utils.campaigns.predict import predict
        result,fit,path=predict(pd.concat([pd.read_csv(f) for f in a.free_energy_csvs],ignore_index=True),a.out,a.order,a.temperature_count,a.composition_count)
        print(f"Gibbs fit and candidate-limited equilibrium: {path}");return 0
if __name__=="__main__":sys.exit(main())
