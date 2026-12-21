"""Prepare thermodynamic handoffs and isolated OpenPhase pilot jobs."""
import argparse
import json
from pathlib import Path
from utils.phasefield.handoff import linearize,from_fit,save_handoff
from utils.phasefield.openphase import stage,run,collect


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    h=sub.add_parser("handoff",help="Export checked equilibrium tie-lines and local linear model")
    source=h.add_mutually_exclusive_group(required=True)
    source.add_argument("--tdb",type=Path); source.add_argument("--fit-model",type=Path)
    h.add_argument("--elements",nargs=2,metavar=("A","B"))
    h.add_argument("--liquid",required=True);h.add_argument("--solid",required=True)
    h.add_argument("--bulk-x-b",type=float,required=True)
    h.add_argument("--t-min",type=float,required=True);h.add_argument("--t-max",type=float,required=True)
    h.add_argument("--pressure-pa",type=float,default=None)
    h.add_argument("--points",type=int,default=9);h.add_argument("--max-error",type=float,default=.002)
    h.add_argument("--out",type=Path,required=True)
    s=sub.add_parser("stage",help="Use the pinned upstream template; does not execute anything")
    s.add_argument("--template",type=Path,required=True);s.add_argument("--out",type=Path,required=True)
    s.add_argument("--steps",type=int,default=20);s.add_argument("--output-every",type=int,default=10)
    s.add_argument("--threads",type=int,default=1);s.add_argument("--dt",type=float,default=5e-5)
    s.add_argument("--handoff",type=Path);s.add_argument("--material",type=Path)
    s.add_argument("--initial-k",type=float);s.add_argument("--cooling-k-s",type=float,default=0.)
    s.add_argument("--confirm-adaptation",action="store_true")
    r=sub.add_parser("run",help="Local/HPC serial invocation of operator-owned native executable")
    r.add_argument("job",type=Path);r.add_argument("--executable");r.add_argument("--timeout",type=int,default=600)
    c=sub.add_parser("collect",help="Extract spatial field means from supported VTS outputs")
    c.add_argument("job",type=Path)
    q=p.parse_args()
    if q.action=="handoff":
        args=(q.liquid,q.solid,q.bulk_x_b,q.t_min,q.t_max)
        kw={"points":q.points,"max_error":q.max_error}
        if q.fit_model:
            from utils.assessment.fitting import load_fit
            if q.elements or q.pressure_pa is not None: p.error("Fit supplies its own elements and fixed pressure.")
            meta,table=from_fit(load_fit(q.fit_model),*args,**kw)
        else:
            if not q.elements: p.error("--tdb requires --elements A B.")
            meta,table=linearize(q.tdb.read_bytes(),*q.elements,*args,
                                 pressure_pa=101325. if q.pressure_pa is None else q.pressure_pa,**kw)
        print(save_handoff(meta,table,q.out))
        print(json.dumps(meta["openphase"],indent=2))
    elif q.action=="stage":
        print(stage(q.template,q.out,steps=q.steps,output_every=q.output_every,threads=q.threads,dt=q.dt,
                    handoff=json.loads(q.handoff.read_text()) if q.handoff else None,
                    material=json.loads(q.material.read_text()) if q.material else None,
                    initial_K=q.initial_k,cooling_K_s=q.cooling_k_s,confirm_adaptation=q.confirm_adaptation))
    elif q.action=="run":
        result=run(q.job,q.executable,q.timeout)
        print(json.dumps(result,indent=2))
        if result["status"]!="exited" or result["dt_exceeds_reported_limit"]: return 1
    else:
        print(collect(q.job).to_string(index=False))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
