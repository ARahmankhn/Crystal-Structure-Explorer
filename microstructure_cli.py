"""AlloyPhase v0.6 external OpenPhase transformations and atomistic parameter bridge."""
import argparse
import json
from pathlib import Path
from utils.phasefield import coupling
from utils.phasefield.transformations import SCENARIOS,material_schema,stage_scenario,collect_scenario
from utils.phasefield.openphase import run
from utils.phasefield.handoff import from_fit,linearize,save_handoff
from utils.phasefield.mlip import interface_excess,cubic_elastic
from utils.atomistics.calculators import ModelSpec


def load_json(p):
    return json.loads(Path(p).read_text()) if p else None


def prepare_thermo(mode,config,raw=None,fit=None):
    """Explicit fit domain/pressure checks for all transformation modes."""
    cfg=dict(config)
    if fit is not None:
        from utils.assessment.fitting import tdb_text
        if "elements" in cfg or "pressure" in cfg:
            raise ValueError("Fit supplies its own elements and pressure.")
        raw=tdb_text(fit).encode()
        elements=list(fit.elements);pressure=fit.pressure_bar*1e5
        bounds=fit.temperature_range_K
        query=[cfg["temperature"]] if mode=="grain-growth" else [cfg["t_min"],cfg["t_max"]]
        if mode=="eutectic":query+=cfg["invariant_bracket"]
        if not all(bounds[0]<=t<=bounds[1] for t in query):
            raise ValueError("Temperature outside fitted Gibbs domain.")
    else:
        elements=cfg.pop("elements");pressure=cfg.pop("pressure",101325.)
    if mode=="solidification":
        cfg["pressure_pa"]=pressure
        result=linearize(raw,*elements,**cfg)
    elif mode=="grain-growth":result=coupling.grain_growth(raw,*elements,pressure=pressure,**cfg)
    elif mode=="eutectic":result=coupling.eutectic(raw,*elements,pressure=pressure,**cfg)
    else:
        if elements!=["Ti","Ni"]:raise ValueError("NiTi precipitation requires element A=Ti and B=Ni.")
        result=coupling.precipitation(raw,pressure=pressure,**cfg)
    if fit:
        result[0]["fit_source_sha256"]=fit.source_sha256;result[0]["fit_reference_id"]=fit.reference_id
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    h=sub.add_parser("handoff");h.add_argument("mode",choices=SCENARIOS);src=h.add_mutually_exclusive_group(required=True)
    src.add_argument("--tdb",type=Path);src.add_argument("--fit-model",type=Path)
    h.add_argument("--config",type=Path,required=True);h.add_argument("--out",required=True,type=Path)
    k=sub.add_parser("material-schema");k.add_argument("mode",choices=SCENARIOS)
    s=sub.add_parser("stage");s.add_argument("mode",choices=SCENARIOS);s.add_argument("--template",required=True,type=Path)
    s.add_argument("--out",required=True,type=Path);s.add_argument("--handoff",type=Path);s.add_argument("--material",type=Path)
    s.add_argument("--mlip-report",type=Path);s.add_argument("--elastic-report",type=Path)
    s.add_argument("--steps",type=int,default=10);s.add_argument("--output-every",type=int,default=5);s.add_argument("--threads",type=int,default=1)
    s.add_argument("--grid",type=int);s.add_argument("--dt",type=float);s.add_argument("--temperature-k",type=float);s.add_argument("--confirm",action="store_true")
    r=sub.add_parser("run");r.add_argument("job",type=Path);r.add_argument("--executable");r.add_argument("--timeout",type=int,default=600)
    c=sub.add_parser("collect");c.add_argument("job",type=Path)
    for action in ("interface","elastic"):
        m=sub.add_parser(action);m.add_argument("--engine",choices=["MACE","CHGNet"],required=True)
        m.add_argument("--model",required=True);m.add_argument("--device",choices=["cpu","cuda"],default="cpu")
        m.add_argument("--out",type=Path,required=True)
        if action=="interface":
            m.add_argument("--interface",type=Path,required=True);m.add_argument("--references",type=Path,nargs="+",required=True)
            m.add_argument("--phases",nargs=2,required=True);m.add_argument("--normal-axis",type=int,choices=[0,1,2],required=True)
            m.add_argument("--interface-count",type=int,choices=[1,2],required=True);m.add_argument("--relax",action="store_true")
        else:
            m.add_argument("--structure",type=Path,required=True);m.add_argument("--phase",required=True);m.add_argument("--strain",type=float,default=.003)
    q=p.parse_args()
    if q.action=="handoff":
        from utils.assessment.fitting import load_fit
        meta,table=prepare_thermo(q.mode,load_json(q.config),raw=q.tdb.read_bytes() if q.tdb else None,fit=load_fit(q.fit_model) if q.fit_model else None)
        print(save_handoff(meta,table,q.out))
    elif q.action=="material-schema":print(json.dumps(material_schema(q.mode),indent=2))
    elif q.action=="stage":
        print(stage_scenario(q.mode,q.template,q.out,steps=q.steps,output_every=q.output_every,threads=q.threads,
              dt=q.dt,grid=q.grid,handoff=load_json(q.handoff),material=load_json(q.material),mlip_report=load_json(q.mlip_report),
              elastic_report=load_json(q.elastic_report),temperature_K=q.temperature_k,confirm=q.confirm))
    elif q.action=="run":
        result=run(q.job,q.executable,q.timeout);print(json.dumps(result,indent=2))
        return int(result["status"]!="exited" or result["dt_exceeds_reported_limit"])
    elif q.action=="collect": print(collect_scenario(q.job).to_string(index=False))
    else:
        spec=ModelSpec(q.engine,q.model,q.device)
        if q.action=="interface":result=interface_excess(spec,q.interface,q.references,q.phases,q.normal_axis,q.interface_count,q.out,relax=q.relax)
        else:result=cubic_elastic(spec,q.structure,q.phase,q.out,strain=q.strain)
        print(json.dumps(result,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
