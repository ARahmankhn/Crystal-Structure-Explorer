"""Sequential, auditable local calculations using a shared calculator convention."""
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4
import json, math, zipfile
from hashlib import sha256
import numpy as np
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from ase.io import write
from .calculators import Backend
from .hull import formation_hull
from .structures import validate_candidate

@dataclass(frozen=True)
class RelaxSpec:
    mode: str="cell+positions"
    fmax_eV_A: float=.05
    stress_tol_eV_A3: float=.01
    max_steps: int=120


@dataclass
class BatchResult:
    table: object
    hull: object
    provenance: dict
    directory: Path


def run_batch(a,b,candidates,model,relax,root,progress=None,backend_factory=Backend):
    if relax.mode not in ("cell+positions","positions","single-point") or not 1<=relax.max_steps<=1000:
        raise ValueError("Invalid relaxation settings.")
    if not (math.isfinite(relax.fmax_eV_A) and relax.fmax_eV_A>0 and
            math.isfinite(relax.stress_tol_eV_A3) and relax.stress_tol_eV_A3>0):
        raise ValueError("Relaxation thresholds must be finite and positive.")
    if not 1<=len(candidates)<=100:
        raise ValueError("A batch must contain 1–100 candidates.")
    if len(set(c.name for c in candidates))!=len(candidates):
        raise ValueError("Candidate names must be unique.")
    for c in candidates:
        validate_candidate(c,a,b)
    run_id=uuid4().hex
    directory=Path(root)/run_id
    directory.mkdir(parents=True,exist_ok=False)
    backend=backend_factory(model,a,b)
    records=[]
    for i,c in enumerate(candidates):
        if progress:
            progress(i,len(candidates),c.name)
        path=directory/f"candidate-{i:03d}"
        path.mkdir()
        atoms=c.atoms.copy()
        n=len(atoms)
        nb=atoms.get_chemical_symbols().count(b)
        row={"candidate":c.name,"prototype":c.prototype,"n_atoms":n,"n_B":nb,
             "x_B":nb/n,"energy_eV_atom":float("nan"),"energy_total_eV":float("nan"),
             "max_force_eV_A":float("nan"),"max_stress_eV_A3":float("nan"),
             "volume_A3_atom":float("nan"),"steps":0,"status":"failed","message":"",
             "artifact":path.name}
        try:
            write(path/"initial.extxyz",atoms)
            row["initial_structure_sha256"]=sha256((path/"initial.extxyz").read_bytes()).hexdigest()
            backend.prepare(atoms,path)
            if relax.mode=="single-point":
                converged=True
            else:
                target=FrechetCellFilter(atoms) if relax.mode=="cell+positions" else atoms
                opt=FIRE(target,logfile=str(path/"relax.log"))
                converged=bool(opt.run(fmax=relax.fmax_eV_A,steps=relax.max_steps))
                row["steps"]=opt.get_number_of_steps()
            total=float(atoms.get_potential_energy())
            maxforce=float(np.linalg.norm(atoms.get_forces(),axis=1).max())
            stress=np.asarray(atoms.get_stress(voigt=False),dtype=float)
            maxstress=float(np.abs(stress).max())
            volume=float(atoms.cell.volume/n)
            if not np.isfinite([total,maxforce,maxstress,volume]).all() or volume<=0:
                raise ValueError("Non-finite calculation output or invalid cell volume.")
            row.update(energy_total_eV=total,energy_eV_atom=total/n,max_force_eV_A=maxforce,
                       max_stress_eV_A3=maxstress,volume_A3_atom=volume)
            good=converged
            if relax.mode!="single-point":
                good=good and maxforce<=relax.fmax_eV_A
            if relax.mode=="cell+positions":
                good=good and maxstress<=relax.stress_tol_eV_A3
            row["status"]="ok" if good else "not_converged"
            if not good:
                row["message"]="Relaxation criteria not met; energy excluded from hull."
            # Persist geometry, not live calculator properties.
            final=atoms.copy()
            write(path/"final.extxyz",final)
        except Exception as exc:
            row["status"]="failed"
            row["message"]=f"{type(exc).__name__}: {exc}"
        records.append(row)
    if progress:
        progress(len(candidates),len(candidates),"Completed")
    table,hull,refs,complete=formation_hull(records)
    provenance={"run_id":run_id,"elements":[a,b],"model":backend.provenance,
                "model_settings":asdict(model),"relaxation":asdict(relax),
                "reference_states":refs,"all_candidates_eligible":complete,
                "hull_classification":"sampled candidate set only",
                "energy_units":"eV/atom; independent model reference",
                "temperature_K":0,"pressure_assumption":"nominal zero external pressure only for cell+positions",
                "candidate_count":len(candidates),
                "eligible_count":int((table.status=="ok").sum()),
                "calculation_scope":"electronic potential-energy screening; no entropy or zero-point vibrational correction"}
    table.to_csv(directory/"energies.csv",index=False)
    hull.to_csv(directory/"hull.csv",index=False)
    (directory/"provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    return BatchResult(table,hull,provenance,directory)


def archive(result):
    """Return compact run artifacts; omit QE restart scratch and bulky wavefunctions."""
    from io import BytesIO
    out=BytesIO()
    allowed={".csv",".json",".extxyz",".log",".pwi",".pwo",".err"}
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(result.directory.rglob("*")):
            if path.is_file() and path.suffix in allowed and "scratch" not in path.relative_to(result.directory).parts:
                z.write(path,path.relative_to(result.directory))
    return out.getvalue()
