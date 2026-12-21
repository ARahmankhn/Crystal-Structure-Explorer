"""External OpenPhase adapter, pinned to the inspected directional-solidification driver.

No upstream source or executable is bundled. Staging does not execute OpenPhase.
"""
from hashlib import sha1,sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

UPSTREAM = "https://github.com/ICAMS/OpenPhase"
REVISION = "f201751168f55eb5bd9539aa925fb8d61e5c3649"
TEMPLATE_BLOB = "2b8f0435fae92aa62817f0c42c11cf0e5953da55"
TEMPLATE_PATH = "benchmarks/SolidificationAlCu/ProjectInput.opi"
DRIVER = "SolidificationAlCu"
MATERIAL_KEYS = {"diffusion_liquid_m2_s","diffusion_solid_m2_s",
                 "entropy_fusion_J_m3_K","sigma_ls_J_m2","sigma_ll_J_m2","sigma_ss_J_m2",
                 "mobility_ls_m4_J_s","mobility_ll_m4_J_s","mobility_ss_m4_J_s"}


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _number(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError("Expected a finite numeric input.")
    return float(value)


def _patch(template,replacements):
    for key,value in replacements.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+",key) or not re.fullmatch(r"[A-Za-z0-9_.+\- ]+",str(value)):
            raise ValueError("Invalid OPI parameter.")
        pattern = rf"(?m)^(\${re.escape(key)}\s+[^\r\n:]*:\s*)[^\r\n]*"
        # Some OPI entries have no descriptive string after the name.
        template,n = re.subn(pattern,lambda m:m.group(1)+str(value),template)
        if n!=1: raise ValueError(f"Unexpected upstream OPI field: {key} ({n} occurrences).")
    return template


def stage(template,out,*,steps=20,output_every=10,threads=1,dt=5e-5,
          handoff=None,material=None,initial_K=None,cooling_K_s=0.,confirm_adaptation=False):
    """Create an isolated job for the inspected driver, never submit or execute it.

    Benchmark-only mode keeps upstream material and geometry. Coupled mode changes
    chemical and constitutive inputs; geometry/nucleus/moving-frame code remains
    the upstream directional-solidification demonstration.
    """
    template=Path(template)
    raw=template.read_bytes()
    if sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=TEMPLATE_BLOB:
        raise ValueError("Use the exact ProjectInput.opi from the pinned OpenPhase revision (LF line endings).")
    if any(isinstance(v,bool) or not isinstance(v,int) for v in (steps,output_every,threads)) or not (
        1<=steps<=1_000_000 and 1<=output_every<=steps and 1<=threads<=64):
        raise ValueError("Use 1–1,000,000 steps, valid output interval, and 1–64 threads.")
    if steps//output_every>500:
        raise ValueError("Limit each job to at most 501 scheduled VTK outputs.")
    dt=_number(dt)
    if not 0<dt<=5e-5:
        raise ValueError("This adapter accepts 0 < dt ≤ 5e-5 s; also check solver stability and convergence.")
    patch={"nSteps":steps,"FTime":output_every,"STime":output_every,"tRstrt":steps,
           "nOMP":threads,"dt":dt,"Restrt":"No"}
    mode="upstream-AlCu-benchmark"
    if handoff is not None:
        if not confirm_adaptation:
            raise ValueError("Acknowledge the experimental two-phase adaptation of the upstream driver.")
        if handoff.get("schema")!="alloyphase-openphase-handoff-v1":
            raise ValueError("Expected an AlloyPhase equilibrium handoff.")
        if not isinstance(material,dict) or set(material)!=MATERIAL_KEYS:
            raise ValueError("Supply every explicit kinetic/material coefficient and no extra fields.")
        m={k:_number(v) for k,v in material.items()}
        if any(v<0 for v in m.values()) or any(m[k]<=0 for k in MATERIAL_KEYS-{"diffusion_solid_m2_s"}):
            raise ValueError("All coefficients must be positive; solid diffusion can be zero.")
        # The pinned template is 2D (Ny,Nz), dx=1e-6 m; native explicit diffusion bound.
        if dt>0.25e-12/max(m["diffusion_liquid_m2_s"],m["diffusion_solid_m2_s"]):
            raise ValueError("dt violates OpenPhase's 2D explicit diffusion step bound.")
        from ase.data import atomic_numbers
        a,b=handoff["elements"]
        if a==b or not all(e in atomic_numbers and e!="X" for e in (a,b)):
            raise ValueError("Invalid binary elements.")
        liquid,solid=(handoff["phases"][p] for p in ("liquid","solid"))
        if liquid==solid or not all(re.fullmatch(r"[A-Z][A-Z0-9_]{0,30}",p) for p in (liquid,solid)):
            raise ValueError("Invalid binary phase labels.")
        tc,xc=(_number(handoff["intersection"][k]) for k in ("temperature_K","x_B"))
        ml,ms=(_number(handoff["fits"][p]["slope_K_per_atomic_fraction"]) for p in ("liquid","solid"))
        lo,hi=map(_number,handoff["temperature_range_K"])
        if not ml or not ms or not (0<lo<hi) or ml*ms<=0:
            raise ValueError("Pilot requires two nonzero, same-sign local branch slopes.")
        t0=_number(initial_K if initial_K is not None else handoff["T_ref_K"])
        rate=_number(cooling_K_s)
        if rate>0 or not lo<=t0+rate*(steps+1)*dt<=t0<=hi:
            raise ValueError("The entire uniform cooling history must stay inside the handoff range.")
        bulk=_number(handoff["bulk_x_B"])
        ends=[(xc+(t-tc)/ml,xc+(t-tc)/ms) for t in (lo,hi,t0)]
        if any(not (0<c<1) for pair in ends for c in pair) or any(
            not min(pair)<bulk<max(pair) for pair in ends):
            raise ValueError("Bulk composition must remain within physical linearised coexistence endpoints.")
        if not all(math.isclose(ends[2][i],_number(handoff["fits"][p]["x_at_T_ref"])+
            _number(handoff["fits"][p]["dx_dT_per_K"])*(t0-_number(handoff["T_ref_K"])),abs_tol=1e-8)
            for i,p in enumerate(("liquid","solid"))):
            raise ValueError("Inconsistent line anchor and slope metadata.")
        csolid=ends[2][1]
        patch.update({"SimTtl":"AlloyPhase experimental binary solidification",
                      "Comp_0":b.upper(),"Comp_1":a.upper(),"Phase_0":liquid,"Phase_1":solid,
                      "RefElement":a.upper(),"Cs_0_1":xc,"Ts_0_1":tc,"ML_0_1":ml,"ML_1_0":ms,
                      "DC_0":m["diffusion_liquid_m2_s"],"DC_1":m["diffusion_solid_m2_s"],
                      "AE_0":0,"AE_1":0,"EF_0":0,"EF_1":-m["entropy_fusion_J_m3_K"],
                      "EnergyModel_0_1":"Iso","EpsilonE_0_1":0,
                      "Sigma_0_1":m["sigma_ls_J_m2"],"Sigma_0_0":m["sigma_ll_J_m2"],"Sigma_1_1":m["sigma_ss_J_m2"],
                      "Mu_0_1":m["mobility_ls_m4_J_s"],"Mu_0_0":m["mobility_ll_m4_J_s"],"Mu_1_1":m["mobility_ss_m4_J_s"],
                      "T0":t0,"DT_DRZ":0,"LinearRate_0":rate})
        # Replace original element-key names in the pinned template's Composition section only.
        source=raw.decode()
        before,rest=source.split("@Composition\n",1)
        composition,after=rest.split("@BoundaryConditions\n",1)
        composition=re.sub(r"_(CU|AL)(?=\s)",lambda match:"_"+(b.upper() if match.group(1)=="CU" else a.upper()),composition)
        source=before+"@Composition\n"+composition+"@BoundaryConditions\n"+after
        patch.update({f"C0_0_{b.upper()}":bulk,f"C0_0_{a.upper()}":1-bulk,
                      f"C0_1_{b.upper()}":csolid,f"C0_1_{a.upper()}":1-csolid})
        mode="experimental-local-binary-adaptation"
    else:
        if material is not None or initial_K is not None or cooling_K_s!=0:
            raise ValueError("Material and thermal overrides require an equilibrium handoff.")
        source=raw.decode()
    out=Path(out).resolve()
    input_text=_patch(source,patch)
    out.mkdir(parents=True,exist_ok=False)
    (out/"ProjectInput.opi").write_text(input_text)
    meta={"schema":"alloyphase-openphase-job-v1","status":"staged","mode":mode,
          "upstream":UPSTREAM,"source_revision":REVISION,"template_blob":TEMPLATE_BLOB,
          "driver":DRIVER,"input_sha256":_digest(out/"ProjectInput.opi"),
          "parameters":patch,"dt_s":dt,"steps":steps,"threads":threads,
          "phase_index":{"0":handoff["phases"]["liquid"] if handoff else "Melt",
                         "1":handoff["phases"]["solid"] if handoff else "Solid"},
          "qualification":"Unvalidated pilot; upstream fixed geometry, nucleus, moving frame and boundary conditions. Not a phase diagram or a calibrated microstructure prediction."}
    if handoff is not None:
        (out/"handoff.json").write_text(json.dumps(handoff,indent=2,allow_nan=False)+"\n")
        (out/"material.json").write_text(json.dumps(material,indent=2,allow_nan=False)+"\n")
        meta["handoff_sha256"]=_digest(out/"handoff.json")
        meta["material_sha256"]=_digest(out/"material.json")
    (out/"job.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    return out


def _job(root):
    root=Path(root).resolve()
    m=json.loads((root/"job.json").read_text())
    if m.get("schema")!="alloyphase-openphase-job-v1" or m.get("source_revision")!=REVISION:
        raise ValueError("Not a supported OpenPhase job.")
    if _digest(root/"ProjectInput.opi")!=m["input_sha256"]:
        raise ValueError("ProjectInput.opi differs from the staged manifest.")
    for name in ("handoff","material","mlip_report","elastic_report"):
        if f"{name}_sha256" in m and _digest(root/f"{name}.json")!=m[f"{name}_sha256"]:
            raise ValueError(f"{name} differs from staged manifest.")
    return root,m


def run(root, executable=None, timeout=600):
    """Run only an operator-installed executable, in the staged working directory."""
    root,m=_job(root)
    driver_env={"SolidificationAlCu":"OPENPHASE_SOLIDIFICATION_EXE","NormalGG":"OPENPHASE_GRAIN_GROWTH_EXE",
                "EutecticII":"OPENPHASE_EUTECTIC_EXE","PrecipitationNiTi":"OPENPHASE_PRECIPITATION_EXE"}
    env_key=driver_env.get(m["driver"])
    if env_key is None:raise ValueError("Unsupported native driver.")
    exe=Path(executable or os.environ.get(env_key,""))
    if not exe.is_absolute() or not exe.is_file() or not os.access(exe,os.X_OK):
        raise ValueError(f"Configure an absolute, executable {env_key} built from the pinned driver.")
    if not 1<=_number(timeout)<=86400:
        raise ValueError("Timeout must be 1–86400 seconds.")
    if (root/"execution.json").exists() or (root/"launcher.log").exists():
        raise ValueError("Stage a fresh job for another execution; do not overwrite a previous run.")
    result={"status":"running","executable":str(exe.resolve()),"executable_sha256":_digest(exe),
            "source_revision_expected":REVISION,"binary_source_verified":False}
    status=root/"execution.json"
    with status.open("x") as f:json.dump(result,f,indent=2)
    try:
        with (root/"launcher.log").open("x") as log:
            proc=subprocess.run([str(exe.resolve())],cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=False)
        result.update(returncode=proc.returncode,status="exited" if proc.returncode==0 else "failed")
    except subprocess.TimeoutExpired:
        result["status"]="timed_out"
    except OSError as exc:
        result.update(status="failed",error=str(exc))
    # A process exit is not proof of numerical stability or physically correct results.
    log_text=(root/"launcher.log").read_text(errors="replace") if (root/"launcher.log").exists() else ""
    matches=re.findall(r"(Diffusion|Phase-field) max time step\s*:\s*([0-9.eE+\-]+)",log_text)
    result["reported_stability_limits_s"]={k:float(v) for k,v in matches}
    effective=m["dt_s"]
    if m.get("dt_policy")=="native_diffusion_override":
        times=re.findall(r"(?m)^Time step:\s*([0-9.eE+\-]+)",log_text)
        effective=float(times[-1]) if times else None
        if effective is not None and (not math.isfinite(effective) or effective<=0):effective=None
        result["effective_dt_s"]=effective
    result["dt_exceeds_reported_limit"]=effective is not None and any(effective>v for v in result["reported_stability_limits_s"].values())
    result["stability_verified"]=False
    status.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def collect(root):
    """Parse native serial ASCII VTS phase fields; no synthetic values or inferred grain counts."""
    root,m=_job(root)
    rows=[]
    for p in sorted((root/"VTK").glob("PhaseField_*.vts")):
        match=re.fullmatch(r"PhaseField_(\d+)\.vts",p.name)
        if not match: continue
        if p.stat().st_size>100_000_000:
            raise ValueError("VTS file exceeds 100 MB; use ParaView for heavy jobs.")
        tree=ET.parse(p)
        pieces=tree.findall(".//Piece")
        if len(pieces)==1:
            piece=pieces[0];ext=piece.attrib["Extent"]
        elif not pieces:
            piece=tree.find("./StructuredGrid")
            if piece is None:raise ValueError("Expected native serial StructuredGrid.")
            ext=piece.attrib["WholeExtent"]
        else:raise ValueError("Only a single serial structured-grid piece is supported.")
        fields={}
        extent=list(map(int,ext.split()))
        if len(extent)!=6: raise ValueError("Invalid structured-grid extent.")
        n=math.prod(extent[i+1]-extent[i]+1 for i in (0,2,4))
        for i in (0,1):
            data=piece.find(f".//PointData/DataArray[@Name='PhaseFraction_{i}']")
            if data is None or data.get("format","ascii").lower()!="ascii": 
                raise ValueError("Expected native ASCII point-data PhaseFraction arrays; open unsupported files in ParaView.")
            arr=np.array([float(x) for x in (data.text or "").split()])
            if len(arr)!=n or not np.isfinite(arr).all() or np.any((arr< -1e-5)|(arr>1+1e-5)):
                raise ValueError("Invalid phase-field array size or fractions.")
            fields[i]=arr
        if not np.allclose(fields[0]+fields[1],1.,atol=2e-5,rtol=0):
            raise ValueError("Phase fields do not sum to one.")
        step=int(match.group(1))
        rows.append({"step":step,"nominal_time_s":step*m["dt_s"],"grid_points":n,
                     "mean_liquid_field":float(fields[0].mean()),"mean_solid_field":float(fields[1].mean()),"file":p.name})
    if not rows:
        raise ValueError("No supported PhaseField_*.vts results found in VTK/.")
    table=pd.DataFrame(rows).sort_values("step")
    if table.step.duplicated().any(): raise ValueError("Duplicate output time steps.")
    table.to_csv(root/"phase_field_means.csv",index=False)
    return table
