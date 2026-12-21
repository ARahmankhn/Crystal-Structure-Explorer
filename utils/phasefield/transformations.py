"""Native OpenPhase transformation registry, constitutive staging and output analysis."""
import json
import math
import re
from pathlib import Path
from hashlib import sha1
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from utils.phasefield import openphase as op
from utils.phasefield.mlip import validate_evidence

SCENARIOS={
 "grain-growth":{"driver":"NormalGG","path":"examples/NormalGG/ProjectInput.opi","blob":"21d4ebb9a9e72abe07dab73fa45d1ed6dc2c913b","labels":["Phase1"],"dt":1e-5,"dx":1e-6,"dimension":3},
 "solidification":{"driver":"SolidificationAlCu","path":op.TEMPLATE_PATH,"blob":op.TEMPLATE_BLOB,"labels":["Melt","Solid"],"dt":5e-5,"dx":1e-6,"dimension":2},
 "eutectic":{"driver":"EutecticII","path":"examples/EutecticII/ProjectInput.opi","blob":"76698faff117eceb5d30bac52e385ae825f05a80","labels":["Liquid","Solid1","Solid2"],"dt":1e-4,"dx":1e-6,"dimension":2},
 "precipitation":{"driver":"PrecipitationNiTi","path":"examples/PrecipitationNiTi/ProjectInput.opi","blob":"ed27b303003dbfecbda8cc21e5691f0cb8acc4a2","labels":["B2","Ni4Ti3"],"dt":1.,"dx":4e-9,"dimension":3},
}
PAIR_KEYS=lambda n:[f"{i}_{j}" for i in range(n) for j in range(i,n)]


def material_schema(mode):
    if mode=="grain-growth": return {"sigma_J_m2":{"0_0":None},"mobility_m4_J_s":{"0_0":None}}
    if mode=="solidification":return dict.fromkeys(sorted(op.MATERIAL_KEYS))
    n=3 if mode=="eutectic" else 2
    m={"diffusion_m2_s":[None]*n,"entropy_J_m3_K":[None]*n,
       "sigma_J_m2":dict.fromkeys(PAIR_KEYS(n)),"mobility_m4_J_s":dict.fromkeys(PAIR_KEYS(n))}
    if mode=="precipitation":m.update(nuclei_density_m3=None,nuclei_radius_mean_m=None,nuclei_radius_std_m=None)
    return m


def _positive(x):
    val=op._number(x)
    if val<=0:raise ValueError("Positive material coefficient required.")
    return val


def _pair_at(pair,t):
    x,tc=op._number(pair["Cs"]),op._number(pair["Ts"])
    slopes=[op._number(pair[k]) for k in ("ML_i_j","ML_j_i")]
    values=[x+(t-tc)/v if v else x for v in slopes]
    if not all(0<=v<=1 for v in values) or abs(values[0]-values[1])<1e-5:
        raise ValueError("Coupling line has nonphysical or degenerate endpoints.")
    for v,k in zip(values,("first","second")):
        q=pair[k]
        if not math.isclose(v,op._number(q["x_ref"])+op._number(q["dx_dT"])*(t-op._number(q["T_ref_K"])),abs_tol=1e-7):
            raise ValueError("Inconsistent fitted pair anchor and slope.")
    return values


def _phase_labels(handoff):
    q=handoff["phase_index"]
    if isinstance(q,list):labels=q
    else:labels=[q.get(str(i),q.get(i)) for i in range(len(q))]
    if not all(isinstance(p,str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,30}",p) for p in labels):
        raise ValueError("Invalid phase names.")
    return labels


def stage_scenario(mode,template,out,*,steps=10,output_every=5,threads=1,dt=None,
                   handoff=None,material=None,temperature_K=None,mlip_report=None,
                   elastic_report=None,confirm=False,grid=None):
    """Stage but never execute; only pinned upstream template can be patched."""
    cfg=SCENARIOS[mode]
    raw=Path(template).read_bytes()
    if sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=cfg["blob"]:
        raise ValueError("Template is not the pinned upstream file (LF line endings required).")
    if any(type(x)!=int for x in (steps,output_every,threads)) or not 1<=steps<=100000 or not 1<=output_every<=steps or not 1<=threads<=64 or steps//output_every>100:
        raise ValueError("Bounded workload: valid steps/output/threads and ≤101 snapshots required.")
    if mode=="solidification":
        if elastic_report is not None or grid is not None:raise ValueError("Solidification retains its original grid and no elasticity.")
        if mlip_report is not None:
            if not confirm or handoff is None or material is None:raise ValueError("Confirm static MLIP evidence and provide the thermodynamic handoff/material.")
            labels=handoff["phases"];solid=labels["solid"];xs=[handoff["fits"]["solid"]["x_at_T_ref"]]
            material=dict(material);material["sigma_ss_J_m2"]=validate_evidence(mlip_report,[solid,solid],handoff["elements"],xs)
        root=op.stage(template,out,steps=steps,output_every=output_every,threads=threads,
                      dt=dt if dt is not None else cfg["dt"],handoff=handoff,material=material,
                      initial_K=temperature_K,confirm_adaptation=confirm)
        m=json.loads((root/"job.json").read_text());m.update(scenario=mode)
        if mlip_report is not None:_artifact(root,m,"mlip_report",mlip_report)
        (root/"job.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
        return root
    if mode=="precipitation" and dt is not None:
        raise ValueError("PrecipitationNiTi overrides dt with its diffusion limit; do not supply dt.")
    dt=_positive(cfg["dt"] if dt is None else dt)
    if mode!="precipitation" and dt>cfg["dt"]:raise ValueError("Do not exceed the template time step.")
    labels=cfg["labels"]
    patch={"nSteps":steps,"FTime":output_every,"STime":output_every,"tRstrt":steps,"nOMP":threads,"dt":dt,"Restrt":"No"}
    source=raw.decode()
    if grid is not None:
        if mode not in ("grain-growth","precipitation") or type(grid)!=int or not 32<=grid<=(101 if mode=="grain-growth" else 64):
            raise ValueError("Only cubic grain-growth (32–101) and precipitation (32–64) grid overrides are allowed.")
        patch.update(Nx=grid,Ny=grid,Nz=grid)
    if handoff is None:
        if any(x is not None for x in (material,mlip_report,elastic_report,temperature_K)):
            raise ValueError("Coupling inputs require a matching thermodynamic handoff.")
        if mode=="precipitation":
            dt=.16*cfg["dx"]**2/6e-19  # native driver overwrites input dt
    else:
        if not confirm or handoff.get("schema")!="alloyphase-phasefield-coupling-v6" or handoff.get("mode")!=mode:
            raise ValueError("Confirm the experimental coupling and supply the matching v0.6 handoff.")
        labels=_phase_labels(handoff)
        if len(labels)!=len(cfg["labels"]) or not isinstance(material,dict) or set(material)!=set(material_schema(mode)):
            raise ValueError("Wrong phases or incomplete material schema.")
        a,b=handoff["elements"]
        from ase.data import atomic_numbers
        if a==b or a not in atomic_numbers or b not in atomic_numbers:raise ValueError("Invalid elements.")
        lo,hi=map(op._number,handoff["temperature_range_K"])
        t=op._number(temperature_K if temperature_K is not None else (lo+hi)/2)
        if not lo<=t<=hi or t<=0:raise ValueError("Temperature outside locally qualified range.")
        params_s=dict(material["sigma_J_m2"]);params_m=dict(material["mobility_m4_J_s"])
        keys=PAIR_KEYS(len(labels))
        if set(params_s)!=set(keys) or set(params_m)!=set(keys):raise ValueError("Supply all unordered interface pairs.")
        if mlip_report is not None:
            if mode=="grain-growth": key="0_0"; pair=[labels[0]]*2; ex=[handoff["bulk_x_B"]]
            elif mode=="eutectic":key="1_2";pair=labels[1:];ex=_pair_at(handoff["pairs"]["1_2"],t)
            else:key="0_1";pair=labels;ex=_pair_at(handoff["pairs"]["0_1"],t)
            params_s[key]=validate_evidence(mlip_report,pair,[a,b],ex)
        sigmas={k:_positive(v) for k,v in params_s.items()}
        mus={k:_positive(v) for k,v in params_m.items()}
        patch.update({f"Sigma_{k}":val for k,val in sigmas.items()});patch.update({f"Mu_{k}":val for k,val in mus.items()})
        patch["SimTtl"]="AlloyPhase experimental "+mode
        # Curvature-only driver does not consume T,x,G explicitly.
        if mode=="grain-growth":patch["Phase_0"]=labels[0]
        else:
            ns=len(labels)
            d=list(map(op._number,material["diffusion_m2_s"]));ef=list(map(op._number,material["entropy_J_m3_K"]))
            if len(d)!=ns or len(ef)!=ns or min(d)<0 or max(d)<=0 or ef[0]!=0 or any(x>=0 for x in ef[1:]) or len(set(ef))!=ns:
                raise ValueError("Supply nonnegative diffusion with positive maximum and distinct relative entropy offsets (phase 0=0, others negative).")
            patch.update({f"DC_{i}":d[i] for i in range(ns)});patch.update({f"AE_{i}":0 for i in range(ns)})
            patch.update({f"EF_{i}":ef[i] for i in range(ns)})
            diff_bound=(.25 if ns==3 else .16)*cfg["dx"]**2/max(d)
            if mode=="precipitation":dt=diff_bound
            elif dt>diff_bound:raise ValueError("dt exceeds explicit diffusion bound.")
            pairs=handoff["pairs"]; expected={"0_1","0_2","1_2"} if ns==3 else {"0_1"}
            if set(pairs)!=expected:raise ValueError("Missing thermodynamic phase pairs.")
            for pair,p in pairs.items():
                i,j=pair.split("_")
                for tt in (lo,hi,t):_pair_at(p,tt)
                patch.update({f"Cs_{pair}":p["Cs"],f"Ts_{pair}":p["Ts"],f"ML_{i}_{j}":p["ML_i_j"],f"ML_{j}_{i}":p["ML_j_i"]})
            patch["T0"]=t
            if mode=="eutectic":
                if not hi<handoff["invariant"]["temperature_K"]:raise ValueError("Eutectic pilot must be below the checked invariant.")
                patch.update({"Comp_0":b.upper(),"Comp_1":a.upper(),"RefElement":a.upper()})
                patch.update({f"Phase_{i}":p for i,p in enumerate(labels)})
                source=re.sub(r"_(C1|C2)(?=\s)",lambda q:"_"+(b.upper() if q.group(1)=="C1" else a.upper()),source)
                comps=[handoff["bulk_x_B"],*_pair_at(pairs["1_2"],t)]
                for i,x in enumerate(comps):patch.update({f"C0_{i}_{b.upper()}":x,f"C0_{i}_{a.upper()}":1-x})
                # Template's legacy DT_Dt is not used by this revision; zero gradient and explicit no-control remain isothermal.
                source += "\n$ControlMode_0 : None\n"
            else:
                if [a,b]!=["Ti","Ni"] or not .5<handoff["bulk_x_B"]<4/7 or not hi<=800:
                    raise ValueError("Native precipitation adaptation is specific to Ni-rich B2/Ni4Ti3, T≤800 K.")
                if pairs["0_1"]["ML_j_i"]!=0 or abs(pairs["0_1"]["Cs"]-4/7)>1e-6:
                    raise ValueError("Ni4Ti3 must be a fixed stoichiometric branch.")
                xm,xp=_pair_at(pairs["0_1"],t)
                if not .46<=xm<handoff["bulk_x_B"]<xp:
                    raise ValueError("Initial B2 must be supersaturated and in the template domain.")
                patch.update({"C0_0_NI":handoff["bulk_x_B"],"C0_0_TI":1-handoff["bulk_x_B"],
                              "C0_1_NI":xp,"C0_1_TI":1-xp,
                              "CMIN_1_NI":xp,"CMAX_1_NI":xp,"CMIN_1_TI":1-xp,"CMAX_1_TI":1-xp,
                              "Cref_NI_1":xp,"Density_1_0":_positive(material["nuclei_density_m3"]),
                              "Center_1_0":_positive(material["nuclei_radius_mean_m"]),
                              "Deviation_1_0":_positive(material["nuclei_radius_std_m"]),"Tmin_1_0":lo,"Tmax_1_0":hi})
                source+="\n$ControlMode_0 : None\n"
                # Only B2 cubic stiffness is replaceable by this MLIP path. Retain native Ni4Ti3 tensor and eigenstrains.
                if elastic_report is not None:
                    q=elastic_report
                    if q.get("schema")!="alloyphase-mlip-material-v1" or q.get("quantity")!="cubic_elastic_GPa" or q.get("phase")!=labels[0] or set(q.get("elements",[]))!={"Ni","Ti"} or q.get("backend",{}).get("engine") not in ("MACE","CHGNet") or not q["backend"].get("checkpoint_tensor_sha256"):
                        raise ValueError("Require checkpoint-provenanced cubic B2 NiTi stiffness report.")
                    counts=q["species_counts"]
                    if abs(counts["Ni"]/sum(counts.values())-.5)>.01:raise ValueError("Require approximately equiatomic B2 reference.")
                    c11,c12,c44=[op._number(q[k])*1e9 for k in ("C11_GPa","C12_GPa","C44_GPa")]
                    if not c11-c12>0 or not c11+2*c12>0 or not c44>0:raise ValueError("Unstable cubic elastic parameters.")
                    patch.update({f"C{i}_0":c11 for i in ("11","22","33")});patch.update({f"C{i}_0":c12 for i in ("12","13","23")});patch.update({f"C{i}_0":c44 for i in ("44","55","66")})
        if elastic_report is not None and mode!="precipitation":raise ValueError("Elastic report only applicable to NiTi precipitation.")
        # A necessary, not sufficient, isotropic explicit interface bound (unit regularisation).
        pf_bound=(.16 if cfg["dimension"]==3 else .25)*cfg["dx"]**2/(max(sigmas.values())*max(mus.values()))
        if dt>pf_bound:raise ValueError("Estimated time step exceeds isotropic interface bound; revise coefficients.")
    if mode=="precipitation":patch["dt"]=dt
    input_text=op._patch(source,patch)
    root=Path(out).resolve();root.mkdir(parents=True,exist_ok=False)
    (root/"ProjectInput.opi").write_text(input_text)
    meta={"schema":"alloyphase-openphase-job-v1","status":"staged","scenario":mode,
          "mode":"experimental-coupled" if handoff else "upstream-benchmark","upstream":op.UPSTREAM,
          "source_revision":op.REVISION,"template_blob":cfg["blob"],"driver":cfg["driver"],
          "input_sha256":op._digest(root/"ProjectInput.opi"),"parameters":patch,"dt_s":dt,
          "dt_policy":"native_diffusion_override" if mode=="precipitation" else "fixed_template_or_user",
          "steps":steps,"threads":threads,"phase_index":dict(enumerate(labels)),
          "qualification":"Unvalidated external native driver; fixed upstream geometry/initialisation except explicit grid override. Calibrated kinetics and native convergence required."}
    for name,obj in (("handoff",handoff),("material",material),("mlip_report",mlip_report),("elastic_report",elastic_report)):
        if obj is not None:_artifact(root,meta,name,obj)
    (root/"job.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    return root


def _artifact(root,m,name,obj):
    p=root/f"{name}.json";p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");m[f"{name}_sha256"]=op._digest(p)


def collect_scenario(root):
    """All phase fields, dominant-grain metrics; never substitute equilibrium fractions."""
    root,m=op._job(root)
    ns=len(m["phase_index"]);mode=m.get("scenario","solidification")
    dt=m["dt_s"];time_basis="nominal_fixed_dt"
    if m.get("dt_policy")=="native_diffusion_override":
        p=root/"execution.json"
        dt=json.loads(p.read_text()).get("effective_dt_s") if p.exists() else None
        time_basis="native_reported_dt" if dt is not None else "unresolved_native_dt"
    rows=[]
    for p in sorted((root/"VTK").glob("PhaseField_*.vts")):
        match=re.fullmatch(r"PhaseField_(\d+)\.vts",p.name)
        if not match:continue
        if p.stat().st_size>200_000_000:raise ValueError("VTS exceeds collector size limit; use ParaView.")
        tree=ET.parse(p);pieces=tree.findall(".//Piece")
        if len(pieces)==1:
            piece=pieces[0];extent=piece.attrib["Extent"]
        elif not pieces:
            # Pinned academic serial writer emits PointData directly below StructuredGrid.
            piece=tree.find("./StructuredGrid")
            if piece is None:raise ValueError("Expected native serial StructuredGrid.")
            extent=piece.attrib["WholeExtent"]
        else:raise ValueError("Only serial ASCII structured grids are supported.")
        ext=list(map(int,extent.split()))
        if len(ext)!=6 or any(ext[j+1]<ext[j] for j in (0,2,4)):raise ValueError("Invalid VTS extent.")
        n=math.prod(ext[j+1]-ext[j]+1 for j in (0,2,4))
        def read_field(name):
            a=piece.find(f".//PointData/DataArray[@Name='{name}']")
            if a is None or a.get("format","ascii").lower()!="ascii":raise ValueError(f"Missing ASCII point-data {name}.")
            v=np.fromstring(a.text or "",sep=" ")
            if len(v)!=n or not np.isfinite(v).all():raise ValueError("Invalid VTS field length or values.")
            return v
        fs=np.array([read_field(f"PhaseFraction_{i}") for i in range(ns)])
        if np.any((fs< -1e-5)|(fs>1+1e-5)) or not np.allclose(fs.sum(axis=0),1,atol=2e-5,rtol=0):
            raise ValueError("Invalid phase fractions or field sum.")
        step=int(match.group(1));row={"step":step,"time_s":None if dt is None else step*dt,"time_basis":time_basis,"grid_points":n,"file":p.name}
        row.update({f"mean_phase_{i}":float(fs[i].mean()) for i in range(ns)})
        if mode=="grain-growth":
            ids=read_field("PhaseFields")
            if np.any(ids<0) or not np.allclose(ids,np.round(ids)):raise ValueError("Invalid majority grain IDs.")
            _,counts=np.unique(ids,return_counts=True)
            row["dominant_grain_count"]=len(counts)
            row["mean_dominant_grain_grid_points"]=float(counts.mean())
        rows.append(row)
    if not rows:raise ValueError("No supported native VTS snapshots.")
    table=pd.DataFrame(rows).sort_values("step")
    if table.step.duplicated().any():raise ValueError("Duplicate steps.")
    table.to_csv(root/"transformation_metrics.csv",index=False)
    return table
