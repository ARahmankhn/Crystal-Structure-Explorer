"""ESPEI native dataset/config staging and real MCMC execution for fitted symbolic TDB."""
from pathlib import Path
import json, os, shutil, subprocess
from importlib.metadata import version
from hashlib import sha256
from dataclasses import replace
import numpy as np
import yaml
from .fitting import tdb_text,EV_J_MOL
from .validation import observations
from utils.thermodynamics.common import run_directory

def stage_espei(fit,data,root,iterations=200,symbols=None,chains_per_parameter=2,prior_scale_eV_atom=.01,chain_std_deviation=.002):
    if not 2<=iterations<=100000 or chains_per_parameter not in (2,4,6,8) or not 1e-5<=prior_scale_eV_atom<=1 or not 1e-6<=chain_std_deviation<=.3: raise ValueError("Invalid MCMC schedule.")
    data=observations(fit,data)
    calibration=data[data.role=="calibration"]
    if calibration.empty: raise ValueError("Provide calibration observations; validation records are excluded from ESPEI.")
    names=[f"VV{i:04d}" for i in range(len(fit.coefficients))]
    symbols=names if symbols is None else sorted(set(symbols))
    if len(symbols)<2 or not set(symbols)<=set(names): raise ValueError("Select at least two existing VV coefficient symbols.")
    if any(abs(fit.coefficients[int(i[2:])])<1e-12 for i in symbols): raise ValueError("ESPEI relative walker initialization cannot sample exact-zero symbols; choose nonzero symbols.")
    path=run_directory(root); (path/"datasets").mkdir()
    a,b=[x.upper() for x in fit.elements]
    phases={}
    for p in fit.phases:
        if p["type"]=="solution": sub=[[a,b]]; ratios=[1]
        elif p["numerator"]==0: sub=[[a]]; ratios=[1]
        elif p["numerator"]==p["denominator"]: sub=[[b]]; ratios=[1]
        else: sub=[[a],[b]]; ratios=[p["denominator"]-p["numerator"],p["numerator"]]
        phases[p["name"]]={"sublattice_model":sub,"sublattice_site_ratios":ratios}
    (path/"phase_models.json").write_text(json.dumps({"components":[a,b],"phases":phases},indent=2))
    (path/"initial.tdb").write_text(tdb_text(fit,symbolic=True))
    # One native ZPF dataset per observation, retaining source and conditions.
    for i,r in enumerate(calibration.itertuples()):
        if not fit.temperature_range_K[0]<=r.temperature_K<=fit.temperature_range_K[1]: raise ValueError("Calibration temperature outside training domain.")
        dataset={"components":[a,b],"phases":sorted(set([r.phase_1,r.phase_2])),
            "conditions":{"P":max(fit.pressure_bar*1e5,1e-6),"T":float(r.temperature_K)},"output":"ZPF",
            "values":[[[r.phase_1,[b],[float(r.x_B_phase_1)]],[r.phase_2,[b],[None if r.kind in ("solidus","liquidus") else float(r.x_B_phase_2)]]]],
            "reference":str(r.source)}
        (path/"datasets"/f"observation-{i:04d}.json").write_text(json.dumps(dataset,indent=2))
    # ESPEI relative normal prior may collapse for zero-valued coefficients.
    # Use a nondegenerate fixed-width normal prior and explicit symbols.
    config={"system":{"phase_models":"phase_models.json","datasets":"datasets"},
        "output":{"output_db":"optimized.tdb","tracefile":"trace.npy","probfile":"lnprob.npy","logfile":"mcmc.log","verbosity":1},
        "mcmc":{"input_db":"initial.tdb","iterations":int(iterations),"save_interval":1,"scheduler":None,
            "chains_per_parameter":int(chains_per_parameter),"chain_std_deviation":float(chain_std_deviation),"symbols":symbols,"deterministic":True,
            "prior":{"name":"normal","loc_identity":1.0,"scale_absolute":float(prior_scale_eV_atom*EV_J_MOL)}}}
    (path/"run.yaml").write_text(yaml.safe_dump(config,sort_keys=False))
    calibration.to_csv(path/"calibration.csv",index=False)
    data[data.role=="validation"].to_csv(path/"excluded_validation.csv",index=False)
    meta={"fit_source_sha256":fit.source_sha256,"symbols":symbols,"iterations":iterations,"chains_per_parameter":chains_per_parameter,
          "calibration_count":len(calibration),"prior_scale_eV_atom":prior_scale_eV_atom,"chain_std_deviation":chain_std_deviation,"excluded_validation_count":int((data.role=="validation").sum()),
          "espei_version":version("espei"),"initial_coefficients_eV_atom":fit.coefficients.tolist(),
          "status":"staged","limitation":"ESPEI ZPF likelihood/default error model; reported measurement uncertainties are not automatically mapped to ESPEI weights. Inspect posterior mixing before interpretation."}
    (path/"provenance.json").write_text(json.dumps(meta,indent=2))
    return path

def execute_espei(path,timeout=7200):
    path=Path(path).resolve(); exe=shutil.which("espei")
    if exe is None: raise RuntimeError("Install requirements-assessment.txt.")
    with (path/"launcher.log").open("w") as log:
        for arg in (["--check-datasets","datasets"],["--input","run.yaml"]):
            proc=subprocess.run([exe,*arg],cwd=path,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
            if proc.returncode: raise RuntimeError(f"ESPEI failed; inspect {path/'launcher.log'}.")
    for name in ("optimized.tdb","trace.npy","lnprob.npy"):
        if not (path/name).is_file(): raise RuntimeError(f"ESPEI missing output {name}.")
    from pycalphad import Database
    Database(str(path/"optimized.tdb"))
    meta=json.loads((path/"provenance.json").read_text())
    meta.update(status="executed",optimized_tdb_sha256=sha256((path/"optimized.tdb").read_bytes()).hexdigest())
    (path/"provenance.json").write_text(json.dumps(meta,indent=2))
    return path

def posterior_draws(path,n=50,burn_fraction=.5,seed=42):
    """Native ESPEI trace conversion from J/mol symbols to eV/atom coefficient vectors."""
    from espei.analysis import truncate_arrays
    path=Path(path); meta=json.loads((path/"provenance.json").read_text())
    trace,lp=truncate_arrays(np.load(path/"trace.npy",allow_pickle=False),np.load(path/"lnprob.npy",allow_pickle=False))
    if not 0<=burn_fraction<.9 or not 5<=n<=1000 or trace.ndim!=3 or trace.shape[2]!=len(meta["symbols"]): raise ValueError("Invalid posterior sampling settings/trace.")
    cut=int(trace.shape[1]*burn_fraction)
    chain=trace[:,cut:,:]; prob=lp[:,cut:]
    mask=np.isfinite(prob)&np.isfinite(chain).all(axis=2); candidates=chain[mask]
    if not len(candidates): raise ValueError("No finite post-burn-in samples.")
    rng=np.random.default_rng(seed)
    indices=rng.choice(len(candidates),n,replace=len(candidates)<n)
    output=np.tile(meta["initial_coefficients_eV_atom"],(n,1))
    # ESPEI sorts symbol names; stage sorted names explicitly.
    cols=[int(s[2:]) for s in meta["symbols"]]
    output[:,cols]=candidates[indices]/EV_J_MOL
    changed=np.any(np.diff(chain,axis=1)!=0,axis=2)
    best=int(np.argmax(prob[mask])); map_coefficients=np.array(meta["initial_coefficients_eV_atom"],float)
    map_coefficients[cols]=candidates[best]/EV_J_MOL
    diagnostics={"map_coefficients_eV_atom":map_coefficients.tolist(),"chains":chain.shape[0],"post_burn_iterations":chain.shape[1],"finite_states":len(candidates),
       "fraction_steps_changed":float(changed.mean()) if changed.size else None,
       "warning":"Short chains/acceptance are not evidence of convergence. Inspect trace, mixing and autocorrelation; intervals exclude model discrepancy."}
    return output,diagnostics


def posterior_model(fit,path,n=50,burn_fraction=.5,seed=42):
    meta=json.loads((Path(path)/"provenance.json").read_text())
    if meta["fit_source_sha256"]!=fit.source_sha256 or not np.array_equal(meta["initial_coefficients_eV_atom"],fit.coefficients):
        raise ValueError("ESPEI trace does not belong to this fitted model.")
    draws,diagnostics=posterior_draws(path,n,burn_fraction,seed)
    updated=replace(fit,coefficients=np.array(diagnostics["map_coefficients_eV_atom"]),covariance=np.cov(draws,rowvar=False),
                    diagnostics=fit.diagnostics.iloc[0:0],residuals=fit.residuals.iloc[0:0])
    return updated,draws,diagnostics
