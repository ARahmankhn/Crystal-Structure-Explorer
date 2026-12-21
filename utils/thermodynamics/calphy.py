"""Operator-configured LAMMPS EAM + Calphy 2.3 absolute free-energy jobs."""
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
import numpy as np
import pandas as pd
import yaml
from ase.data import atomic_masses, atomic_numbers
from ase.io import write
from .common import reference_id, row, run_directory, save_result, validate_binary

def configured_potential():
    value=os.environ.get("ALLOYPHASE_EAM_FILE")
    if not value or not Path(value).expanduser().is_file():
        raise RuntimeError("Set ALLOYPHASE_EAM_FILE to a verified, licensed EAM/alloy or EAM/fs potential on the computation host.")
    style=os.environ.get("ALLOYPHASE_EAM_STYLE","eam/alloy")
    if style not in ("eam/alloy","eam/fs"): raise ValueError("Only eam/alloy and eam/fs are supported.")
    return Path(value).expanduser().resolve(),style

def stage_calphy(a,b,phase,atoms,temp,pressure,reference_phase,root,
                 equil=25000,switch=50000,iterations=3,seed=42,small_steps=10000,
                 pressure_tol=100.,dissipation_tol=.005):
    validate_binary(a,b,atoms)
    if len(atoms)<32 or len(atoms)>10000: raise ValueError("Calphy requires 32–10000 atoms; converge the actual supercell size.")
    if reference_phase not in ("solid","liquid") or not np.isfinite([temp,pressure,pressure_tol,dissipation_tol]).all() or temp<=0 or int(temp)!=temp or pressure_tol<=0 or dissipation_tol<=0:
        raise ValueError("Choose solid/liquid, positive integer temperature in K and finite pressure in bar.")
    if not 100<=equil<=10**7 or not 100<=switch<=10**7 or not 1<=iterations<=20 or small_steps<300 or small_steps%100:
        raise ValueError("Invalid MD integration settings.")
    potential,style=configured_potential()
    # Read setfl header; both elements must be parameterized in the same potential.
    with potential.open() as f:
        for _ in range(3): next(f)
        header=next(f).split()
    if not {a,b}<=set(header[1:]): raise ValueError("EAM potential header does not contain both binary elements.")
    path=run_directory(root)
    species=[e for e in (a,b) if e in atoms.get_chemical_symbols()]
    # Copy operator-controlled potential under a safe local filename.
    local=path/"potential.eam"; shutil.copyfile(potential,local)
    checksum=sha256(local.read_bytes()).hexdigest()
    write(path/"structure.data",atoms,format="lammps-data",specorder=species,masses=True,atom_style="atomic")
    write(path/"structure.extxyz",atoms)
    spec={"mode":"fe","element":species,"mass":[float(atomic_masses[atomic_numbers[e]]) for e in species],
        "lattice":"structure.data","file_format":"lammps-data","reference_phase":reference_phase,
        "temperature":int(temp),"pressure":float(pressure),"npt":True,"repeat":[1,1,1],
        "pair_style":style,"pair_coeff":"* * potential.eam "+" ".join(species),
        "n_equilibration_steps":int(equil),"n_switching_steps":int(switch),"n_iterations":int(iterations),
        "md":{"seed":int(seed),"n_small_steps":int(small_steps)},
        "tolerance":{"pressure":float(pressure_tol),"solid_fraction":.7,"liquid_fraction":.1,"dissipation":float(dissipation_tol)},
        "queue":{"scheduler":"local","cores":1}}
    (path/"input.yaml").write_text(yaml.safe_dump({"calculations":[spec]},sort_keys=False))
    # Reference deliberately excludes composition and phase, but includes
    # the same absolute classical potential/mass convention for every point.
    provenance={"engine":"LAMMPS/Calphy","potential_sha256":checksum,"pair_style":style,
                "calphy_version":version("calphy"),"convention":"classical absolute Gibbs, ordered solid basin or equilibrated liquid"}
    metadata={"element_A":a,"element_B":b,"phase":phase,"x_B":atoms.get_chemical_symbols().count(b)/len(atoms),
              "temperature_K":int(temp),"pressure_bar":float(pressure),"reference_phase":reference_phase,
              "n_atoms":len(atoms),"model":provenance,"reference_id":reference_id(provenance),
              "potential_source_filename":potential.name,"input":spec,
              "structure_data_sha256":sha256((path/"structure.data").read_bytes()).hexdigest(),
              "input_yaml_sha256":sha256((path/"input.yaml").read_bytes()).hexdigest(),
              "limitation":"Solid Einstein-crystal reference samples a fixed occupational basin; no solid-solution configurational entropy. Liquid uses Calphy's classical absolute liquid reference. Potential transferability, phase identification and convergence require independent validation."}
    import json
    (path/"request.json").write_text(json.dumps(metadata,indent=2))
    return path,metadata

def collect_report(path,metadata):
    reports=list(Path(path).glob("*/report.yaml"))
    if len(reports)!=1: raise RuntimeError("Expected exactly one completed Calphy report.")
    report=yaml.safe_load(reports[0].read_text())
    # Validate staged inputs and actual LAMMPS runtime before publishing the shared reference.
    model=dict(metadata["model"])
    for name,expected in [("structure.data",metadata["structure_data_sha256"]),("input.yaml",metadata["input_yaml_sha256"]),("potential.eam",model["potential_sha256"])]:
        if sha256((Path(path)/name).read_bytes()).hexdigest()!=expected: raise ValueError(f"Staged {name} was modified.")
    runtime_log=(reports[0].parent/"averaging.log.lammps").read_text()
    lmp_version=re.search(r"LAMMPS \(([^)]+)\)",runtime_log)
    if not lmp_version: raise ValueError("Actual LAMMPS runtime version unavailable.")
    model["lammps_version"]=lmp_version.group(1)
    metadata=dict(metadata,model=model,reference_id=reference_id(model))
    info=report["input"]; results=report["results"]; avg=report["average"]
    if results["unit"]!="eV/atom" or int(info["temperature"])!=metadata["temperature_K"]: raise ValueError("Unexpected report units or temperature.")
    species=info["element"].split(); fractions=list(map(float,info["concentration"].split()))
    if len(species)!=len(fractions) or not np.isfinite(fractions).all() or not np.isclose(sum(fractions),1) or not set(species)<={metadata["element_A"],metadata["element_B"]}: raise ValueError("Invalid report composition.")
    xb=dict(zip(species,fractions)).get(metadata["element_B"],0.)
    if not np.isclose(xb,metadata["x_B"],atol=1e-7): raise ValueError("Report composition mismatch.")
    report_pressure=float(info["pressure"]); target=metadata["pressure_bar"]
    # For pressure-converged calculations Calphy 2.3 reports the requested pressure;
    # the measured average is separately recorded in its native log.
    log_path=reports[0].parent/"calphy.log"
    log_text=log_path.read_text()
    match=re.findall(r"finalized vol/atom [^\n]+? at pressure ([-+0-9.eE]+)",log_text)
    if not match: raise ValueError("Calphy pressure-convergence evidence missing from log.")
    pressure=float(match[-1])
    f=float(results["free_energy"]); error=float(results["error"]); volume=float(avg["vol_atom"])
    diss=float(results["dissipation"])
    tol=metadata["input"]["tolerance"]
    if not np.isfinite([pressure,report_pressure,f,error,volume,diss]).all() or volume<=0 or error<0 or abs(diss)>tol["dissipation"]:
        raise ValueError("Invalid or excessively dissipative free-energy result.")
    if abs(pressure-target)>tol["pressure"]: raise ValueError("Mean pressure outside requested tolerance; converge pressure before combining.")
    # With explicit scalar pressure Calphy evaluates pV at the requested pressure.
    # Reject a report from a different ensemble or pressure; no second pV correction.
    if not np.isclose(report_pressure,target,atol=1e-6,rtol=0): raise ValueError("Report pressure differs from the requested isobar.")
    metadata=dict(metadata,report_sha256=sha256(reports[0].read_bytes()).hexdigest(),log_sha256=sha256(log_path.read_bytes()).hexdigest())
    record=row(metadata["element_A"],metadata["element_B"],metadata["phase"],xb,
        metadata["temperature_K"],f,"gibbs",target,metadata["reference_id"],"calphy_"+metadata["reference_phase"],
        calphy_report_eV_atom=f,reported_error_eV_atom=error,dissipation_eV_atom=diss,
        measured_pressure_bar=pressure,report_pressure_bar=report_pressure,volume_A3_atom=volume,
        n_atoms=metadata["n_atoms"])
    return save_result(Path(path),pd.DataFrame([record]),metadata)

def execute_calphy(path,metadata,timeout=7200):
    executable=shutil.which("calphy_kernel")
    if not executable: raise RuntimeError("Install Calphy and make calphy_kernel available on PATH.")
    binary=os.environ.get("CALPHY_LAMMPS_EXECUTABLE") or shutil.which("lmp")
    if not binary: raise RuntimeError("Configure CALPHY_LAMMPS_EXECUTABLE or put lmp on PATH.")
    path=Path(path).resolve()
    with (path/"launcher.log").open("w") as log:
        proc=subprocess.Popen([executable,"-i","input.yaml","-k","0","--validate"],cwd=path,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=(os.name=="posix"))
        try:
            code=proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            # Terminate the local child process group (including LAMMPS) on timeout.
            if os.name=="posix": os.killpg(proc.pid,signal.SIGKILL)
            else: proc.kill()
            proc.wait()
            raise
    if code: raise RuntimeError(f"Calphy failed (exit {code}); see {path/'launcher.log'}. No energy exported.")
    return collect_report(path,metadata)

def run_calphy_grid(manifest,root,execute=False,progress=None):
    """Stage (or run) explicit structure/phase/composition × temperature jobs.

    A complete grid is exported only after *every* requested job succeeds.
    Manifest is a trusted local input, not a browser-submitted execution script.
    """
    from ase.io import read
    from .common import temperatures
    a,b=manifest["elements"]
    ts=temperatures(manifest["temperatures_K"])
    if any(int(t)!=t for t in ts): raise ValueError("Calphy temperatures must be integer K.")
    states=manifest["states"]
    if not 1<=len(states)*len(ts)<=200: raise ValueError("Grid must request 1–200 jobs.")
    pressure=float(manifest.get("pressure_bar",0))
    settings=manifest.get("settings",{})
    allowed={"equil","switch","iterations","seed","small_steps","pressure_tol","dissipation_tol"}
    if set(settings)-allowed: raise ValueError("Unknown grid simulation setting.")
    root=run_directory(root)
    import json
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    jobs=[]; results=[]; seen=set()
    for state in states:
        rep=int(state.get("repeat",1))
        if not 1<=rep<=8: raise ValueError("Repeat must be 1–8.")
        atoms=read(state["structure"]).repeat((rep,)*3)
        validate_binary(a,b,atoms)
        x=atoms.get_chemical_symbols().count(b)/len(atoms)
        key=(state["phase"],x)
        if key in seen: raise ValueError("Duplicate phase/composition in grid manifest.")
        seen.add(key)
        for t in ts:
            path,meta=stage_calphy(a,b,state["phase"],atoms,int(t),pressure,state["reference_phase"],root,**settings)
            jobs.append((path,meta))
    (root/"jobs.json").write_text(json.dumps([{"job":p.name,"phase":m["phase"],"x_B":m["x_B"],"T":m["temperature_K"]} for p,m in jobs],indent=2))
    if execute:
        if not {0.,1.}<=set(x for _,x in seen): raise ValueError("A complete binary grid requires both elemental endpoints.")
        for i,(path,meta) in enumerate(jobs):
            if progress: progress(i,len(jobs),f"{meta['phase']} x_B={meta['x_B']:g} T={meta['temperature_K']:g}")
            results.append(execute_calphy(path,meta)[0])
        from .envelope import validate_samples
        combined=validate_samples(pd.concat(results,ignore_index=True))
        combined.to_csv(root/"free_energy_grid.csv",index=False)
    return root
