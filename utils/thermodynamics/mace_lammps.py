"""Single-rank LAMMPS MD driven by actual ASE MACE forces via fix external."""
from pathlib import Path
import json, os, re, shutil, subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import write
from ase.data import atomic_numbers
from utils.atomistics.calculators import Backend,ModelSpec
from .common import run_directory,validate_binary,reference_id

EV_A3_TO_BAR=1602176.634

def _quote(path):
    # File paths are operator/local generated, not arbitrary script strings.
    s=str(Path(path).resolve())
    if any(c in s for c in '"\n\r$'): raise ValueError("Unsupported character in path.")
    return '"'+s+'"'

def _structure(path,atoms):
    species=sorted(set(atoms.get_chemical_symbols()))
    write(path/"structure.data",atoms,format="lammps-data",atom_style="atomic",masses=True,specorder=species)
    return species

def _current(lmp,species,n,coords=None,tags=None):
    nlocal=lmp.extract_global("nlocal")
    if nlocal!=n: raise RuntimeError("MACE Python callback requires a single MPI rank with all atoms local.")
    lo,hi,xy,yz,xz,pbc,_=lmp.extract_box()
    cell=[[hi[0]-lo[0],0,0],[xy,hi[1]-lo[1],0],[xz,yz,hi[2]-lo[2]]]
    xyz=np.array(lmp.numpy.extract_atom("x")[:n] if coords is None else coords,copy=True)
    ids=np.array(lmp.numpy.extract_atom("id")[:n] if tags is None else tags,copy=True)
    types=np.array(lmp.numpy.extract_atom("type")[:n],copy=True)
    if len(set(ids))!=n or (types<1).any() or (types>len(species)).any():
        raise RuntimeError("Invalid LAMMPS atom IDs/types.")
    atoms=Atoms([species[k-1] for k in types],positions=xyz-np.asarray(lo),cell=cell,pbc=[bool(k) for k in pbc])
    return atoms,ids

def run_mace_md(a,b,atoms,model,root,temperature_K=300.,steps=100,timestep_ps=.001,
                ensemble="NVT",pressure_bar=1.01325,seed=42,sample_interval=10,
                backend_factory=Backend,progress=None):
    """NVE/NVT/NPT pilot trajectories. No thermodynamic integration or free energy."""
    validate_binary(a,b,atoms)
    if model.engine!="MACE": raise ValueError("Select a MACE checkpoint.")
    if len(atoms)<2 or len(atoms)>2048 or ensemble not in ("NVE","NVT","NPT") or not 1<=steps<=100000 or not 1<=sample_interval<=steps or not .00005<=timestep_ps<=.005 or not 0<temperature_K<=5000 or not np.isfinite(pressure_bar) or not 1<=seed<900000000:
        raise ValueError("Invalid MD settings; 2–2048 atoms required.")
    from lammps import lammps
    path=run_directory(root); species=_structure(path,atoms)
    backend=backend_factory(model,a,b); n=len(atoms)
    lmp=lammps(cmdargs=["-screen","none","-log",str(path/"log.lammps")])
    errors=[]; latest={}
    try:
        if not lmp.has_style("fix","external"): raise RuntimeError("LAMMPS lacks fix external (EXTRA-FIX).")
        if lmp.extract_setting("world_size")!=1: raise RuntimeError("Use one MPI rank only.")
        lmp.commands_list(["units metal","atom_style atomic","atom_modify map yes sort 0 0.0","boundary p p p",
            "newton on",f"read_data {_quote(path/'structure.data')}","pair_style zero 1.0","pair_coeff * *",
            "fix ml all external pf/callback 1 1","fix_modify ml energy yes virial yes","thermo_style custom step temp pe ke etotal press vol pxx pyy pzz pxy pxz pyz","thermo_modify norm no","thermo 1"])
        def callback(_,step,nlocal,tag,x,fext):
            try:
                if errors: fext[:]=0.; return
                if nlocal!=n: raise RuntimeError("Atom count changed or multiple ranks; abort.")
                current,ids=_current(lmp,species,n,x,tag)
                backend.prepare(current,path)
                e=float(current.get_potential_energy()); fs=np.asarray(current.get_forces(),float)
                s=np.asarray(current.get_stress(),float)
                if not np.isfinite([e,*fs.ravel(),*s]).all(): raise RuntimeError("Non-finite MACE result.")
                fext[:]=fs
                lmp.fix_external_set_energy_global("ml",e)
                # ASE tensile-positive stress -> LAMMPS compressive-positive virial.
                lmp.fix_external_set_virial_global("ml",(-s[[0,1,2,5,4,3]]*current.get_volume()).tolist())
                latest.update(e=e,forces=fs.copy(),stress=s.copy(),ids=ids.copy())
            except Exception as exc:
                errors.append(str(exc)); fext[:]=0.
        lmp.set_fix_external_callback("ml",callback)
        lmp.command("run 0")
        if errors or not latest: raise RuntimeError(f"MACE callback failed: {errors}")
        lf=np.array(lmp.numpy.extract_atom("f")[:n],copy=True); le=lmp.get_thermo("pe")
        pressure=np.array([lmp.get_thermo(k) for k in ("pxx","pyy","pzz","pyz","pxz","pxy")])
        expected=-latest["stress"]*EV_A3_TO_BAR
        check={"energy_error_eV_atom":abs(le-latest["e"])/n,
               "max_force_error_eV_A":float(np.max(np.abs(lf-latest["forces"]))),
               "max_virial_pressure_error_bar":float(np.max(np.abs(pressure-expected)))}
        if check["energy_error_eV_atom"]>1e-7 or check["max_force_error_eV_A"]>1e-7 or check["max_virial_pressure_error_bar"]>max(.1,1e-5*np.max(np.abs(expected))):
            raise RuntimeError(f"ASE↔LAMMPS coupling check failed: {check}")
        lmp.command(f"timestep {timestep_ps:.12g}")
        lmp.command(f"velocity all create {temperature_K:.12g} {seed} mom yes rot no dist gaussian")
        if ensemble=="NVE": cmd="fix integrate all nve"
        elif ensemble=="NVT": cmd=f"fix integrate all nvt temp {temperature_K:.12g} {temperature_K:.12g} {100*timestep_ps:.12g}"
        else: cmd=f"fix integrate all npt temp {temperature_K:.12g} {temperature_K:.12g} {100*timestep_ps:.12g} iso {pressure_bar:.12g} {pressure_bar:.12g} {1000*timestep_ps:.12g}"
        lmp.command(cmd); records=[]
        for start in range(0,steps,sample_interval):
            count=min(sample_interval,steps-start)
            # Each callback error is trapped; no output published on a failed chunk.
            lmp.command(f"run {count}")
            if errors: raise RuntimeError(f"MACE callback failed: {errors[0]}")
            if lmp.get_natoms()!=n: raise RuntimeError("Atoms lost during MD.")
            v=[float(lmp.get_thermo(k)) for k in ("step","temp","pe","ke","etotal","press","vol")]
            if not np.isfinite(v).all(): raise RuntimeError("Non-finite MD trajectory.")
            records.append(dict(step=int(v[0]),time_ps=v[0]*timestep_ps,temperature_K=v[1],
                       potential_eV_atom=v[2]/n,kinetic_eV_atom=v[3]/n,total_eV_atom=v[4]/n,
                       pressure_bar=v[5],volume_A3_atom=v[6]/n))
            if progress: progress(start+count-1,steps,f"MD step {start+count}/{steps}")
        final,ids=_current(lmp,species,n); write(path/"final.extxyz",final[np.argsort(ids)])
        table=pd.DataFrame(records); table.to_csv(path/"trajectory.csv",index=False)
        meta={"model":backend.provenance,"reference_id":reference_id(backend.provenance),
              "lammps_version":lmp.version(),"coupling":"single rank fix external + ASE MACE",
              "ensemble":ensemble,"target_temperature_K":float(temperature_K),"target_pressure_bar":float(pressure_bar) if ensemble=="NPT" else None,
              "steps":steps,"sample_interval":sample_interval,"timestep_ps":timestep_ps,"seed":seed,"n_atoms":n,
              "initial_coupling_check":check,"limitation":"MD pilot only. No thermodynamic integration, solid/liquid identification, or free energy. Single-process Python callback; converge time step, size and duration."}
        (path/"provenance.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        return table,meta,path
    finally: lmp.close()

def stage_native_mace(a,b,atoms,root,temperature_K=300.,steps=1000,mode="mace"):
    """Stage native pair-style input for a trusted locally exported checkpoint."""
    validate_binary(a,b,atoms)
    if mode not in ("mace","mliap") or not 0<temperature_K<=5000 or not 0<=steps<=1000000: raise ValueError("Invalid native MACE job.")
    model=Path(os.environ.get("ALLOYPHASE_MACE_LAMMPS_MODEL","")).expanduser()
    if not os.environ.get("ALLOYPHASE_MACE_LAMMPS_MODEL") or not model.is_file(): raise RuntimeError("Configure ALLOYPHASE_MACE_LAMMPS_MODEL with trusted native export.")
    path=run_directory(root); elements=_structure(path,atoms)
    # Do not redistribute the model; link within local compute directory.
    (path/"model.pt").symlink_to(model.resolve())
    pair=("pair_style mace no_domain_decomposition\npair_coeff * * model.pt "+" ".join(elements) if mode=="mace" else
          "pair_style mliap unified model.pt 0\npair_coeff * * "+" ".join(elements))
    script=f"""units metal
atom_style atomic
atom_modify map yes
newton on
boundary p p p
read_data structure.data
{pair}
timestep 0.001
thermo_style custom step temp pe ke etotal press vol
thermo 100
run 0
velocity all create {temperature_K:.12g} 42 mom yes dist gaussian
fix integrate all nvt temp {temperature_K:.12g} {temperature_K:.12g} 0.1
run {steps}
write_data final.data
"""
    (path/"in.mace").write_text(script)
    with model.open("rb") as f: h=__import__("hashlib").file_digest(f,"sha256").hexdigest()
    meta={"mode":mode,"model_sha256":h,"species":elements,"temperature_K":temperature_K,"steps":steps,
          "state":"staged only; native plugin compatibility and force/energy equivalence must be verified before MD"}
    (path/"provenance.json").write_text(json.dumps(meta,indent=2))
    return path
