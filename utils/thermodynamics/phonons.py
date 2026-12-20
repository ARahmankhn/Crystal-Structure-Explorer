"""Finite-displacement harmonic Helmholtz energies from actual ASE forces."""
from importlib.metadata import version
import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import write
from .common import KJMOL_PER_EV, reference_id, run_directory, row, save_result, temperatures, validate_binary
from utils.atomistics.calculators import Backend

def harmonic_free_energy(a,b,phase,atoms,model,t_values,root,repeat=2,mesh=12,
                         displacement=0.01,force_tol=0.03,imaginary_tol=0.1,
                         backend_factory=Backend,progress=None):
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    validate_binary(a,b,atoms)
    ts=temperatures(t_values,allow_zero=True)
    if repeat not in (1,2,3,4) or not 2<=mesh<=30 or len(atoms)*repeat**3>512:
        raise ValueError("Choose a 1–4 repeat, 2–30 mesh and at most 512 supercell atoms.")
    if not 0.001<=displacement<=0.05 or not 0<force_tol<=0.1 or not 0<=imaginary_tol<=0.15:
        raise ValueError("Invalid harmonic calculation tolerances.")
    path=run_directory(root)
    backend=backend_factory(model,a,b)
    original=atoms.copy()
    backend.prepare(original,path/"static")
    e0=float(original.get_potential_energy())/len(atoms)
    fmax=float(np.linalg.norm(original.get_forces(),axis=1).max())
    if not np.isfinite([e0,fmax]).all() or fmax>force_tol:
        raise ValueError(f"Unrelaxed input at the requested volume: maximum force {fmax:.4g} eV/Å. Relax geometry first.")
    write(path/"input.extxyz",atoms)
    unit=PhonopyAtoms(symbols=atoms.get_chemical_symbols(),cell=atoms.cell.array,
                      scaled_positions=atoms.get_scaled_positions())
    phonon=Phonopy(unit,supercell_matrix=np.eye(3,dtype=int)*repeat,primitive_matrix=np.eye(3))
    phonon.generate_displacements(distance=displacement,is_plusminus=True)
    forces=[]
    for i,cell in enumerate(phonon.supercells_with_displacements):
        if progress: progress(i,len(phonon.supercells_with_displacements),f"Displacement {i+1}")
        displaced=Atoms(cell.symbols,scaled_positions=cell.scaled_positions,cell=cell.cell,pbc=True)
        backend.prepare(displaced,path/f"displacement-{i:04d}")
        f=np.asarray(displaced.get_forces(),float)
        if not np.isfinite(f).all():
            raise ValueError("Non-finite displaced forces.")
        forces.append(f-f.mean(axis=0))
    np.save(path/"forces.npy",forces)
    phonon.forces=forces
    phonon.produce_force_constants(show_drift=False)
    phonon.symmetrize_force_constants(show_drift=False)
    phonon.run_mesh([mesh]*3,is_mesh_symmetry=True,is_gamma_center=False)
    freq=phonon.mesh.frequencies
    minimum=float(freq.min())
    if minimum < -imaginary_tol:
        raise ValueError(f"Dynamically unstable on sampled mesh: minimum frequency {minimum:.4f} THz. Harmonic free energy rejected.")
    cutoff=0.01
    # Exclude only tiny acoustic numerical artefacts; report their count.
    excluded=int((freq<cutoff).sum())
    phonon.run_thermal_properties(temperatures=ts,cutoff_frequency=cutoff,pretend_real=False)
    th=phonon.get_thermal_properties_dict()
    n=len(phonon.primitive)
    ref=reference_id(backend.provenance)
    x=atoms.get_chemical_symbols().count(b)/len(atoms)
    records=[]
    for t,f,s,cv in zip(th["temperatures"],th["free_energy"],th["entropy"],th["heat_capacity"]):
        fv=float(f)/KJMOL_PER_EV/n
        records.append(row(a,b,phase,x,t,e0+fv,"helmholtz",None,ref,"static+harmonic_phonopy",
            static_energy_eV_atom=e0,vibrational_helmholtz_eV_atom=fv,
            entropy_J_mol_atom_K=float(s)/n,heat_capacity_J_mol_atom_K=float(cv)/n,
            volume_A3_atom=atoms.cell.volume/len(atoms)))
    phonon.save(filename=str(path/"phonopy.yaml"),settings={"force_constants":True})
    return save_result(path,pd.DataFrame(records),{"model":backend.provenance,"reference_id":ref,
        "phonopy_version":version("phonopy"),"volume_A3_atom":atoms.cell.volume/len(atoms),
        "repeat":repeat,"mesh":[mesh]*3,"displacement_A":displacement,"max_input_force_eV_A":fmax,
        "minimum_frequency_THz":minimum,"excluded_mesh_modes_unweighted":excluded,
        "cutoff_frequency_THz":cutoff,"imaginary_tolerance_THz":imaginary_tol,
        "limitation":"Fixed-volume harmonic approximation; no configurational, magnetic, electronic or anharmonic entropy."})
