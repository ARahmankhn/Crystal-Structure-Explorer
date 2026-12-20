"""Isotropic quasi-harmonic Gibbs free energy from real volume-dependent phonons."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq
from ase.optimize import BFGS
from ase.io import write
from .common import row, temperatures, run_directory, save_result, validate_binary
from .phonons import harmonic_free_energy
from utils.atomistics.calculators import Backend

BAR_A3_PER_EV=1602176.634
GPA_PER_EV_A3=160.2176634

def minimize_volume(volumes, energies, pressure_bar=0.):
    """Fit cubic F(V) locally and perform a bracketed, convex Legendre transform."""
    v=np.asarray(volumes,float); f=np.asarray(energies,float)
    if v.shape!=f.shape or v.ndim!=1 or len(v)<5 or not np.isfinite([v,f]).all() or (v<=0).any() or not np.all(np.diff(v)>0) or not np.isfinite(pressure_bar):
        raise ValueError("QHA needs >=5 distinct increasing positive volumes and finite energies/pressure.")
    center=v.mean(); scale=(v[-1]-v[0])/2
    u=(v-center)/scale
    y=f+pressure_bar*v/BAR_A3_PER_EV
    # Subtract a constant energy reference for numerical conditioning.
    p=np.polynomial.Polynomial.fit(u,y-y.mean(),3,domain=[-1,1]).convert()
    d=p.deriv(); dd=d.deriv()
    if min(dd(u[0]),dd(u[-1]))<=0:
        raise ValueError("Nonconvex fitted volume interval: refine stable volume sampling.")
    if not d(u[0])<0<d(u[-1]):
        raise ValueError("Equilibrium volume not bracketed; extend the mechanically stable volume interval.")
    r=brentq(d,u[0],u[-1]); veq=center+scale*r
    return dict(equilibrium_volume_A3_atom=float(veq),gibbs_eV_atom=float(p(r)+y.mean()),
                bulk_modulus_GPa=float(veq*dd(r)/scale**2*GPA_PER_EV_A3),
                fit_rmse_eV_atom=float(np.sqrt(np.mean((p(u)+y.mean()-y)**2))))

def qha_free_energy(a,b,phase,atoms,model,t_values,root,pressure_bar=1.01325,
                    volume_factors=(.94,.97,1.,1.03,1.06),repeat=2,mesh=12,
                    displacement=.01,relax_positions=True,backend_factory=Backend,progress=None):
    validate_binary(a,b,atoms); ts=temperatures(t_values,allow_zero=True)
    factors=np.asarray(volume_factors,float)
    if factors.ndim!=1 or len(factors)<5 or len(factors)>15 or not np.isfinite(factors).all() or not np.all(np.diff(factors)>0) or factors.min()<.75 or factors.max()>1.3 or not factors.min()<1<factors.max():
        raise ValueError("Use 5–15 sorted volume ratios bracketing 1.0, within 0.75–1.30.")
    if not np.isfinite(pressure_bar): raise ValueError("Finite pressure required.")
    path=run_directory(root); backend=backend_factory(model,a,b)
    tables=[]; diagnostics=[]
    for i,factor in enumerate(factors):
        if progress: progress(i,len(factors),f"Volume {i+1}/{len(factors)} ({factor:.3f} V0)")
        scaled=atoms.copy(); scaled.set_cell(atoms.cell*factor**(1/3),scale_atoms=True)
        # Relax internal coordinates at fixed cell shape/volume. Reject incomplete relaxation.
        if relax_positions:
            d=path/f"relax-{i}"; d.mkdir()
            backend.prepare(scaled,d)
            opt=BFGS(scaled,logfile=str(d/"relax.log"))
            if not opt.run(fmax=.015,steps=200): raise ValueError(f"Internal relaxation failed at volume ratio {factor:g}.")
            scaled.calc=None; write(d/"relaxed.extxyz",scaled)
        tab,meta,folder=harmonic_free_energy(a,b,phase,scaled,model,ts,path,
            repeat=repeat,mesh=mesh,displacement=displacement,backend_factory=lambda *_:backend)
        tables.append(tab.assign(volume_factor=factor))
        diagnostics.append({"volume_factor":float(factor),"phonon_run":folder.name,
                            "minimum_frequency_THz":meta["minimum_frequency_THz"]})
    samples=pd.concat(tables,ignore_index=True); samples.to_csv(path/"volume_samples.csv",index=False)
    ref=samples.reference_id.iloc[0]
    if samples.reference_id.nunique()!=1: raise RuntimeError("QHA volume model references changed.")
    records=[]
    for t,g in samples.groupby("temperature_K",sort=True):
        g=g.sort_values("volume_A3_atom")
        result=minimize_volume(g.volume_A3_atom,g.free_energy_eV_atom,pressure_bar)
        records.append(row(a,b,phase,g.x_B.iloc[0],t,result.pop("gibbs_eV_atom"),"gibbs",pressure_bar,ref,
            "static+quasiharmonic_phonopy",**result))
    table=pd.DataFrame(records)
    table["thermal_expansion_per_K"]=(np.gradient(table.equilibrium_volume_A3_atom,table.temperature_K)/table.equilibrium_volume_A3_atom if len(table)>1 else np.nan)
    return save_result(path,table,{"model":backend.provenance,"reference_id":ref,"pressure_bar":float(pressure_bar),
        "volume_factors":factors.tolist(),"phonon_runs":diagnostics,"fit":"local convex cubic F(V)+PV; no volume extrapolation",
        "relax_internal_positions":bool(relax_positions),
        "limitation":"Isotropic QHA for ordered solids only. No configurational, electronic, magnetic or explicit anharmonic free energy; inspect volume-fit residuals, stability and convergence. No pressure-dependent cell-shape relaxation."})
