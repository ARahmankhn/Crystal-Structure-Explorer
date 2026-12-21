import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from utils.thermodynamics.common import KB,row
from utils.thermodynamics.envelope import validate_samples,phase_map,temperature_range
from utils.thermodynamics.configurational import integrate_beta

def sample(phase,x,t,e,kind="gibbs",ref="same",p=0.,method="test"):
    return row("Cu","Ni",phase,x,t,e,kind,p,ref,method)

def test_exact_noninteracting_beta_integration():
    from math import comb,log
    n=16; nb=8; beta=np.array([0.,1.,4.,12.])
    e=np.full_like(beta,-3.0)
    f=integrate_beta(beta,e,n,nb)
    assert np.allclose(f,-3-np.log(comb(n,nb))/n/beta[1:])
    assert np.allclose(integrate_beta(beta,e,n,0),-3)

def test_two_phase_ties_and_lever_rule():
    samples=pd.DataFrame([sample("ALPHA",0,500,0.),sample("ALPHA",.25,500,-.1),
        sample("BETA",.75,500,-.2),sample("BETA",1,500,0.)])
    grid,ties,_=phase_map(samples,[500],nx=5)
    at=grid[grid.x_B==.5].iloc[0]
    assert at.region=="ALPHA + BETA"
    assert at.fraction_right==pytest.approx(.5)
    assert at.free_energy_eV_atom==pytest.approx(-.15)
    assert at.formation_free_energy_eV_atom==pytest.approx(-.15)
    assert len(ties)==1
    assert len(grid)==5

def test_same_phase_miscibility_gap_and_pure_endpoints():
    data=pd.DataFrame([sample("FCC",0,300,0),sample("FCC",.5,300,.1),sample("FCC",1,300,0)])
    grid,ties,_=phase_map(data,[300],nx=5)
    assert grid.iloc[2].region=="FCC + FCC (miscibility gap)"
    assert grid.iloc[0].region==grid.iloc[-1].region=="FCC"
    assert len(ties)==1

def test_temperature_interpolation_and_phase_change():
    records=[sample(p,x,t,e) for x in (0.,.5,1.) for t in (100.,300.)
             for p,e in [("S",0.),("L",(200-t)*.001)]]
    grid,_,_=phase_map(pd.DataFrame(records),[100,200,300],nx=5)
    assert set(grid[grid.temperature_K==100].region)=={"S"}
    assert set(grid[grid.temperature_K==300].region)=={"L"}
    assert grid[grid.temperature_K==200].region.str.contains("L / S").all()

def test_reject_mix_references_pressure_types_extrapolation_and_duplicates():
    data=pd.DataFrame([sample("FCC",0,300,0),sample("FCC",1,300,0)])
    for col,value in [("reference_id","other"),("pressure_bar",1.),("kind","helmholtz"),("element_B","Al")]:
        invalid=data.copy(); invalid.loc[1,col]=value
        with pytest.raises(ValueError): validate_samples(invalid)
    with pytest.raises(ValueError): phase_map(data,[301])
    with pytest.raises(ValueError): validate_samples(pd.concat([data,data]))
    with pytest.raises(ValueError): validate_samples(data.head(1))
    h=data.assign(kind="helmholtz",pressure_bar=np.nan)
    h.loc[1,"method"]="other"
    with pytest.raises(ValueError): validate_samples(h)

class EMTBackend:
    def __init__(self,*args): self.provenance={"engine":"ASE EMT integration test"}
    def prepare(self,atoms,path):
        from ase.calculators.emt import EMT
        atoms.calc=EMT()

def test_real_phonopy_force_displacements(tmp_path):
    pytest.importorskip("phonopy")
    from ase.build import bulk
    from utils.thermodynamics.phonons import harmonic_free_energy
    df,meta,path=harmonic_free_energy("Cu","Ni","FCC",bulk("Cu","fcc",a=3.59),None,[0,300,800],tmp_path,
        repeat=2,mesh=8,backend_factory=EMTBackend)
    assert df.vibrational_helmholtz_eV_atom.iloc[0]>0
    assert df.vibrational_helmholtz_eV_atom.is_monotonic_decreasing
    assert df.entropy_J_mol_atom_K.iloc[0]==pytest.approx(0)
    assert df.heat_capacity_J_mol_atom_K.iloc[-1]==pytest.approx(3*8.314,rel=.05)
    assert (path/"forces.npy").is_file() and (path/"phonopy.yaml").is_file()
    assert meta["minimum_frequency_THz"]>=-.1

def test_real_icet_canonical_sampling(tmp_path):
    pytest.importorskip("icet")
    from utils.thermodynamics.configurational import configurational_free_energy
    df,meta,path=configurational_free_energy("Cu","Ni","FCC","FCC",None,[400,1000],tmp_path,n_train=12,
        compositions=(0,.5,1),burn_sweeps=5,production_sweeps=10,beta_steps=4,backend_factory=EMTBackend)
    assert len(df)==6 and np.isfinite(df.free_energy_eV_atom).all()
    for x in (0.,1.):
        g=df[df.x_B==x]
        assert g.free_energy_eV_atom.iloc[0]==pytest.approx(g.free_energy_eV_atom.iloc[1])
    mix=df[df.x_B==.5]
    assert mix.free_energy_eV_atom.iloc[1]<mix.free_energy_eV_atom.iloc[0]
    assert meta["holdout_rmse_eV_atom"]>=0 and (path/"cluster_expansion.ce").is_file()

def test_calphy_report_validation(tmp_path):
    pytest.importorskip("yaml")
    from utils.thermodynamics.calphy import collect_report
    import yaml
    info={"element_A":"Cu","element_B":"Ni","phase":"FCC","x_B":.5,"temperature_K":300,
          "pressure_bar":0.,"reference_phase":"solid","n_atoms":108,"reference_id":"sha",
          "input":{"tolerance":{"pressure":100.,"dissipation":.005}}}
    d=tmp_path/"report"; d.mkdir()
    for name in ("structure.data","input.yaml","potential.eam"): (tmp_path/name).write_text("fixture")
    h=hashlib.sha256(b"fixture").hexdigest()
    info.update(model={"potential_sha256":h},structure_data_sha256=h,input_yaml_sha256=h)
    (d/"averaging.log.lammps").write_text("LAMMPS (22 Jul 2025 - Update 4)\n")
    payload={"input":{"temperature":300,"pressure":0,"element":"Cu Ni","concentration":"0.5 0.5"},
             "average":{"vol_atom":12.},"results":{"unit":"eV/atom","free_energy":-4.,"error":.001,"dissipation":.002}}
    (d/"calphy.log").write_text("finalized vol/atom 12.0 at pressure 50.0\n")
    f=d/"report.yaml"; f.write_text(yaml.safe_dump(payload))
    df,_,_=collect_report(tmp_path,info)
    assert df.free_energy_eV_atom.iloc[0]==pytest.approx(-4.)
    assert df.measured_pressure_bar.iloc[0]==50.
    payload["results"]["dissipation"]=.1; f.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError): collect_report(tmp_path,info)

def test_real_calphy_optional(tmp_path):
    if os.getenv("RUN_CALPHY_SMOKE")!="1": pytest.skip("Opt-in LAMMPS/Calphy integration")
    pytest.importorskip("calphy")
    from ase.build import bulk
    from utils.thermodynamics.calphy import stage_calphy,execute_calphy
    path,meta=stage_calphy("Cu","Ni","FCC-Cu",bulk("Cu","fcc",a=3.62,cubic=True).repeat(3),
        300,0,"solid",tmp_path,equil=2000,switch=4000,iterations=2,small_steps=2000,
        pressure_tol=1000,dissipation_tol=.05)
    df,_,_=execute_calphy(path,meta,timeout=180)
    assert len(df)==1 and df.free_energy_eV_atom.iloc[0]<0
    assert df.kind.iloc[0]=="gibbs"

def test_ml_phonopy_optional(tmp_path):
    if os.getenv("RUN_MLIP_SMOKE")!="1": pytest.skip("Opt-in pretrained engines")
    pytest.importorskip("phonopy")
    from ase.build import bulk
    from utils.thermodynamics.phonons import harmonic_free_energy
    from utils.atomistics.calculators import ModelSpec
    for engine,model,v in [("MACE","small",11.76147025),("CHGNet","0.3.0",11.787970843627617)]:
        df,meta,_=harmonic_free_energy("Cu","Ni","FCC-Cu",bulk("Cu","fcc",a=(4*v)**(1/3)),
                       ModelSpec(engine,model),[0,300],tmp_path,repeat=2,mesh=8)
        assert df.vibrational_helmholtz_eV_atom.iloc[0]>0
        assert meta["model"]["checkpoint_tensor_sha256"]


def test_calphy_grid_staging_optional(tmp_path):
    if os.getenv("RUN_CALPHY_SMOKE")!="1": pytest.skip("Opt-in potential test")
    pytest.importorskip("calphy")
    from utils.thermodynamics.calphy import run_calphy_grid
    from ase.build import bulk
    from ase.io import write
    states=[]
    for symbol in ["Cu","Ni"]:
        structure=tmp_path/(symbol+".extxyz")
        write(structure,bulk(symbol,"fcc",cubic=True).repeat(2))
        states.append({"phase":"FCC-"+symbol,"structure":str(structure),"reference_phase":"solid"})
    path=run_calphy_grid({"elements":["Cu","Ni"],"states":states,"temperatures_K":[300,500]},tmp_path/"jobs")
    jobs=json.loads((path/"jobs.json").read_text())
    assert len(jobs)==4 and not (path/"free_energy_grid.csv").exists()
    for job in jobs:
        assert (path/job["job"]/"input.yaml").is_file()


def test_collinear_intermediate_compound_is_degenerate():
    data=pd.DataFrame([sample("A",0,300,0),sample("AB",.5,300,-.2),sample("B",1,300,-.4)])
    grid,ties,_=phase_map(data,[300],nx=5)
    assert grid.iloc[2].region=="A / AB / B (degenerate)"
    assert np.isnan(grid.iloc[2].fraction_right)
    assert len(ties)==1
