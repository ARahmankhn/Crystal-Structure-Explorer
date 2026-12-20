import json,os,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write
from utils.atomistics.calculators import ModelSpec
from utils.atomistics.runner import RelaxSpec
from utils.campaigns.sqs import optimize_sqs,generate_sqs_grid
from utils.campaigns.campaign import create_campaign,run_task,run_local,collect,task_lock,load_campaign
from utils.campaigns.active import rank_candidates,gp_residual
from utils.campaigns.hpc import stage_hpc
from utils.thermodynamics.mace_ti import TISettings,run_ti,integrate_windows,log_acceptance,reference_conditions,check_reference
from utils.campaigns.ti_grid import create_ti_grid,run_ti_task,collect_ti_grid
from utils.thermodynamics.common import KB

MACE=ModelSpec("MACE","small")
CHG=ModelSpec("CHGNet","0.3.0")
DFT=ModelSpec("DFT (Quantum ESPRESSO)","PBE",pseudopotentials_acknowledged=True)

class FixtureBackend:
    """Real EMT, different known energy shifts by model; NOT DFT or MLIP evidence."""
    def __init__(self,spec,a,b):
        self.provenance={"engine":"EMT fixture", "label":spec.engine}
        self.shift={"MACE":.2,"CHGNet":.4,"DFT (Quantum ESPRESSO)":.1}[spec.engine]
    def prepare(self,atoms,path):atoms.calc=ShiftedEMT(self.shift)

class ShiftedEMT(EMT):
    def __init__(self,shift):super().__init__();self.shift=shift
    def calculate(self,atoms=None,properties=("energy",),system_changes=None):
        from ase.calculators.calculator import all_changes
        super().calculate(atoms,properties,all_changes if system_changes is None else system_changes)
        self.results["energy"]+=self.shift*len(self.atoms);self.results["free_energy"]+=self.shift*len(self.atoms)

def ref_factory(kind):return EMT(),{"engine":"ASE EMT test"}

def test_sqs_exact_count_determinism_and_improvement():
    a=optimize_sqs("Cu","Ni","FCC",.5,repeat=3,shells=3,steps=1000,seed=42)
    b=optimize_sqs("Cu","Ni","FCC",.5,repeat=3,shells=3,steps=1000,seed=42)
    assert len(a.atoms)==27 and a.diagnostics["n_B"]==14
    assert a.atoms.get_chemical_symbols()==b.atoms.get_chemical_symbols()
    assert a.diagnostics["pair_rmse"]<=a.diagnostics["initial_rmse"] and a.diagnostics["pair_rmse"]<.08
    # FCC first shell has 12 directed nearest neighbors per site.
    assert a.diagnostics["shells"][0]["directed_bonds"]==27*12
    with pytest.raises(ValueError):optimize_sqs("Cu","Ni","HCP",.5,repeat=5)
    with pytest.raises(ValueError):generate_sqs_grid("Cu","Ni",["FCC"],[.49,.50],repeat=2,steps=10,ordered=False)

def make(tmp_path):
    c,d=generate_sqs_grid("Cu","Ni",["FCC"],[.25,.5,.75],repeat=2,steps=200,seeds=1,ordered=False)
    return create_campaign(tmp_path/"campaign","Cu","Ni",c,[MACE,CHG,DFT],diagnostics=d)

def test_campaign_resume_and_active_learning(tmp_path):
    p=make(tmp_path);_,m=load_campaign(p,True)
    assert len(m["tasks"])==15
    tab,h=collect(p);assert len(tab)==15 and set(tab.status)=={"pending_or_interrupted"}
    r=run_task(p,0,backend_factory=FixtureBackend)
    assert r["status"]=="ok" and run_task(p,0,True,backend_factory=FixtureBackend)["attempt"]==r["attempt"]
    with task_lock(p/"test.lock") as own:assert own
    ids=[t["index"] for t in m["tasks"] if t["model_index"] in (0,1)]
    run_local(p,ids,backend_factory=FixtureBackend)
    tab,h=collect(p,True)
    assert h[0]["complete"] and h[1]["complete"] and not h[2]["complete"]
    df=rank_candidates(p,2,budget=3);assert df.selected.sum()==3 and df.iloc[:2].pure_reference_priority.all()
    run_local(p,df[df.selected].task.tolist(),backend_factory=FixtureBackend)
    next_df=rank_candidates(p,2,budget=1);assert len(next_df)==2
    run_task(p,int(next_df.iloc[0].task),backend_factory=FixtureBackend)
    df2=rank_candidates(p,2,1);assert df2.gp_enabled.all() and np.isfinite(df2.gp_residual_std_eV_atom).all()
    job=stage_hpc(p,tmp_path/"slurm","slurm",df2.task.tolist(),mpi_ranks=4,cpus=2)
    assert "--ntasks=4" in job.read_text() and "SLURM_ARRAY_TASK_ID" in job.read_text()
    assert subprocess.run(["bash","-n",str(job)]).returncode==0
    pbs=stage_hpc(p,tmp_path/"pbs","pbs",df2.task.tolist())
    assert "ARRAY_INDEX=0" in pbs.read_text() and "#PBS -J" not in pbs.read_text()
    assert subprocess.run(["bash","-n",str(pbs)]).returncode==0
    (p/"structures"/"0000.extxyz").write_text("modified")
    with pytest.raises(ValueError):run_task(p,0,backend_factory=FixtureBackend)

def test_bad_campaign_result_retry(tmp_path):
    p=make(tmp_path)
    class Bad:
        def __init__(self,*args):raise RuntimeError("deliberate test failure")
    r=run_task(p,0,backend_factory=Bad);assert r["status"]=="failed"
    assert run_task(p,0,backend_factory=FixtureBackend)["status"]=="failed"
    assert run_task(p,0,True,backend_factory=FixtureBackend)["status"]=="ok"

def test_gp_and_ti_analytic():
    X=np.array([[0.],[1.]]);y=np.array([.01,.02])
    pred,std=gp_residual(X,y,np.array([[0.],[4.]]));assert std[0]<std[1]
    rows=[{"lambda":l,"replica":r,"delta_energy_eV_atom":.5+2*l} for l in (0,.5,1) for r in (0,1)]
    table,stats=integrate_windows(pd.DataFrame(rows));assert stats["delta_free_energy_eV_atom"]==pytest.approx(1.5)
    assert stats["coarse_grid_difference_eV_atom"]==pytest.approx(0.)
    assert log_acceptance(1.,300.,8,10,10)==pytest.approx(-1/(KB*300))
    assert log_acceptance(0.,300.,8,10,12,1.01325)==pytest.approx(9*np.log(1.2)-1.01325*2/1602176.634/(KB*300))

def test_ti_exact_offset_and_absolute_guard(tmp_path):
    atoms=bulk("Cu","fcc",a=3.61).repeat((2,2,2));atoms[1].symbol="Ni"
    kwargs=dict(temperature_K=600,lambda_count=3,burn_steps=3,production_steps=8,sample_interval=2,replicas=2)
    s=TISettings(**kwargs,ensemble="NPT")
    _,meta,path,free=run_ti("Cu","Ni","FCC_A1",atoms,MACE,s,tmp_path,"EMT",backend_factory=FixtureBackend,reference_factory=ref_factory)
    assert free is None and not (path/"free_energy.csv").exists()
    assert meta["delta_free_energy_eV_atom"]==pytest.approx(.2)
    record={**meta["reference_conditions"],"source":"analytic constant-offset fixture", "partition_convention":"test-only",
            "compatible_classical_partition_function_acknowledged":True,"free_energy_eV_atom":-.3,"sigma_eV_atom":.001}
    _,_,_,free=run_ti("Cu","Ni","FCC_A1",atoms,MACE,s,tmp_path,"EMT",record,FixtureBackend,ref_factory)
    assert free.kind.iloc[0]=="gibbs" and free.free_energy_eV_atom.iloc[0]==pytest.approx(-.1)
    with pytest.raises(ValueError):check_reference(dict(record,temperature_K=601),meta["reference_conditions"])
    s2=TISettings(**kwargs,ensemble="NVT")
    _,m2,_,_=run_ti("Cu","Ni","FCC_A1",atoms,MACE,s2,tmp_path,"EMT",backend_factory=FixtureBackend,reference_factory=ref_factory)
    assert m2["delta_free_energy_eV_atom"]==pytest.approx(.2)

def test_ti_grid_stage_resume_and_collect(tmp_path):
    atoms=bulk("Cu","fcc",a=3.61).repeat((2,2,2));structure=tmp_path/"cu.extxyz";write(structure,atoms)
    manifest={"elements":["Cu","Ni"],"model":{"engine":"MACE","model":"small"},"reference":"EMT",
           "settings":{"temperature_K":600,"lambda_count":3,"burn_steps":2,"production_steps":8,"sample_interval":2,"replicas":2},
           "states":[{"phase":"FCC_A1","structure":str(structure)}]}
    p=create_ti_grid(manifest,tmp_path/"grid")
    job=stage_hpc(p,tmp_path/"hpc","slurm");assert "ti-worker" in job.read_text()
    t,f=collect_ti_grid(p,True);assert f is None
    r=run_ti_task(p,0,backend_factory=FixtureBackend,reference_factory=ref_factory);assert r["status"]=="ok"
    assert run_ti_task(p,0,True,FixtureBackend,ref_factory)==r
    t,f=collect_ti_grid(p,True);assert f is None and not (p/"gibbs_grid.csv").exists()

def test_predict_bridge(tmp_path):
    from utils.assessment.examples import synthetic_gibbs
    from utils.campaigns.predict import predict
    result,fit,path=predict(synthetic_gibbs(),tmp_path/"prediction",temperature_count=5,composition_count=11)
    assert len(result.conditions)==55 and (path/"fitted.tdb").exists()
    with pytest.raises(ValueError):predict(synthetic_gibbs().assign(kind="helmholtz",pressure_bar=np.nan),tmp_path/"bad")

@pytest.mark.skipif(os.getenv("RUN_V05_MACE_SMOKE")!="1",reason="Opt-in actual checkpoint campaign and TI")
def test_real_mace_ti(tmp_path):
    pytest.importorskip("mace")
    atoms=bulk("Cu","fcc",a=3.62).repeat((2,2,2));atoms[1].symbol="Ni"
    _,meta,_,free=run_ti("Cu","Ni","FCC_A1",atoms,MACE,TISettings(temperature_K=900,lambda_count=3,burn_steps=2,production_steps=8,sample_interval=2,replicas=2),tmp_path,"EMT")
    assert free is None and np.isfinite(meta["delta_free_energy_eV_atom"])

def test_absolute_ti_grid_exports_only_complete_compatible_states(tmp_path):
    s=TISettings(temperature_K=600,lambda_count=3,burn_steps=2,production_steps=8,sample_interval=2,replicas=2)
    from dataclasses import asdict
    states=[]
    for el in ["Cu","Ni"]:
        atoms=bulk(el,"fcc",a=3.6).repeat((2,2,2));p=tmp_path/f"{el}.extxyz";write(p,atoms)
        cond=reference_conditions("Cu","Ni","FCC_A1",atoms,s,{"engine":"ASE EMT test"})
        ref={**cond,"source":"constant offset fixture","partition_convention":"fixture-compatible",
             "compatible_classical_partition_function_acknowledged":True,"free_energy_eV_atom":-.3,"sigma_eV_atom":.001}
        states.append({"structure":str(p),"phase":"FCC_A1","absolute_reference":ref})
    manifest={"elements":["Cu","Ni"],"model":{"engine":"MACE","model":"small"},"reference":"EMT","settings":asdict(s),"states":states}
    p=create_ti_grid(manifest,tmp_path/"absolute-grid")
    run_ti_task(p,0,backend_factory=FixtureBackend,reference_factory=ref_factory)
    assert collect_ti_grid(p,True)[1] is None
    run_ti_task(p,1,backend_factory=FixtureBackend,reference_factory=ref_factory)
    _,grid=collect_ti_grid(p,True)
    assert len(grid)==2 and grid.kind.eq("gibbs").all()
    assert np.allclose(grid.free_energy_eV_atom,-.1) and (p/"gibbs_grid.csv").exists()
