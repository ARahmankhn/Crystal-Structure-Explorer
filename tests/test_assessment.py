import os
import json
import numpy as np
import pandas as pd
import pytest
from ase.build import bulk
from utils.thermodynamics.qha import minimize_volume,qha_free_energy,BAR_A3_PER_EV
from utils.assessment.fitting import fit_gibbs,save_fit,load_fit,energy,tdb_text,EV_J_MOL
from utils.assessment.examples import synthetic_gibbs,real_observations
from utils.assessment.validation import coefficient_draws,validate_experiment,boundary_bands,exclude_calibration_overlap
from utils.thermodynamics.common import row
from utils.equilibrium import calculate_binary
from io import StringIO

def test_qha_legendre_transform():
    v=np.linspace(9,15,7); f=.03*(v-12)**2-4
    p=.06*BAR_A3_PER_EV
    r=minimize_volume(v,f,p)
    assert r["equilibrium_volume_A3_atom"]==pytest.approx(11)
    assert r["gibbs_eV_atom"]==pytest.approx(-4+.03+.06*11)
    assert r["bulk_modulus_GPa"]==pytest.approx(11*.06*160.2176634)
    with pytest.raises(ValueError): minimize_volume(v,-f)
    with pytest.raises(ValueError): minimize_volume(v,f,10*BAR_A3_PER_EV)

def test_real_qha_phonopy(tmp_path):
    pytest.importorskip("phonopy")
    from test_thermodynamics import EMTBackend
    tab,meta,path=qha_free_energy("Cu","Ni","FCC",bulk("Cu","fcc",a=3.59),None,[0,300,600],tmp_path,
        volume_factors=(.92,.96,1.,1.04,1.08,1.12,1.16),repeat=2,mesh=8,backend_factory=EMTBackend)
    assert len(tab)==3 and tab.kind.eq("gibbs").all()
    assert tab.equilibrium_volume_A3_atom.is_monotonic_increasing
    assert (tab.bulk_modulus_GPa>0).all() and (path/"volume_samples.csv").is_file()

def test_fit_export_pycalphad_and_reference_safety(tmp_path):
    fit=fit_gibbs(synthetic_gibbs())
    assert fit.diagnostics.n_holdout.sum()==2 and fit.diagnostics.train_rmse_meV_atom.max()<1
    assert np.min(np.linalg.eigvalsh(fit.covariance))>=-1e-15
    path=save_fit(fit,tmp_path); reopened=load_fit(path/"model.json")
    assert np.allclose(reopened.coefficients,fit.coefficients)
    from pycalphad import Database,calculate
    for raw in (tdb_text(fit),tdb_text(fit,symbolic=True)):
        db=Database(StringIO(raw))
        for p in ("LIQUID","FCC_A1"):
            g=calculate(db,["CU","NI"],p,T=1500,P=101325,N=1,points=[[.7,.3]],output="GM")
            assert np.asarray(g.GM).item()/EV_J_MOL==pytest.approx(energy(fit,p,.3,1500),abs=2e-6)
    eq=calculate_binary(tdb_text(fit).encode(),"Cu","Ni",["FCC_A1","LIQUID"],[1500],[.28],101325)
    assert len(eq.vertices)==2
    d=synthetic_gibbs()
    for name,value in (("reference_id","different"),("pressure_bar",99),("kind","helmholtz")):
        bad=d.copy();bad.loc[0,name]=value
        with pytest.raises(ValueError): fit_gibbs(bad)
    with pytest.raises(ValueError): fit_gibbs(d[d.x_B.isin([0,.5,1])],order=3)
    with pytest.raises(ValueError): energy(fit,"LIQUID",.3,2500)

def test_compound_and_reverse_order():
    d=synthetic_gibbs().assign(element_A="Ni",element_B="Cu")
    extra=pd.DataFrame([row("Ni","Cu","AB2",2/3,t,-5+t/10000,"gibbs",1.01325,d.reference_id.iloc[0],"fixture",sigma_eV_atom=.0003,role="train") for t in (1000,1200,1400,1600,1800,2000)])
    f=fit_gibbs(pd.concat([d,extra],ignore_index=True))
    from pycalphad import Database,calculate
    db=Database(StringIO(tdb_text(f)))
    for phase,pts,x in [("AB2",[[1.,1.]],2/3),("LIQUID",[[.3,.7]],.3)]:
        g=calculate(db,["CU","NI"],phase,T=1500,P=101325,N=1,points=pts,output="GM")
        assert np.asarray(g.GM).item()/EV_J_MOL==pytest.approx(energy(f,phase,x,1500),abs=2e-6)

def test_independent_validation_bands():
    f=fit_gibbs(synthetic_gibbs())
    draws=coefficient_draws(f,10)
    data=real_observations()
    result,summary=validate_experiment(f,data,draws)
    assert len(result)==2 and summary.resolved.iloc[0]==2
    assert result.resolved_draw_fraction.eq(1).all()
    assert summary.rmse.iloc[0]<20
    assert result.published_uncertainty_K.iloc[1]==4
    with pytest.raises(ValueError): validate_experiment(f,data.assign(role="calibration"))
    with pytest.raises(ValueError): exclude_calibration_overlap(data,data.iloc[:1].assign(role="calibration"))
    bands=boundary_bands(f,"FCC_A1","LIQUID",[1100,1500,1900],draws,nx=401)
    assert len(bands)==6 and bands[bands.temperature_K==1500].resolved_draw_fraction.eq(1).all()
    assert bands[bands.temperature_K==1100].resolved_draw_fraction.eq(0).all()
    vac=fit_gibbs(synthetic_gibbs(1e-9))
    res,summary=validate_experiment(vac,real_observations(1e-9).iloc[:2])
    assert len(res)==2 and summary.resolved.iloc[0]==2

def test_espei_native_stage_and_optional_execution(tmp_path):
    pytest.importorskip("espei")
    from utils.assessment.espei_bridge import stage_espei,execute_espei,posterior_model
    f=fit_gibbs(synthetic_gibbs(1e-9))
    obs=real_observations(1e-9)
    obs.loc[obs.nominal_wt_percent_Ni==34.84,"role"]="calibration"
    path=stage_espei(f,obs,tmp_path,iterations=4,symbols=["VV0012","VV0014"])
    assert len(list((path/"datasets").glob("*.json")))==2
    assert len(pd.read_csv(path/"excluded_validation.csv"))==8
    assert json.loads(next((path/"datasets").glob("*.json")).read_text())["values"][0][1][2]==[None]
    if os.getenv("RUN_ESPEI_SMOKE")=="1":
        execute_espei(path); updated,draws,meta=posterior_model(f,path,10)
        assert draws.shape==(10,16) and meta["finite_states"]>0
        assert (path/"optimized.tdb").is_file()

def test_native_stage(tmp_path,monkeypatch):
    from utils.thermodynamics.mace_lammps import stage_native_mace
    m=tmp_path/"trusted.pt";m.write_text("test fixture, not executed")
    monkeypatch.setenv("ALLOYPHASE_MACE_LAMMPS_MODEL",str(m))
    p=stage_native_mace("Cu","Ni",bulk("Cu","fcc",cubic=True),tmp_path,mode="mliap")
    assert "pair_style mliap unified model.pt 0" in (p/"in.mace").read_text()

def test_real_mace_qha_and_lammps(tmp_path):
    if os.getenv("RUN_V04_MACE_SMOKE")!="1": pytest.skip("Opt-in official MACE and LAMMPS integration")
    pytest.importorskip("mace");pytest.importorskip("phonopy");pytest.importorskip("lammps")
    from utils.atomistics.calculators import ModelSpec
    from utils.thermodynamics.mace_lammps import run_mace_md
    model=ModelSpec("MACE","small",device="cpu")
    tab,_,_=qha_free_energy("Cu","Ni","FCC",bulk("Cu","fcc",a=3.62),model,[0,300],tmp_path,
        volume_factors=(.92,.96,1.,1.04,1.08,1.12,1.16),repeat=2,mesh=8,relax_positions=False)
    assert tab.equilibrium_volume_A3_atom.is_monotonic_increasing
    atoms=bulk("Cu","fcc",a=3.62).repeat((2,2,2)); atoms[1].symbol="Ni";atoms.positions[0,0]+=.02
    table,meta,_=run_mace_md("Cu","Ni",atoms,model,tmp_path,600,20,ensemble="NVE",sample_interval=5)
    assert len(table)==4 and abs(table.total_eV_atom.iloc[-1]-table.total_eV_atom.iloc[0])<.001
    assert meta["initial_coupling_check"]["max_force_error_eV_A"]<1e-7
