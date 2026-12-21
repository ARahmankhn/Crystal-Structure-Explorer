"""Numerical invariants, independent experimental holdout and UI regressions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from utils.kinetics.database import KineticDatabase
from utils.kinetics.thermochemistry import gibbs_table
from utils.kinetics.workflows import run
from utils.kinetics.mobility import fit_mobility
from utils.kinetics.openphase_bridge import native_material
from utils.phasefield.coupling import grain_growth

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/"data/benchmarks/kinetics_v07";V6=P.parent/"openphase_v06"
EUT=(V6/"synthetic_eutectic.tdb").read_bytes();PRE=(V6/"synthetic_precipitation.tdb").read_bytes()
DB=KineticDatabase.read((P/"kinetics.csv").read_bytes())
def cfg(task):return json.loads((P/(task+".json")).read_text())
def obs(file):return pd.read_csv(P/file)

def test_database_scope_and_covariance():
    d=DB.evaluate("chemical_diffusion",["Al","Cu"],"ALPHA",550,[.1,.9])
    assert np.all(d>0) and d[0]==d[1]
    with pytest.raises(ValueError,match="no extrapolation"):DB.evaluate("chemical_diffusion",["Cu","Al"],"ALPHA",550,.5)
    with pytest.raises(ValueError,match="no extrapolation"):DB.evaluate("chemical_diffusion",["Al","Cu"],"ALPHA",900,.5)
    with pytest.raises(ValueError,match="Overlapping"):KineticDatabase(pd.concat([DB.table,DB.table]))
    assert DB.draw(np.random.default_rng(42)).sha256!=DB.sha256

def test_multiphase_energy_mass_and_incompatible_phase():
    m,t=run("field",cfg("field"),EUT,DB)
    h,s=t["history"],t["snapshots"]
    assert m["phases"]==["ALPHA","BETA","LIQUID"]
    assert h.max_mass_error.max()<1e-12 and h.max_simplex_error.max()<1e-12
    assert h.free_energy_density_J_m3.iloc[-1]<h.free_energy_density_J_m3.iloc[0]
    assert np.all(np.diff(h.free_energy_density_J_m3)<=1e-3)
    assert np.allclose(s[m["phases"]].sum(axis=1),1)
    with pytest.raises(ValueError,match="single binary substitutional"):gibbs_table(PRE,"Ti","Ni",773,phases=["NI4TI3"])

def test_precipitation_and_uq():
    m,t=run("precipitation",cfg("precipitation"),PRE,DB)
    h=t["history"];u=m["coarsening_UQ"]
    assert h.mass_balance_error.max()<1e-12 and h.volume_fraction.max()<.1
    assert h.mean_radius_m.iloc[-1]>h.mean_radius_m.iloc[0]
    assert h.number_density_m3.iloc[-1]<h.number_density_m3.iloc[0]
    assert 0<u["q025"]<u["median"]<u["q975"] and u["valid_draws"]>=80

def test_ttt_cct_and_independent_holdout():
    m,t=run("ttt-cct",cfg("ttt-cct"),PRE,observations=obs("jmak.csv"))
    assert m["model"]["n"]==pytest.approx(1.5,rel=1e-4)
    assert m["validation"]["rmse_fraction"]<.03
    assert (t["ttt"].time_q025_s<t["ttt"].time_q975_s).all()
    assert t["cct"].time_s.isna().any()
    for _,g in t["cooling_curves"].groupby("cooling_rate_K_s"):assert np.all(np.diff(g.fraction)>=0)

def test_literature_rate_holdout_is_not_perfect():
    m,t=run("validation",cfg("validation"),observations=obs("al_sc_experimental.csv"))
    assert m["validation_rows"]==1 and m["relative_rmse"]==pytest.approx(.2492946,rel=1e-5)
    assert t["validation"].within_predictive_interval.all()
    assert t["validation"].T_K.iloc[0]==673.15

def test_mobility_and_real_provenance_guard():
    c=cfg("mobility");o=obs("mobility.csv");m,t=run("mobility",c,observations=o)
    assert m["metadata"]["data_status"]=="synthetic"
    assert t["mobility_database"].Q_J_mol.iloc[0]==pytest.approx(50000,rel=.005)
    assert t["mobility_database"].source.iloc[0].startswith("SYNTHETIC")
    with pytest.raises(ValueError,match="SHA256"):fit_mobility(o,{**c["metadata"],"data_status":"mlip_trajectory"})
    with pytest.raises(ValueError,match="acknowledge|Acknowledge"):fit_mobility(o,{**c["metadata"],"acknowledged_tracking":False})

def test_native_material():
    hand,_=grain_growth(EUT,"Al","Cu","ALPHA",.005,550)
    m,p=native_material("grain-growth",hand,DB,550,.005,[.005],{"sigma_J_m2":{"0_0":.1}})
    assert m["mobility_m4_J_s"]["0_0"]>0
    assert p["kinetic_sha256"]==DB.sha256
    with pytest.raises(ValueError):native_material("grain-growth",hand,DB,600,.005,[.005],{"sigma_J_m2":{"0_0":.1}})

def test_kinetics_ui():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=90).run()
    app.sidebar.radio[0].set_value("Kinetics, TTT/CCT & UQ").run()
    assert not app.exception and not app.error
    app.button[0].click().run(timeout=90)
    assert not app.exception and not app.error and app.get("plotly_chart")
    app.selectbox[0].set_value("Experimental coarsening validation").run()
    app.button[0].click().run(timeout=90)
    assert not app.exception and not app.error and app.get("plotly_chart")
    assert next(m for m in app.metric if m.label=="Holdout relative RMSE").value=="24.9%"
