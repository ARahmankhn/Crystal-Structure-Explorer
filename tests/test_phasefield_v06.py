"""Real Gibbs equilibrium and adapter/MLIP contract tests for all transformations."""
from pathlib import Path
import json
from hashlib import sha1
import numpy as np
import pytest
from ase.build import bulk
from ase.io import write
from ase.calculators.emt import EMT
from microstructure_cli import prepare_thermo
from utils.phasefield import transformations as tr
from utils.phasefield.openphase import run
from utils.phasefield.mlip import interface_excess,cubic_elastic
from utils.atomistics.calculators import ModelSpec

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/benchmarks/openphase_v06"
EUT=(DATA/"synthetic_eutectic.tdb").read_bytes()
PRE=(DATA/"synthetic_precipitation.tdb").read_bytes()
EUT_CFG=dict(elements=["Al","Cu"],liquid="LIQUID",alpha="ALPHA",beta="BETA",probes=[.25,.5,.75],t_min=550,t_max=555,invariant_bracket=[560,575])
PRE_CFG=dict(elements=["Ti","Ni"],matrix="B2",precipitate="NI4TI3",x=.51,t_min=770,t_max=775)
GG_CFG=dict(elements=["Al","Cu"],phase="ALPHA",x=.005,temperature=550)

@pytest.fixture(scope="module")
def eut():
    return prepare_thermo("eutectic",EUT_CFG,raw=EUT)

@pytest.fixture(scope="module")
def pre():
    return prepare_thermo("precipitation",PRE_CFG,raw=PRE)

def test_eutectic(eut):
    m,t=eut
    assert m["invariant"]["temperature_K"]==pytest.approx(568.819,abs=.02)
    assert m["invariant"]["x_B_liquid"]==pytest.approx(.5,abs=1e-5)
    assert len(t)==21 and len(m["pairs"])==3
    assert set(t.scope)=={"stable_all_phases","restricted_metastable_pair"}
    for key,p in m["pairs"].items():
        df=t[t.pair==key]
        assert np.max(np.abs([tr._pair_at(p,v) for v in df.temperature_K]-df[["x_B_first","x_B_second"]].to_numpy()))<.002
    with pytest.raises(ValueError):prepare_thermo("eutectic",{**EUT_CFG,"invariant_bracket":[570,575]},raw=EUT)

def test_precipitation(pre):
    m,t=pre
    assert (abs(t.x_Ni_precipitate-4/7)<1e-6).all()
    assert m["pairs"]["0_1"]["ML_j_i"]==0 and m["pairs"]["0_1"]["Cs"]==pytest.approx(4/7)
    with pytest.raises(ValueError):prepare_thermo("precipitation",{**PRE_CFG,"x":.48},raw=PRE)

def test_grain():
    m,t=prepare_thermo("grain-growth",GG_CFG,raw=EUT)
    assert len(t)==1 and t.phase.iloc[0]=="ALPHA"
    with pytest.raises(ValueError,match="single-phase"):
        prepare_thermo("grain-growth",{**GG_CFG,"x":.5},raw=EUT)


def test_scenario_staging_and_collect(monkeypatch,tmp_path):
    # Original minimal schema fixture. Real pinned template verification is an opt-in below.
    mode="grain-growth";conf=tr.SCENARIOS[mode].copy()
    keys="nSteps FTime STime tRstrt nOMP dt Restrt SimTtl Phase_0 Sigma_0_0 Mu_0_0 Nx Ny Nz".split()
    raw="\n".join(f"${k} : 1" for k in keys).encode()
    template=tmp_path/"template.opi";template.write_bytes(raw)
    monkeypatch.setitem(tr.SCENARIOS,mode,{**conf,"blob":sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()})
    m,_=prepare_thermo(mode,GG_CFG,raw=EUT)
    mat={"sigma_J_m2":{"0_0":.24},"mobility_m4_J_s":{"0_0":1e-8}}
    job=tr.stage_scenario(mode,template,tmp_path/"job",steps=2,output_every=1,handoff=m,material=mat,confirm=True,grid=32)
    assert "$Phase_0 : ALPHA" in (job/"ProjectInput.opi").read_text()
    # Native academic serial layout omits Piece wrapper; test both supported variants elsewhere.
    vtk=job/"VTK";vtk.mkdir()
    (vtk/"PhaseField_00000001.vts").write_text('<VTKFile><StructuredGrid WholeExtent="0 1 0 0 0 0"><PointData><DataArray Name="PhaseFraction_0" format="ascii">1 1</DataArray><DataArray Name="PhaseFields" format="ascii">0 1</DataArray></PointData></StructuredGrid></VTKFile>')
    df=tr.collect_scenario(job)
    assert df.dominant_grain_count.iloc[0]==2 and df.mean_phase_0.iloc[0]==1
    with pytest.raises(ValueError,match="differs"):
        (job/"handoff.json").write_text("{}")
        tr.collect_scenario(job)

def test_mlip_energy_contract(tmp_path):
    # EMT fixture checks dimensional conversion and reference validation, not MLIP model evidence.
    class Fixture:
        provenance={"engine":"EMT fixture"}
        def prepare(self,a,d):a.calc=EMT()
    a=bulk("Cu","fcc",a=3.61,cubic=True).repeat((1,1,2))
    b=a.copy();b.positions[0,0]+=.1
    r=tmp_path/"ref.extxyz";i=tmp_path/"interface.extxyz";write(r,a);write(i,b)
    report=interface_excess(ModelSpec("MACE","small"),i,[r],["FCC","FCC"],2,2,tmp_path/"report",backend=Fixture())
    assert report["value"]>0
    assert report["value"]==pytest.approx((report["energies_eV"][0]-report["energies_eV"][1])/(2*report["area_A2"])*16.02176634)
    with pytest.raises(ValueError,match="provenance"):
        tr.validate_evidence(report,["FCC","FCC"],["Cu"])
    write(r,a[:-1])
    with pytest.raises(ValueError,match="species counts"):
        interface_excess(ModelSpec("MACE","small"),i,[r],["FCC","FCC"],2,2,tmp_path/"bad",backend=Fixture())

def test_ui_v06():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=90).run()
    app.sidebar.radio[0].set_value("Phase-field microstructure").run()
    assert not app.exception and not app.error
    next(s for s in app.selectbox if s.key=="v6_mode").set_value("precipitation").run()
    app.checkbox(key="v6_ack").check().run()
    app.button(key="v6_calc").click().run()
    assert not app.exception and not app.error
    assert app.session_state["v6_handoff_precipitation"][0]["mode"]=="precipitation"

def test_native_pinned_staging(tmp_path):
    import os
    root=os.environ.get("OPENPHASE_SOURCE_ROOT")
    if not root:pytest.skip("Optional pinned native source checkout.")
    for mode,config in tr.SCENARIOS.items():
        p=Path(root)/config["path"]
        job=tr.stage_scenario(mode,p,tmp_path/mode,steps=1,output_every=1,
                              grid=32 if mode in ("grain-growth","precipitation") else None)
        assert json.loads((job/"job.json").read_text())["driver"]==config["driver"]
