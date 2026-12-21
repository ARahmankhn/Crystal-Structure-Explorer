"""Real pycalphad handoff, adapter contract fixtures, no native solver claim."""
from hashlib import sha1
import json
from pathlib import Path
import numpy as np
import pytest
from utils.assessment.fitting import load_fit
from utils.phasefield.handoff import from_fit,save_handoff
from utils.phasefield import openphase as op

FIT=Path(__file__).resolve().parents[1]/"data/benchmarks/cuni_v04/synthetic_atmospheric/fit/model.json"

@pytest.fixture(scope="module")
def handoff():
    return from_fit(load_fit(FIT),"LIQUID","FCC_A1",.39,1540,1560)

@pytest.fixture
def template(tmp_path,monkeypatch):
    # Minimal original fixture to test parameter rewriting (not an upstream driver).
    fields="nSteps FTime STime tRstrt nOMP dt Restrt SimTtl Comp_0 Comp_1 Phase_0 Phase_1 RefElement Cs_0_1 Ts_0_1 ML_0_1 ML_1_0 DC_0 DC_1 AE_0 AE_1 EF_0 EF_1 EnergyModel_0_1 EpsilonE_0_1 Sigma_0_1 Sigma_0_0 Sigma_1_1 Mu_0_1 Mu_0_0 Mu_1_1 T0 DT_DRZ LinearRate_0".split()
    raw=("@Fixture\n"+"".join(f"${field} : 0\n" for field in fields)+
         "@Composition\n"+"".join(f"$C0_{i}_{el} : 0\n" for i in (0,1) for el in ("CU","AL"))+"@BoundaryConditions\n").encode()
    path=tmp_path/"ProjectInput.opi";path.write_bytes(raw)
    monkeypatch.setattr(op,"TEMPLATE_BLOB",sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest())
    return path

@pytest.fixture
def material():
    # Artificial wrapper inputs, not a Cu-Ni calibration.
    return {k: 3e-9 if k.startswith("diffusion") else 1e-10 if k.startswith("mobility") else
            1e6 if k.startswith("entropy") else .25 for k in op.MATERIAL_KEYS}

def test_local_tie_model(handoff,tmp_path):
    meta,table=handoff
    assert len(table)==9
    assert meta["all_equilibrium_phases"]==["FCC_A1","LIQUID"]
    assert meta["openphase"]["RefElement"]=="CU"
    assert meta["openphase"]["Comp_0"]=="NI"
    for phase,k in (("liquid","ML_0_1"),("solid","ML_1_0")):
        assert meta["fits"][phase]["max_abs_x_error"]<.0003
        m=meta["openphase"]; pred=m["Cs_0_1"]+(table.temperature_K-m["Ts_0_1"])/m[k]
        np.testing.assert_allclose(pred,table[f"x_B_{phase}_linear"],atol=1e-10)
    saved=save_handoff(meta,table,tmp_path/"handoff")
    assert json.loads((saved/"handoff.json").read_text())["database_sha256"]==meta["database_sha256"]

def test_bad_thermodynamic_window():
    f=load_fit(FIT)
    with pytest.raises(ValueError,match="outside"): from_fit(f,"LIQUID","FCC_A1",.39,950,965)
    with pytest.raises(ValueError,match="No unique stable"): from_fit(f,"LIQUID","FCC_A1",.39,1100,1120)
    with pytest.raises(ValueError,match="tolerance"): from_fit(f,"LIQUID","FCC_A1",.39,1540,1560,max_error=1e-6)

def test_pinned_template_reject(tmp_path):
    p=tmp_path/"bad.opi";p.write_text("unverified")
    with pytest.raises(ValueError,match="exact ProjectInput"): op.stage(p,tmp_path/"job")

def test_stage_and_coupling(template,tmp_path,handoff,material):
    meta,_=handoff
    with pytest.raises(ValueError,match="Acknowledge"):op.stage(template,tmp_path/"no",handoff=meta,material=material)
    with pytest.raises(ValueError,match="cooling history"):
        op.stage(template,tmp_path/"no",handoff=meta,material=material,initial_K=1540,cooling_K_s=-.4,confirm_adaptation=True)
    with pytest.raises(ValueError,match="diffusion step"):
        op.stage(template,tmp_path/"no",handoff=meta,material={**material,"diffusion_liquid_m2_s":1e-5},confirm_adaptation=True)
    p=op.stage(template,tmp_path/"job",handoff=meta,material=material,confirm_adaptation=True)
    raw=(p/"ProjectInput.opi").read_text()
    assert "$Comp_0 : NI" in raw and "$RefElement : CU" in raw and "$C0_0_NI : 0.39" in raw
    assert "$EF_1 : -1000000.0" in raw and "$DT_DRZ : 0" in raw
    assert json.loads((p/"job.json").read_text())["mode"]=="experimental-local-binary-adaptation"
    (p/"ProjectInput.opi").write_text("tampered")
    with pytest.raises(ValueError,match="differs"):op.run(p)

def test_runner_contract_and_vts(template,tmp_path):
    p=op.stage(template,tmp_path/"job")
    fake=tmp_path/"test-only-launcher"
    fake.write_text("#!/bin/sh\nprintf 'Diffusion max time step  : 1e-4\\nPhase-field max time step: 1e-4\\n'\n")
    fake.chmod(0o755)
    result=op.run(p,fake)
    assert result["status"]=="exited" and not result["binary_source_verified"]
    assert not result["dt_exceeds_reported_limit"]
    with pytest.raises(ValueError,match="fresh job"):op.run(p,fake)
    with pytest.raises(ValueError,match="No supported"):op.collect(p)
    v=p/"VTK";v.mkdir()
    # Original synthetic VTS, validates parser only, not actual OpenPhase physics.
    (v/"PhaseField_0000010.vts").write_text('''<VTKFile type="StructuredGrid"><StructuredGrid><Piece Extent="0 1 0 0 0 0"><PointData><DataArray Name="PhaseFraction_0" format="ascii">0.9 0.5</DataArray><DataArray Name="PhaseFraction_1" format="ascii">0.1 0.5</DataArray></PointData></Piece></StructuredGrid></VTKFile>''')
    table=op.collect(p)
    assert table.mean_solid_field.iloc[0]==pytest.approx(.3)
    assert table.nominal_time_s.iloc[0]==pytest.approx(.0005)

def test_microstructure_workspace():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(FIT.parents[5]/"app.py"),default_timeout=60).run()
    app.sidebar.radio[0].set_value("Phase-field microstructure").run()
    assert not app.exception and not app.error
    next(c for c in app.checkbox if c.label.startswith("I verified the phase identities,")).check().run()
    next(b for b in app.button if b.label=="Calculate local linear handoff").click().run()
    assert not app.exception and not app.error and app.get("plotly_chart")
