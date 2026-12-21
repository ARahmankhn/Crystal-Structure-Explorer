"""Scientific unit and integration tests, with optional real MLIP/QE smoke tests."""
from pathlib import Path
from io import StringIO
import os, json, zipfile
import numpy as np
import pytest
from ase.io import write
from ase.calculators.emt import EMT
from utils.atomistics.structures import generate_candidates, from_cif
from utils.atomistics.hull import formation_hull
from utils.atomistics.calculators import ModelSpec, validate_model, qe_input_data, qe_environment, espresso_completed
from utils.atomistics.runner import run_batch, RelaxSpec, archive

ROOT=Path(__file__).resolve().parents[1]


def test_prototypes_and_reproducible_random_configurations():
    c=generate_candidates("Cu","Ni",["FCC","BCC","HCP"])
    assert len(c)==19
    assert [float(k.fraction("Ni")) for k in c[-4:]]==[.5,.25,.75,.5]
    c2=generate_candidates("Cu","Ni",["FCC","BCC","HCP"])
    for a,b in zip(c,c2):
        assert a.name==b.name
        assert a.atoms.get_chemical_symbols()==b.atoms.get_chemical_symbols()
        assert np.allclose(a.atoms.positions,b.atoms.positions)
    assert len(generate_candidates("Cu","Ni",["FCC"],[.125,.25,.5],2,2,False))==8


def test_custom_cif():
    c=from_cif((ROOT/"data/sample_structures/copper.cif").read_bytes(),"Cu custom","Cu","Ni")
    assert len(c.atoms)==4 and c.fraction("Ni")==0
    with pytest.raises(ValueError):
        from_cif((ROOT/"data/sample_structures/copper.cif").read_bytes(),"Cu custom","Al","Ni")


def record(name,nb,n,e,status="ok"):
    return dict(candidate=name,n_B=nb,n_atoms=n,x_B=nb/n,energy_eV_atom=e,status=status)


def test_hull_reference_and_metastable_structures():
    records=[record("A-low",0,1,-3),record("A-high",0,1,-2.9),record("B",1,1,-5),
             record("AB-low",1,2,-4.4),record("AB-high",2,4,-4.1),
             record("A3B",1,4,-3.55),record("AB3",3,4,-4.8),
             record("unconverged",1,2,-10,"not_converged")]
    frame,hull,refs,complete=formation_hull(records)
    assert refs["A"]["candidate"]=="A-low"
    assert refs["B"]["candidate"]=="B"
    assert not complete
    f=frame.set_index("candidate")
    assert f.loc["AB-low","formation_eV_atom"]==pytest.approx(-.4)
    assert f.loc["AB-high","above_hull_eV_atom"]==pytest.approx(.3)
    assert f.loc["A3B","above_hull_eV_atom"]==pytest.approx(.15)
    assert f.loc["AB3","on_sampled_hull"]
    assert np.isnan(f.loc["unconverged","formation_eV_atom"])
    assert set(hull.candidate)=={"A-low","AB-low","AB3","B"}


def test_missing_element_reference_prevents_hull():
    f,h,refs,complete=formation_hull([record("A",0,1,-3),record("AB",1,2,-4.4)])
    assert h.empty and not refs and not complete and f.formation_eV_atom.isna().all()


def test_model_settings_and_qe_input():
    with pytest.raises(ValueError):
        validate_model(ModelSpec("MACE","unknown"))
    with pytest.raises(ValueError):
        validate_model(ModelSpec("DFT (Quantum ESPRESSO)","PBE"))
    spec=ModelSpec("DFT (Quantum ESPRESSO)","PBE",spin=True,spin_A=.25,spin_B=.3,pseudopotentials_acknowledged=True)
    validate_model(spec)
    c=generate_candidates("Cu","Ni",["FCC"],[.5],2,1,False)[-1]
    c.atoms.set_initial_magnetic_moments([.25 if e=="Cu" else .3 for e in c.atoms.get_chemical_symbols()])
    stream=StringIO()
    write(stream,c.atoms,format="espresso-in",input_data=qe_input_data(spec),
          pseudopotentials={"Cu":"Cu.UPF","Ni":"Ni.UPF"},kspacing=spec.kspacing)
    text=stream.getvalue()
    for expected in ("input_dft","'PBE'","ecutwfc","starting_magnetization","tstress","K_POINTS automatic","Cu.UPF","Ni.UPF"):
        assert expected in text
    assert espresso_completed("convergence has been achieved\nJOB DONE.")
    assert not espresso_completed("convergence NOT achieved\nJOB DONE.")
    assert not espresso_completed("convergence has been achieved")


def test_qe_environment_validation(tmp_path,monkeypatch):
    monkeypatch.setenv("ALLOYPHASE_QE_COMMAND","not-a-real-executable")
    with pytest.raises(RuntimeError):
        qe_environment("Cu","Ni")
    monkeypatch.setenv("ALLOYPHASE_QE_COMMAND",os.sys.executable)
    monkeypatch.setenv("ALLOYPHASE_QE_PSEUDO_DIR",str(tmp_path))
    monkeypatch.setenv("ALLOYPHASE_QE_PSEUDOS",json.dumps({"Cu":"Cu.UPF","Ni":"Ni.UPF"}))
    with pytest.raises(FileNotFoundError):
        qe_environment("Cu","Ni")
    for e in ("Cu","Ni"):
        (tmp_path/f"{e}.UPF").write_text("test fixture only")
    _,_,_,hashes=qe_environment("Cu","Ni")
    assert len(hashes["Cu"]["sha256"])==64


class EMTTestBackend:
    """Actual ASE EMT for regression tests only; never exposed as an MLIP."""
    def __init__(self,*_):
        self.provenance={"engine":"EMT test fixture","model":"ASE EMT"}
    def prepare(self,atoms,directory):
        atoms.calc=EMT()


def test_batch_execution_and_artifacts(tmp_path):
    c=generate_candidates("Cu","Ni",["FCC"],[.5],2,1,False)
    r=run_batch("Cu","Ni",c,ModelSpec("MACE","small"),RelaxSpec(),tmp_path,backend_factory=EMTTestBackend)
    assert r.provenance["model"]["engine"]=="EMT test fixture"
    assert r.provenance["all_candidates_eligible"]
    assert len(r.table)==3 and len(r.hull)>=2
    assert r.table.initial_structure_sha256.str.len().eq(64).all()
    assert r.table.energy_eV_atom.notna().all()
    from io import BytesIO
    with zipfile.ZipFile(BytesIO(archive(r))) as z:
        assert {"energies.csv","hull.csv","provenance.json","candidate-000/final.extxyz"}<=set(z.namelist())


@pytest.mark.parametrize("engine,model",[("MACE","small"),("CHGNet","0.3.0")])
@pytest.mark.skipif(os.getenv("RUN_MLIP_SMOKE")!="1",reason="Opt-in official checkpoint/runtime test")
def test_real_mlip(engine,model,tmp_path):
    import torch
    torch.set_num_threads(1)
    c=generate_candidates("Cu","Ni",["FCC"],[.5],2,1,False)
    r=run_batch("Cu","Ni",c,ModelSpec(engine,model),RelaxSpec(),tmp_path)
    assert r.provenance["all_candidates_eligible"],r.table[["candidate","status","message"]].to_string()
    assert len(r.hull)>=2 and r.table.formation_eV_atom.notna().all()
    assert len(r.provenance["model"]["checkpoint_tensor_sha256"])==64


@pytest.mark.skipif(os.getenv("RUN_QE_SMOKE")!="1",reason="Requires local QE executable and authorised Cu/Ni PBE UPFs")
def test_real_qe(tmp_path):
    # Use pure FCC endpoints and a compact two-atom ordered B2 cell
    # to limit the cost of this technical (not convergence) test.
    generated=generate_candidates("Cu","Ni",["FCC"],[.5],2,1,True)
    c=[k for k in generated if k.name in ("FCC-Cu","FCC-Ni","B2-AB")]
    spec=ModelSpec("DFT (Quantum ESPRESSO)","PBE",ecutwfc_Ry=80,ecutrho_Ry=520,kspacing=.45,
                  conv_thr_Ry=1e-6,spin=True,spin_B=.3,pseudopotentials_acknowledged=True)
    r=run_batch("Cu","Ni",c,spec,RelaxSpec("single-point"),tmp_path)
    assert r.provenance["all_candidates_eligible"],r.table[["candidate","status","message"]].to_string()
    assert len(r.hull)>=2
