"""Lazy ASE adapters. No GPU or torch required to use the CALPHAD workspace."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import os, json, shlex, shutil, re, subprocess, tempfile
import numpy as np

MACE_MODELS=("small","medium","medium-mpa-0")
CHGNET_MODELS=("0.3.0","r2scan")
QE_FUNCTIONALS=("PBE","PBEsol")
QE_COMMAND_ENV="ALLOYPHASE_QE_COMMAND"
QE_PSEUDO_DIR_ENV="ALLOYPHASE_QE_PSEUDO_DIR"
QE_PSEUDOS_ENV="ALLOYPHASE_QE_PSEUDOS"


@dataclass(frozen=True)
class ModelSpec:
    engine: str
    model: str
    device: str="cpu"
    ecutwfc_Ry: float=80.
    ecutrho_Ry: float=640.
    kspacing: float=.08
    degauss_Ry: float=.02
    conv_thr_Ry: float=1e-8
    spin: bool=False
    spin_A: float=0.
    spin_B: float=0.
    pseudopotentials_acknowledged: bool=False
    mixing_beta: float=.3


def tensor_hash(models):
    """Hash actual parameter/buffer values, not just a checkpoint alias."""
    h=sha256()
    for model in models:
        for key,tensor in sorted(model.state_dict().items()):
            data=tensor.detach().cpu().contiguous().numpy()
            h.update(key.encode()); h.update(str(data.shape).encode())
            h.update(str(data.dtype).encode()); h.update(data.tobytes())
    return h.hexdigest()


def validate_model(spec):
    if spec.device not in ("cpu","cuda"):
        raise ValueError("Choose CPU or CUDA.")
    models={"MACE":MACE_MODELS,"CHGNet":CHGNET_MODELS,"DFT (Quantum ESPRESSO)":QE_FUNCTIONALS}
    if spec.engine not in models or spec.model not in models[spec.engine]:
        raise ValueError("Unsupported model or functional.")
    if spec.engine.startswith("DFT"):
        if not spec.pseudopotentials_acknowledged:
            raise ValueError("Confirm pseudopotential/functional compatibility and numerical settings before DFT.")
        if not all(np.isfinite([spec.spin_A,spec.spin_B])) or any(abs(v)>1 for v in (spec.spin_A,spec.spin_B)):
            raise ValueError("Initial spin polarisation must lie within [-1,1].")
    values=[spec.ecutwfc_Ry,spec.ecutrho_Ry,spec.kspacing,spec.degauss_Ry,spec.conv_thr_Ry,spec.mixing_beta]
    if not all(np.isfinite(values)) or min(values)<=0 or spec.ecutrho_Ry<spec.ecutwfc_Ry or spec.mixing_beta>1:
        raise ValueError("Invalid DFT numerical settings.")


def qe_environment(a,b):
    """The trusted local operator, not a browser client, configures executable and pseudopotentials."""
    command=os.environ.get(QE_COMMAND_ENV,"pw.x")
    if not shlex.split(command) or not shutil.which(shlex.split(command)[0]):
        raise RuntimeError(f"Quantum ESPRESSO executable not available. Configure {QE_COMMAND_ENV}.")
    directory=Path(os.environ.get(QE_PSEUDO_DIR_ENV,"")).expanduser()
    if not os.environ.get(QE_PSEUDO_DIR_ENV) or not directory.is_dir():
        raise RuntimeError(f"Set {QE_PSEUDO_DIR_ENV} to your verified UPF directory.")
    try:
        mapping=json.loads(os.environ.get(QE_PSEUDOS_ENV,"{}"))
        if not isinstance(mapping,dict):
            raise TypeError
        files={e:mapping[e] for e in (a,b)}
    except (ValueError,TypeError,KeyError):
        raise RuntimeError(f"{QE_PSEUDOS_ENV} must be a JSON object mapping both symbols to UPF filenames.") from None
    hashes={}
    for e,name in files.items():
        if not isinstance(name,str) or Path(name).name!=name or not name.lower().endswith(".upf"):
            raise ValueError(f"Invalid UPF filename for {e}.")
        path=directory/name
        if not path.is_file():
            raise FileNotFoundError(f"UPF file for {e} not found: {name}")
        raw=path.read_bytes()
        header=re.search(r"<PP_HEADER\b([^>]+)>",raw[:100_000].decode("utf-8",errors="replace"),re.S|re.I)
        attributes=dict(re.findall(r'([A-Za-z_]+)\s*=\s*"([^"]*)"',header.group(1))) if header else {}
        if attributes.get("element","").strip() and attributes["element"].strip()!=e:
            raise ValueError(f"UPF header element {attributes['element']} does not match {e}.")
        info={key:attributes[key] for key in ("element","functional","pseudo_type","wfc_cutoff","rho_cutoff") if key in attributes}
        hashes[e]={"file":name,"sha256":sha256(raw).hexdigest(),"upf_header":info}
    return command,directory.resolve(),files,hashes


def qe_input_data(spec):
    return {"control":{"calculation":"scf","tstress":True,"tprnfor":True,
                       "disk_io":"none","outdir":"./scratch","prefix":"alloyphase"},
            "system":{"ecutwfc":spec.ecutwfc_Ry,"ecutrho":spec.ecutrho_Ry,
                      "input_dft":spec.model,"occupations":"smearing",
                      "smearing":"mv","degauss":spec.degauss_Ry,
                      "nspin":2 if spec.spin else 1},
            "electrons":{"conv_thr":spec.conv_thr_Ry,"electron_maxstep":200,"mixing_beta":spec.mixing_beta}}


def qe_version(command):
    """Probe the trusted executable. MPI banners may precede the PWSCF header."""
    with tempfile.TemporaryDirectory() as tmp:
        probe=subprocess.run(shlex.split(command),input="",text=True,capture_output=True,
                             cwd=tmp,timeout=30)
    match=re.search(r"Program\s+PWSCF\s+v\.(\S+)",probe.stdout+"\n"+probe.stderr)
    if not match:
        raise RuntimeError("Could not detect the PWSCF version from the configured command.")
    return match.group(1)


def espresso_completed(output):
    text=output.upper()
    return ("JOB DONE." in text and "CONVERGENCE HAS BEEN ACHIEVED" in text and
            "CONVERGENCE NOT ACHIEVED" not in text and "ERROR IN ROUTINE" not in text)


class Backend:
    def __init__(self,spec,a,b):
        validate_model(spec)
        self.spec=spec
        self.a,self.b=a,b
        self.provenance={"engine":spec.engine,"model":spec.model,"device":spec.device,
                         "ase_version":version("ase")}
        if spec.engine=="MACE":
            from mace.calculators import mace_mp
            self.calc=mace_mp(model=spec.model,device=spec.device,default_dtype="float64",dispersion=False)
            self.provenance.update({"package_version":version("mace-torch"),
                                    "checkpoint_tensor_sha256":tensor_hash(self.calc.models),
                                    "dtype":"float64","dispersion":False})
        elif spec.engine=="CHGNet":
            from chgnet.model.model import CHGNet
            from chgnet.model.dynamics import CHGNetCalculator
            model=CHGNet.load(model_name=spec.model,use_device=spec.device)
            self.calc=CHGNetCalculator(model=model,use_device=spec.device,on_isolated_atoms="error")
            self.provenance.update({"package_version":version("chgnet"),
                                    "checkpoint_tensor_sha256":tensor_hash([model])})
        else:
            from ase.calculators.espresso import EspressoProfile
            command,directory,files,hashes=qe_environment(a,b)
            self.profile=EspressoProfile(command=command,pseudo_dir=directory)
            self.files=files
            self.provenance.update({"qe_version":qe_version(command),
                "pseudopotentials":hashes,"input_data":qe_input_data(spec),
                "kspacing_A_inverse":spec.kspacing,"spin":spec.spin,
                "initial_spin_polarization_fraction":{a:spec.spin_A,b:spec.spin_B} if spec.spin else None,
                "pseudopotential_xc_acknowledged_by_user":True})
        if spec.engine!="DFT (Quantum ESPRESSO)":
            self.provenance["torch_version"]=version("torch")

    def prepare(self,atoms,directory):
        if self.spec.engine!="DFT (Quantum ESPRESSO)":
            # Clear ASE's previous structure cache; model weights remain loaded.
            self.calc.reset()
            atoms.calc=self.calc
        else:
            from ase.calculators.espresso import Espresso
            class CheckedEspresso(Espresso):
                def calculate(self,*args,**kwargs):
                    super().calculate(*args,**kwargs)
                    raw=(Path(self.directory)/"espresso.pwo").read_text(errors="replace")
                    if not espresso_completed(raw):
                        raise RuntimeError("Quantum ESPRESSO did not report a completed, electronically converged SCF.")
            if self.spec.spin:
                mag={self.a:self.spec.spin_A,self.b:self.spec.spin_B}
                atoms.set_initial_magnetic_moments([mag[e] for e in atoms.get_chemical_symbols()])
            atoms.calc=CheckedEspresso(profile=self.profile,pseudopotentials=self.files,
                kspacing=self.spec.kspacing,input_data=qe_input_data(self.spec),directory=str(directory))
        return atoms
