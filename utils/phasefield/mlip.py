"""Atomistic material-parameter evidence from the existing ASE MLIP adapters."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from ase.io import read
from ase.optimize import FIRE
from ase.units import GPa
from utils.atomistics.calculators import Backend,ModelSpec

EV_A2_TO_J_M2=16.02176634


def _atoms(path):
    a=read(str(path),index=-1)
    if not all(a.pbc) or len(a)<2 or len(a)>2000 or a.cell.volume<=0:
        raise ValueError("Use fully periodic 2–2000 atom cells with nonzero volume.")
    if a.constraints: raise ValueError("Use unconstrained cells; fixed-cell relaxation is handled here.")
    return a


def _backend(spec,atoms,backend):
    elements=sorted(set(sum([a.get_chemical_symbols() for a in atoms],[])))
    if len(elements)>2: raise ValueError("Binary or elemental structures only.")
    if spec.engine not in ("MACE","CHGNet"): raise ValueError("Choose an MLIP engine: MACE or CHGNet.")
    return elements,backend if backend is not None else Backend(spec,elements[0],elements[-1])


def _evaluate(a,backend,directory,relax,fmax,steps):
    directory.mkdir(parents=True,exist_ok=False)
    backend.prepare(a,directory)
    if relax:
        opt=FIRE(a,logfile=str(directory/"relax.log"))
        if not opt.run(fmax=fmax,steps=steps):
            raise ValueError("Fixed-cell ionic relaxation did not converge.")
    e=float(a.get_potential_energy())
    force=float(np.max(np.linalg.norm(a.get_forces(),axis=1)))
    if not np.isfinite([e,force]).all(): raise ValueError("Nonfinite atomistic result.")
    return e,force


def interface_excess(spec,interface,references,phase_pair,normal_axis,interfaces,out,
                     *,relax=False,fmax=.05,steps=200,backend=None):
    """Static coherent interface/GB excess energy; matched stoichiometric references."""
    if len(phase_pair)!=2 or not all(isinstance(x,str) and x for x in phase_pair):
        raise ValueError("Specify both phase labels.")
    if not 1<=len(references)<=2 or interfaces not in (1,2) or normal_axis not in (0,1,2):
        raise ValueError("Supply one/two matched bulk cells, interface count and normal axis.")
    if (phase_pair[0]==phase_pair[1]) != (len(references)==1):
        raise ValueError("Use one full-count bulk reference for a same-phase grain boundary; two ordered references for distinct phases.")
    if not 0<fmax<=.2 or not 1<=steps<=2000: raise ValueError("Invalid relaxation criteria.")
    paths=[Path(interface),*map(Path,references)]
    atoms=[_atoms(p) for p in paths]; inter,*refs=atoms
    counts=lambda a:Counter(a.get_chemical_symbols())
    if counts(inter)!=sum((counts(a) for a in refs),Counter()):
        raise ValueError("Interface and combined bulk references must have identical species counts.")
    axes=[i for i in range(3) if i!=normal_axis]
    plane=np.array(inter.cell)[axes]
    if any(not np.allclose(np.array(a.cell)[axes],plane,rtol=1e-5,atol=1e-5) for a in refs):
        raise ValueError("All cells must use the same in-plane vectors and coherent strain state.")
    area=float(np.linalg.norm(np.cross(*plane)))
    if not area>0: raise ValueError("Invalid interface area.")
    elements,be=_backend(spec,atoms,backend)
    root=Path(out);root.mkdir(parents=True,exist_ok=False)
    energies=[]; forces=[]
    for i,a in enumerate(atoms):
        e,f=_evaluate(a,be,root/f"cell_{i}",relax,fmax,steps)
        energies.append(e);forces.append(f)
    from ase.io import write
    for i,a in enumerate(atoms):write(root/f"cell_{i}"/"evaluated.extxyz",a)
    gamma=(energies[0]-sum(energies[1:]))/(interfaces*area)*EV_A2_TO_J_M2
    report={"schema":"alloyphase-mlip-material-v1","quantity":"static_interface_excess_J_m2",
            "elements":elements,"phase_pair":list(phase_pair),"value":float(gamma),"area_A2":area,
            "interface_count":interfaces,"normal_cell_axis":normal_axis,"energies_eV":energies,
            "max_forces_eV_A":forces,"reference_species_counts":[dict(counts(a)) for a in refs],
            "species_counts":dict(counts(inter)),"relaxed_fixed_cell":bool(relax),"force_threshold_eV_A":fmax,
            "force_converged":max(forces)<=fmax,"backend":be.provenance,
            "structure_sha256":[sha256(p.read_bytes()).hexdigest() for p in paths],
            "limitation":"Static potential-energy excess of the supplied structures; not a finite-temperature interface free energy. Verify equivalent interfaces, coherency, supercell convergence and physical applicability."}
    (root/"material_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def cubic_elastic(spec,structure,phase,out,*,strain=.003,backend=None,stress_tol_GPa=1.,cubic_tolerance=.1):
    """Clamped-ion cubic elastic constants from central finite differences of ASE stresses."""
    if not .0005<=strain<=.01 or not 0<cubic_tolerance<=.2 or not 0<stress_tol_GPa<=5:
        raise ValueError("Invalid small-strain or stress tolerance.")
    p=Path(structure);a=_atoms(p)
    cell=np.asarray(a.cell)
    if not np.allclose(cell,np.diag(np.diag(cell)),atol=1e-6) or np.any(np.diag(cell)<=0):
        raise ValueError("Use a cell aligned to Cartesian cubic axes.")
    elements,be=_backend(spec,[a],backend)
    root=Path(out);root.mkdir(parents=True,exist_ok=False)
    be.prepare(a,root)
    initial=np.asarray(a.get_stress(voigt=True))/GPa
    if not np.isfinite(initial).all() or np.max(np.abs(initial))>stress_tol_GPa:
        raise ValueError("Reference stress exceeds tolerance; relax the cubic cell first.")
    C=np.zeros((6,6)); tensors=[]
    for j in range(6):
        E=np.zeros((3,3))
        if j<3:E[j,j]=strain
        else:
            k,l=((1,2),(0,2),(0,1))[j-3]
            E[k,l]=E[l,k]=strain/2
        vals=[]
        for sign in (-1,1):
            b=a.copy();b.set_cell(cell@(np.eye(3)+sign*E),scale_atoms=True)
            be.prepare(b,root)
            vals.append(np.asarray(b.get_stress(voigt=True))/GPa)
        C[:,j]=(vals[1]-vals[0])/(2*strain)
        tensors.append([v.tolist() for v in vals])
    if not np.isfinite(C).all():raise ValueError("Nonfinite stiffness matrix.")
    c11=float(np.diag(C)[:3].mean())
    c12=float(np.mean([C[i,j] for i in range(3) for j in range(3) if i!=j]))
    c44=float(np.diag(C)[3:].mean())
    cubic=np.zeros((6,6));cubic[:3,:3]=c12;np.fill_diagonal(cubic[:3,:3],c11);np.fill_diagonal(cubic[3:,3:],c44)
    deviation=float(np.linalg.norm(C-cubic)/max(np.linalg.norm(C),1e-12))
    if deviation>cubic_tolerance or not (c11-c12>0 and c11+2*c12>0 and c44>0):
        raise ValueError("Computed tensor fails cubic-symmetry or Born stability criterion.")
    report={"schema":"alloyphase-mlip-material-v1","quantity":"cubic_elastic_GPa","elements":elements,"phase":phase,
            "species_counts":dict(Counter(a.get_chemical_symbols())),"C11_GPa":c11,"C12_GPa":c12,"C44_GPa":c44,
            "raw_tensor_GPa":C.tolist(),"relative_cubic_residual":deviation,"initial_stress_GPa":initial.tolist(),
            "strain":strain,"stress_samples_GPa":tensors,"backend":be.provenance,"structure_sha256":sha256(p.read_bytes()).hexdigest(),
            "limitation":"Clamped-ion, static stiffness at supplied geometry; not temperature-dependent stiffness or a full Ni4Ti3 tensor."}
    (root/"material_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def validate_evidence(report,phase_pair,elements,expected_x=None):
    """Strict type, chemical labels, provenance and force convergence before optional static substitution."""
    if report.get("schema")!="alloyphase-mlip-material-v1" or report.get("quantity")!="static_interface_excess_J_m2":
        raise ValueError("Expected a static interface excess report.")
    if report.get("phase_pair")!=list(phase_pair) or set(report.get("elements",[]))!=set(elements):
        raise ValueError("MLIP report chemistry or phase pair does not match the handoff.")
    if report.get("backend",{}).get("engine") not in ("MACE","CHGNet") or not report.get("backend",{}).get("checkpoint_tensor_sha256"):
        raise ValueError("MLIP checkpoint provenance required.")
    val=float(report["value"])
    if not report.get("force_converged") or not np.isfinite(val) or val<=0:
        raise ValueError("Only positive, force-converged static excess estimates may be used.")
    if expected_x is not None:
        refs=report["reference_species_counts"]
        b=elements[1]
        xs=[r.get(b,0)/sum(r.values()) for r in refs]
        if len(xs)!=len(expected_x) or max(abs(x-y) for x,y in zip(xs,expected_x))>.02:
            raise ValueError("Reference compositions do not match the thermodynamic state within 0.02 atomic fraction.")
    return val
