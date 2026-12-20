"""Generate finite candidate sets; random configurations are not SQS."""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.data import atomic_numbers, reference_states
from pymatgen.core import Element

SUPPORTED_PROTOTYPES = ("FCC", "BCC", "HCP")
# Metallic prototypes only; custom ordered CIFs can extend the candidate set.
METALS = ("Al","Ag","Au","Be","Ca","Co","Cr","Cu","Fe","Ga","Hf","In","Ir",
          "Li","Mg","Mn","Mo","Na","Nb","Ni","Os","Pb","Pd","Pt","Re","Rh",
          "Ru","Sc","Sn","Ta","Ti","V","W","Y","Zn","Zr")

@dataclass
class Candidate:
    name: str
    prototype: str
    atoms: Atoms

    def fraction(self, b):
        return Fraction(self.atoms.get_chemical_symbols().count(b),len(self.atoms))


def nearest_neighbor(symbol):
    """Initial geometry estimate, not a calculated lattice parameter."""
    ref = reference_states[atomic_numbers[symbol]] or {}
    a = ref.get("a")
    if a and ref.get("symmetry") in ("fcc","bcc","hcp"):
        return a * {"fcc":1/np.sqrt(2), "bcc":np.sqrt(3)/2,"hcp":1}[ref["symmetry"]]
    radius = Element(symbol).atomic_radius
    if radius is None:
        raise ValueError(f"No initial radius estimate for {symbol}; use a custom structure.")
    return float(radius)*2


def prototype_cell(a, b, prototype, x):
    d = (1-x)*nearest_neighbor(a)+x*nearest_neighbor(b)
    if prototype == "FCC":
        return bulk(a,"fcc",a=d*np.sqrt(2))
    if prototype == "BCC":
        return bulk(a,"bcc",a=2*d/np.sqrt(3))
    if prototype == "HCP":
        return bulk(a,"hcp",a=d,c=d*np.sqrt(8/3))
    raise ValueError("Unknown prototype.")


def validate_candidate(candidate, a, b):
    atoms = candidate.atoms
    if not 1 <= len(atoms) <= 128:
        raise ValueError("Candidate must contain 1–128 atoms.")
    if not atoms.pbc.all() or not np.isfinite(atoms.cell.array).all() or atoms.cell.volume <= 0:
        raise ValueError("A valid periodic 3D cell is required.")
    if not np.isfinite(atoms.positions).all() or not set(atoms.get_chemical_symbols()) <= {a,b}:
        raise ValueError("Candidate contains invalid positions or elements outside the binary.")
    if len(atoms)>1:
        distances=atoms.get_all_distances(mic=True)
        np.fill_diagonal(distances,np.inf)
        if distances.min()<0.6:
            raise ValueError("Candidate has overlapping or implausibly close atoms (<0.6 Å).")


def generate_candidates(a,b,prototypes,compositions=(0.25,0.5,0.75),
                        repeat=2,seeds=1,ordered=True):
    if a==b or a not in METALS or b not in METALS:
        raise ValueError("Select distinct supported metals.")
    prototypes=list(dict.fromkeys(prototypes))
    if not prototypes or not set(prototypes)<=set(SUPPORTED_PROTOTYPES):
        raise ValueError("Select a valid metallic prototype.")
    if repeat not in (2,3) or not 1<=seeds<=3:
        raise ValueError("Repeat must be 2 or 3 and seeds 1–3.")
    requested=sorted(set(float(x) for x in compositions))
    if not requested or any(not 0<x<1 for x in requested):
        raise ValueError("Interior target compositions must be within (0,1).")
    candidates=[]
    for proto in prototypes:
        for symbol in (a,b):
            x=float(symbol==b)
            atoms=prototype_cell(a,b,proto,x)
            atoms.set_chemical_symbols([symbol]*len(atoms))
            candidates.append(Candidate(f"{proto}-{symbol}",proto,atoms))
        base=prototype_cell(a,b,proto,0.5).repeat((repeat,)*3)
        n=len(base)
        counts=sorted(set(max(1,min(n-1,int(round(x*n)))) for x in requested))
        for nb in counts:
            x=nb/n
            for seed in range(seeds):
                atoms=prototype_cell(a,b,proto,x).repeat((repeat,)*3)
                rng=np.random.default_rng(seed)
                symbols=np.full(n,a,dtype="<U3")
                symbols[rng.choice(n,size=nb,replace=False)]=b
                atoms.set_chemical_symbols(symbols.tolist())
                candidates.append(Candidate(f"{proto}-{nb}of{n}-s{seed}",proto,atoms))
    if ordered:
        d=(nearest_neighbor(a)+nearest_neighbor(b))/2
        a_bcc=2*d/np.sqrt(3)
        candidates.append(Candidate("B2-AB","B2",Atoms([a,b],scaled_positions=[[0,0,0],[.5,.5,.5]],
                                                        cell=[a_bcc]*3,pbc=True)))
        # FCC conventional cell: corner + three face centres. For L10 the
        # z=0 and z=1/2 layers have distinct species (tetragonal relaxation enabled).
        coords=[[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]]
        for name,proto,symbols in [("L12-A3B","L12",[b,a,a,a]),("L12-AB3","L12",[a,b,b,b]),
                                    ("L10-AB","L10",[a,b,b,a])]:
            x=symbols.count(b)/4
            edge=((1-x)*nearest_neighbor(a)+x*nearest_neighbor(b))*np.sqrt(2)
            candidates.append(Candidate(name,proto,Atoms(symbols,scaled_positions=coords,cell=[edge]*3,pbc=True)))
    for c in candidates:
        validate_candidate(c,a,b)
    return candidates


def from_cif(raw,name,a,b):
    from utils.structure_parser import load_structure
    from pymatgen.io.ase import AseAtomsAdaptor
    structure=load_structure(raw)
    if not structure.is_ordered:
        raise ValueError("Partial occupations require an explicit ordered atomic configuration.")
    candidate=Candidate(name,"custom CIF",AseAtomsAdaptor.get_atoms(structure))
    validate_candidate(candidate,a,b)
    return candidate
