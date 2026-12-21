"""Reproducible fixed-composition pair-correlation SQS optimization.

Optimizes actual periodic shell correlations (including image multiplicities).
This is a pair-only SQS, not full multi-cluster ICET optimization.
"""
from dataclasses import dataclass
import numpy as np
from ase.neighborlist import neighbor_list
from utils.atomistics.structures import prototype_cell,METALS,SUPPORTED_PROTOTYPES,nearest_neighbor,Candidate

@dataclass
class SQS:
    atoms: object
    diagnostics: dict

def shell_graph(atoms,nn,n_shells):
    if not 1<=n_shells<=6: raise ValueError("Use 1–6 neighbor shells.")
    i,j,d=neighbor_list("ijd",atoms,4.1*nn,self_interaction=False)
    # Periodic image neighbors are separate bonds; use directed multiplicity.
    shell_values=[]; groups=np.full(len(d),-1,int)
    for idx in np.argsort(d):
        radius=float(d[idx])
        if not shell_values or abs(radius-shell_values[-1])>1e-5*nn:
            if len(shell_values)==n_shells: break
            shell_values.append(radius)
        groups[idx]=len(shell_values)-1
    valid=groups>=0
    if len(shell_values)!=n_shells: raise ValueError("Not enough distinct neighbor shells.")
    i,j,g=i[valid],j[valid],groups[valid]
    counts=np.bincount(g,minlength=n_shells)
    if np.any(counts==0): raise ValueError("Empty neighbor shell.")
    return i,j,g,counts,np.array(shell_values)

def optimize_sqs(a,b,prototype,x,repeat=3,shells=3,steps=3000,seed=42):
    if a==b or a not in METALS or b not in METALS or prototype not in SUPPORTED_PROTOTYPES:
        raise ValueError("Select distinct supported metals and a supported lattice.")
    if not isinstance(repeat,int) or not 2<=repeat<=5 or not isinstance(steps,int) or not 1<=steps<=100000 or not isinstance(seed,int) or not 0<=seed<2**32 or not np.isfinite(x) or not 0<=x<=1:
        raise ValueError("Invalid SQS repeat, steps, seed or fraction.")
    n=len(prototype_cell(a,b,prototype,.5))*repeat**3
    if n>128: raise ValueError("SQS campaign cells are limited to 128 atoms.")
    nb=int(np.rint(x*n)); actual=nb/n
    if 0<x<1 and nb in (0,n): raise ValueError("Requested interior composition rounds to an endmember; increase repeat.")
    atoms=prototype_cell(a,b,prototype,actual).repeat((repeat,)*3)
    nn=(1-actual)*nearest_neighbor(a)+actual*nearest_neighbor(b)
    i,j,g,counts,dist=shell_graph(atoms,nn,shells)
    rng=np.random.default_rng(seed)
    spins=np.full(n,-1,dtype=np.int8); spins[rng.choice(n,nb,replace=False)]=1
    target=(2*actual-1)**2
    def sums(s): return np.bincount(g,weights=s[i]*s[j],minlength=shells)
    def loss(total): return float(np.mean((total/counts-target)**2))
    total=sums(spins); initial=loss(total); best=initial; best_spins=spins.copy()
    # Include both directed ends in the affected edge set; periodic self-bonds
    # are invariant under swaps. Avoid recomputing the entire graph each step.
    adjacent=[np.flatnonzero((i==k)|(j==k)) for k in range(n)]
    current=initial; accepted=0
    if 0<nb<n:
        for step in range(steps):
            ia=int(rng.choice(np.flatnonzero(spins==-1))); ib=int(rng.choice(np.flatnonzero(spins==1)))
            affected=np.union1d(adjacent[ia],adjacent[ib])
            ii,jj,gg=i[affected],j[affected],g[affected]
            old=spins[ii]*spins[jj]
            spins[ia],spins[ib]=spins[ib],spins[ia]
            delta=np.bincount(gg,weights=spins[ii]*spins[jj]-old,minlength=shells)
            trial=loss(total+delta)
            # Geometric cooling in squared-correlation objective units.
            temp=.04*(.00002/.04)**(step/max(steps-1,1))
            if trial<=current or rng.random()<np.exp(-(trial-current)/temp):
                accepted+=1; total+=delta; current=trial
                if trial<best: best=trial; best_spins=spins.copy()
            else: spins[ia],spins[ib]=spins[ib],spins[ia]
    atoms.set_chemical_symbols([b if s==1 else a for s in best_spins])
    corr=sums(best_spins)/counts
    diag={"prototype":prototype,"requested_x_B":float(x),"x_B":actual,"n_atoms":n,"n_B":nb,"seed":seed,
          "steps":steps,"accepted_swaps":accepted,"objective":"mean squared deviation from infinite random pair correlations",
          "initial_rmse":float(np.sqrt(initial)),"pair_rmse":float(np.sqrt(best)),"target_pair_correlation":target,
          "shells":[{"shell":k+1,"distance_A":float(dist[k]),"directed_bonds":int(counts[k]),"correlation":float(corr[k]),
                     "self_image_fraction":float(np.sum((g==k)&(i==j))/counts[k])} for k in range(shells)],
          "limitation":"Fixed-size pair-only SQS; higher clusters and configurational ensemble not represented. Check shell errors and size convergence."}
    return SQS(atoms,diag)

def generate_sqs_grid(a,b,prototypes,compositions,repeat=3,shells=3,steps=3000,seeds=2,seed=42,ordered=True):
    if not 1<=seeds<=8 or not 0<=seed<=2**32-seeds: raise ValueError("Use 1–8 independent starts and valid seed.")
    prototypes=list(dict.fromkeys(prototypes)); xs=sorted(set(float(x) for x in compositions)|{0.,1.})
    if not prototypes or len(prototypes)*len(xs)*seeds>200 or any(not np.isfinite(x) or not 0<=x<=1 for x in xs):
        raise ValueError("Invalid SQS grid or workload (maximum 200 starts).")
    output=[]; diagnostics={}
    for proto in prototypes:
        seen=set()
        for x in xs:
            trials=[optimize_sqs(a,b,proto,x,repeat,shells,steps,seed+k) for k in range(seeds if 0<x<1 else 1)]
            best=min(trials,key=lambda r:r.diagnostics["pair_rmse"])
            d=best.diagnostics; nb,n=d["n_B"],d["n_atoms"]
            if nb in seen: raise ValueError(f"{proto}: multiple requested compositions map to {nb}/{n}; change grid or repeat.")
            seen.add(nb)
            name=f"{proto}-{nb}of{n}-SQS"
            d["starts"]=[{"seed":r.diagnostics["seed"],"pair_rmse":r.diagnostics["pair_rmse"]} for r in trials]
            output.append(Candidate(name,proto,best.atoms));diagnostics[name]=d
    if ordered:
        from utils.atomistics.structures import generate_candidates
        for candidate in generate_candidates(a,b,[prototypes[0]],[.5],repeat=2,ordered=True):
            if candidate.prototype in ("B2","L12","L10"):
                output.append(candidate); diagnostics[candidate.name]={"prototype":candidate.prototype,"kind":"ordered prototype; not SQS"}
    return output,diagnostics
