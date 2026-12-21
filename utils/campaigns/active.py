"""Transparent acquisition ranking for expensive DFT labels.

Scores are heuristic disagreement/novelty and optional GP discrepancy
uncertainty, not calibrated posterior confidence in phase stability.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from .campaign import load_campaign,collect
from ase.io import read

def descriptors(root,m):
    protos=sorted({s["prototype"] for s in m["structures"]})
    rows=[]
    for s in m["structures"]:
        atoms=read(root/s["file"]); x=s["n_B"]/s["n_atoms"]
        diag=s.get("diagnostics",{}); shells=diag.get("shells",[])
        corr=[z["correlation"] for z in shells[:3]]; corr+=(3-len(corr))*[0.]
        mask=[1.]*min(len(shells),3)+[0.]*max(0,3-len(shells))
        rows.append([x,atoms.get_volume()/len(atoms)/20.,len(atoms)/128.,*corr,*mask,*[float(s["prototype"]==p) for p in protos]])
    return np.asarray(rows,float)

def gp_residual(X,y,Xtest,length_scale=.5,noise=.003):
    """Fixed, documented RBF kernel on structural descriptors; eV/atom."""
    if length_scale<=0 or noise<=0 or not len(X) or not np.isfinite(X).all() or not np.isfinite(y).all(): raise ValueError("Invalid GP inputs.")
    from scipy.linalg import cho_factor,cho_solve
    amp=max(.01,float(np.std(y)),float(np.mean(abs(y))))
    def k(a,b): return amp**2*np.exp(-cdist(a,b,"sqeuclidean")/(2*length_scale**2))
    K=k(X,X)+np.eye(len(X))*noise**2
    L=cho_factor(K)
    cross=k(X,Xtest)
    mean=float(np.mean(y)); pred=mean+cross.T@cho_solve(L,y-mean)
    var=np.maximum(amp**2-np.sum(cross*cho_solve(L,cross),axis=0),0.)
    return pred,np.sqrt(var)

def _scaled(v):
    v=np.asarray(v,float); mx=np.max(v)
    return v/mx if mx>0 else np.zeros_like(v)

def rank_candidates(root,dft_model_index,budget=10,length_scale=.5,noise_eV_atom=.003):
    root,m=load_campaign(root,True)
    if m["relaxation"]["mode"]!="single-point":
        raise ValueError("Active learning compares identical fixed geometries; use a single-point campaign (relax separately).")
    if not isinstance(dft_model_index,int) or not 0<=dft_model_index<len(m["models"]) or m["models"][dft_model_index]["engine"]!="DFT (Quantum ESPRESSO)":
        raise ValueError("Choose a DFT model index present in the manifest.")
    if not 1<=budget<=500: raise ValueError("Budget must be 1–500 DFT tasks.")
    ml=[i for i,s in enumerate(m["models"]) if s["engine"] in ("MACE","CHGNet")]
    if not ml: raise ValueError("Campaign needs at least one MLIP model.")
    tab,hulls=collect(root); X=descriptors(root,m)
    names=[s["candidate"] for s in m["structures"]]
    ref={i:hulls[i]["table"].set_index("candidate").reindex(names) for i in ml+[dft_model_index]}
    xs=np.array([s["n_B"]/s["n_atoms"] for s in m["structures"]])
    dft=ref[dft_model_index]; labelled=dft.status.eq("ok").to_numpy()
    eligible=np.ones(len(names),bool)
    for mi in ml:
        eligible &= ref[mi].status.eq("ok").to_numpy() & np.isfinite(ref[mi].formation_eV_atom.to_numpy(float))
    if not eligible.any(): raise ValueError("Complete MLIP endmembers and candidate fixed-geometry energies before acquisition.")
    em=np.array([ref[mi].formation_eV_atom.to_numpy(float) for mi in ml]); eh=np.array([ref[mi].above_hull_eV_atom.to_numpy(float) for mi in ml])
    pending=np.flatnonzero(eligible & ~labelled)
    if not len(pending): return pd.DataFrame(columns=["task","candidate","selected","acquisition_score"])
    discrepancy=em[:,pending].std(axis=0)
    near=np.exp(-eh[:,pending].min(axis=0)/.05)
    # Prioritize all elemental candidate references before residual fitting.
    pure=(xs[pending]==0)|(xs[pending]==1)
    trained=labelled & eligible & np.isfinite(dft.formation_eV_atom.to_numpy(float))
    gp_ok=bool(np.all(labelled[(xs==0)|(xs==1)]) and trained.sum()>=4)
    gp_mean=np.full(len(pending),np.nan); gp_std=np.zeros(len(pending))
    if gp_ok:
        y=dft.formation_eV_atom.to_numpy(float)[trained]-em[:,trained].mean(axis=0)
        gp_mean,gp_std=gp_residual(X[trained],y,X[pending],length_scale,noise_eV_atom)
    base=.40*_scaled(discrepancy)+.25*near+.20*_scaled(gp_std)
    picked=[]; available=list(range(len(pending))); scores={}; novelties={}
    # Greedy diversity relative to labelled structures and earlier batch picks.
    while available:
        refs=np.flatnonzero(labelled).tolist()+[int(pending[j]) for j in picked]
        novelty=(cdist(X[pending[available]],X[refs]).min(axis=1) if refs else np.ones(len(available)))
        values=base[available]+.15*_scaled(novelty)+2*pure[available]
        k=int(np.argmax(values)); j=available.pop(k); scores[j]=float(values[k]);novelties[j]=float(novelty[k]);picked.append(j)
    tasks={t["structure_index"]:t["index"] for t in m["tasks"] if t["model_index"]==dft_model_index}
    out=[]
    for rank,j in enumerate(picked,1):
        i=pending[j]
        out.append({"rank":rank,"task":tasks[int(i)],"candidate":names[i],"x_B":xs[i],"selected":rank<=budget,
                    "acquisition_score":scores[j],"pure_reference_priority":bool(pure[j]),"mlip_disagreement_eV_atom":discrepancy[j],
                    "nearest_descriptor_distance":novelties[j],"min_above_hull_eV_atom":float(eh[:,i].min()),
                    "gp_residual_mean_eV_atom":gp_mean[j],"gp_residual_std_eV_atom":gp_std[j] if gp_ok else np.nan,
                    "gp_enabled":gp_ok})
    return pd.DataFrame(out)
