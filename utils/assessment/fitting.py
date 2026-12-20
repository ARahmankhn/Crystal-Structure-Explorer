"""Weighted, reference-safe binary CALPHAD fitting and TDB export."""
from dataclasses import dataclass
from io import StringIO
from hashlib import sha256
import json
import re
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.special import xlogy
from ase.data import atomic_numbers, atomic_masses
from utils.thermodynamics.common import KB,KJMOL_PER_EV
from utils.thermodynamics.envelope import validate_samples,temperature_range

EV_J_MOL=KJMOL_PER_EV*1000

@dataclass
class Fit:
    elements: tuple
    pressure_bar: float
    reference_id: str
    temperature_range_K: tuple
    scale_K: float
    phases: list
    coefficients: np.ndarray
    covariance: np.ndarray
    diagnostics: pd.DataFrame
    residuals: pd.DataFrame
    source_sha256: str

    def metadata(self):
        return {"elements":list(self.elements),"pressure_bar":self.pressure_bar,"reference_id":self.reference_id,
            "temperature_range_K":list(self.temperature_range_K),"scale_K":self.scale_K,"phases":self.phases,
            "coefficients_eV_atom":self.coefficients.tolist(),"covariance_eV_atom_squared":self.covariance.tolist(),
            "source_sha256":self.source_sha256,"model":"binary one-sublattice Redlich-Kister + ideal mixing; line compounds",
            "limitation":"Fit domain only; no magnetic, sublattice-order or pressure model. Covariance is conditional on model form and stated sample-error assumptions; not total prediction uncertainty."}

def design(x,t,phase,scale):
    x,t=np.broadcast_arrays(np.asarray(x,float),np.asarray(t,float))
    tau=t/scale
    if phase["type"]=="compound":
        return np.stack([np.ones_like(x),tau],axis=-1)
    basis=[1-x,x]+[x*(1-x)*(1-2*x)**k for k in range(phase["order"]+1)]
    return np.stack([q*z for q in basis for z in (np.ones_like(tau),tau)],axis=-1)

def ideal(x,t,phase):
    x,t=np.broadcast_arrays(np.asarray(x,float),np.asarray(t,float))
    if phase["type"]=="compound": return np.zeros_like(x)
    return KB*t*(xlogy(x,x)+xlogy(1-x,1-x))

def fit_gibbs(data,order=1):
    raw=data.to_csv(index=False).encode()
    df=validate_samples(data)
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}",df.reference_id.iloc[0]): raise ValueError("reference_id must be an identifier (letters, numbers, . _ : -).")
    if df.pressure_bar.iloc[0]<0: raise ValueError("Negative pressure is unsupported by this fixed-isobar TDB model.")
    if df.kind.iloc[0]!="gibbs": raise ValueError("Fit complete, compatible Gibbs energies, not Helmholtz samples.")
    if not isinstance(order,(int,np.integer)) or not 0<=order<=3: raise ValueError("Redlich–Kister order must be 0–3.")
    if (df.temperature_K<=0).any(): raise ValueError("TDB fitting requires positive Kelvin temperatures.")
    a,b=df.element_A.iloc[0],df.element_B.iloc[0]
    if any(e not in atomic_numbers for e in (a,b)): raise ValueError("Invalid element symbols.")
    df["role"]=df.get("role",pd.Series("train",index=df.index)).astype(str)
    if not set(df.role)<={"train","holdout"}: raise ValueError("role must be train or holdout.")
    training=df[df.role=="train"]
    if set(training.phase)!=set(df.phase): raise ValueError("Every phase needs training samples.")
    if not {0.,1.}<=set(training.x_B): raise ValueError("Training must include both elemental endpoints.")
    lo,hi=temperature_range(training)
    if hi<=lo: raise ValueError("A finite shared training temperature interval is required.")
    if ((df[df.role=="holdout"].temperature_K<lo)|(df[df.role=="holdout"].temperature_K>hi)).any(): raise ValueError("Holdout samples must be inside the common training temperature range.")
    scale=max(hi,1.)
    weights="sigma_eV_atom" in df.columns
    if weights:
        df["sigma_eV_atom"]=pd.to_numeric(df.sigma_eV_atom,errors="raise")
        if not np.isfinite(df.sigma_eV_atom).all() or (df.sigma_eV_atom<=0).any(): raise ValueError("All uncertainties must be positive finite 1-sigma values.")
    descriptors=[]; params=[]; blocks=[]; diagnostics=[]; residuals=[]
    for name,g in df.groupby("phase",sort=True):
        if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,30}",name): raise ValueError("Use valid uppercase TDB phase labels (e.g. FCC_A1).")
        points=sorted(g[g.role=="train"].x_B.unique())
        if len(points)==1:
            x=float(points[0]); fraction=Fraction(x).limit_denominator(24)
            if abs(float(fraction)-x)>1e-7: raise ValueError(f"{name}: compound composition needs a rational stoichiometry with denominator <=24.")
            p={"name":name,"type":"compound","x_B":x,"numerator":fraction.numerator,"denominator":fraction.denominator}
            if not np.allclose(g.x_B,x): raise ValueError("Holdout composition mismatches compound stoichiometry.")
        else:
            if points[0]!=0 or points[-1]!=1: raise ValueError(f"{name}: a continuous substitutional phase needs both endmembers; do not extrapolate unmeasured composition ranges.")
            p={"name":name,"type":"solution","order":int(order)}
        g=g.copy(); train=g.role=="train"; xx=g.x_B.to_numpy(); tt=g.temperature_K.to_numpy()
        X=design(xx,tt,p,scale); y=g.free_energy_eV_atom.to_numpy()-ideal(xx,tt,p)
        sigma=g.sigma_eV_atom.to_numpy() if weights else np.ones(len(g))
        W=X[train]/sigma[train,None]; target=y[train]/sigma[train]
        coef,_,rank,s=np.linalg.lstsq(W,target,rcond=None)
        n=int(train.sum()); k=X.shape[1]
        if rank!=k or n<=k: raise ValueError(f"{name}: rank-deficient/underdetermined fit; add temperatures and compositions or lower RK order.")
        pred=X@coef+ideal(xx,tt,p); err=pred-g.free_energy_eV_atom.to_numpy()
        chi2=float(np.sum((err[train]/sigma[train])**2)/(n-k))
        # Known sigmas are not shrunk by an accidentally small residual.
        cov=np.linalg.pinv(W.T@W,rcond=1e-13)*(max(1.,chi2) if weights else chi2)
        start=len(params); p.update(start=start,count=k)
        descriptors.append(p); params.extend(coef); blocks.append(cov)
        val=err[~train]
        diagnostics.append({"phase":name,"n_train":n,"n_holdout":int((~train).sum()),"parameters":k,
             "condition_number":float(s[0]/s[-1]),"train_rmse_meV_atom":float(np.sqrt(np.mean(err[train]**2))*1000),
             "holdout_rmse_meV_atom":float(np.sqrt(np.mean(val**2))*1000) if len(val) else np.nan,
             "uncertainty_basis":"supplied independent sigma; chi-square inflated" if weights else "estimated iid regression residual"})
        g["predicted_eV_atom"]=pred; g["residual_eV_atom"]=err; residuals.append(g)
    from scipy.linalg import block_diag
    return Fit((a,b),float(df.pressure_bar.iloc[0]),df.reference_id.iloc[0],(lo,hi),scale,descriptors,
               np.array(params),block_diag(*blocks),pd.DataFrame(diagnostics),pd.concat(residuals,ignore_index=True),sha256(raw).hexdigest())

def phase_descriptor(fit,name):
    return next((p for p in fit.phases if p["name"]==name),None)

def energy(fit,phase,x,t,coefficients=None):
    p=phase_descriptor(fit,phase)
    if p is None: raise ValueError(f"Unknown phase {phase}.")
    x=np.asarray(x,float); t=np.asarray(t,float)
    if np.any((x<0)|(x>1)) or np.any((t<fit.temperature_range_K[0])|(t>fit.temperature_range_K[1])):
        raise ValueError("Composition or temperature is outside fit domain.")
    if p["type"]=="compound" and not np.allclose(x,p["x_B"],atol=1e-9,rtol=0): raise ValueError("Wrong compound stoichiometry.")
    c=fit.coefficients if coefficients is None else np.asarray(coefficients,float)
    return design(x,t,p,fit.scale_K)@c[p["start"]:p["start"]+p["count"]]+ideal(x,t,p)

def tdb_text(fit,coefficients=None,symbolic=False):
    a,b=fit.elements; A,B=a.upper(),b.upper(); lo,hi=fit.temperature_range_K
    c=fit.coefficients if coefficients is None else np.asarray(coefficients,float)
    if c.shape!=fit.coefficients.shape or not np.isfinite(c).all(): raise ValueError("Invalid fitted coefficients.")
    fmt=lambda f:f"{float(f):.15g}"
    lines=["$ AlloyPhase v0.4 fitted binary model (not an assessed database).",
           f"$ Reference {fit.reference_id}; fit pressure {fit.pressure_bar:g} bar; valid T {lo:g}–{hi:g} K.".replace("–","-")]
    for el,s in [(a,A),(b,B)]: lines.append(f"ELEMENT {s} BLANK {atomic_masses[atomic_numbers[el]]:.8g} 0 0 !")
    lines+=["ELEMENT VA VACUUM 0 0 0 !","TYPE_DEFINITION % SEQ * !"]
    # Symbol coefficients are in J/mol atoms, matching ESPEI convention.
    if symbolic:
        for i,val in enumerate(c): lines.append(f"FUNCTION VV{i:04d} {fmt(lo)} {fmt(val*EV_J_MOL)}; {fmt(hi)} N !")
    def term(i): return f"VV{i:04d}#" if symbolic else fmt(c[i]*EV_J_MOL)
    def pair(i, multiplier=1.):
        return f"({fmt(multiplier)})*(({term(i)})+({term(i+1)})*T/{fmt(fit.scale_K)})"
    for p in fit.phases:
        n=p["name"]; i=p["start"]
        if p["type"]=="solution":
            lines.extend([f"PHASE {n} % 1 1 !",f"CONSTITUENT {n} :{A},{B}: !"])
            entries=[(A,0,pair(i)),(B,0,pair(i+2))]
            for k in range(p["order"]+1):
                ordered=",".join(sorted((A,B)))
                entries.append((ordered,k,pair(i+4+2*k,(-1)**k if A>B else 1)))
        else:
            num,den=p["numerator"],p["denominator"]
            if num in (0,den):
                el=A if num==0 else B
                lines.extend([f"PHASE {n} % 1 1 !",f"CONSTITUENT {n} :{el}: !"])
                entries=[(el,0,pair(i))]
            else:
                lines.extend([f"PHASE {n} % 2 {den-num} {num} !",f"CONSTITUENT {n} :{A}:{B}: !"])
                entries=[(f"{A}:{B}",0,pair(i,den))]
        lines.extend(f"PARAMETER G({n},{const};{k}) {fmt(lo)} {expr}; {fmt(hi)} N !" for const,k,expr in entries)
    raw="\n".join(lines)+"\n"
    from pycalphad import Database
    Database(StringIO(raw))
    return raw

def save_fit(fit,path):
    path.mkdir(parents=True,exist_ok=True)
    (path/"model.json").write_text(json.dumps(fit.metadata(),indent=2,allow_nan=False))
    (path/"fitted.tdb").write_text(tdb_text(fit))
    (path/"symbolic.tdb").write_text(tdb_text(fit,symbolic=True))
    fit.diagnostics.to_csv(path/"fit_diagnostics.csv",index=False)
    fit.residuals.to_csv(path/"fit_residuals.csv",index=False)
    return path

def load_fit(path):
    m=json.loads(path.read_text())
    return Fit(tuple(m["elements"]),m["pressure_bar"],m["reference_id"],tuple(m["temperature_range_K"]),
               m["scale_K"],m["phases"],np.asarray(m["coefficients_eV_atom"]),np.asarray(m["covariance_eV_atom_squared"]),
               pd.DataFrame(),pd.DataFrame(),m["source_sha256"])
