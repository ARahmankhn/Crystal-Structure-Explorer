"""Sampled binary common-tangent construction; never extrapolates temperature data."""
import numpy as np
import pandas as pd
from .common import COLUMNS, temperatures

def validate_samples(data):
    missing=set(COLUMNS)-set(data.columns)
    if missing: raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df=data.copy()
    if df.empty: raise ValueError("No free-energy samples.")
    for key in ("element_A","element_B","phase","kind","reference_id","method"):
        if df[key].isna().any() or df[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing {key}.")
        df[key]=df[key].astype(str)
    for key in ("element_A","element_B","kind","reference_id"):
        if df[key].nunique()!=1: raise ValueError(f"Mixed {key}: incompatible data cannot be combined automatically.")
    if df.element_A.iloc[0]==df.element_B.iloc[0]: raise ValueError("Distinct elements required.")
    for key in ("x_B","temperature_K","free_energy_eV_atom","pressure_bar"):
        df[key]=pd.to_numeric(df[key],errors="raise")
    if not np.isfinite(df[["x_B","temperature_K","free_energy_eV_atom"]]).all().all() or not df.x_B.between(0,1).all() or (df.temperature_K<0).any():
        raise ValueError("Invalid compositions, temperatures or energies.")
    if df.kind.iloc[0]=="gibbs":
        if not np.isfinite(df.pressure_bar).all() or df.pressure_bar.nunique()!=1:
            raise ValueError("Gibbs samples require a single finite pressure in bar.")
    elif df.kind.iloc[0]=="helmholtz":
        if df.pressure_bar.notna().any(): raise ValueError("Fixed-volume Helmholtz samples must have blank pressure.")
        if df.method.nunique()!=1: raise ValueError("Do not mix incomplete harmonic and configurational free energies; assemble consistent contributions first.")
    else: raise ValueError("kind must be gibbs or helmholtz.")
    if df.duplicated(["phase","x_B","temperature_K"]).any():
        raise ValueError("Duplicate phase/composition/temperature samples; resolve replicate data first.")
    if not {0.,1.}<=set(df.x_B): raise ValueError("Both pure-element endpoints must be represented.")
    # Avoid silently mixing model contributions within a phase.
    if (df.groupby("phase").method.nunique()>1).any():
        raise ValueError("Each phase must have a single free-energy method.")
    return df

def temperature_range(df):
    limits=df.groupby(["phase","x_B"]).temperature_K.agg(["min","max"])
    lo,hi=float(limits["min"].max()),float(limits["max"].min())
    if lo>hi: raise ValueError("No shared temperature domain across phase/composition samples.")
    return lo,hi

def _lower_hull(points,tol):
    hull=[]
    for point in points:
        while len(hull)>=2:
            l,m=hull[-2:]
            # Remove strictly above chord, plus collinear interior samples to
            # avoid spuriously subdividing two-phase ties.
            chord=l[1]+(point[1]-l[1])*(m[0]-l[0])/(point[0]-l[0])
            if m[1]>=chord-tol: hull.pop()
            else: break
        hull.append(point)
    return hull

def phase_map(data,t_values,nx=101,tolerance=1e-8):
    df=validate_samples(data)
    t=temperatures(t_values,allow_zero=True)
    lo,hi=temperature_range(df)
    if t.min()<lo-1e-10 or t.max()>hi+1e-10:
        raise ValueError(f"Temperatures outside common domain [{lo:g}, {hi:g}] K; extrapolation prohibited.")
    if not 2<=nx<=501 or not 0<=tolerance<=1e-4:
        raise ValueError("Invalid phase map resolution or energy tolerance.")
    groups=list(df.groupby(["phase","x_B"],sort=True))
    phase_x={p:sorted(g.x_B.unique()) for p,g in df.groupby("phase")}
    grid=[]; ties=[]; nodes=[]
    for temp in t:
        sample={}
        for (phase,x),g in groups:
            g=g.sort_values("temperature_K")
            f=float(np.interp(temp,g.temperature_K,g.free_energy_eV_atom))
            sample.setdefault(float(x),[]).append((f,phase))
        points=[]
        ga=min(v for v,_ in sample[0.]); gb=min(v for v,_ in sample[1.])
        for x,entries in sorted(sample.items()):
            f=min(v for v,_ in entries)
            labels=tuple(sorted(p for v,p in entries if v<=f+tolerance))
            points.append((x,f,labels))
            for energy,phase in entries:
                nodes.append({"temperature_K":temp,"x_B":x,"phase":phase,"free_energy_eV_atom":energy,"formation_free_energy_eV_atom":energy-(1-x)*ga-x*gb})
        hull=_lower_hull(points,tolerance)
        for left,right in zip(hull,hull[1:]):
            xl,fl,pl=left; xr,fr,pr=right
            p,q=pl[0],pr[0]
            # A segment within one sampled phase without a higher-energy
            # intermediate state represents piecewise-linear single-phase interpolation.
            interior=[x for x in phase_x[p] if xl<x<xr] if p==q else []
            above=any(next(v for v,ph in sample[x] if ph==p)>
                      fl+(fr-fl)*(x-xl)/(xr-xl)+tolerance for x in interior)
            collinear_labels={ph for x,f,labels in points if xl<x<xr and
                abs(f-(fl+(fr-fl)*(x-xl)/(xr-xl)))<=tolerance for ph in labels}
            degenerate=len(pl)>1 or len(pr)>1 or bool(collinear_labels-{p,q})
            region=" / ".join(sorted(set(pl+pr)|collinear_labels))+" (degenerate)" if degenerate else (
                p if p==q and not above else f"{p} + {q}" if p!=q else f"{p} + {p} (miscibility gap)")
            two=degenerate or p!=q or above
            if two:
                ties.append(dict(temperature_K=temp,x_left=xl,x_right=xr,phase_left=p,phase_right=q,region=region))
            for x in np.linspace(0,1,nx):
                if x<xl-1e-12 or x>xr+1e-12 or (x>=xr-1e-12 and xr<1): continue
                fraction=(x-xl)/(xr-xl)
                label=region
                if np.isclose(x,xl,atol=1e-12,rtol=0): label=" / ".join(pl)
                if np.isclose(x,xr,atol=1e-12,rtol=0): label=" / ".join(pr)
                grid.append(dict(temperature_K=temp,x_B=x,region=label,phase_left=p,phase_right=q,
                    x_left=xl,x_right=xr,fraction_right=fraction if two and not degenerate else np.nan,
                    free_energy_eV_atom=fl+(fr-fl)*fraction,
                    formation_free_energy_eV_atom=fl+(fr-fl)*fraction-(1-x)*ga-x*gb))
    return pd.DataFrame(grid),pd.DataFrame(ties,columns=["temperature_K","x_left","x_right","phase_left","phase_right","region"]),pd.DataFrame(nodes)
