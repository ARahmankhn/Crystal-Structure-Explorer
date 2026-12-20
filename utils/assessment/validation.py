"""Experimental holdout validation and conditional parameter uncertainty propagation."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from .fitting import energy,tdb_text,phase_descriptor
from utils.equilibrium import calculate_binary

OBS_COLUMNS=["element_A","element_B","kind","phase_1","phase_2","x_B_phase_1",
             "x_B_phase_2","temperature_K","pressure_bar","source","role"]

def observations(fit,table):
    missing=set(OBS_COLUMNS)-set(table.columns)
    if missing or table.empty: raise ValueError(f"Experimental observation schema missing: {sorted(missing)} or empty.")
    d=table.copy()
    if set(d.element_A)!={fit.elements[0]} or set(d.element_B)!={fit.elements[1]}:
        raise ValueError("Experimental element order differs from fit.")
    if d.source.isna().any() or d.source.astype(str).str.strip().eq("").any(): raise ValueError("Each observation needs a source/citation.")
    if not set(d.role)<={"calibration","validation"} or not set(d.kind)<={"melting","tie_line","solidus","liquidus"}:
        raise ValueError("Use calibration/validation role and melting, tie_line, solidus or liquidus type.")
    if d.duplicated(["kind","phase_1","phase_2","x_B_phase_1","x_B_phase_2","temperature_K","pressure_bar","source"]).any():
        raise ValueError("Duplicate observation; do not double-weight calibration/validation records.")
    # Same measurement coordinates may not be in both training and validation, even with different citations.
    if (d.groupby(["kind","phase_1","phase_2","x_B_phase_1","x_B_phase_2","temperature_K","pressure_bar"],dropna=False).role.nunique()>1).any():
        raise ValueError("Calibration and validation measurements overlap.")
    for key in ("x_B_phase_1","x_B_phase_2","temperature_K","pressure_bar"):
        d[key]=pd.to_numeric(d[key],errors="raise")
    phases={p["name"] for p in fit.phases}
    if not (set(d.phase_1)|set(d.phase_2))<=phases: raise ValueError("Observation contains phases not in fitted model.")
    if not np.isfinite(d[["x_B_phase_1","x_B_phase_2","temperature_K","pressure_bar"]]).all().all() or not d.x_B_phase_1.between(0,1).all() or not d.x_B_phase_2.between(0,1).all() or (d.temperature_K<=0).any():
        raise ValueError("Invalid experimental coordinates.")
    if not np.allclose(d.pressure_bar,fit.pressure_bar,atol=.001,rtol=0):
        raise ValueError("Experimental pressure differs from the fixed-pressure model.")
    for r in d.itertuples():
        if r.kind=="melting" and (r.x_B_phase_1 not in (0.,1.) or r.x_B_phase_1!=r.x_B_phase_2 or r.phase_1==r.phase_2):
            raise ValueError("Pure melting rows require two distinct phases at the same pure endpoint.")
        if r.kind=="tie_line" and abs(r.x_B_phase_1-r.x_B_phase_2)<1e-7:
            raise ValueError("Interior tie-line compositions must differ.")
        if r.kind in ("solidus","liquidus") and (not 0<r.x_B_phase_1<1 or r.x_B_phase_1!=r.x_B_phase_2 or r.phase_1==r.phase_2):
            raise ValueError("Boundary observations use the same interior bulk composition in both x fields, with phase_1 the measured boundary phase.")
    return d

def exclude_calibration_overlap(data,calibration):
    """Guard a posterior against validation uploads that reuse calibrated coordinates."""
    keys=["kind","phase_1","phase_2","x_B_phase_1","x_B_phase_2","temperature_K","pressure_bar"]
    test=data[data.role=="validation"]
    if not test.merge(calibration,on=keys).empty:
        raise ValueError("Validation overlaps measurements used in ESPEI calibration.")

def _at_x(fit,p,x,t,c):
    if p["type"]=="compound" and not np.isclose(p["x_B"],x,atol=1e-9): return np.inf
    return float(energy(fit,p["name"],x,t,c))

def predict_melting(fit,r,coefficients=None):
    lo,hi=fit.temperature_range_K; x=float(r.x_B_phase_1); c=coefficients
    p,q=phase_descriptor(fit,r.phase_1),phase_descriptor(fit,r.phase_2)
    def delta(t): return _at_x(fit,p,x,t,c)-_at_x(fit,q,x,t,c)
    d0,d1=delta(lo),delta(hi)
    if not np.isfinite([d0,d1]).all() or d0*d1>0 or abs(d0-d1)<1e-12: return np.nan
    t=float(brentq(delta,lo,hi))
    g=_at_x(fit,p,x,t,c)
    if any(_at_x(fit,m,x,t,c)<g-1e-7 for m in fit.phases): return np.nan
    return t

def predict_tie(fit,r,coefficients=None):
    t=float(r.temperature_K)
    if not fit.temperature_range_K[0]<=t<=fit.temperature_range_K[1]: return (np.nan,np.nan)
    x=(float(r.x_B_phase_1)+float(r.x_B_phase_2))/2
    raw=tdb_text(fit,coefficients).encode()
    result=calculate_binary(raw,*fit.elements,[p["name"] for p in fit.phases],[t],[x],max(fit.pressure_bar*1e5,1e-6))
    vert=result.vertices
    if len(vert)!=2: return (np.nan,np.nan)
    if r.phase_1==r.phase_2:
        if set(vert.phase)!={r.phase_1}: return (np.nan,np.nan)
        vals=sorted(vert.x_B_phase)
        if r.x_B_phase_1>r.x_B_phase_2: vals.reverse()
        return tuple(vals)
    if set(vert.phase)!={r.phase_1,r.phase_2}: return (np.nan,np.nan)
    return tuple(float(vert[vert.phase==p].x_B_phase.iloc[0]) for p in (r.phase_1,r.phase_2))


def slope(fit,p,x,t,c):
    from utils.thermodynamics.common import KB
    if p["type"]!="solution" or not 0<x<1: raise ValueError("Interior substitutional solution required.")
    a=c[p["start"]:p["start"]+p["count"]].reshape(-1,2)@np.array([1,t/fit.scale_K])
    d=1-2*x
    derivative=a[1]-a[0]+KB*t*np.log(x/(1-x))
    for k,val in enumerate(a[2:]):
        derivative+=val*(d**(k+1)-(2*k*x*(1-x)*d**(k-1) if k else 0))
    return float(derivative)

def predict_boundary_temperature(fit,r,coefficients=None):
    """Solve common-tangent equations at a measured fixed overall composition."""
    from scipy.optimize import least_squares
    c=fit.coefficients if coefficients is None else np.asarray(coefficients,float)
    p,q=phase_descriptor(fit,r.phase_1),phase_descriptor(fit,r.phase_2)
    if p["type"]!="solution" or q["type"]!="solution": return np.nan
    x=float(r.x_B_phase_1); lo,hi=fit.temperature_range_K
    # Center temperature coordinate to condition the root solve. Start without using observed T.
    def equations(z):
        t=lo+(hi-lo)*z[0]; y=z[1]
        gp=float(energy(fit,p["name"],x,t,c)); gq=float(energy(fit,q["name"],y,t,c))
        mu=slope(fit,p,x,t,c); nu=slope(fit,q,y,t,c)
        return np.array([mu-nu,gp-gq+(y-x)*mu])/.1
    roots=[]
    for t0 in (.25,.75):
        for y0 in (max(.0001,x-.08),min(.9999,x+.08)):
            opt=least_squares(equations,[t0,y0],bounds=([0,1e-8],[1,1-1e-8]),ftol=1e-10,xtol=1e-10,gtol=1e-10,max_nfev=100)
            if np.max(np.abs(equations(opt.x)))>1e-6: continue
            t=lo+(hi-lo)*opt.x[0]; y=opt.x[1]
            if not lo+1e-5<t<hi-1e-5: continue
            mu=slope(fit,p,x,t,c); gp=float(energy(fit,p["name"],x,t,c))
            # Reject metastable tangent lines if another sampled phase undercuts them.
            stable=True
            for desc in fit.phases:
                xx=np.array([desc["x_B"]]) if desc["type"]=="compound" else np.linspace(0,1,1001)
                if np.min(energy(fit,desc["name"],xx,t,c)-(gp+mu*(xx-x)))<-1e-7:
                    stable=False;break
            if stable and not any(abs(t-u)<.001 and abs(y-v)<1e-5 for u,v in roots): roots.append((t,y))
    return float(roots[0][0]) if len(roots)==1 else np.nan

def coefficient_draws(fit,n=50,seed=42):
    if not 10<=n<=1000: raise ValueError("Use 10–1000 uncertainty draws.")
    cov=(fit.covariance+fit.covariance.T)/2
    vals,vecs=np.linalg.eigh(cov)
    if vals.min()<-1e-10: raise ValueError("Invalid fit covariance.")
    return fit.coefficients+np.random.default_rng(seed).normal(size=(n,len(vals)))@(vecs*np.sqrt(np.maximum(vals,0))).T

def validate_experiment(fit,data,draws=None):
    obs=observations(fit,data)
    valid=obs[obs.role=="validation"]
    if valid.empty: raise ValueError("No independent validation observations; calibration data are not scored as validation.")
    if draws is not None and (not np.isfinite(draws).all() or draws.ndim!=2 or draws.shape[1]!=len(fit.coefficients) or len(draws)>1000):
        raise ValueError("Invalid uncertainty draws.")
    rows=[]
    for r in valid.itertuples():
        base={"kind":r.kind,"phase_1":r.phase_1,"phase_2":r.phase_2,"source":r.source,"x_B_phase_1":r.x_B_phase_1,"x_B_phase_2":r.x_B_phase_2,"observation_temperature_K":r.temperature_K,"pressure_bar":r.pressure_bar,"published_uncertainty_K":getattr(r,"published_uncertainty_K",np.nan)}
        if r.kind in ("melting","solidus","liquidus"):
            func=predict_melting if r.kind=="melting" else predict_boundary_temperature
            pred=func(fit,r)
            if r.kind!="melting" and draws is not None and len(draws)>100: raise ValueError("For boundary-temperature validation use at most 100 draws.")
            samples=np.array([func(fit,r,c) for c in draws]) if draws is not None else np.array([])
            entries=[("temperature_K",r.temperature_K,pred,samples)]
        else:
            pred=predict_tie(fit,r)
            # Limit expensive pycalphad calls for holdouts; full bands use fast sampled envelopes.
            if draws is not None and len(draws)>100: raise ValueError("For exact tie-line validation use at most 100 draws.")
            samples=np.array([predict_tie(fit,r,c) for c in draws]) if draws is not None else np.empty((0,2))
            entries=[("x_B_phase_1",r.x_B_phase_1,pred[0],samples[:,0]),("x_B_phase_2",r.x_B_phase_2,pred[1],samples[:,1])]
        for quantity,measured,pred,samples in entries:
            ok=samples[np.isfinite(samples)]
            interval=np.quantile(ok,[.025,.975]) if len(ok)>=5 else [np.nan,np.nan]
            rows.append(dict(base,quantity=quantity,observed=measured,predicted=pred,
                residual=pred-measured,lower_95=float(interval[0]),upper_95=float(interval[1]),
                resolved_draw_fraction=float(len(ok)/len(samples)) if len(samples) else np.nan,
                status="resolved" if np.isfinite(pred) else "unresolved"))
    result=pd.DataFrame(rows)
    summary=[]
    for q,g in result.groupby("quantity"):
        e=g.residual.dropna().to_numpy()
        summary.append(dict(quantity=q,observations=len(g),resolved=len(e),
                            rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,
                            mae=float(np.mean(np.abs(e))) if len(e) else np.nan,
                            bias=float(np.mean(e)) if len(e) else np.nan))
    return result,pd.DataFrame(summary)

def sampled_pair(fit,t,p,q,coefficients=None,nx=401):
    """Dense composition envelope: conditional tie endpoints, not a continuous exact solver."""
    from utils.thermodynamics.envelope import _lower_hull
    x=np.linspace(0,1,nx)
    points={}
    for desc in fit.phases:
        xp=np.array([desc["x_B"]]) if desc["type"]=="compound" else x
        vals=energy(fit,desc["name"],xp,t,coefficients)
        for xi,gi in zip(xp,vals):
            points.setdefault(float(xi),[]).append((float(gi),desc["name"]))
    hull=[]
    for xi,gs in sorted(points.items()):
        minimum=min(g for g,_ in gs); labels=tuple(sorted(name for g,name in gs if g<=minimum+1e-10))
        hull.append((xi,minimum,labels))
    hull=_lower_hull(hull,1e-10)
    candidates=[]
    for l,r in zip(hull,hull[1:]):
        if len(l[2])!=1 or len(r[2])!=1 or r[0]-l[0]<1.5/(nx-1): continue
        left,right=l[2][0],r[2][0]
        if left==p and right==q: candidates.append((l[0],r[0]))
        elif left==q and right==p: candidates.append((r[0],l[0]))
    return candidates[0] if len(candidates)==1 else (np.nan,np.nan)

def boundary_bands(fit,phase_1,phase_2,t_values,draws,nx=401):
    if phase_1==phase_2 or phase_descriptor(fit,phase_1) is None or phase_descriptor(fit,phase_2) is None:
        raise ValueError("Choose two distinct fitted phases.")
    if not 101<=nx<=1001 or not 5<=len(draws)<=1000 or len(t_values)*len(draws)>20000:
        raise ValueError("Invalid band sampling resolution/workload.")
    records=[]
    for t in t_values:
        nominal=sampled_pair(fit,t,phase_1,phase_2,nx=nx)
        series=np.array([sampled_pair(fit,t,phase_1,phase_2,c,nx) for c in draws])
        ok=series[np.isfinite(series).all(axis=1)]
        quant=np.quantile(ok,[.025,.5,.975],axis=0) if len(ok)>=5 else np.full((3,2),np.nan)
        for j,p in enumerate([phase_1,phase_2]):
            records.append(dict(temperature_K=t,phase=p,phase_other=phase_2 if j==0 else phase_1,
              nominal_x_B=nominal[j],lower_95=quant[0,j],median_x_B=quant[1,j],upper_95=quant[2,j],
              resolved_draw_fraction=len(ok)/len(draws),composition_grid_spacing=1/(nx-1)))
    return pd.DataFrame(records)
