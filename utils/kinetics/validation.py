"""Actual literature coarsening-rate holdout / generic independent Arrhenius validation."""
import numpy as np
import pandas as pd
from utils.kinetics.database import R


def validate_rate(df,draws=4000,seed=42):
    """Fit ln(K) vs 1/T to train only and test held-out temperatures.
    Reported ± is treated as 1sigma conditional, not assumed guaranteed.
    """
    cols=["T_K","K_m3_s","sigma_K_m3_s","role","source"]
    if not set(cols)<=set(df.columns):raise ValueError(f"Require {cols}.")
    d=df[cols].copy()
    for c in cols[:3]:d[c]=pd.to_numeric(d[c],errors="raise")
    if not np.isfinite(d[cols[:3]]).all().all() or (d[cols[:3]]<=0).any().any() or not set(d.role)<={"train","validation"} or d.source.isna().any() or (d.source.astype(str).str.strip()=="").any():
        raise ValueError("Invalid positive rates, uncertainties or provenance.")
    a=d[d.role=="train"];b=d[d.role=="validation"].copy()
    if len(a)<3 or b.empty or a.T_K.nunique()!=len(a) or set(a.T_K)&set(b.T_K) or not b.T_K.between(a.T_K.min(),a.T_K.max()).all():
        raise ValueError("At least three unique training temperatures; disjoint interpolation holdout required.")
    x=lambda t:np.column_stack([np.ones(len(t)),1e3/np.asarray(t)])
    A=x(a.T_K);y=np.log(a.K_m3_s);sig=np.asarray(a.sigma_K_m3_s/a.K_m3_s)
    if np.any(sig>.5):raise ValueError("Relative-error log approximation is not appropriate above 50%.")
    W=A/sig[:,None];p=np.linalg.lstsq(W,y/sig,rcond=None)[0]
    if p[1]>=0:raise ValueError("Arrhenius fit must have positive activation energy.")
    cov=np.linalg.inv(W.T@W)*max(1.,float(np.sum(((A@p-y)/sig)**2)/(len(a)-2)))
    rng=np.random.default_rng(seed);samples=rng.multivariate_normal(p,cov,size=draws);B=x(b.T_K)
    nominal=np.exp(B@p);pred=np.exp(samples@B.T)
    noisy=np.exp(samples@B.T+rng.normal(0,np.asarray(b.sigma_K_m3_s/b.K_m3_s),pred.shape))
    b["predicted_K_m3_s"]=nominal;b["q025"],b["q975"]=np.quantile(pred,[.025,.975],axis=0)
    b["predictive_q025"],b["predictive_q975"]=np.quantile(noisy,[.025,.975],axis=0)
    b["relative_error"]=(nominal-b.K_m3_s)/b.K_m3_s
    b["within_predictive_interval"]=(b.K_m3_s>=b.predictive_q025)&(b.K_m3_s<=b.predictive_q975)
    metrics={"prefactor_m3_s":float(np.exp(p[0])),"activation_J_mol":float(-p[1]*1e3*R),
             "calibration_rows":len(a),"validation_rows":len(b),"relative_rmse":float(np.sqrt(np.mean(b.relative_error**2))),
             "predictive_coverage":float(b.within_predictive_interval.mean()),"draws":draws,"seed":seed,
             "qualification":"Empirical Arrhenius interpolation of measured coarsening rates. Reported ± treated as Gaussian 1sigma conditionally; no CALPHAD population-model validation or generalisation beyond this alloy."}
    return metrics,b
