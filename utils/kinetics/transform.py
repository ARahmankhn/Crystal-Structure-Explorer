"""Empirical, CALPHAD-gated single-reaction TTT/CCT with conditional parameter UQ."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid
from utils.equilibrium import read_database,available_phases,calculate_binary


@dataclass
class JMAK:
    temperatures: np.ndarray
    parameters: np.ndarray # ln(n), ln(tau per calibration T)
    covariance: np.ndarray
    provenance: dict

    def fraction(self,T,t,p=None):
        p=self.parameters if p is None else np.asarray(p)
        T,t=np.broadcast_arrays(np.asarray(T,float),np.asarray(t,float))
        if np.any(T<self.temperatures[0]) or np.any(T>self.temperatures[-1]) or np.any(t<0):
            raise ValueError("Outside calibrated temperature/time domain.")
        ln_tau=np.interp(T,self.temperatures,p[1:])
        n=np.exp(p[0]);z=t/np.exp(ln_tau)
        return -np.expm1(-np.minimum(z**n,750))

    def draw(self,rng):
        p=rng.multivariate_normal(self.parameters,self.covariance)
        if not np.isfinite(p).all() or not .2<=np.exp(p[0])<=6 or np.any(np.abs(p[1:])>30):
            raise ValueError("Nonphysical kinetic parameter draw.")
        return p


def observations(df):
    cols=["T_K","time_s","fraction","sigma_fraction","role","run_id","source"]
    if not set(cols)<=set(df.columns):raise ValueError(f"Require observation columns {cols}.")
    d=df[cols].copy()
    for c in cols[:4]:d[c]=pd.to_numeric(d[c],errors="raise")
    if not 12<=len(d)<=10000 or not np.isfinite(d[cols[:4]]).all().all() or (d.T_K<=0).any() or (d.time_s<=0).any() or ((d.fraction<=0)|(d.fraction>=1)).any() or ((d.sigma_fraction<=0)|(d.sigma_fraction>.5)).any():
        raise ValueError("Provide finite positive temperatures/time and interior normalized fractions with observation uncertainty.")
    if not set(d.role)<={"train","validation"} or d[["run_id","source"]].isna().any().any() or (d[["run_id","source"]].astype(str).apply(lambda c:c.str.strip()=="")).any().any():
        raise ValueError("Explicit train/validation roles and provenance required.")
    if len(set(d[d.role=="train"].run_id)&set(d[d.role=="validation"].run_id)):
        raise ValueError("Training and validation run IDs overlap.")
    return d


def fit_jmak(df):
    d=observations(df);train=d[d.role=="train"]
    temps=np.sort(train.T_K.unique())
    if not 3<=len(temps)<=30 or any(len(g)<3 or g.time_s.nunique()<3 for _,g in train.groupby("T_K")):
        raise ValueError("Train on 3–30 isotherms with at least three distinct times per isotherm.")
    t,v,s=[train[k].to_numpy() for k in ("time_s","fraction","sigma_fraction")]
    ix=np.searchsorted(temps,train.T_K)
    def fun(p):
        n=np.exp(p[0]);z=np.exp(np.clip(n*(np.log(t)-p[ix+1]),-700,7))
        return (-np.expm1(-z)-v)/s
    init=np.r_[np.log(1.5),[np.log(train[train.T_K==k].time_s.median()) for k in temps]]
    fit=least_squares(fun,init,bounds=(np.r_[np.log(.2),np.full(len(temps),-25.)],np.r_[np.log(6),np.full(len(temps),25.)]))
    rank=np.linalg.matrix_rank(fit.jac)
    if not fit.success or rank<len(init) or len(train)<=rank:raise ValueError("JMAK fit not identifiable.")
    cov=np.linalg.pinv(fit.jac.T@fit.jac)*max(1.,float(np.sum(fit.fun**2)/(len(train)-rank)))
    return JMAK(temps,fit.x,cov,{"training_sha256":sha256(train.to_csv(index=False).encode()).hexdigest(),
                 "training_run_ids":sorted(set(map(str,train.run_id))),"training_rows":len(train),
                 "n":float(np.exp(fit.x[0])),"tau_s":np.exp(fit.x[1:]).tolist(),
                 "qualification":"Single reaction, common exponent, interpolated log timescale, conditional covariance."})


def thermodynamic_gate(raw,a,b,parent,product,x,temps,pressure=101325.):
    phases=available_phases(read_database(raw),a,b)
    if parent==product or not {parent,product}<=set(phases):raise ValueError("Invalid parent/product phase labels.")
    result=calculate_binary(raw,a,b,phases,np.asarray(temps,float),[x],pressure)
    if not result.conditions.valid.all():raise ValueError("Unresolved equilibrium along temperature path.")
    v=result.vertices; fractions=v[v.phase==product].groupby("temperature_K").phase_fraction.sum()
    f=np.array([fractions.get(t,0.) for t in temps])
    if np.any(f<=1e-7):raise ValueError("Product is not stable over the requested path; choose a narrower calibrated range.")
    return f,result.provenance


def _draws(model,n,seed):
    if not 20<=n<=1000:raise ValueError("Use 20–1000 uncertainty draws.")
    rng=np.random.default_rng(seed);ps=[]
    for i in range(n):
        try:ps.append(model.draw(rng))
        except ValueError:pass
    if len(ps)<.8*n:raise ValueError("Too many rejected JMAK parameter draws.")
    return np.asarray(ps)


def ttt_cct(model,raw,a,b,parent,product,x,*,thresholds=(.01,.5,.99),rates=(.1,1.,10.),pressure=101325.,
            points=81,draws=200,seed=42):
    ths=np.array(thresholds,float);rates=np.asarray(rates,float)
    if not 11<=points<=301 or not 1<=len(rates)<=30 or not 1<=len(ths)<=10 or not np.isfinite(np.r_[ths,rates]).all() or np.any((ths<=0)|(ths>=1)) or np.any(rates<=0):
        raise ValueError("Invalid fraction thresholds, cooling rates or discretisation.")
    T=np.linspace(model.temperatures[0],model.temperatures[-1],points)
    f,prov=thermodynamic_gate(raw,a,b,parent,product,x,T,pressure)
    ps=_draws(model,draws,seed);params=model.parameters
    def ttt(p):return np.exp(np.interp(T,model.temperatures,p[1:]))[:,None]*(-np.log1p(-ths)[None,:])**(1/np.exp(p[0]))
    nominal=ttt(params);direct=np.array([ttt(p) for p in ps]);q=np.quantile(direct,[.025,.975],axis=0)
    rows=[{"T_K":float(t),"fraction":float(h),"time_s":float(nominal[i,j]),"time_q025_s":float(q[0,i,j]),"time_q975_s":float(q[1,i,j]),
           "equilibrium_product_mole_fraction":float(f[i])} for i,t in enumerate(T) for j,h in enumerate(ths)]
    cct=[];curves=[]
    TD=T[::-1]
    for rate in rates:
        times=(TD[0]-TD)/rate
        def calc(p):
            z=cumulative_trapezoid(np.exp(-np.interp(TD,model.temperatures,p[1:])),times,initial=0.)
            return -np.expm1(-np.minimum(z**np.exp(p[0]),750))
        nom=calc(params);samples=np.array([calc(p) for p in ps]);low,hi=np.quantile(samples,[.025,.975],axis=0)
        curves.extend({"cooling_rate_K_s":float(rate),"time_s":float(t),"T_K":float(temp),"fraction":float(n),"q025":float(l),"q975":float(h)} for t,temp,n,l,h in zip(times,TD,nom,low,hi))
        for h in ths:
            def cross(arr):
                return float(np.interp(h,arr,times)) if arr[-1]>=h else np.nan
            t=cross(nom);vv=np.array([cross(s) for s in samples]);hit=np.isfinite(vv)
            # Do not manufacture a finite finish temperature from right-censored runs.
            lo,high=np.quantile(vv[hit],[.025,.975]) if hit.all() else (np.nan,np.nan)
            cct.append({"cooling_rate_K_s":float(rate),"fraction":float(h),"time_s":t,"T_K":TD[0]-rate*t,
                        "time_q025_s":lo,"time_q975_s":high,"probability_threshold_reached":float(hit.mean())})
    meta={"schema":"alloyphase-ttt-cct-v7","thermodynamics":prov,"parent":parent,"product":product,"bulk_x_B":x,
          "model":model.provenance,"draws":len(ps),"requested_draws":draws,"seed":seed,
          "qualification":"Relative transformed fraction of a single calibrated reaction; CCT uses additive equivalent time with common n. No competing reactions, martensite, changing equilibrium cap or extrapolation."}
    return meta,pd.DataFrame(rows),pd.DataFrame(cct),pd.DataFrame(curves)


def validate_jmak(model,df,draws=200,seed=43):
    d=observations(df);hold=d[d.role=="validation"].copy()
    if hold.empty:raise ValueError("Provide independent validation runs.")
    if set(map(str,hold.run_id))&set(model.provenance["training_run_ids"]):raise ValueError("Validation run was used for training.")
    T,t=hold.T_K.to_numpy(),hold.time_s.to_numpy();ps=_draws(model,draws,seed)
    nominal=model.fraction(T,t);samples=np.array([model.fraction(T,t,p) for p in ps])
    rng=np.random.default_rng(seed+1)
    noisy=np.clip(samples+rng.normal(0,hold.sigma_fraction.to_numpy(),samples.shape),0,1)
    hold["predicted_fraction"]=nominal
    hold["q025"],hold["q975"]=np.quantile(samples,[.025,.975],axis=0)
    hold["predictive_q025"],hold["predictive_q975"]=np.quantile(noisy,[.025,.975],axis=0)
    hold["residual"]=nominal-hold.fraction
    metrics={"rows":len(hold),"rmse_fraction":float(np.sqrt(np.mean(hold.residual**2))),"bias_fraction":float(hold.residual.mean()),
             "predictive_coverage":float(np.mean((hold.fraction>=hold.predictive_q025)&(hold.fraction<=hold.predictive_q975))),
             "qualification":"Conditional model-parameter and supplied measurement uncertainty; not model-form uncertainty."}
    return metrics,hold
