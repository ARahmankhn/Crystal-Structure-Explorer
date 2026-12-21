"""Dilute spherical precipitation/coarsening with explicit conserved solute."""
import numpy as np
import pandas as pd
from scipy.constants import Boltzmann
from utils.kinetics.database import R


def coarsening_constant(handoff,kinetics,gamma,molar_volume):
    """Local dilute LSW-like rate for mean radius cubed, m^3/s."""
    if not gamma>0 or not molar_volume>0:raise ValueError("Positive interfacial energy and molar volume required.")
    xm=handoff["matrix_x_eq"];xp=handoff["precipitate_x_eq"]
    D=kinetics.evaluate("chemical_diffusion",handoff["elements"],handoff["matrix"],handoff["T_K"],xm)
    return 8*gamma*molar_volume*D/(9*handoff["matrix_gpp_J_mol"]*(xp-xm)**2)


def population(handoff,kinetics,radii_m,densities_m3,times_s,*,gamma_J_m2,molar_volume_m3_mol,
               cutoff_m=1e-9,nucleation_prefactor_m3_s=0.,max_substeps=20000):
    """Isothermal seeded population + optional homogeneous CNT pilot.
    Local Gibbs-Thomson linearisation, diffusion and interface resistances,
    fixed precipitate composition, equal atomic molar volumes. Number-weighted radii.
    """
    r=np.asarray(radii_m,float);N=np.asarray(densities_m3,float);ts=np.asarray(times_s,float)
    gamma=float(gamma_J_m2);Vm=float(molar_volume_m3_mol)
    if (len(r)!=len(N) or not 1<=len(r)<=100 or len(ts)<2 or len(ts)>501 or
        not np.isfinite(np.r_[r,N,ts,gamma,Vm,cutoff_m,nucleation_prefactor_m3_s]).all() or
        np.any(r<=cutoff_m) or np.any(N<0) or ts[0]!=0 or np.any(np.diff(ts)<=0) or
        min(gamma,Vm,cutoff_m)<=0 or nucleation_prefactor_m3_s<0):
        raise ValueError("Provide valid positive SI coefficients, seed radii/densities and increasing time grid from zero.")
    el=handoff["elements"];T=handoff["T_K"];matrix=handoff["matrix"];prec=handoff["precipitate"]
    x0=handoff["bulk_x_B"];xm0=handoff["matrix_x_eq"];xp=handoff["precipitate_x_eq"];gpp=handoff["matrix_gpp_J_mol"]
    sign=1 if xp>xm0 else -1
    orient=lambda x:x if sign==1 else 1-x
    u0,ue,up=map(orient,(x0,xm0,xp));gap=up-ue
    if not 0<ue<u0<up<1.0000001 or not gpp>0:raise ValueError("Require physical supersaturated tie-line and positive matrix curvature.")
    Ms=kinetics.evaluate("interface_mobility",el,matrix,T,x0,prec)
    def state(r,N):
        f=float(np.sum(N*(4*np.pi/3)*r**3))
        if not 0<=f<=.10000001:raise ValueError("Volume fraction exceeds dilute model limit (0.10).")
        u=(u0-f*up)/(1-f)
        if not 0<u<1 or abs(u-ue)>min(.05,.5*gap):raise ValueError("Matrix composition outside local Gibbs-Thomson linearisation.")
        return f,u
    def rates(r,N):
        f,u=state(r,N)
        if len(r):
            us=ue+2*gamma*Vm/(r*gap*gpp)
            # Small subcritical particles beyond the local curvature law are explicitly removed.
            if np.any(us>=up):raise ValueError("Seed radius too small for local Gibbs-Thomson model; increase cutoff.")
            D=kinetics.evaluate("chemical_diffusion",el,matrix,T,orient(u))
            dr=(u-us)/(r*(up-us)/D+Vm/(Ms*(up-us)*gpp))
        else:dr=np.empty(0)
        return f,u,dr
    r_floor=max(cutoff_m,2*gamma*Vm/(gap*gpp*.5*gap))
    if np.any(r<=r_floor):raise ValueError("Seed below local-curvature radius cutoff.")
    t=0.;records=[];bins=[];removed=0.;added=0.;substeps=0
    def save():
        f,u=state(r,N);total=N.sum()
        row={"time_s":t,"volume_fraction":f,"matrix_x_B":orient(u),"number_density_m3":float(total),
             "mean_radius_m":float(np.dot(N,r)/total) if total else 0.,
             "mean_radius_cubed_m3":float((np.dot(N,r)/total)**3) if total else 0.,
             "mass_balance_error":float(abs((1-f)*orient(u)+f*xp-x0)),
             "dissolved_number_density_m3":removed,"nucleated_number_density_m3":added}
        records.append(row)
        bins.extend({"time_s":t,"radius_m":float(a),"number_density_m3":float(b)} for a,b in zip(r,N))
    save()
    for target in ts[1:]:
        while t<target*(1-1e-13):
            if substeps>=max_substeps:raise RuntimeError("Substep limit; refine physical parameters or output duration.")
            f,u,dr=rates(r,N)
            dt=target-t
            if len(r) and np.any(np.abs(dr)>0):
                dt=min(dt,float(np.min(.03*r[np.abs(dr)>0]/np.abs(dr[np.abs(dr)>0]))))
            # Homogeneous CNT, only a local thermodynamic driving-force estimate.
            J=0.;r_n=0.
            dg=gap*gpp*(u-ue)/Vm
            if nucleation_prefactor_m3_s and dg>0:
                r_n=1.05*2*gamma/dg
                barrier=16*np.pi*gamma**3/(3*dg**2)
                J=nucleation_prefactor_m3_s*np.exp(-barrier/(Boltzmann*T))
                if r_n<=r_floor or not np.isfinite(r_n):J=0.
                if J>0:
                    dt=min(dt,1e-4/(J*(4*np.pi/3)*r_n**3))
            for _ in range(24):
                rp=r+dt*dr;mask=rp>r_floor
                rn=rp[mask];nn=N[mask]
                if J*dt>0:
                    rn=np.r_[rn,r_n];nn=np.r_[nn,J*dt]
                try:
                    state(rn,nn)
                    break
                except ValueError:dt/=2
            else:raise RuntimeError("Population integration could not maintain mass/validity.")
            if dt<=0 or t+dt==t:raise RuntimeError("Unresolvable population time step.")
            removed+=float(N[~mask].sum());added+=J*dt
            r,N=rn,nn;t+=dt;substeps+=1
            if len(r)>500:raise RuntimeError("Nucleation cohort limit; use smaller nucleation rate or shorter duration.")
        t=float(target);save()
    K=coarsening_constant(handoff,kinetics,gamma,Vm)
    meta={"schema":"alloyphase-population-v7","thermodynamics":handoff,"kinetic_sha256":kinetics.sha256,
          "gamma_J_m2":gamma,"molar_volume_m3_mol":Vm,"radius_cutoff_m":r_floor,
          "nucleation_prefactor_m3_s":nucleation_prefactor_m3_s,"lsw_K_m3_s":K,
          "substeps":substeps,"qualification":"Dilute isothermal spherical mean-field model, fixed precipitate composition and local curvature. No elastic interaction, coalescence, morphology, multicomponent diffusion or calibrated nucleation rate."}
    return meta,pd.DataFrame(records),pd.DataFrame(bins)


def coarsening_uq(handoff,kinetics,gamma,molar_volume,*,sigma_ln_gamma=0.,sigma_ln_gpp=0.,draws=200,seed=42):
    """Conditional MC kinetic/energy/curvature UQ, not full thermodynamic posterior."""
    if not 20<=draws<=5000 or min(sigma_ln_gamma,sigma_ln_gpp)<0:raise ValueError("Invalid uncertainty configuration.")
    rng=np.random.default_rng(seed);values=[]
    for _ in range(draws):
        try:
            db=kinetics.draw(rng)
            h={**handoff,"matrix_gpp_J_mol":handoff["matrix_gpp_J_mol"]*float(np.exp(rng.normal(0,sigma_ln_gpp)))}
            v=coarsening_constant(h,db,gamma*float(np.exp(rng.normal(0,sigma_ln_gamma))),molar_volume)
            if np.isfinite(v) and v>0:values.append(v)
        except ValueError:pass
    if len(values)<.8*draws:raise ValueError("Too many invalid uncertainty draws.")
    lo,med,hi=np.quantile(values,[.025,.5,.975])
    return {"nominal_K_m3_s":coarsening_constant(handoff,kinetics,gamma,molar_volume),"q025":float(lo),
            "median":float(med),"q975":float(hi),"valid_draws":len(values),"requested_draws":draws,"seed":seed,
            "qualification":"Conditional independent gamma/curvature and correlated kinetic parameter draws; no model-form or full CALPHAD uncertainty."}
