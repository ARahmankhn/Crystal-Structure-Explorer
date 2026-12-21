"""1D binary multiphase common-chemical-potential phase field (independent engine).

Finite-volume conservative diffusion + constrained pairwise obstacle relaxation.
This is not the native OpenPhase engine; both consume a common assessment.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from utils.kinetics.thermochemistry import GibbsTable


class LocalThermo:
    def __init__(self,table):
        self.t=table
        self.spl=[CubicSpline(table.x,g) for g in table.g]
        self.bounds=(float(table.mu.min()),float(table.mu.max()))

    def at_mu(self,mu,derivatives=False):
        xs=np.array([np.interp(mu,m,self.t.x) for m in self.t.mu])
        if not derivatives:return xs
        g=np.array([s(xs[i]) for i,s in enumerate(self.spl)])
        susceptibility=np.array([np.where((mu>self.t.mu[i,0])&(mu<self.t.mu[i,-1]),
                       1/np.maximum(s(xs[i],2),1e-12),0.) for i,s in enumerate(self.spl)])
        return xs,g,susceptibility

    def invert(self,c,phi):
        if np.any((c<self.t.x[0])|(c>self.t.x[-1])):raise ValueError("Local composition outside Gibbs grid.")
        lo=np.full_like(c,self.bounds[0]);hi=np.full_like(c,self.bounds[1])
        for _ in range(48):
            mid=(lo+hi)/2
            val=np.sum(phi*self.at_mu(mid),axis=0)
            lo=np.where(val<c,mid,lo);hi=np.where(val>=c,mid,hi)
        mu=(lo+hi)/2
        xs,g,susc=self.at_mu(mu,True)
        if np.max(np.abs(np.sum(phi*xs,axis=0)-c))>1e-8:raise ValueError("Local composition inversion did not converge.")
        return mu,xs,g,susc


def _lap(x,dx):
    return (np.roll(x,1,axis=-1)+np.roll(x,-1,axis=-1)-2*x)/dx**2


def solve(table: GibbsTable,kinetics,bulk_x_B,seed_fractions,*,cells=96,dx_m=5e-9,
          interface_width_m=25e-9,gamma_J_m2=.1,molar_volume_m3_mol=1e-5,
          dt_max_s=1e-5,steps=100,output_every=10):
    """Periodic equal-volume binary solution pilot; phase count 2–8, isothermal."""
    n=len(table.phases);weights=np.asarray(seed_fractions,float)
    if not (2<=n<=8 and type(cells)==int and 24<=cells<=512 and type(steps)==int and 1<=steps<=10000
            and type(output_every)==int and 1<=output_every<=steps and steps//output_every<=500
            and len(weights)==n and np.isfinite(weights).all() and np.all(weights>0) and np.isclose(weights.sum(),1)
            and 0<table.x[0]<bulk_x_B<table.x[-1]<1):
        raise ValueError("Use 2–8 phases, positive seeded fractions summing to one, valid bulk and bounded grid/steps.")
    if not np.isfinite([dx_m,interface_width_m,gamma_J_m2,molar_volume_m3_mol,dt_max_s]).all() or not (
         dx_m>0 and 4*dx_m<=interface_width_m<cells*dx_m/3 and gamma_J_m2>0 and molar_volume_m3_mol>0 and dt_max_s>0):
        raise ValueError("Positive SI coefficients; interface width at least four cells and below one third of domain.")
    T=table.temperature_K;el=table.elements;thermo=LocalThermo(table)
    W=4*gamma_J_m2/interface_width_m
    kappa=4*gamma_J_m2*interface_width_m/np.pi**2
    I=np.pi**2/(4*interface_width_m)
    L={(i,j):kinetics.evaluate("interface_mobility",el,table.phases[i],T,bulk_x_B,table.phases[j])*I
       for i in range(n) for j in range(i+1,n)}
    phi=np.zeros((n,cells));bounds=np.round(np.r_[0,np.cumsum(weights)]*cells).astype(int);bounds[-1]=cells
    if np.any(np.diff(bounds)<2):raise ValueError("Each initial seed must occupy at least two cells.")
    for i in range(n):phi[i,bounds[i]:bounds[i+1]]=1
    for _ in range(2):phi=.5*phi+.25*np.roll(phi,1,axis=1)+.25*np.roll(phi,-1,axis=1)
    lo,hi=thermo.bounds
    for _ in range(60):
        mu=(lo+hi)/2
        value=float(np.mean(np.sum(phi*thermo.at_mu(np.array([mu])) ,axis=0)))
        if value<bulk_x_B:lo=mu
        else:hi=mu
    c=np.sum(phi*thermo.at_mu(np.array([(lo+hi)/2])),axis=0)
    initial_c=float(c.mean());records=[];snapshots=[];time=0.;rejected=0
    def state(c,phi):
        mu,xs,g,susc=thermo.invert(c,phi)
        grad=(np.roll(phi,-1,axis=1)-phi)/dx_m
        E=float(np.mean(np.sum(phi*g,axis=0)/molar_volume_m3_mol+W*.5*(1-np.sum(phi*phi,axis=0))+kappa*.5*np.sum(grad*grad,axis=0)))
        return mu,xs,g,susc,E
    mu,xs,g,susc,E=state(c,phi)
    def snapshot(step,dt):
        row={"step":step,"time_s":time,"dt_s":dt,"mean_x_B":float(c.mean()),"free_energy_density_J_m3":E,
             "max_mass_error":abs(float(c.mean())-initial_c),"max_simplex_error":float(np.max(np.abs(phi.sum(axis=0)-1)))}
        row.update({f"mean_{p}":float(phi[i].mean()) for i,p in enumerate(table.phases)})
        records.append(row)
        for j in range(cells):
            r={"step":step,"time_s":time,"position_m":j*dx_m,"x_B":float(c[j])}
            r.update({p:float(phi[i,j]) for i,p in enumerate(table.phases)});snapshots.append(r)
    snapshot(0,0.)
    for step in range(1,steps+1):
        ds=np.zeros_like(phi)
        for i,p in enumerate(table.phases):
            ds[i]=kinetics.evaluate("chemical_diffusion",el,p,T,xs[i])
        # Positive local chemical Onsager coefficient: D_mix * dc/dmu.
        mobility=np.sum(phi*ds,axis=0)*np.sum(phi*susc,axis=0)
        neighbor=np.roll(mobility,-1)
        face=np.divide(2*mobility*neighbor,mobility+neighbor,out=np.zeros_like(mobility),where=mobility+neighbor>0)
        flux=-face*(np.roll(mu,-1)-mu)/dx_m
        dc=-(flux-np.roll(flux,1))/dx_m
        force=(g-mu[None,:]*xs)/molar_volume_m3_mol-W*phi-kappa*_lap(phi,dx_m)
        dt=min(dt_max_s,.18*dx_m**2/float(ds.max()),.15*dx_m**2/(kappa*max(L.values())*n))
        accepted=False
        for _ in range(24):
            cp=c+dt*dc;pp=phi.copy()
            # Pairwise exchanges preserve sum without renormalising composition.
            for (i,j),mob in L.items():
                active_i=(phi[i]+np.roll(phi[i],1)+np.roll(phi[i],-1))>1e-10
                active_j=(phi[j]+np.roll(phi[j],1)+np.roll(phi[j],-1))>1e-10
                delta=np.where(active_i&active_j,-.5*mob*(force[i]-force[j])*dt,0.)
                delta=np.clip(delta,-pp[i],pp[j])
                pp[i]+=delta;pp[j]-=delta
            if np.all((cp>=table.x[0])&(cp<=table.x[-1])) and np.min(pp)>=-1e-12:
                try:
                    new=state(cp,pp)
                    if new[-1]<=E+max(1e-4,abs(E)*1e-11):
                        accepted=True;break
                except ValueError:pass
            dt/=2;rejected+=1
        if not accepted:raise RuntimeError("Energy/mass stability backtracking failed; refine Gibbs/grid/time settings.")
        c,phi=cp,pp;mu,xs,g,susc,E=new;time+=dt
        if abs(c.mean()-initial_c)>2e-10 or np.max(np.abs(phi.sum(axis=0)-1))>1e-10:
            raise RuntimeError("Conservation check failed.")
        if step%output_every==0 or step==steps:snapshot(step,dt)
    meta={"schema":"alloyphase-multiphase-field-v7","thermodynamics":table.provenance,
          "kinetic_sha256":kinetics.sha256,"elements":list(el),"phases":list(table.phases),
          "bulk_x_B":bulk_x_B,"temperature_K":T,"cells":cells,"dx_m":dx_m,"interface_width_m":interface_width_m,
          "gamma_J_m2":gamma_J_m2,"molar_volume_m3_mol":molar_volume_m3_mol,"dt_max_s":dt_max_s,
          "accepted_steps":steps,"rejected_backtracks":rejected,
          "qualification":"Independent periodic 1D isothermal local-equilibrium diffuse-interface pilot; equal molar volumes/common isotropic gamma; seeded phases, not nucleation, elasticity or native OpenPhase."}
    return meta,pd.DataFrame(records),pd.DataFrame(snapshots)
