"""ICET fixed-lattice CE and canonical Monte Carlo beta integration."""
from importlib.metadata import version
from math import lgamma
import numpy as np
import pandas as pd
from .common import KB, reference_id, run_directory, row, save_result, temperatures
from utils.atomistics.calculators import Backend
from utils.atomistics.structures import prototype_cell, nearest_neighbor

def integrate_beta(beta, energies, n, nb):
    """Energies per atom, exact finite-cell ideal entropy at beta=0."""
    beta=np.asarray(beta,float); energies=np.asarray(energies,float)
    if beta.ndim!=1 or energies.shape!=beta.shape or len(beta)<2 or beta[0]!=0 or not np.all(np.diff(beta)>0) or not np.isfinite(energies).all() or not 0<=nb<=n:
        raise ValueError("Invalid thermodynamic integration grid.")
    log_omega=lgamma(n+1)-lgamma(nb+1)-lgamma(n-nb+1)
    integral=np.cumsum(np.diff(beta)*(energies[:-1]+energies[1:])/2)
    return (integral-log_omega/n)/beta[1:]

def occupied(base,a,b,nb,rng):
    result=base.copy()
    numbers=np.full(len(base),a,dtype="<U3")
    numbers[rng.choice(len(base),nb,replace=False)]=b
    result.set_chemical_symbols(numbers.tolist())
    return result

def configurational_free_energy(a,b,phase,prototype,model,t_values,root,
        scale=1.,training_repeat=3,n_train=24,mc_repeat=4,compositions=(0,.25,.5,.75,1),
        burn_sweeps=30,production_sweeps=100,replicas=2,beta_steps=12,seed=42,
        backend_factory=Backend,progress=None):
    from icet import ClusterSpace, ClusterExpansion
    from mchammer.calculators import ClusterExpansionCalculator
    from mchammer.ensembles import CanonicalEnsemble
    ts=temperatures(t_values)
    if a==b or prototype not in ("FCC","BCC","HCP") or not .8<=scale<=1.2:
        raise ValueError("Invalid common parent lattice.")
    if not (3<=training_repeat<=4 and 4<=mc_repeat<=8 and 12<=n_train<=100 and 2<=replicas<=5 and
            5<=burn_sweeps<=10000 and 10<=production_sweeps<=100000 and 4<=beta_steps<=100):
        raise ValueError("Invalid CE/sampling settings.")
    parent=prototype_cell(a,b,prototype,.5)
    parent.set_cell(parent.cell*scale,scale_atoms=True)
    cutoff=1.05*(nearest_neighbor(a)+nearest_neighbor(b))/2*scale
    cs=ClusterSpace(parent,[cutoff],chemical_symbols=[a,b])
    base=parent.repeat((training_repeat,)*3); nm=len(base)
    mcbase=parent.repeat((mc_repeat,)*3); n=len(mcbase)
    target=np.asarray(compositions,float)
    if not len(target) or not np.isfinite(target).all() or ((target<0)|(target>1)).any(): raise ValueError("Composition outside [0,1].")
    counts=sorted(set(np.rint(target*n).astype(int))|{0,n})
    b_targets=1/(KB*ts)
    beta=np.unique(np.r_[np.linspace(0,float(b_targets.max()),beta_steps+1),b_targets])
    work=n_train+len(counts)*replicas
    rng=np.random.default_rng(seed)
    path=run_directory(root)
    backend=backend_factory(model,a,b)
    samples=[]; vectors=[]; energies=[]; seen=set()
    for i in range(n_train):
        nb=0 if i==0 else nm if i==1 else int(rng.integers(1,nm))
        for _ in range(100):
            c=occupied(base,a,b,nb,rng)
            key=tuple(c.numbers)
            if key not in seen: break
        else: raise ValueError("Could not generate distinct training configurations.")
        seen.add(key)
        if progress: progress(i,work,f"Training configuration {i+1}")
        v=cs.get_cluster_vector(c)
        backend.prepare(c,path/f"training-{i:03d}")
        e=float(c.get_potential_energy())/nm
        if not np.isfinite(e): raise ValueError("Non-finite training energy.")
        vectors.append(v); energies.append(e); samples.append({"sample":i,"x_B":nb/nm,"energy_eV_atom":e,"symbols":" ".join(c.get_chemical_symbols())})
    X=np.asarray(vectors); y=np.asarray(energies)
    # Endmembers always in training. Fixed seeded interior holdout, never fitted.
    hold=rng.choice(np.arange(2,n_train),max(2,n_train//5),replace=False)
    train=np.setdiff1d(np.arange(n_train),hold)
    params,_,rank,_=np.linalg.lstsq(X[train],y[train],rcond=None)
    if rank!=X.shape[1]: raise ValueError("Rank-deficient cluster expansion; increase diverse training configurations.")
    pred=X@params
    rmse=float(np.sqrt(np.mean((pred[hold]-y[hold])**2)))
    for i,r in enumerate(samples): r.update(predicted_eV_atom=float(pred[i]),split="holdout" if i in hold else "train")
    pd.DataFrame(samples).to_csv(path/"training.csv",index=False)
    ce=ClusterExpansion(cs,params)
    ce.write(str(path/"cluster_expansion.ce"))
    ref=reference_id(backend.provenance)
    records=[]; traces=[]
    for ci,nb in enumerate(counts):
        ef=[]; fs=[]
        for rep in range(replicas):
            if progress: progress(n_train+ci*replicas+rep,work,f"Sampling x_B={nb/n:.3f}, replica {rep+1}/{replicas}")
            # Independently sample random infinite-temperature states.
            e_beta=[float(np.mean([ce.predict(occupied(mcbase,a,b,nb,rng)) for _ in range(64)]))]
            configuration=occupied(mcbase,a,b,nb,rng)
            if nb in (0,n):
                e_beta=[float(ce.predict(configuration))]*len(beta)
            else:
                for j,inv in enumerate(beta[1:]):
                    calc=ClusterExpansionCalculator(configuration,ce,scaling=n)
                    mc=CanonicalEnsemble(configuration,calc,temperature=1/(KB*inv),boltzmann_constant=KB,
                        random_seed=int(rng.integers(1,2**31-1)),ensemble_data_write_interval=n,
                        trajectory_write_interval=n*(burn_sweeps+production_sweeps))
                    mc.run(n*(burn_sweeps+production_sweeps))
                    potential=mc.data_container.get("potential",start=burn_sweeps*n+1)
                    if len(potential)<production_sweeps-1: raise RuntimeError("Insufficient production samples.")
                    e_beta.append(float(np.mean(potential))/n)
                    configuration=mc.structure.copy()
            fs.append(integrate_beta(beta,e_beta,n,nb)); ef.append(e_beta)
            traces.extend(dict(n_B=nb,replica=rep,beta_eV_inverse=float(v),mean_energy_eV_atom=float(e)) for v,e in zip(beta,e_beta))
        fs=np.asarray(fs); ef=np.asarray(ef)
        for temp,inv in zip(ts,b_targets):
            j=int(np.searchsorted(beta,inv))
            records.append(row(a,b,phase,nb/n,temp,fs[:,j-1].mean(),"helmholtz",None,ref,"static+ICET_canonical_MC",
              mean_energy_eV_atom=float(ef[:,j].mean()),replica_sem_eV_atom=float(fs[:,j-1].std(ddof=1)/np.sqrt(replicas)),
              holdout_rmse_eV_atom=rmse,n_sites=n,volume_A3_atom=mcbase.cell.volume/n))
    pd.DataFrame(traces).to_csv(path/"beta_integration.csv",index=False)
    return save_result(path,pd.DataFrame(records),{"model":backend.provenance,"reference_id":ref,"icet_version":version("icet"),
        "prototype":prototype,"parent_cell_A":parent.cell.array.tolist(),"pair_cutoff_A":cutoff,
        "training_sites":nm,"n_training_samples":n_train,"holdout_indices":hold.tolist(),"holdout_rmse_eV_atom":rmse,
        "mc_sites":n,"burn_sweeps":burn_sweeps,"production_sweeps":production_sweeps,"replicas":replicas,
        "beta_points_eV_inverse":beta.tolist(),"seed":seed,
        "limitation":"Fixed lattice nearest-neighbor CE; no relaxation or vibrations. Replica SEM excludes fit, quadrature, size and equilibration bias. Validate convergence and extend cluster basis before scientific use."})
