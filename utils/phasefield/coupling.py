"""CALPHAD-derived local constitutive inputs for the v0.6 phase-field pilots."""
from hashlib import sha256
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from utils.equilibrium import calculate_binary,read_database,available_phases


def _setup(raw,a,b,names,pressure,lo,hi):
    if not np.isfinite([pressure,lo,hi]).all() or not 0<lo<hi or pressure<=0:
        raise ValueError("Positive pressure and increasing positive temperatures required.")
    all_phases=available_phases(read_database(raw),a,b)
    if len(set(names))!=len(names) or not set(names)<=set(all_phases):
        raise ValueError("Choose distinct compatible phases.")
    return all_phases


def _meta(raw,a,b,mode,names,pressure,lo,hi,all_phases):
    return {"schema":"alloyphase-phasefield-coupling-v6","mode":mode,"elements":[a,b],
            "phase_index":dict(enumerate(names)),"all_equilibrium_phases":all_phases,
            "database_sha256":sha256(raw).hexdigest(),"pressure_Pa":float(pressure),
            "temperature_range_K":[float(lo),float(hi)],"engine":"pycalphad "+version("pycalphad"),
            "composition_basis":"atomic fraction B","qualification":"Candidate-dependent local equilibrium model; not a calibrated kinetic prediction."}


def _pair(raw,a,b,phases,names,t,x,pressure):
    r=calculate_binary(raw,a,b,phases,[float(t)],[float(x)],pressure)
    v=r.vertices
    if len(v)!=2 or set(v.phase)!=set(names):
        raise ValueError(f"Unique {' + '.join(names)} tie-line not found at {t:g} K and x_B={x:g}.")
    vals=[float(v[v.phase==name].x_B_phase.iloc[0]) for name in names]
    if not all(0<=z<=1 for z in vals) or abs(vals[0]-vals[1])<1e-5:
        raise ValueError("Invalid or degenerate coexistence endpoints.")
    return vals


def _linefit(ts,values,tol,fixed=None):
    ref=float(np.mean(ts))
    k,x=np.polyfit(ts-ref,values,1)
    if fixed is not None:
        k=0.; x=float(fixed)
    pred=x+k*(ts-ref)
    err=float(np.max(np.abs(pred-values)))
    if err>tol or not np.isfinite([k,x,err]).all() or np.any((pred<0)|(pred>1)):
        raise ValueError("Local branch exceeds composition fit tolerance or physical range.")
    if fixed is None and abs(k)<1e-10:
        raise ValueError("Near-zero composition slope: only explicitly stoichiometric branches may be constant.")
    return {"T_ref_K":ref,"x_ref":float(x),"dx_dT":float(k),"max_abs_x_error":err}


def _param(first,second):
    if first["T_ref_K"]!=second["T_ref_K"]: raise ValueError("Inconsistent reference temperatures.")
    k,l=first["dx_dT"],second["dx_dT"]
    if abs(k-l)<1e-12: raise ValueError("Parallel branches cannot use OpenPhase's shared anchor.")
    dr=(second["x_ref"]-first["x_ref"])/(k-l)
    x=first["x_ref"]+k*dr;t=first["T_ref_K"]+dr
    if not np.isfinite([x,t]).all(): raise ValueError("Nonfinite pair anchor.")
    return {"Cs":float(x),"Ts":float(t),"ML_i_j":float(1/k) if k else 0.,
            "ML_j_i":float(1/l) if l else 0.,"first":first,"second":second}


def _points(lo,hi,points,tol):
    if not isinstance(points,int) or not 5<=points<=21 or not 0<tol<=.01:
        raise ValueError("Use 5–21 samples and atomic-fraction error tolerance ≤0.01.")
    return np.linspace(lo,hi,points)


def grain_growth(raw,a,b,phase,x,temperature,pressure=101325.):
    """Check single-phase equilibrium; NormalGG is curvature-driven, not chemical."""
    phases=_setup(raw,a,b,[phase],pressure,temperature,temperature+1e-6)
    if not 0<x<1: raise ValueError("Interior bulk composition required.")
    r=calculate_binary(raw,a,b,phases,[temperature],[x],pressure)
    if len(r.vertices)!=1 or r.vertices.phase.iloc[0]!=phase:
        raise ValueError("Selected composition/temperature is not a unique single-phase equilibrium.")
    m=_meta(raw,a,b,"grain-growth",[phase],pressure,temperature,temperature,phases)
    m.update(bulk_x_B=float(x),temperature_K=float(temperature),
             limitations=["NormalGG has no temperature, composition diffusion or chemical free-energy module.",
                          "CALPHAD is an applicability gate only; use independently calibrated energy and mobility at this state."])
    return m,r.vertices


def eutectic(raw,a,b,liquid,alpha,beta,probes,t_min,t_max,invariant_bracket,
             pressure=101325.,points=7,tolerance=.002):
    """Fit three local pairs below a verified eutectic. L/solid ties are metastable."""
    names=[liquid,alpha,beta]; phases=_setup(raw,a,b,names,pressure,t_min,t_max)
    ts=_points(t_min,t_max,points,tolerance)
    x01,x12,x02=map(float,probes);tl,th=map(float,invariant_bracket)
    if not 0<x01<x12<x02<1 or not t_max<tl<th or th-t_min>50:
        raise ValueError("Provide ordered probes, invariant bracket above the simulation interval, total window ≤50 K.")
    def liq_gap(t):
        v01=_pair(raw,a,b,[liquid,alpha],[liquid,alpha],t,x01,pressure)
        v02=_pair(raw,a,b,[liquid,beta],[liquid,beta],t,x02,pressure)
        return v01[0]-v02[0]
    te=float(brentq(liq_gap,tl,th,xtol=1e-5))
    ea=_pair(raw,a,b,[liquid,alpha],[liquid,alpha],te,x01,pressure)
    eb=_pair(raw,a,b,[liquid,beta],[liquid,beta],te,x02,pressure)
    ab=_pair(raw,a,b,[alpha,beta],[alpha,beta],te,x12,pressure)
    xe=(ea[0]+eb[0])/2
    if not ea[1]<xe<eb[1] or max(abs(ea[1]-ab[0]),abs(eb[1]-ab[1]))>tolerance:
        raise ValueError("Three pairwise common tangents do not agree at the candidate invariant.")
    _pair(raw,a,b,phases,[alpha,beta],tl,xe,pressure)
    upper=calculate_binary(raw,a,b,phases,[th],[xe],pressure)
    if len(upper.vertices)!=1 or upper.vertices.phase.iloc[0]!=liquid:
        raise ValueError("Global equilibrium above the invariant bracket is not single liquid.")
    # Above the invariant both stable liquid/solid branches must be present.
    _pair(raw,a,b,phases,[liquid,alpha],th,x01,pressure)
    _pair(raw,a,b,phases,[liquid,beta],th,x02,pressure)
    pairs={}; records=[]
    for i,j,x in [(0,1,x01),(0,2,x02),(1,2,x12)]:
        n=[names[i],names[j]]
        scope=phases if i==1 else n
        vals=np.array([_pair(raw,a,b,scope,n,t,x,pressure) for t in ts])
        if not np.all(vals[:,0]>vals[:,1] if (i,j)==(0,1) else vals[:,0]<vals[:,1]):
            raise ValueError("Unexpected branch ordering under alpha-low/beta-high convention.")
        pars=_param(_linefit(ts,vals[:,0],tolerance),_linefit(ts,vals[:,1],tolerance))
        pairs[f"{i}_{j}"]=pars
        for t,v in zip(ts,vals):
            records.append({"pair":f"{i}_{j}","temperature_K":float(t),"x_B_first":v[0],"x_B_second":v[1],
                            "scope":"stable_all_phases" if i==1 else "restricted_metastable_pair"})
    m=_meta(raw,a,b,"eutectic",names,pressure,t_min,t_max,phases)
    m.update(pairs=pairs,invariant={"temperature_K":te,"x_B_liquid":xe,"x_B_alpha":ea[1],"x_B_beta":eb[1],"bracket_K":[tl,th]},
             bulk_x_B=float(xe),limitations=["Pair-only metastable liquid-solid ties below invariant; three linearised phase pairs, not full Gibbs functional.",
              "Isothermal local pilot with prescribed initial seed geometry; no general eutectic nucleation or morphology validation."])
    return m,pd.DataFrame(records)


def precipitation(raw,matrix,precipitate,x,t_min,t_max,pressure=101325.,points=7,tolerance=.002):
    """Ni-rich B2 -> Ni4Ti3 only. Stoichiometric precipitate branch ML=0."""
    a,b="Ti","Ni"; names=[matrix,precipitate]
    phases=_setup(raw,a,b,names,pressure,t_min,t_max)
    ts=_points(t_min,t_max,points,tolerance)
    if not .5<x<4/7: raise ValueError("Native NiTi driver requires Ni-rich matrix x_Ni between 0.5 and 4/7.")
    vals=np.array([_pair(raw,a,b,phases,names,t,x,pressure) for t in ts])
    if np.max(np.abs(vals[:,1]-4/7))>1e-6 or np.any(vals[:,0]>=x) or np.any(vals[:,0]<.46):
        raise ValueError("Need Ni4Ti3 fixed at 4/7 Ni and a supersaturated B2 solvus within the native concentration domain.")
    pair=_param(_linefit(ts,vals[:,0],tolerance),_linefit(ts,vals[:,1],tolerance,fixed=4/7))
    m=_meta(raw,a,b,"precipitation",names,pressure,t_min,t_max,phases)
    m.update(pairs={"0_1":pair},bulk_x_B=float(x),stoichiometric_x_B=4/7,
             limitations=["NiTi-specific elastic/variant and nucleation model, not arbitrary precipitate chemistry.",
              "Linear solvus and explicit entropy contrast; does not directly evaluate CALPHAD driving force at every voxel."])
    return m,pd.DataFrame({"temperature_K":ts,"x_Ni_matrix":vals[:,0],"x_Ni_precipitate":vals[:,1]})
