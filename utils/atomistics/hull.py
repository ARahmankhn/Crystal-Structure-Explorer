"""Independent, model-specific formation energy and binary lower convex hull."""
from fractions import Fraction
import numpy as np
import pandas as pd

HULL_TOL_EV = 1e-6


def formation_hull(records):
    """Records must come from a single calculator run and energy convention.

    Returns a table, the hull vertices, references and a completeness flag.
    Candidate stability is relative only to sampled structures.
    """
    frame=pd.DataFrame(records).copy()
    if frame.empty:
        raise ValueError("No calculation records.")
    frame["formation_eV_atom"]=np.nan
    frame["above_hull_eV_atom"]=np.nan
    frame["on_sampled_hull"]=False
    eligible=frame[(frame.status=="ok") & np.isfinite(frame.energy_eV_atom)].copy()
    refs={}
    for x,key in ((0,"A"),(1,"B")):
        pure=eligible[eligible.n_B==eligible.n_atoms] if x else eligible[eligible.n_B==0]
        if pure.empty:
            return frame, pd.DataFrame(columns=["x_B","formation_eV_atom","candidate"]), {}, False
        ref=pure.loc[pure.energy_eV_atom.idxmin()]
        refs[key]={"candidate":str(ref.candidate),"energy_eV_atom":float(ref.energy_eV_atom)}
    ea,eb=refs["A"]["energy_eV_atom"],refs["B"]["energy_eV_atom"]
    eligible["formation_eV_atom"]=eligible.energy_eV_atom-((1-eligible.x_B)*ea+eligible.x_B*eb)
    # Exactly group stoichiometries using rational fractions, not floating rounding.
    minima={}
    for idx,row in eligible.iterrows():
        x=Fraction(int(row.n_B),int(row.n_atoms))
        if x not in minima or row.formation_eV_atom<eligible.loc[minima[x],"formation_eV_atom"]:
            minima[x]=idx
    points=sorted((float(x),float(eligible.loc[idx,"formation_eV_atom"]),idx) for x,idx in minima.items())
    chain=[]
    for p in points:
        while len(chain)>=2:
            a,b=chain[-2:]
            cross=(b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
            if cross>1e-12:
                break
            chain.pop()
        chain.append(p)
    hx,hy=map(np.asarray,zip(*[(p[0],p[1]) for p in chain]))
    for idx,row in eligible.iterrows():
        delta=max(0.,float(row.formation_eV_atom-np.interp(row.x_B,hx,hy)))
        frame.loc[idx,["formation_eV_atom","above_hull_eV_atom","on_sampled_hull"]]=[
            row.formation_eV_atom,delta,delta<=HULL_TOL_EV]
    vertices=pd.DataFrame([{"x_B":x,"formation_eV_atom":y,"candidate":str(frame.loc[i,"candidate"])}
                            for x,y,i in chain])
    return frame,vertices,refs,len(eligible)==len(frame)
