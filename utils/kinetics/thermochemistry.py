"""Metastable Gibbs curves from explicit pycalphad Model evaluations."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import numpy as np
from scipy.interpolate import CubicSpline
from pycalphad import Model,calculate
from utils.equilibrium import read_database,active_components,available_phases,calculate_binary


@dataclass
class GibbsTable:
    elements: tuple
    phases: tuple
    temperature_K: float
    pressure_Pa: float
    x: np.ndarray
    g: np.ndarray
    mu: np.ndarray
    curvature: np.ndarray
    provenance: dict

    def matrix_curvature(self,phase,x):
        i=self.phases.index(phase)
        if not self.x[0]<=x<=self.x[-1]:raise ValueError("Composition outside local Gibbs table.")
        return float(CubicSpline(self.x,self.g[i])(x,2))


def gibbs_table(raw,a,b,T,pressure=101325.,phases=None,points=501,x_min=.0001,x_max=.9999):
    """Exact site-fraction evaluation for binary single substitutional sublattice.
    Spatial solver requires strictly convex homogeneous branches; no fabricated
    continuation of ordered phases, miscibility gaps or line compounds.
    """
    if not 101<=points<=2001 or not 0<x_min<x_max<1 or not np.isfinite([T,pressure]).all() or min(T,pressure)<=0:
        raise ValueError("Invalid local Gibbs grid or state.")
    db=read_database(raw);all_phases=available_phases(db,a,b);comps=active_components(db,a,b)
    phases=list(all_phases if phases is None else phases)
    if not 1<=len(phases)<=8 or len(set(phases))!=len(phases) or not set(phases)<=set(all_phases):
        raise ValueError("Choose 1–8 unique compatible phases.")
    x=np.linspace(x_min,x_max,points)
    g=[];mu=[];curv=[]
    for phase in phases:
        model=Model(db,comps,phase);ys=model.site_fractions
        if len(ys)!=2 or any(y.sublattice_index!=0 for y in ys) or {str(y.species) for y in ys}!={a.upper(),b.upper()} or len(db.phases[phase].constituents)!=1:
            raise ValueError(f"{phase}: require a single binary substitutional solution; ordered/stoichiometric/vacancy sublattices need a different solver.")
        pts=np.column_stack([x if str(y.species)==b.upper() else 1-x for y in ys])
        res=calculate(db,comps,phase,P=pressure,T=T,points=pts,output="GM")
        vals=np.asarray(res.GM).reshape(-1);xx=np.asarray(res.X.sel(component=b.upper())).reshape(-1)
        if len(vals)!=len(x) or not np.allclose(xx,x,atol=1e-8) or not np.isfinite(vals).all():
            raise ValueError("Gibbs sampling failed composition or finite-value check.")
        spl=CubicSpline(x,vals);mm=spl(x,1);cc=spl(x,2)
        # The explicit spatial common-potential inversion requires each branch convex.
        if np.any(cc<=0) or np.any(np.diff(mm)<=0):
            raise ValueError(f"{phase}: nonconvex local Gibbs branch; miscibility/spinodal split not supported.")
        g.append(vals);mu.append(mm);curv.append(cc)
    return GibbsTable((a,b),tuple(phases),float(T),float(pressure),x,np.asarray(g),np.asarray(mu),np.asarray(curv),
                      {"database_sha256":sha256(raw).hexdigest(),"engine":"pycalphad "+version("pycalphad"),
                       "candidate_phases":phases,"excluded_compatible_phases":sorted(set(all_phases)-set(phases)),
                       "composition_range":[x_min,x_max],"grid_points":points,"temperature_K":T,"pressure_Pa":pressure,
                       "basis":"J/mol atoms; common constant molar volume used in spatial model"})


def stable_pair(raw,a,b,matrix,precipitate,T,x,pressure=101325.):
    """All-phase tie-line at supplied supersaturated bulk, including line compounds."""
    phases=available_phases(read_database(raw),a,b)
    if matrix==precipitate or not {matrix,precipitate}<=set(phases):raise ValueError("Choose distinct compatible phases.")
    res=calculate_binary(raw,a,b,phases,[T],[x],pressure)
    v=res.vertices
    if len(v)!=2 or set(v.phase)!={matrix,precipitate}:raise ValueError("Expected a unique stable matrix + precipitate tie-line.")
    xm=float(v.loc[v.phase==matrix,"x_B_phase"].iloc[0]);xp=float(v.loc[v.phase==precipitate,"x_B_phase"].iloc[0])
    if abs(xp-xm)<1e-4 or not min(xm,xp)<x<max(xm,xp):raise ValueError("Degenerate/stable tie-line without supersaturation.")
    table=gibbs_table(raw,a,b,T,pressure,[matrix],points=1001,x_min=max(1e-7,xm-min(.03,xm*.9)),x_max=min(.999999,max(x,xm)+.03))
    gpp=table.matrix_curvature(matrix,xm)
    return {"elements":[a,b],"matrix":matrix,"precipitate":precipitate,"T_K":T,"pressure_Pa":pressure,"bulk_x_B":x,
            "matrix_x_eq":xm,"precipitate_x_eq":xp,"matrix_gpp_J_mol":gpp,
            "included_phases":phases,"database_sha256":sha256(raw).hexdigest(),
            "qualification":"CALPHAD equilibrium endpoints and local matrix curvature; fixed precipitate composition approximation."}
