"""Shared UI/CLI orchestration; no simulation is executed at import."""
import numpy as np
import pandas as pd
from utils.kinetics.database import KineticDatabase
from utils.kinetics.field import solve
from utils.kinetics.thermochemistry import gibbs_table,stable_pair
from utils.kinetics.precipitation import population,coarsening_uq
from utils.kinetics.transform import fit_jmak,ttt_cct,validate_jmak
from utils.kinetics.mobility import fit_mobility,mobility_assessment
from utils.kinetics.validation import validate_rate
from utils.kinetics.openphase_bridge import native_material


def fitted_tdb(fit,config,observations=None):
    from utils.assessment.fitting import tdb_text
    temps=[config["temperature_K"]] if "temperature_K" in config else observations.T_K.to_numpy()
    if tuple(config["elements"])!=tuple(fit.elements) or not np.isclose(config.get("pressure_Pa",101325.),fit.pressure_bar*1e5,atol=1e-3,rtol=1e-8) or min(temps)<fit.temperature_range_K[0] or max(temps)>fit.temperature_range_K[1]:
        raise ValueError("State must match fitted element order, pressure and temperature domain.")
    return tdb_text(fit).encode()


def run(task,config,raw=None,kinetic=None,observations=None):
    """Return metadata and named tables with explicit units."""
    if task=="validation":
        m,d=validate_rate(observations,**config);return m,{"validation":d,"observations":observations}
    if task=="mobility":
        r,runs,est,s=fit_mobility(observations,config["metadata"],**config.get("fit",{}))
        tables={"runs":runs,"mobility":est}
        if "assessment" in config:tables["mobility_database"]=mobility_assessment(r,est,s,**config["assessment"])
        return r,tables
    if task=="native-material":
        m,p=native_material(config["mode"],config["handoff"],kinetic,config["temperature_K"],config["bulk_x_B"],config["phase_x_B"],config["other"])
        return {"material":m,"provenance":p},{}
    c=config; a,b=c["elements"];P=c.get("pressure_Pa",101325.)
    if task=="field":
        table=gibbs_table(raw,a,b,c["temperature_K"],P,c["phases"],**c.get("gibbs_grid",{}))
        m,h,s=solve(table,kinetic,c["bulk_x_B"],c["seed_fractions"],**c.get("solver",{}))
        g=pd.DataFrame({"x_B":table.x,**{p:table.g[i] for i,p in enumerate(table.phases)}})
        return m,{"history":h,"snapshots":s,"gibbs_J_mol":g}
    if task=="precipitation":
        h=stable_pair(raw,a,b,c["matrix"],c["precipitate"],c["temperature_K"],c["bulk_x_B"],P)
        m,d,bins=population(h,kinetic,c["radii_m"],c["densities_m3"],c["times_s"],gamma_J_m2=c["gamma_J_m2"],
                           molar_volume_m3_mol=c["molar_volume_m3_mol"],**c.get("population",{}))
        m["coarsening_UQ"]=coarsening_uq(h,kinetic,c["gamma_J_m2"],c["molar_volume_m3_mol"],**c.get("uq",{}))
        return m,{"history":d,"population":bins}
    if task=="ttt-cct":
        model=fit_jmak(observations)
        m,t,cct,curves=ttt_cct(model,raw,a,b,c["parent"],c["product"],c["bulk_x_B"],pressure=P,
            **{k:c[k] for k in ("thresholds","rates","points","draws","seed") if k in c})
        tables={"ttt":t,"cct":cct,"cooling_curves":curves}
        if (observations.role=="validation").any():
            m["validation"],tables["validation"]=validate_jmak(model,observations)
        return m,tables
    raise ValueError("Unknown kinetics workflow.")
