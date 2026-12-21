"""Narrow, candidate-dependent equilibrium handoff for OpenPhase's binary linear model."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import numpy as np
import pandas as pd
from utils.equilibrium import calculate_binary, read_database, available_phases


def linearize(raw, a, b, liquid, solid, bulk_x_B, t_min, t_max,
              pressure_pa=101325., points=9, max_error=0.002):
    """Fit T = T_cross + m*(x_B-x_cross) via x_B(T) least squares.

    All compatible database phases participate in the global Gibbs minimisation.
    The same interior bulk composition must be in the selected two-phase field
    at every sampled temperature. No metastable ties or extrapolation allowed.
    """
    if liquid == solid or not isinstance(points, int) or not 5 <= points <= 31:
        raise ValueError("Choose distinct phases and 5–31 temperature points.")
    if not np.isfinite([bulk_x_B, t_min, t_max, pressure_pa, max_error]).all() or not (
        0 < bulk_x_B < 1 and 0 < t_min < t_max and pressure_pa > 0 and 0 < max_error <= .01
    ):
        raise ValueError("Use interior atomic fraction, positive increasing Kelvin range and pressure, and composition tolerance ≤0.01.")
    phases = available_phases(read_database(raw), a, b)
    if not {liquid, solid} <= set(phases):
        raise ValueError("Both named phases must be compatible with this binary.")
    temps = np.linspace(t_min, t_max, points)
    res = calculate_binary(raw, a, b, phases, temps, [bulk_x_B], pressure_pa)
    rows = []
    for t in temps:
        v = res.vertices[res.vertices.temperature_K == t]
        if len(v) != 2 or set(v.phase) != {liquid, solid}:
            raise ValueError(f"No unique stable {liquid} + {solid} tie-line at {t:.6g} K. Narrow the window or change bulk composition.")
        xs = [float(v.loc[v.phase == p, "x_B_phase"].iloc[0]) for p in (liquid, solid)]
        if not all(0 < x < 1 for x in xs) or abs(xs[0]-xs[1]) < 1e-5:
            raise ValueError("Endpoints must be distinct interior compositions.")
        rows.append([float(t), *xs])
    table = pd.DataFrame(rows, columns=["temperature_K", "x_B_liquid", "x_B_solid"])
    t_ref = (t_min+t_max)/2
    z = temps-t_ref
    fits = {}
    for name in ("liquid", "solid"):
        x = table[f"x_B_{name}"].to_numpy()
        k, b0 = np.polyfit(z, x, 1)
        pred = b0+k*z
        err = float(np.max(np.abs(pred-x)))
        if abs(k) < 1e-9 or err > max_error or np.any((pred<=0)|(pred>=1)):
            raise ValueError(f"{name} boundary cannot be represented by a nonzero local slope within the requested tolerance.")
        table[f"x_B_{name}_linear"] = pred
        fits[name] = {"x_at_T_ref": float(b0), "dx_dT_per_K": float(k),
                      "slope_K_per_atomic_fraction": float(1/k),
                      "max_abs_x_error": err}
    l,s = fits["liquid"],fits["solid"]
    gap = table.x_B_solid_linear-table.x_B_liquid_linear
    if (gap.min()<=0<=gap.max()) or np.min(np.abs(gap))<1e-5:
        raise ValueError("The fitted boundaries intersect within the selected coexistence window.")
    dk = l["dx_dT_per_K"]-s["dx_dT_per_K"]
    if abs(dk)<1e-12:
        raise ValueError("Near-parallel boundaries cannot be encoded by OpenPhase's shared intersection.")
    tc = t_ref+(s["x_at_T_ref"]-l["x_at_T_ref"])/dk
    xc = l["x_at_T_ref"]+l["dx_dT_per_K"]*(tc-t_ref)
    if not np.isfinite([tc,xc]).all():
        raise ValueError("Nonfinite shared line intersection.")
    meta = {"schema":"alloyphase-openphase-handoff-v1", "elements":[a,b],
            "composition_basis":"atomic fraction B", "phases":{"liquid":liquid,"solid":solid},
            "all_equilibrium_phases":phases, "pressure_Pa":float(pressure_pa),
            "bulk_x_B":float(bulk_x_B), "temperature_range_K":[float(t_min),float(t_max)],
            "T_ref_K":float(t_ref), "points":points, "max_allowed_x_error":float(max_error),
            "fits":fits, "intersection":{"x_B":float(xc),"temperature_K":float(tc)},
            "openphase":{"Cs_0_1":float(xc),"Ts_0_1":float(tc),
                         "ML_0_1":l["slope_K_per_atomic_fraction"],
                         "ML_1_0":s["slope_K_per_atomic_fraction"],
                         "RefElement":a.upper(), "Comp_0":b.upper(),"Comp_1":a.upper()},
            "database_sha256":sha256(raw).hexdigest(), "equilibrium_engine":"pycalphad "+version("pycalphad"),
            "limitations": ["Local linear approximation only; intersection is a mathematical line anchor, not a validated melting point.",
                "Equilibrium conditional on database and included candidate phases. No uncertainty propagation or kinetic coefficients.",
                "Do not extrapolate temperature or use for invariants, miscibility gaps or line compounds."]}
    return meta,table


def from_fit(fit, liquid, solid, bulk_x_B, t_min,t_max, **kw):
    from utils.assessment.fitting import tdb_text, phase_descriptor
    if not fit.temperature_range_K[0] <= t_min < t_max <= fit.temperature_range_K[1]:
        raise ValueError("Temperature window is outside the fitted Gibbs model domain.")
    if any((phase_descriptor(fit,p) or {}).get("type")!="solution" for p in (liquid,solid)):
        raise ValueError("Both selected phases must be fitted substitutional solutions.")
    meta,table = linearize(tdb_text(fit).encode(), *fit.elements,liquid,solid,bulk_x_B,t_min,t_max,
                           pressure_pa=fit.pressure_bar*1e5,**kw)
    meta["fit_source_sha256"] = fit.source_sha256
    meta["fit_reference_id"] = fit.reference_id
    return meta,table


def save_handoff(meta,table,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"handoff.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    table.to_csv(out/"tie_lines.csv",index=False)
    return out
