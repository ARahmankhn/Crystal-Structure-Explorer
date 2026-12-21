"""Binary equilibrium from an explicit TDB, using pycalphad Gibbs minimisation.

All compositions are atomic fractions, temperature K, pressure Pa.
No empirical or DFT data are invented by the solver.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import numpy as np
import pandas as pd
from pycalphad import Database, equilibrium, variables as v
from pymatgen.core import Element

MAX_TDB_BYTES = 5_000_000
MAX_GRID_POINTS = 12_000
PHASE_TOL = 1e-7
BALANCE_TOL = 2e-5


def read_database(raw: bytes):
    if not raw or len(raw) > MAX_TDB_BYTES:
        raise ValueError("TDB must be non-empty and at most 5 MB.")
    return Database(StringIO(raw.decode("utf-8-sig")))


def database_elements(db):
    elements = []
    for item in db.elements:
        try:
            elements.append(Element(str(item).capitalize()).symbol)
        except ValueError:
            continue
    return sorted(set(elements))


def active_components(db, a, b):
    if a == b or a not in database_elements(db) or b not in database_elements(db):
        raise ValueError("Select two distinct chemical elements available in this TDB.")
    return [a.upper(), b.upper()] + (["VA"] if "VA" in db.elements else [])


def available_phases(db, a, b):
    from pycalphad.core.utils import filter_phases
    return sorted(filter_phases(db, active_components(db, a, b), list(db.phases)))


@dataclass
class BinaryResult:
    conditions: pd.DataFrame
    vertices: pd.DataFrame
    provenance: dict


def calculate_binary(raw, a, b, phases, temperatures, compositions, pressure=101325.0):
    """Evaluate a T-x mesh. Keep distinct same-phase vertices for miscibility gaps."""
    temperatures = np.asarray(temperatures, dtype=float)
    compositions = np.asarray(compositions, dtype=float)
    if temperatures.ndim != 1 or compositions.ndim != 1 or not len(temperatures) or not len(compositions):
        raise ValueError("Use non-empty one-dimensional temperature and composition arrays.")
    if len(temperatures)*len(compositions) > MAX_GRID_POINTS:
        raise ValueError(f"Maximum {MAX_GRID_POINTS} equilibrium mesh points.")
    if not np.isfinite(temperatures).all() or np.any(temperatures <= 0) or not np.isfinite(compositions).all() or np.any((compositions < 0)|(compositions > 1)):
        raise ValueError("Temperature must be positive K and atomic fraction within [0,1].")
    if np.any(np.diff(temperatures) <= 0) or np.any(np.diff(compositions) <= 0):
        raise ValueError("Grid coordinates must be strictly increasing.")
    if not np.isfinite(pressure) or pressure <= 0:
        raise ValueError("Pressure must be positive Pa.")
    db = read_database(raw)
    comps = active_components(db, a, b)
    eligible = available_phases(db, a, b)
    phases = list(dict.fromkeys(phases))
    if not phases or not set(phases) <= set(eligible):
        raise ValueError("Select compatible phases from the database.")
    from importlib.metadata import version
    # Use near-pure states to avoid singular chemical potentials at exact endpoints.
    x_solver = np.clip(compositions, 1e-9, 1-1e-9)
    eq = equilibrium(db, comps, phases, {
        v.N: 1, v.P: pressure, v.T: temperatures, v.X(b.upper()): x_solver
    })
    xdim = f"X_{b.upper()}"
    eq = eq.isel(N=0, P=0, drop=True)
    phase_array = eq.Phase.transpose("T", xdim, "vertex").values
    fraction_array = eq.NP.transpose("T", xdim, "vertex").values
    composition_array = eq.X.sel(component=b.upper()).transpose("T", xdim, "vertex").values
    gibbs = eq.GM.transpose("T", xdim).values
    rows, vertices = [], []
    for i, temp in enumerate(temperatures):
        for j, x in enumerate(compositions):
            parts = [(str(p), float(f), float(c)) for p, f, c in zip(
                phase_array[i,j], fraction_array[i,j], composition_array[i,j])
                if p and np.isfinite(f) and f > PHASE_TOL and np.isfinite(c)]
            total = sum(p[1] for p in parts)
            residual = abs(sum(f*c for _,f,c in parts)-x)
            valid = bool(parts and np.isfinite(gibbs[i,j]) and abs(total-1) <= BALANCE_TOL and residual <= BALANCE_TOL
                         and all(0 <= f <= 1+BALANCE_TOL and -BALANCE_TOL <= c <= 1+BALANCE_TOL for _, f, c in parts))
            region = " + ".join(sorted(p for p, _, _ in parts)) if valid else "Unresolved"
            record = dict(temperature_K=float(temp), x_B=float(x), region=region,
                          valid=valid, gibbs_J_mol=float(gibbs[i,j]),
                          fraction_sum=total, composition_residual=residual)
            rows.append(record)
            if valid:
                for n, (phase, fraction, x_phase) in enumerate(sorted(parts)):
                    vertices.append(dict(temperature_K=float(temp), x_B=float(x),
                        vertex=n+1, phase=phase, phase_fraction=fraction, x_B_phase=x_phase))
    return BinaryResult(pd.DataFrame(rows), pd.DataFrame(vertices, columns=[
        "temperature_K","x_B","vertex","phase","phase_fraction","x_B_phase"]), {
        "engine": f"pycalphad {version('pycalphad')}", "database_sha256": sha256(raw).hexdigest(),
        "elements": [a,b], "pressure_Pa": pressure, "phases": phases,
        "excluded_compatible_phases": sorted(set(eligible)-set(phases)),
        "temperature_K": temperatures.tolist(), "atomic_fraction_B": compositions.tolist(),
        "pure_endpoint_approximation": 1e-9, "mass_balance_tolerance": BALANCE_TOL,
        "phase_fraction_cutoff": PHASE_TOL,
    })


def map_boundaries(raw, result):
    """Map coexistence boundaries independently with pycalphad's binary mapper.

    Returns a matplotlib figure; a successful empty plot is not evidence of
    an absent phase boundary (mapping may miss narrow regions or invariants).
    """
    from pycalphad import binplot
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter
    meta = result.provenance
    if sha256(raw).hexdigest() != meta["database_sha256"]:
        raise ValueError("Database does not match the original equilibrium calculation.")
    a,b = meta["elements"]
    db = read_database(raw)
    t = meta["temperature_K"]
    x = meta["atomic_fraction_B"]
    if len(t)<2 or len(x)<2:
        raise ValueError("Boundary mapping needs a temperature and composition range.")
    fig = Figure(figsize=(9,6), layout="constrained")
    ax = fig.subplots()
    binplot(db, active_components(db,a,b), meta["phases"],
            {v.N:1, v.P:meta["pressure_Pa"],
             v.T:(t[0], t[-1]+(t[-1]-t[-2])*0.000001, t[1]-t[0]),
             v.X(b.upper()):(0,1, x[1]-x[0])}, plot_kwargs={"ax":ax})
    ax.set(xlim=(0,1), ylim=(t[0],t[-1]), xlabel=f"{b} (at.%) — 0 = {a}, 100 = {b}",
           ylabel="Temperature (K)", title=f"{a}–{b}: mapped coexistence boundaries")
    if meta.get("model_status"):
        ax.set_title(f"{a}–{b}: mapped coexistence boundaries\n{meta['model_status']} · {meta['pressure_Pa']:g} Pa", fontsize=12)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val,_: f"{100*val:g}"))
    return fig
