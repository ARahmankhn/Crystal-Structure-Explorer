"""Shared free-energy schema and reproducible model identifiers."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4
import numpy as np
import pandas as pd

KB = 8.617333262145e-5  # eV/K
KJMOL_PER_EV = 96.4853321233
COLUMNS = ["element_A", "element_B", "phase", "x_B", "temperature_K",
           "free_energy_eV_atom", "kind", "pressure_bar", "reference_id", "method"]

def run_directory(root):
    path = Path(root) / uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path

def reference_id(provenance):
    # Identity of energy model, NOT phase-specific simulation settings.
    return hashlib.sha256(json.dumps(provenance, sort_keys=True, default=str).encode()).hexdigest()

def temperatures(values, allow_zero=False):
    t = np.unique(np.asarray(values, dtype=float))
    if t.ndim != 1 or not len(t) or len(t) > 101 or not np.isfinite(t).all() or min(t) < 0 or (not allow_zero and min(t) <= 0):
        raise ValueError("Provide 1–101 finite, distinct temperatures in Kelvin (positive for classical sampling).")
    return t

def save_result(path, table, metadata):
    table.to_csv(path / "free_energy.csv", index=False)
    (path / "provenance.json").write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False))
    return table, metadata, path

def row(a,b,phase,x,t,f,kind,p,ref,method,**extra):
    return dict(zip(COLUMNS,[a,b,phase,float(x),float(t),float(f),kind,p,ref,method]),**extra)

def validate_binary(a,b,atoms):
    if a == b or not len(atoms) or not set(atoms.get_chemical_symbols()) <= {a,b}:
        raise ValueError("Provide a nonempty periodic structure from the selected binary system.")
    if not atoms.pbc.all() or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all() or atoms.cell.volume <= 0:
        raise ValueError("A finite three-dimensional periodic cell is required.")
