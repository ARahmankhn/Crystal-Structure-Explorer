"""Reference-safe, scoped Arrhenius diffusion and interface mobility database."""
import hashlib
import io
import numpy as np
import pandas as pd

R=8.31446261815324
COLS=["element_A","element_B","kind","phase_a","phase_b","x_min","x_max","T_min_K","T_max_K",
      "prefactor_SI","Q_J_mol","sigma_ln_prefactor","sigma_Q_J_mol","rho","source"]
NUM=COLS[5:14]


class KineticDatabase:
    """Chemical diffusivity (m²/s) or interface mobility (m⁴/J/s), not tracer diffusivity."""
    def __init__(self,table):
        missing=set(COLS)-set(table.columns)
        if missing:raise ValueError(f"Missing kinetic columns: {sorted(missing)}")
        d=table[COLS].copy().fillna({"phase_b":""})
        if not 1<=len(d)<=1000:raise ValueError("Provide 1–1000 kinetic assessments.")
        for c in NUM:d[c]=pd.to_numeric(d[c],errors="raise").astype(float)
        if not np.isfinite(d[NUM].to_numpy()).all():raise ValueError("Nonfinite kinetic parameters.")
        from ase.data import atomic_numbers
        for i,r in d.iterrows():
            if r.element_A==r.element_B or r.element_A not in atomic_numbers or r.element_B not in atomic_numbers:
                raise ValueError("Distinct valid elements required.")
            if r.kind not in ("chemical_diffusion","interface_mobility") or not isinstance(r.phase_a,str) or not r.phase_a.strip():
                raise ValueError("Unknown kinetic property or phase.")
            if r.kind=="chemical_diffusion" and r.phase_b!="":raise ValueError("Chemical diffusion is phase-specific.")
            if r.kind=="interface_mobility":
                if not isinstance(r.phase_b,str) or not r.phase_b :raise ValueError("Mobility requires an interface phase pair.")
                d.loc[i,["phase_a","phase_b"]]=sorted([r.phase_a,r.phase_b])
            if not (0<=r.x_min<r.x_max<=1 and 0<r.T_min_K<r.T_max_K and r.prefactor_SI>0 and r.Q_J_mol>=0
                    and r.sigma_ln_prefactor>=0 and r.sigma_Q_J_mol>=0 and -1<=r.rho<=1):
                raise ValueError("Invalid Arrhenius validity range, value or uncertainty.")
            if not isinstance(r.source,str) or not r.source.strip():raise ValueError("Every property requires a source/provenance.")
        d=d.reset_index(drop=True)
        for _,g in d.groupby(["element_A","element_B","kind","phase_a","phase_b"]):
            records=list(g.itertuples())
            for i,a in enumerate(records):
                for b in records[i+1:]:
                    if max(a.x_min,b.x_min)<=min(a.x_max,b.x_max) and max(a.T_min_K,b.T_min_K)<=min(a.T_max_K,b.T_max_K):
                        raise ValueError("Overlapping kinetic assessment domains, including boundaries.")
        self.table=d
        self.sha256=hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()

    @classmethod
    def read(cls,raw): return cls(pd.read_csv(io.BytesIO(raw),keep_default_na=False))

    def evaluate(self,kind,elements,phase_a,temp,x,phase_b=""):
        if kind=="interface_mobility":phase_a,phase_b=sorted([phase_a,phase_b])
        t,xx=np.broadcast_arrays(np.asarray(temp,float),np.asarray(x,float))
        if not np.isfinite(t).all() or not np.isfinite(xx).all():raise ValueError("Nonfinite queried state.")
        a,b=elements;d=self.table
        rows=d[(d.element_A==a)&(d.element_B==b)&(d.kind==kind)&(d.phase_a==phase_a)&(d.phase_b==phase_b)]
        vals=np.full(t.shape,np.nan)
        for r in rows.itertuples():
            mask=(t>=r.T_min_K)&(t<=r.T_max_K)&(xx>=r.x_min)&(xx<=r.x_max)
            vals[mask]=np.exp(np.log(r.prefactor_SI)-r.Q_J_mol/(R*t[mask]))
        if not np.isfinite(vals).all() or np.any(vals<=0):
            raise ValueError(f"No valid {kind} assessed for {a}-{b} {phase_a}/{phase_b} at all requested states (no extrapolation).")
        return float(vals) if vals.ndim==0 else vals

    def draw(self,rng):
        """Correlated parameter uncertainty within one assessment; independent rows."""
        d=self.table.copy()
        for i,r in d.iterrows():
            sig=np.array([r.sigma_ln_prefactor,r.sigma_Q_J_mol])
            cov=np.outer(sig,sig)*np.array([[1,r.rho],[r.rho,1]])
            # Physical Q>=0, rejected draws recorded by caller; avoid overflow.
            u,v=rng.multivariate_normal([np.log(r.prefactor_SI),r.Q_J_mol],cov)
            if not np.isfinite([u,v]).all() or v<0 or abs(u)>650:raise ValueError("Nonphysical kinetic uncertainty draw.")
            d.at[i,"prefactor_SI"]=np.exp(u);d.at[i,"Q_J_mol"]=v
        return KineticDatabase(d)
