"""Deterministic original numerical fixtures; experimental observations kept separately."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import xlogy
from utils.thermodynamics.common import KB,row

ROOT=Path(__file__).resolve().parents[2]

def synthetic_gibbs(pressure_bar=1.01325):
    rng=np.random.default_rng(42); rec=[]
    for phase in ["FCC_A1","LIQUID"]:
        for t in [1000,1200,1400,1600,1800,2000]:
            for x in np.linspace(0,1,9):
                g=-4.1*(1-x)-5.73*x+KB*t*(xlogy(x,x)+xlogy(1-x,1-x))+x*(1-x)*(.02 if phase=="FCC_A1" else .04)
                if phase=="LIQUID": g+=(1-x)*.135*(1-t/1350)+x*.182*(1-t/1740)
                g+=rng.normal(0,.0002)
                rec.append(row("Cu","Ni",phase,x,t,g,"gibbs",pressure_bar,f"synthetic-v04-{pressure_bar:g}bar","synthetic_demo",
                    sigma_eV_atom=.0003,role="holdout" if x==.375 and t==1600 else "train"))
    return pd.DataFrame(rec)

def real_observations(pressure_bar=1.01325):
    f="cuni_nist_melting.csv" if pressure_bar==1.01325 else "cuni_spot_technique.csv"
    return pd.read_csv(ROOT/"data"/"experimental"/f)
