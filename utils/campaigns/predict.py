"""Bridge complete Gibbs calculations to the existing v0.4 assessment solver."""
import numpy as np
from pathlib import Path
import json
from utils.assessment.fitting import fit_gibbs,save_fit,tdb_text
from utils.equilibrium import calculate_binary

def predict(data,output,order=1,temperature_count=31,composition_count=51):
    if not 2<=temperature_count<=101 or not 2<=composition_count<=101: raise ValueError("Use 2–101 points per axis.")
    fit=fit_gibbs(data,order)
    if fit.pressure_bar<=0: raise ValueError("Positive isobar required for pycalphad equilibrium.")
    result=calculate_binary(tdb_text(fit).encode(),*fit.elements,[p["name"] for p in fit.phases],
                            np.linspace(*fit.temperature_range_K,temperature_count),np.linspace(0,1,composition_count),fit.pressure_bar*1e5)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    save_fit(fit,output)
    result.conditions.to_csv(output/"equilibrium.csv",index=False)
    result.vertices.to_csv(output/"vertices.csv",index=False)
    (output/"equilibrium_provenance.json").write_text(json.dumps(result.provenance,indent=2))
    return result,fit,output
