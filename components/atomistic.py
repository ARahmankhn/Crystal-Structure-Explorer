"""Model-specific atomistic formation energy and convex-hull workspace."""
from pathlib import Path
from importlib.util import find_spec
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils.atomistics.structures import METALS, generate_candidates, from_cif
from utils.atomistics.calculators import (ModelSpec, MACE_MODELS, CHGNET_MODELS,
    QE_FUNCTIONALS, qe_environment)
from utils.atomistics.runner import RelaxSpec, run_batch, archive

ROOT=Path(__file__).resolve().parents[1]


def hull_figure(result):
    a,b=result.provenance["elements"]
    table=result.table[result.table.status=="ok"].copy()
    table=table[np.isfinite(table.formation_eV_atom)]
    fig=go.Figure()
    if not result.hull.empty:
        fig.add_trace(go.Scatter(x=result.hull.x_B*100,y=result.hull.formation_eV_atom*1000,
                         mode="lines",line={"color":"#183d51","width":2},
                         name="Sampled lower envelope",hoverinfo="skip"))
    for stable,color,label in [(True,"#16835f","On sampled hull"),(False,"#d88636","Above sampled hull")]:
        values=table[table.on_sampled_hull==stable]
        if values.empty:
            continue
        fig.add_trace(go.Scatter(x=values.x_B*100,y=values.formation_eV_atom*1000,
            mode="markers", marker={"color":color,"size":11,"line":{"color":"white","width":1}},
            name=label, customdata=[[n,float(e)*1000] for n,e in zip(values.candidate,values.above_hull_eV_atom)],
            hovertemplate="%{customdata[0]}<br>%{x:.2f} at.% "+b+
            "<br>Formation energy %{y:.3f} meV/atom<br>Above hull %{customdata[1]:.3f} meV/atom<extra></extra>"))
    fig.add_hline(y=0,line_dash="dot",line_color="#8e9299")
    fig.update_layout(height=490,margin={"l":45,"r":15,"t":25,"b":50},
        xaxis={"title":f"{b} (at.%) · 0 = {a}, 100 = {b}","range":[-2,102]},
        yaxis_title="Formation energy (meV/atom)",legend={"orientation":"h","y":-0.15})
    return fig


def show_comparison(results):
    if len(results)<2:
        return
    st.subheader("Compare independent model predictions")
    current=results[-1]
    if "initial_structure_sha256" not in current.table or not current.table.initial_structure_sha256.notna().all():
        return
    base=current.table[["candidate","initial_structure_sha256"]].sort_values("candidate").reset_index(drop=True)
    matched=[]
    for r in results:
        if (r.provenance["elements"]!=current.provenance["elements"] or
            r.provenance["relaxation"]!=current.provenance["relaxation"] or
            "initial_structure_sha256" not in r.table or not r.provenance["all_candidates_eligible"] or
            not r.table[["candidate","initial_structure_sha256"]].sort_values("candidate").reset_index(drop=True).equals(base)):
            continue
        if not r.hull.empty:
            matched.append(r)
    if len(matched)<2:
        st.caption("Run a second model with identical candidate geometries and relaxation protocol; complete batches are required.")
        return
    fig=go.Figure()
    comparison=[]
    for r in matched:
        meta=r.provenance
        label=f"{meta['model']['engine']} · {meta['model']['model']} · {meta['run_id'][:6]}"
        fig.add_trace(go.Scatter(x=r.hull.x_B*100,y=r.hull.formation_eV_atom*1000,
            mode="lines+markers",name=label,text=r.hull.candidate,hovertemplate="%{text}<br>%{x:.1f} at.%<br>%{y:.3f} meV/atom<extra></extra>"))
        comparison.append(r.table[["candidate","x_B","formation_eV_atom","above_hull_eV_atom"]].assign(model=label))
    fig.update_layout(height=430,xaxis_title=f"{current.provenance['elements'][1]} (at.%)",
        yaxis_title="Model-specific formation energy (meV/atom)",legend_orientation="h")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Each curve uses its own pure-element energy references and independently relaxed structures. Raw total energies are not mixed; disagreement alone is not calibrated uncertainty.")
    st.download_button("Download matched model comparison CSV",pd.concat(comparison).to_csv(index=False),
                       "model_comparison.csv","text/csv")


def render_atomistic():
    st.title("Atomistic phase stability")
    st.caption("ASE · MACE · CHGNet · Quantum ESPRESSO")
    st.info("This workspace calculates energies and a sampled 0 K convex hull. It does not calculate liquid free energies, vibrational entropy or a finite-temperature phase diagram.")
    col1,col2=st.columns(2)
    a=col1.selectbox("Element A",METALS,index=METALS.index("Cu"),key="atom_a")
    choices=[e for e in METALS if e!=a]
    b=col2.selectbox("Element B",choices,index=choices.index("Ni") if "Ni" in choices else 0,key=f"atom_b_{a}")
    engine=st.selectbox("Calculation engine",["MACE","CHGNet","DFT (Quantum ESPRESSO)"])
    is_qe=engine.startswith("DFT")
    options=MACE_MODELS if engine=="MACE" else CHGNET_MODELS if engine=="CHGNet" else QE_FUNCTIONALS
    model=st.selectbox("Checkpoint / exchange-correlation functional",options)
    if not is_qe:
        package="mace" if engine=="MACE" else "chgnet"
        st.caption("Pretrained checkpoints are loaded from the official model distribution or its local cache. Only run trusted checkpoints.")
        if find_spec(package) is None:
            st.warning(f"Optional package missing. Install requirements-{'mace' if engine=='MACE' else 'chgnet'}.txt in this environment.")
        device=st.radio("Compute device",["cpu","cuda"],horizontal=True)
        settings=ModelSpec(engine,model,device=device)
    else:
        st.warning("QE must be installed on the calculation machine and configured with compatible, licensed UPF pseudopotentials. Run locally, not on a public server. Large supercells may require HPC.")
        wfc_default,rho_default=80.,640.
        try:
            _,_,files,hashes=qe_environment(a,b)
            st.success("Quantum ESPRESSO executable and both configured UPFs found.")
            st.write({e:{"file":files[e],**hashes[e]["upf_header"]} for e in files})
            def cutoff(key):
                values=[]
                for item in hashes.values():
                    try:
                        v=float(item["upf_header"].get(key,0))
                        if np.isfinite(v) and v>0: values.append(v)
                    except (ValueError,TypeError):
                        continue
                return max(values,default=0.)
            wfc_default=min(300.,max(80.,math.ceil(cutoff("wfc_cutoff")/5)*5.))
            rho_default=min(3600.,max(640.,4*wfc_default,math.ceil(cutoff("rho_cutoff")/20)*20.))
        except Exception as exc:
            st.warning(str(exc))
        c1,c2,c3=st.columns(3)
        ecut=c1.number_input("Wavefunction cutoff (Ry)",min_value=10.,max_value=300.,value=wfc_default,step=5.)
        rho=c2.number_input("Charge-density cutoff (Ry)",min_value=10.,max_value=3600.,value=rho_default,step=20.)
        spacing=c3.number_input("k-point spacing (Å⁻¹, ASE convention)",min_value=.02,max_value=1.,value=.08,step=.01)
        st.caption("Cutoffs and k-point density are starting settings only. Check UPF recommendations and perform numerical convergence studies.")
        c1,c2=st.columns(2)
        smearing=c1.number_input("Cold smearing (Ry)",min_value=.001,max_value=.1,value=.02,step=.001,format="%.3f")
        threshold=c2.selectbox("SCF energy convergence (Ry)",[1e-6,1e-7,1e-8,1e-9],index=2,format_func=lambda v:f"{v:.0e}")
        mixing=st.number_input("SCF mixing beta",min_value=.05,max_value=1.,value=.3,step=.05)
        spin=st.checkbox("Spin-polarised collinear DFT",value=a in ("Fe","Co","Ni","Cr","Mn") or b in ("Fe","Co","Ni","Cr","Mn"))
        mma=mmb=0.
        if spin:
            c1,c2=st.columns(2)
            mma=c1.number_input(f"Initial {a} spin polarisation (fraction)",min_value=-1.,max_value=1.,value=.3 if a in ("Fe","Co","Ni","Cr","Mn") else 0.,step=.05)
            mmb=c2.number_input(f"Initial {b} spin polarisation (fraction)",min_value=-1.,max_value=1.,value=.3 if b in ("Fe","Co","Ni","Cr","Mn") else 0.,step=.05)
        agreed=st.checkbox("I verified that both pseudopotentials match the selected functional and that the numerical settings are suitable for comparative calculations.")
        settings=ModelSpec(engine,model,ecutwfc_Ry=ecut,ecutrho_Ry=rho,kspacing=spacing,
                           degauss_Ry=smearing,conv_thr_Ry=threshold,spin=spin,spin_A=mma,spin_B=mmb,pseudopotentials_acknowledged=agreed,mixing_beta=mixing)
    st.subheader("Candidate structures")
    st.caption("Pure endmembers for each selected prototype are generated automatically. Initial cells use approximate lattice spacings; random substitutions are not special quasirandom structures.")
    prototypes=st.multiselect("Disordered solid-solution prototypes",["FCC","BCC","HCP"],default=["FCC","BCC","HCP"])
    selected=st.multiselect("Target compositions (B at.%)",[12.5,25.,37.5,50.,62.5,75.,87.5],default=[25.,50.,75.])
    c1,c2=st.columns(2)
    repeat=c1.selectbox("Supercell repeat per direction",[2,3],format_func=lambda x:f"{x} × {x} × {x}")
    seeds=c2.selectbox("Random configurations per composition",[1,2,3])
    ordered=st.checkbox("Include B2, L1₂ (A₃B and AB₃), and L1₀ ordered prototypes",value=True)
    uploads=st.file_uploader("Add custom ordered CIF candidates (optional)",type="cif",accept_multiple_files=True)
    try:
        candidates=generate_candidates(a,b,prototypes,[x/100 for x in selected],repeat,seeds,ordered)
        for i,f in enumerate(uploads):
            candidates.append(from_cif(f.getvalue(),f"custom-{i+1}-{f.name}",a,b))
        if len(candidates)>100:
            raise ValueError("Limit a single local batch to 100 candidates.")
    except Exception as exc:
        st.warning(str(exc));return
    chosen=st.multiselect("Candidates to calculate",[c.name for c in candidates],
                           default=[c.name for c in candidates],
                           help="Keep at least one pure reference for each element if you want a convex hull.")
    candidates=[c for c in candidates if c.name in chosen]
    if not candidates:
        st.warning("Select at least one candidate.")
        return
    if not {0.,1.}<=set(float(c.fraction(b)) for c in candidates):
        st.warning("Both elemental references are needed for formation energies and a hull.")
    with st.expander(f"Inspect {len(candidates)} selected candidates"):
        st.dataframe(pd.DataFrame([{"Candidate":c.name,"Prototype":c.prototype,"Atoms":len(c.atoms),
                                    f"{b} (at.%)":float(c.fraction(b))*100}
                                   for c in candidates]),hide_index=True,use_container_width=True)
    st.subheader("Relaxation protocol")
    mode=st.radio("Geometry treatment",["cell+positions","positions","single-point"],
                  format_func=lambda x:{"cell+positions":"Cell and atomic positions (nominal 0 pressure)",
                    "positions":"Positions only (fixed lattice)","single-point":"Single-point energies (unrelaxed)"}[x])
    c1,c2,c3=st.columns(3)
    fmax=c1.number_input("Force tolerance (eV/Å)",min_value=.005,max_value=.5,value=.05,step=.005,format="%.3f")
    stress=c2.number_input("Stress tolerance (eV/Å³)",min_value=.001,max_value=.1,value=.01,step=.001,format="%.3f")
    steps=c3.number_input("Maximum optimisation steps",min_value=1,max_value=1000,value=120,step=20)
    relax=RelaxSpec(mode,fmax,stress,steps)
    st.caption("Calculations run sequentially on this local machine. This may take minutes to hours; a GPU/HPC node is recommended for large batches.")
    if st.button("Calculate formation energies and sampled hull",type="primary",disabled=is_qe and not agreed):
        p=st.progress(0.,text="Loading selected calculation engine…")
        try:
            result=run_batch(a,b,candidates,settings,relax,ROOT/"runs",
                             progress=lambda i,n,name:p.progress(i/n,text=f"{i}/{n} · {name}"))
            results=st.session_state.get("atomistic_runs",[])
            st.session_state.atomistic_runs=(results+[result])[-6:]
            p.empty()
        except Exception as exc:
            p.empty()
            st.error(f"Calculation could not start or complete: {exc}")
    results=st.session_state.get("atomistic_runs",[])
    if not results:
        return
    result=results[-1]
    meta=result.provenance
    x,y=meta["elements"]
    st.divider()
    st.subheader(f"{x}–{y} · {meta['model']['engine']} / {meta['model']['model']}")
    st.caption(f"Last completed run {meta['run_id'][:8]}. Changing settings above does not change saved results.")
    c1,c2,c3=st.columns(3)
    c1.metric("Candidates",meta["candidate_count"])
    c2.metric("Eligible energies",meta["eligible_count"])
    c3.metric("Sampled hull vertices",len(result.hull))
    if meta["relaxation"]["mode"]!="cell+positions":
        st.warning("Constrained/unrelaxed energies. Not an equilibrium zero-pressure ground-state prediction.")
    if not meta["all_candidates_eligible"]:
        st.warning("Incomplete batch: some candidates failed or did not converge and were excluded. Any hull is provisional.")
    if result.hull.empty:
        st.error("No hull: both pure-element reference states must have eligible energies.")
    else:
        st.plotly_chart(hull_figure(result),use_container_width=True)
        st.caption("Hull membership means stable only relative to these candidate structures and this model. It does not establish experimental stability.")
        st.write("Reference states (lowest eligible pure-endmember energy in this batch)")
        st.dataframe(pd.DataFrame(meta["reference_states"]).T,use_container_width=True)
    st.subheader("Calculated energies and convergence")
    table=result.table.copy()
    table["formation_meV_atom"]=1000*table.formation_eV_atom
    table["above_hull_meV_atom"]=1000*table.above_hull_eV_atom
    st.dataframe(table[["candidate","prototype","n_atoms","x_B","energy_eV_atom",
                       "formation_meV_atom","above_hull_meV_atom","on_sampled_hull",
                       "max_force_eV_A","max_stress_eV_A3","steps","status","message"]],
                 hide_index=True,use_container_width=True)
    with st.expander("Run provenance"):
        st.json(meta)
    c1,c2=st.columns(2)
    c1.download_button("Download energies CSV",result.table.to_csv(index=False),"energies.csv","text/csv")
    c2.download_button("Download calculation archive",archive(result),f"alloyphase-{meta['run_id'][:8]}.zip","application/zip")
    show_comparison(results)
