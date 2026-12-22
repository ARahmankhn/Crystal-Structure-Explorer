"""Interactive, grid-resolved phase diagram and equilibrium inspector."""
from pathlib import Path
import json
from io import BytesIO
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils.equilibrium import (read_database, database_elements, available_phases,
                               calculate_binary, map_boundaries, MAX_GRID_POINTS)

DEMO = Path(__file__).resolve().parents[1] / "data/thermodynamics/cuni_demo.tdb"
PALETTE = ["#176d8b","#b77926","#4e9b6d","#a8679e","#6b78c4","#b45a59",
           "#51a6ad","#967f51","#637f9a","#977aae","#688565","#bd8473"]


def phase_figure(result):
    frame = result.conditions
    a,b = result.provenance["elements"]
    regions = sorted(frame.region.unique())
    lookup = {region:i for i,region in enumerate(regions)}
    colors = ["#8e9299" if r == "Unresolved" else PALETTE[i%len(PALETTE)] for i,r in enumerate(regions)]
    pivot = frame.pivot(index="temperature_K", columns="x_B", values="region")
    z = pivot.apply(lambda col: col.map(lookup)).to_numpy()
    scale = []
    for i,color in enumerate(colors):
        scale.extend([(i/len(colors),color),((i+1)/len(colors),color)])
    fig = go.Figure(go.Heatmap(x=pivot.columns.to_numpy()*100, y=pivot.index,
             z=z, zmin=-.5, zmax=len(colors)-.5, colorscale=scale, showscale=False,
             customdata=pivot.to_numpy(), hoverongaps=False,
             hovertemplate="T = %{y:.2f} K<br>"+b+" = %{x:.2f} at.%<br>%{customdata}<extra></extra>"))
    for region,color in zip(regions,colors):
        fig.add_trace(go.Scatter(x=[None],y=[None], mode="markers",
            marker={"size":10,"symbol":"square","color":color}, name=region, showlegend=True))
    vertices = result.vertices
    if not vertices.empty:
        counts = vertices.groupby(["temperature_K","x_B"]).size()
        pairs = counts[counts > 1].reset_index()[["temperature_K","x_B"]]
        boundary = vertices.merge(pairs, on=["temperature_K","x_B"])
        boundary["rounded_x"] = boundary.x_B_phase.round(6)
        boundary = boundary.drop_duplicates(["temperature_K","phase","rounded_x"])
        if not boundary.empty:
            fig.add_trace(go.Scatter(x=boundary.x_B_phase*100,y=boundary.temperature_K,
                mode="markers", name="Calculated coexistence endpoints",
                marker={"size":5,"color":"#252934","line":{"color":"white","width":0.7}},
                customdata=boundary.phase, hovertemplate="%{customdata}<br>%{x:.3f} at.%<br>%{y:.2f} K<extra></extra>"))
    fig.update_layout(height=570, margin={"l":55,"r":16,"t":25,"b":60},
        xaxis={"title":f"{b} (at.%) · 0 = {a}, 100 = {b}","range":[0,100]},
        yaxis_title="Temperature (K)", legend={"orientation":"h","y":-0.17},
        hovermode="closest")
    return fig


def render_binary():
    st.title("Binary alloy phase diagrams")
    st.caption("Calculate equilibrium phases by minimising Gibbs free energy over a temperature–composition mesh.")
    source = st.radio("Thermodynamic database", ["Cu–Ni educational demonstration", "Upload TDB"], horizontal=True)
    demo = source.startswith("Cu")
    if demo:
        raw = DEMO.read_bytes()
        filename = DEMO.name
        st.warning("Educational ideal-solution Cu–Ni model — not an assessed or experimentally validated database. Only FCC and liquid phases are represented. This model has no pressure dependence.")
    else:
        uploaded = st.file_uploader("Upload a compatible CALPHAD database", type="tdb",
                                   help="Use a TDB you are authorised to use. The database must contain both selected elements and relevant phases.")
        if uploaded is None:
            st.info("Upload a TDB to calculate a binary section.")
            return
        raw, filename = uploaded.getvalue(), uploaded.name
        st.info("User-supplied model. Its accuracy, temperature range and phase coverage have not been validated by AlloyPhase.")
    try:
        db = read_database(raw)
        elements = database_elements(db)
        if len(elements)<2:
            st.error("This database must contain at least two supported chemical elements.")
            return
    except Exception as exc:
        st.error(f"Could not load TDB: {exc}")
        return
    import hashlib
    database_id = hashlib.sha256(raw).hexdigest()
    left,right = st.columns(2)
    a = left.selectbox("Element A", elements, key=f"a-{database_id}")
    remaining = [e for e in elements if e != a]
    b = right.selectbox("Element B", remaining, key=f"b-{database_id}-{a}")
    try:
        eligible = available_phases(db, a, b)
    except Exception as exc:
        st.error(f"Phase filtering failed: {exc}")
        return
    if not eligible:
        st.error("No compatible phases found for this binary system.")
        return
    with st.form(f"equilibrium-{database_id}-{a}-{b}"):
        st.subheader("Calculation conditions")
        phases = st.multiselect("Included phases", eligible, default=eligible,
                               help="Omitting a stable phase can produce metastable or incorrect equilibria.")
        c1,c2,c3 = st.columns(3)
        low = c1.number_input("Minimum temperature (K)", min_value=1.0, value=1200.0 if demo else 300.0, step=50.0)
        high = c2.number_input("Maximum temperature (K)", min_value=1.0, value=1800.0, step=50.0)
        pressure = c3.number_input("Pressure (Pa)", min_value=1.0, value=101325.0, step=1000.0)
        c1,c2 = st.columns(2)
        n_t = c1.select_slider("Temperature points", [21,41,61,81,101], value=41)
        n_x = c2.select_slider("Composition points", [21,41,61,81,101], value=61)
        st.caption(f"{n_t*n_x:,} equilibrium conditions. Mesh resolution controls visible region precision; coexistence endpoints are solver outputs.")
        run = st.form_submit_button("Calculate phase diagram", type="primary")
    if run:
        st.session_state.pop("binary_result",None)
        st.session_state.pop("binary_identity",None)
        st.session_state.pop("mapped_png",None)
        if not phases or high<=low or n_t*n_x>MAX_GRID_POINTS:
            st.error("Select at least one phase and a maximum temperature above the minimum.")
            return
        if demo and (low < 298.15 or high > 3000):
            st.error("The demo model is defined only from 298.15 to 3000 K.")
            return
        try:
            with st.spinner("Minimising Gibbs energy at each T–x condition…"):
                result = calculate_binary(raw,a,b,phases,np.linspace(low,high,n_t),
                                           np.linspace(0,1,n_x),pressure)
            result.provenance.update({"database_filename":filename,
                    "model_status":"educational ideal solution, not assessed" if demo else "user supplied, unvalidated"})
            st.session_state.binary_result = result
            st.session_state.project_tdb = raw
            st.session_state.binary_identity = (database_id,a,b)
        except Exception as exc:
            st.error(f"Equilibrium calculation failed: {exc}")
            return
    result = st.session_state.get("binary_result")
    if result is None or st.session_state.get("binary_identity") != (database_id,a,b):
        return
    st.divider()
    st.subheader(f"{a}–{b} calculated equilibrium")
    frame = result.conditions
    failed = int((~frame.valid).sum())
    c1,c2,c3 = st.columns(3)
    c1.metric("Equilibrium points", f"{len(frame):,}")
    c2.metric("Resolved", f"{len(frame)-failed:,}")
    c3.metric("Unresolved", failed)
    if failed:
        st.warning("Grey unresolved cells failed numerical or balance checks; do not interpret them as phases.")
    if result.provenance["excluded_compatible_phases"]:
        st.warning("Restricted phase set: " + ", ".join(result.provenance["excluded_compatible_phases"]) +
                   " excluded. Results may represent metastable equilibrium.")
    st.caption(f"Last calculated result: {result.provenance['pressure_Pa']:g} Pa · {result.provenance['engine']} · "
               f"{len(result.provenance['temperature_K'])} × {len(result.provenance['atomic_fraction_B'])} mesh. Recalculate after changing conditions.")
    st.plotly_chart(phase_figure(result), use_container_width=True)
    st.caption("Coloured regions are sampled at overall compositions. Dots show calculated coexisting phase compositions; "
               "narrow regions and invariants can be missed by a coarse mesh. No extrapolation or interpolated curves are implied.")
    with st.expander("Conventional boundary-line diagram"):
        st.caption("Trace coexistence boundaries independently with pycalphad's mapping algorithm. "
                   "Mapping may miss narrow regions; invariant reactions are not automatically labelled. "
                   "Compare against the equilibrium mesh and independent reference data.")
        if st.button("Map phase boundaries"):
            st.session_state.pop("mapped_png",None)
            try:
                with st.spinner("Tracing coexistence boundaries…"):
                    fig = map_boundaries(raw, result)
                    buffer = BytesIO()
                    fig.savefig(buffer, format="png", dpi=150)
                    st.session_state.mapped_png = buffer.getvalue()
            except Exception as exc:
                st.error(f"Boundary mapping failed: {exc}")
        if st.session_state.get("mapped_png"):
            st.image(st.session_state.mapped_png)
            st.download_button("Download mapped diagram PNG",st.session_state.mapped_png,
                               "mapped_phase_diagram.png","image/png")
    st.subheader("Equilibrium inspector")
    c1,c2 = st.columns(2)
    t = c1.selectbox("Sampled temperature (K)", result.provenance["temperature_K"], format_func=lambda x:f"{x:.2f}")
    x = c2.selectbox(f"Overall {b} (at.%)", result.provenance["atomic_fraction_B"], format_func=lambda x:f"{100*x:.2f}")
    selected = frame[(frame.temperature_K==t)&(frame.x_B==x)].iloc[0]
    st.write("**Equilibrium:**",selected.region)
    if selected.valid:
        st.write(f"Molar Gibbs energy (database reference): {selected.gibbs_J_mol:,.2f} J/mol")
        vertex = result.vertices[(result.vertices.temperature_K==t)&(result.vertices.x_B==x)].copy()
        vertex["Phase fraction (%)"]=vertex.phase_fraction*100
        vertex[f"{b} in phase (at.%)"]=vertex.x_B_phase*100
        st.dataframe(vertex[["vertex","phase","Phase fraction (%)",f"{b} in phase (at.%)"]],
                     hide_index=True,use_container_width=True)
        st.caption(f"Phase fractions are on the component mole basis. Atomic-fraction mass-balance residual: {selected.composition_residual:.2e}")
    with st.expander("Calculation provenance and downloads"):
        st.json(result.provenance)
        c1,c2,c3=st.columns(3)
        c1.download_button("Equilibrium grid CSV",frame.to_csv(index=False),"equilibrium_grid.csv","text/csv")
        c2.download_button("Phase vertices CSV",result.vertices.to_csv(index=False),"phase_vertices.csv","text/csv")
        c3.download_button("Provenance JSON",json.dumps(result.provenance,indent=2),"provenance.json","application/json")

        st.download_button("Input TDB",raw,filename,"text/plain")
