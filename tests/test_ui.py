"""Streamlit integration smoke tests; solver is not mocked."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1]/"app.py")


def test_crystal_page():
    app = AppTest.from_file(APP,default_timeout=60).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Crystal structures").run()
    assert not app.exception
    assert any(m.label=="Space group" and "225" in m.value for m in app.metric)


def test_calculate_demo():
    app = AppTest.from_file(APP,default_timeout=90).run()
    assert not app.exception
    for slider in app.select_slider:
        slider.set_value(21)
    app.button[0].click().run(timeout=90)
    assert not app.exception
    assert not app.error
    assert any(m.label=="Resolved" and m.value=="441" for m in app.metric)
    assert any(m.label=="Unresolved" and m.value=="0" for m in app.metric)

    next(button for button in app.button if button.label == "Map phase boundaries").click().run(timeout=90)
    assert not app.exception
    assert not app.error


def test_atomistic_workflow_configuration():
    app = AppTest.from_file(APP,default_timeout=60).run()
    app.sidebar.radio[0].set_value("Atomistic phase stability").run()
    assert not app.exception
    assert any(button.label=="Calculate formation energies and sampled hull" for button in app.button)
    next(s for s in app.selectbox if s.label=="Calculation engine").set_value("CHGNet").run()
    assert not app.exception
    assert next(s for s in app.selectbox if s.label=="Checkpoint / exchange-correlation functional").value=="0.3.0"
    next(s for s in app.selectbox if s.label=="Calculation engine").set_value("DFT (Quantum ESPRESSO)").run()
    assert not app.exception
    assert next(button for button in app.button if button.label=="Calculate formation energies and sampled hull").disabled


def test_real_atomistic_ui_comparison(monkeypatch, tmp_path):
    import os
    import pytest
    if os.getenv("RUN_MLIP_SMOKE")!="1":
        pytest.skip("Opt-in official checkpoint/runtime test")
    import torch
    torch.set_num_threads(1)
    import components.atomistic as module
    # Redirect only run artifacts, not calculators or the scientific workflow.
    monkeypatch.setattr(module,"ROOT",tmp_path)
    app=AppTest.from_file(APP,default_timeout=120).run()
    app.sidebar.radio[0].set_value("Atomistic phase stability").run()
    next(s for s in app.multiselect if s.label=="Disordered solid-solution prototypes").set_value(["FCC"])
    next(s for s in app.multiselect if s.label=="Target compositions (B at.%)").set_value([50.])
    next(s for s in app.checkbox if s.label.startswith("Include B2")).uncheck()
    next(b for b in app.button if b.label.startswith("Calculate formation energies")).click().run(timeout=120)
    assert not app.exception and not app.error
    assert next(m for m in app.metric if m.label=="Eligible energies").value=="3"
    next(s for s in app.selectbox if s.label=="Calculation engine").set_value("CHGNet").run()
    next(b for b in app.button if b.label.startswith("Calculate formation energies")).click().run(timeout=120)
    assert not app.exception and not app.error
    assert next(m for m in app.metric if m.label=="Eligible energies").value=="3"
    assert any("Compare independent model predictions" in h.value for h in app.subheader)
    assert len(app.get("plotly_chart"))==2


def test_finite_temperature_ui():
    app=AppTest.from_file(APP,default_timeout=60).run()
    app.sidebar.radio[0].set_value("Finite-temperature thermodynamics").run()
    assert not app.exception and not app.error
    next(b for b in app.button if b.label=="Construct sampled phase map").click().run(timeout=60)
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart"))==2
    next(r for r in app.radio if r.label=="Free-energy data source").set_value("Computed Cu–Ni MC benchmark").run()
    next(b for b in app.button if b.label=="Construct sampled phase map").click().run(timeout=60)
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart"))==2
    for name in ("Harmonic phonons","Configurational Monte Carlo","Absolute free energy"):
        next(r for r in app.radio if r.label=="Workflow").set_value(name).run()
        assert not app.exception and not app.error

def test_assessment_workspace(monkeypatch,tmp_path):
    import components.assessment as module
    monkeypatch.setattr(module,"ROOT",tmp_path)
    app=AppTest.from_file(APP,default_timeout=90).run()
    app.sidebar.radio[0].set_value("Thermodynamic assessment").run()
    next(b for b in app.button if b.label=="Fit Gibbs-energy model").click().run()
    assert not app.exception and not app.error
    next(b for b in app.button if b.label=="Calculate fitted phase diagram").click().run(timeout=90)
    assert not app.exception and not app.error and app.get("plotly_chart")
    next(r for r in app.radio if r.label=="Assessment workflow").set_value("Experimental validation").run()
    next(b for b in app.button if b.label=="Validate independent observations").click().run()
    assert not app.exception and not app.error and app.get("plotly_chart")
    next(r for r in app.radio if r.label=="Assessment workflow").set_value("Uncertainty phase bands").run()
    next(b for b in app.button if b.label=="Calculate uncertainty bands").click().run()
    assert not app.exception and not app.error and app.get("plotly_chart")
    app.sidebar.radio[0].set_value("Finite-temperature thermodynamics").run()
    for work in ("Quasi-harmonic approximation","MACE–LAMMPS MD"):
        next(r for r in app.radio if r.label=="Workflow").set_value(work).run()
        assert not app.exception and not app.error

def test_campaign_workspace(monkeypatch,tmp_path):
    import components.campaign as mod
    monkeypatch.setattr(mod,"ROOT",tmp_path)
    app=AppTest.from_file(APP,default_timeout=90).run()
    app.sidebar.radio[0].set_value("High-throughput research campaigns").run()
    next(s for s in app.multiselect if s.label=="Candidate lattices").set_value(["FCC"])
    next(n for n in app.number_input if n.label=="Swap attempts per start").set_value(100)
    next(b for b in app.button if b.label=="Generate SQS and calculation manifest").click().run()
    assert not app.exception and not app.error
    for mode in ["Run and collect","Active learning","HPC jobs","MACE thermodynamic integration","TI grid and HPC","Predict from Gibbs data"]:
        next(r for r in app.radio if r.label=="Campaign workflow").set_value(mode).run()
        assert not app.exception and not app.error
