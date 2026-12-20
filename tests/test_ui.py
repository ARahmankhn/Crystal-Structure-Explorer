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
