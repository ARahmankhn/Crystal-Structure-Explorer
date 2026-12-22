from pathlib import Path
import pytest
from utils.projects import save,records,retrieve,connect

def test_archive(tmp_path):
    for _ in range(2):
        save(tmp_path,"CuNi","binary","demo",b"zip")
    assert len(records(tmp_path))==1 and retrieve(tmp_path,1)==b"zip"
    with connect(tmp_path) as db:
        db.execute("UPDATE records SET archive=?",(b"bad",))
    with pytest.raises(ValueError): retrieve(tmp_path,1)

def test_workflow(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    import components.projects as projects
    monkeypatch.setattr(projects,"ROOT",tmp_path)
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=90).run()
    for slider in app.select_slider: slider.set_value(21)
    app.button[0].click().run()
    app.sidebar.radio[0].set_value("Research projects").run()
    assert not app.exception and not app.error
    app.text_input[0].set_value("CuNi")
    next(b for b in app.button if b.label=="Save calculation").click().run()
    assert len(records(tmp_path))==1 and not app.exception
    next(b for b in app.button if b.label=="Kinetics, TTT/CCT & UQ").click().run()
    assert app.sidebar.radio[0].value=="Kinetics, TTT/CCT & UQ" and not app.exception
