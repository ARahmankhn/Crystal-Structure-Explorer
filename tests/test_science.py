"""Regression tests against analytical ideal-solution equilibria and crystal geometry."""
from pathlib import Path
import numpy as np
import pytest
from utils.structure_parser import load_structure
from utils.symmetry import get_space_group
from utils.visualization import plot_structure
from utils.equilibrium import read_database, database_elements, available_phases, calculate_binary

ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "data/thermodynamics/cuni_demo.tdb").read_bytes()
PHASES = ["FCC_A1","LIQUID"]


def test_copper_structure():
    s = load_structure((ROOT/"data/sample_structures/copper.cif").read_bytes())
    assert len(s) == 4
    assert s.composition.reduced_formula == "Cu"
    assert s.volume == pytest.approx(3.615**3)
    assert get_space_group(s)["number"] == 225
    assert len(plot_structure(s).data) == 2
    assert len(load_structure(s.to(fmt="cif"))) == 4


def test_empty_cif():
    with pytest.raises(ValueError):
        load_structure(b"")


def test_database_components():
    db = read_database(RAW)
    assert database_elements(db) == ["Cu","Ni"]
    assert available_phases(db,"Cu","Ni") == PHASES


def test_ideal_solution_analytical_tie_line():
    t = 1500.
    rt = 8.314462618 * t
    ka = np.exp(13000*(1-t/1358)/rt)
    kb = np.exp(17500*(1-t/1728)/rt)
    x_liquid = (1-ka)/(kb-ka)
    x_solid = kb*x_liquid
    x = (x_liquid+x_solid)/2
    result = calculate_binary(RAW,"Cu","Ni",PHASES,[t],[x])
    assert result.conditions.iloc[0].valid
    assert result.conditions.iloc[0].region == "FCC_A1 + LIQUID"
    vertices = result.vertices.set_index("phase")
    assert vertices.loc["LIQUID","x_B_phase"] == pytest.approx(x_liquid,abs=2e-5)
    assert vertices.loc["FCC_A1","x_B_phase"] == pytest.approx(x_solid,abs=2e-5)
    assert vertices.phase_fraction.to_numpy() == pytest.approx([.5,.5],abs=1e-4)


def test_pure_endpoints_and_mass_balance():
    result = calculate_binary(RAW,"Cu","Ni",PHASES,[1200,1500,1800],np.linspace(0,1,21))
    frame = result.conditions
    assert frame.valid.all()
    assert set(frame[frame.temperature_K==1200].region)=={"FCC_A1"}
    assert set(frame[frame.temperature_K==1800].region)=={"LIQUID"}
    assert frame[(frame.temperature_K==1500)&(frame.x_B==0)].iloc[0].region == "LIQUID"
    assert frame[(frame.temperature_K==1500)&(frame.x_B==1)].iloc[0].region == "FCC_A1"
    assert frame.composition_residual.max() < 2e-5
    assert result.provenance["database_sha256"]
    assert result.provenance["excluded_compatible_phases"] == []


def test_restricted_phase_set():
    result = calculate_binary(RAW,"Cu","Ni",["FCC_A1"],[1800],[.5])
    assert result.conditions.iloc[0].region == "FCC_A1"
    assert result.provenance["excluded_compatible_phases"] == ["LIQUID"]


def test_reverse_element_order():
    fwd = calculate_binary(RAW,"Cu","Ni",PHASES,[1500],[.3])
    rev = calculate_binary(RAW,"Ni","Cu",PHASES,[1500],[.7])
    assert fwd.conditions.iloc[0].region == rev.conditions.iloc[0].region
    assert fwd.conditions.iloc[0].gibbs_J_mol == pytest.approx(rev.conditions.iloc[0].gibbs_J_mol,abs=.01)


def test_miscibility_gap_keeps_same_phase_vertices():
    # Positive regular solution parameter causes a miscibility gap.
    raw = RAW
    raw += b"\nPARAMETER L(FCC_A1,CU,NI;0) 298.15 20000; 3000 N !\n"
    result = calculate_binary(raw,"Cu","Ni",["FCC_A1"],[500],[.5])
    assert result.conditions.iloc[0].valid
    assert result.conditions.iloc[0].region == "FCC_A1 + FCC_A1"
    assert len(result.vertices)==2
    assert result.vertices.x_B_phase.min() < .1
    assert result.vertices.x_B_phase.max() > .9


@pytest.mark.parametrize("a,b,phases,ts,xs,p",[
    ("Cu","Cu",PHASES,[1500],[.5],101325),
    ("Cu","Ni",[],[1500],[.5],101325),
    ("Cu","Ni",PHASES,[-1],[.5],101325),
    ("Cu","Ni",PHASES,[1500],[1.1],101325),
    ("Cu","Ni",PHASES,[1500],[.5],0),
    ("Cu","Ni",PHASES,[1600,1500],[.5],101325),
])
def test_reject_invalid_conditions(a,b,phases,ts,xs,p):
    with pytest.raises(ValueError):
        calculate_binary(RAW,a,b,phases,ts,xs,p)


def test_boundary_mapping():
    from utils.equilibrium import map_boundaries
    from io import BytesIO
    result = calculate_binary(RAW,"Cu","Ni",PHASES,np.linspace(1200,1800,21),np.linspace(0,1,21))
    fig = map_boundaries(RAW,result)
    assert fig.axes[0].get_ylim() == (1200.,1800.)
    assert len(fig.axes[0].lines) >= 2
    output = BytesIO()
    fig.savefig(output,format="png")
    assert output.getvalue().startswith(b"\x89PNG")
