"""Checks against published values and an analytical solution."""
from math import erfc, sqrt

import numpy as np
import pandas as pd
import pytest

import geochem1d as g

SEAWATER = {"depth_m": 0.0, "pH": 8.22, "pe": 8.451, "temp_C": 25.0, "Ca": 412.3,
            "Mg": 1291.8, "Na": 10768.0, "K": 399.1, "Si": 4.28, "Cl": 19353.0,
            "Alk": 141.682, "SO4": 2712.0}


@pytest.fixture(scope="module")
def seawater():
    return g.speciate_profile(pd.DataFrame([SEAWATER]), units="ppm", density=1.023,
                              alkalinity_as="HCO3")


def test_seawater_regression(seawater):
    """Regression test on the seawater analysis used in PHREEQC example 1.

    The reference values were computed with this package (IPhreeqc 3.7.3,
    phreeqc.dat from phreeqpython 1.6.2). They guard against changes in the
    code or the database. They were NOT checked against the printed output in
    the PHREEQC manual (the USGS site was not reachable when this was written).
    """
    r = seawater.iloc[0]
    assert r["ionic_strength"] == pytest.approx(0.6747, abs=1e-3)
    assert r["C(4)_molkgw"] == pytest.approx(2.182e-3, rel=2e-3)
    assert r["SI_Calcite"] == pytest.approx(0.754, abs=0.01)
    assert r["SI_Aragonite"] == pytest.approx(0.610, abs=0.01)
    assert r["SI_Dolomite"] == pytest.approx(2.394, abs=0.01)
    assert r["SI_Gypsum"] == pytest.approx(-0.639, abs=0.01)


def test_units_are_consistent():
    """The same water in mmol/kgw and in mol/kgw gives the same result."""
    a = {"depth_m": 0, "pH": 7.8, "Ca": 10.0, "Mg": 50.0, "Na": 470.0, "Cl": 550.0,
         "SO4": 20.0, "DIC": 3.0}
    b = {k: (v / 1000 if k not in ("depth_m", "pH") else v) for k, v in a.items()}
    ra = g.speciate_profile(pd.DataFrame([a]), units="mmol/kgw").iloc[0]
    rb = g.speciate_profile(pd.DataFrame([b]), units="mol/kgw").iloc[0]
    assert ra["SI_Calcite"] == pytest.approx(rb["SI_Calcite"], abs=1e-6)
    assert ra["Ca_molkgw"] == pytest.approx(0.010, rel=1e-6)


def test_missing_values_are_skipped():
    df = pd.DataFrame([{"depth_m": 0, "pH": 7.8, "Ca": 10.0, "Cl": 20.0, "SO4": np.nan}])
    r = g.speciate_profile(df).iloc[0]
    assert r["S(6)_molkgw"] == 0.0
    assert np.isnan(r["SI_Gypsum"])


def test_duplicate_mapping_raises():
    df = pd.DataFrame([{"depth_m": 0, "pH": 7.8, "H2S": 1.0, "HS": 1.0}])
    with pytest.raises(ValueError):
        g.speciate_profile(df)


def test_diffusion_matches_analytical_solution():
    """Conservative tracer diffusing into a column from a constant boundary.

    C/C0 = erfc(z / (2 sqrt(D t))) while the base is not yet reached.
    """
    D, n, dx, T = 1.0e-9, 60, 0.01, 0.5 * 3.15576e7
    base = {"pH": 7.0, "Na": 100.0, "Cl": 100.0}
    top = dict(base, Br=1.0)
    res = g.run_column(base, top, n_cells=n, cell_length_m=dx, total_time_s=T,
                       n_outputs=2, diffusion_coefficient_m2_s=D, minerals=(), gases=(),
                       totals=["Br"])
    last = res[res.time_s == res.time_s.max()]
    exact = np.array([erfc(z / (2 * sqrt(D * T))) for z in last.depth_m]) * 1e-3
    assert np.abs(last["Br_molkgw"].to_numpy() - exact).max() / 1e-3 < 0.005
    first = res[res.time_s == 0]
    assert len(first) == n and (first["Br_molkgw"] == 0).all()


def test_advection_front_position():
    """A conservative tracer front moves at the pore water velocity."""
    v, n, dx = 1.0e-6, 40, 0.01
    base = {"pH": 7.0, "Na": 1.0, "Cl": 1.0}
    top = dict(base, Br=1.0)
    T = 0.2 / v  # front at 0.20 m
    res = g.run_column(base, top, n_cells=n, cell_length_m=dx, total_time_s=T, n_outputs=1,
                       velocity_m_s=v, diffusion_coefficient_m2_s=0.0, dispersivity_m=0.002,
                       minerals=(), gases=(), totals=["Br"])
    last = res[res.time_s == res.time_s.max()]
    front = np.interp(0.5e-3, last["Br_molkgw"].to_numpy()[::-1], last["depth_m"].to_numpy()[::-1])
    assert front == pytest.approx(0.20, abs=0.01)


def test_profile_as_initial_condition():
    prof = pd.DataFrame({"depth_m": [0.0, 0.5, 1.0], "pH": [8.0, 7.6, 7.4],
                         "Ca": [10.0, 8.0, 6.0], "Cl": [550.0, 550.0, 550.0],
                         "Na": [530.0, 534.0, 538.0]})
    top = {"pH": 8.0, "Ca": 10.0, "Cl": 550.0, "Na": 530.0}
    res = g.run_column(prof, top, n_cells=10, cell_length_m=0.1, total_time_s=3.15576e7,
                       n_outputs=1, minerals=(), gases=())
    first = res[res.time_s == 0]
    assert first["Ca_molkgw"].iloc[0] == pytest.approx(9.8e-3, rel=1e-3)
    assert first["Ca_molkgw"].iloc[-1] == pytest.approx(6.2e-3, rel=1e-3)
