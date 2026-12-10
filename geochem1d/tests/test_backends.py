"""Cross-code checks. EQ3/6 is slow to start (about 15 s)."""
import pandas as pd
import pytest

import geochem1d as g
from geochem1d import reaktoro_backend

SEAWATER = {"depth_m": 0.0, "pH": 8.22, "pe": 8.451, "temp_C": 25.0, "Ca": 412.3,
            "Mg": 1291.8, "Na": 10768.0, "K": 399.1, "Cl": 19353.0,
            "Alk": 141.682, "SO4": 2712.0}
KW = dict(units="ppm", density=1.023, alkalinity_as="HCO3")


def test_eq36_agrees_with_phreeqc_for_calcite():
    """Two codes with independent databases agree on calcite, aragonite and
    gypsum in seawater to within 0.2 log units. Dolomite is not tested: the
    databases hold different dolomite solubilities (about 1 log unit apart)."""
    pytest.importorskip("aqequil")
    cmp = g.compare_saturation(pd.DataFrame([SEAWATER]), backends=("phreeqc", "pitzer", "eq36"), **KW)
    assert not cmp.attrs["failed"]
    cmp = cmp.set_index("mineral")
    for m in ("Calcite", "Aragonite", "Gypsum"):
        assert abs(cmp.loc[m, "eq36"] - cmp.loc[m, "phreeqc"]) < 0.2
        assert abs(cmp.loc[m, "pitzer"] - cmp.loc[m, "phreeqc"]) < 0.2


@pytest.mark.skipif(not reaktoro_backend.available(), reason="Reaktoro not installed (conda only)")
def test_reaktoro_solver_matches_phreeqc_on_the_same_database():
    """Same thermodynamic data (phreeqc.dat), two independent solvers."""
    base = g.speciate_profile(pd.DataFrame([SEAWATER]), **KW)
    rk = reaktoro_backend.speciate_profile_reaktoro(base, database="phreeqc.dat",
                                                    activity_model="phreeqc")
    assert rk["converged"].all()
    for m in ("Calcite", "Aragonite", "Dolomite", "Gypsum"):
        assert abs(rk[f"SI_{m}"].iloc[0] - base[f"SI_{m}"].iloc[0]) < 0.01


@pytest.mark.skipif(not reaktoro_backend.available(), reason="Reaktoro not installed (conda only)")
def test_reaktoro_supcrtbl_agrees_with_phreeqc_for_calcite():
    """Independent database (SUPCRTBL) and activity model (Pitzer)."""
    base = g.speciate_profile(pd.DataFrame([SEAWATER]), **KW)
    rk = reaktoro_backend.speciate_profile_reaktoro(base)
    assert rk["converged"].all()
    assert abs(rk["SI_Calcite"].iloc[0] - base["SI_Calcite"].iloc[0]) < 0.1
    assert abs(rk["SI_Aragonite"].iloc[0] - base["SI_Aragonite"].iloc[0]) < 0.1
    assert pd.isna(rk["SI_Gypsum"].iloc[0])  # gypsum is not in SUPCRTBL


def test_diagram_runs():
    import matplotlib
    matplotlib.use("Agg")
    from geochem1d.diagrams import pe_to_Eh, stability_diagram
    assert pe_to_Eh(1.0, 25.0) == pytest.approx(0.05916, abs=1e-4)
    pts = pd.DataFrame({"pH": [7.5], "Eh": [-0.2], "depth_m": [0.1]})
    d = stability_diagram(["Fe+2", "SO4-2", "H2O", "H+", "e-"],
                          ["Fe+2", "hematite", "pyrite"], ("pH", 4, 10), ("Eh", -0.6, 0.6),
                          basis_logact={"SO4-2": -2}, resolution=40, overlay=pts)
    assert "predominant" in d
