"""Isotope tracer checks against closed-system analytical results."""
import numpy as np
import pytest

import geochem1d as g
from geochem1d.phreeqc import selected_output_block, solution_block


def _batch(iso, sol, steps, **kw):
    txt = iso.blocks("1", kinetics_options=f"-steps {steps}", **kw)
    txt += solution_block(1, sol, pH=8.5)
    txt += selected_output_block(iso.totals, ["Calcite"], [], extra=iso.selected_output_extra)
    txt += "INCREMENTAL_REACTIONS true\nEND\n"
    out = g.PhreeqcRunner().run(txt)
    return out[out.state == "react"]


def test_rayleigh_precipitation():
    """Calcite precipitates from a closed solution with constant alpha.

    Fluid: delta = (1000 + delta0) f**(alpha - 1) - 1000.
    Accumulated solid: R_solid / R0 = (1 - f**alpha) / (1 - f).
    """
    iso = g.IsotopeTracer(alpha=0.9990)
    sol = iso.add_to_solution({"Ca": 10.0, "C(4)": 10.0, "Na": 20.0, "Cl": 20.0}, delta=0.0)
    o = _batch(iso, sol, "2e7 in 10 steps", m0=0.0, delta_solid=0.0, k=1e-9)
    f = (o["Ca(mol/kgw)"] / 0.010).to_numpy()
    assert f[-1] < 0.75  # a substantial fraction precipitated
    fluid = (o["Cai(mol/kgw)"] / o["Ca(mol/kgw)"] - 1).to_numpy() * 1e3
    solid = (o["k_Calcite_kin_i"] / o["k_Calcite_kin"] - 1).to_numpy() * 1e3
    assert fluid == pytest.approx((f ** (iso.alpha - 1) - 1) * 1e3, abs=2e-3)
    assert solid == pytest.approx(((1 - f ** iso.alpha) / (1 - f) - 1) * 1e3, abs=2e-3)


def test_recrystallization_reaches_isotopic_equilibrium():
    """Solid and fluid at chemical equilibrium exchange isotopes only.

    At long time R_solid = alpha * R_fluid and the tracer is conserved.
    """
    iso = g.IsotopeTracer(alpha=0.9990)
    sol = iso.add_to_solution({"Ca": "10 Calcite 0", "C(4)": 2.0, "Na": 20.0, "Cl": 20.0}
                              | {"Ca": 10.0}, delta=0.0)
    sol["Cl"] = "20 charge"
    m0, d_solid = 0.05, 1.0
    o = _batch(iso, sol, "3e9 in 3 steps", m0=m0, delta_solid=d_solid, k=1e-9,
               recrystallization=1e-8)
    last = o.iloc[-1]
    ca, cai = last["Ca(mol/kgw)"], last["Cai(mol/kgw)"]
    ms, msi = last["k_Calcite_kin"], last["k_Calcite_kin_i"]
    assert (msi / ms) / (cai / ca) == pytest.approx(iso.alpha, abs=2e-6)
    # tracer inventory: start is 0.010 mol Ca at 0 per mil plus the solid
    assert cai + msi == pytest.approx(0.010 + m0 * (1 + d_solid / 1000), rel=1e-5)


def test_tracer_does_not_change_chemistry():
    """The tracer is uncharged. Its only effect is on the activity of water
    (it is a dissolved species), which moves SI by about 1e-6."""
    base = {"pH": 8.0, "Ca": 10.0, "C(4)": 2.0, "Na": 20.0, "Cl": 40.0}
    iso = g.IsotopeTracer()
    a = g.PhreeqcRunner().run(solution_block(1, {k: v for k, v in base.items() if k != "pH"}, pH=8.0)
                              + selected_output_block(["Ca"], ["Calcite"], []) + "END\n")
    with_t = iso.add_to_solution(base, delta=5.0)
    b = g.PhreeqcRunner().run(iso.blocks("9", m0=0, delta_solid=0)
                              + solution_block(1, {k: v for k, v in with_t.items() if k != "pH"}, pH=8.0)
                              + selected_output_block(["Ca"], ["Calcite"], []) + "END\n")
    assert a["si_Calcite"].iloc[0] == pytest.approx(b["si_Calcite"].iloc[0], abs=1e-5)
    assert a["charge(eq)"].iloc[0] == pytest.approx(b["charge(eq)"].iloc[0], abs=1e-7)
