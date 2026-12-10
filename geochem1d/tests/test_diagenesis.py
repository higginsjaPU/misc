"""Diagenesis model checks against steady-state analytical solutions."""
import numpy as np
import pytest

import geochem1d as g

SEC = 3.15576e7
WATER = {"pH": 7.8, "temp_C": 10.0, "Na": 480.0, "Cl": 540.0, "S(6)": 28.0, "Ca": 10.0,
         "C(4)": 2.0}
DECAY = """
RATES
Organic_C
-start
10 SAVE PARM(1) * M * TIME
-end
"""


def _last(res):
    return res[res.time_yr == res.time_yr.max()]


def test_conservative_solute_advection_diffusion():
    """Steady state between two fixed concentrations at constant porosity.

    C(z) = C0 + (CL - C0) (exp(v z / Ds) - 1) / (exp(v L / Ds) - 1), v = q / phi.
    """
    L, n, phi, w = 1.0, 40, 0.6, 0.02
    top = dict(WATER, Br=1.0)
    res = g.run_diagenesis(WATER, top, thickness_m=g.make_grid(L, n), total_time_yr=400,
                           n_steps=100, sedimentation_rate_m_yr=w, porosity=phi,
                           d0_m2_s=1e-9, bottom_solution=WATER, totals=["Br"],
                           minerals=(), gases=(), n_outputs=1)
    last = _last(res)
    Ds = 1e-9 * SEC / g.diagenesis.tortuosity2(phi)
    z = last.depth_m.to_numpy()
    exact = 1e-3 * (1 - (np.exp(w * z / Ds) - 1) / (np.exp(w * L / Ds) - 1))
    assert np.abs(last["Br_molkgw"].to_numpy() - exact).max() < 0.01e-3


def test_compaction_keeps_conservative_solid_and_solute_uniform():
    """With no reaction, a solid deposited at a constant rate has the same
    content per kg of solid at every depth, whatever the porosity profile.
    The pore water keeps the bottom water composition. The burial velocity
    of solids follows (1 - phi) w = constant."""
    por = g.porosity_exponential(0.8, 0.5, 0.2)
    res = g.run_diagenesis(
        WATER, WATER, thickness_m=g.make_grid(1.0, 30, 1.05), total_time_yr=400, n_steps=200,
        sedimentation_rate_m_yr=0.01, porosity=por, extra_blocks=DECAY,
        kinetics={"Organic_C": {"formula": "CH2O 1", "parms": [0.0], "deposited": 0.5,
                                "initial": 0.0}},
        totals=["S(6)", "Cl"], minerals=(), gases=(), n_outputs=1)
    last = _last(res)
    assert last["Organic_C_molkg"].to_numpy() == pytest.approx(0.5, rel=1e-3)
    assert last["Cl_molkgw"].to_numpy() == pytest.approx(last["Cl_molkgw"].iloc[0], rel=1e-9)
    w = res.attrs["solid_velocity_m_yr"]
    phi_base = float(por(1.0))                           # deep porosity is taken at the base
    assert (1 - last["porosity"].to_numpy()) * w == pytest.approx((1 - phi_base) * 0.01, rel=1e-12)
    assert w[0] > w[-1]                                  # solids slow down as they compact


def test_organic_matter_decay_and_sulfate_reduction():
    """Berner's steady-state model at constant porosity.

    Organic carbon: G(z) = G0 exp(-k z / w).
    Sulfate: C(z) = C0 - A (1 - exp(-b z)), b = k / w,
             A = 0.5 k m0 / (Ds b**2 + w b),
    with m0 the organic carbon at the interface in mol per kg pore water and
    2 CH2O per SO4 reduced. PHREEQC supplies the stoichiometry.
    """
    L, n, phi, w, k = 2.5, 100, 0.7, 0.01, 0.02         # m, -, -, m/yr, 1/yr
    G0 = 0.10                                            # mol/kg solid deposited
    res = g.run_diagenesis(
        WATER, WATER, thickness_m=g.make_grid(L, n), total_time_yr=750, n_steps=750,
        sedimentation_rate_m_yr=w, porosity=phi, d0_m2_s=1e-9, extra_blocks=DECAY,
        kinetics={"Organic_C": {"formula": "CH2O 1", "parms": [k / SEC], "deposited": G0,
                                "initial": 0.0}},
        totals=["S(6)", "S(-2)", "C(-4)"], minerals=(), gases=(), n_outputs=1)
    last = _last(res)
    z = last.depth_m.to_numpy()
    b = k / w
    # the numerical solid profile is compared loosely (upwind scheme is diffusive)
    assert last["Organic_C_molkg"].to_numpy() == pytest.approx(G0 * np.exp(-b * z), abs=0.04 * G0)
    Ds = 1e-9 * SEC / g.diagenesis.tortuosity2(phi)
    m0 = G0 * res.attrs["to_mol_per_kgw"][0]
    A = 0.5 * k * m0 / (Ds * b ** 2 + w * b)
    c0 = last["S(6)_molkgw"].iloc[0] + A * (1 - np.exp(-b * z[0]))
    exact = c0 - A * (1 - np.exp(-b * z))
    assert c0 == pytest.approx(0.028, rel=0.01)
    assert A > 2e-3                                      # a clear signal
    assert last["C(-4)_molkgw"].max() < 0.005 * A        # methane stays a trace
    assert np.abs(last["S(6)_molkgw"].to_numpy() - exact).max() < 0.02 * A
    # sulfide produced equals sulfate lost (same diffusion coefficient)
    lost = 0.028 - last["S(6)_molkgw"].to_numpy()
    assert last["S(-2)_molkgw"].to_numpy() == pytest.approx(lost, abs=0.04 * A)


def test_bioturbation_and_irrigation_run_and_conserve():
    """Smoke test only (no analytical comparison). Mixing a uniform solid
    leaves it uniform. Strong irrigation pulls the pore water to the bottom
    water value at all depths."""
    top = dict(WATER, Br=1.0)
    res = g.run_diagenesis(
        WATER, top, thickness_m=g.make_grid(0.5, 20), total_time_yr=50, n_steps=50,
        sedimentation_rate_m_yr=0.005, porosity=g.porosity_exponential(0.8, 0.6, 0.1),
        bioturbation_m2_yr=1e-3, irrigation_per_yr=50.0, extra_blocks=DECAY,
        kinetics={"Organic_C": {"formula": "CH2O 1", "parms": [0.0], "deposited": 0.3}},
        totals=["Br"], minerals=(), gases=(), n_outputs=1)
    last = _last(res)
    assert last["Organic_C_molkg"].to_numpy() == pytest.approx(0.3, rel=1e-6)
    assert last["Br_molkgw"].to_numpy() == pytest.approx(1e-3, rel=0.02)
