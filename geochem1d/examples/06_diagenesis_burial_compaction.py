"""Compacting sediment column: burial, organic matter decay, sulfate
reduction, calcite and pore water d44Ca.

Model set-up (all values are model assumptions, not measurements):
  5 m column, 30 cells that thicken downward (7 cm at the top).
  Porosity falls from 0.80 at the interface toward 0.60 (e-folding 1 m).
  Solids are buried at 0.5 mm/yr at depth. Bottom water is held at the top.
  Organic carbon decays by first-order kinetics and reduces sulfate.
  Calcite reacts by kinetics (net rate plus recrystallization) and carries
  a Ca isotope tracer. Deposited calcite is 1.3 per mil lighter than the
  bottom water. No fractionation on recrystallization (alpha = 1).
  Each dissolved species diffuses with its own coefficient (set
  MULTICOMPONENT = False to use the single coefficient d0_m2_s instead).

Replace every parameter with values for your site before drawing any
conclusion. Run time is about two minutes. Halve the cells and steps for a
quick look, and double them to check convergence.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import geochem1d as g

YEAR = 3.15576e7
K_ORG = 2.0e-5 / YEAR          # 1/s. placeholder decay constant
ORG_C = 0.2                    # mol C per kg dry solid deposited. placeholder
CALCITE = 5.0                  # mol per kg dry solid deposited. placeholder
RECRYST = 1.0e-5 / YEAR        # 1/s. placeholder
K_CALCITE = 1.0e-10            # mol/kgw/s. placeholder
DELTA_SOLID = -1.3             # per mil relative to bottom water. placeholder
MULTICOMPONENT = True          # species-specific diffusion with electrical coupling

iso = g.IsotopeTracer(element="Ca", mineral="Calcite", formula="CaCO3", alpha=1.0)
water = {"pH": 7.8, "temp_C": 4.0, "Na": 470.0, "Mg": 53.0, "Ca": 10.3, "K": 10.0,
         "Cl": 550.0, "S(6)": 28.0, "C(4)": "2 Calcite 0"}
water = iso.add_to_solution(water, delta=0.0)

rates = iso.definitions() + """
RATES
Organic_C
-start
10 SAVE PARM(1) * M * TIME
-end
"""
kinetics = {"Organic_C": {"formula": "CH2O 1", "parms": [K_ORG], "deposited": ORG_C}}
kinetics.update(iso.reactants(deposited=CALCITE, delta_solid=DELTA_SOLID, k=K_CALCITE,
                              recrystallization=RECRYST, m_ref=3.0, options="-cvode true"))

res = g.run_diagenesis(
    water, water, thickness_m=g.make_grid(5.0, 30, 1.06), total_time_yr=12000, n_steps=120,
    sedimentation_rate_m_yr=5.0e-4, porosity=g.porosity_exponential(0.80, 0.60, 1.0),
    d0_m2_s=5.0e-10, multicomponent=MULTICOMPONENT, tracers=iso.tracers,
    kinetics=kinetics, extra_blocks=rates,
    totals=["Ca", "Cai", "S(6)", "S(-2)", "C(4)"], minerals=("Calcite",), n_outputs=4,
)
res["d44Ca_fluid"] = iso.delta(res)
res["d44Ca_solid"] = iso.delta_solid(res)
for c in ("Ca", "S(6)", "C(4)"):
    res[c + "_mM"] = res[c + "_molkgw"] * 1e3

here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, "output"), exist_ok=True)
res.to_csv(os.path.join(here, "output", "06_diagenesis.csv"), index=False)
cols = ["porosity", "Organic_C_molkg", "S(6)_mM", "C(4)_mM", "Ca_mM", "SI_Calcite",
        "d44Ca_fluid", "d44Ca_solid"]
labels = ["porosity", "organic C (mol/kg)", "SO4 (mmol/kgw)", "DIC (mmol/kgw)",
          "Ca (mmol/kgw)", "SI calcite", "d44Ca fluid", "d44Ca solid"]
g.plot_column(res, cols, labels=labels)
plt.savefig(os.path.join(here, "output", "06_diagenesis.png"), dpi=150)
last = res[res.time_yr == res.time_yr.max()]
print("transport iterations (max):", res.attrs["max_transport_iterations"])
print(last.iloc[::4][["depth_m"] + cols].round(3).to_string(index=False))
