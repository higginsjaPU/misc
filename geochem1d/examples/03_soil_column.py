"""Soil column: CO2-charged rain water infiltrates a calcite-bearing soil.

Model set-up (all values are model assumptions, not measurements):
  1 m column, 20 cells of 5 cm. Water moves down at 2 m/yr with a
  dispersivity of 1 cm. Infiltrating water has pH 5 and log pCO2 = -1.5.
  Each cell starts with 0.01 mol calcite per kg water. The calcite
  dissolution front moves down with time.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import geochem1d as g

YEAR = 3.15576e7
rain = {"pH": 5.0, "temp_C": 15.0, "C(4)": "1 CO2(g) -1.5", "Na": 0.01, "Cl": 0.01}
soil_water = {"pH": 7.5, "temp_C": 15.0, "Ca": "1 Calcite 0", "C(4)": "1 CO2(g) -2.0"}

res = g.run_column(
    soil_water, rain, n_cells=20, cell_length_m=0.05, total_time_s=2 * YEAR,
    n_outputs=4, velocity_m_s=2.0 / YEAR, dispersivity_m=0.01,
    equilibrium_phases={"Calcite": (0.0, 0.01)}, totals=["Ca", "C(4)"],
    minerals=("Calcite",), selected_output_extra="    -equilibrium_phases Calcite",
)
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, "output"), exist_ok=True)
res.to_csv(os.path.join(here, "output", "03_soil_column.csv"), index=False)
res["Ca_mM"] = res["Ca_molkgw"] * 1e3
g.plot_column(res, ["pH", "Ca_mM", "log_pCO2", "Calcite", "SI_Calcite"],
              labels=["pH", "Ca (mmol/kgw)", "log pCO2", "calcite (mol/kgw)", "SI calcite"])
plt.savefig(os.path.join(here, "output", "03_soil_column.png"), dpi=150)
print(res[res.time_yr == res.time_yr.max()].iloc[::3][
    ["depth_m", "pH", "Ca_mM", "log_pCO2", "Calcite", "SI_Calcite"]].round(4))
