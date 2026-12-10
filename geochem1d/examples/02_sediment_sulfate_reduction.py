"""Marine sediment column: diffusion from seawater plus organic matter decay.

Model set-up (all values are model assumptions, not measurements):
  1 m column, 20 cells of 5 cm, closed base, seawater held at the top.
  Pore water starts as seawater. Calcite is present in every cell.
  Organic carbon (CH2O) decays by first-order kinetics. PHREEQC assumes
  redox equilibrium, so the carbon reduces sulfate and then forms methane.
  All solutes share one pore water diffusion coefficient (5e-10 m2/s).
  Set multicomponent=True for species-specific coefficients. That run is
  much slower, because the fast diffusion of H+ forces small time steps.

The rate constant and carbon content are placeholders. Replace them with
values for your site before drawing any conclusion.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import geochem1d as g
from _seawater import DENSITY, SEAWATER_PPM

N_CELLS, DX = 20, 0.05
YEAR = 3.15576e7
K_DECAY = 1.0e-10      # 1/s. placeholder first-order decay constant
ORG_C = 0.2            # mol CH2O per kg pore water. placeholder

seawater = dict(SEAWATER_PPM)
seawater.pop("Si")
seawater["temp_C"] = 10.0

kinetics = f"""
RATES
Organic_C
-start
10 rate = PARM(1) * M
20 SAVE rate * TIME
-end
KINETICS 1-{N_CELLS}
Organic_C
    -formula CH2O 1
    -m0 {ORG_C}
    -parms {K_DECAY}
"""

res = g.run_column(
    seawater, seawater, n_cells=N_CELLS, cell_length_m=DX, total_time_s=200 * YEAR,
    n_outputs=4, units="ppm", density=DENSITY, diffusion_coefficient_m2_s=5.0e-10,
    equilibrium_phases={"Calcite": (0.0, 1.0)},
    extra_blocks=kinetics, totals=["Ca", "Mg", "S(6)", "S(-2)", "C(4)", "C(-4)"],
    minerals=("Calcite", "Aragonite", "Dolomite", "Gypsum"),
)
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, "output"), exist_ok=True)
res.to_csv(os.path.join(here, "output", "02_sediment_column.csv"), index=False)

for c in ["S(6)", "S(-2)", "C(4)", "Ca"]:
    res[c + "_mM"] = res[c + "_molkgw"] * 1e3
g.plot_column(res, ["S(6)_mM", "S(-2)_mM", "C(4)_mM", "Ca_mM", "pH", "SI_Dolomite"],
              labels=["SO4 (mmol/kgw)", "sulfide (mmol/kgw)", "DIC (mmol/kgw)",
                      "Ca (mmol/kgw)", "pH", "SI dolomite"])
plt.savefig(os.path.join(here, "output", "02_sediment_column.png"), dpi=150)
print(res[res.time_yr == res.time_yr.max()].iloc[::4][
    ["depth_m", "pH", "S(6)_mM", "S(-2)_mM", "C(4)_mM", "Ca_mM", "SI_Dolomite"]].round(3))
