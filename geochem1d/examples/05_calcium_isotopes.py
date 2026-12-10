"""Ca isotopes in a sediment column with recrystallizing calcite.

Model set-up (all values are model assumptions, not measurements):
  1 m column, 10 cells of 10 cm, closed base, seawater held at the top with
  delta44Ca = 0 per mil (the reference here is the overlying water).
  Calcite starts 1.0 per mil lighter than the water. It recrystallizes at
  a constant fractional rate with a fractionation factor alpha. Pore water
  delta44Ca is then set by the balance of diffusion from above and exchange
  with the solid (the approach of Fantle and DePaolo, 2007).

The rate, alpha and solid composition are placeholders. Replace them with
values for your site before drawing any conclusion.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import geochem1d as g

YEAR = 3.15576e7
N_CELLS = 10
RECRYST = 1.0e-4 / YEAR   # fraction of calcite per second. placeholder
ALPHA = 1.0000            # solid/fluid. placeholder (no fractionation at slow rates)
CALCITE = 10.0            # mol calcite per kg pore water. placeholder
DELTA_SOLID = -1.0        # per mil relative to the overlying water. placeholder

iso = g.IsotopeTracer(element="Ca", mineral="Calcite", formula="CaCO3", alpha=ALPHA)
# seawater-like major ions in mmol/kgw, brought to calcite saturation through DIC
water = {"pH": 7.8, "temp_C": 10.0, "Na": 470.0, "Mg": 53.0, "Ca": 10.3, "K": 10.0,
         "Cl": 550.0, "S(6)": 28.0, "C(4)": "2 Calcite 0"}
water = iso.add_to_solution(water, delta=0.0)

res = g.run_column(
    water, water, n_cells=N_CELLS, cell_length_m=0.10, total_time_s=60 * YEAR,
    n_outputs=4, diffusion_coefficient_m2_s=4.0e-10,
    extra_blocks=iso.blocks(f"1-{N_CELLS}", m0=CALCITE, delta_solid=DELTA_SOLID,
                            k=1.0e-9, recrystallization=RECRYST,
                            kinetics_options="-cvode true"),
    totals=iso.totals + ["C(4)"], minerals=("Calcite",),
    selected_output_extra=iso.selected_output_extra,
)
res["d44Ca_fluid"] = iso.delta(res)
res["d44Ca_solid"] = iso.delta_solid(res)
res["Ca_mM"] = res["Ca_molkgw"] * 1e3

here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, "output"), exist_ok=True)
res.to_csv(os.path.join(here, "output", "05_calcium_isotopes.csv"), index=False)
# Ca and SI stay constant (the column is at calcite saturation), so only delta is plotted
g.plot_column(res, ["d44Ca_fluid", "d44Ca_solid"],
              labels=["d44Ca fluid (per mil)", "d44Ca solid (per mil)"])
plt.savefig(os.path.join(here, "output", "05_calcium_isotopes.png"), dpi=150)
print(res[res.time_yr == res.time_yr.max()].iloc[::2][
    ["depth_m", "Ca_mM", "SI_Calcite", "d44Ca_fluid", "d44Ca_solid"]].round(4))
