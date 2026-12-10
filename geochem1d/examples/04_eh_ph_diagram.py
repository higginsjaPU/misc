"""Eh-pH diagram for Fe-S-H2O (CHNOSZ) with the sediment model output on top.

Run 02_sediment_sulfate_reduction.py first. The points are the final model
profile of example 2. Activities of dissolved Fe and S are set by hand below.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from geochem1d.diagrams import pe_to_Eh, stability_diagram

here = os.path.dirname(os.path.abspath(__file__))
col = pd.read_csv(os.path.join(here, "output", "02_sediment_column.csv"))
last = col[col.time_yr == col.time_yr.max()].copy()
last["Eh"] = pe_to_Eh(last["pe"], last["temp_C"])

diag = stability_diagram(
    basis=["Fe+2", "SO4-2", "H2O", "H+", "e-"],
    species=["Fe+2", "Fe+3", "hematite", "magnetite", "pyrite", "pyrrhotite"],
    x=("pH", 4, 10), y=("Eh", -0.6, 0.6),
    basis_logact={"SO4-2": -1.6}, species_logact=-6, temp_C=10.0,
    overlay=last, overlay_x="pH", overlay_y="Eh",
)
diag["fig"].savefig(os.path.join(here, "output", "04_eh_ph.png"), dpi=150)
print("saved", os.path.join(here, "output", "04_eh_ph.png"))
