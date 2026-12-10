"""Speciate seawater and compare saturation indices between codes.

Input: the seawater analysis of PHREEQC example 1 (see _seawater.py).
Shows how far the codes and databases agree on the same water.
"""
import pandas as pd

import geochem1d as g
from _seawater import DENSITY, SEAWATER_PPM

row = {"depth_m": 0.0, "pH": SEAWATER_PPM["pH"], "pe": SEAWATER_PPM["pe"],
       "temp_C": SEAWATER_PPM["temp_C"], "Ca": 412.3, "Mg": 1291.8, "Na": 10768.0,
       "K": 399.1, "Si": 4.28, "Cl": 19353.0, "Alk": 141.682, "SO4": 2712.0}
profile = pd.DataFrame([row])

res = g.speciate_profile(profile, units="ppm", density=DENSITY, alkalinity_as="HCO3")
print("PHREEQC (phreeqc.dat)")
print(res[["pH", "ionic_strength", "charge_error_pct", "SI_Calcite", "SI_Aragonite",
           "SI_Dolomite", "SI_Gypsum", "log_pCO2"]].round(3).T)

cmp = g.compare_saturation(profile, units="ppm", density=DENSITY, alkalinity_as="HCO3",
                           backends=("phreeqc", "pitzer", "eq36"))
print("\nSaturation index by code and database")
print(cmp.round(3).to_string(index=False))
if cmp.attrs["failed"]:
    print("failed:", cmp.attrs["failed"])
