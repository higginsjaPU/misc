"""Seawater composition used in the examples.

Major ions of the seawater analysis of PHREEQC example 1 (Parkhurst and
Appelo, 2013, Table 9, after Nordstrom et al., 1979). The trace constituents
of that table (Fe, Mn, nitrate, ammonium, U) are left out. Concentrations are
in ppm (mg/kg solution). Alkalinity is given as HCO3. Density is 1.023 kg/L.
"""
SEAWATER_PPM = {
    "pH": 8.22, "pe": 8.451, "temp_C": 25.0,
    "Ca": 412.3, "Mg": 1291.8, "Na": 10768.0, "K": 399.1, "Si": 4.28,
    "Cl": 19353.0, "Alkalinity": "141.682 as HCO3", "S(6)": 2712.0,
}
DENSITY = 1.023
