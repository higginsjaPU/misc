"""Seawater composition used in the examples.

Major ions of the seawater analysis used in PHREEQC example 1 (Parkhurst and
Appelo, 2013, after Nordstrom et al., 1979), entered from memory of the
example input file. Check the numbers against the PHREEQC distribution
(ex1) before using them for anything but a demonstration. Concentrations are
in ppm (mg/kg solution). Alkalinity is given as HCO3. Density is 1.023 kg/L.
"""
SEAWATER_PPM = {
    "pH": 8.22, "pe": 8.451, "temp_C": 25.0,
    "Ca": 412.3, "Mg": 1291.8, "Na": 10768.0, "K": 399.1, "Si": 4.28,
    "Cl": 19353.0, "Alkalinity": "141.682 as HCO3", "S(6)": 2712.0,
}
DENSITY = 1.023
