"""Stability diagrams (Eh-pH, activity-activity) with CHNOSZ (Dick, 2019).

Thin wrapper around pychnosz that draws the diagram and overlays profile
samples coloured by depth. Thermodynamic data are the OBIGT database.
"""
from __future__ import annotations

import contextlib
import io
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

R_GAS = 8.314462618  # J/mol/K
FARADAY = 96485.33212  # C/mol


def pe_to_Eh(pe, temp_C=25.0):
    """Convert pe to Eh in volts. Eh = pe * ln(10) R T / F."""
    T = np.asarray(temp_C, float) + 273.15
    return np.asarray(pe, float) * np.log(10.0) * R_GAS * T / FARADAY


def stability_diagram(
    basis: Sequence[str],
    species: Sequence[str],
    x: tuple,
    y: tuple,
    *,
    basis_logact: Mapping[str, float] | None = None,
    species_logact: float | None = None,
    temp_C: float = 25.0,
    pressure_bar: float | str = "Psat",
    resolution: int = 300,
    overlay: pd.DataFrame | None = None,
    overlay_x: str | None = None,
    overlay_y: str | None = None,
    color_col: str | None = "depth_m",
    quiet: bool = True,
    **diagram_kwargs,
):
    """Draw a predominance diagram and optionally overlay samples.

    basis : basis species, for example ["Fe+2", "SO4-2", "H2O", "H+", "e-"].
    species : species and minerals to compare.
    x, y : (variable, low, high). A variable is "pH", "Eh", "pe" or a basis
        species (the axis is then its log activity or log fugacity).
    basis_logact : log activities of basis species that are not on an axis.
    overlay : samples to plot. `overlay_x` and `overlay_y` default to the axis
        variable names.

    Returns the pychnosz diagram dict (keys include "ax" and "fig").
    """
    import pychnosz as pc

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink if quiet else io.StringIO()):
        pc.reset()
        pc.basis(list(basis))
        for name, val in (basis_logact or {}).items():
            pc.basis(name, val)
        pc.species(list(species))
        if species_logact is not None:
            pc.species(list(range(1, len(species) + 1)), species_logact)
        grid = {x[0]: [x[1], x[2], resolution], y[0]: [y[1], y[2], resolution]}
        kwargs = dict(T=temp_C)
        if pressure_bar != "Psat":
            kwargs["P"] = pressure_bar
        aff = pc.affinity(**grid, **kwargs)
        diag = pc.diagram(aff, **diagram_kwargs)
    if not quiet:
        print(sink.getvalue())
    ax = diag["ax"]
    if overlay is not None:
        ox, oy = overlay_x or x[0], overlay_y or y[0]
        c = overlay[color_col] if color_col and color_col in overlay.columns else None
        sc = ax.scatter(overlay[ox], overlay[oy], c=c, cmap="viridis_r", s=28,
                        edgecolor="k", linewidth=0.5, zorder=10)
        if c is not None:
            diag["fig"].colorbar(sc, ax=ax, label=color_col.replace("_m", " (m)"))
    return diag
