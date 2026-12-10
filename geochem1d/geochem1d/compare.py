"""Run the same profile through several codes and databases."""
from __future__ import annotations

from typing import Sequence

import pandas as pd

from .phreeqc import speciate_profile


def compare_saturation(
    profile: pd.DataFrame,
    *,
    minerals: Sequence[str] = ("Calcite", "Aragonite", "Dolomite", "Gypsum"),
    backends: Sequence[str] = ("phreeqc", "pitzer", "eq36"),
    depth_col: str = "depth_m",
    **speciate_kwargs,
) -> pd.DataFrame:
    """Saturation indices from several backends, one column per backend.

    backends: "phreeqc" (phreeqc.dat), "pitzer" (PHREEQC with pitzer.dat),
    "eq36" (EQ3NR, WORM database) and "reaktoro" (SUPCRTBL, Pitzer model).
    A backend that fails (for example an element missing from pitzer.dat)
    is reported in `result.attrs["failed"]` and left out.

    The spread between columns is a measure of the uncertainty that comes from
    thermodynamic data and activity models. It is not a measurement error.
    """
    base = speciate_profile(profile, depth_col=depth_col, minerals=minerals,
                            **{k: v for k, v in speciate_kwargs.items() if k != "database"})
    frames, failed = {}, {}
    for b in backends:
        try:
            if b == "phreeqc":
                res = base
            elif b == "pitzer":
                res = speciate_profile(profile, depth_col=depth_col, minerals=minerals,
                                       database="pitzer.dat", **speciate_kwargs)
            elif b == "eq36":
                from .eq36 import speciate_profile_eq36
                res = speciate_profile_eq36(base, minerals=minerals, depth_col=depth_col)
            elif b == "reaktoro":
                from .reaktoro_backend import speciate_profile_reaktoro
                res = speciate_profile_reaktoro(base, minerals=minerals, depth_col=depth_col)
            else:
                raise ValueError(f"Unknown backend '{b}'.")
            frames[b] = res
        except Exception as exc:  # report and continue with the other codes
            failed[b] = f"{type(exc).__name__}: {exc}"
    rows = []
    for m in minerals:
        for b, res in frames.items():
            for z, v in zip(res[depth_col], res[f"SI_{m}"]):
                rows.append({depth_col: z, "mineral": m, "backend": b, "SI": v})
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index=[depth_col, "mineral"], columns="backend", values="SI",
                            sort=False).reset_index()
    wide.columns.name = None
    if len(frames) > 1:
        cols = list(frames)
        wide["range"] = wide[cols].max(axis=1) - wide[cols].min(axis=1)
    wide.attrs["failed"] = failed
    return wide
