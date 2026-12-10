"""EQ3/6 backend (Wolery, 1992) through AqEquil (Boyer et al.).

Used as an independent check on PHREEQC. The thermodynamic data are the WORM
database (revised HKF equation of state for aqueous species) with the B-dot
activity model. PHREEQC does the unit conversion first. EQ3NR then receives
total molalities, pH and temperature.
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
from typing import Sequence

import numpy as np
import pandas as pd

# PHREEQC total -> EQ3/6 basis species in the WORM database
EQ36_BASIS = {
    "Ca": "Ca+2", "Mg": "Mg+2", "Na": "Na+", "K": "K+", "Sr": "Sr+2", "Ba": "Ba+2",
    "Li": "Li+", "Cl": "Cl-", "Br": "Br-", "F": "F-", "B": "B(OH)3", "Si": "SiO2",
    "Al": "Al+3", "P": "HPO4-2", "S(6)": "SO4-2", "S(-2)": "HS-", "C(4)": "HCO3-",
    "C(-4)": "CH4", "N(-3)": "NH4+", "N(5)": "NO3-", "Fe(2)": "Fe+2", "Mn(2)": "Mn+2",
}
# elements whose oxidation states are decoupled when a reduced form is supplied
_REDOX_ELEMENT = {"S(-2)": "S", "C(-4)": "C", "N(-3)": "N", "Fe(2)": "Fe", "Mn(2)": "Mn"}


@contextlib.contextmanager
def _workdir(path=None):
    """Run inside a scratch folder. AqEquil writes many files to the cwd."""
    old = os.getcwd()
    tmp = None
    if path is None:
        tmp = tempfile.TemporaryDirectory()
        path = tmp.name
    os.makedirs(path, exist_ok=True)
    os.chdir(path)
    try:
        yield path
    finally:
        os.chdir(old)
        if tmp is not None:
            tmp.cleanup()


def speciate_profile_eq36(
    speciated: pd.DataFrame,
    *,
    minerals: Sequence[str] = ("calcite", "aragonite", "dolomite", "gypsum"),
    depth_col: str = "depth_m",
    ph_col: str = "pH",
    temp_col: str = "temp_C",
    default_logfO2: float = -0.7,
    workdir: str | None = None,
    quiet: bool = True,
) -> pd.DataFrame:
    """Speciate a profile with EQ3NR.

    `speciated` is the output of `speciate_profile` (it holds the totals in
    mol/kgw as `<name>_molkgw` columns). Returns depth, pH, ionic strength,
    charge imbalance, log pCO2 and `SI_<mineral>` (log Q/K).

    Redox: oxidation states of S, C, N, Fe and Mn are decoupled when a reduced
    form is present, so sulfide and sulfate (for example) are both kept as
    measured. `default_logfO2` (-0.7, air) sets the rest.
    """
    import aqequil

    totals = [c[:-7] for c in speciated.columns if c.endswith("_molkgw")]
    unknown = [t for t in totals if t not in EQ36_BASIS]
    totals = [t for t in totals if t in EQ36_BASIS]
    temp = speciated[temp_col] if temp_col in speciated.columns else 25.0
    data = {
        ("Temperature", "degC"): np.asarray(temp, float) * np.ones(len(speciated)),
        ("H+", "pH"): speciated[ph_col].to_numpy(float),
        ("logfO2", "logfO2"): default_logfO2,
    }
    for t in totals:
        vals = speciated[f"{t}_molkgw"].to_numpy(float)
        if np.nanmax(vals) > 0:
            data[(EQ36_BASIS[t], "Molality")] = vals
    names = [f"s{i:04d}" for i in range(len(speciated))]
    table = pd.DataFrame(data, index=pd.Index(names, name="Sample"))
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    suppress = sorted({_REDOX_ELEMENT[t] for t in totals if t in _REDOX_ELEMENT
                       and (EQ36_BASIS[t], "Molality") in data})

    sink = io.StringIO()
    with _workdir(workdir), contextlib.redirect_stdout(sink if quiet else None or sink):
        ae = aqequil.AqEquil(db="WORM", exclude_organics=True, suppress_redox=suppress,
                             verbose=0)
        spec = ae.speciate(table, charge_balance_on="none", mineral_sat_type="logQoverK",
                           redox_flag="logfO2", default_logfO2=default_logfO2,
                           verbose=0, delete_generated_folders=True)
    if not quiet:
        print(sink.getvalue())
    rep = spec.report
    rep.columns = [c[0] for c in rep.columns]
    rep = rep.reindex(names)

    out = pd.DataFrame({depth_col: speciated[depth_col].to_numpy()})
    out["pH"] = rep["pH"].to_numpy(float) if "pH" in rep else np.nan
    for src, dst in (("ionic strength", "ionic_strength"),
                     ("charge imbalance % of total charge", "charge_error_pct"),
                     ("CO2(g)", "log_pCO2")):
        if src in rep.columns:
            out[dst] = pd.to_numeric(rep[src], errors="coerce").to_numpy()
    lower = {c.lower(): c for c in rep.columns}
    for m in minerals:
        col = lower.get(m.lower())
        out[f"SI_{m}"] = pd.to_numeric(rep[col], errors="coerce").to_numpy() if col else np.nan
    out.attrs["skipped_totals"] = unknown
    out.attrs["database"] = "WORM (EQ3/6, B-dot)"
    return out
