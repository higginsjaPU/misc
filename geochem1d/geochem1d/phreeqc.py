"""PHREEQC backend: speciation of a depth profile.

Uses IPhreeqc 3.7.3 through phreeqpy (Parkhurst and Appelo, 2013;
Charlton and Parkhurst, 2011). Database files are taken from the phreeqpython
package unless a full path is given.
"""
from __future__ import annotations

import os
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# CSV column name -> PHREEQC SOLUTION entry. Redox-sensitive elements are
# entered by valence state so that measured disequilibrium is preserved.
DEFAULT_COLUMN_MAP = {
    "Ca": "Ca", "Mg": "Mg", "Na": "Na", "K": "K", "Sr": "Sr", "Ba": "Ba",
    "Li": "Li", "Cl": "Cl", "Br": "Br", "F": "F", "B": "B", "Si": "Si",
    "Al": "Al", "P": "P", "PO4": "P",
    "SO4": "S(6)", "H2S": "S(-2)", "HS": "S(-2)", "sulfide": "S(-2)",
    "DIC": "C(4)", "CH4": "C(-4)",
    "Alk": "Alkalinity", "alkalinity": "Alkalinity", "Alkalinity": "Alkalinity",
    "NH4": "N(-3)", "NO3": "N(5)", "NO2": "N(3)",
    "Fe": "Fe(2)", "Fe2": "Fe(2)", "Fe3": "Fe(3)",
    "Mn": "Mn(2)", "Mn2": "Mn(2)",
}

DEFAULT_MINERALS = ("Calcite", "Aragonite", "Dolomite", "Gypsum")
DEFAULT_GASES = ("CO2(g)",)
MISSING = -999.0  # PHREEQC prints -999.999 for an undefined saturation index


def database_path(name: str = "phreeqc.dat") -> str:
    """Return the full path of a PHREEQC database.

    `name` is either a path to a file or the name of a database shipped with
    phreeqpython (phreeqc.dat, pitzer.dat, vitens.dat, wateq4f_PWN.dat).
    """
    if os.path.isfile(name):
        return os.path.abspath(name)
    import phreeqpython

    folder = os.path.join(os.path.dirname(phreeqpython.__file__), "database")
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Database '{name}' not found. Available: {sorted(os.listdir(folder))}. "
            "Pass a full path to use another PHREEQC database (for example llnl.dat)."
        )
    return path


class PhreeqcRunner:
    """Small wrapper around IPhreeqc that returns selected output as a DataFrame."""

    def __init__(self, database: str = "phreeqc.dat"):
        from phreeqpy.iphreeqc.phreeqc_dll import IPhreeqc

        self.database = database_path(database)
        self._ip = IPhreeqc()
        self._ip.load_database(self.database)

    def run(self, text: str) -> pd.DataFrame:
        """Run a PHREEQC input string. Raises RuntimeError with the PHREEQC message."""
        try:
            self._ip.run_string(text)
        except Exception as exc:  # phreeqpy raises a bare Exception
            raise RuntimeError(f"PHREEQC error:\n{exc}") from None
        rows = self._ip.get_selected_output_array()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows[1:], columns=rows[0])


def _fmt(value) -> str:
    return f"{float(value):.10g}"


def solution_block(
    number: int | str,
    composition: Mapping[str, float],
    *,
    units: str = "mmol/kgw",
    pH: float = 7.0,
    pe: float = 4.0,
    temp_C: float = 25.0,
    pressure_atm: float | None = None,
    density: float | None = None,
    charge_balance: str | None = None,
    alkalinity_as: str = "",
) -> str:
    """Build a PHREEQC SOLUTION block.

    composition maps PHREEQC names (Ca, S(6), Alkalinity, C(4) ...) to
    concentrations in `units`. Entries that are NaN are skipped. A value may
    also be a string, which is written verbatim (for example "1 CO2(g) -3.4").
    `charge_balance` names one element (or "pH") that PHREEQC adjusts to reach
    electroneutrality.
    """
    lines = [f"SOLUTION {number}", f"    units {units}", f"    temp {_fmt(temp_C)}"]
    lines.append(f"    pH {_fmt(pH)}" + (" charge" if charge_balance == "pH" else ""))
    lines.append(f"    pe {_fmt(pe)}")
    if pressure_atm is not None and np.isfinite(pressure_atm):
        lines.append(f"    pressure {_fmt(pressure_atm)}")
    if density is not None:
        lines.append(f"    density {_fmt(density)}")
    for name, value in composition.items():
        if isinstance(value, str):
            lines.append(f"    {name} {value}")
            continue
        if value is None or not np.isfinite(value):
            continue
        entry = f"    {name} {_fmt(value)}"
        if name == "Alkalinity" and alkalinity_as:
            entry += f" as {alkalinity_as}"
        if charge_balance == name:
            entry += " charge"
        lines.append(entry)
    return "\n".join(lines) + "\n"


def selected_output_block(
    totals: Iterable[str] = (),
    minerals: Iterable[str] = (),
    gases: Iterable[str] = (),
    activities: Iterable[str] = (),
    molalities: Iterable[str] = (),
    *,
    extra: str = "",
) -> str:
    """Build a SELECTED_OUTPUT block with the standard set of columns."""
    lines = [
        "SELECTED_OUTPUT 1",
        "    -reset false",
        "    -state true",
        "    -solution true",
        "    -distance true",
        "    -time true",
        "    -pH true",
        "    -pe true",
        "    -temperature true",
        "    -alkalinity true",
        "    -ionic_strength true",
        "    -charge_balance true",
        "    -percent_error true",
    ]
    totals, minerals, gases = list(totals), list(minerals), list(gases)
    activities, molalities = list(activities), list(molalities)
    if totals:
        lines.append("    -totals " + " ".join(totals))
    if minerals or gases:
        lines.append("    -saturation_indices " + " ".join(minerals + gases))
    if activities:
        lines.append("    -activities " + " ".join(activities))
    if molalities:
        lines.append("    -molalities " + " ".join(molalities))
    if extra:
        lines.append(extra.rstrip())
    return "\n".join(lines) + "\n"


def tidy_selected_output(
    out: pd.DataFrame,
    totals: Sequence[str],
    minerals: Sequence[str],
    gases: Sequence[str],
) -> pd.DataFrame:
    """Rename PHREEQC selected-output columns to plain names.

    Totals become `<name>_molkgw`, saturation indices `SI_<mineral>`, gases
    `log_p<gas>` (log10 of fugacity in atm), activities `la_<species>` (log10)
    and molalities `m_<species>` (mol/kgw).
    """
    rename = {
        "mu": "ionic_strength", "pct_err": "charge_error_pct",
        "charge(eq)": "charge_eq", "Alk(eq/kgw)": "alkalinity_eqkgw",
        "temp(C)": "temp_C", "dist_x": "depth_m", "time": "time_s",
    }
    for t in totals:
        rename[f"{t}(mol/kgw)"] = f"{t}_molkgw"
    for m in minerals:
        rename[f"si_{m}"] = f"SI_{m}"
    for g in gases:
        rename[f"si_{g}"] = "log_p" + g.replace("(g)", "")
    for col in out.columns:
        if col.startswith("la_") or col.startswith("m_"):
            rename[col] = col.replace("(mol/kgw)", "")
    out = out.rename(columns=rename)
    for col in out.columns:
        if col.startswith("SI_") or col.startswith("log_p"):
            vals = pd.to_numeric(out[col], errors="coerce")
            out[col] = vals.where(vals > MISSING)
        if col.startswith("la_"):
            vals = pd.to_numeric(out[col], errors="coerce")
            out[col] = vals.where(vals > MISSING)
    return out


def map_columns(profile: pd.DataFrame, column_map: Mapping[str, str] | None,
                skip: Iterable[str]) -> dict[str, str]:
    """Return {csv column: PHREEQC name} for the columns present in the profile."""
    full = dict(DEFAULT_COLUMN_MAP)
    if column_map:
        full.update(column_map)
    skip = set(skip)
    used, targets = {}, {}
    for col in profile.columns:
        if col in skip or col not in full:
            continue
        target = full[col]
        if target in targets:
            raise ValueError(
                f"Columns '{targets[target]}' and '{col}' both map to PHREEQC '{target}'."
            )
        targets[target] = col
        used[col] = target
    return used


def speciate_profile(
    profile: pd.DataFrame,
    *,
    depth_col: str = "depth_m",
    ph_col: str = "pH",
    temp_col: str | None = "temp_C",
    pe_col: str | None = "pe",
    pressure_col: str | None = "pressure_atm",
    units: str = "mmol/kgw",
    density: float | None = None,
    column_map: Mapping[str, str] | None = None,
    database: str = "phreeqc.dat",
    minerals: Sequence[str] = DEFAULT_MINERALS,
    gases: Sequence[str] = DEFAULT_GASES,
    activities: Sequence[str] = (),
    molalities: Sequence[str] = (),
    default_temp_C: float = 25.0,
    default_pe: float = 4.0,
    charge_balance: str | None = None,
    alkalinity_as: str = "",
) -> pd.DataFrame:
    """Speciate every sample of a depth profile with PHREEQC.

    Parameters
    ----------
    profile : one row per sample. Needs `depth_col`, `ph_col` and solute
        columns. Solute columns are recognised through DEFAULT_COLUMN_MAP
        (Ca, Mg, Na, K, Cl, SO4, Alk, DIC, NH4, H2S, Fe, Mn ...) or through
        `column_map` ({csv column: PHREEQC name}). Unrecognised columns are
        carried through to the output unchanged.
    units : PHREEQC concentration units for all solute columns
        ("mmol/kgw", "umol/kgw", "mmol/L", "mg/L", "ppm" ...). Volume-based
        units need `density` (kg/L) for an exact conversion at high salinity.
        Alkalinity is read in the same units (as equivalents).
    database : "phreeqc.dat" (ion association, valid to about seawater ionic
        strength) or "pitzer.dat" (brines, major ions only, no redox), or a path.
    charge_balance : optional element name (or "pH") adjusted to remove the
        charge imbalance. Default None reports the imbalance and changes nothing.

    Returns
    -------
    DataFrame with the input columns plus pH, pe, ionic strength, charge
    error (%), alkalinity, totals (mol/kgw), saturation indices and log pCO2.
    """
    if depth_col not in profile.columns:
        raise KeyError(f"Depth column '{depth_col}' not in profile.")
    if ph_col not in profile.columns:
        raise KeyError(f"pH column '{ph_col}' not in profile.")
    meta = {depth_col, ph_col, temp_col, pe_col, pressure_col}
    used = map_columns(profile, column_map, meta)
    if not used:
        raise ValueError("No solute columns recognised. Pass column_map.")

    runner = PhreeqcRunner(database)
    totals = [t for t in used.values() if t != "Alkalinity"]
    if "Alkalinity" in used.values() and "C(4)" not in totals:
        totals.append("C(4)")
    text = []
    for i, (_, row) in enumerate(profile.iterrows(), start=1):
        comp = {target: float(row[col]) for col, target in used.items()}
        def get(col, default):
            if col and col in profile.columns and np.isfinite(row[col]):
                return float(row[col])
            return default
        text.append(solution_block(
            i, comp, units=units, pH=float(row[ph_col]),
            pe=get(pe_col, default_pe), temp_C=get(temp_col, default_temp_C),
            pressure_atm=get(pressure_col, None), density=density,
            charge_balance=charge_balance, alkalinity_as=alkalinity_as,
        ))
    text.append(selected_output_block(totals, minerals, gases, activities, molalities))
    text.append("END\n")
    out = runner.run("".join(text))
    out = out[out["state"] == "i_soln"].reset_index(drop=True)
    if len(out) != len(profile):
        raise RuntimeError("PHREEQC returned a different number of solutions than samples.")
    out = tidy_selected_output(out, totals, minerals, gases)
    out = out.drop(columns=["state", "soln", "depth_m", "time_s"], errors="ignore")

    result = profile.reset_index(drop=True).copy()
    for col in out.columns:
        name = col if col not in result.columns or col in (ph_col, pe_col, temp_col) else col + "_model"
        result[name] = out[col].values
    result.attrs["database"] = os.path.basename(runner.database)
    result.attrs["totals"] = totals
    result.attrs["minerals"] = list(minerals)
    return result
