"""Reaktoro backend (Leal et al., 2017). Optional. Reaktoro installs with conda only.

STATUS: written against the Reaktoro 2 API but NOT run by the author of this
package (Reaktoro could not be installed in the build environment). Run
`pytest tests/test_reaktoro.py` after installing to check it.

The default uses the SUPCRTBL database with the Pitzer activity model, so it
is independent of both the PHREEQC databases and the EQ3/6 WORM database.
Redox-sensitive totals in reduced form (sulfide, methane, ammonium, Fe(2),
Mn(2)) are left out, because Reaktoro would bring them to redox equilibrium
with sulfate and bicarbonate.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

# PHREEQC total -> (aqueous species used to add the total, element symbol)
RKT_SPECIES = {
    "Ca": ("Ca+2", "Ca"), "Mg": ("Mg+2", "Mg"), "Na": ("Na+", "Na"), "K": ("K+", "K"),
    "Sr": ("Sr+2", "Sr"), "Ba": ("Ba+2", "Ba"), "Li": ("Li+", "Li"),
    "Cl": ("Cl-", "Cl"), "Br": ("Br-", "Br"), "F": ("F-", "F"),
    "Si": ("SiO2(aq)", "Si"), "S(6)": ("SO4-2", "S"), "C(4)": ("HCO3-", "C"),
}
REDUCED = ("S(-2)", "C(-4)", "N(-3)", "Fe(2)", "Mn(2)")


def available() -> bool:
    try:
        import reaktoro  # noqa: F401
        return True
    except ImportError:
        return False


def speciate_profile_reaktoro(
    speciated: pd.DataFrame,
    *,
    minerals: Sequence[str] = ("Calcite", "Aragonite", "Dolomite", "Gypsum"),
    depth_col: str = "depth_m",
    ph_col: str = "pH",
    temp_col: str = "temp_C",
    pressure_col: str = "pressure_atm",
    database: str = "supcrtbl",
    activity_model: str = "pitzer",
) -> pd.DataFrame:
    """Speciate a profile with Reaktoro at fixed temperature, pressure and pH.

    `speciated` is the output of `speciate_profile`. `database` is a SUPCRT
    database name ("supcrtbl", "supcrt16") or a PHREEQC database name ending
    in ".dat" ("phreeqc.dat", "pitzer.dat"). `activity_model` is "pitzer",
    "hkf", "phreeqc" or "davies".
    """
    import reaktoro as rkt

    totals = [c[:-7] for c in speciated.columns if c.endswith("_molkgw")]
    skipped = [t for t in totals if t not in RKT_SPECIES]
    totals = [t for t in totals if t in RKT_SPECIES
              and np.nanmax(speciated[f"{t}_molkgw"].to_numpy(float)) > 0]

    is_phreeqc = database.endswith(".dat")
    db = rkt.PhreeqcDatabase(database) if is_phreeqc else rkt.SupcrtDatabase(database)
    elements = "H O " + " ".join(sorted({RKT_SPECIES[t][1] for t in totals}))
    solution = rkt.AqueousPhase(rkt.speciate(elements))
    models = {
        "pitzer": lambda: rkt.ActivityModelPitzer(),
        "hkf": lambda: rkt.ActivityModelHKF(),
        "davies": lambda: rkt.ActivityModelDavies(),
        "phreeqc": lambda: rkt.ActivityModelPhreeqc(db),
    }
    solution.set(models[activity_model]())
    system = rkt.ChemicalSystem(db, solution)
    present = {s.name() for s in system.species()}

    specs = rkt.EquilibriumSpecs(system)
    specs.temperature()
    specs.pressure()
    specs.pH()
    solver = rkt.EquilibriumSolver(specs)

    rows = []
    for _, row in speciated.iterrows():
        T = float(row[temp_col]) if temp_col in speciated.columns else 25.0
        P = 1.0
        if pressure_col in speciated.columns and np.isfinite(row[pressure_col]):
            P = float(row[pressure_col])
        state = rkt.ChemicalState(system)
        state.temperature(T, "celsius")
        state.pressure(P, "atm")
        state.set("H2O(aq)" if "H2O(aq)" in present else "H2O", 1.0, "kg")
        for t in totals:
            name = RKT_SPECIES[t][0]
            if name not in present and name == "SiO2(aq)":
                name = "SiO2"
            state.set(name, float(row[f"{t}_molkgw"]), "mol")
        cond = rkt.EquilibriumConditions(specs)
        cond.temperature(T, "celsius")
        cond.pressure(P, "atm")
        cond.pH(float(row[ph_col]))
        result = solver.solve(state, cond)
        aprops = rkt.AqueousProps(state)
        rec = {depth_col: row[depth_col], "pH": float(aprops.pH()),
               "ionic_strength": float(aprops.ionicStrength()),
               "converged": bool(result.succeeded())}
        for m in minerals:
            try:
                rec[f"SI_{m}"] = float(aprops.saturationIndex(m))
            except Exception:
                rec[f"SI_{m}"] = np.nan
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.attrs["skipped_totals"] = skipped
    out.attrs["database"] = f"{database} (Reaktoro, {activity_model})"
    return out
