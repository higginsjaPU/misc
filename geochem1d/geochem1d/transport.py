"""1D reactive transport in a soil or sediment column with PHREEQC TRANSPORT.

The column is a row of equal cells. Cell 1 is the top (soil surface or
sediment-water interface). Transport is by diffusion, with optional advection
and dispersion. Reactions are equilibrium with listed minerals plus any
PHREEQC blocks passed through `extra_blocks` (KINETICS, RATES, EXCHANGE,
SURFACE ...).

What this does not do (PHREEQC limits): burial and compaction, depth-dependent
advection, bioturbation, bioirrigation and unsaturated flow. Porosity can vary
by cell only in multicomponent mode.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .phreeqc import (DEFAULT_GASES, DEFAULT_MINERALS, PhreeqcRunner, map_columns,
                      selected_output_block, solution_block, tidy_selected_output)

_META = ("pH", "pe", "temp_C", "pressure_atm")


def _split(solution: Mapping[str, float]):
    comp = {k: v for k, v in solution.items() if k not in _META}
    meta = {k: solution[k] for k in _META if k in solution and solution[k] is not None}
    return comp, meta


def _block(number, solution, units, density):
    comp, meta = _split(solution)
    return solution_block(
        number, comp, units=units, pH=meta.get("pH", 7.0), pe=meta.get("pe", 4.0),
        temp_C=meta.get("temp_C", 25.0), pressure_atm=meta.get("pressure_atm"),
        density=density,
    )


def profile_to_cells(profile: pd.DataFrame, midpoints: np.ndarray, *,
                     depth_col="depth_m", ph_col="pH", temp_col="temp_C",
                     pe_col="pe", column_map=None) -> list[dict]:
    """Interpolate a measured profile linearly onto cell midpoints.

    Values above the shallowest and below the deepest sample are held constant.
    Returns one solution dict per cell with PHREEQC names as keys.
    """
    prof = profile.sort_values(depth_col)
    z = prof[depth_col].to_numpy(float)
    used = map_columns(prof, column_map, {depth_col, ph_col, temp_col, pe_col})
    cols = {ph_col: "pH"}
    if temp_col in prof.columns:
        cols[temp_col] = "temp_C"
    if pe_col in prof.columns:
        cols[pe_col] = "pe"
    cols.update(used)
    cells = [dict() for _ in midpoints]
    for col, target in cols.items():
        y = prof[col].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() == 0:
            continue
        vals = np.interp(midpoints, z[ok], y[ok])
        for cell, v in zip(cells, vals):
            cell[target] = float(v)
    return cells


def run_column(
    initial,
    top: Mapping[str, float],
    *,
    n_cells: int,
    cell_length_m: float,
    total_time_s: float,
    n_outputs: int = 5,
    units: str = "mmol/kgw",
    density: float | None = None,
    velocity_m_s: float = 0.0,
    diffusion_coefficient_m2_s: float = 1.0e-9,
    dispersivity_m: float = 0.0,
    bottom: str = "closed",
    bottom_solution: Mapping[str, float] | None = None,
    multicomponent: bool = False,
    porosity: float | Sequence[float] = 0.5,
    tortuosity_exponent: float = 1.0,
    equilibrium_phases: Mapping[str, Sequence[float]] | None = None,
    extra_blocks: str = "",
    database: str = "phreeqc.dat",
    totals: Sequence[str] | None = None,
    minerals: Sequence[str] = DEFAULT_MINERALS,
    gases: Sequence[str] = DEFAULT_GASES,
    activities: Sequence[str] = (),
    molalities: Sequence[str] = (),
    selected_output_extra: str = "",
    profile_kwargs: Mapping | None = None,
    return_input: bool = False,
):
    """Run a 1D column and return concentrations by depth and time.

    Parameters
    ----------
    initial : starting pore water. One dict (uniform column), a list of dicts
        (one per cell) or a DataFrame profile (interpolated onto the cells, see
        `profile_to_cells`; `profile_kwargs` passes column names). Dict keys are
        PHREEQC names (Ca, S(6), C(4), Alkalinity ...) plus pH, pe, temp_C.
    top : solution held constant above cell 1 (overlying water, rain, irrigation).
    velocity_m_s : pore water velocity. Positive is downward (top to bottom),
        negative is upward, zero is diffusion only. With advection PHREEQC moves
        water one cell per step, so the step is cell_length / |velocity|.
    diffusion_coefficient_m2_s : pore water (effective) diffusion coefficient
        used for all solutes when multicomponent=False. This value should
        already include tortuosity.
    multicomponent : if True, each species diffuses with its own tracer
        coefficient Dw from the database, corrected for temperature, and
        Dp = Dw * porosity**tortuosity_exponent (Appelo and Wersin, 2007).
        The database must hold -dw values (phreeqc.dat and pitzer.dat do).
    bottom : "closed" (no flux), "constant" (needs `bottom_solution`) or
        "flux". For diffusion-only runs PHREEQC treats "flux" as closed.
    equilibrium_phases : {mineral: (target SI, initial moles per kg water)},
        applied to all cells. Moles of 0 lets a phase precipitate only.
    extra_blocks : raw PHREEQC text placed at the top of the input. Number the blocks
        "1-<n_cells>" to apply them to every cell.

    Returns
    -------
    DataFrame with one row per cell and output time: time_s, time_yr, cell,
    depth_m, pH, pe, totals (mol/kgw), saturation indices and log pCO2.
    The first block (time 0) is the initial state.
    """
    if n_cells < 2:
        raise ValueError("n_cells must be at least 2.")
    if bottom not in ("closed", "constant", "flux"):
        raise ValueError("bottom must be 'closed', 'constant' or 'flux'.")
    if bottom == "constant" and bottom_solution is None:
        raise ValueError("bottom='constant' needs bottom_solution.")
    midpoints = (np.arange(n_cells) + 0.5) * cell_length_m

    if isinstance(initial, pd.DataFrame):
        cells = profile_to_cells(initial, midpoints, **dict(profile_kwargs or {}))
    elif isinstance(initial, Mapping):
        cells = [dict(initial)] * n_cells
    else:
        cells = list(initial)
        if len(cells) != n_cells:
            raise ValueError("initial must hold one solution per cell.")

    upward = velocity_m_s < 0
    text = []
    if extra_blocks:  # first, so that species defined here can be used in solutions
        text.append(extra_blocks.strip() + "\n")
    # PHREEQC advects from cell 1 to n ("forward") or n to 1 ("back"). The
    # inflow solution is 0 for forward flow and n+1 for backward flow.
    text.append(_block(0, top, units, density))
    if all(c is cells[0] for c in cells):
        text.append(_block(f"1-{n_cells}", cells[0], units, density))
    else:
        for i, c in enumerate(cells, start=1):
            text.append(_block(i, c, units, density))
    if bottom_solution is not None:
        text.append(_block(n_cells + 1, bottom_solution, units, density))
    elif upward:
        raise ValueError("Upward flow needs bottom_solution (the inflowing water).")

    if equilibrium_phases:
        text.append(f"EQUILIBRIUM_PHASES 1-{n_cells}\n")
        for name, (si, moles) in equilibrium_phases.items():
            text.append(f"    {name} {si:g} {moles:g}\n")
    if totals is None:
        names = set()
        for sol in [top, *cells] + ([bottom_solution] if bottom_solution else []):
            names.update(_split(sol)[0])
        names.discard("Alkalinity")
        totals = sorted(names)
        if "C(4)" not in totals and any("Alkalinity" in s for s in [top, *cells]):
            totals.append("C(4)")
    totals = list(totals)

    if velocity_m_s == 0:
        direction = "diffusion_only"
        shifts = int(n_outputs)
        time_step = total_time_s / shifts
        punch = 1
    else:
        direction = "back" if upward else "forward"
        time_step = cell_length_m / abs(velocity_m_s)
        shifts = int(round(total_time_s / time_step))
        if shifts < 1:
            raise ValueError(
                "total_time_s is shorter than one advective step "
                f"({time_step:.3g} s). Use smaller cells or a longer run."
            )
        punch = max(1, shifts // int(n_outputs))

    top_bc = "constant"
    bot_bc = bottom
    if direction == "forward" and bottom == "closed":
        bot_bc = "flux"  # water must leave the column
    if direction == "back":
        top_bc, bot_bc = "flux", "flux" if bottom != "constant" else "constant"

    text.append(selected_output_block(totals, minerals, gases, activities, molalities,
                                      extra=selected_output_extra))
    text.append("END\n")  # initial state is written here
    t = ["TRANSPORT", f"    -cells {n_cells}", f"    -shifts {shifts}",
         f"    -time_step {time_step:.10g}", f"    -flow_direction {direction}",
         f"    -boundary_conditions {top_bc} {bot_bc}",
         f"    -lengths {n_cells}*{cell_length_m:.10g}",
         f"    -dispersivities {n_cells}*{dispersivity_m:.10g}",
         f"    -diffusion_coefficient {diffusion_coefficient_m2_s:.10g}",
         f"    -punch_cells 1-{n_cells}", f"    -punch_frequency {punch}",
         "    -print_frequency 1000000"]
    if multicomponent:
        por = np.atleast_1d(np.asarray(porosity, float))
        t.append(f"    -multi_d true {diffusion_coefficient_m2_s:.10g} "
                 f"{por[0]:.6g} 0.0 {tortuosity_exponent:.6g}")
        if por.size > 1:
            if por.size != n_cells:
                raise ValueError("porosity must be a scalar or one value per cell.")
            t.append("    -porosities " + " ".join(f"{p:.6g}" for p in por))
    text.append("\n".join(t) + "\nEND\n")
    script = "".join(text)

    out = PhreeqcRunner(database).run(script)
    out = tidy_selected_output(out, totals, minerals, gases)
    # PHREEQC writes the starting state itself as "transp" rows at time 0
    tr = out[out["state"] == "transp"].copy()
    res = tr[tr["soln"].between(1, n_cells)].reset_index(drop=True)
    res = res.rename(columns={"soln": "cell"}).drop(columns=["state"])
    res["cell"] = res["cell"].astype(int)
    res.insert(1, "time_yr", res["time_s"] / 3.15576e7)
    first = ["time_s", "time_yr", "cell", "depth_m"]
    res = res[first + [c for c in res.columns if c not in first]]
    res.attrs["phreeqc_input"] = script
    return (res, script) if return_input else res
