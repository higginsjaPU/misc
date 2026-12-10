"""Early diagenesis in a compacting sediment column (burial, compaction,
diffusion, advection, bioturbation, irrigation) with PHREEQC chemistry.

Equations (Berner, 1980; Boudreau, 1997), depth z positive downward from the
sediment-water interface:

  solutes   phi dC/dt = d/dz( phi Ds dC/dz ) - q dC/dz + phi a (C_top - C) + phi R
  solids    (1 - phi) dB/dt = -Fs dB/dz + d/dz( (1 - phi) Db dB/dz ) + (1 - phi) R

  C    solute per kg pore water        B   solid component per kg dry solid
  phi  porosity, fixed in time (steady-state compaction)
  Ds   D0 / theta2, with theta2 = 1 - ln(phi**2)  (Boudreau, 1996)
  Fs   (1 - phi_inf) w_inf, the solid volume flux, constant with depth
  q    phi_inf w_inf + q_ext, the pore water volume flux, constant with depth
  a    irrigation rate         Db  bioturbation coefficient

The solids therefore move down at w(z) = Fs / (1 - phi) and the pore water at
q / phi. Both slow down relative to the interface as the sediment compacts.

Method: symmetric operator splitting (Strang, 1968). Each time step moves the solutes and
solids for half a step with an implicit (backward Euler, upwind) finite-volume
scheme, lets PHREEQC react every cell for the full step (kinetics plus
equilibrium), then moves them for the second half step.
Solutes are moved as element totals plus total H, total O and charge balance.

Limits
  - One diffusion coefficient for all solutes. Species-specific coefficients
    would need the charge balance to be moved consistently and are not done.
  - Porosity does not respond to dissolution or precipitation.
  - Redox equilibrium among dissolved species (as in PHREEQC).
  - Transport is first order in space (upwind) and time. Check a result by
    repeating the run with twice the cells and twice the steps.
  - Temperature is fixed per cell (taken from the initial pore water).
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

from .phreeqc import (DEFAULT_GASES, DEFAULT_MINERALS, PhreeqcRunner, selected_output_block,
                      tidy_selected_output)
from .transport import _block, profile_to_cells

YEAR = 3.15576e7


def make_grid(depth_m: float, n_cells: int, stretch: float = 1.0) -> np.ndarray:
    """Cell thicknesses for a column. stretch > 1 makes each cell that factor
    thicker than the one above (fine cells near the interface)."""
    f = stretch ** np.arange(n_cells)
    return depth_m * f / f.sum()


def porosity_exponential(phi0: float, phi_inf: float, efold_m: float) -> Callable:
    """phi(z) = phi_inf + (phi0 - phi_inf) exp(-z / efold_m)."""
    return lambda z: phi_inf + (phi0 - phi_inf) * np.exp(-np.asarray(z, float) / efold_m)


def tortuosity2(phi):
    """Tortuosity squared, 1 - ln(phi**2) (Boudreau, 1996)."""
    return 1.0 - np.log(np.asarray(phi, float) ** 2)


def _as_function(value) -> Callable:
    if callable(value):
        return value
    return lambda z: np.full_like(np.asarray(z, float), float(value))


def _per_cell(value, n, default):
    if value is None:
        value = default
    arr = np.asarray(value, float)
    return np.full(n, float(arr)) if arr.ndim == 0 else arr.astype(float)


def _fmt(v):
    return f"{float(v):.17g}"


def _tridiag_solve(lower, diag, upper, rhs):
    n = len(diag)
    ab = np.zeros((3, n))
    ab[0, 1:] = upper[:-1]
    ab[1] = diag
    ab[2, :-1] = lower[1:]
    return solve_banded((1, 1), ab, rhs)


def run_diagenesis(
    initial,
    top: Mapping[str, float],
    *,
    thickness_m: Sequence[float],
    total_time_yr: float,
    n_steps: int,
    sedimentation_rate_m_yr: float,
    porosity=0.7,
    porewater_flux_m_yr: float = 0.0,
    d0_m2_s: float = 1.0e-9,
    use_tortuosity: bool = True,
    grain_density_kg_m3: float = 2650.0,
    water_kg_per_m3_porewater: float = 1000.0,
    kinetics: Mapping[str, Mapping] | None = None,
    equilibrium_phases: Mapping[str, Mapping] | None = None,
    bioturbation_m2_yr=0.0,
    irrigation_per_yr=0.0,
    bottom_solution: Mapping[str, float] | None = None,
    n_outputs: int = 5,
    units: str = "mmol/kgw",
    density: float | None = None,
    database: str = "phreeqc.dat",
    extra_blocks: str = "",
    totals: Sequence[str] = (),
    minerals: Sequence[str] = DEFAULT_MINERALS,
    gases: Sequence[str] = DEFAULT_GASES,
    activities: Sequence[str] = (),
    molalities: Sequence[str] = (),
    profile_kwargs: Mapping | None = None,
) -> pd.DataFrame:
    """Run the column forward in time and return profiles at the output times.

    Parameters
    ----------
    initial : starting pore water: one dict, one dict per cell, or a DataFrame
        profile (interpolated to the cell centres). Keys are PHREEQC names.
    top : bottom water, held at the sediment-water interface.
    thickness_m : cell thicknesses from the top down (see `make_grid`).
    n_steps : number of time steps. The splitting error falls as 1 / n_steps.
    sedimentation_rate_m_yr : burial velocity of solids at depth (w_inf),
        where porosity has reached its deep value.
    porosity : a number or a function of depth (see `porosity_exponential`).
        The deep value is taken at the base of the column.
    porewater_flux_m_yr : pore water volume flux added to the burial flux.
        Positive is downward. Upward flow (negative total flux) needs
        `bottom_solution`.
    d0_m2_s : free-solution diffusion coefficient used for all solutes.
    kinetics : {reactant: {"formula": "CH2O 1", "parms": [...],
        "deposited": mol per kg dry solid arriving at the interface,
        "initial": mol per kg dry solid at time 0 (number or one per cell,
        default equal to "deposited"), "options": extra PHREEQC lines}}.
        The rate laws go in `extra_blocks` (RATES). Rates see M in mol per
        kg water of the cell and TIME in seconds.
    equilibrium_phases : {phase: {"si": 0.0, "deposited": ..., "initial": ...}}
        in the same units.
    bioturbation_m2_yr, irrigation_per_yr : numbers or functions of depth.
    bottom_solution : pore water below the column. If given, it is a fixed
        concentration at the base. If not, the base has no diffusive flux.

    Returns
    -------
    DataFrame, one row per cell and output time: time_yr, cell, depth_m,
    porosity, pH, pe, totals (mol/kgw), saturation indices, and for every
    solid `<name>_molkg` (mol per kg dry solid). The metadata in `.attrs`
    holds the burial velocities and the transport settings.
    """
    dz = np.asarray(thickness_m, float)
    n = dz.size
    if n < 3:
        raise ValueError("Need at least 3 cells.")
    faces = np.concatenate([[0.0], np.cumsum(dz)])
    zc = 0.5 * (faces[:-1] + faces[1:])
    phi_f = _as_function(porosity)
    phi = phi_f(zc)
    phi_face = phi_f(faces)
    phi_inf = float(phi_face[-1])
    if np.any(phi <= 0) or np.any(phi >= 1):
        raise ValueError("Porosity must lie between 0 and 1.")
    kinetics = dict(kinetics or {})
    equilibrium_phases = dict(equilibrium_phases or {})

    # volume fluxes (m3 per m2 per yr), constant with depth
    Fs = (1.0 - phi_inf) * sedimentation_rate_m_yr
    q = phi_inf * sedimentation_rate_m_yr + porewater_flux_m_yr
    if q < 0 and bottom_solution is None:
        raise ValueError("Upward pore water flow needs bottom_solution.")
    w_solid = Fs / (1.0 - phi)
    dt = total_time_yr / n_steps
    dth = 0.5 * dt                            # transport is applied in two half steps

    # ---- solute transport matrix (A c_new = c_old + sources) -------------
    D0 = d0_m2_s * YEAR
    Dface = D0 / (tortuosity2(phi_face) if use_tortuosity else 1.0)
    dist = np.empty(n + 1)
    dist[0] = 0.5 * dz[0]
    dist[1:-1] = 0.5 * (dz[:-1] + dz[1:])
    dist[-1] = 0.5 * dz[-1]
    cond = phi_face * Dface / dist            # diffusive conductance per face
    if bottom_solution is None:
        cond[-1] = 0.0
    qp, qm = max(q, 0.0), min(q, 0.0)         # downward and upward parts
    alpha = _as_function(irrigation_per_yr)(zc)
    store = phi * dz
    lower = np.zeros(n); upper = np.zeros(n); diag = np.zeros(n)
    top_coef = np.zeros(n); bot_coef = np.zeros(n)
    for i in range(n):
        up = cond[i] + qp                     # exchange with the cell above
        dn = cond[i + 1] - qm                 # exchange with the cell below
        out = cond[i] - qm + cond[i + 1] + qp + store[i] * alpha[i]
        diag[i] = store[i] / dth + out
        if i > 0:
            lower[i] = -up
        else:
            top_coef[i] += up
        if i < n - 1:
            upper[i] = -dn
        else:
            bot_coef[i] += dn
        top_coef[i] += store[i] * alpha[i]
    # ---- solid transport matrix -----------------------------------------
    rho_s, rho_w = grain_density_kg_m3, water_kg_per_m3_porewater
    Db_face = _as_function(bioturbation_m2_yr)(faces)
    scond = (1.0 - phi_face) * Db_face / dist
    scond[0] = 0.0
    scond[-1] = 0.0
    sstore = (1.0 - phi) * dz
    slower = np.zeros(n); supper = np.zeros(n); sdiag = np.zeros(n)
    for i in range(n):
        sdiag[i] = sstore[i] / dth + Fs + scond[i] + scond[i + 1]
        if i > 0:
            slower[i] = -(Fs + scond[i])
        if i < n - 1:
            supper[i] = -scond[i + 1]
    to_m = rho_s * (1.0 - phi) / (phi * rho_w)   # mol/kg solid -> mol/kgw

    # ---- initial PHREEQC state ------------------------------------------
    if isinstance(initial, pd.DataFrame):
        cells = profile_to_cells(initial, zc, **dict(profile_kwargs or {}))
    elif isinstance(initial, Mapping):
        cells = [dict(initial)] * n
    else:
        cells = list(initial)
        if len(cells) != n:
            raise ValueError("initial must hold one solution per cell.")

    solids = {}
    for name, spec in kinetics.items():
        solids[name] = _per_cell(spec.get("initial"), n, spec.get("deposited", 0.0))
    for name, spec in equilibrium_phases.items():
        solids[name] = _per_cell(spec.get("initial"), n, spec.get("deposited", 0.0))
    deposited = {name: float(spec.get("deposited", 0.0))
                 for name, spec in {**kinetics, **equilibrium_phases}.items()}

    def solids_text(state):
        lines = []
        for i in range(n):
            if kinetics:
                lines.append(f"KINETICS {i + 1}")
                for name, spec in kinetics.items():
                    m = max(state[name][i] * to_m[i], 0.0)
                    lines.append(name)
                    lines.append(f"    -formula {spec['formula']}")
                    lines.append(f"    -m {_fmt(m)}")
                    lines.append(f"    -m0 {_fmt(m)}")
                    if spec.get("parms") is not None:
                        lines.append("    -parms " + " ".join(_fmt(p) for p in spec["parms"]))
                    if spec.get("options"):
                        lines.append("    " + spec["options"].strip())
            if equilibrium_phases:
                lines.append(f"EQUILIBRIUM_PHASES {i + 1}")
                for name, spec in equilibrium_phases.items():
                    m = max(state[name][i] * to_m[i], 0.0)
                    lines.append(f"    {name} {spec.get('si', 0.0):g} {_fmt(m)}")
        return "\n".join(lines) + "\n" if lines else ""

    runner = PhreeqcRunner(database)
    text = [extra_blocks.strip() + "\n" if extra_blocks else ""]
    text.append(_block(0, top, units, density))
    for i, c in enumerate(cells, start=1):
        text.append(_block(i, c, units, density))
    if bottom_solution is not None:
        text.append(_block(n + 1, bottom_solution, units, density))
    text.append(solids_text(solids))
    text.append("END\n")
    runner.run("".join(text))
    comps = [c for c in runner._ip.get_component_list() if c not in ("H", "O", "Charge")]

    extra = ""
    if kinetics:
        extra += "    -kinetic_reactants " + " ".join(kinetics) + "\n"
    if equilibrium_phases:
        extra += "    -equilibrium_phases " + " ".join(equilibrium_phases) + "\n"
    heads = ["comp_H", "comp_O", "comp_cb"] + [f"comp_{c}" for c in comps]
    punch = ['TOTMOLE("H")', 'TOTMOLE("O")', "CHARGE_BALANCE"] + [f'TOTMOLE("{c}")' for c in comps]
    so = selected_output_block(totals, minerals, gases, activities, molalities, extra=extra.rstrip())
    so += "USER_PUNCH 1\n    -headings " + " ".join(heads) + "\n"
    for j in range(0, len(punch), 6):
        so += f"    {10 * (j // 6 + 1)} PUNCH " + ", ".join(punch[j:j + 6]) + "\n"
    cell_range = f"0-{n + 1}" if bottom_solution is not None else f"0-{n}"
    # time 0: speciate the boundary waters and bring the cells to equilibrium
    out0 = runner.run(so + f"RUN_CELLS\n    -cells {cell_range}\n    -time_step 0\nEND\n")

    def rows_for(out, lo, hi):
        sub = out[out["soln"].between(lo, hi)].drop_duplicates("soln", keep="last")
        return sub.sort_values("soln").reset_index(drop=True)

    def read_state(out):
        sub = rows_for(out, 1, n)
        if len(sub) != n:
            raise RuntimeError("PHREEQC did not return every cell.")
        c = sub[heads].to_numpy(float)
        s = {}
        for name in kinetics:
            s[name] = sub[f"k_{name}"].to_numpy(float) / to_m
        for name in equilibrium_phases:
            s[name] = sub[name].to_numpy(float) / to_m
        return sub, c, s

    c_top = rows_for(out0, 0, 0)[heads].to_numpy(float)[0]
    c_bot = rows_for(out0, n + 1, n + 1)[heads].to_numpy(float)[0] if bottom_solution is not None else None
    sub, conc, solids = read_state(out0)

    frames = []
    def store_output(sub, t):
        df = tidy_selected_output(sub.copy(), list(totals), list(minerals), list(gases))
        df = df.drop(columns=heads + ["state", "depth_m", "time_s"], errors="ignore")
        df = df.rename(columns={"soln": "cell"})
        for name in kinetics:
            df = df.drop(columns=[f"k_{name}", f"dk_{name}"], errors="ignore")
        for name in equilibrium_phases:
            df = df.drop(columns=[name, f"d_{name}"], errors="ignore")
        for name, arr in solids.items():
            df[f"{name}_molkg"] = arr
        df.insert(0, "porosity", phi)
        df.insert(0, "depth_m", zc)
        df.insert(0, "time_yr", t)
        frames.append(df)

    store_output(sub, 0.0)
    out_steps = set(np.unique(np.round(np.linspace(0, n_steps, int(n_outputs) + 1)).astype(int))[1:])

    def transport(conc, solids):
        """Half a time step of solute transport and of solid burial and mixing."""
        rhs = conc * (store / dth)[:, None] + np.outer(top_coef, c_top)
        if c_bot is not None:
            rhs += np.outer(bot_coef, c_bot)
        conc = _tridiag_solve(lower, diag, upper, rhs)
        moved = {}
        for name in solids:
            srhs = solids[name] * sstore / dth
            srhs[0] += Fs * deposited[name]
            moved[name] = _tridiag_solve(slower, sdiag, supper, srhs)
        return conc, moved

    def react(conc, solids, seconds, start):
        lines = []
        for i in range(n):
            lines.append(f"SOLUTION_MODIFY {i + 1}")
            lines.append(f"    -total_h {_fmt(conc[i, 0])}")
            lines.append(f"    -total_o {_fmt(conc[i, 1])}")
            lines.append(f"    -cb {_fmt(conc[i, 2])}")
            lines.append("    -totals")
            for j, cname in enumerate(comps):
                lines.append(f"        {cname} {_fmt(max(conc[i, 3 + j], 0.0))}")
        script = "\n".join(lines) + "\n" + solids_text(solids)
        script += (f"RUN_CELLS\n    -cells 1-{n}\n    -time_step {_fmt(seconds)}\n"
                   f"    -start_time {_fmt(start)}\nEND\n")
        return read_state(runner.run(script))

    # Symmetric (Strang) splitting: half transport, full reaction, half transport.
    for step in range(1, n_steps + 1):
        conc, solids = transport(conc, solids)
        sub, conc, solids = react(conc, solids, dt * YEAR, (step - 1) * dt * YEAR)
        conc, solids = transport(conc, solids)
        if step in out_steps:
            # speciate the transported state (equilibrium only, no elapsed time)
            sub, conc, solids = react(conc, solids, 0.0, step * dt * YEAR)
            store_output(sub, step * dt)

    res = pd.concat(frames, ignore_index=True)
    res["cell"] = res["cell"].astype(int)
    res.attrs.update(
        solid_velocity_m_yr=w_solid, porewater_velocity_m_yr=q / phi,
        solid_flux_m_yr=Fs, porewater_flux_m_yr=q, time_step_yr=dt,
        components=["H", "O", "charge"] + comps, to_mol_per_kgw=to_m,
    )
    return res
