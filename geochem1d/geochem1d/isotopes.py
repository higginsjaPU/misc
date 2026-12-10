"""Stable isotope ratios carried through PHREEQC as a tracer.

Method
------
The element (for example Ca) keeps all of its chemistry. A second, uncharged
tracer "element" T is added with total concentration

    T = [element] * (1 + delta / 1000)

so that delta = (T / [element] - 1) * 1000 at any place and time. The tracer
has no charge and forms no complexes. Its only effect on the chemistry is a
shift in the activity of water (saturation indices move by about 1e-6).
It moves with the pore water like the element does when all solutes share
one diffusion coefficient.

One mineral exchanges the element with the solution by kinetics:

    net rate into solution   = k * (M / M0) * (1 - Omega)      (mol/kgw/s)
    gross dissolution        = recryst * M + max(net, 0)
    gross precipitation      = recryst * M + max(-net, 0)
    tracer rate into solution = gross dissolution * R_solid
                                - gross precipitation * alpha * R_fluid

with R = T / element in the solid and the fluid. `alpha` is the fractionation
factor of the solid relative to the fluid. `recryst` is a recrystallization
rate (fraction of the solid per second) that exchanges isotopes at chemical
equilibrium.

Approximations: the ratio is taken relative to the total element, not to the
reference isotope. This is the usual delta-space linearization. The error is
of order delta * (rare isotope abundance) and is negligible for per mil
variations. Isotopes do not diffuse at different rates. In multicomponent
diffusion mode the tracer is given the tracer diffusion coefficient `dw`,
but it does not follow the element's complexes or the electrical coupling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

YEAR = 3.15576e7


@dataclass
class IsotopeTracer:
    """Isotope ratio of one element exchanged with one mineral.

    element : PHREEQC element name ("Ca", "Mg", "Sr").
    mineral : PHREEQC phase that holds the element ("Calcite").
    formula : formula of the kinetic reactant ("CaCO3"), one mole of element
        per formula unit.
    alpha : fractionation factor, (T/element) solid over fluid.
    gfw : formula weight given to the tracer. Use the element's weight so that
        mass-based units (ppm, mg/L) convert the same way.
    dw : tracer diffusion coefficient (m2/s) for multicomponent mode.
    """
    element: str = "Ca"
    mineral: str = "Calcite"
    formula: str = "CaCO3"
    alpha: float = 1.0
    gfw: float = 40.08
    dw: float = 0.793e-9
    tracer: str | None = None

    def __post_init__(self):
        if self.tracer is None:
            self.tracer = self.element + "i"   # for example "Cai"
        self.solid = f"{self.mineral}_kin"
        self.solid_tracer = f"{self.mineral}_kin_i"

    # -- concentrations -------------------------------------------------
    def tracer_conc(self, element_conc, delta):
        """Tracer concentration for an element concentration and a delta (per mil)."""
        return np.asarray(element_conc, float) * (1.0 + np.asarray(delta, float) / 1000.0)

    def add_to_solution(self, solution: dict, delta: float) -> dict:
        """Return a copy of a solution dict with the tracer added.

        The element must be given as a number (not as a PHREEQC phrase).
        """
        conc = solution[self.element]
        if isinstance(conc, str):
            raise ValueError(f"{self.element} must be numeric to attach an isotope ratio.")
        out = dict(solution)
        out[self.tracer] = float(self.tracer_conc(conc, delta))
        return out

    def delta(self, result: pd.DataFrame) -> pd.Series:
        """Delta of the dissolved element (per mil) from model output."""
        return (result[f"{self.tracer}_molkgw"] / result[f"{self.element}_molkgw"] - 1.0) * 1000.0

    def delta_solid(self, result: pd.DataFrame) -> pd.Series:
        """Delta of the mineral (per mil) from model output."""
        return (result[f"k_{self.solid_tracer}"] / result[f"k_{self.solid}"] - 1.0) * 1000.0

    @property
    def totals(self):
        return [self.element, self.tracer]

    @property
    def selected_output_extra(self):
        return f"    -kinetic_reactants {self.solid} {self.solid_tracer}"

    # -- PHREEQC text ---------------------------------------------------
    def blocks(self, cells: str, *, m0: float, delta_solid: float,
               k: float = 0.0, recrystallization: float = 0.0,
               kinetics_options: str = "") -> str:
        """PHREEQC definitions, rate laws and KINETICS for the given cells.

        m0 : initial mineral amount (mol per kg water).
        delta_solid : initial delta of the mineral (per mil).
        k : rate constant of net dissolution or precipitation (mol/kgw/s).
        recrystallization : fraction of the mineral exchanged per second.
        kinetics_options : extra KINETICS lines, for example
            "-steps 1e8 in 20 steps" for a batch (no transport) run.
        """
        t, el = self.tracer, self.element
        m0_safe = max(m0, 1e-30)
        common = f"""10 omega = SR("{self.mineral}")
20 ms = KIN("{self.solid}")
30 net = PARM(1) * (1 - omega)
40 IF (net > 0) THEN net = net * ms / PARM(3)
50 IF (ms <= 0 AND net > 0) THEN net = 0
60 rx = PARM(2) * ms"""
        return f"""
SOLUTION_MASTER_SPECIES
    {t} {t} 0 {self.gfw:g} {self.gfw:g}
SOLUTION_SPECIES
{t} = {t}
    log_k 0
    -dw {self.dw:g}
RATES
{self.solid}
-start
{common}
70 SAVE net * TIME
-end
{self.solid_tracer}
-start
{common}
70 rf = 0
80 IF (TOT("{el}") > 0) THEN rf = TOT("{t}") / TOT("{el}")
90 rs = 0
100 IF (ms > 0) THEN rs = KIN("{self.solid_tracer}") / ms
110 diss = rx
120 ppt = rx
130 IF (net > 0) THEN diss = diss + net ELSE ppt = ppt - net
140 SAVE (diss * rs - ppt * PARM(4) * rf) * TIME
-end
KINETICS {cells}
{self.solid}
    -formula {self.formula} 1
    -m0 {m0:.10g}
    -parms {k:.10g} {recrystallization:.10g} {m0_safe:.10g}
{self.solid_tracer}
    -formula {t} 1
    -m0 {m0 * (1 + delta_solid / 1000):.12g}
    -parms {k:.10g} {recrystallization:.10g} {m0_safe:.10g} {self.alpha:.10g}
    -tol 1e-10
    {kinetics_options}
"""
