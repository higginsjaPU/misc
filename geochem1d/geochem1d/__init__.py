"""geochem1d: free geochemical modeling tools for 1D soil and sediment profiles.

Backends
--------
PHREEQC   speciation, saturation indices, 1D reactive transport (phreeqpy)
EQ3/6     independent speciation check (AqEquil, WORM database)
Reaktoro  independent speciation check (conda only)
CHNOSZ    stability (Eh-pH, activity) diagrams (pychnosz)
"""
from .phreeqc import PhreeqcRunner, database_path, speciate_profile, solution_block
from .transport import run_column
from .plotting import plot_profiles, plot_column
from .compare import compare_saturation
from .isotopes import IsotopeTracer
from .diagenesis import make_grid, porosity_exponential, run_diagenesis

__version__ = "0.1.0"
__all__ = [
    "PhreeqcRunner", "database_path", "speciate_profile", "solution_block",
    "run_column", "plot_profiles", "plot_column", "compare_saturation", "IsotopeTracer",
    "run_diagenesis", "make_grid", "porosity_exponential",
]
