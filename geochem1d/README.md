# geochem1d

Python tools for geochemical modeling of 1D profiles in soils and sediments.
The package uses free codes only. It covers most of what the basic programs
of Geochemist's Workbench do (SpecE8, Act2, React, X1t), but it is not a copy
of that software and the results come from different databases.

| Task | Code | Python package | Status here |
|---|---|---|---|
| Speciation, saturation indices | PHREEQC 3.7.3 | phreeqpy | tested |
| 1D reactive transport | PHREEQC TRANSPORT | phreeqpy | tested |
| Independent speciation check | EQ3/6 (WORM database) | AqEquil | tested |
| Independent speciation check | Reaktoro 2 (SUPCRTBL) | reaktoro (conda) | written, **not run** |
| Eh-pH and activity diagrams | CHNOSZ (OBIGT database) | pychnosz | tested |

## Install on your computer

With conda (needed for Reaktoro):

    cd geochem1d
    conda env create -f environment.yml
    conda activate geochem1d
    pytest tests

Without conda (everything except Reaktoro):

    cd geochem1d
    pip install -e ".[test]"
    pytest tests

phreeqpy ships PHREEQC libraries for Linux, Windows and macOS (Intel and
Apple silicon). AqEquil ships EQ3/6 binaries. I tested on Linux only.

## Speciate a measured profile

Fill `examples/profile_template.csv` (one row per sample) and run:

    geochem1d my_profile.csv --units mmol/kgw --compare

This writes `my_profile_speciated.csv` (pH, ionic strength, charge error,
totals, saturation indices, log pCO2), a depth plot, and a table that compares
saturation indices between PHREEQC (phreeqc.dat), PHREEQC (pitzer.dat) and
EQ3/6. From Python:

    import pandas as pd, geochem1d as g
    prof = pd.read_csv("my_profile.csv", comment="#")
    res = g.speciate_profile(prof, units="mmol/kgw", minerals=["Calcite", "Dolomite"])
    g.plot_profiles(res, ["pH", "SI_Calcite", "SI_Dolomite", "log_pCO2"])

Redox-sensitive solutes are entered by oxidation state (SO4 and H2S, NH4 and
NO3). Measured disequilibrium is kept.

## Model a column

    res = g.run_column(initial, top, n_cells=20, cell_length_m=0.05,
                       total_time_s=100 * 3.15576e7, velocity_m_s=0.0,
                       diffusion_coefficient_m2_s=5e-10,
                       equilibrium_phases={"Calcite": (0.0, 1.0)},
                       extra_blocks=kinetics_text)
    g.plot_column(res, ["pH", "Ca_molkgw", "SI_Calcite"], observed=prof)

`initial` is one composition, one per cell, or a measured profile (it is
interpolated onto the cells). `top` is the water held at the surface.
Kinetics, ion exchange and surface complexation go in as PHREEQC text through
`extra_blocks`. The PHREEQC input that was run is in `res.attrs["phreeqc_input"]`.

## Examples

| Script | What it shows |
|---|---|
| `01_seawater_speciation.py` | Seawater speciation and comparison between codes |
| `02_sediment_sulfate_reduction.py` | Sediment column: diffusion, organic matter decay, sulfate reduction, calcite |
| `03_soil_column.py` | Soil column: infiltration of CO2-charged water, calcite dissolution front |
| `04_eh_ph_diagram.py` | Fe-S-H2O Eh-pH diagram with the model profile of example 2 on top |

Examples 2 and 3 are model runs with placeholder parameters. They are not
fitted to data and the output is not evidence for anything.

## Checks that were done

- Diffusion of a conservative tracer matches the analytical solution
  (complementary error function) to better than 0.5% of the boundary value.
- An advective front arrives at the depth set by the pore water velocity.
- For seawater, calcite, aragonite and gypsum saturation indices agree
  between PHREEQC (two databases) and EQ3/6 to within 0.2 log units.
- Unit conversion is self-consistent (mmol/kgw against mol/kgw).

## Known limits

- **Dolomite differs by about 1 log unit between databases** (SI 2.39 with
  phreeqc.dat and 3.49 with EQ3/6 WORM for the same seawater). The databases
  hold different dolomite solubilities. Any statement about dolomite
  saturation depends on that choice. The comparison table makes this visible.
- The Reaktoro backend has not been run. Reaktoro could not be installed in
  the environment where this was written. `tests/test_backends.py` holds a
  test that runs once Reaktoro is installed. Expect to fix small API errors.
- The seawater regression test uses values computed with this package. I
  could not reach the USGS site to compare them with the printed output of
  PHREEQC example 1. The seawater composition itself was entered from memory
  of that example and should be checked against the PHREEQC distribution.
- PHREEQC TRANSPORT has no burial, compaction, bioturbation, bioirrigation or
  unsaturated flow. Velocity is uniform. Porosity varies by cell only in
  multicomponent mode. A deep sediment column with compaction needs a
  purpose-built diagenetic model.
- PHREEQC assumes redox equilibrium among dissolved species in transport runs.
  Organic matter decay therefore reduces sulfate as soon as oxygen is gone.
- Transport is explicit in time. Run time grows with D t / dx^2. Multicomponent
  mode is much slower because H+ diffuses fast.
- phreeqc.dat is an ion-association model. It is adequate to about seawater
  ionic strength. Use pitzer.dat for brines (major ions only, no Fe, Al, N, P).
- No isotopes yet. PHREEQC can carry isotopes as separate solutes (iso.dat).
- EQ3/6 runs at water saturation pressure. Pressure corrections are in
  PHREEQC only (`pressure_atm` column).

## References

See `bibliography/geochem1d_bibliography.xlsx` (DOIs checked against OpenAlex,
with download links). No PDFs are on file yet.
