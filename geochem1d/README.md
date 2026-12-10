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
| Independent speciation check | Reaktoro 2.13 (SUPCRTBL) | reaktoro (conda) | tested |
| Eh-pH and activity diagrams | CHNOSZ (OBIGT database) | pychnosz | tested |
| Isotope ratios (tracer with fractionation) | PHREEQC kinetics | phreeqpy | tested |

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
EQ3/6. Add `reaktoro` to `backends` in `compare_saturation` to include it. From Python:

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
| `05_calcium_isotopes.py` | Pore water d44Ca in a column with recrystallizing calcite |

Examples 2, 3 and 5 are model runs with placeholder parameters. They are not
fitted to data and the output is not evidence for anything.

## Isotopes

`IsotopeTracer` carries one isotope ratio (for example d44Ca) for one element
that exchanges with one mineral. The mineral reacts by kinetics (net
dissolution or precipitation plus a recrystallization rate) with a
fractionation factor. See `geochem1d/isotopes.py` for the equations and the
approximations, and example 5 for use in a column. The recrystallization
approach follows Fantle and DePaolo (2007).

    iso = g.IsotopeTracer(element="Ca", mineral="Calcite", formula="CaCO3", alpha=0.9990)
    water = iso.add_to_solution(water, delta=0.0)
    res = g.run_column(water, water, ..., totals=iso.totals,
                       extra_blocks=iso.blocks("1-20", m0=10.0, delta_solid=-1.0,
                                               k=1e-9, recrystallization=3e-12),
                       selected_output_extra=iso.selected_output_extra)
    res["d44Ca"] = iso.delta(res)

## Checks that were done

- PHREEQC example 1 (seawater; Parkhurst and Appelo, 2013, Tables 9 to 11) is
  reproduced: ionic strength, total CO2, charge error, Ca and Mg activities
  and six saturation indices match the printed output. This needs two
  constants set to the values the printed output implies (see Known limits).
- Diffusion of a conservative tracer matches the analytical solution
  (complementary error function) to better than 0.5% of the boundary value.
- An advective front arrives at the depth set by the pore water velocity.
- For seawater, calcite, aragonite and gypsum saturation indices agree
  between PHREEQC (two databases) and EQ3/6 to within 0.2 log units.
- Reaktoro with phreeqc.dat reproduces the PHREEQC saturation indices to
  0.01 (same data, independent solver). With SUPCRTBL and the Pitzer model
  calcite and aragonite agree with PHREEQC to within 0.1.
- Unit conversion is self-consistent (mmol/kgw against mol/kgw).
- Isotopes: closed-system precipitation follows the Rayleigh equation for the
  fluid and the accumulated solid (to 0.002 per mil). Recrystallization at
  chemical equilibrium reaches R(solid) = alpha R(fluid) and conserves the
  tracer.

## Known limits

- **Dolomite differs by about 1 log unit between databases.** For the same
  seawater SI is 2.39 (phreeqc.dat), 2.52 (pitzer.dat), 2.75 (SUPCRTBL in
  Reaktoro), 3.29 (SUPCRT16 in Reaktoro) and 3.49 (EQ3/6 WORM). The databases
  hold different dolomite solubilities. Any statement about dolomite
  saturation depends on that choice. The comparison table makes this visible.
- **The installed phreeqc.dat differs from the 2013 manual in the sodium
  carbonate complexes.** It holds log K = -0.25 (NaHCO3) and 1.27 (NaCO3-).
  The printed output of example 1 implies 0.40 and 0.65. For seawater this
  moves calcite SI from 0.68 (manual) to 0.75 (installed database), and log
  pCO2 from -3.48 to -3.39. I do not know which set is better. This affects
  every carbonate saturation index in Na-rich water.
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
- Isotopes: one mineral per tracer, no isotope-specific diffusion, and no
  equilibrium fractionation among dissolved species.
- EQ3/6 runs at water saturation pressure. Pressure corrections are in
  PHREEQC only (`pressure_atm` column).

## References

See `bibliography/geochem1d_bibliography.xlsx` (DOIs checked against OpenAlex,
with download links). PDFs on file are in `bibliography/pdfs` (the PHREEQC
manual and the EQ3/6 report so far).
