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
| Diagenesis with burial and compaction | Python transport + PHREEQC reactions | phreeqpy | tested |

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
| `06_diagenesis_burial_compaction.py` | Compacting column: burial, organic matter decay, sulfate reduction, calcite, d44Ca |

Examples 2, 3, 5 and 6 are model runs with placeholder parameters. They are not
fitted to data and the output is not evidence for anything.

## Diagenesis with burial and compaction

`run_diagenesis` is a purpose-built early diagenesis model (Berner, 1980;
Boudreau, 1997). Python moves solutes and solids on a compacting grid.
PHREEQC reacts every cell at each time step.

- Porosity is a fixed function of depth (steady-state compaction). Solids are
  buried at w(z) = Fs / (1 - phi) and pore water moves at q / phi, so both
  slow down with depth as the sediment compacts.
- Diffusion uses D0 / (1 - ln phi^2) (Boudreau, 1996).
- `multicomponent=True` gives each dissolved species its own diffusion
  coefficient (from the PHREEQC database, corrected for temperature). The
  fluxes are coupled so that they carry no electrical current (Boudreau et
  al., 2004; Appelo and Wersin, 2007). The default is one coefficient
  (`d0_m2_s`) for all solutes.
- Solids (kinetic reactants and equilibrium phases) are given in mol per kg
  dry solid, arrive at the interface at a set composition, and are buried.
- Optional: bioturbation of solids, irrigation of solutes, imposed upward or
  downward pore water flow, a fixed composition at the base, a cell grid
  that is fine near the interface.
- Isotope tracers work through `iso.definitions()` and `iso.reactants(...)`.
  In multicomponent mode also pass `tracers=iso.tracers`. The tracer then
  moves in proportion to the species of its parent element. Without this,
  diffusion fractionates the tracer artificially (about 1 per mil in a test).

    res = g.run_diagenesis(
        porewater, bottom_water, thickness_m=g.make_grid(5.0, 30, 1.06),
        total_time_yr=12000, n_steps=120, sedimentation_rate_m_yr=5e-4,
        porosity=g.porosity_exponential(0.80, 0.60, 1.0), d0_m2_s=5e-10,
        kinetics={"Organic_C": {"formula": "CH2O 1", "parms": [k], "deposited": 0.2}},
        extra_blocks=rates, totals=["S(6)", "C(4)", "Ca"])

The equations, method and limits are at the top of `geochem1d/diagenesis.py`.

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
- Diagenesis model, three steady-state checks. (1) A conservative solute
  between two fixed concentrations matches the advection-diffusion solution.
  (2) With compaction and no reaction, a deposited solid has the same content
  per kg solid at all depths and (1 - phi) w is constant. (3) Organic matter
  decay with sulfate reduction matches Berner's analytical solution: sulfate
  to within 1% of the total drawdown, organic carbon to within 3%.
- Multicomponent diffusion, five checks. (1) NaCl diffusing into dilute NaCl
  moves at the harmonic-mean coefficient 2 D(Na) D(Cl) / (D(Na) + D(Cl)), to
  0.1% of the concentration step, and no charge builds up. (2) With the
  electrical coupling switched off Na+ and Cl- each follow their own
  coefficient. (3) A trace ion (Li+) in a uniform salt background follows
  its own coefficient. (4) A Ca gradient with uniform isotope ratio leaves
  delta unchanged to 0.001 per mil. (5) Organic matter decay in seawater
  with 50-year half steps and 3 cm cells keeps the charge of every cell and
  the chloride content unchanged.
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
- `run_column` (PHREEQC TRANSPORT) has no burial, compaction, bioturbation or
  irrigation. Use `run_diagenesis` for those. Neither handles unsaturated flow.
- `run_diagenesis` keeps porosity fixed in time and is first order in space. The organic carbon
  check above shows the size of the grid error (3% with 2.5 cm cells). It is
  slow with kinetics: about 25 ms per cell per step. Bioturbation and
  irrigation have only a smoke test, not an analytical check.
- Multicomponent diffusion in `run_diagenesis`: gradients are of
  concentration, not activity. Species are moved as separate entities during
  each transport half step and re-equilibrate only in the reaction step
  (the same sequential approach as PHREEQC). This splitting error shrinks
  with the time step, so repeat a run with twice the steps to check it.
  The coefficients are those in the PHREEQC database. A species without one
  gets `d0_m2_s`. There is no analytical check yet for a case with reaction.
- PHREEQC assumes redox equilibrium among dissolved species in transport runs.
  Organic matter decay therefore reduces sulfate as soon as oxygen is gone.
- `run_column` transport is explicit in time. Run time grows with D t / dx^2.
  Its multicomponent mode is much slower because H+ diffuses fast.
  (`run_diagenesis` is implicit and has no such limit.)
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
