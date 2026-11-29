# In-Situ Thermal Treatment of a PFAS Fire-Site Scenario (Stuttgart)

Conceptual, screening-level model of a hypothetical PFAS-contaminated parking-lot fire site.
It links ex-situ thermal destruction (500-800 °C, from my thesis) to a field-scale scenario.

## Pipeline
1. `01_flow.py`: MODFLOW 6 (FloPy) groundwater flow model, 4 layers, 5 extraction wells -> `flow_velocities.npz`
2. `02_transport.py`: Python finite-volume heat + 4-group PFAS transport (core >= 450 °C mineralization, 150-450 °C transformation chain) -> `pfas_results.npz`
3. `03_plot.py`: presentation figures (see `Fig*.png`)

## Run
    conda env create -f environment.yml
    conda activate pfas_mf6
    python 01_flow.py && python 02_transport.py && python 03_plot.py

## Important limitations
- Hypothetical site: all hydraulic, thermal and kinetic parameters are assumed, not site data.
- Not calibrated or validated against field data.
- Heat transport neglects latent heat and the vapor phase; breakdown kinetics are placeholders.
- Upwind advection adds numerical dispersion.

## Tools
Python, NumPy, Matplotlib, FloPy, MODFLOW 6. Code developed with AI assistance (Claude); the author defined the scenario and parameters.
