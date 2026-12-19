# Firmware-level MPPT efficiency and distributed solar economics in Algeria: data and code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25425321.svg)](https://doi.org/10.5281/zenodo.25425321)

Cite this dataset as: Bousbia Laiche, R. (2026). *Firmware-level MPPT efficiency and distributed solar economics in Algeria: Data and code* (Version 1.1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25425321

This repository holds the input data, model code, result tables and figures for the manuscript:

> Bousbia Laiche, R. (2026). *Firmware-Level MPPT Efficiency, Electricity Subsidies and Distributed Solar Economics in Algeria: A Techno-Economic and Policy Assessment of Wavelet-Enhanced Tracking Control*. Manuscript submitted to Energy Policy.

The study translates the performance of a Discrete Wavelet Transform-enhanced Perturb and Observe (DWT-P&O) maximum power point tracking controller into discounted cash-flow indicators (LCOE, NPV, IRR, discounted payback, benefit-cost ratio) for three 10 kWp archetypes in Algeria (grid-connected El-Oued and Jijel, off-grid El-Oued with storage) under subsidized, cost-reflective and diesel-displacement price regimes. It adds Monte Carlo analysis, an efficiency-transfer analysis, a decomposition of the off-grid gain and a national scaling of gas savings.

## Contents

| Folder | File | Content |
| :--- | :--- | :--- |
| `data/` | `mppt_benchmarks.csv` | Tracking efficiency and power ripple of P&O and DWT-P&O (Guia et al., 2026, Tables 3 and 4) |
| `data/` | `archetypes.csv` | Site, cost and replacement parameters of the three archetypes |
| `data/` | `global_parameters.csv` | Lifetime, discount rate, prices, exchange rate, gas and emission factors |
| `code/` | `model.py` | Reproduces every result table from the files in `data/` |
| `results/` | `table3_*.csv` to `table8_*.csv`, `table5c_*`, `table7b_*` | Result tables, including all Monte Carlo draws |
| `figures/` | `fig1_*.png` to `fig7_*.png` | The seven figures of the manuscript (400 dpi) |

## Reproducing the results

```bash
pip install numpy pandas
python code/model.py
```

The script writes all tables to `results/`. Monte Carlo draws use `numpy.random.default_rng(2026)`. All tables and figures of the revised manuscript (version 1.1.0) are produced from these outputs.

## Version history

- 1.1.0 (revision after peer review): the primary case credits DWT-P&O with the measured energy channel only, with the same replacement schedules for both technologies; component-lifetime credits are reported as an upside with an end-of-horizon correction (Table 10 of the manuscript); a Monte Carlo run with the efficiency gap in the certified range U(0, 0.5) pp; break-even gap by incremental cost; national scaling with a 0.5 pp row and present values.
- 1.0.0: initial release.

## Main assumptions

- 25-year lifetime, 8% real discount rate (tested from 4% to 12%), DZD 135 per USD.
- Prices: USD 0.040/kWh (subsidized Sonelgaz tariff), USD 0.140/kWh (cost-reflective), USD 0.300/kWh (off-grid diesel displacement).
- Incremental cost of the DWT-P&O controller: USD 65 per 10 kWp system.
- Battery: valve-regulated lead-acid, replaced every 5 years. The battery-life extension (5 to 6 years) and the inverter replacement shift (year 12 to 13) are upside assumptions only, reported in Table 10 of the manuscript.
- Emission factor 0.459 kg CO₂/kWh from the IPCC (2006) default for natural gas at 44% fleet efficiency.

## Source of the engineering benchmarks

The efficiency and ripple values come from Proteus/ISIS co-simulation of a 60 W module by Guia, H.E., Soukkou, A., Meneceur, R., Mohrem, A. and Haddad, S. (University of El Oued and University of Jijel). Please cite that study for the engineering results.

## Licence

Code: MIT licence. Data, tables and figures: Creative Commons Attribution 4.0 International (CC BY 4.0).

## Author

Rabia Bousbia Laiche, Department of Management Sciences, University of El Oued, Algeria. ORCID: [0000-0002-0150-4310](https://orcid.org/0000-0002-0150-4310). Contact: rabia-bousbia.laiche@univ-eloued.dz
