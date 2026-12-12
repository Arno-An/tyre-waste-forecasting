# Solid-waste forecasting at a tyre plant: code and public data

Code for a CE 400/500 (AI for Chemical Engineers, University at Buffalo, Fall 2026) course project. The project asks two questions about monthly solid-waste records of one tyre plant in East China:

1. Can machine-learning models forecast the plant's waste better than a historical mean?
2. Do public data from other tyre companies and plants improve the forecasts?

## What is and is not in this repository

| Included | Not included |
| --- | --- |
| All analysis scripts (`model/`, `eia/`, `data_catalog/`) | The plant's monthly waste ledger (confidential) |
| Public data used by the scripts, already extracted to CSV | The plant's own EIA records (they would identify the plant) |
| A catalogue of every public source with links (`data_catalog/`) | Any output file: all outputs contain values of the plant |

Without the confidential files, only the public-data steps `model/01_build_dataset.py` and `model/02_public_model.py` run. Every other step also uses the plant's records and needs the files listed in `plant_data/README.txt`.

## Folder layout

| Folder | Content |
| --- | --- |
| `model/` | Analysis scripts, numbered in the order they are run |
| `eia/` | Waste tables extracted from environmental impact assessments, acceptance reports, disclosure reports and permits; `build_eia_table.py` harmonises them |
| `panels/` | Facility × year × waste-code registers (Brazil, Spain, Serbia, USA, France, Hungary, Chile, China) |
| `public_data/` | Waste intensities from company sustainability and annual reports; E-PRTR plant totals |
| `open_datasets/` | Facility-total registers (US TRI, Japan PRTR, Chile SINADER, Canada NPRI) |
| `literature_cn/`, `literature_en/` | Literature reviewed (bibliographic list only) |
| `data_catalog/` | `DATA_SOURCES.md`, the full source list `data_sources_full.csv`, and the script that builds it |
| `plant_data/` | Place for the confidential inputs; ignored by git |

## Scripts

| Script | What it does |
| --- | --- |
| `eia/build_eia_table.py` | Maps waste names and codes to common waste groups; whole-plant intensities; comparison with the plant ledger |
| `model/01_build_dataset.py` | Cleans the company-report intensities (271 records kept, 19 excluded with reasons) |
| `model/02_public_model.py` | Public intensity model (type median, ridge, random forest, gradient boosting); leave-one-company-out validation |
| `model/03_plant_transfer.py` | Monthly hazardous-waste forecast: public estimate only, plant history only, precision-weighted combination; 13 rolling origins and a 2025 hold-out |
| `model/04_shap.py` | SHAP of the public model; offset between public estimate and plant |
| `model/05_plant_panel_model.py` | First monthly panel model for the 31 waste categories (13 rolling origins) |
| `model/06_panel_shap.py` | SHAP of the model from step 05, by feature group |
| `model/07_plant_model_v2.py` | Main monthly model: gradient boosting and a two-stage model against 3-month mean, 12-month mean and same month last year; 37 rolling origins; 80 % intervals with conformal calibration; Wilcoxon tests |
| `model/08_public_panel_dynamics.py` | Year-to-year model on facility totals from four registers; zero-shot test on the plant |
| `model/09_category_panel.py` | Annual category-level model on 75 tyre plants from public registers; transfer to the plant and calibration; control runs; SHAP |
| `model/10_fig_scope.py` | Figure: public estimate, plant ledger and whole-plant EIA intensity; other plants |
| `model/11_fig_slides.py` | Figures: overview of the ledger (as an index); correlation of each category with tyre output |
| `model/12_fluctuation_skill.py` | Does the model predict month-to-month fluctuations; model-free signal checks; aggregation to quarters and years |

Run order: `eia/build_eia_table.py`, then `model/01` to `model/12` in order (`06` after `05`, `12` after `07`).

## Requirements

Python 3 with pandas, numpy, scipy, scikit-learn, shap and matplotlib. Random seeds are fixed (`random_state=0`). Hyperparameters were fixed before testing and were not tuned on test data.

## Data sources

See `data_catalog/DATA_SOURCES.md`. Public data were downloaded in November 2026; values were extracted automatically and spot-checked against the original documents (5–7 values per source).
