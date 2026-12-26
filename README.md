# Which tea harvests respond to the weather, and why one global model cannot tell

**Question.** Which tea-producing countries' yields respond to growing-season weather and to El Niño, and why does a single pooled model fail to predict any of them?

**Short answer.** Across 27 countries and 1994–2024, no pooled model has any out-of-sample skill (linear, regularised, tree-based, neural network: R² ≤ 0). Fitted country by country and tested against a permutation null, only **Kenya** is robustly predictable: the hottest day of the year explains about half of its year-to-year yield variation (Gaussian process skill 0.53, p = 0.005), and bad Kenyan years can be flagged a year ahead from the previous winter's El Niño peak and the previous short rains (ROC AUC 0.83, p = 0.005). Elsewhere the weather signal is indistinguishable from noise, mostly in countries whose yield series are erratic.

Data: FAOSTAT (tea production and area), NASA POWER (weather at the growing regions), NOAA (Oceanic Niño Index).

## Repository

```
README.md            this file
main.py              runs every stage (or a selection) in order
requirements.txt     packages
code/
  helpers.py         functions shared by several stages (paths, readers, features, validation)
  01_get_data.py     stage 1: download raw data (skips files already present)
  02_clean.py        stage 2: build the country x year panel
  03_explore.py      stage 3: descriptive analysis
  04_linear.py       stage 4: pooled linear, ridge and lasso baselines
  05_country_models.py  stage 5: one model per country against a permutation null
  06_nonlinear.py    stage 6: decision tree, random forest, boosting, neural network
  07_gp.py           stage 7: Gaussian process response curve for Kenya
  08_clusters.py     stage 8: PCA, k-means and Gaussian mixtures on country response profiles
  09_classification.py  stage 9: flagging bad years (logistic, kNN, naive Bayes, tree, GP classifier)
  10_paper_tables.py stage 10: the paper's tables as LaTeX, from results/
data/
  raw/               FAOSTAT, NOAA and NASA POWER files as downloaded
  tea_regions.csv    growing-region coordinates (own work)
  processed/         tea_panel.csv, written by stage 2
results/             tables written by stages 2-9; results/tables/ = LaTeX tables for the paper (stage 10)
figures/             figures written by stages 3-9
```

## Installation

```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

Everything, in order (8 to 11 minutes, depending on the machine):

```
python main.py
```

Or a selection: `python main.py 5 7` (stages 5 and 7), `python main.py 4-` (stage 4 to the end), `python main.py 2-5`.

### Stages 

| Stage | Command | Output | Time* |
|---|---|---|---|
| 1 | `python code/01_get_data.py` | `data/raw/` (already included; re-downloads only missing files) | ~5 min if empty |
| 2 | `python code/02_clean.py` | `data/processed/tea_panel.csv` | 5 s |
| 3 | `python code/03_explore.py` | `figures/fig1`, `fig2` | 5 s |
| 4 | `python code/04_linear.py` | `results/linear_models.csv`, `lasso_coefficients.csv` | 5 s |
| 5 | `python code/05_country_models.py` | `results/country_skill*.csv`, `figures/fig3` | 2 min |
| 6 | `python code/06_nonlinear.py` | `results/pooled_models.csv`, `kenya_models.csv`, `figures/fig4` | 5.5 min |
| 7 | `python code/07_gp.py` | `results/gp_kenya_*.csv`, `figures/fig5` | 20 s |
| 8 | `python code/08_clusters.py` | `results/country_pca.csv`, `skill_diagnosis.csv`, `figures/fig6` | 10 s |
| 9 | `python code/09_classification.py` | `results/kenya_classif*.csv`, `year_ahead_screen.csv`, `figures/fig7` | 2.5 min |
| 10 | `python code/10_paper_tables.py` | `results/tables/*.tex` (the paper's tables) | 1 s |

\*Measured on a single CPU core with 4 GB of RAM (Nuvolos)

Each stage reads only what earlier stages saved. Random seed 42 throughout.

## Data and licences

| Source | Content | Licence / terms |
|---|---|---|
| FAOSTAT, Crops and livestock products (QCL), item 667 "Tea leaves" — https://www.fao.org/faostat/en/#data/QCL | Production (t) and area harvested (ha) by country and year | CC BY 4.0. Citation: FAO, FAOSTAT, accessed November 2026 |
| NASA POWER monthly point API v2 — https://power.larc.nasa.gov/ | Monthly temperature (T2M, T2M_MAX), corrected precipitation, solar radiation, 1981–2024 | Free and open. "These data were obtained from the NASA Langley Research Center POWER Project funded through the NASA Earth Science Directorate Applied Science Program." |
| NOAA Climate Prediction Center, Oceanic Niño Index — https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt | 3-month running SST anomaly, 1950–2026 | US government work, public domain |
| `data/tea_regions.csv` | 34 approximate coordinates of the main tea-growing areas of 27 countries | Own work |


## Main data decisions (details in `02_clean.py`)

- **1991 series break:** In 1991 every country's production jumps by a factor of about four to six while harvested area barely moves (India: 688,100 t in 1990, 3,132,000 t in 1991), which matches a change from made tea to green leaf. Earlier years are dropped rather than converted.
- **Countries:** Median harvested area ≥ 1,000 ha and a growing-region coordinate: 27 countries, 98–99.5% of world production every year. Aggregates, the duplicate "China" series and dissolved states are removed.
- **Yield** is computed as production / area, because almost two thirds of FAOSTAT's own yield values are estimates.
- **Target:** Log yield minus the mean log yield of the previous five years (backward-looking, no future information); the year-on-year log change is used as a robustness check.
- **Weather:** Regions averaged per country; annual and quarterly temperature and rainfall, as z-scores against each country's 1991–2020 normal. `tmax` is the hottest day of the year (POWER's monthly `T2M_MAX` is the month's highest daily maximum). Solar radiation is dropped (missing 1981–83).
- **Validation:** k-fold, leave-country-out and expanding-window (time-ordered) cross-validation; per-country results are compared with 200 shuffled-target replications.

## Declaration of AI tools 

- Claude (Anthropic) was used as a coding assistant and learning resource throughout the development of this project (unfamiliar libraries & techniques). I developped independently the core methodology, data analysis decisions, and interpretations. This README was also assisted by the tool.
- It helped identify and resolve bugs, particularly: Import path errors, train/test split issues (ValueError), file path resolution (debugging issues with relative vs absolute paths when accessing data files)
- AI assisted in improving code quality and consistency: variable naming conventions, function signatures (consistent parameter naming and type hints), code formatting for user's better understanding, standardizing docstring format across all functions, making error messages more descriptive and actionable.