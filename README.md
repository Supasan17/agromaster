# AgroMaster: Agricultural Market Price Decline Risk

EC5203 Machine Learning mini project, Group 41, University of Ruhuna.

The model classifies agricultural market price-decline risk as **Low**, **Medium** or **High** seven days ahead, using AGMARKNET mandi prices. It compares Random Forest and XGBoost against baselines. See [proposal/main.tex](proposal/main.tex) for the full methodology.

## Setup

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

To download the data, put your Kaggle API token at `%USERPROFILE%\.kaggle\kaggle.json`. Never commit it.

## Layout

| Path | Contents |
|---|---|
| `data/raw` | Original Kaggle CSV (git-ignored) |
| `data/interim` | Chunk-converted Parquet (git-ignored) |
| `data/processed` | Cleaned subset with features and labels (git-ignored) |
| `notebooks` | EDA and experiments, numbered `01_...`, `02_...` |
| `src/agromaster` | Reusable pipeline code (config, cleaning, features, labels, models) |
| `models` | Saved trained models (git-ignored) |
| `reports/figures` | Plots for the report and presentation |
| `proposal` | LaTeX proposal |

## Running the pipeline

The pipeline runs from the command line, one stage or several at a time:

```powershell
python -m agromaster <stage> [<stage> ...]
python -m agromaster all
```

Each stage reads the output of the stage before it, so run them in this order (`all` runs every stage in order):

| Stage | What it does | Output |
|---|---|---|
| `download` | Downloads the Kaggle dataset (skipped if a CSV is already there). Needs the Kaggle token. | `data/raw/` |
| `convert` | Reads every yearly CSV in chunks into one table, normalises column names and types, parses dates | `data/interim/prices.parquet` |
| `clean` | Selects the modelling subset (8 commodities, the 25 best-covered series of each, records from 2010; rule in `config.py` and notebook 02), then drops duplicates, missing, non-positive and inconsistent prices, standardises names, takes the median of same-day records and aligns each series to calendar days (predictors forward-filled at most 3 days, targets never filled) | `data/processed/clean.parquet`, `reports/subset_series.csv` |
| `features` | Adds the predictors (price spread, calendar and season, lags, rolling means, volatility, momentum) and the 7-day ahead price ratio | `data/processed/features.parquet` |
| `train` | Splits chronologically (development to 2023-12-31, test from 2024-01-01, rows whose t+7 crosses the boundary dropped), fits the commodity risk thresholds on the development period only, then fits the majority, logistic regression, Random Forest and XGBoost models | `models/risk_thresholds.parquet`, `models/<model>.joblib` |
| `evaluate` | Labels the test period with the development thresholds unchanged and scores every model, including the risk-persistence baseline | `reports/*.csv` |

`evaluate` writes `reports/metrics_summary.csv` (accuracy, macro precision, recall and F1, and High-risk recall for each model) and, for each model, the per-class metrics, the confusion matrix and the per-commodity and per-year reports.

If a stage's input is missing, the command stops with a message naming the stage to run first. Constants such as the horizon, thresholds, split dates and model settings are in `src/agromaster/config.py`.

## Results

All numbers below come from the notebooks run on the real data (`reports/*.csv` and `reports/*.json` hold the full tables).

**Data and subset** (notebook 02). The modelling subset is 8 commodities (potato, onion, tomato, brinjal, wheat, paddy (common), green chilli and rice) and the 25 best-covered series of each: 200 series in 107 markets across 15 states, chosen from development-period coverage only. This gives 862,427 raw records (1.14% of the 75,984,017 source records), 756,810 labelled development rows (2010-01-01 to 2023-12-24 after the target purge) and 81,532 labelled test rows (2024-01-01 to 2025-11-05). With commodity thresholds at the 10th/30th percentiles fitted on the development period, the test period is 72.4% Low, 18.8% Medium and 8.8% High.

**Model selection** (notebooks 03 to 05, five expanding-window folds on the development period, never touching the test period). The chosen settings are saved in `reports/best_random_forest.json` and `reports/best_xgboost.json`:

| Model | Chosen settings | CV macro F1 | CV High-risk recall |
|---|---|---|---|
| Random Forest | 200 trees, max depth 20, min leaf 20 | 0.538 | 0.472 |
| XGBoost | learning rate 0.03, max depth 4, lambda 0.1, 582 trees | 0.525 | 0.514 |

**Final test period** (notebook 06, `reports/test_metrics_summary.csv`). Every model was fitted once on the whole development period and scored on the test period:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | High-risk recall |
|---|---|---|---|---|---|
| Majority class | 0.724 | 0.241 | 0.333 | 0.280 | 0.000 |
| Risk persistence | 0.837 | 0.747 | 0.709 | **0.726** | **0.596** |
| Logistic regression | 0.689 | 0.517 | 0.561 | 0.532 | 0.520 |
| Random Forest | 0.726 | 0.550 | 0.575 | 0.561 | 0.485 |
| XGBoost | 0.701 | 0.531 | 0.589 | 0.549 | 0.588 |

* Both tree models beat the majority and logistic baselines on macro F1. XGBoost's High-risk recall (0.588) is close to risk persistence (0.596), but its High-risk precision is much lower (0.349 against 0.725).
* **Neither main model beats the risk-persistence baseline** on the main comparison measures, overall or in any commodity on macro F1. The test results match the CV ranking, so model selection did not overfit the folds.
* XGBoost has the best High-risk recall for tomato (0.758) and beats persistence on High-risk recall for potato, paddy and tomato. Grains are hardest: rice High-risk recall is 0.166 (Random Forest) and 0.378 (XGBoost).
* All models score better in 2025 than in 2024 (persistence macro F1 0.767 against 0.680, XGBoost 0.594 against 0.509).
* Serious misses (true High predicted Low) are 12.4% of High-risk rows for persistence, 15.3% for XGBoost, 17.8% for logistic regression and 19.5% for the Random Forest.

**Interpretation** (notebook 07). SHAP ranks `Modal_Lag_30` first in both tree models. For the High class (XGBoost), `Modal_Lag_30` (mean |SHAP| 0.349) and `Volatility_30` (0.345) dominate; volatility leads for the grains and the 30-day lag for potato, onion and tomato. Serious misses come from calm, flat prices (median 7-day momentum 0 against about -5% for caught High rows, and a current price close to the 90-day history mean), so they cross the High threshold with no warning sign in the features.

**Main limitation.** The 18 proposal features describe price levels and recent turbulence, while the risk label is defined relative to each series' own 90-day history, which only the persistence baseline uses directly. Adding the current-to-history price ratio as a model feature is the clearest next step and is left as future work.

## Figures

All figures are in `reports/figures/`, prefixed with the notebook that makes them. The main ones:

| Figure | Shows |
|---|---|
| `01_commodity_year_heatmap.png` | Records per commodity and year (coverage) |
| `02_ratio_distribution.png`, `02_ratio_by_commodity.png` | 7-day price ratio distribution, overall and per commodity (threshold choice) |
| `03_baselines_cv.png` | Baseline scores on the CV folds |
| `04_random_forest_cv.png`, `05_xgboost_cv.png` | Tuning results on the CV folds |
| `06_test_metrics.png`, `06_test_confusion.png` | Final test-period metrics and confusion matrices |
| `07_tree_importance.png`, `07_shap_by_class.png` | Built-in importance and SHAP importance per class |
| `07_shap_high_beeswarm.png`, `07_shap_high_by_commodity.png` | What drives High-risk predictions, overall and per commodity |

## How to reproduce

1. Set up the environment as in [Setup](#setup) and put the Kaggle token at `%USERPROFILE%\.kaggle\kaggle.json`.
2. Download and convert the data (the dataset is large, so this takes a while):

   ```powershell
   python -m agromaster download convert
   ```

3. Run the notebooks in order. Each one reads the converted Parquet and the earlier notebooks' outputs, and writes its tables to `reports/` and its plots to `reports/figures/`:

   ```powershell
   python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_coverage.ipynb
   ```

   and the same for `02_eda_distributions`, `03_baselines`, `04_random_forest_tuning`, `05_xgboost_tuning`, `06_final_evaluation` (saves the fitted models to `models/`) and `07_interpretation`.

The notebooks fix the random seed (`config.SEED`), so a rerun gives the same tables. The command-line stages `clean` to `evaluate` run the same subset, split and labels, but `train` uses the starting hyperparameters in `config.py`, not the tuned ones, so its `reports/metrics_summary.csv` differs from the tuned results above.

## Tests and linting

```powershell
python -m pytest -q
python -m ruff check src tests
```

The tests build small synthetic DataFrames, so they need neither the real data nor the Kaggle token. GitHub Actions runs both checks on every push and pull request (`.github/workflows/ci.yml`).
