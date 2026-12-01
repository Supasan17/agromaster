"""Project paths and constants taken from the proposal."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

KAGGLE_DATASET = "khandelwalmanas/daily-commodity-prices-india"

SEED = 42

# Target definition
HORIZON_DAYS = 7
HISTORY_DAYS = 90
HIGH_RISK_QUANTILE = 0.10
MEDIUM_RISK_QUANTILE = 0.30
# The label ratio is the observed modal price HORIZON_DAYS calendar days after
# the prediction date t divided by the mean observed modal price over the
# HISTORY_DAYS calendar days before t (t itself excluded). The history mean
# needs at least this many observed prices.
HISTORY_MIN_PERIODS = 1
HISTORY_MEAN_COLUMN = "History_Mean_90"
FUTURE_PRICE_COLUMN = "Modal_Future_7"
RATIO_COLUMN = "Future_Ratio"
# Risk labels are assigned per commodity from thresholds fitted on a training
# frame: ratio <= HIGH_RISK_QUANTILE threshold is High, ratio <=
# MEDIUM_RISK_QUANTILE threshold is Medium, anything above is Low.
COMMODITY_COLUMN = "Commodity"
RISK_LABELS = ["Low", "Medium", "High"]
LABEL_COLUMN = "Risk_Label"
HIGH_THRESHOLD_COLUMN = "High_Threshold"
MEDIUM_THRESHOLD_COLUMN = "Medium_Threshold"

# Preprocessing
MAX_FFILL_DAYS = 3
# Calendar alignment keeps the observed prices (used for targets) unfilled and
# adds forward-filled copies, named with this suffix, for use as predictors.
FILLED_SUFFIX = "_Filled"
OBSERVED_COLUMN = "Is_Observed"

# Series identity (used for grouping, not as model inputs)
SERIES_KEYS = ["State", "District", "Market", "Commodity", "Variety", "Grade"]

# Raw CSV columns after name normalisation
DATE_COLUMN = "Arrival_Date"
PRICE_COLUMNS = ["Min_Price", "Max_Price", "Modal_Price"]
CATEGORICAL_COLUMNS = SERIES_KEYS

# Name standardisation: values in these columns are trimmed, have repeated
# spaces collapsed and are case-folded; known spelling variants (keyed by the
# case-folded form) are then mapped to one canonical name.
NAME_COLUMNS = SERIES_KEYS
NAME_ALIASES: dict[str, dict[str, str]] = {
    "State": {
        "chattisgarh": "Chhattisgarh",
        "orissa": "Odisha",
        "pondicherry": "Puducherry",
        "uttrakhand": "Uttarakhand",
        "jammu & kashmir": "Jammu and Kashmir",
        "nct of delhi": "Delhi",
    },
    "Commodity": {
        "bhindi": "Bhindi(Ladies Finger)",
        "ladies finger": "Bhindi(Ladies Finger)",
    },
}

# Feature names (proposal feature table)
SPREAD_COLUMN = "Price_Spread"
SPREAD_RATIO_COLUMN = "Spread_Ratio"
MONTH_COLUMN = "Month"
YEAR_COLUMN = "Year"
DAY_OF_YEAR_COLUMN = "Day_of_Year"
SEASON_COLUMN = "Season"

# Lag features (features 8 to 10): the modal price this many calendar days
# before the prediction date, within the same series.
LAG_DAYS = [1, 7, 30]
LAG_COLUMN_TEMPLATE = "Modal_Lag_{days}"

# Rolling-window features (features 11 to 14). Windows are calendar days
# ending on (and including) the prediction date, within the same series, so
# they use no information after that date.
MA_WINDOWS = [7, 30]
MA_COLUMN_TEMPLATE = "MA_{days}"
VOLATILITY_WINDOW = 30
VOLATILITY_COLUMN = "Volatility_30"
# Price momentum is the percentage change (in percent) of the modal price
# over this many calendar days.
MOMENTUM_DAYS = 7
MOMENTUM_COLUMN = "Price_Momentum"
# Minimum number of observed prices in a window for the statistic to be
# reported (a standard deviation needs at least two).
MA_MIN_PERIODS = 1
VOLATILITY_MIN_PERIODS = 2

# Month-to-season mapping for India, following the four seasons used by the
# India Meteorological Department (IMD): Winter (January-February), Summer or
# pre-monsoon (March-May), Monsoon or south-west monsoon (June-September) and
# Post-monsoon (October-December).
SEASONS = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
SEASON_BY_MONTH: dict[int, str] = {
    1: "Winter", 2: "Winter",
    3: "Summer", 4: "Summer", 5: "Summer",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Post-monsoon", 11: "Post-monsoon", 12: "Post-monsoon",
}

# CSV to Parquet conversion
CSV_CHUNK_ROWS = 1_000_000
DATE_FORMATS = ["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y"]
INTERIM_PARQUET = DATA_INTERIM / "prices.parquet"

# Chronological split, confirmed in notebook 02_eda_distributions: the
# development period ends with 2023 and the final test period runs from
# 2024 to the last record. Coverage is stable in both (over 4 million source
# records a year from 2017), and the test period keeps almost two full years.
DEV_END = "2023-12-31"
TEST_START = "2024-01-01"
N_CV_FOLDS = 5

# Modelling subset, chosen in notebook 02_eda_distributions from coverage in
# the development period only (applied by agromaster.subset):
# * records from SUBSET_START on (coverage is thin before 2010);
# * the eight commodities with the most days in dense series, named as in
#   the source data;
# * per commodity, the SUBSET_SERIES_PER_COMMODITY series with the most
#   reporting days between SUBSET_START and DEV_END, among series with at
#   least SUBSET_MIN_REPORTING_DAYS reporting days and at least
#   SUBSET_MIN_COMPLETENESS of the days between their first and last report.
SUBSET_START = "2010-01-01"
SUBSET_COMMODITIES = [
    "Potato",
    "Onion",
    "Tomato",
    "Brinjal",
    "Wheat",
    "Paddy (Dhan)(Common)",
    "Green Chilli",
    "Rice",
]
SUBSET_MIN_REPORTING_DAYS = 365
SUBSET_MIN_COMPLETENESS = 0.5
SUBSET_SERIES_PER_COMMODITY = 25

# Model inputs (proposal feature table). Price features are named after the
# observed columns; when the forward-filled predictor copies are present the
# models use those instead (see agromaster.models.feature_columns).
PRICE_FEATURES = list(PRICE_COLUMNS)
NUMERICAL_FEATURES = [
    *PRICE_FEATURES,
    SPREAD_COLUMN,
    SPREAD_RATIO_COLUMN,
    *[LAG_COLUMN_TEMPLATE.format(days=d) for d in LAG_DAYS],
    *[MA_COLUMN_TEMPLATE.format(days=d) for d in MA_WINDOWS],
    VOLATILITY_COLUMN,
    MOMENTUM_COLUMN,
    MONTH_COLUMN,
    YEAR_COLUMN,
    DAY_OF_YEAR_COLUMN,
]
CATEGORICAL_FEATURES = [COMMODITY_COLUMN, "State", SEASON_COLUMN]
# Ordinal code given to categories not seen (or missing) in the training fold.
UNKNOWN_CATEGORY_CODE = -1
# Value used to fill missing categories before one-hot encoding.
MISSING_CATEGORY = "__missing__"

# Risk-persistence baseline: the current modal price at the prediction date
# divided by the same HISTORY_DAYS history mean used for the label.
CURRENT_RATIO_COLUMN = "Current_Ratio"

# Logistic regression baseline: L2-regularised multinomial model with
# balanced class weights, fitted on the one-hot and scaled inputs.
LOGREG_C = 1.0
LOGREG_MAX_ITER = 1000
CLASS_WEIGHT = "balanced"

# Random Forest: starting hyperparameters (number of trees, maximum depth and
# minimum leaf size are tuned later with the chronological CV folds). Balanced
# class weights handle the rarity of the High risk class.
RF_N_ESTIMATORS = 300
RF_MAX_DEPTH: int | None = 20
RF_MIN_SAMPLES_LEAF = 5
RF_N_JOBS = -1

# XGBoost: starting hyperparameters (learning rate, tree depth, number of
# estimators and regularisation strength are tuned later with randomised
# search on the chronological CV folds). The number of estimators is an upper
# bound: when a validation frame is given, boosting stops early once the
# validation loss has not improved for XGB_EARLY_STOPPING_ROUNDS rounds.
# Balanced class weights (from the training labels) are passed as sample
# weights to handle the rarity of the High risk class.
XGB_N_ESTIMATORS = 1000
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 6
XGB_REG_LAMBDA = 1.0
XGB_EARLY_STOPPING_ROUNDS = 50
XGB_EVAL_METRIC = "mlogloss"
XGB_TREE_METHOD = "hist"
XGB_N_JOBS = -1

# Evaluation (proposal "Evaluation metrics"): per-class and macro-averaged
# precision, recall and F1, accuracy and the confusion matrix. Macro F1 and
# recall of the High risk class are the main comparison measures. A metric
# whose denominator is zero (for example precision of a class that is never
# predicted) is reported as this value instead of raising a warning.
HIGH_RISK_LABEL = "High"
MACRO_ROW = "Macro"
METRIC_ZERO_DIVISION = 0.0

# Grouped reports (proposal "Evaluation metrics"): results are reported per
# commodity and per period, not only as one overall figure. Periods are
# calendar years of the prediction date by default (a pandas period alias).
PERIOD_FREQ = "Y"
PERIOD_COLUMN = "Period"

# Command-line pipeline (``python -m agromaster <stage>``). Each stage reads
# the output of the stage before it, so the stages run in this order.
PIPELINE_STAGES = ["download", "convert", "clean", "features", "train", "evaluate"]
CLEAN_PARQUET = DATA_PROCESSED / "clean.parquet"
FEATURES_PARQUET = DATA_PROCESSED / "features.parquet"
REPORTS = ROOT / "reports"
# The clean stage writes the selected subset series and their coverage here.
SUBSET_SERIES_FILE = REPORTS / "subset_series.csv"
# The final models are fitted on the whole development period with label
# thresholds fitted on that period only, and saved under MODELS.
THRESHOLDS_FILE = MODELS / "risk_thresholds.parquet"
MODEL_FILE_TEMPLATE = "{name}.joblib"
MODEL_NAMES = ["majority", "persistence", "logistic", "random_forest", "xgboost"]

# Model interpretation (proposal "Model interpretation"): impurity or gain
# feature importance from the fitted tree models, and SHAP values from a
# tree explainer on a random sample of rows (exact SHAP for a large forest is
# too slow to run on every test row). Exact tree SHAP for the tuned Random
# Forest (200 deep trees) takes about two seconds a row, so it is explained
# on a smaller sample than XGBoost. A serious miss is a row whose true class
# is SERIOUS_MISS_TRUE but which was predicted SERIOUS_MISS_PRED.
SHAP_SAMPLE_ROWS = 2000
SHAP_SAMPLE_ROWS_FOREST = 300
SERIOUS_MISS_TRUE = "High"
SERIOUS_MISS_PRED = "Low"
