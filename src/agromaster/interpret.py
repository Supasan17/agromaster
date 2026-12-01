"""Feature importance, SHAP values and error analysis for the tree models.

Follows the proposal's "Model interpretation" subsection. Feature importance
from the tree models and SHAP values explain which features drive the risk
predictions, overall, per risk class and per commodity, and an error
analysis looks at serious misses (High risk rows predicted as Low risk).

The functions take the fitted pipelines from :mod:`agromaster.models` (the
tree encoder followed by a Random Forest or XGBoost classifier). Importance
and SHAP values are reported on the encoded model inputs, so the three
categorical features appear once each, as their ordinal codes.

SHAP values are returned as a dict mapping each risk label in
``config.RISK_LABELS`` to a DataFrame with one row per explained input row
(keeping its index) and one column per encoded feature. A value is that
feature's contribution to the model output for that class: class
probability for the Random Forest and the raw margin (log-odds) for
XGBoost.
"""
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from agromaster import config

IMPORTANCE_COLUMN = "Importance"
MEAN_ABS_SHAP_COLUMN = "Mean_Abs_SHAP"
OVERALL_COLUMN = "Overall"


def _steps(model: Pipeline) -> tuple:
    """Return the fitted ``(encoder, classifier)`` of a tree-model pipeline."""
    return model.named_steps["encode"], model.named_steps["classify"]


def encoded_feature_names(model: Pipeline) -> list[str]:
    """Return the encoded model input names, in the classifier's order."""
    encoder, _ = _steps(model)
    return [str(name) for name in encoder.get_feature_names_out()]


def tree_feature_importance(model: Pipeline) -> pd.DataFrame:
    """Return the classifier's built-in feature importance, largest first.

    For the Random Forest this is the mean decrease in impurity; for XGBoost
    it is the classifier's ``feature_importances_`` (gain by default). The
    values are normalised to sum to one and the result has one
    ``IMPORTANCE_COLUMN`` indexed by encoded feature name.
    """
    _, classifier = _steps(model)
    values = np.asarray(classifier.feature_importances_, dtype="float64")
    total = values.sum()
    if total > 0:
        values = values / total
    out = pd.DataFrame(
        {IMPORTANCE_COLUMN: values},
        index=pd.Index(encoded_feature_names(model), name="Feature"),
    )
    return out.sort_values(IMPORTANCE_COLUMN, ascending=False)


def sample_rows(
    df: pd.DataFrame, n: int = config.SHAP_SAMPLE_ROWS, seed: int = config.SEED
) -> pd.DataFrame:
    """Return a reproducible random sample of at most ``n`` rows of ``df``."""
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed)


def _class_labels(classifier) -> list[str]:
    """Return the risk label of each classifier output, in output order.

    The Random Forest is fitted on the label strings; XGBoost is fitted on
    their positions in ``config.RISK_LABELS``.
    """
    classes = list(classifier.classes_)
    if all(isinstance(c, str) for c in classes):
        return classes
    return [config.RISK_LABELS[int(c)] for c in classes]


def shap_values(model: Pipeline, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return SHAP values of a fitted tree-model pipeline for each row of ``df``.

    ``df`` is encoded with the pipeline's own training-fitted encoder and
    explained with ``shap.TreeExplainer``. Sample large frames first with
    :func:`sample_rows`. The result maps every label in
    ``config.RISK_LABELS`` (in that order) to a frame of SHAP values with
    the index of ``df`` and one column per encoded feature.
    """
    encoder, classifier = _steps(model)
    x = encoder.transform(df)
    x.index = df.index
    raw = shap.TreeExplainer(classifier).shap_values(x)
    if isinstance(raw, list):
        raw = np.stack(raw, axis=-1)
    raw = np.asarray(raw, dtype="float64")
    by_label = {
        label: pd.DataFrame(raw[:, :, i], index=x.index, columns=x.columns)
        for i, label in enumerate(_class_labels(classifier))
    }
    return {label: by_label[label] for label in config.RISK_LABELS}


def mean_abs_shap(values: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the mean absolute SHAP value per feature and risk class.

    Columns are the risk labels plus ``OVERALL_COLUMN`` (the sum over
    classes), and rows are sorted by the overall value, largest first.
    """
    out = pd.DataFrame({label: frame.abs().mean() for label, frame in values.items()})
    out[OVERALL_COLUMN] = out.sum(axis=1)
    out.index.name = "Feature"
    return out.sort_values(OVERALL_COLUMN, ascending=False)


def mean_abs_shap_by_group(
    values: pd.DataFrame, groups: pd.Series
) -> pd.DataFrame:
    """Return the mean absolute SHAP value per feature within each group.

    ``values`` is the SHAP frame of one risk class and ``groups`` gives the
    group (for example the commodity) of each of its rows. The result has one
    row per group and one column per feature.
    """
    if not values.index.equals(groups.index):
        raise ValueError("SHAP values and groups must share the same index")
    keys = groups.astype("object").rename(groups.name or "Group")
    return values.abs().groupby(keys, observed=True).mean()


def serious_misses(
    y_true: pd.Series,
    y_pred: pd.Series,
    true_label: str = config.SERIOUS_MISS_TRUE,
    pred_label: str = config.SERIOUS_MISS_PRED,
) -> pd.Series:
    """Return a boolean mask of rows whose true class was missed seriously.

    A serious miss is a row labelled ``true_label`` (High risk by default)
    that the model predicted as ``pred_label`` (Low risk by default).
    """
    if not y_true.index.equals(y_pred.index):
        raise ValueError("True and predicted labels must share the same index")
    true = y_true.astype("object")
    pred = y_pred.astype("object")
    return ((true == true_label) & (pred == pred_label)).rename("Serious_Miss")


def compare_misses(
    df: pd.DataFrame,
    y_true: pd.Series,
    y_pred: pd.Series,
    columns: list[str],
    true_label: str = config.SERIOUS_MISS_TRUE,
    pred_label: str = config.SERIOUS_MISS_PRED,
) -> pd.DataFrame:
    """Compare feature medians of serious misses with the caught rows.

    Among rows labelled ``true_label``, the median of each column in
    ``columns`` is reported for the rows predicted ``pred_label`` (``Missed``)
    and the rows predicted ``true_label`` (``Caught``), with the number of
    rows in each group in the ``N`` row.
    """
    missed = serious_misses(y_true, y_pred, true_label, pred_label)
    caught = (y_true.astype("object") == true_label) & (
        y_pred.astype("object") == true_label
    )
    out = pd.DataFrame(
        {
            "Missed": df.loc[missed, columns].astype("float64").median(),
            "Caught": df.loc[caught, columns].astype("float64").median(),
        }
    )
    out.loc["N"] = [int(missed.sum()), int(caught.sum())]
    return out
