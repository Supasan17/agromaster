"""Tests for feature importance, SHAP values and error analysis.

Every test fits tiny tree models on a small synthetic frame whose label
depends on the price momentum only, so no real data is needed.
"""
import numpy as np
import pandas as pd
import pytest

from agromaster import config, interpret, models

LABEL = config.LABEL_COLUMN


def make_frame(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Frame with every model input column and a momentum-driven label."""
    rng = np.random.default_rng(seed)
    numerical, _ = models.feature_columns(pd.DataFrame())
    df = pd.DataFrame(
        rng.normal(100.0, 10.0, size=(n, len(numerical))), columns=numerical
    )
    momentum = rng.normal(0.0, 1.0, size=n)
    df[config.MOMENTUM_COLUMN] = momentum
    df[config.COMMODITY_COLUMN] = rng.choice(["Onion", "Potato"], size=n)
    df["State"] = rng.choice(["Kerala", "Punjab"], size=n)
    df[config.SEASON_COLUMN] = rng.choice(config.SEASONS, size=n)
    labels = np.where(
        momentum < -0.9, "High", np.where(momentum < -0.3, "Medium", "Low")
    )
    df[LABEL] = pd.Categorical(labels, categories=config.RISK_LABELS, ordered=True)
    return df


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_frame()


@pytest.fixture(scope="module")
def fitted(frame: pd.DataFrame) -> dict:
    return {
        "random_forest": models.fit_random_forest(
            frame, n_estimators=10, max_depth=4, min_samples_leaf=2
        ),
        "xgboost": models.fit_xgboost(frame, n_estimators=20, max_depth=3),
    }


@pytest.mark.parametrize("name", ["random_forest", "xgboost"])
def test_tree_feature_importance_finds_momentum(fitted: dict, name: str) -> None:
    importance = interpret.tree_feature_importance(fitted[name])
    assert importance.index[0] == config.MOMENTUM_COLUMN
    assert importance[interpret.IMPORTANCE_COLUMN].sum() == pytest.approx(1.0)
    assert importance[interpret.IMPORTANCE_COLUMN].is_monotonic_decreasing
    assert set(importance.index) == set(
        interpret.encoded_feature_names(fitted[name])
    )


def test_sample_rows_is_reproducible_and_bounded(frame: pd.DataFrame) -> None:
    a = interpret.sample_rows(frame, n=30, seed=1)
    b = interpret.sample_rows(frame, n=30, seed=1)
    assert len(a) == 30
    assert a.index.equals(b.index)
    assert interpret.sample_rows(frame, n=1000) is frame


@pytest.mark.parametrize("name", ["random_forest", "xgboost"])
def test_shap_values_cover_every_class_and_row(
    frame: pd.DataFrame, fitted: dict, name: str
) -> None:
    rows = frame.iloc[:25]
    values = interpret.shap_values(fitted[name], rows)
    assert list(values) == config.RISK_LABELS
    features = interpret.encoded_feature_names(fitted[name])
    for shap_frame in values.values():
        assert shap_frame.index.equals(rows.index)
        assert list(shap_frame.columns) == features
        assert np.isfinite(shap_frame.to_numpy()).all()


def test_random_forest_shap_adds_up_to_probabilities(
    frame: pd.DataFrame, fitted: dict
) -> None:
    model = fitted["random_forest"]
    rows = frame.iloc[:10]
    values = interpret.shap_values(model, rows)
    proba = pd.DataFrame(
        model.predict_proba(rows), columns=model.classes_, index=rows.index
    )
    for label, shap_frame in values.items():
        base = proba[label] - shap_frame.sum(axis=1)
        # The base value (expected output) is the same for every row.
        assert base.max() - base.min() == pytest.approx(0.0, abs=1e-6)


def test_mean_abs_shap_ranks_momentum_first(
    frame: pd.DataFrame, fitted: dict
) -> None:
    values = interpret.shap_values(fitted["xgboost"], frame)
    summary = interpret.mean_abs_shap(values)
    assert list(summary.columns) == [*config.RISK_LABELS, interpret.OVERALL_COLUMN]
    assert summary.index[0] == config.MOMENTUM_COLUMN
    assert (summary >= 0).all().all()
    assert summary[interpret.OVERALL_COLUMN].is_monotonic_decreasing


def test_mean_abs_shap_by_group() -> None:
    values = pd.DataFrame({"a": [1.0, -3.0, 2.0], "b": [0.0, 1.0, -1.0]})
    groups = pd.Series(["x", "x", "y"], name="Commodity")
    out = interpret.mean_abs_shap_by_group(values, groups)
    assert out.loc["x", "a"] == pytest.approx(2.0)
    assert out.loc["y", "b"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        interpret.mean_abs_shap_by_group(values, groups.set_axis([5, 6, 7]))


def test_serious_misses_and_comparison() -> None:
    y_true = pd.Series(["High", "High", "High", "Low", "Medium"])
    y_pred = pd.Series(["Low", "High", "Medium", "Low", "Low"])
    mask = interpret.serious_misses(y_true, y_pred)
    assert mask.tolist() == [True, False, False, False, False]

    df = pd.DataFrame({"m": [-5.0, -1.0, 0.0, 2.0, 3.0]})
    out = interpret.compare_misses(df, y_true, y_pred, ["m"])
    assert out.loc["m", "Missed"] == -5.0
    assert out.loc["m", "Caught"] == -1.0
    assert out.loc["N"].tolist() == [1, 1]
    with pytest.raises(ValueError):
        interpret.serious_misses(y_true, y_pred.set_axis([9, 8, 7, 6, 5]))
