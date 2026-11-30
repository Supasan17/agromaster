"""Tests for the modelling subset rule in agromaster.subset."""
import pandas as pd
import polars as pl
import pytest

from agromaster import config
from agromaster.subset import load_series, select_series, series_coverage

KEYS = config.SERIES_KEYS


def series_row(market: str, commodity: str) -> dict[str, str]:
    """Return the key values of one synthetic series."""
    return {
        "State": "Punjab",
        "District": "Ludhiana",
        "Market": market,
        "Commodity": commodity,
        "Variety": "Other",
        "Grade": "FAQ",
    }


def records(market: str, commodity: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return one record per date for a synthetic series."""
    frame = pd.DataFrame([series_row(market, commodity)] * len(dates))
    frame[config.DATE_COLUMN] = dates
    frame["Modal_Price"] = 100.0
    return frame


@pytest.fixture
def prices() -> pl.LazyFrame:
    """Four series: dense, sparse, test-period-only and an excluded commodity."""
    dev_days = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    frames = [
        records("Dense", "Onion", dev_days),
        # Every fourth day: 92 reporting days, completeness about 0.25.
        records("Sparse", "Onion", dev_days[::4]),
        # Reported only in the test period, so it has no dev coverage.
        records("Late", "Onion", pd.date_range("2024-01-01", "2024-12-31", freq="D")),
        records("Dense", "Banana", dev_days),
        # Same-day duplicate must count as one reporting day.
        records("Dense", "Onion", dev_days[:1]),
    ]
    df = pd.concat(frames, ignore_index=True)
    for key in KEYS:
        df[key] = df[key].astype("category")
    return pl.from_pandas(df).lazy()


def test_series_coverage_uses_dev_period_and_commodities(prices: pl.LazyFrame) -> None:
    coverage = series_coverage(prices, ["Onion"], "2023-01-01", "2023-12-31")
    by_market = coverage.set_index("Market")
    assert set(by_market.index) == {"Dense", "Sparse"}
    assert by_market.loc["Dense", "reporting_days"] == 365
    assert by_market.loc["Dense", "completeness"] == pytest.approx(1.0)
    assert by_market.loc["Sparse", "reporting_days"] == 92
    assert by_market.loc["Sparse", "span_days"] == 365


def test_select_series_filters_and_ranks_per_commodity() -> None:
    coverage = pd.DataFrame(
        [
            {**series_row("A", "Onion"), "reporting_days": 400, "completeness": 0.9},
            {**series_row("B", "Onion"), "reporting_days": 500, "completeness": 0.8},
            {**series_row("C", "Onion"), "reporting_days": 450, "completeness": 0.3},
            {**series_row("D", "Onion"), "reporting_days": 100, "completeness": 1.0},
            {**series_row("E", "Onion"), "reporting_days": 420, "completeness": 0.6},
            {**series_row("A", "Wheat"), "reporting_days": 380, "completeness": 0.7},
        ]
    )
    chosen = select_series(coverage, min_reporting_days=365, min_completeness=0.5, per_commodity=2)
    assert chosen[["Commodity", "Market"]].values.tolist() == [
        ["Onion", "B"],
        ["Onion", "E"],
        ["Wheat", "A"],
    ]


def test_select_series_breaks_ties_by_market_name() -> None:
    coverage = pd.DataFrame(
        [
            {**series_row("Z", "Onion"), "reporting_days": 400, "completeness": 0.9},
            {**series_row("M", "Onion"), "reporting_days": 400, "completeness": 0.9,
             "State": "Rajasthan"},
        ]
    )
    chosen = select_series(coverage, min_reporting_days=1, min_completeness=0.0, per_commodity=1)
    assert chosen["Market"].tolist() == ["M"]


def test_load_series_returns_selected_series_from_start(prices: pl.LazyFrame) -> None:
    series = pd.DataFrame([series_row("Dense", "Onion")])
    loaded = load_series(prices, series, start="2023-07-01")
    assert set(loaded["Market"].astype(str)) == {"Dense"}
    assert set(loaded["Commodity"].astype(str)) == {"Onion"}
    assert loaded[config.DATE_COLUMN].min() == pd.Timestamp("2023-07-01")
    assert isinstance(loaded["Market"].dtype, pd.CategoricalDtype)
