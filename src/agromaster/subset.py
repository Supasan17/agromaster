"""Modelling subset chosen from coverage in the development period.

The proposal ("Data acquisition and handling") models a subset of
commodities and markets selected by historical coverage and reporting
completeness in the development period. Notebook ``02_eda_distributions``
chose the rule; this module applies it so the pipeline gives the same
subset:

1. only records dated from ``config.SUBSET_START`` are used;
2. only the commodities in ``config.SUBSET_COMMODITIES`` (raw names, as in
   the source) are considered;
3. coverage is measured per series (``config.SERIES_KEYS``) on records from
   ``config.SUBSET_START`` to ``config.DEV_END`` only, so the test period
   never influences the choice: reporting days, and completeness as
   reporting days over the calendar days between the first and last report;
4. series with at least ``config.SUBSET_MIN_REPORTING_DAYS`` reporting days
   and completeness of at least ``config.SUBSET_MIN_COMPLETENESS`` are ranked
   by reporting days within their commodity (ties by market name), and the top
   ``config.SUBSET_SERIES_PER_COMMODITY`` are kept.

The source table is too large for pandas, so coverage is computed with a
Polars lazy query and only the selected series are loaded into pandas.
"""
from pathlib import Path

import pandas as pd
import polars as pl

from agromaster import config

COVERAGE_COLUMNS = ["reporting_days", "span_days", "completeness"]


def _string_keys(keys: list[str]) -> list[pl.Expr]:
    """Cast series key columns to plain strings (categorical sets differ by row group)."""
    return [pl.col(k).cast(pl.String) for k in keys]


def series_coverage(
    prices: pl.LazyFrame,
    commodities: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Return reporting days, span and completeness per series.

    Only records of ``commodities`` dated from ``start`` to ``end``
    (inclusive; defaults ``config.SUBSET_COMMODITIES``,
    ``config.SUBSET_START`` and ``config.DEV_END``) count. A series' span is
    the number of calendar days from its first to its last report, and its
    completeness is reporting days divided by span.
    """
    keys = config.SERIES_KEYS
    date = config.DATE_COLUMN
    commodities = config.SUBSET_COMMODITIES if commodities is None else commodities
    lo = pd.Timestamp(start or config.SUBSET_START)
    hi = pd.Timestamp(end or config.DEV_END)
    coverage = (
        prices.filter(
            (pl.col(date) >= lo)
            & (pl.col(date) <= hi)
            & pl.col(config.COMMODITY_COLUMN).cast(pl.String).is_in(commodities)
        )
        .with_columns(_string_keys(keys))
        .group_by(keys)
        .agg(
            pl.col(date).dt.date().n_unique().alias("reporting_days"),
            pl.col(date).min().alias("_first"),
            pl.col(date).max().alias("_last"),
        )
        .with_columns(
            ((pl.col("_last") - pl.col("_first")).dt.total_days() + 1).alias("span_days")
        )
        .with_columns((pl.col("reporting_days") / pl.col("span_days")).alias("completeness"))
        .select(*keys, *COVERAGE_COLUMNS)
        .collect()
    )
    return coverage.to_pandas()


def select_series(
    coverage: pd.DataFrame,
    min_reporting_days: int | None = None,
    min_completeness: float | None = None,
    per_commodity: int | None = None,
) -> pd.DataFrame:
    """Keep the best-covered eligible series of each commodity.

    Series need at least ``min_reporting_days`` reporting days and
    completeness of at least ``min_completeness``; within each commodity
    they are ranked by reporting days (ties broken by market name, then the
    other series keys) and the first ``per_commodity`` are kept. Defaults come from
    ``config``. Returns the selected rows of ``coverage`` sorted by
    commodity and rank, with a fresh index.
    """
    min_days = (
        config.SUBSET_MIN_REPORTING_DAYS if min_reporting_days is None else min_reporting_days
    )
    min_complete = (
        config.SUBSET_MIN_COMPLETENESS if min_completeness is None else min_completeness
    )
    top = config.SUBSET_SERIES_PER_COMMODITY if per_commodity is None else per_commodity
    eligible = coverage[
        (coverage["reporting_days"] >= min_days) & (coverage["completeness"] >= min_complete)
    ]
    other_keys = ["Market"] + [
        k for k in config.SERIES_KEYS if k not in (config.COMMODITY_COLUMN, "Market")
    ]
    ranked = eligible.sort_values(
        [config.COMMODITY_COLUMN, "reporting_days", *other_keys],
        ascending=[True, False, *[True] * len(other_keys)],
        kind="stable",
    )
    return ranked.groupby(config.COMMODITY_COLUMN, sort=False).head(top).reset_index(drop=True)


def load_series(
    prices: pl.LazyFrame, series: pd.DataFrame, start: str | None = None
) -> pd.DataFrame:
    """Load every record of the ``series`` dated from ``start`` as pandas.

    ``start`` defaults to ``config.SUBSET_START``; records of both the
    development and the test period are returned. Series key columns come
    back as pandas categoricals.
    """
    keys = config.SERIES_KEYS
    lo = pd.Timestamp(start or config.SUBSET_START)
    wanted = pl.from_pandas(series[keys].astype(str)).lazy()
    out = (
        prices.filter(pl.col(config.DATE_COLUMN) >= lo)
        .with_columns(_string_keys(keys))
        .join(wanted, on=keys, how="inner")
        .collect()
        .to_pandas()
    )
    for key in keys:
        out[key] = out[key].astype("category")
    return out


def modelling_subset(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the modelling series from the Parquet at ``path`` and load them.

    ``path`` defaults to ``config.INTERIM_PARQUET``. Returns
    ``(records, series)``: the raw records of the selected series and the
    selected series with their development-period coverage.
    """
    prices = pl.scan_parquet(path or config.INTERIM_PARQUET)
    series = select_series(series_coverage(prices))
    return load_series(prices, series), series
