"""High-level entry point for using Dataset Inspector from Python."""

from __future__ import annotations

import os

import pandas as pd

from dataset_inspector.analyzer import (
    DEFAULT_IMBALANCE_THRESHOLD,
    DEFAULT_IQR_FACTOR,
    DEFAULT_MAX_CATEGORIES,
    DEFAULT_Z_THRESHOLD,
    AnalysisResult,
    analyze,
    load_csv,
)


def inspect(
    data: pd.DataFrame | str | os.PathLike[str],
    *,
    target: str | None = None,
    anomaly_method: str = "iqr",
    ignore_cols: list[str] | None = None,
    auto_ignore_ids: bool = True,
    imbalance_threshold: float = DEFAULT_IMBALANCE_THRESHOLD,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
    iqr_factor: float = DEFAULT_IQR_FACTOR,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> AnalysisResult:
    """Inspect a dataset and return an :class:`AnalysisResult`.

    *data* is a pandas DataFrame or the path to a CSV file.  The options are the
    same as the command-line ones::

        >>> from dataset_inspector import inspect
        >>> result = inspect("data.csv", target="label")
        >>> result.print_report()           # same output as the CLI
        >>> result.duplicate_pairs          # [(first_row, duplicate_row), ...]
        >>> result.to_json("report.json")   # strict JSON, also returned as a string

    Row numbers in the result are 0-based positions, header excluded.

    Raises:
        ValueError: unknown *target* or *ignore_cols* column, invalid threshold,
            or unknown *anomaly_method*.
        FileNotFoundError: *data* is a path that does not exist.
    """
    df = data if isinstance(data, pd.DataFrame) else load_csv(data)
    return analyze(
        df,
        target=target,
        anomaly_method=anomaly_method,
        ignore_cols=ignore_cols,
        auto_ignore_ids=auto_ignore_ids,
        imbalance_threshold=imbalance_threshold,
        max_categories=max_categories,
        iqr_factor=iqr_factor,
        z_threshold=z_threshold,
    )
