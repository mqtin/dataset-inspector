"""High-level entry point for using Dataset Inspector from Python."""

from __future__ import annotations

import os

import pandas as pd

from dataset_inspector.analyzer import (
    DEFAULT_DATE_ORDER,
    DEFAULT_ENCODING,
    DEFAULT_IMBALANCE_THRESHOLD,
    DEFAULT_IQR_FACTOR,
    DEFAULT_MAX_CATEGORIES,
    DEFAULT_QUASI_CONSTANT_THRESHOLD,
    DEFAULT_SEP,
    DEFAULT_Z_THRESHOLD,
    AnalysisResult,
    analyze,
    load_dataset,
)


def inspect(
    data: pd.DataFrame | str | os.PathLike[str],
    *,
    target: str | None = None,
    anomaly_method: str = "iqr",
    ignore_cols: list[str] | None = None,
    auto_ignore_ids: bool = True,
    duplicate_cols: list[str] | None = None,
    imbalance_threshold: float = DEFAULT_IMBALANCE_THRESHOLD,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
    iqr_factor: float = DEFAULT_IQR_FACTOR,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    quasi_constant_threshold: float = DEFAULT_QUASI_CONSTANT_THRESHOLD,
    date_order: str = DEFAULT_DATE_ORDER,
    sep: str = DEFAULT_SEP,
    encoding: str = DEFAULT_ENCODING,
    format: str | None = None,
) -> AnalysisResult:
    """Inspect a dataset and return an :class:`AnalysisResult`.

    *data* is a pandas DataFrame or the path to a CSV, JSON, JSON Lines or Parquet
    file.  The options are the same as the command-line ones::

        >>> from dataset_inspector import inspect
        >>> result = inspect("data.csv", target="label")
        >>> result.print_report()           # same output as the CLI
        >>> result.duplicate_pairs          # [(first_row, duplicate_row), ...]
        >>> result.to_json("report.json")   # strict JSON, also returned as a string

    *format*, *sep* and *encoding* are used to read *data* when it is a path, and
    ignored for a DataFrame.  *format* is ``"csv"``, ``"json"`` (an array of
    objects, one per row), ``"jsonl"`` (one object per line) or ``"parquet"``
    (needs pyarrow); ``None`` picks it from the file extension (``.json``,
    ``.jsonl``/``.ndjson``, ``.parquet``/``.pq``, optionally followed by ``.gz``,
    ``.bz2`` or ``.xz``), and any other extension is read as CSV.  *sep* is
    used for CSV only, *encoding* for every format but Parquet.  A
    ``UserWarning`` is emitted when a CSV file comes out as a single column whose
    header contains another separator (``a;b;label``).

    Row numbers in the result are 0-based positions among the data rows: for a
    CSV file the header is excluded, and for JSON Lines blank lines are skipped.

    *duplicate_cols* finds duplicate rows on these columns only: rows with the
    same values in them, whatever their other columns (``None``: every column
    that is not ignored).

    *date_order* is how to read a column of dates written as text that read both
    day first and month first (``01/02/2024``): ``"dmy"`` (day first, the
    default) or ``"mdy"`` (month first).  Such a column has
    ``DateInfo.ambiguous`` set.

    Repeated column names are renamed as pandas renames a repeated CSV header
    (``a``, ``a.1``, ``a.2``…), with a ``UserWarning``; *target*,
    *ignore_cols* and *duplicate_cols* name the first such column.

    These exception types are part of the public contract (see "Stability" in
    the README); their messages are not.

    Raises:
        ValueError: unknown *target*, *ignore_cols* or *duplicate_cols* column, a
            *duplicate_cols* column also in *ignore_cols*, invalid threshold,
            unknown *anomaly_method*, *format* or *date_order*, *target* column with nested
            values, or a file whose content cannot be read (not valid CSV, JSON
            or Parquet, not one object per row, damaged compressed file).
            ``UnicodeDecodeError``, a subclass, when the file is not valid
            *encoding*.
        OSError: the file cannot be opened (``FileNotFoundError`` when it does
            not exist); some damaged ``.gz`` and ``.bz2`` files raise it too.
        ImportError: a Parquet file, and pyarrow is not installed.
    """
    df = (
        data
        if isinstance(data, pd.DataFrame)
        else load_dataset(data, format=format, sep=sep, encoding=encoding)
    )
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
        quasi_constant_threshold=quasi_constant_threshold,
        duplicate_cols=duplicate_cols,
        date_order=date_order,
    )
