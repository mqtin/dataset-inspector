"""Core analysis logic for dataset inspection."""

from __future__ import annotations

import logging
import os
import re
import warnings
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, TextIO

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Version of the JSON report layout (``AnalysisResult.to_dict()``). Bumped only on a
# breaking change to existing keys; adding a key keeps the version.
SCHEMA_VERSION = 2

# Checks accepted by ``AnalysisResult.failed_checks()`` and the CLI's --fail-on.
CHECKS = ("missing", "duplicates", "imbalance", "anomalies")


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class ColumnStats:
    """Descriptive statistics for a single numeric column."""

    column: str
    mean: float
    std: float
    min: float
    max: float
    median: float
    q25: float
    q75: float


@dataclass
class MissingInfo:
    """Missing-value summary for a single column."""

    column: str
    count: int
    percentage: float


@dataclass
class AnomalyInfo:
    """Rows flagged as potential anomalies in a column."""

    column: str
    row_indices: list[int]  # 0-based row positions, header excluded
    method: str  # "iqr" or "zscore"


@dataclass
class ImbalanceInfo:
    """A column whose minority/majority class count ratio is below the threshold."""

    column: str
    # class -> count, most frequent first. Classes are written as strings (str(value));
    # classes of different types with the same text get their type: "1 (int)", "1 (str)"
    value_counts: dict[str, int]
    minority_majority_ratio: float  # rounded to 4 decimals


def _check_percentage(name: str, value: float) -> None:
    if not 0 <= value <= 100:
        raise ValueError(f"{name} must be a percentage in [0, 100], got {value}")


def _above(count: int, total: int, max_percentage: float) -> bool:
    """Tell whether *count* is more than *max_percentage* % of *total*."""
    return count * 100 > max_percentage * total


@dataclass
class AnalysisResult:
    """Aggregated result of a full dataset analysis."""

    shape: tuple[int, int]
    dtypes: dict[str, str]
    basic_stats: list[ColumnStats] = field(default_factory=list)
    missing: list[MissingInfo] = field(default_factory=list)
    duplicate_row_count: int = 0
    # (first occurrence, duplicate) as 0-based row positions, header excluded
    duplicate_pairs: list[tuple[int, int]] = field(default_factory=list)
    class_imbalance: list[ImbalanceInfo] = field(default_factory=list)
    anomalies: list[AnomalyInfo] = field(default_factory=list)
    ignored_columns: dict[str, str] = field(default_factory=dict)  # column -> reason

    # ----- convenience helpers ----- #
    def print_report(self, file: TextIO | None = None) -> None:
        """Print the human-readable report (same as the CLI) to *file* or stdout."""
        from dataset_inspector.report import print_report

        print_report(self, file=file)

    def to_json(self, path: str | os.PathLike[str] | None = None) -> str:
        """Return the report as a strict JSON string, also writing it to *path* if given."""
        from dataset_inspector.report import export_json, to_json

        if path is not None:
            export_json(self, path)
        return to_json(self)

    def failed_checks(
        self,
        checks: str | Iterable[str] = CHECKS,
        *,
        max_missing: float = 0.0,
        max_duplicates: float = 0.0,
    ) -> list[str]:
        """Return the checks among *checks* that found an issue.

        *checks* is one name or several among ``"missing"``, ``"duplicates"``,
        ``"imbalance"`` and ``"anomalies"`` (default: all of them).  The result keeps
        that canonical order, so ``result.failed_checks() == []`` means a clean dataset::

            >>> result.failed_checks(["missing", "duplicates"])
            ['duplicates']

        *max_missing* and *max_duplicates* are the percentages of issues tolerated,
        from 0 (the default: any issue fails) to 100.  ``"missing"`` fails when a
        column has more than *max_missing* % of missing values, ``"duplicates"``
        when more than *max_duplicates* % of the rows are duplicates::

            >>> result.failed_checks(max_missing=5, max_duplicates=0.1)

        Raises:
            ValueError: unknown check name, or a percentage outside [0, 100].
        """
        names = {checks} if isinstance(checks, str) else set(checks)
        unknown = sorted(names.difference(CHECKS))
        if unknown:
            raise ValueError(
                f"Unknown check(s): {', '.join(unknown)} (choose from {', '.join(CHECKS)})"
            )
        _check_percentage("max_missing", max_missing)
        _check_percentage("max_duplicates", max_duplicates)
        found = {
            "missing": bool(self._missing_above(max_missing)),
            "duplicates": _above(self.duplicate_row_count, self.shape[0], max_duplicates),
            "imbalance": bool(self.class_imbalance),
            "anomalies": bool(self.anomalies),
        }
        return [c for c in CHECKS if c in names and found[c]]

    def _missing_above(self, max_missing: float) -> list[MissingInfo]:
        """Columns with more than *max_missing* % of missing values (exact counts, not
        the rounded ``MissingInfo.percentage``)."""
        return [m for m in self.missing if _above(m.count, self.shape[0], max_missing)]

    # ----- serialisation helpers ----- #
    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation suitable for JSON export."""
        return {
            "schema_version": SCHEMA_VERSION,
            "shape": list(self.shape),
            "dtypes": self.dtypes,
            "basic_stats": [vars(s) for s in self.basic_stats],
            "missing": [vars(m) for m in self.missing],
            "duplicate_row_count": self.duplicate_row_count,
            "ignored_columns": self.ignored_columns,
            "duplicate_pairs": self.duplicate_pairs,
            "class_imbalance": [vars(i) for i in self.class_imbalance],
            "anomalies": [{**vars(a), "count": len(a.row_indices)} for a in self.anomalies],
        }


# ---------------------------------------------------------------------------
# Public analysis API
# ---------------------------------------------------------------------------


DEFAULT_SEP = ","
DEFAULT_ENCODING = "utf-8"
_LIKELY_SEPARATORS = (",", ";", "\t", "|")


def separator_hint(df: pd.DataFrame, sep: str) -> str | None:
    """Return a message when *df*, read with *sep*, looks read with the wrong separator.

    A file read with the wrong separator comes out as a single column whose header
    still contains the real one (``a;b;label``).
    """
    if df.shape[1] != 1:
        return None
    header = str(df.columns[0])
    for candidate in _LIKELY_SEPARATORS:
        if candidate != sep and candidate in header:
            shown = "\\t" if candidate == "\t" else candidate
            return (
                f"only one column was found, but its header contains {shown!r}: the file is "
                f"probably {shown!r}-separated (set the separator with --sep or sep=)"
            )
    return None


def load_csv(
    path: str | os.PathLike[str],
    sep: str = DEFAULT_SEP,
    encoding: str = DEFAULT_ENCODING,
) -> pd.DataFrame:
    """Read a CSV file into a DataFrame.

    Warns (``UserWarning``) when the file looks read with the wrong separator.
    """
    logger.info("Loading CSV from %s", path)
    df = pd.read_csv(path, sep=sep, encoding=encoding)
    logger.info("Loaded %d rows x %d columns", *df.shape)
    hint = separator_hint(df, sep)
    if hint:
        warnings.warn(hint, UserWarning, stacklevel=3)  # caller of inspect()
    return df


# Default thresholds, all overridable through analyze() / the CLI.
DEFAULT_IMBALANCE_THRESHOLD = 0.4
DEFAULT_MAX_CATEGORIES = 20
DEFAULT_IQR_FACTOR = 1.5
DEFAULT_Z_THRESHOLD = 3.0

_ID_EXACT_NAMES = {"id", "uuid", "guid", "index", "key"}


def _looks_like_id_name(name: object) -> bool:
    raw = str(name).strip()
    low = raw.lower()
    return (
        low in _ID_EXACT_NAMES
        or low.startswith("unnamed:")  # index column written by DataFrame.to_csv()
        or re.search(r"[_\-\s]id$", low) is not None  # user_id, user-id, user id
        or re.search(r"[a-z0-9]I[dD]$", raw) is not None  # userId, userID
    )


def detect_id_columns(df: pd.DataFrame) -> list[str]:
    """Return columns that look like row identifiers.

    A column is considered an identifier when its name looks like one (``id``,
    ``user_id``, ``userId``, ``Unnamed: 0``…) **and** its values are all
    non-null, unique and integer or text.  Such columns make every row unique
    and add noise to statistics, so they are excluded from most checks.
    """
    ids: list[str] = []
    for col in df.columns:
        s = df[col]
        if not _looks_like_id_name(col):
            continue
        if not (
            pd.api.types.is_integer_dtype(s)
            or pd.api.types.is_object_dtype(s)
            or pd.api.types.is_string_dtype(s)
        ):
            continue
        if len(s) and s.notna().all() and s.is_unique:
            ids.append(col)
    return ids


def compute_basic_stats(df: pd.DataFrame) -> list[ColumnStats]:
    """Compute descriptive statistics for every numeric column."""
    stats: list[ColumnStats] = []
    numeric = df.select_dtypes(include="number")
    for col in numeric.columns:
        s = numeric[col]
        if s.notna().sum() == 0:  # all-missing column: nothing to compute
            nan = float("nan")
            stats.append(ColumnStats(str(col), nan, nan, nan, nan, nan, nan, nan))
            continue
        stats.append(
            ColumnStats(
                column=str(col),
                mean=float(s.mean()),
                std=float(s.std()),
                min=float(s.min()),
                max=float(s.max()),
                median=float(s.median()),
                q25=float(s.quantile(0.25)),
                q75=float(s.quantile(0.75)),
            )
        )
    return stats


def detect_missing(df: pd.DataFrame) -> list[MissingInfo]:
    """Return missing-value counts for columns that have any."""
    result: list[MissingInfo] = []
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            result.append(
                MissingInfo(
                    column=str(col),
                    count=n_missing,
                    percentage=round(n_missing / len(df) * 100, 2),
                )
            )
    return result


def detect_duplicates(df: pd.DataFrame) -> tuple[int, list[tuple[int, int]]]:
    """Return the count of duplicated rows and the (original, duplicate) index pairs."""
    if df.empty or df.shape[1] == 0:
        return 0, []
    # Group identical rows exactly (no hash-collision risk); NaN == NaN here.
    group_ids = df.groupby(list(df.columns), dropna=False, sort=False).ngroup().to_numpy()
    positions = np.arange(len(df))
    is_dup = pd.Series(group_ids).duplicated(keep="first").to_numpy()
    if not is_dup.any():
        return 0, []
    first_pos = pd.Series(positions).groupby(group_ids).transform("min").to_numpy()
    pairs = [(int(first_pos[p]), int(p)) for p in positions[is_dup]]
    return len(pairs), pairs


def _class_labels(classes: Iterable[Any]) -> list[str]:
    """Return one distinct text per class, to key ``ImbalanceInfo.value_counts``.

    A class is written as ``str(value)``.  Classes of different types can have the
    same text (``1`` and ``"1"`` in a column of mixed types): each of them then gets
    its type name, ``"1 (int)"`` and ``"1 (str)"``, so that no count is lost.
    """
    values = list(classes)
    texts = [str(v) for v in values]
    shared = {t for t, n in Counter(texts).items() if n > 1}
    labels: list[str] = []
    seen: set[str] = set()
    for value, text in zip(values, texts, strict=True):
        label = f"{text} ({type(value).__name__})" if text in shared else text
        # Still taken (same type name, or a class whose text spells this label): number it.
        unique, n = label, 2
        while unique in seen:
            unique, n = f"{label} #{n}", n + 1
        seen.add(unique)
        labels.append(unique)
    return labels


def detect_class_imbalance(
    df: pd.DataFrame,
    target: str | None = None,
    threshold: float = DEFAULT_IMBALANCE_THRESHOLD,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
) -> list[ImbalanceInfo]:
    """Check for class imbalance on the *target* column.

    If *target* is ``None`` the function scans object / category columns with
    low cardinality (<= *max_categories* unique values) and reports any that
    look imbalanced.

    *threshold* is the maximum acceptable ratio of the minority class count to
    the majority class count.  A ratio below this value is flagged.  Returns an
    empty list when no column is imbalanced.
    """
    candidates = (
        [target]
        if target is not None
        else [
            c
            for c in df.select_dtypes(include=["object", "string", "category", "bool"]).columns
            if df[c].nunique() <= max_categories
        ]
    )

    if target is not None and target not in df.columns:
        raise ValueError(f"Target column not found in dataset: {target}")

    results: list[ImbalanceInfo] = []
    for col in candidates:
        counts = df[col].value_counts()
        if len(counts) < 2:
            continue
        ratio = float(counts.min() / counts.max())
        if ratio < threshold:
            results.append(
                ImbalanceInfo(
                    column=str(col),
                    value_counts=dict(
                        zip(_class_labels(counts.index), (int(v) for v in counts), strict=True)
                    ),
                    minority_majority_ratio=round(ratio, 4),
                )
            )
    return results


def detect_anomalies(
    df: pd.DataFrame,
    method: str = "iqr",
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    iqr_factor: float = DEFAULT_IQR_FACTOR,
) -> list[AnomalyInfo]:
    """Flag rows with potential anomalies in numeric columns.

    Supports two methods:
    - ``iqr``:  values outside [Q1 - k*IQR, Q3 + k*IQR] with k = *iqr_factor*
    - ``zscore``: absolute z-score > *z_threshold*

    Boolean and binary (two distinct values or fewer) columns are skipped: they
    are flags or labels, and their rarer value is not an outlier.
    """
    if method not in ("iqr", "zscore"):
        raise ValueError(f"Unknown anomaly method: {method!r}")

    anomalies: list[AnomalyInfo] = []
    numeric = df.select_dtypes(include="number", exclude="bool")

    for col in numeric.columns:
        full = numeric[col]
        s = full.dropna()
        if s.nunique() <= 2:
            continue

        # Masks are computed on the full column (NaN compares False) so that
        # flagged rows are reported as positions, whatever the DataFrame index.
        if method == "iqr":
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            lower, upper = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
            mask = (full < lower) | (full > upper)
        else:
            z = np.abs((full - s.mean()) / s.std())
            mask = z > z_threshold

        flagged = [int(i) for i in np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False))]
        if flagged:
            anomalies.append(AnomalyInfo(column=str(col), row_indices=flagged, method=method))

    return anomalies


def analyze(
    df: pd.DataFrame,
    target: str | None = None,
    anomaly_method: str = "iqr",
    ignore_cols: list[str] | None = None,
    auto_ignore_ids: bool = True,
    imbalance_threshold: float = DEFAULT_IMBALANCE_THRESHOLD,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
    iqr_factor: float = DEFAULT_IQR_FACTOR,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> AnalysisResult:
    """Run the full analysis pipeline on *df* and return an ``AnalysisResult``.

    Columns in *ignore_cols*, plus identifier-like columns when
    *auto_ignore_ids* is true, are excluded from duplicate detection,
    statistics, anomaly detection and automatic class-imbalance detection.
    They are still listed in dtypes and checked for missing values.

    Thresholds: a class is imbalanced when minority/majority count ratio is
    below *imbalance_threshold* (0 < t <= 1); automatic imbalance detection only
    considers text/categorical columns with at most *max_categories* distinct
    values; IQR outliers fall outside ``[Q1 - k*IQR, Q3 + k*IQR]`` with
    k = *iqr_factor*; z-score outliers have ``|z| > z_threshold``.
    """
    if not 0 < imbalance_threshold <= 1:
        raise ValueError(f"imbalance_threshold must be in (0, 1], got {imbalance_threshold}")
    if max_categories < 2:
        raise ValueError(f"max_categories must be >= 2, got {max_categories}")
    if iqr_factor <= 0:
        raise ValueError(f"iqr_factor must be > 0, got {iqr_factor}")
    if z_threshold <= 0:
        raise ValueError(f"z_threshold must be > 0, got {z_threshold}")
    logger.info("Starting analysis …")
    if target is not None and target not in df.columns:
        raise ValueError(f"Target column not found in dataset: {target}")
    if target is not None and target in (ignore_cols or []):
        raise ValueError(f"Target column cannot be ignored: {target}")
    ignored: dict[Any, str] = {}  # column, as named in df -> reason
    unknown = [c for c in ignore_cols or [] if c not in df.columns]
    if unknown:
        raise ValueError(f"Columns to ignore not found in dataset: {', '.join(unknown)}")
    for col in ignore_cols or []:
        ignored[col] = "user"
    if auto_ignore_ids:
        for col in detect_id_columns(df):
            if col != target:
                ignored.setdefault(col, "id-like")
    if ignored:
        logger.info("Ignoring columns: %s", ignored)

    work = df.drop(columns=list(ignored))
    dup_count, dup_pairs = detect_duplicates(work)
    # ±inf values make numpy emit RuntimeWarnings; results are NaN and reported as such.
    with np.errstate(invalid="ignore", divide="ignore"):
        basic_stats = compute_basic_stats(work)
        anomalies = detect_anomalies(
            work, method=anomaly_method, z_threshold=z_threshold, iqr_factor=iqr_factor
        )
    return AnalysisResult(
        shape=df.shape,
        dtypes={str(c): str(d) for c, d in df.dtypes.items()},
        basic_stats=basic_stats,
        missing=detect_missing(df),
        duplicate_row_count=dup_count,
        duplicate_pairs=dup_pairs,
        class_imbalance=detect_class_imbalance(
            work, target=target, threshold=imbalance_threshold, max_categories=max_categories
        ),
        anomalies=anomalies,
        ignored_columns={str(c): reason for c, reason in ignored.items()},
    )
