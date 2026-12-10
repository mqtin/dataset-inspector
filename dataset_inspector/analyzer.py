"""Core analysis logic for dataset inspection."""

from __future__ import annotations

import bz2
import gzip
import json
import logging
import lzma
import os
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, TextIO

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Version of the JSON report layout (``AnalysisResult.to_dict()``). Bumped only on a
# breaking change to existing keys; adding a key keeps the version.
SCHEMA_VERSION = 2

# Checks accepted by ``AnalysisResult.failed_checks()`` and the CLI's --fail-on.
CHECKS = ("missing", "duplicates", "imbalance", "anomalies", "constant")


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
class CategoricalStats:
    """Descriptive statistics for a text, categorical or boolean column."""

    column: str
    count: int  # non-missing values
    distinct: int  # distinct non-missing values
    # The most frequent values (at most TOP_VALUES) -> count, most frequent first. Values
    # are written as text; values of different types with the same text get their type.
    top_values: dict[str, int]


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


@dataclass
class ConstantInfo:
    """A column whose non-missing values are all, or nearly all, the same value."""

    column: str
    value: str  # the most frequent value, as text
    count: int  # rows holding it
    percentage: float  # its share of the non-missing values, rounded to 2 decimals
    distinct: int  # distinct non-missing values: 1 when the column is constant


@dataclass
class DateInfo:
    """A column holding dates: a datetime column, or text that reads as dates."""

    column: str
    # How the text writes the date: "YYYY-MM-DD", "DD/MM/YYYY"… (an optional time may
    # follow); None for a column that already holds dates (datetime dtype).
    format: str | None
    min: str  # earliest date, ISO 8601: "2024-01-31", or "2024-01-31T08:15:00" with a time
    max: str  # latest date, same form
    # Every value also reads with day and month swapped ("01/02/2024"), giving other
    # dates: the column was read in the order set by ``date_order``.
    ambiguous: bool = False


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
    constant_columns: list[ConstantInfo] = field(default_factory=list)
    date_columns: list[DateInfo] = field(default_factory=list)
    # Columns compared to find duplicate rows; None: every column that is not ignored
    duplicate_cols: list[str] | None = None
    categorical_stats: list[CategoricalStats] = field(default_factory=list)

    # ----- convenience helpers ----- #
    def print_report(self, file: TextIO | None = None) -> None:
        """Print the human-readable report (same as the CLI) to *file* or stdout."""
        from dataset_inspector.report import print_report

        print_report(self, file=file)

    def to_json(self, path: str | os.PathLike[str] | None = None) -> str:
        """Return the report as a strict JSON string, also writing it to *path* if given.

        Raises:
            OSError: *path* cannot be written.
        """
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
        ``"imbalance"``, ``"anomalies"`` and ``"constant"`` (default: all of them).
        The result keeps that canonical order, so ``result.failed_checks() == []``
        means a clean dataset::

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
            "constant": bool(self.constant_columns),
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
            "constant_columns": [vars(c) for c in self.constant_columns],
            "date_columns": [vars(d) for d in self.date_columns],
            "duplicate_cols": self.duplicate_cols,
            "categorical_stats": [vars(c) for c in self.categorical_stats],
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


# Input formats accepted by load_dataset() / --format, with their display names.
FORMATS = ("csv", "json", "jsonl", "parquet")
FORMAT_NAMES = {"csv": "CSV", "json": "JSON", "jsonl": "JSON Lines", "parquet": "Parquet"}
_EXTENSION_FORMATS = {
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".parquet": "parquet",
    ".pq": "parquet",
}
# Compressed text files, recognised by their last suffix (data.jsonl.gz).
_COMPRESSED_OPENERS: dict[str, Callable[..., IO[str]]] = {
    ".gz": gzip.open,
    ".bz2": bz2.open,
    ".xz": lzma.open,
}
_COMPRESSION_SUFFIXES = (*_COMPRESSED_OPENERS, ".zip", ".zst")


def detect_format(path: str | os.PathLike[str]) -> str:
    """Return the format of *path* from its extension, ``"csv"`` when unknown.

    A compression suffix is skipped: ``data.jsonl.gz`` is JSON Lines.
    """
    suffixes = [s.lower() for s in Path(path).suffixes]
    if suffixes and suffixes[-1] in _COMPRESSION_SUFFIXES:
        suffixes.pop()
    return _EXTENSION_FORMATS.get(suffixes[-1], "csv") if suffixes else "csv"


def _open_text(path: str | os.PathLike[str], encoding: str) -> IO[str]:
    suffix = Path(path).suffix.lower()
    if suffix in _COMPRESSION_SUFFIXES and suffix not in _COMPRESSED_OPENERS:
        supported = ", ".join(_COMPRESSED_OPENERS)
        raise ValueError(f"{suffix} compression is not supported for JSON (use {supported})")
    opener = _COMPRESSED_OPENERS.get(suffix)
    if opener is not None:
        return opener(path, "rt", encoding=encoding)
    return open(path, encoding=encoding)


def _json_type(value: Any) -> str:
    """Name of the JSON type of a value decoded by json.load()."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return "string"


def _records_to_frame(records: list[Any], where: Callable[[int], str]) -> pd.DataFrame:
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"{where(i)} is a JSON {_json_type(record)}, expected an object "
                "(one object per row, keys are the columns)"
            )
    frame: pd.DataFrame = pd.DataFrame(records)  # typed as Any by pandas-stubs
    return frame


def _read_json(path: str | os.PathLike[str], encoding: str) -> pd.DataFrame:
    """Read a JSON array of objects, one object per row."""
    with _open_text(path, encoding) as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from None
    if not isinstance(data, list):
        hint = " (for one object per line, use a .jsonl file or --format jsonl)"
        raise ValueError(
            f"expected a JSON array of objects, one per row, got a JSON "
            f"{_json_type(data)}{hint if isinstance(data, dict) else ''}"
        )
    return _records_to_frame(data, lambda i: f"array element {i}")


def _read_jsonl(path: str | os.PathLike[str], encoding: str) -> pd.DataFrame:
    """Read JSON Lines: one object per line, blank lines skipped."""
    records: list[Any] = []
    line_numbers: list[int] = []
    with _open_text(path, encoding) as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {number} is not valid JSON: {exc}") from None
            line_numbers.append(number)
    return _records_to_frame(records, lambda i: f"line {line_numbers[i]}")


def _parquet_has_repeated_names(path: str | os.PathLike[str]) -> bool:
    try:
        import pyarrow.parquet as pq

        names = pq.read_schema(path).names
    except Exception:  # not a Parquet file: the caller reports its own error
        return False
    return len(set(names)) < len(names)


def _read_parquet(path: str | os.PathLike[str]) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except ImportError as exc:
        raise ImportError(
            "reading Parquet files needs pyarrow: pip install 'dataset-inspector[parquet]'"
        ) from exc
    except ValueError:  # pyarrow.ArrowInvalid
        # pd.read_parquet() reads through pyarrow datasets, which refuse repeated
        # column names, and so does to_pandas() with pyarrow 12: convert with
        # positional names, then put the real ones back (analyze() renames them).
        if not _parquet_has_repeated_names(path):
            raise
        import pyarrow.parquet as pq

        table = pq.ParquetFile(path).read()
        positional = table.rename_columns([str(i) for i in range(table.num_columns)])
        frame: pd.DataFrame = positional.to_pandas(ignore_metadata=True)
        return frame.set_axis(table.column_names, axis="columns")


def load_dataset(
    path: str | os.PathLike[str],
    format: str | None = None,
    sep: str = DEFAULT_SEP,
    encoding: str = DEFAULT_ENCODING,
) -> pd.DataFrame:
    """Read a dataset file into a DataFrame.

    *format* is one of :data:`FORMATS`; ``None`` detects it from the extension
    (see :func:`detect_format`).  *sep* is used for CSV only, *encoding* for the
    text formats (CSV, JSON, JSON Lines).  Warns (``UserWarning``) when a CSV
    file looks read with the wrong separator.

    Raises:
        ValueError: unknown *format*, or a file whose content cannot be read: not
            valid CSV, JSON or Parquet, not an array of objects (JSON) or a line
            that is not an object (JSON Lines), damaged compressed file.
            ``UnicodeDecodeError`` (a ``ValueError``) when it is not *encoding*.
        OSError: the file cannot be opened (``FileNotFoundError`` when it does not
            exist); some damaged ``.gz`` and ``.bz2`` files raise it too.
        ImportError: Parquet file without pyarrow installed.
    """
    fmt = detect_format(path) if format is None else format
    if fmt not in FORMATS:
        raise ValueError(f"Unknown format: {fmt!r} (choose from {', '.join(FORMATS)})")
    logger.info("Loading %s from %s", FORMAT_NAMES[fmt], path)
    try:
        if fmt == "csv":
            df = pd.read_csv(path, sep=sep, encoding=encoding)
        elif fmt == "json":
            df = _read_json(path, encoding)
        elif fmt == "jsonl":
            df = _read_jsonl(path, encoding)
        else:
            df = _read_parquet(path)
    except (ValueError, OSError, ImportError, MemoryError):
        raise
    except Exception as exc:
        # Readers raise their own types on a damaged file (lzma.LZMAError,
        # zipfile.BadZipFile, tarfile.ReadError, EOFError…): the documented
        # contract is ValueError for a file whose content cannot be read.
        raise ValueError(f"damaged or unreadable file ({type(exc).__name__}: {exc})") from exc
    logger.info("Loaded %d rows x %d columns", *df.shape)
    hint = separator_hint(df, sep) if fmt == "csv" else None
    if hint:
        warnings.warn(hint, UserWarning, stacklevel=3)  # caller of inspect()
    return df


# Default thresholds, all overridable through analyze() / the CLI.
DEFAULT_IMBALANCE_THRESHOLD = 0.4
DEFAULT_MAX_CATEGORIES = 20
DEFAULT_IQR_FACTOR = 1.5
DEFAULT_Z_THRESHOLD = 3.0
DEFAULT_QUASI_CONSTANT_THRESHOLD = 0.99
TOP_VALUES = 5  # most frequent values listed per categorical column

_ID_EXACT_NAMES = {"id", "uuid", "guid", "index", "key"}


def unique_column_names(columns: Iterable[Any]) -> tuple[list[Any], list[tuple[str, str]]]:
    """Return *columns* with repeated names made unique, and the (old, new) renames.

    Names are compared as text, as they are reported: ``1`` and ``"1"`` are
    repeated.  The first column keeps its name; the next ones are renamed like
    pandas renames a repeated CSV header, ``a``, ``a.1``, ``a.2``, skipping the
    names already taken.
    """
    names = list(columns)
    texts = [str(c) for c in names]
    if len(set(texts)) == len(texts):
        return names, []
    taken = set(texts)
    seen: set[str] = set()
    renames: list[tuple[str, str]] = []
    for i, text in enumerate(texts):
        if text not in seen:
            seen.add(text)
            continue
        n = 1
        while f"{text}.{n}" in taken:
            n += 1
        names[i] = f"{text}.{n}"
        taken.add(names[i])
        renames.append((text, names[i]))
    return names, renames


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
        if _has_unhashable(s):
            continue  # nested values (lists, objects) are not identifiers
        if not (len(s) and s.notna().all()):
            continue
        # pandas < 3.1 takes texts that differ only after a NUL to be equal (is_unique too).
        unique = pd.Series(_content_codes(s)).is_unique if _has_nul_text(s) else s.is_unique
        if unique:
            ids.append(col)
    return ids


def detect_nested_columns(df: pd.DataFrame) -> list[str]:
    """Return columns holding unhashable values: lists, objects (dicts), arrays.

    They come from JSON files (nested objects, arrays) and Parquet list/struct
    columns.
    """
    return [col for col in df.columns if _has_unhashable(df[col])]


# Kinds returned by ``infer_dtype`` for columns that hold only scalars, all hashable.
_SCALAR_KINDS = frozenset(
    {
        "empty",
        "string",
        "bytes",
        "integer",
        "floating",
        "mixed-integer-float",
        "decimal",
        "complex",
        "boolean",
        "datetime",
        "datetime64",
        "date",
        "timedelta",
        "timedelta64",
        "time",
        "period",
        "interval",
    }
)


def _has_unhashable(s: pd.Series) -> bool:
    """Tell whether *s* holds unhashable values (lists, dicts, arrays).

    pandas' own hashing (duplicated(), is_unique) does not reliably raise on them:
    it can silently report equal arrays as distinct. So each value is hashed, but
    only in columns that ``infer_dtype`` (compiled code) does not already know to
    hold scalars only: text columns, the common case, are not scanned.
    """
    if not pd.api.types.is_object_dtype(s):
        return False
    if pd.api.types.infer_dtype(s, skipna=True) in _SCALAR_KINDS:
        return False
    return not all(_is_hashable(v) for v in s)


# Values joined at a time to look for NUL: fast, with bounded memory.
_NUL_SCAN_CHUNK = 65536


def _has_nul_text(s: pd.Series) -> bool:
    """Tell whether a text value of *s* contains a NUL character.

    pandas < 3.1 compares such texts only up to the first NUL ("a\\x00b" equals
    "a\\x00c") in groupby, factorize, nunique and is_unique.
    """
    if not (pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.StringDtype)):
        return False
    kind = pd.api.types.infer_dtype(s, skipna=True)
    if kind == "string":
        values = s.dropna().to_numpy(dtype=object)
        return any(
            "\x00" in "".join(values[i : i + _NUL_SCAN_CHUNK])
            for i in range(0, len(values), _NUL_SCAN_CHUNK)
        )
    if kind in ("mixed", "mixed-integer"):
        return any(isinstance(v, str) and "\x00" in v for v in s)
    return False


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _json_default(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else repr(value)  # numpy arrays, scalars


def _content_text(value: Any) -> str:
    """Return a text standing for the content of an unhashable *value*."""
    try:
        return json.dumps(value, sort_keys=True, default=_json_default)
    except (TypeError, ValueError):  # keys of mixed types, circular reference…
        return repr(value)


def _content_codes(s: pd.Series) -> np.ndarray:
    """Return one integer per value of *s*, equal for equal values.

    Unhashable values (lists, dicts, arrays) are compared by content; text is
    compared whole, NUL characters included. Missing values all get -1.
    """
    seen: dict[tuple[bool, Any], int] = {}
    missing = s.isna().to_numpy()
    codes = np.full(len(s), -1, dtype=np.int64)
    for i, value in enumerate(s.to_numpy(dtype=object)):
        if missing[i]:
            continue
        # The flag keeps a text apart from a nested value whose content it spells.
        key = (False, value) if _is_hashable(value) else (True, _content_text(value))
        codes[i] = seen.setdefault(key, len(seen))
    return codes


def _value_text(value: Any) -> str:
    """Return a value as text: ``str()``, or its content for a nested value."""
    return str(value) if _is_hashable(value) else _content_text(value)


def _value_counts(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Count the non-missing values of *s*: (distinct values, their counts).

    Two arrays, most frequent value first; values with the same count keep the
    order in which they first appear.  Counts are exact: nested values (lists,
    dicts, arrays) are compared by content, and text is compared whole, NUL
    characters included.
    """
    if _has_unhashable(s) or _has_nul_text(s):
        codes = _content_codes(s)
        present = codes >= 0
        codes = codes[present]
        counts = np.bincount(codes)
        # Codes are numbered in order of first appearance: np.unique() finds them.
        _, first = np.unique(codes, return_index=True)
        values = s.to_numpy(dtype=object)[present][first]
        order = np.argsort(-counts, kind="stable")
        return values[order], counts[order].astype(np.int64)
    vc = s.value_counts(sort=False, dropna=True)
    vc = vc[vc > 0]  # a categorical column counts its unused categories too
    vc = vc.sort_values(ascending=False, kind="stable")
    return vc.index.to_numpy(dtype=object), vc.to_numpy(dtype=np.int64)


# Value counts by column, shared by the checks that need them (see _cached_value_counts).
ValueCountsCache = dict[Any, tuple[np.ndarray, np.ndarray]]


def _cached_value_counts(
    col: Any, s: pd.Series, cache: ValueCountsCache | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return :func:`_value_counts` of column *col*, kept in *cache* when given.

    The cache is keyed by column name: give it only for one DataFrame, whose
    column names are unique.
    """
    if cache is None:
        return _value_counts(s)
    if col not in cache:
        cache[col] = _value_counts(s)
    return cache[col]


def detect_constant_columns(
    df: pd.DataFrame,
    threshold: float = DEFAULT_QUASI_CONSTANT_THRESHOLD,
    target: str | None = None,
    cache: ValueCountsCache | None = None,
) -> list[ConstantInfo]:
    """Return the constant and quasi-constant columns of *df*.

    A column is constant when its non-missing values are all the same, and
    quasi-constant when its most frequent value makes up at least *threshold*
    (a ratio in (0, 1]) of its non-missing values.  Missing values are not
    counted, and a column with fewer than two non-missing values is skipped.
    The *target* column is reported only when it is constant: a rare class is
    class imbalance, reported as such.
    """
    results: list[ConstantInfo] = []
    for col, s in df.items():
        values, counts = _cached_value_counts(col, s, cache)
        total = int(counts.sum())
        if total < 2:
            continue
        top = int(counts[0])
        if len(counts) > 1 and (col == target or top < threshold * total):
            continue
        results.append(
            ConstantInfo(
                column=str(col),
                value=_value_text(values[0]),
                count=top,
                percentage=round(top / total * 100, 2),
                distinct=len(counts),
            )
        )
    return results


DATE_ORDERS = ("dmy", "mdy")  # how to read a date column that reads both ways
DEFAULT_DATE_ORDER = "dmy"

# Dates written as text. Each format is (name, regex of the date, day group, month group);
# a time may follow, after "T" or a space: HH:MM, HH:MM:SS, HH:MM:SS.fraction.  Only ISO 8601
# dates may end with a time zone: Z, +HH, +HHMM or +HH:MM.
_TIME_RE = r"(?:[T ](?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2})(?:[.,](?P<F>\d{1,9}))?)?)?"
_TZ_RE = r"(?P<tz>Z|[+-]\d{2}(?::?\d{2})?)?"
_DATE_FORMATS: tuple[tuple[str, str, str, str], ...] = (
    ("YYYY-MM-DD", r"(?P<Y>\d{4})-(?P<a>\d{2})-(?P<b>\d{2})" + _TIME_RE + _TZ_RE, "b", "a"),
    ("YYYY/MM/DD", r"(?P<Y>\d{4})/(?P<a>\d{1,2})/(?P<b>\d{1,2})" + _TIME_RE, "b", "a"),
    # Day first, then month first: a column that reads both ways is read day first
    # (date_order "dmy"); SWAPPED_DATE_FORMATS gives the order for "mdy".
    ("DD/MM/YYYY", r"(?P<a>\d{1,2})/(?P<b>\d{1,2})/(?P<Y>\d{4})" + _TIME_RE, "a", "b"),
    ("MM/DD/YYYY", r"(?P<a>\d{1,2})/(?P<b>\d{1,2})/(?P<Y>\d{4})" + _TIME_RE, "b", "a"),
    ("DD-MM-YYYY", r"(?P<a>\d{1,2})-(?P<b>\d{1,2})-(?P<Y>\d{4})" + _TIME_RE, "a", "b"),
    ("MM-DD-YYYY", r"(?P<a>\d{1,2})-(?P<b>\d{1,2})-(?P<Y>\d{4})" + _TIME_RE, "b", "a"),
    ("DD.MM.YYYY", r"(?P<a>\d{1,2})\.(?P<b>\d{1,2})\.(?P<Y>\d{4})" + _TIME_RE, "a", "b"),
)
_DATE_PATTERNS = {name: re.compile(regex) for name, regex, _, _ in _DATE_FORMATS}
# Formats that write the same text: a column reading in both gives different dates.  Dotted
# dates (DD.MM.YYYY) are written day first only, so they are never ambiguous.
SWAPPED_DATE_FORMATS = {
    "DD/MM/YYYY": "MM/DD/YYYY",
    "MM/DD/YYYY": "DD/MM/YYYY",
    "DD-MM-YYYY": "MM-DD-YYYY",
    "MM-DD-YYYY": "DD-MM-YYYY",
}


def _formats_in_order(date_order: str) -> tuple[tuple[str, str, str, str], ...]:
    """Return the date formats in the order they are tried for *date_order*."""
    if date_order == "dmy":
        return _DATE_FORMATS
    by_name = {f[0]: f for f in _DATE_FORMATS}
    return tuple(by_name[SWAPPED_DATE_FORMATS.get(f[0], f[0])] for f in _DATE_FORMATS)


_STRPTIME_DATES = {
    "YYYY-MM-DD": "%Y-%m-%d",
    "YYYY/MM/DD": "%Y/%m/%d",
    "DD/MM/YYYY": "%d/%m/%Y",
    "MM/DD/YYYY": "%m/%d/%Y",
    "DD-MM-YYYY": "%d-%m-%Y",
    "MM-DD-YYYY": "%m-%d-%Y",
    "DD.MM.YYYY": "%d.%m.%Y",
}
_DATE_SAMPLE = 100  # values tried before reading a whole text column as dates


def _parse_dates(parts: pd.DataFrame, day: str, month: str) -> pd.Series | None:
    """Build timestamps from the groups of a date regex, or None if one is not a date."""
    numbers = {
        "year": parts["Y"],
        "month": parts[month],
        "day": parts[day],
        "hour": parts["H"],
        "minute": parts["M"],
        "second": parts["S"],
    }
    frame = pd.DataFrame({k: v.fillna("0").astype("int64") for k, v in numbers.items()})
    if (frame["hour"] > 23).any() or (frame["minute"] > 59).any() or (frame["second"] > 59).any():
        return None
    stamps = pd.to_datetime(frame, errors="coerce")  # NaT for 31/02, a month 13…
    if stamps.isna().any():
        return None
    nanoseconds = parts["F"].fillna("").str.ljust(9, "0").astype("int64")
    stamps = stamps + pd.to_timedelta(nanoseconds, unit="ns")
    if "tz" not in parts:
        return stamps
    tz = parts["tz"]
    if tz.isna().all():
        return stamps
    if tz.isna().any():
        return None  # local times mixed with times in a time zone: no single timeline
    digits = tz.str.replace(":", "", regex=False).str.slice(1).str.ljust(4, "0")
    minutes = digits.str.slice(0, 2).astype("int64") * 60 + digits.str.slice(2).astype("int64")
    sign = tz.str.slice(0, 1).map({"-": -1}).fillna(1).astype("int64")
    utc = stamps - pd.to_timedelta(sign * minutes.where(tz != "Z", 0), unit="m")
    return utc.dt.tz_localize("UTC")


def _strptime_format(name: str, match: re.Match[str]) -> tuple[str, bool]:
    """Return the strptime format of the value *match* matched, and whether it has a zone."""
    fmt = _STRPTIME_DATES[name]
    text = match.string
    if match.group("H") is not None:
        fmt += text[match.start("H") - 1] + "%H:%M"  # "T" or " " before the time
        if match.group("S") is not None:
            fmt += ":%S"
            if match.group("F") is not None:
                fmt += text[match.start("F") - 1] + "%f"  # "." or ","
    aware = "tz" in match.re.groupindex and match.group("tz") is not None
    return fmt + ("%z" if aware else ""), aware


def _read_dates(
    values: pd.Series, first: re.Match[str], name: str, regex: str, day: str, month: str
) -> pd.Series | None:
    """Read every value of *values* as a date in the format *name*, or return None.

    The values all match *regex* (*first* is the match of the first one), and
    all have a time zone or none has.  Fast path: pandas parses the values
    written like the first one (same time precision) with a strptime format.
    The others, if any, are read from the groups of *regex*.
    """
    fmt, aware = _strptime_format(name, first)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stamps = pd.to_datetime(values, format=fmt, errors="coerce", utc=aware)
    except (ValueError, TypeError, OverflowError):
        dtype = "datetime64[ns, UTC]" if aware else "datetime64[ns]"
        stamps = pd.Series(pd.NaT, index=values.index, dtype=dtype)
    rest = stamps.isna().to_numpy()
    if not rest.any():
        return stamps
    parts = values[rest].str.extract(f"^{regex}$")
    others = _parse_dates(parts, day, month)
    if others is None:
        return None  # 31/02, 25:00…
    dates: pd.Series = pd.concat([stamps[~rest], others])
    return dates


def _reads_swapped(matches: list[re.Match[str]]) -> bool:
    """Tell whether dates whose day and month are groups ``a`` and ``b`` also read with
    the two swapped, giving other dates: both at most 12, and different for one value."""
    pairs = [(int(m.group("a")), int(m.group("b"))) for m in matches]
    return all(a <= 12 and b <= 12 for a, b in pairs) and any(a != b for a, b in pairs)


def _text_dates(s: pd.Series, date_order: str) -> tuple[str, pd.Series, bool] | None:
    """Read a text column as dates: (format name, dates of its distinct values, whether
    it is ambiguous), or None.

    Every non-missing value must be a date written in the same format.  A column that
    reads both day first and month first is read in *date_order*, and is ambiguous.
    """
    values = s.dropna().astype(object)  # categorical and string dtypes too
    if not len(values) or pd.api.types.infer_dtype(values, skipna=False) != "string":
        return None
    sample = values.iloc[:_DATE_SAMPLE]
    deduplicated = False
    for name, regex, day, month in _formats_in_order(date_order):
        pattern = _DATE_PATTERNS[name]
        if not all(pattern.fullmatch(v) for v in sample):
            continue
        if not deduplicated:
            # Dates repeat: read each text once. dict keys compare text whole (pandas
            # < 3.1 stops at a NUL character).
            values = pd.Series(list(dict.fromkeys(values)), dtype=object)
            deduplicated = True
        # Every value is checked here, not left to pandas: pandas 1.5 parses ISO
        # 8601 text that does not match the format exactly (no time zone…).
        matches = [pattern.fullmatch(v) for v in values]
        if not all(matches):
            continue
        if "tz" in pattern.groupindex and len({m.group("tz") is None for m in matches if m}) > 1:
            continue  # local times mixed with times in a time zone: no single timeline
        first = matches[0]
        assert first is not None
        stamps = _read_dates(values, first, name, regex, day, month)
        if stamps is not None:
            ambiguous = name in SWAPPED_DATE_FORMATS and _reads_swapped([m for m in matches if m])
            return name, stamps, ambiguous
    return None


def _date_text(stamp: pd.Timestamp, with_time: bool) -> str:
    return stamp.isoformat() if with_time else stamp.date().isoformat()


def detect_date_columns(df: pd.DataFrame, date_order: str = DEFAULT_DATE_ORDER) -> list[DateInfo]:
    """Return the columns of *df* that hold dates, with their earliest and latest date.

    A column holds dates when its dtype is a datetime one, when it holds Python
    dates or datetimes, or when every non-missing value is text writing a date in
    one of the supported formats: ``YYYY-MM-DD`` (ISO 8601, with an optional time
    zone), ``YYYY/MM/DD``, ``DD/MM/YYYY``, ``MM/DD/YYYY``, ``DD-MM-YYYY``,
    ``MM-DD-YYYY`` and ``DD.MM.YYYY``, each optionally followed by a time.  When
    every value reads both day first and month first, giving other dates
    (``01/02/2024``), the column is read in *date_order*: ``"dmy"`` (day first, the
    default) or ``"mdy"`` (month first), and its ``DateInfo.ambiguous`` is true.
    Dotted dates are always read day first.  Times in a time zone are converted to
    UTC.
    """
    _check_date_order(date_order)
    results: list[DateInfo] = []
    for col, s in df.items():
        fmt: str | None = None
        ambiguous = False
        if pd.api.types.is_datetime64_any_dtype(s):
            stamps = s.dropna()
        elif pd.api.types.is_object_dtype(s) and pd.api.types.infer_dtype(s, skipna=True) in (
            "datetime",
            "datetime64",
            "date",
        ):
            try:
                stamps = pd.to_datetime(s.dropna())
            except (ValueError, TypeError):  # times in several time zones
                try:
                    stamps = pd.to_datetime(s.dropna(), utc=True)
                except (ValueError, TypeError):
                    continue
        else:
            found = _text_dates(s, date_order) if not _has_unhashable(s) else None
            if found is None:
                continue
            fmt, stamps, ambiguous = found
        if not len(stamps):
            continue
        with_time = stamps.dt.tz is not None or bool((stamps != stamps.dt.normalize()).any())
        results.append(
            DateInfo(
                column=str(col),
                format=fmt,
                min=_date_text(stamps.min(), with_time),
                max=_date_text(stamps.max(), with_time),
                ambiguous=ambiguous,
            )
        )
    return results


def _check_date_order(date_order: str) -> None:
    if date_order not in DATE_ORDERS:
        raise ValueError(f"date_order must be one of {', '.join(DATE_ORDERS)}, got {date_order!r}")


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


def compute_categorical_stats(
    df: pd.DataFrame, cache: ValueCountsCache | None = None
) -> list[CategoricalStats]:
    """Compute value counts for every text, categorical and boolean column.

    Each column gets its count of non-missing values, of distinct values, and
    its :data:`TOP_VALUES` most frequent values (ties: first seen first).
    """
    stats: list[CategoricalStats] = []
    for col, s in df.select_dtypes(include=["object", "string", "category", "bool"]).items():
        values, counts = _cached_value_counts(col, s, cache)
        top = (int(n) for n in counts[:TOP_VALUES])
        stats.append(
            CategoricalStats(
                column=str(col),
                count=int(counts.sum()),
                distinct=len(counts),
                top_values=dict(zip(_class_labels(values[:TOP_VALUES]), top, strict=True)),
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
    """Return the count of duplicated rows and the (original, duplicate) index pairs.

    Nested values (lists, dicts, arrays) are compared by content.
    """
    if df.empty or df.shape[1] == 0:
        return 0, []
    # Columns that pandas cannot group correctly are replaced by integer codes:
    # nested values (unhashable) and text containing NUL (pandas < 3.1 truncates it).
    # Grouping by the columns themselves, not their names, allows repeated names.
    keys = [
        pd.Series(_content_codes(s), index=df.index)
        if _has_unhashable(s) or _has_nul_text(s)
        else s
        for _, s in df.items()
    ]
    # Group identical rows exactly (no hash-collision risk); NaN == NaN here.
    group_ids = df.groupby(keys, dropna=False, sort=False).ngroup().to_numpy()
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
    texts = [_value_text(v) for v in values]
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
    quasi_constant_threshold: float = DEFAULT_QUASI_CONSTANT_THRESHOLD,
    duplicate_cols: list[str] | None = None,
    date_order: str = DEFAULT_DATE_ORDER,
) -> AnalysisResult:
    """Run the full analysis pipeline on *df* and return an ``AnalysisResult``.

    Columns in *ignore_cols*, plus identifier-like columns when
    *auto_ignore_ids* is true, are excluded from duplicate detection,
    statistics, anomaly detection, automatic class-imbalance detection and the
    constant-column check.
    They are still listed in dtypes and checked for missing values.

    *duplicate_cols* restricts duplicate detection to these columns: rows are
    duplicates when they have the same values in them, whatever their other
    columns.  They cannot be in *ignore_cols*, and are not ignored when they
    look like identifiers (a repeated key is a duplicate).  ``None`` or an empty
    list compares every column that is not ignored.

    Columns holding nested values (lists, objects, as read from JSON or Parquet)
    are compared by content for duplicate detection and left out of class
    imbalance and categorical statistics; *target* cannot be one of them.
    Columns holding dates (see :func:`detect_date_columns`) are left out of
    categorical statistics and automatic class-imbalance detection.  A column
    of dates that read both day first and month first (``01/02/2024``) is read
    in *date_order*: ``"dmy"`` (day first, the default) or ``"mdy"``.

    Thresholds: a class is imbalanced when minority/majority count ratio is
    below *imbalance_threshold* (0 < t <= 1); automatic imbalance detection only
    considers text/categorical columns with at most *max_categories* distinct
    values; IQR outliers fall outside ``[Q1 - k*IQR, Q3 + k*IQR]`` with
    k = *iqr_factor*; z-score outliers have ``|z| > z_threshold``; a column is
    quasi-constant when its most frequent value makes up at least
    *quasi_constant_threshold* (0 < t <= 1) of its non-missing values.

    Repeated column names (same text) are made unique as pandas does for a CSV
    header (``a``, ``a.1``…, see :func:`unique_column_names`), with a
    ``UserWarning``: *target*, *ignore_cols* and *duplicate_cols* name the first
    such column.
    """
    if not 0 < imbalance_threshold <= 1:
        raise ValueError(f"imbalance_threshold must be in (0, 1], got {imbalance_threshold}")
    if max_categories < 2:
        raise ValueError(f"max_categories must be >= 2, got {max_categories}")
    if iqr_factor <= 0:
        raise ValueError(f"iqr_factor must be > 0, got {iqr_factor}")
    if z_threshold <= 0:
        raise ValueError(f"z_threshold must be > 0, got {z_threshold}")
    if not 0 < quasi_constant_threshold <= 1:
        raise ValueError(
            f"quasi_constant_threshold must be in (0, 1], got {quasi_constant_threshold}"
        )
    _check_date_order(date_order)
    logger.info("Starting analysis …")
    names, renames = unique_column_names(df.columns)
    if renames:
        warnings.warn(
            "repeated column names, renamed as in a CSV header: "
            + ", ".join(f"{old!r} -> {new!r}" for old, new in renames),
            UserWarning,
            stacklevel=3,  # caller of inspect()
        )
        df = df.set_axis(names, axis="columns")
    if target is not None and target not in df.columns:
        raise ValueError(f"Target column not found in dataset: {target}")
    if target is not None and target in (ignore_cols or []):
        raise ValueError(f"Target column cannot be ignored: {target}")
    subset = list(dict.fromkeys(duplicate_cols or []))  # without repeats, in order
    unknown = [c for c in subset if c not in df.columns]
    if unknown:
        raise ValueError(
            f"Columns to compare for duplicates not found in dataset: {', '.join(unknown)}"
        )
    clash = [c for c in subset if c in (ignore_cols or [])]
    if clash:
        raise ValueError(f"Columns to compare for duplicates cannot be ignored: {', '.join(clash)}")
    ignored: dict[Any, str] = {}  # column, as named in df -> reason
    unknown = [c for c in ignore_cols or [] if c not in df.columns]
    if unknown:
        raise ValueError(f"Columns to ignore not found in dataset: {', '.join(unknown)}")
    for col in ignore_cols or []:
        ignored[col] = "user"
    if auto_ignore_ids:
        for col in detect_id_columns(df):
            if col != target and col not in subset:
                ignored.setdefault(col, "id-like")
    if ignored:
        logger.info("Ignoring columns: %s", ignored)

    work = df.drop(columns=list(ignored))
    # Nested values (lists, objects) are compared by content for duplicates, and
    # are never classes: their columns are left out of class imbalance.
    nested = detect_nested_columns(work)
    if target in nested:
        raise ValueError(f"Target column contains nested values (lists or objects): {target}")
    if nested:
        logger.info("Columns with nested values: %s", nested)
    date_columns = detect_date_columns(work, date_order=date_order)
    value_counts: ValueCountsCache = {}  # computed once for constant and categorical columns
    # Dates are not classes: left out of automatic class-imbalance detection.
    dates = {d.column for d in date_columns}
    not_classes = set(nested) | (dates - {target})
    dup_count, dup_pairs = detect_duplicates(work.loc[:, subset] if subset else work)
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
            work.loc[:, [str(c) not in not_classes for c in work.columns]],
            target=target,
            threshold=imbalance_threshold,
            max_categories=max_categories,
        ),
        anomalies=anomalies,
        ignored_columns={str(c): reason for c, reason in ignored.items()},
        constant_columns=detect_constant_columns(
            work, threshold=quasi_constant_threshold, target=target, cache=value_counts
        ),
        date_columns=date_columns,
        duplicate_cols=[str(c) for c in subset] or None,
        categorical_stats=compute_categorical_stats(
            work.loc[:, [c not in nested and str(c) not in dates for c in work.columns]],
            cache=value_counts,
        ),
    )
