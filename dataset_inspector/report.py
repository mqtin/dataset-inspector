"""Human-readable terminal report and JSON export."""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, TextIO

from dataset_inspector.analyzer import SWAPPED_DATE_FORMATS, AnalysisResult

SEPARATOR = "─" * 60
MAX_LISTED = 10  # items listed per section in the terminal; JSON has them all
MAX_VALUE_WIDTH = 40  # longer values are cut in the terminal; JSON has them whole


def _shorten(text: str, width: int = MAX_VALUE_WIDTH) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


# ---------------------------------------------------------------------------
# Terminal colours
# ---------------------------------------------------------------------------


def use_color(out: TextIO) -> bool:
    """Colour the report only on a terminal, and never when ``NO_COLOR`` is set.

    Decided per output stream, so a report written to a file or a buffer has no
    escape codes even when stdout is a terminal.  See https://no-color.org.
    """
    if os.environ.get("NO_COLOR"):
        return False
    isatty = getattr(out, "isatty", None)
    try:
        return bool(isatty and isatty())
    except ValueError:  # closed stream
        return False


# ---------------------------------------------------------------------------
# Terminal report
# ---------------------------------------------------------------------------


def print_report(result: AnalysisResult, file: TextIO | None = None) -> None:
    """Print a formatted analysis report to *file* (default stdout)."""
    out = file or sys.stdout
    color = use_color(out)
    BOLD, GREEN, YELLOW, RED, RESET = (
        (code if color else "")
        for code in ("\033[1m", "\033[92m", "\033[93m", "\033[91m", "\033[0m")
    )

    def p(*args: object) -> None:
        print(*args, file=out)

    def _header(title: str) -> str:
        return f"\n{BOLD}{title}{RESET}\n{SEPARATOR}"

    p(f"\n{BOLD}{'═' * 60}{RESET}")
    p(f"{BOLD}  Dataset Inspector – Analysis Report{RESET}")
    p(f"{BOLD}{'═' * 60}{RESET}")

    # --- Shape & dtypes ---
    p(_header("Dataset Overview"))
    p(f"  Rows   : {result.shape[0]}  (row numbers below are 0-based, header excluded)")
    p(f"  Columns: {result.shape[1]}")
    p("  Column types:")
    for col, dtype in result.dtypes.items():
        p(f"    • {col}: {dtype}")
    if result.ignored_columns:
        p("  Ignored columns (excluded from duplicates, stats, anomalies, imbalance, constant):")
        for col, reason in result.ignored_columns.items():
            label = "identifier-like" if reason == "id-like" else "--ignore-cols"
            p(f"    • {col} ({label})")

    # --- Basic stats ---
    if result.basic_stats:
        p(_header("Basic Statistics (numeric columns)"))
        for s in result.basic_stats:
            p(f"  {BOLD}{s.column}{RESET}")
            p(f"    mean={s.mean:.4f}  std={s.std:.4f}  min={s.min:.4f}  max={s.max:.4f}")
            p(f"    q25={s.q25:.4f}  median={s.median:.4f}  q75={s.q75:.4f}")

    # --- Categorical stats ---
    if result.categorical_stats:
        p(_header("Categorical Statistics (text, categorical, boolean columns)"))
        for cs in result.categorical_stats:
            p(f"  {BOLD}{cs.column}{RESET}")
            p(f"    count={cs.count}  distinct={cs.distinct}")
            if cs.top_values:
                top = ", ".join(f"{_shorten(v)} ({n})" for v, n in cs.top_values.items())
                more = cs.distinct - len(cs.top_values)
                p(f"    top: {top}{f', … and {more} more' if more > 0 else ''}")

    # --- Dates ---
    if result.date_columns:
        p(_header("Date Columns"))
        for d in result.date_columns:
            kind = "datetime column" if d.format is None else f"text, {d.format}"
            p(f"  {BOLD}{d.column}{RESET}: {d.min} → {d.max}  ({kind})")
            if d.ambiguous and d.format is not None:
                other = SWAPPED_DATE_FORMATS.get(d.format, "the other order")
                p(
                    f"    {YELLOW}ambiguous: every value also reads as {other}; "
                    f"set the date order with --date-order{RESET}"
                )

    # --- Missing values ---
    p(_header("Missing Values"))
    if result.missing:
        for m in result.missing:
            colour = RED if m.percentage > 20 else YELLOW
            p(f"  {colour}{m.column}: {m.count} ({m.percentage}%){RESET}")
    else:
        p(f"  {GREEN}No missing values detected.{RESET}")

    # --- Constant columns ---
    p(_header("Constant Columns"))
    if result.constant_columns:
        for c in result.constant_columns:
            value = _shorten(c.value)
            if c.distinct == 1:
                p(f"  {RED}{c.column}: constant – every non-missing value is {value!r}{RESET}")
            else:
                p(
                    f"  {YELLOW}{c.column}: quasi-constant – {c.percentage}% of non-missing "
                    f"values are {value!r} ({c.distinct} distinct values){RESET}"
                )
    else:
        p(f"  {GREEN}No constant or quasi-constant columns.{RESET}")

    # --- Duplicates ---
    p(_header("Duplicate Rows"))
    if result.duplicate_cols:
        p(f"  Compared on columns: {', '.join(result.duplicate_cols)}")
    if result.duplicate_row_count:
        p(f"  {YELLOW}{result.duplicate_row_count} duplicate row(s) found:{RESET}")
        for orig, dup in result.duplicate_pairs[:MAX_LISTED]:
            p(f"    row {dup} is a duplicate of row {orig}")
        hidden = len(result.duplicate_pairs) - MAX_LISTED
        if hidden > 0:
            p(f"    … and {hidden} more (use --json for the full list)")
    else:
        p(f"  {GREEN}No duplicate rows.{RESET}")

    # --- Class imbalance ---
    p(_header("Class Imbalance"))
    if result.class_imbalance:
        for info in result.class_imbalance:
            p(
                f"  {YELLOW}Column '{info.column}' is imbalanced "
                f"(minority/majority ratio = {info.minority_majority_ratio}):{RESET}"
            )
            for val, cnt in info.value_counts.items():
                p(f"    {val}: {cnt}")
    else:
        p(f"  {GREEN}No class imbalance detected.{RESET}")

    # --- Anomalies ---
    p(_header("Anomalies"))
    if result.anomalies:
        for a in result.anomalies:
            n = len(a.row_indices)
            preview = a.row_indices[:MAX_LISTED]
            p(
                f"  {YELLOW}{a.column}: {n} outlier(s) [{a.method}] "
                f"– rows {preview}{'…' if n > MAX_LISTED else ''}{RESET}"
            )
    else:
        p(f"  {GREEN}No anomalies detected.{RESET}")

    p(f"\n{BOLD}{'═' * 60}{RESET}\n")


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------


def _json_safe(obj: Any) -> Any:
    """Recursively replace NaN / ±inf (invalid in strict JSON) with ``None``."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def to_json(result: AnalysisResult, indent: int = 2) -> str:
    """Return the analysis result as a strict JSON string (NaN becomes ``null``)."""
    return json.dumps(_json_safe(result.to_dict()), indent=indent, default=str, allow_nan=False)


def export_json(result: AnalysisResult, path: str | os.PathLike[str]) -> None:
    """Write the analysis result as strict JSON to *path* (NaN becomes ``null``)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_json(result))
