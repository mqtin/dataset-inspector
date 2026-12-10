"""Command-line interface for Dataset Inspector."""

from __future__ import annotations

import argparse
import io
import sys
import warnings

from dataset_inspector import __version__
from dataset_inspector.analyzer import (
    CHECKS,
    DATE_ORDERS,
    DEFAULT_DATE_ORDER,
    DEFAULT_ENCODING,
    DEFAULT_IMBALANCE_THRESHOLD,
    DEFAULT_IQR_FACTOR,
    DEFAULT_MAX_CATEGORIES,
    DEFAULT_QUASI_CONSTANT_THRESHOLD,
    DEFAULT_SEP,
    DEFAULT_Z_THRESHOLD,
    FORMAT_NAMES,
    FORMATS,
    AnalysisResult,
    analyze,
    detect_format,
    load_dataset,
)
from dataset_inspector.report import export_json, print_report
from dataset_inspector.utils import setup_logging

# Exit codes. 2 is argparse's own code for invalid command-line usage.
EXIT_OK = 0
EXIT_ERROR = 1  # the input could not be read, an option value is invalid or the JSON not written
EXIT_ISSUES = 3  # the analysis found issues selected with --fail-on


def _print_warnings(caught: list[warnings.WarningMessage]) -> None:
    for w in caught:
        if issubclass(w.category, UserWarning):
            print(f"Warning: {w.message}", file=sys.stderr)


def _parse_sep(value: str) -> str:
    """Parse --sep: one character; ``\\t`` and ``tab`` stand for a tab."""
    if value in ("\\t", "tab"):
        return "\t"
    if len(value) != 1:
        raise argparse.ArgumentTypeError(f"expected a single character, got {value!r}")
    return value


def _parse_fail_on(value: str) -> list[str]:
    """Parse the --fail-on value: comma-separated check names, or ``all``."""
    names = [n.strip().lower() for n in value.split(",") if n.strip()]
    if not names:
        raise argparse.ArgumentTypeError("expected at least one check")
    unknown = [n for n in names if n != "all" and n not in CHECKS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown check(s): {', '.join(unknown)} (choose from {', '.join(CHECKS)}, all)"
        )
    if "all" in names:
        return list(CHECKS)
    return [c for c in CHECKS if c in names]  # canonical order, no repeats


def _parse_percentage(value: str) -> float:
    """Parse --max-missing / --max-duplicates: a percentage, ``5`` or ``5%``."""
    text = value.strip().removesuffix("%").strip()
    try:
        number = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a percentage such as 5 or 0.1%, got {value!r}"
        ) from None
    if not 0 <= number <= 100:
        raise argparse.ArgumentTypeError(f"expected a percentage in [0, 100], got {value!r}")
    return number


def describe_failures(
    result: AnalysisResult,
    checks: list[str],
    max_missing: float = 0.0,
    max_duplicates: float = 0.0,
) -> list[str]:
    """Describe each check of *checks* that found an issue in *result*."""
    n_missing = len(result._missing_above(max_missing))
    rows = result.shape[0]
    dup_share = result.duplicate_row_count / rows * 100 if rows else 0.0
    details = {
        "missing": (
            f"{n_missing} column(s) with more than {max_missing:g}% missing values"
            if max_missing
            else f"{n_missing} column(s) with missing values"
        ),
        "duplicates": (
            f"{result.duplicate_row_count} duplicate row(s), {dup_share:.3g}% of the rows, "
            f"more than {max_duplicates:g}%"
            if max_duplicates
            else f"{result.duplicate_row_count} duplicate row(s)"
        ),
        "imbalance": f"{len(result.class_imbalance)} imbalanced column(s)",
        "anomalies": (
            f"{len({i for a in result.anomalies for i in a.row_indices})} row(s) flagged "
            f"in {len(result.anomalies)} column(s)"
        ),
        "constant": f"{len(result.constant_columns)} constant or quasi-constant column(s)",
    }
    failed = result.failed_checks(checks, max_missing=max_missing, max_duplicates=max_duplicates)
    return [f"{c} ({details[c]})" for c in failed]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset-inspector",
        description="Analyze a dataset (CSV, JSON, JSON Lines or Parquet) and detect common "
        "data issues before ML training.",
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Path to the file to analyze. Its format comes from the extension: .json, "
        ".jsonl/.ndjson, .parquet/.pq (optionally followed by .gz, .bz2 or .xz), anything "
        "else is read as CSV. See --format.",
    )
    parser.add_argument(
        "--format",
        choices=FORMATS,
        default=None,
        help="Format of the input file, when its extension does not tell: csv, json (an "
        "array of objects, one per row), jsonl (one object per line) or parquet (needs "
        "pyarrow: pip install 'dataset-inspector[parquet]').",
    )
    parser.add_argument(
        "--sep",
        type=_parse_sep,
        default=DEFAULT_SEP,
        metavar="CHAR",
        help=f"Column separator of the CSV file, e.g. ';' or '\\t' (default: '{DEFAULT_SEP}').",
    )
    parser.add_argument(
        "--encoding",
        default=DEFAULT_ENCODING,
        metavar="ENC",
        help="Text encoding of the CSV, JSON or JSON Lines file, e.g. latin-1 "
        f"(default: {DEFAULT_ENCODING}).",
    )
    parser.add_argument(
        "-t",
        "--target",
        default=None,
        help="Name of the target column (for class-imbalance check).",
    )
    parser.add_argument(
        "--anomaly-method",
        choices=["iqr", "zscore"],
        default="iqr",
        help="Method used for anomaly detection (default: iqr).",
    )
    thresholds = parser.add_argument_group("thresholds")
    thresholds.add_argument(
        "--imbalance-threshold",
        type=float,
        default=DEFAULT_IMBALANCE_THRESHOLD,
        metavar="RATIO",
        help="Flag a column as imbalanced when minority/majority class ratio is below "
        f"RATIO, in (0, 1] (default: {DEFAULT_IMBALANCE_THRESHOLD}).",
    )
    thresholds.add_argument(
        "--max-categories",
        type=int,
        default=DEFAULT_MAX_CATEGORIES,
        metavar="N",
        help="Without --target, check imbalance on text/categorical columns with at most "
        f"N distinct values (default: {DEFAULT_MAX_CATEGORIES}).",
    )
    thresholds.add_argument(
        "--iqr-factor",
        type=float,
        default=DEFAULT_IQR_FACTOR,
        metavar="K",
        help="IQR method: outliers are outside [Q1 - K*IQR, Q3 + K*IQR] "
        f"(default: {DEFAULT_IQR_FACTOR}).",
    )
    thresholds.add_argument(
        "--z-threshold",
        type=float,
        default=DEFAULT_Z_THRESHOLD,
        metavar="Z",
        help=f"Z-score method: outliers have |z| > Z (default: {DEFAULT_Z_THRESHOLD}).",
    )
    thresholds.add_argument(
        "--quasi-constant-threshold",
        type=float,
        default=DEFAULT_QUASI_CONSTANT_THRESHOLD,
        metavar="RATIO",
        help="Flag a column as quasi-constant when its most frequent value makes up at "
        "least RATIO of its non-missing values, in (0, 1]; 1 flags constant columns only "
        f"(default: {DEFAULT_QUASI_CONSTANT_THRESHOLD}).",
    )
    parser.add_argument(
        "--date-order",
        choices=DATE_ORDERS,
        default=DEFAULT_DATE_ORDER,
        help="How to read a column of dates that read both day first and month first, "
        "like 01/02/2024: dmy (day first) or mdy (month first) "
        f"(default: {DEFAULT_DATE_ORDER}).",
    )
    parser.add_argument(
        "--ignore-cols",
        default="",
        metavar="COLS",
        help="Comma-separated columns to exclude from duplicates, statistics, "
        "anomalies, class-imbalance and constant-column checks (e.g. 'id,timestamp').",
    )
    parser.add_argument(
        "--duplicate-cols",
        default="",
        metavar="COLS",
        help="Comma-separated columns to compare to find duplicate rows: rows with the same "
        "values in them are duplicates, whatever their other columns (e.g. 'user_id,date'). "
        "Default: every column that is not ignored.",
    )
    parser.add_argument(
        "--keep-id-cols",
        action="store_true",
        help="Do not automatically ignore identifier-like columns (id, user_id, …).",
    )
    parser.add_argument(
        "--json",
        default=None,
        metavar="PATH",
        help="Export the report as JSON to the given path.",
    )
    parser.add_argument(
        "--fail-on",
        type=_parse_fail_on,
        default=[],
        metavar="CHECKS",
        help=f"Exit with code {EXIT_ISSUES} when one of these checks finds an issue: "
        f"comma-separated list of {', '.join(CHECKS)}, or 'all'. Without this "
        "option the exit code does not depend on the report. Errors exit with code "
        f"{EXIT_ERROR} (unreadable file, invalid value) or 2 (invalid arguments).",
    )
    parser.add_argument(
        "--max-missing",
        type=_parse_percentage,
        default=None,
        metavar="PCT",
        help="With --fail-on missing: tolerate up to PCT%% missing values per column, e.g. 5 "
        "or 5%% (default: 0, any missing value fails).",
    )
    parser.add_argument(
        "--max-duplicates",
        type=_parse_percentage,
        default=None,
        metavar="PCT",
        help="With --fail-on duplicates: tolerate up to PCT%% of duplicate rows, e.g. 0.1%% "
        "(default: 0, any duplicate row fails).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    for option, value, check in (
        ("--max-missing", args.max_missing, "missing"),
        ("--max-duplicates", args.max_duplicates, "duplicates"),
    ):
        if value is not None and check not in args.fail_on:
            parser.error(f"{option} has no effect without --fail-on {check} (or all)")
    logger = setup_logging(verbose=args.verbose)
    # The report uses box-drawing characters and may contain any column name. When
    # stdout is redirected on Windows its encoding is a legacy code page (cp1252…)
    # that cannot encode them: replace those characters instead of crashing.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")

    fmt = args.format or detect_format(args.input)
    name = FORMAT_NAMES[fmt]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            df = load_dataset(args.input, format=fmt, sep=args.sep, encoding=args.encoding)
    except FileNotFoundError:
        print(f"Error: file not found – {args.input}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
    except UnicodeDecodeError as exc:
        logger.debug("Failed to decode %s", name, exc_info=True)
        print(
            f"Error: could not read {name} – it is not valid {args.encoding} ({exc.reason} at "
            f"byte {exc.start}); set its encoding with --encoding, e.g. --encoding latin-1",
            file=sys.stderr,
        )
        sys.exit(EXIT_ERROR)
    except Exception as exc:
        logger.debug("Failed to load %s", name, exc_info=True)
        print(f"Error: could not read {name} – {exc}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
    _print_warnings(caught)

    ignore_cols = [c.strip() for c in args.ignore_cols.split(",") if c.strip()]
    duplicate_cols = [c.strip() for c in args.duplicate_cols.split(",") if c.strip()]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            result = analyze(
                df,
                target=args.target,
                anomaly_method=args.anomaly_method,
                ignore_cols=ignore_cols,
                auto_ignore_ids=not args.keep_id_cols,
                imbalance_threshold=args.imbalance_threshold,
                max_categories=args.max_categories,
                iqr_factor=args.iqr_factor,
                z_threshold=args.z_threshold,
                quasi_constant_threshold=args.quasi_constant_threshold,
                duplicate_cols=duplicate_cols or None,
                date_order=args.date_order,
            )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
    _print_warnings(caught)

    print_report(result)

    if args.json:
        try:
            export_json(result, args.json)
        except OSError as exc:
            logger.debug("Failed to write JSON report", exc_info=True)
            print(f"Error: could not write JSON report – {exc}", file=sys.stderr)
            sys.exit(EXIT_ERROR)
        print(f"JSON report saved to {args.json}")

    failures = describe_failures(
        result,
        args.fail_on,
        max_missing=args.max_missing or 0.0,
        max_duplicates=args.max_duplicates or 0.0,
    )
    if failures:
        print(f"Failed checks (--fail-on): {'; '.join(failures)}", file=sys.stderr)
        sys.exit(EXIT_ISSUES)
