"""Command-line interface for Dataset Inspector."""

from __future__ import annotations

import argparse
import io
import sys

from dataset_inspector.analyzer import (
    DEFAULT_IMBALANCE_THRESHOLD,
    DEFAULT_IQR_FACTOR,
    DEFAULT_MAX_CATEGORIES,
    DEFAULT_Z_THRESHOLD,
    AnalysisResult,
    analyze,
    load_csv,
)
from dataset_inspector.report import export_json, print_report
from dataset_inspector.utils import setup_logging

# Exit codes. 2 is argparse's own code for invalid command-line usage.
EXIT_OK = 0
EXIT_ERROR = 1  # the input could not be read or an option value is invalid
EXIT_ISSUES = 3  # the analysis found issues selected with --fail-on

FAIL_ON_CHECKS = ("missing", "duplicates", "imbalance", "anomalies")


def _parse_fail_on(value: str) -> list[str]:
    """Parse the --fail-on value: comma-separated check names, or ``all``."""
    names = [n.strip().lower() for n in value.split(",") if n.strip()]
    if not names:
        raise argparse.ArgumentTypeError("expected at least one check")
    unknown = [n for n in names if n != "all" and n not in FAIL_ON_CHECKS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown check(s): {', '.join(unknown)} (choose from {', '.join(FAIL_ON_CHECKS)}, all)"
        )
    if "all" in names:
        return list(FAIL_ON_CHECKS)
    return [c for c in FAIL_ON_CHECKS if c in names]  # canonical order, no repeats


def failed_checks(result: AnalysisResult, checks: list[str]) -> list[str]:
    """Describe each check of *checks* that found an issue in *result*."""
    failures: list[str] = []
    if "missing" in checks and result.missing:
        failures.append(f"missing ({len(result.missing)} column(s) with missing values)")
    if "duplicates" in checks and result.duplicate_row_count:
        failures.append(f"duplicates ({result.duplicate_row_count} duplicate row(s))")
    if "imbalance" in checks and result.class_imbalance:
        failures.append(f"imbalance ({len(result.class_imbalance)} imbalanced column(s))")
    if "anomalies" in checks and result.anomalies:
        n_rows = len({i for a in result.anomalies for i in a.row_indices})
        failures.append(f"anomalies ({n_rows} row(s) flagged in {len(result.anomalies)} column(s))")
    return failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset-inspector",
        description="Analyze a CSV dataset and detect common data issues before ML training.",
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Path to the CSV file to analyze.",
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
    parser.add_argument(
        "--ignore-cols",
        default="",
        metavar="COLS",
        help="Comma-separated columns to exclude from duplicates, statistics, "
        "anomalies and class-imbalance checks (e.g. 'id,timestamp').",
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
        f"comma-separated list of {', '.join(FAIL_ON_CHECKS)}, or 'all'. Without this "
        "option the exit code does not depend on the report. Errors exit with code "
        f"{EXIT_ERROR} (unreadable file, invalid value) or 2 (invalid arguments).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the CLI."""
    args = build_parser().parse_args(argv)
    logger = setup_logging(verbose=args.verbose)
    # The report uses box-drawing characters and may contain any column name. When
    # stdout is redirected on Windows its encoding is a legacy code page (cp1252…)
    # that cannot encode them: replace those characters instead of crashing.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")

    try:
        df = load_csv(args.input)
    except FileNotFoundError:
        print(f"Error: file not found – {args.input}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
    except Exception as exc:
        logger.debug("Failed to load CSV", exc_info=True)
        print(f"Error: could not read CSV – {exc}", file=sys.stderr)
        sys.exit(EXIT_ERROR)

    ignore_cols = [c.strip() for c in args.ignore_cols.split(",") if c.strip()]
    try:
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
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(EXIT_ERROR)

    print_report(result)

    if args.json:
        export_json(result, args.json)
        print(f"JSON report saved to {args.json}")

    failures = failed_checks(result, args.fail_on)
    if failures:
        print(f"Failed checks (--fail-on): {'; '.join(failures)}", file=sys.stderr)
        sys.exit(EXIT_ISSUES)
