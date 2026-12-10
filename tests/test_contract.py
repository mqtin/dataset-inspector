"""The public contract covered by semantic versioning.

These tests pin what users and scripts rely on: the exported Python API, the
dataclass fields, the command-line options, the exit codes and the JSON report.
A failure here means the change is visible to users: if it is intended, update the
test, the CHANGELOG and, for a breaking change, the major version (or
SCHEMA_VERSION for the JSON report).

The terminal report and stderr messages are not part of the contract.
"""

from __future__ import annotations

import dataclasses
import importlib.resources
import inspect as pyinspect
import json
import math
from pathlib import Path
from typing import Any

import jsonschema
import pandas as pd
import pytest

import dataset_inspector
from dataset_inspector import (
    AnalysisResult,
    AnomalyInfo,
    CategoricalStats,
    ColumnStats,
    ConstantInfo,
    DateInfo,
    ImbalanceInfo,
    MissingInfo,
    inspect,
)
from dataset_inspector.analyzer import CHECKS, SCHEMA_VERSION
from dataset_inspector.cli import EXIT_ERROR, EXIT_ISSUES, EXIT_OK, build_parser

GOLDEN = Path(__file__).resolve().parent / "golden"

# ---------------------------------------------------------------------------
# Python API
# ---------------------------------------------------------------------------


def test_public_names():
    assert set(dataset_inspector.__all__) == {
        "AnalysisResult",
        "AnomalyInfo",
        "CategoricalStats",
        "ColumnStats",
        "ConstantInfo",
        "DateInfo",
        "ImbalanceInfo",
        "MissingInfo",
        "__version__",
        "inspect",
    }
    for name in dataset_inspector.__all__:
        assert hasattr(dataset_inspector, name), name


def test_inspect_signature():
    kw = pyinspect.Parameter.KEYWORD_ONLY
    params = [(p.name, p.kind, p.default) for p in pyinspect.signature(inspect).parameters.values()]
    assert params == [
        ("data", pyinspect.Parameter.POSITIONAL_OR_KEYWORD, pyinspect.Parameter.empty),
        ("target", kw, None),
        ("anomaly_method", kw, "iqr"),
        ("ignore_cols", kw, None),
        ("auto_ignore_ids", kw, True),
        ("duplicate_cols", kw, None),
        ("imbalance_threshold", kw, 0.4),
        ("max_categories", kw, 20),
        ("iqr_factor", kw, 1.5),
        ("z_threshold", kw, 3.0),
        ("quasi_constant_threshold", kw, 0.99),
        ("date_order", kw, "dmy"),
        ("sep", kw, ","),
        ("encoding", kw, "utf-8"),
        ("format", kw, None),
    ]


@pytest.mark.parametrize(
    ("cls", "names"),
    [
        (
            AnalysisResult,
            [
                "shape",
                "dtypes",
                "basic_stats",
                "missing",
                "duplicate_row_count",
                "duplicate_pairs",
                "class_imbalance",
                "anomalies",
                "ignored_columns",
                "constant_columns",
                "date_columns",
                "duplicate_cols",
                "categorical_stats",
            ],
        ),
        (ColumnStats, ["column", "mean", "std", "min", "max", "median", "q25", "q75"]),
        (MissingInfo, ["column", "count", "percentage"]),
        (AnomalyInfo, ["column", "row_indices", "method"]),
        (ImbalanceInfo, ["column", "value_counts", "minority_majority_ratio"]),
        (ConstantInfo, ["column", "value", "count", "percentage", "distinct"]),
        (DateInfo, ["column", "format", "min", "max", "ambiguous"]),
        (CategoricalStats, ["column", "count", "distinct", "top_values"]),
    ],
    ids=lambda v: v.__name__ if isinstance(v, type) else "",
)
def test_dataclass_fields(cls, names):
    assert [f.name for f in dataclasses.fields(cls)] == names


def test_failed_checks_signature():
    params = pyinspect.signature(AnalysisResult.failed_checks).parameters
    kw = pyinspect.Parameter.KEYWORD_ONLY
    assert [(p.name, p.kind, p.default) for p in list(params.values())[2:]] == [
        ("max_missing", kw, 0.0),
        ("max_duplicates", kw, 0.0),
    ]


def test_analysis_result_methods():
    for name in ("print_report", "to_json", "to_dict", "failed_checks"):
        assert callable(getattr(AnalysisResult, name)), name
    assert CHECKS == ("missing", "duplicates", "imbalance", "anomalies", "constant")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def test_cli_options():
    options = {s for a in build_parser()._actions for s in a.option_strings}
    assert options == {
        "-h",
        "--help",
        "-i",
        "--input",
        "--format",
        "--sep",
        "--encoding",
        "-t",
        "--target",
        "--anomaly-method",
        "--imbalance-threshold",
        "--max-categories",
        "--iqr-factor",
        "--z-threshold",
        "--quasi-constant-threshold",
        "--date-order",
        "--ignore-cols",
        "--duplicate-cols",
        "--keep-id-cols",
        "--json",
        "--fail-on",
        "--max-missing",
        "--max-duplicates",
        "-v",
        "--verbose",
        "--version",
    }


def test_cli_exit_codes():
    assert (EXIT_OK, EXIT_ERROR, EXIT_ISSUES) == (0, 1, 3)  # 2 is argparse's usage error


def test_cli_format_values():
    parser = build_parser()
    for value in ("csv", "json", "jsonl", "parquet"):
        parser.parse_args(["-i", "x", "--format", value])


def test_cli_fail_on_values():
    parser = build_parser()
    for value in (*CHECKS, "all"):
        parser.parse_args(["-i", "x.csv", "--fail-on", value])


# ---------------------------------------------------------------------------
# JSON report
# ---------------------------------------------------------------------------


def _schema() -> dict[str, Any]:
    text = importlib.resources.files("dataset_inspector").joinpath("report.schema.json")
    return json.loads(text.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_schema_is_shipped_and_valid():
    schema = _schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["properties"]["schema_version"]["const"] == SCHEMA_VERSION


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(lambda s: inspect(s), id="sample"),
        pytest.param(lambda s: inspect(s, target="label", ignore_cols=["city"]), id="options"),
        pytest.param(lambda s: inspect(s, anomaly_method="zscore", z_threshold=1.0), id="zscore"),
        pytest.param(lambda _: inspect(pd.DataFrame({"y": [0] * 9 + [1]})), id="imbalance"),
        pytest.param(
            lambda _: inspect(pd.DataFrame({"x": [None, None], "y": ["a", "a"]})),
            id="nan-stats-and-duplicates",
        ),
        pytest.param(
            lambda _: inspect(pd.DataFrame({"v": [{"a": 1}, {"a": 1}], "t": [[1], [2]]})),
            id="nested-values",
        ),
        pytest.param(
            lambda _: inspect(pd.DataFrame({"c": [7] * 200, "q": [0] * 199 + [1]})),
            id="constant-columns",
        ),
        pytest.param(
            lambda _: inspect(
                pd.DataFrame(
                    {
                        "d": ["2024-01-31", "2023-05-01"],
                        "t": ["2024-01-31T08:00:00+01:00", "2024-01-31T08:00:00Z"],
                        "x": pd.to_datetime(["2024-01-01", None]),
                        "a": ["01/02/2024", "03/04/2024"],  # ambiguous
                    }
                ),
                date_order="mdy",
            ),
            id="date-columns",
        ),
        pytest.param(lambda s: inspect(s, duplicate_cols=["city", "label"]), id="duplicate-cols"),
        pytest.param(
            lambda _: inspect(
                pd.DataFrame(
                    {
                        "t": [1, "1", "a", None],
                        "b": [True, False, True, True],
                        "c": pd.Categorical(["x", "y", "x", "x"]),
                        "e": [None, None, None, None],
                    }
                )
            ),
            id="categorical-stats",
        ),
    ],
)
def test_json_report_matches_schema(sample_csv, result):
    report = json.loads(result(sample_csv).to_json())
    jsonschema.validate(report, _schema(), cls=jsonschema.Draft202012Validator)


def _assert_same(actual: Any, expected: Any, path: str = "$") -> None:
    """Compare JSON values exactly, floats up to rounding across platforms."""
    if isinstance(expected, float) and isinstance(actual, float):
        assert math.isclose(actual, expected, rel_tol=1e-9), path
    elif isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert list(actual) == list(expected), f"{path}: keys differ"
        for k in expected:
            _assert_same(actual[k], expected[k], f"{path}.{k}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_same(a, e, f"{path}[{i}]")
    else:
        assert actual == expected, path
        assert type(actual) is type(expected), f"{path}: type differs"


def test_json_report_matches_schema_with_non_text_column_names():
    # inspect(df) accepts any column names; the report writes them as text.
    data = pd.DataFrame({0: [1.0, 2.0, None, 4.0, 100.0], 1: ["a", "a", "a", "a", "b"]})
    report = json.loads(inspect(data).to_json())
    jsonschema.validate(report, _schema(), cls=jsonschema.Draft202012Validator)
    assert report["missing"][0]["column"] == "0"
    assert report["class_imbalance"][0]["column"] == "1"


def test_json_report_matches_schema_with_repeated_column_names():
    # Repeated names would lose dtypes keys; 1 and "1" are repeated once written as text.
    data = pd.DataFrame([[1, 2, "x", 3], [1, 2, "y", 4]], columns=["a", "a", 1, "1"])
    with pytest.warns(UserWarning):
        report = json.loads(inspect(data).to_json())
    jsonschema.validate(report, _schema(), cls=jsonschema.Draft202012Validator)
    assert list(report["dtypes"]) == ["a", "a.1", "1", "1.1"]


# The exception types are part of the contract (README, "Stability"); messages are not.
@pytest.mark.parametrize(
    "call, exc",
    [
        (lambda p: inspect(pd.DataFrame({"a": [1]}), target="b"), ValueError),
        (lambda p: inspect(pd.DataFrame({"a": [1]}), ignore_cols=["b"]), ValueError),
        (lambda p: inspect(pd.DataFrame({"a": [1]}), iqr_factor=0), ValueError),
        (lambda p: inspect(pd.DataFrame({"a": [1]}), anomaly_method="x"), ValueError),
        (lambda p: inspect(p / "d.csv", format="x"), ValueError),
        (lambda p: inspect(p / "missing.csv"), FileNotFoundError),
        (lambda p: inspect(p), OSError),  # a directory
        (lambda p: inspect(_write(p / "d.csv", b"")), ValueError),
        (lambda p: inspect(_write(p / "d.csv", b'a\n"x\n')), ValueError),
        (lambda p: inspect(_write(p / "d.csv", b"a\n\xe9\n")), UnicodeDecodeError),
        (lambda p: inspect(_write(p / "d.json", b"{")), ValueError),
        (lambda p: inspect(_write(p / "d.json", b"[1]")), ValueError),
        (lambda p: inspect(_write(p / "d.csv.xz", b"x")), ValueError),
        (lambda p: inspect(pd.DataFrame({"a": [1]})).failed_checks("x"), ValueError),
        (lambda p: inspect(pd.DataFrame({"a": [1]})).to_json(p / "no" / "r.json"), OSError),
    ],
)
def test_exception_types(tmp_path, call, exc):
    with pytest.raises(exc):
        call(tmp_path)


def _write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def test_schema_accepts_new_values_of_choice_fields():
    # A minor release can add an anomaly method or a reason to ignore a column: a report
    # using one must still validate against an older copy of the schema.
    report = json.loads(inspect(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]})).to_json())
    report["anomalies"][0]["method"] = "mad"
    report["ignored_columns"] = {"x": "constant"}
    jsonschema.validate(report, _schema(), cls=jsonschema.Draft202012Validator)


def test_json_report_golden(sample_csv):
    """The JSON report of examples/sample.csv, key order included."""
    actual = json.loads(inspect(sample_csv).to_json())
    expected = json.loads((GOLDEN / "sample.json").read_text(encoding="utf-8"))
    # dtype names depend on the pandas version ('object' before pandas 3, 'str' since)
    assert list(actual.pop("dtypes")) == list(expected.pop("dtypes"))
    _assert_same(actual, expected)
