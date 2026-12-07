import io
import json

import pandas as pd
import pytest

from dataset_inspector import AnalysisResult, inspect


def test_inspect_from_path(sample_csv):
    result = inspect(sample_csv)
    assert isinstance(result, AnalysisResult)
    assert result.shape == (20, 6)
    assert result.duplicate_pairs == [(11, 12)]


def test_inspect_from_str_path(sample_csv):
    assert inspect(str(sample_csv)).shape == (20, 6)


def test_inspect_sep_and_encoding(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_bytes("ville;prix\nOrléans;1\nCréteil;2\n".encode("latin-1"))
    result = inspect(csv, sep=";", encoding="latin-1")
    assert result.shape == (2, 2)
    assert list(result.dtypes) == ["ville", "prix"]


def test_inspect_warns_on_wrong_separator(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("a;b\n1;2\n")
    with pytest.warns(UserWarning, match="--sep or sep="):
        result = inspect(csv)
    assert result.shape == (1, 1)


def test_inspect_single_column_without_other_separator_does_not_warn(tmp_path, recwarn):
    csv = tmp_path / "d.csv"
    csv.write_text("value\n1\n2\n")
    inspect(csv)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_inspect_from_dataframe():
    df = pd.DataFrame({"y": ["a"] * 9 + ["b"]})
    result = inspect(df, target="y")
    assert [i.column for i in result.class_imbalance] == ["y"]


def test_inspect_options_are_keyword_only(sample_csv):
    with pytest.raises(TypeError):
        inspect(sample_csv, "label")  # type: ignore[misc]


def test_inspect_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect(tmp_path / "nope.csv")


def test_result_print_report(sample_csv):
    buf = io.StringIO()
    inspect(sample_csv).print_report(file=buf)
    assert "Dataset Inspector" in buf.getvalue()


def test_result_to_json(sample_csv, tmp_path):
    out = tmp_path / "r.json"
    text = inspect(sample_csv).to_json(out)
    assert json.loads(text) == json.loads(out.read_text())
    assert json.loads(text)["shape"] == [20, 6]


def test_failed_checks_defaults_to_every_check():
    df = pd.DataFrame({"x": [1.0, 1.0, None, 2.0]})
    assert inspect(df).failed_checks() == ["missing", "duplicates"]


def test_failed_checks_only_reports_selected_checks_in_canonical_order():
    df = pd.DataFrame({"x": [1.0, 1.0, None, 2.0]})
    result = inspect(df)
    assert result.failed_checks(["duplicates", "missing", "imbalance"]) == [
        "missing",
        "duplicates",
    ]
    assert result.failed_checks("duplicates") == ["duplicates"]  # a single name
    assert result.failed_checks([]) == []


def test_failed_checks_clean_dataset():
    assert inspect(pd.DataFrame({"x": [1, 2, 3]})).failed_checks() == []


def test_failed_checks_unknown_name_raises():
    with pytest.raises(ValueError, match="nope"):
        inspect(pd.DataFrame({"x": [1, 2]})).failed_checks(["missing", "nope"])
