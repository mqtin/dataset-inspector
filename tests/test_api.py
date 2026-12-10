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


def test_failed_checks_max_missing_is_a_percentage_per_column():
    # 1 missing value out of 20 rows: 5 %.
    df = pd.DataFrame({"x": [None, *range(19)], "y": range(20)})
    result = inspect(df)
    assert result.failed_checks("missing") == ["missing"]
    assert result.failed_checks("missing", max_missing=5) == []  # 5 % is not more than 5 %
    assert result.failed_checks("missing", max_missing=4.9) == ["missing"]


def test_failed_checks_max_missing_uses_exact_counts_not_rounded_percentages():
    # 1 out of 3 rows is 33.333…%, reported as 33.33: it is more than 33.33 %.
    result = inspect(pd.DataFrame({"x": [None, 1.0, 2.0]}))
    assert result.missing[0].percentage == 33.33
    assert result.failed_checks("missing", max_missing=33.33) == ["missing"]


def test_failed_checks_max_duplicates_is_a_percentage_of_rows():
    # 1 duplicate row out of 1000: 0.1 %.
    df = pd.DataFrame({"x": [0, *range(999)]})
    result = inspect(df)
    assert result.duplicate_row_count == 1
    assert result.failed_checks("duplicates") == ["duplicates"]
    assert result.failed_checks("duplicates", max_duplicates=0.1) == []
    assert result.failed_checks("duplicates", max_duplicates=0.05) == ["duplicates"]


def test_failed_checks_thresholds_do_not_change_other_checks():
    df = pd.DataFrame({"x": [1.0, 1.0, None, 2.0]})
    assert inspect(df).failed_checks(max_missing=100, max_duplicates=100) == []


@pytest.mark.parametrize(
    "kwargs", [{"max_missing": -1}, {"max_duplicates": 101}, {"max_missing": float("nan")}]
)
def test_failed_checks_percentage_out_of_range_raises(kwargs):
    with pytest.raises(ValueError, match="percentage"):
        inspect(pd.DataFrame({"x": [1, 2]})).failed_checks(**kwargs)


def test_inspect_dataframe_with_repeated_column_names():
    # Crashed with "The truth value of a Series is ambiguous" or a TypeError.
    data = pd.DataFrame([[1, 2, "x"], [1, 2, "x"], [3, 4, "y"]], columns=["a", "a", "b"])
    with pytest.warns(UserWarning, match="repeated column names") as record:
        result = inspect(data)
    assert record[0].filename == __file__  # points at the caller of inspect()
    assert list(result.dtypes) == ["a", "a.1", "b"]
    assert result.duplicate_pairs == [(0, 1)]
    json.loads(result.to_json())
    result.print_report(file=io.StringIO())


def test_inspect_same_report_for_repeated_names_in_dataframe_and_csv(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("a,a,b\n1,2,x\n1,2,x\n")
    with pytest.warns(UserWarning):
        from_df = inspect(pd.DataFrame([[1, 2, "x"], [1, 2, "x"]], columns=["a", "a", "b"]))
    assert from_df.to_dict() == inspect(csv).to_dict()


def test_failed_checks_constant():
    df = pd.DataFrame({"x": [1, 2, 3], "c": ["k", "k", "k"]})
    result = inspect(df)
    assert result.failed_checks() == ["constant"]
    assert inspect(df[["x"]]).failed_checks("constant") == []


def test_inspect_quasi_constant_threshold():
    df = pd.DataFrame({"q": [0] * 9 + [1]})
    assert inspect(df).constant_columns == []
    (info,) = inspect(df, quasi_constant_threshold=0.9).constant_columns
    assert (info.column, info.percentage, info.distinct) == ("q", 90.0, 2)


def test_inspect_date_order(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("day\n01/02/2024\n03/04/2024\n")
    (info,) = inspect(csv, date_order="mdy").date_columns
    assert (info.format, info.min, info.max, info.ambiguous) == (
        "MM/DD/YYYY",
        "2024-01-02",
        "2024-03-04",
        True,
    )
    with pytest.raises(ValueError, match="date_order"):
        inspect(csv, date_order="ydm")
