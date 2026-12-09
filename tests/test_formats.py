"""Input formats: CSV, JSON, JSON Lines and Parquet, and nested values."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from dataset_inspector import analyzer, inspect
from dataset_inspector.analyzer import FORMATS, detect_format, detect_nested_columns, load_dataset
from dataset_inspector.cli import EXIT_ERROR, main


@pytest.fixture
def sample_df(sample_csv) -> pd.DataFrame:
    return pd.read_csv(sample_csv)


def _records(df: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(df.to_json(orient="records"))  # type: ignore[no-any-return]


def _write(df: pd.DataFrame, path, fmt: str) -> None:
    if fmt == "csv":
        df.to_csv(path, index=False)
    elif fmt == "json":
        path.write_text(json.dumps(_records(df)))
    elif fmt == "jsonl":
        path.write_text("".join(json.dumps(r) + "\n" for r in _records(df)))
    else:
        df.to_parquet(path, index=False)


def _report(result):
    report = result.to_dict()
    del report["dtypes"]  # differ between readers (int64 / float64 / object / str)
    return report


# --- format detection --------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "fmt"),
    [
        ("data.csv", "csv"),
        ("data.tsv", "csv"),
        ("data.txt", "csv"),
        ("data", "csv"),
        ("data.csv.gz", "csv"),
        ("archive.gz", "csv"),
        ("data.json", "json"),
        ("DATA.JSON", "json"),
        ("data.jsonl", "jsonl"),
        ("data.ndjson", "jsonl"),
        ("data.jsonl.gz", "jsonl"),
        ("data.json.bz2", "json"),
        ("data.parquet", "parquet"),
        ("data.pq", "parquet"),
        ("my.data.v2.jsonl", "jsonl"),
    ],
)
def test_detect_format(name, fmt):
    assert detect_format(name) == fmt


# --- every format gives the same report ---------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
def test_same_report_for_every_format(sample_df, sample_csv, tmp_path, fmt):
    if fmt == "parquet":
        pytest.importorskip("pyarrow")
    path = tmp_path / f"data.{fmt}"
    _write(sample_df, path, fmt)
    result = inspect(path, target="label")
    assert result.shape == (20, 6)
    assert result.duplicate_pairs == [(11, 12)]
    assert _report(result) == _report(inspect(sample_csv, target="label"))


def test_parquet_keeps_dtypes(sample_df, tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "data.parquet"
    sample_df.to_parquet(path, index=False)
    assert inspect(path).dtypes == {str(c): str(d) for c, d in sample_df.dtypes.items()}


def test_compressed_jsonl(sample_df, sample_csv, tmp_path):
    path = tmp_path / "data.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in _records(sample_df))
    assert _report(inspect(path)) == _report(inspect(sample_csv))


def test_format_overrides_extension(tmp_path):
    path = tmp_path / "export.txt"
    path.write_text('{"x": 1}\n{"x": 1}\n')
    result = inspect(path, format="jsonl")
    assert result.shape == (2, 1)
    assert result.duplicate_pairs == [(0, 1)]


def test_unknown_format(tmp_path):
    with pytest.raises(ValueError, match="Unknown format"):
        load_dataset(tmp_path / "d.csv", format="xlsx")


# --- JSON and JSON Lines specifics -----------------------------------------------


def test_json_missing_keys_are_missing_values(tmp_path):
    path = tmp_path / "d.json"
    path.write_text('[{"a": 1, "b": "x"}, {"a": 2}, {"b": "y", "c": null}]')
    result = inspect(path)
    assert list(result.dtypes) == ["a", "b", "c"]  # order of first appearance
    assert {m.column: m.count for m in result.missing} == {"a": 1, "b": 1, "c": 3}


def test_json_does_not_parse_dates(tmp_path):
    # pandas.read_json would turn a "date" column into datetimes; CSV keeps text.
    path = tmp_path / "d.json"
    path.write_text('[{"date": "2024-01-01"}, {"date": "2024-01-02"}]')
    assert inspect(path).dtypes["date"] != "datetime64[ns]"


def test_json_object_instead_of_array(tmp_path):
    path = tmp_path / "d.json"
    path.write_text('{"a": 1}')
    with pytest.raises(ValueError, match=r"got a JSON object.*--format jsonl"):
        inspect(path)


def test_json_array_element_not_an_object(tmp_path):
    path = tmp_path / "d.json"
    path.write_text('[{"a": 1}, [1, 2]]')
    with pytest.raises(ValueError, match="array element 1 is a JSON array"):
        inspect(path)


def test_invalid_json(tmp_path):
    path = tmp_path / "d.json"
    path.write_text('[{"a": 1},')
    with pytest.raises(ValueError, match="invalid JSON"):
        inspect(path)


def test_empty_json_array(tmp_path):
    path = tmp_path / "d.json"
    path.write_text("[]")
    result = inspect(path)
    assert result.shape == (0, 0)
    assert result.failed_checks() == []


def test_jsonl_invalid_line_is_reported(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": \n')
    with pytest.raises(ValueError, match="line 3 is not valid JSON"):
        inspect(path)


def test_jsonl_line_not_an_object(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"a": 1}\n\n42\n')
    with pytest.raises(ValueError, match="line 3 is a JSON number"):
        inspect(path)


def test_jsonl_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n   \n{"a": 1}\n')
    result = inspect(path)
    assert result.shape == (3, 1)
    assert result.duplicate_pairs == [(0, 2)]  # records, not lines


def test_jsonl_encoding(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_bytes('{"ville": "Orléans"}\n'.encode("latin-1"))
    with pytest.raises(UnicodeDecodeError):
        inspect(path)
    assert inspect(path, encoding="latin-1").shape == (1, 1)


def test_json_unsupported_compression(tmp_path):
    path = tmp_path / "d.json.zip"
    path.write_bytes(b"PK")
    with pytest.raises(ValueError, match=r"\.zip compression is not supported"):
        inspect(path)


def test_no_separator_warning_for_json(tmp_path, recwarn):
    path = tmp_path / "d.jsonl"
    path.write_text('{"a;b": 1}\n')
    inspect(path)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_parquet_without_pyarrow(tmp_path, monkeypatch):
    def no_engine(*args, **kwargs):
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr(pd, "read_parquet", no_engine)
    with pytest.raises(ImportError, match=r"pip install 'dataset-inspector\[parquet\]'"):
        inspect(tmp_path / "d.parquet")


# --- nested values ------------------------------------------------------------


def test_nested_values_are_compared_by_content(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(
        '{"x": 1, "meta": {"a": 1, "b": 2}, "tags": [1, 2]}\n'
        '{"x": 1, "meta": {"b": 2, "a": 1}, "tags": [1, 2]}\n'  # same, keys reordered
        '{"x": 1, "meta": {"a": 1, "b": 2}, "tags": [2, 1]}\n'  # list order matters
        '{"x": 1, "meta": null, "tags": "[1, 2]"}\n'  # a string is not a list
        '{"x": 1, "meta": null, "tags": [1, 2]}\n'
    )
    result = inspect(path)
    assert result.duplicate_pairs == [(0, 1)]
    assert result.missing[0].column == "meta"


def test_nested_columns_are_not_classes(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps([{"tags": ["a"]}] * 9 + [{"tags": ["b"]}]))
    assert inspect(path).class_imbalance == []
    with pytest.raises(ValueError, match="nested values"):
        inspect(path, target="tags")


def test_nested_id_like_column_is_not_an_identifier():
    df = pd.DataFrame({"key": [{"a": 1}, {"a": 2}], "x": [1, 1]})
    result = inspect(df)
    assert result.ignored_columns == {}
    assert result.duplicate_row_count == 0


def test_nested_values_in_dataframe():
    # inspect(df) crashed with "unhashable type" before nested values were handled.
    df = pd.DataFrame({"v": [np.array([1, 2]), np.array([1, 2]), np.array([3])], "n": [1, 1, 2]})
    assert inspect(df).duplicate_pairs == [(0, 1)]


def test_nested_value_is_not_equal_to_text_spelling_it():
    # Nested values used to be replaced by a text: "\ufffenested:" followed by their JSON.
    df = pd.DataFrame({"v": [[1, 2], "\ufffenested:[1, 2]", "[1, 2]"], "n": [1, 1, 1]})
    assert inspect(df).duplicate_row_count == 0


@pytest.mark.parametrize(
    "value",
    [[1], {"a": 1}, np.array([1]), (1, [2])],
    ids=["list", "dict", "array", "tuple-of-list"],
)
def test_detect_nested_columns(value):
    df = pd.DataFrame({"v": pd.Series(["a", value, None], dtype=object), "n": [1, 2, 3]})
    assert detect_nested_columns(df) == ["v"]


def test_detect_nested_columns_does_not_scan_scalar_columns(monkeypatch):
    # Text and number columns are known to be hashable without hashing each value.
    def fail(value):
        raise AssertionError("value scanned")

    monkeypatch.setattr(analyzer, "_is_hashable", fail)
    df = pd.DataFrame(
        {
            "text": pd.Series(["a", "b", None], dtype=object),
            "num": pd.Series([1, 2.5, None], dtype=object),
            "when": pd.Series([pd.Timestamp("2026-01-01"), None, None], dtype=object),
        }
    )
    assert detect_nested_columns(df) == []


def test_parquet_list_and_struct_columns(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "d.parquet"
    pd.DataFrame(
        {
            "tags": [[1, 2], [1, 2], [3]],
            "meta": [{"a": 1}, {"a": 1}, {"a": 2}],
            "label": ["x", "x", "y"],
        }
    ).to_parquet(path, index=False)
    result = inspect(path)
    assert result.duplicate_pairs == [(0, 1)]
    assert [i.column for i in result.class_imbalance] == []


# --- command line ---------------------------------------------------------------


def test_cli_reads_jsonl(sample_df, tmp_path, capsys):
    path = tmp_path / "data.jsonl"
    _write(sample_df, path, "jsonl")
    main(["--input", str(path)])
    assert "Rows   : 20 " in capsys.readouterr().out


def test_cli_format_option(tmp_path, capsys):
    path = tmp_path / "export.txt"
    path.write_text('[{"x": 1}, {"x": 2}]')
    main(["--input", str(path), "--format", "json"])
    assert "Rows   : 2 " in capsys.readouterr().out


def test_cli_invalid_json_exits_with_error(tmp_path, capsys):
    path = tmp_path / "d.json"
    path.write_text('{"a": 1}')
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(path)])
    assert exc.value.code == EXIT_ERROR
    assert "could not read JSON – expected a JSON array" in capsys.readouterr().err


def test_cli_parquet_without_pyarrow(tmp_path, capsys, monkeypatch):
    def no_engine(*args, **kwargs):
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr(pd, "read_parquet", no_engine)
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(tmp_path / "d.parquet")])
    assert exc.value.code == EXIT_ERROR
    assert "could not read Parquet – reading Parquet files needs pyarrow" in (
        capsys.readouterr().err
    )


def test_cli_unknown_format_is_a_usage_error(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--format", "xlsx"])
    assert exc.value.code == 2


def test_parquet_with_repeated_column_names(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "d.parquet"
    pq.write_table(pa.table([[1, 1], [2, 2]], names=["a", "a"]), path)
    with pytest.warns(UserWarning, match="'a' -> 'a.1'"):
        result = inspect(path)
    assert list(result.dtypes) == ["a", "a.1"]
    assert result.duplicate_pairs == [(0, 1)]


def test_invalid_parquet_is_a_value_error(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "d.parquet"
    path.write_text("not parquet")
    with pytest.raises(ValueError):
        load_dataset(path)


@pytest.mark.parametrize("name", ["d.csv.xz", "d.csv.zip", "d.jsonl.xz"])
def test_damaged_compressed_file_is_a_value_error(tmp_path, name):
    # lzma.LZMAError and zipfile.BadZipFile are neither ValueError nor OSError.
    path = tmp_path / name
    path.write_text("not compressed")
    with pytest.raises(ValueError, match="damaged or unreadable file"):
        load_dataset(path)


@pytest.mark.parametrize("name", ["d.csv.gz", "d.jsonl.bz2"])
def test_damaged_gzip_or_bz2_file_is_an_os_error(tmp_path, name):
    path = tmp_path / name
    path.write_text("not compressed")
    with pytest.raises(OSError):
        load_dataset(path)
