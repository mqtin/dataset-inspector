import io
import json

import pandas as pd
import pytest

import dataset_inspector
from dataset_inspector import AnalysisResult, inspect


def test_inspect_from_path(sample_csv):
    result = inspect(sample_csv)
    assert isinstance(result, AnalysisResult)
    assert result.shape == (20, 6)
    assert result.duplicate_pairs == [(11, 12)]


def test_inspect_from_str_path(sample_csv):
    assert inspect(str(sample_csv)).shape == (20, 6)


def test_inspect_from_dataframe():
    df = pd.DataFrame({"y": ["a"] * 9 + ["b"]})
    result = inspect(df, target="y")
    assert result.class_imbalance is not None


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


def test_public_api_exports():
    for name in dataset_inspector.__all__:
        assert hasattr(dataset_inspector, name), name
