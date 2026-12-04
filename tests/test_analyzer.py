import pandas as pd
import pytest

from dataset_inspector.analyzer import (
    analyze,
    compute_basic_stats,
    detect_anomalies,
    detect_class_imbalance,
    detect_duplicates,
    detect_missing,
)


def test_basic_stats_only_numeric_columns(df):
    stats = {s.name: s for s in compute_basic_stats(df)}
    assert set(stats) == {"num", "with_nan"}
    assert stats["num"].min == 1.0
    assert stats["num"].max == 100.0
    assert stats["num"].median == pytest.approx(5.5)


def test_detect_missing(df):
    missing = detect_missing(df)
    assert len(missing) == 1
    assert missing[0].column == "with_nan"
    assert missing[0].count == 2
    assert missing[0].percentage == 20.0


def test_detect_duplicates():
    data = pd.DataFrame({"a": [1, 2, 1, 3, 1], "b": ["x", "y", "x", "z", "x"]})
    count, pairs = detect_duplicates(data)
    assert count == 2
    assert pairs == [(0, 2), (0, 4)]


def test_no_duplicates(df):
    assert detect_duplicates(df) == (0, [])


def test_class_imbalance_auto_detects_categorical(df):
    result = detect_class_imbalance(df)
    assert result is not None
    assert result["cat"]["minority_majority_ratio"] == pytest.approx(1 / 9, abs=1e-4)


def test_class_imbalance_balanced_returns_none():
    data = pd.DataFrame({"y": ["a", "b"] * 10})
    assert detect_class_imbalance(data, target="y") is None


def test_anomalies_iqr(df):
    anomalies = {a.column: a for a in detect_anomalies(df, method="iqr")}
    assert anomalies["num"].row_indices == [9]


def test_anomalies_zscore():
    data = pd.DataFrame({"v": [0.0] * 50 + [100.0]})
    anomalies = detect_anomalies(data, method="zscore")
    assert anomalies[0].row_indices == [50]


def test_anomalies_unknown_method(df):
    with pytest.raises(ValueError):
        detect_anomalies(df, method="nope")


def test_analyze_to_dict_roundtrip(df):
    d = analyze(df).to_dict()
    assert d["shape"] == [10, 3]
    assert set(d) >= {"basic_stats", "missing", "duplicate_pairs", "anomalies"}


def test_class_imbalance_detects_string_dtype_columns():
    data = pd.DataFrame({"c": pd.Series(["a"] * 9 + ["b"], dtype="string")})
    result = detect_class_imbalance(data)
    assert result is not None and "c" in result


def test_duplicates_treat_nan_as_equal():
    data = pd.DataFrame({"a": [1.0, None, None], "b": ["x", "y", "y"]})
    assert detect_duplicates(data) == (1, [(1, 2)])


def test_duplicates_are_exact_not_hash_based(monkeypatch):
    # Force every row to hash to the same value: distinct rows must not be paired.
    monkeypatch.setattr(
        pd.util, "hash_pandas_object", lambda df, index=False: pd.Series([0] * len(df))
    )
    data = pd.DataFrame({"a": [1, 2, 3]})
    assert detect_duplicates(data) == (0, [])


def test_duplicates_empty_dataframe():
    assert detect_duplicates(pd.DataFrame()) == (0, [])
