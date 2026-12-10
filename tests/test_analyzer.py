import datetime as dt

import numpy as np
import pandas as pd
import pytest

from dataset_inspector.analyzer import (
    TOP_VALUES,
    analyze,
    compute_basic_stats,
    compute_categorical_stats,
    detect_anomalies,
    detect_class_imbalance,
    detect_constant_columns,
    detect_date_columns,
    detect_duplicates,
    detect_id_columns,
    detect_missing,
    unique_column_names,
)


def test_basic_stats_only_numeric_columns(df):
    stats = {s.column: s for s in compute_basic_stats(df)}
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
    (info,) = detect_class_imbalance(df)
    assert info.column == "cat"
    assert info.minority_majority_ratio == pytest.approx(1 / 9, abs=1e-4)
    assert info.value_counts == {"a": 9, "b": 1}


def test_class_imbalance_balanced_returns_empty_list():
    data = pd.DataFrame({"y": ["a", "b"] * 10})
    assert detect_class_imbalance(data, target="y") == []


def test_class_imbalance_value_counts_keys_are_strings_most_frequent_first():
    data = pd.DataFrame({"y": [1] + [0] * 9})
    (info,) = detect_class_imbalance(data, target="y")
    assert list(info.value_counts.items()) == [("0", 9), ("1", 1)]


def test_class_imbalance_keeps_classes_with_the_same_text_apart():
    # 1 and "1" are two classes: str() alone would key both as "1" and lose a count.
    data = pd.DataFrame({"y": ["x"] * 30 + [1] * 10 + ["1"] * 2}, dtype=object)
    (info,) = detect_class_imbalance(data, target="y")
    assert info.value_counts == {"x": 30, "1 (int)": 10, "1 (str)": 2}
    assert sum(info.value_counts.values()) == len(data)
    assert info.minority_majority_ratio == round(2 / 30, 4)


def test_class_imbalance_labels_stay_distinct_when_a_class_spells_another():
    data = pd.DataFrame({"y": ["x"] * 30 + [1] * 10 + ["1"] * 3 + ["1 (int)"] * 2}, dtype=object)
    (info,) = detect_class_imbalance(data, target="y")
    assert sum(info.value_counts.values()) == len(data)
    assert len(info.value_counts) == 4


def test_non_text_column_names_are_reported_as_text():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(50, 2)))
    data[2] = ["a"] * 45 + ["b"] * 5
    data.loc[3, 0] = np.nan
    data.loc[4, 1] = 99.0
    result = analyze(data, ignore_cols=[1])
    assert result.ignored_columns == {"1": "user"}
    assert [s.column for s in result.basic_stats] == ["0"]
    assert [m.column for m in result.missing] == ["0"]
    assert [i.column for i in result.class_imbalance] == ["2"]
    columns = [a.column for a in analyze(data).anomalies]
    assert "1" in columns and all(isinstance(c, str) for c in columns)


def test_anomalies_iqr(df):
    anomalies = {a.column: a for a in detect_anomalies(df, method="iqr")}
    assert anomalies["num"].row_indices == [9]


def test_anomalies_zscore():
    data = pd.DataFrame({"v": [0.0, 1.0] * 25 + [100.0]})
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
    assert [i.column for i in detect_class_imbalance(data)] == ["c"]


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


@pytest.mark.parametrize("dtype", [object, "string"])
def test_duplicates_compare_text_after_nul(dtype):
    # pandas < 3.1 groups texts that differ only after a NUL character together.
    text = pd.Series(["\x00x", "\x00y", "a\x00b", "a\x00c", "a\x00c"], dtype=dtype)
    data = pd.DataFrame({"t": text, "n": [1] * 5})
    assert detect_duplicates(data) == (1, [(3, 4)])


def test_duplicates_text_after_nul_with_missing_values():
    data = pd.DataFrame({"t": ["\x00x", "\x00y", None, None], "n": [1] * 4})
    assert detect_duplicates(data) == (1, [(2, 3)])


def test_duplicates_with_repeated_column_names():
    data = pd.DataFrame([["\x00x", 1], ["\x00y", 1], ["\x00y", 1]], columns=["c", "c"])
    assert detect_duplicates(data) == (1, [(1, 2)])


@pytest.mark.parametrize("name", ["id", "ID", "user_id", "userId", "order-id", "Unnamed: 0"])
def test_detect_id_columns_by_name(name):
    data = pd.DataFrame({name: [1, 2, 3], "x": [1, 1, 1]})
    assert detect_id_columns(data) == [name]


@pytest.mark.parametrize(
    "values",
    [[1, 1, 2], [1, None, 3], [0.5, 1.5, 2.5]],
    ids=["not-unique", "has-null", "float"],
)
def test_detect_id_columns_requires_unique_int_or_text(values):
    assert detect_id_columns(pd.DataFrame({"id": values})) == []


def test_detect_id_columns_compares_text_after_nul():
    data = pd.DataFrame({"id": ["\x00a", "\x00b", "\x00c"], "x": [1, 1, 1]})
    assert detect_id_columns(data) == ["id"]


@pytest.mark.parametrize("name", ["paid", "valid", "width", "x"])
def test_detect_id_columns_ignores_regular_names(name):
    assert detect_id_columns(pd.DataFrame({name: [1, 2, 3]})) == []


def test_analyze_ignores_id_column_for_duplicates():
    data = pd.DataFrame({"id": [1, 2, 3], "a": [5, 5, 6], "b": ["x", "x", "y"]})
    result = analyze(data)
    assert result.ignored_columns == {"id": "id-like"}
    assert result.duplicate_pairs == [(0, 1)]
    assert "id" not in {s.column for s in result.basic_stats}


def test_analyze_keep_id_columns():
    data = pd.DataFrame({"id": [1, 2, 3], "a": [5, 5, 6]})
    result = analyze(data, auto_ignore_ids=False)
    assert result.ignored_columns == {}
    assert result.duplicate_row_count == 0


def test_analyze_user_ignore_cols():
    data = pd.DataFrame({"ts": [1, 2], "a": [5, 5]})
    result = analyze(data, ignore_cols=["ts"])
    assert result.ignored_columns == {"ts": "user"}
    assert result.duplicate_pairs == [(0, 1)]


def test_analyze_unknown_ignore_col_raises():
    with pytest.raises(ValueError, match="nope"):
        analyze(pd.DataFrame({"a": [1]}), ignore_cols=["nope"])


@pytest.mark.parametrize("method", ["iqr", "zscore"])
def test_anomalies_skip_binary_columns(method):
    data = pd.DataFrame({"flag": [0] * 95 + [1] * 5, "b": [False] * 95 + [True] * 5})
    assert detect_anomalies(data, method=method) == []


def test_class_imbalance_unknown_target_raises(df):
    with pytest.raises(ValueError, match="nope"):
        detect_class_imbalance(df, target="nope")


def test_analyze_unknown_target_raises(df):
    with pytest.raises(ValueError, match="nope"):
        analyze(df, target="nope")


def test_analyze_target_cannot_be_ignored(df):
    with pytest.raises(ValueError, match="cannot be ignored"):
        analyze(df, target="cat", ignore_cols=["cat"])


@pytest.mark.parametrize("method", ["iqr", "zscore"])
def test_anomaly_rows_are_positions_not_index_labels(method):
    values = [float(i % 7) for i in range(60)] + [1000.0]
    data = pd.DataFrame({"v": values}, index=[f"r{i}" for i in range(61)])
    data.iloc[3, 0] = None  # NaN must not shift positions
    anomalies = detect_anomalies(data, method=method)
    assert anomalies[0].row_indices == [60]


def test_imbalance_threshold_is_configurable():
    data = pd.DataFrame({"y": ["a"] * 6 + ["b"] * 4})  # ratio 0.667
    assert analyze(data, target="y").class_imbalance == []
    assert analyze(data, target="y", imbalance_threshold=0.8).class_imbalance


def test_max_categories_is_configurable():
    data = pd.DataFrame({"c": ["a"] * 20 + ["b", "c", "d"]})
    assert analyze(data).class_imbalance
    assert analyze(data, max_categories=3).class_imbalance == []


def test_iqr_factor_is_configurable():
    data = pd.DataFrame({"v": [float(i) for i in range(20)] + [35.0]})
    assert analyze(data).anomalies != []
    assert analyze(data, iqr_factor=3.0).anomalies == []


def test_z_threshold_is_configurable():
    data = pd.DataFrame({"v": [0.0, 1.0] * 25 + [10.0]})
    assert analyze(data, anomaly_method="zscore").anomalies != []
    assert analyze(data, anomaly_method="zscore", z_threshold=10.0).anomalies == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"imbalance_threshold": 0},
        {"imbalance_threshold": 1.5},
        {"max_categories": 1},
        {"iqr_factor": 0},
        {"z_threshold": -1},
    ],
)
def test_invalid_thresholds_raise(df, kwargs):
    with pytest.raises(ValueError):
        analyze(df, **kwargs)


@pytest.mark.parametrize(
    "columns, expected",
    [
        (["a", "b"], ["a", "b"]),
        (["a", "a", "a"], ["a", "a.1", "a.2"]),
        (["a", "a", "a.1"], ["a", "a.2", "a.1"]),  # a.1 is taken: skipped
        ([1, "1"], [1, "1.1"]),  # same text: the first keeps its name, not text
    ],
)
def test_unique_column_names(columns, expected):
    names, renames = unique_column_names(columns)
    assert names == expected
    pairs = zip(columns, expected, strict=True)
    assert renames == [(str(old), new) for old, new in pairs if old != new]


def test_analyze_repeated_column_names():
    data = pd.DataFrame(
        {0: ["x", "x", "x", "y", "y"], 1: ["x"] * 4 + ["y"], 2: [1, 1, 1, 2, 2]}
    ).set_axis(["a", "a", "c"], axis="columns")
    with pytest.warns(UserWarning, match="'a' -> 'a.1'"):
        result = analyze(data, target="a", ignore_cols=["c"])
    assert list(result.dtypes) == ["a", "a.1", "c"]
    assert result.ignored_columns == {"c": "user"}
    assert result.duplicate_pairs == [(0, 1), (0, 2)]
    # target names the first "a" (x: 3, y: 2, balanced), not "a.1" (x: 4, y: 1)
    assert result.class_imbalance == []


def test_analyze_column_names_with_same_text():
    data = pd.DataFrame([[1, 2], [3, 4]], columns=[1, "1"])
    with pytest.warns(UserWarning, match="'1' -> '1.1'"):
        result = analyze(data)
    assert list(result.dtypes) == ["1", "1.1"]  # neither dtype is lost


def test_analyze_unique_column_names_do_not_warn(df, recwarn):
    analyze(df)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


# --- constant and quasi-constant columns ------------------------------------


def test_constant_column():
    data = pd.DataFrame({"c": ["x"] * 5, "v": [1, 2, 3, 4, 5]})
    (info,) = detect_constant_columns(data)
    assert (info.column, info.value, info.count, info.percentage, info.distinct) == (
        "c",
        "x",
        5,
        100.0,
        1,
    )


def test_quasi_constant_column_at_threshold():
    data = pd.DataFrame({"q": [0] * 99 + [1], "r": [0] * 98 + [1, 2]})
    (info,) = detect_constant_columns(data)  # default threshold: 0.99
    assert (info.column, info.value, info.count, info.percentage, info.distinct) == (
        "q",
        "0",
        99,
        99.0,
        2,
    )
    assert [c.column for c in detect_constant_columns(data, threshold=0.98)] == ["q", "r"]
    assert detect_constant_columns(data, threshold=1) == []


def test_constant_columns_do_not_count_missing_values():
    data = pd.DataFrame({"a": [5.0, 5.0, None, None], "b": [5.0, None, None, None]})
    (info,) = detect_constant_columns(data)
    assert (info.column, info.count, info.percentage) == ("a", 2, 100.0)  # b: 1 value only


def test_constant_columns_skip_empty_and_single_row_datasets():
    assert detect_constant_columns(pd.DataFrame({"a": [None, None]})) == []
    assert detect_constant_columns(pd.DataFrame({"a": [1]})) == []
    assert detect_constant_columns(pd.DataFrame()) == []


def test_constant_target_reported_but_not_quasi_constant_target():
    data = pd.DataFrame({"y": [0] * 199 + [1], "z": ["k"] * 200})
    assert [c.column for c in detect_constant_columns(data, target="y")] == ["z"]
    assert [c.column for c in detect_constant_columns(data, target="z")] == ["y", "z"]


def test_constant_columns_compare_nested_values_and_nul_text_exactly():
    data = pd.DataFrame(
        {
            "nested": [[1, 2], [1, 2], [1, 2]],
            "objects": [{"a": 1}, {"a": 1}, {"a": 2}],
            "nul": ["a\x00b", "a\x00c", "a\x00b"],
        }
    )
    (info,) = detect_constant_columns(data)
    assert (info.column, info.value, info.distinct) == ("nested", "[1, 2]", 1)


def test_constant_columns_ignore_unused_categories():
    data = pd.DataFrame({"c": pd.Categorical(["a", "a", "a"], categories=["a", "b"])})
    (info,) = detect_constant_columns(data)
    assert (info.value, info.distinct) == ("a", 1)


def test_constant_columns_most_frequent_value_first_seen_on_ties():
    data = pd.DataFrame({"t": ["b", "a", "a", "b"]})
    (info,) = detect_constant_columns(data, threshold=0.5)
    assert (info.value, info.count, info.percentage) == ("b", 2, 50.0)


def test_analyze_constant_columns_skip_ignored_columns():
    data = pd.DataFrame({"id": [1, 2, 3], "c": [0, 0, 0], "d": [1, 1, 1]})
    result = analyze(data, ignore_cols=["d"])
    assert [c.column for c in result.constant_columns] == ["c"]


@pytest.mark.parametrize("value", [0, -0.5, 1.01])
def test_analyze_invalid_quasi_constant_threshold(value):
    with pytest.raises(ValueError, match="quasi_constant_threshold"):
        analyze(pd.DataFrame({"a": [1, 2]}), quasi_constant_threshold=value)


# --- date columns -----------------------------------------------------------


def _dates(values):
    infos = detect_date_columns(pd.DataFrame({"d": values}))
    return [(i.format, i.min, i.max) for i in infos]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["2024-01-05", "2023-12-31", None], ("YYYY-MM-DD", "2023-12-31", "2024-01-05")),
        (["2024/1/5", "2023/12/31"], ("YYYY/MM/DD", "2023-12-31", "2024-01-05")),
        (["31/01/2024", "15/03/2023"], ("DD/MM/YYYY", "2023-03-15", "2024-01-31")),
        (["01/31/2024", "03/15/2023"], ("MM/DD/YYYY", "2023-03-15", "2024-01-31")),
        (["31-01-2024", "15-03-2023"], ("DD-MM-YYYY", "2023-03-15", "2024-01-31")),
        (["01-31-2024", "03-15-2023"], ("MM-DD-YYYY", "2023-03-15", "2024-01-31")),
        (["31.01.2024", "15.03.2023"], ("DD.MM.YYYY", "2023-03-15", "2024-01-31")),
        (
            ["2024-01-05 08:15", "2024-01-05T08:15:30.25"],
            ("YYYY-MM-DD", "2024-01-05T08:15:00", "2024-01-05T08:15:30.250000"),
        ),
        (
            ["31/12/2024 23:59:59", "01/01/2025 00:00"],
            ("DD/MM/YYYY", "2024-12-31T23:59:59", "2025-01-01T00:00:00"),
        ),
    ],
)
def test_text_date_formats(values, expected):
    assert _dates(values) == [expected]


def test_dates_written_with_several_time_precisions():
    values = ["2024-01-05", "2024-01-06 10:00", "2024-01-04T23:59:59.5", "2024-01-05 08:00"]
    assert _dates(values) == [("YYYY-MM-DD", "2024-01-04T23:59:59.500000", "2024-01-06T10:00:00")]


def test_dates_with_hour_only_time_zones():
    values = ["2024-01-05T10:00+02", "2024-01-05T10:00-03"]
    assert _dates(values) == [
        ("YYYY-MM-DD", "2024-01-05T08:00:00+00:00", "2024-01-05T13:00:00+00:00")
    ]


def test_dates_reading_both_ways_are_read_day_first():
    assert _dates(["01/02/2024", "03/04/2024"]) == [("DD/MM/YYYY", "2024-02-01", "2024-04-03")]


def _ambiguity(values, date_order="dmy"):
    infos = detect_date_columns(pd.DataFrame({"d": values}), date_order=date_order)
    return [(i.format, i.min, i.max, i.ambiguous) for i in infos]


@pytest.mark.parametrize(
    ("values", "date_order", "expected"),
    [
        # Every value reads both ways: read in date_order, flagged ambiguous.
        (["01/02/2024", "03/04/2024"], "dmy", ("DD/MM/YYYY", "2024-02-01", "2024-04-03", True)),
        (["01/02/2024", "03/04/2024"], "mdy", ("MM/DD/YYYY", "2024-01-02", "2024-03-04", True)),
        (["01-02-2024", "03-04-2024"], "mdy", ("MM-DD-YYYY", "2024-01-02", "2024-03-04", True)),
        (
            ["01/02/2024 08:00", "03/04/2024 09:30"],
            "mdy",
            ("MM/DD/YYYY", "2024-01-02T08:00:00", "2024-03-04T09:30:00", True),
        ),
        # One value reads one way only: the format is known whatever date_order.
        (["01/02/2024", "25/04/2024"], "mdy", ("DD/MM/YYYY", "2024-02-01", "2024-04-25", False)),
        (["01/02/2024", "04/25/2024"], "dmy", ("MM/DD/YYYY", "2024-01-02", "2024-04-25", False)),
        # Day and month equal everywhere: both readings give the same dates.
        (["01/01/2024", "02/02/2024"], "mdy", ("MM/DD/YYYY", "2024-01-01", "2024-02-02", False)),
        # Dotted dates are written day first only, ISO dates have one order.
        (["01.02.2024", "03.04.2024"], "mdy", ("DD.MM.YYYY", "2024-02-01", "2024-04-03", False)),
        (["2024/01/02", "2024/03/04"], "mdy", ("YYYY/MM/DD", "2024-01-02", "2024-03-04", False)),
        (["2024-01-02", "2024-03-04"], "dmy", ("YYYY-MM-DD", "2024-01-02", "2024-03-04", False)),
    ],
)
def test_ambiguous_dates_follow_date_order(values, date_order, expected):
    assert _ambiguity(values, date_order) == [expected]


def test_datetime_columns_are_not_ambiguous():
    data = pd.DataFrame({"d": pd.to_datetime(["2024-01-02", "2024-03-04"])})
    assert [i.ambiguous for i in detect_date_columns(data, date_order="mdy")] == [False]


def test_analyze_date_order():
    data = pd.DataFrame({"d": ["01/02/2024", "03/04/2024"], "x": [1, 2]})
    [info] = analyze(data, date_order="mdy").date_columns
    assert (info.format, info.min, info.ambiguous) == ("MM/DD/YYYY", "2024-01-02", True)
    assert analyze(data).to_dict()["date_columns"][0]["ambiguous"] is True


def test_invalid_date_order_raises():
    data = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(ValueError, match="date_order"):
        analyze(data, date_order="ymd")
    with pytest.raises(ValueError, match="date_order"):
        detect_date_columns(data, date_order="DMY")


def test_times_in_a_time_zone_are_converted_to_utc():
    values = ["2024-01-05T10:00:00Z", "2024-01-05 12:30+02:00", "2024-01-04T23:00-0100"]
    assert _dates(values) == [
        ("YYYY-MM-DD", "2024-01-05T00:00:00+00:00", "2024-01-05T10:30:00+00:00")
    ]


@pytest.mark.parametrize(
    "values",
    [
        ["2024-02-30", "2024-01-01"],  # no such day
        ["2024-13-01", "2024-01-01"],  # no such month
        ["2024-01-05 24:00", "2024-01-05 10:00"],  # no such hour
        ["2024-01-05", "soon"],  # not every value is a date
        ["2024-01-05", "05/01/2024"],  # two formats
        ["2024-01-05T10:00Z", "2024-01-05T10:00"],  # local time and UTC
        ["2024-01-05T10:00:00Z", "2024-01-05T10:00:00"],  # same, read by pandas 1.5 otherwise
        ["2024-01-05 10:00", "2024-01-05  10:00"],
        ["2024", "2025"],
        ["a", "b"],
        [20240105, 20240106],
        [None, None],
    ],
)
def test_not_date_columns(values):
    assert _dates(values) == []


def test_datetime_columns():
    data = pd.DataFrame(
        {
            "naive": pd.to_datetime(["2024-01-01 10:00:00", None, "2023-01-01 00:00:00"]),
            "midnight": pd.to_datetime(["2024-01-01", "2023-01-01", None]),
            "aware": pd.to_datetime(
                ["2024-01-01 10:00:00", "2023-06-01 00:00:00", None]
            ).tz_localize("Europe/Paris"),
            "python": [dt.date(2024, 1, 1), dt.date(2020, 5, 1), None],
            "category": pd.Categorical(["2024-01-02", "2024-01-01", "2024-01-02"]),
        }
    )
    assert [(i.column, i.format, i.min, i.max) for i in detect_date_columns(data)] == [
        ("naive", None, "2023-01-01T00:00:00", "2024-01-01T10:00:00"),
        ("midnight", None, "2023-01-01", "2024-01-01"),
        ("aware", None, "2023-06-01T00:00:00+02:00", "2024-01-01T10:00:00+01:00"),
        ("python", None, "2020-05-01", "2024-01-01"),
        ("category", "YYYY-MM-DD", "2024-01-01", "2024-01-02"),
    ]


def test_date_columns_left_out_of_class_imbalance():
    data = pd.DataFrame({"day": ["2024-01-01"] * 9 + ["2024-01-02"], "y": ["a"] * 9 + ["b"]})
    assert [i.column for i in analyze(data).class_imbalance] == ["y"]
    assert [i.column for i in analyze(data, target="day").class_imbalance] == ["day"]
    assert [d.column for d in analyze(data).date_columns] == ["day"]


def test_date_columns_skip_ignored_columns():
    data = pd.DataFrame({"day": ["2024-01-01", "2024-01-02"], "x": [1, 2]})
    assert analyze(data, ignore_cols=["day"]).date_columns == []


# --- duplicates on a subset of columns --------------------------------------


def test_duplicates_on_a_subset_of_columns():
    data = pd.DataFrame({"user": [1, 2, 1, 1], "day": ["a", "a", "a", "b"], "v": [1, 2, 3, 4]})
    assert analyze(data).duplicate_row_count == 0
    result = analyze(data, duplicate_cols=["user", "day"])
    assert result.duplicate_pairs == [(0, 2)]
    assert result.duplicate_cols == ["user", "day"]
    assert analyze(data, duplicate_cols=["user"]).duplicate_pairs == [(0, 2), (0, 3)]


def test_duplicate_cols_none_or_empty_compares_every_column():
    data = pd.DataFrame({"a": [1, 1], "b": [2, 3]})
    for value in (None, []):
        result = analyze(data, duplicate_cols=value)
        assert (result.duplicate_row_count, result.duplicate_cols) == (0, None)


def test_duplicate_cols_repeats_are_dropped():
    data = pd.DataFrame({"a": [1, 1], "b": [2, 3]})
    assert analyze(data, duplicate_cols=["a", "a"]).duplicate_cols == ["a"]


def test_duplicate_cols_keep_identifier_columns():
    # user_id looks like an identifier and is unique: ignored, unless it is compared.
    data = pd.DataFrame({"user_id": [1, 2, 3], "x": [5, 5, 5]})
    assert analyze(data).ignored_columns == {"user_id": "id-like"}
    result = analyze(data, duplicate_cols=["user_id"])
    assert result.ignored_columns == {}
    assert result.duplicate_row_count == 0


def test_duplicate_cols_unknown_or_ignored_column_raises():
    data = pd.DataFrame({"a": [1, 1], "b": [2, 3]})
    with pytest.raises(ValueError, match="not found"):
        analyze(data, duplicate_cols=["a", "nope"])
    with pytest.raises(ValueError, match="cannot be ignored"):
        analyze(data, duplicate_cols=["a"], ignore_cols=["a"])


def test_duplicate_cols_name_the_first_repeated_column():
    data = pd.DataFrame([[1, 1], [1, 2]], columns=["a", "a"])
    with pytest.warns(UserWarning):
        assert analyze(data, duplicate_cols=["a"]).duplicate_pairs == [(0, 1)]
    with pytest.warns(UserWarning):
        assert analyze(data, duplicate_cols=["a.1"]).duplicate_pairs == []


def test_duplicate_cols_compare_nested_values_by_content():
    data = pd.DataFrame({"tags": [["x"], ["x"], ["y"]], "v": [1, 2, 3]})
    assert analyze(data, duplicate_cols=["tags"]).duplicate_pairs == [(0, 1)]


# --- categorical statistics -------------------------------------------------


def _cat_stats(data):
    return {c.column: (c.count, c.distinct, c.top_values) for c in compute_categorical_stats(data)}


def test_categorical_stats_text_category_and_bool_columns():
    data = pd.DataFrame(
        {
            "t": ["b", "a", None, "a", "c"],
            "c": pd.Categorical(["x", "x", "y", None, "x"], categories=["x", "y", "z"]),
            "b": [True, False, True, True, True],
            "n": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    assert _cat_stats(data) == {
        "t": (4, 3, {"a": 2, "b": 1, "c": 1}),  # ties: first seen first
        "c": (4, 2, {"x": 3, "y": 1}),  # unused category z not counted
        "b": (5, 2, {"True": 4, "False": 1}),
    }


def test_categorical_stats_keep_the_most_frequent_values():
    values = [f"v{i}" for i in range(10) for _ in range(10 - i)]  # v0 x10, v1 x9…
    (stats,) = compute_categorical_stats(pd.DataFrame({"t": values}))
    assert stats.distinct == 10
    assert list(stats.top_values) == [f"v{i}" for i in range(TOP_VALUES)]


def test_categorical_stats_empty_column():
    data = pd.DataFrame({"t": pd.Series([None, None], dtype=object)})
    assert _cat_stats(data) == {"t": (0, 0, {})}


def test_categorical_stats_same_text_values_and_nul_text_are_kept_apart():
    data = pd.DataFrame({"m": [1, "1", "1"], "nul": ["a\x00b", "a\x00c", "a\x00b"]})
    stats = _cat_stats(data)
    assert stats["m"] == (3, 2, {"1 (str)": 2, "1 (int)": 1})
    assert stats["nul"] == (3, 2, {"a\x00b": 2, "a\x00c": 1})


def test_analyze_categorical_stats_skip_ignored_date_and_nested_columns():
    data = pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u3"],
            "day": ["2024-01-01", "2024-01-02", "2024-01-01"],
            "tags": [["a"], ["b"], ["a"]],
            "city": ["Paris", "Lyon", "Paris"],
            "skip": ["x", "y", "z"],
        }
    )
    result = analyze(data, ignore_cols=["skip"])
    assert [c.column for c in result.categorical_stats] == ["city"]
