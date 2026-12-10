import io
import json
import sys

import pandas as pd

from dataset_inspector.analyzer import analyze
from dataset_inspector.report import export_json


def _strict_load(path):
    def reject(token):
        raise ValueError(f"non-standard JSON token: {token}")

    return json.loads(path.read_text(), parse_constant=reject)


def test_export_json_replaces_nan_with_null(tmp_path):
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0], "empty": [float("nan")] * 3})
    out = tmp_path / "report.json"
    export_json(analyze(data), str(out))
    report = _strict_load(out)
    empty_stats = next(s for s in report["basic_stats"] if s["column"] == "empty")
    assert empty_stats["mean"] is None


def test_export_json_replaces_inf_with_null(tmp_path):
    data = pd.DataFrame({"a": [1.0, float("inf"), 3.0]})
    out = tmp_path / "report.json"
    export_json(analyze(data), str(out))
    report = _strict_load(out)
    assert report["basic_stats"][0]["max"] is None


def test_export_json_keeps_all_anomaly_rows(tmp_path):
    values = list(range(100)) + [10_000 + i for i in range(30)]
    out = tmp_path / "report.json"
    export_json(analyze(pd.DataFrame({"v": values})), str(out))
    anomaly = _strict_load(out)["anomalies"][0]
    assert anomaly["count"] == 30
    assert len(anomaly["row_indices"]) == 30


def test_terminal_report_caps_duplicate_list():
    import io

    from dataset_inspector.report import MAX_LISTED, print_report

    data = pd.DataFrame({"a": [1] * 500})
    buf = io.StringIO()
    print_report(analyze(data), file=buf)
    out = buf.getvalue()
    assert "499 duplicate row(s) found" in out
    assert out.count("is a duplicate of row") == MAX_LISTED
    assert f"… and {499 - MAX_LISTED} more" in out


def test_terminal_report_shows_quartiles():
    import io

    from dataset_inspector.report import print_report

    buf = io.StringIO()
    print_report(analyze(pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0]})), file=buf)
    assert "q25=2.0000  median=3.0000  q75=4.0000" in buf.getvalue()


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _report(file) -> None:
    analyze(pd.DataFrame({"a": [1, 2, 3]})).print_report(file=file)


def test_report_coloured_on_a_terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    out = _FakeTTY()
    _report(out)
    assert "\033[" in out.getvalue()


def test_report_to_a_file_has_no_colour_when_stdout_is_a_terminal(monkeypatch):
    # Colours used to be decided once, from sys.stdout, at import time.
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr("sys.stdout", _FakeTTY())
    buf = io.StringIO()
    _report(buf)
    assert "\033[" not in buf.getvalue()
    _report(None)  # default: sys.stdout, looked up at call time
    assert "\033[" in sys.stdout.getvalue()


def test_no_color_env_disables_colour(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    out = _FakeTTY()
    _report(out)
    assert "\033[" not in out.getvalue()


def test_terminal_report_shortens_long_constant_values():
    from dataset_inspector.report import MAX_VALUE_WIDTH, print_report

    value = "x" * 100
    buf = io.StringIO()
    print_report(analyze(pd.DataFrame({"c": [value] * 3})), file=buf)
    out = buf.getvalue()
    assert value not in out
    assert repr("x" * (MAX_VALUE_WIDTH - 1) + "…") in out


def test_terminal_report_categorical_stats():
    from dataset_inspector.report import print_report

    data = pd.DataFrame({"t": [f"v{i}" for i in range(7)] + ["v0"]})
    buf = io.StringIO()
    print_report(analyze(data), file=buf)
    out = buf.getvalue()
    assert "count=8  distinct=7" in out
    assert "top: v0 (2), v1 (1), v2 (1), v3 (1), v4 (1), … and 2 more" in out
