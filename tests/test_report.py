import json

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
    empty_stats = next(s for s in report["basic_stats"] if s["name"] == "empty")
    assert empty_stats["mean"] is None


def test_export_json_replaces_inf_with_null(tmp_path):
    data = pd.DataFrame({"a": [1.0, float("inf"), 3.0]})
    out = tmp_path / "report.json"
    export_json(analyze(data), str(out))
    report = _strict_load(out)
    assert report["basic_stats"][0]["max"] is None
