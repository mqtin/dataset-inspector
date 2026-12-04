import json

import pytest

from dataset_inspector.cli import main


def test_cli_prints_report(sample_csv, capsys):
    main(["--input", str(sample_csv)])
    out = capsys.readouterr().out
    assert "Dataset Inspector" in out
    assert "Rows   : 20" in out


def test_cli_json_export(sample_csv, tmp_path, capsys):
    out_path = tmp_path / "report.json"
    main(["--input", str(sample_csv), "--json", str(out_path)])
    report = json.loads(out_path.read_text())
    assert report["shape"] == [20, 6]


def test_cli_missing_file_exits_with_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(tmp_path / "missing.csv")])
    assert exc.value.code == 1
    assert "file not found" in capsys.readouterr().err
