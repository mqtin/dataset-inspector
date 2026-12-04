import json

import pytest

from dataset_inspector.cli import main


def test_cli_prints_report(sample_csv, capsys):
    main(["--input", str(sample_csv)])
    out = capsys.readouterr().out
    assert "Dataset Inspector" in out
    assert "Rows   : 20 " in out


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


def test_cli_sample_duplicates_found_despite_id_column(sample_csv, capsys):
    # examples/sample.csv has two identical rows (ids 12 and 13) differing only by id.
    main(["--input", str(sample_csv)])
    out = capsys.readouterr().out
    assert "id (identifier-like)" in out
    assert "1 duplicate row(s) found" in out


def test_cli_ignore_cols_unknown_column_errors(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--ignore-cols", "nope"])
    assert exc.value.code == 1
    assert "nope" in capsys.readouterr().err


def test_cli_unknown_target_exits_with_error(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--target", "nope"])
    assert exc.value.code == 1
    assert "Target column not found" in capsys.readouterr().err
