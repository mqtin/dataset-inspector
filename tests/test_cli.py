import json
import os
import subprocess
import sys

import pytest

from dataset_inspector.cli import EXIT_ERROR, EXIT_ISSUES, main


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


def test_cli_thresholds_are_passed_through(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("y\n" + "a\n" * 6 + "b\n" * 4)
    main(["--input", str(csv), "--target", "y"])
    assert "No class imbalance detected" in capsys.readouterr().out
    main(["--input", str(csv), "--target", "y", "--imbalance-threshold", "0.8"])
    assert "Column 'y' is imbalanced" in capsys.readouterr().out


def test_cli_invalid_threshold_exits_with_error(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--iqr-factor", "0"])
    assert exc.value.code == 1
    assert "iqr_factor" in capsys.readouterr().err


# --- --fail-on and exit codes ---------------------------------------------


@pytest.fixture
def clean_csv(tmp_path):
    csv = tmp_path / "clean.csv"
    csv.write_text("x,y\n1,a\n2,b\n3,a\n4,b\n")
    return csv


def test_cli_without_fail_on_returns_normally_despite_issues(sample_csv, capsys):
    # sample.csv has missing values, a duplicate row and anomalies.
    main(["--input", str(sample_csv)])
    assert "Failed checks" not in capsys.readouterr().err


def test_cli_fail_on_clean_dataset_returns_normally(clean_csv, capsys):
    main(["--input", str(clean_csv), "--fail-on", "all"])
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("content", "check"),
    [
        ("x,y\n1,a\n,b\n3,c\n", "missing"),
        ("x\n1\n1\n2\n", "duplicates"),
        ("y\n" + "a\n" * 9 + "b\n", "imbalance"),
        ("x\n" + "".join(f"{i}\n" for i in range(1, 10)) + "1000\n", "anomalies"),
        ("x,y\n1,a\n2,a\n3,a\n", "constant"),
    ],
)
def test_cli_fail_on_each_check(tmp_path, capsys, content, check):
    csv = tmp_path / "d.csv"
    csv.write_text(content)
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(csv), "--fail-on", check])
    assert exc.value.code == EXIT_ISSUES
    assert f"Failed checks (--fail-on): {check} (" in capsys.readouterr().err


def test_cli_fail_on_ignores_unselected_checks(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("x\n1\n1\n2\n")  # duplicates only
    main(["--input", str(csv), "--fail-on", "missing,anomalies,imbalance"])
    assert capsys.readouterr().err == ""


def test_cli_fail_on_lists_every_failed_check(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--fail-on", "duplicates, MISSING,duplicates"])
    assert exc.value.code == EXIT_ISSUES
    err = capsys.readouterr().err
    assert "missing (" in err
    assert "duplicates (1 duplicate row(s))" in err


def test_cli_fail_on_still_prints_report_and_writes_json(sample_csv, tmp_path, capsys):
    out_path = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--fail-on", "all", "--json", str(out_path)])
    assert exc.value.code == EXIT_ISSUES
    assert "Dataset Inspector" in capsys.readouterr().out
    assert json.loads(out_path.read_text())["duplicate_row_count"] == 1


@pytest.mark.parametrize("value", ["5", "5%", " 5 % "])
def test_cli_max_missing_tolerates_up_to_the_percentage(tmp_path, capsys, value):
    csv = tmp_path / "d.csv"
    csv.write_text("x,y\n,a\n" + "".join(f"{i},a\n" for i in range(19)))  # 1 missing out of 20
    main(["--input", str(csv), "--fail-on", "missing", "--max-missing", value])
    assert capsys.readouterr().err == ""
    with pytest.raises(SystemExit):  # the same file fails without the threshold
        main(["--input", str(csv), "--fail-on", "missing"])


def test_cli_max_missing_fails_above_the_percentage(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("x,y\n,a\n" + "".join(f"{i},a\n" for i in range(19)))  # 1 missing out of 20
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(csv), "--fail-on", "all", "--max-missing", "4.5"])
    assert exc.value.code == EXIT_ISSUES
    assert "missing (1 column(s) with more than 4.5% missing values)" in capsys.readouterr().err


def test_cli_max_duplicates(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("x\n1\n1\n2\n3\n")  # 1 duplicate out of 4 rows: 25 %
    main(["--input", str(csv), "--fail-on", "duplicates", "--max-duplicates", "25%"])
    assert capsys.readouterr().err == ""
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(csv), "--fail-on", "duplicates", "--max-duplicates", "10%"])
    assert exc.value.code == EXIT_ISSUES
    err = capsys.readouterr().err
    assert "duplicates (1 duplicate row(s), 25% of the rows, more than 10%)" in err


@pytest.mark.parametrize(
    "args",
    [
        ["--max-missing", "5"],
        ["--fail-on", "duplicates", "--max-missing", "5"],
        ["--fail-on", "missing", "--max-duplicates", "5"],
    ],
)
def test_cli_threshold_without_its_check_is_a_usage_error(sample_csv, capsys, args):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), *args])
    assert exc.value.code == 2
    assert "has no effect without --fail-on" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["abc", "-1", "101", "5%%", "nan"])
def test_cli_invalid_percentage_is_a_usage_error(sample_csv, capsys, value):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--fail-on", "all", "--max-missing", value])
    assert exc.value.code == 2
    assert "--max-missing" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["nope", "missing,nope", "", " , "])
def test_cli_fail_on_invalid_value_is_a_usage_error(sample_csv, capsys, value):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--fail-on", value])
    assert exc.value.code == 2
    assert "--fail-on" in capsys.readouterr().err


def test_cli_errors_keep_exit_code_1_with_fail_on(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(tmp_path / "missing.csv"), "--fail-on", "all"])
    assert exc.value.code == EXIT_ERROR


def test_module_entry_point_exit_codes(tmp_path, clean_csv):
    dup = tmp_path / "dup.csv"
    dup.write_text("x\n1\n1\n2\n")

    def run(*args):
        cmd = [sys.executable, "-m", "dataset_inspector", *args]
        return subprocess.run(cmd, capture_output=True, text=True).returncode

    assert run("--input", str(clean_csv), "--fail-on", "all") == 0
    assert run("--input", str(dup)) == 0
    assert run("--input", str(dup), "--fail-on", "duplicates") == EXIT_ISSUES
    assert run("--input", str(tmp_path / "nope.csv")) == EXIT_ERROR
    assert run("--input", str(dup), "--fail-on", "nope") == 2


def test_report_does_not_crash_on_legacy_stdout_encoding(sample_csv):
    # On Windows, a redirected stdout uses a legacy code page (cp1252…) that cannot
    # encode the report's box-drawing characters.
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    cmd = [sys.executable, "-m", "dataset_inspector", "--input", str(sample_csv)]
    proc = subprocess.run(cmd, capture_output=True, env=env)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert b"Dataset Inspector" in proc.stdout


# --- reading options, version, JSON write errors -------------------------------


@pytest.fixture
def semicolon_csv(tmp_path):
    csv = tmp_path / "semi.csv"
    csv.write_text("a;b;label\n1;2;x\n3;4;y\n5;6;x\n")
    return csv


def test_cli_sep(semicolon_csv, capsys):
    main(["--input", str(semicolon_csv), "--sep", ";"])
    captured = capsys.readouterr()
    assert "Columns: 3" in captured.out
    assert "Warning" not in captured.err


def test_cli_wrong_separator_warns(semicolon_csv, capsys):
    main(["--input", str(semicolon_csv)])
    captured = capsys.readouterr()
    assert "Columns: 1" in captured.out
    assert "Warning:" in captured.err
    assert "';'" in captured.err and "--sep" in captured.err


@pytest.mark.parametrize("value", ["\\t", "tab"])
def test_cli_sep_tab(tmp_path, capsys, value):
    csv = tmp_path / "d.tsv"
    csv.write_text("a\tb\n1\t2\n3\t4\n")
    main(["--input", str(csv), "--sep", value])
    assert "Columns: 2" in capsys.readouterr().out


def test_cli_sep_must_be_one_character(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--sep", ";;"])
    assert exc.value.code == 2
    assert "single character" in capsys.readouterr().err


def test_cli_encoding(tmp_path, capsys):
    csv = tmp_path / "latin1.csv"
    csv.write_bytes("ville,prix\nOrléans,1\nCréteil,2\n".encode("latin-1"))
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(csv)])
    assert exc.value.code == EXIT_ERROR
    err = capsys.readouterr().err
    assert "not valid utf-8" in err and "--encoding" in err

    main(["--input", str(csv), "--encoding", "latin-1"])
    assert "Columns: 2" in capsys.readouterr().out


def test_cli_version(capsys):
    from dataset_inspector import __version__

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"dataset-inspector {__version__}"


def test_cli_unwritable_json_exits_with_error(sample_csv, tmp_path, capsys):
    out_path = tmp_path / "no-such-dir" / "report.json"
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--json", str(out_path), "--fail-on", "all"])
    assert exc.value.code == EXIT_ERROR  # the error wins over --fail-on
    captured = capsys.readouterr()
    assert "could not write JSON report" in captured.err
    assert "Traceback" not in captured.err
    assert "Dataset Inspector" in captured.out  # the report was still printed


def test_cli_repeated_column_names_warn(tmp_path, capsys):
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "d.parquet"
    pq.write_table(pa.table([[1, 2], [3, 4]], names=["a", "a"]), path)
    main(["--input", str(path)])
    captured = capsys.readouterr()
    assert "a.1: int64" in captured.out
    assert "Warning: repeated column names" in captured.err


def test_cli_quasi_constant_threshold(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("q\n" + "0\n" * 9 + "1\n")
    main(["--input", str(csv)])
    assert "No constant or quasi-constant columns" in capsys.readouterr().out
    main(["--input", str(csv), "--quasi-constant-threshold", "0.9"])
    assert "q: quasi-constant – 90.0% of non-missing values are '0'" in capsys.readouterr().out


def test_cli_constant_column_in_report(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("x,c\n1,k\n2,k\n3,k\n")
    main(["--input", str(csv)])
    assert "c: constant – every non-missing value is 'k'" in capsys.readouterr().out


def test_cli_date_columns_in_report(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("day,x\n31/01/2024,1\n15/03/2023,2\n")
    main(["--input", str(csv)])
    assert "day: 2023-03-15 → 2024-01-31  (text, DD/MM/YYYY)" in capsys.readouterr().out


def test_cli_ambiguous_dates_in_report(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("day,x\n01/02/2024,1\n03/04/2024,2\n")
    main(["--input", str(csv)])
    out = capsys.readouterr().out
    assert "day: 2024-02-01 → 2024-04-03  (text, DD/MM/YYYY)" in out
    assert "ambiguous: every value also reads as MM/DD/YYYY; set the date order with" in out


def test_cli_date_order(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("day,x\n01/02/2024,1\n03/04/2024,2\n")
    out_path = tmp_path / "r.json"
    main(["--input", str(csv), "--date-order", "mdy", "--json", str(out_path)])
    assert "day: 2024-01-02 → 2024-03-04  (text, MM/DD/YYYY)" in capsys.readouterr().out
    [info] = json.loads(out_path.read_text())["date_columns"]
    assert (info["format"], info["ambiguous"]) == ("MM/DD/YYYY", True)


def test_cli_unambiguous_dates_have_no_note(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("day,x\n31/01/2024,1\n15/03/2023,2\n")
    main(["--input", str(csv)])
    assert "ambiguous" not in capsys.readouterr().out


def test_cli_invalid_date_order(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--date-order", "ymd"])
    assert exc.value.code == 2


def test_cli_duplicate_cols(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("user,day,v\n1,a,1\n2,a,2\n1,a,3\n")
    out_path = tmp_path / "r.json"
    main(["--input", str(csv), "--duplicate-cols", "user, day", "--json", str(out_path)])
    out = capsys.readouterr().out
    assert "Compared on columns: user, day" in out
    assert "row 2 is a duplicate of row 0" in out
    assert json.loads(out_path.read_text())["duplicate_cols"] == ["user", "day"]


def test_cli_duplicate_cols_unknown_column_errors(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(sample_csv), "--duplicate-cols", "nope"])
    assert exc.value.code == 1
    assert "nope" in capsys.readouterr().err
