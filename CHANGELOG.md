# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-10

Adds four checks: constant and quasi-constant columns, date columns (with `--date-order` for
dates that read both day first and month first), duplicate rows on a subset of columns, and
statistics for categorical columns. `--fail-on all` now includes the new `constant` check: a
pipeline using it can start failing on a dataset with a constant column, list the checks to keep
it unchanged. See **Added**.

### Added
- Constant and quasi-constant columns: a column whose non-missing values are all the same, or
  whose most frequent value makes up at least 99% of them, is reported in a new "Constant
  Columns" section, in `AnalysisResult.constant_columns` (a list of the new `ConstantInfo`:
  `column`, `value`, `count`, `percentage`, `distinct`) and in the `constant_columns` key of
  the JSON report. Ignored columns are not checked, and the `--target` column is reported only
  when it is constant.
- `--quasi-constant-threshold RATIO` (and `quasi_constant_threshold=` in `inspect()`), default
  0.99: `1` reports constant columns only.
- `constant` check for `--fail-on` and `AnalysisResult.failed_checks()`. `--fail-on all`
  includes it: list the checks to keep a pipeline unchanged.
- Date columns: datetime columns, and text columns whose every non-missing value writes a date
  in one format (`YYYY-MM-DD` with an optional time zone, `YYYY/MM/DD`, `DD/MM/YYYY`,
  `MM/DD/YYYY`, `DD-MM-YYYY`, `MM-DD-YYYY`, `DD.MM.YYYY`, each with an optional time), are
  reported with their earliest and latest date in a "Date Columns" section, in
  `AnalysisResult.date_columns` (a list of the new `DateInfo`: `column`, `format`, `min`,
  `max`, `ambiguous`) and in the `date_columns` key of the JSON report. See "Date columns" in
  the README.
- `--date-order {dmy,mdy}` (and `date_order=` in `inspect()`), default `dmy`: how to read a date
  column whose every value reads both day first and month first (`01/02/2024`), giving other
  dates. Such a column is flagged as ambiguous in the report and has `DateInfo.ambiguous` (the
  `ambiguous` key in the JSON report) set to true. Dotted dates (`DD.MM.YYYY`) are always read
  day first.
- `--duplicate-cols COLS` (and `duplicate_cols=` in `inspect()`): find duplicate rows on these
  columns only, rows with the same values in them whatever their other columns. They cannot be
  in `--ignore-cols`, and are compared even when they look like identifiers. The report and the
  new `duplicate_cols` key of the JSON report (and `AnalysisResult.duplicate_cols`) give the
  columns compared, `null` (`None`) for every column that is not ignored.
- Categorical statistics: every text, categorical and boolean column that is not ignored and
  holds neither dates nor nested values gets its count of non-missing values, of distinct
  values, and its 5 most frequent values, in a "Categorical Statistics" section, in
  `AnalysisResult.categorical_stats` (a list of the new `CategoricalStats`: `column`, `count`,
  `distinct`, `top_values`) and in the `categorical_stats` key of the JSON report.

### Changed
- Date columns are left out of automatic class-imbalance detection: a text column of at most
  `--max-categories` distinct dates was checked as if its dates were classes. A date
  column given as `--target` is still checked.

## [0.3.1] - 2026-12-09

Fixes `inspect()` on a DataFrame or Parquet file with repeated column names, and raises
`ValueError` for a damaged `.xz` or `.zip` file. The `parquet` extra now requires **pyarrow 12**,
and the exception types of the public API are covered by semantic versioning. See **Changed**.

### Changed
- The `parquet` extra requires **pyarrow 12** or later (was 10.0.1). With pyarrow 10 and 11, a
  Python process that wrote a Parquet file could crash with a segmentation fault when exiting
  (apache/arrow#36069, fixed in pyarrow 12.0.0): the test suite, which writes Parquet files,
  did every few runs. Reading Parquet files, which is all dataset-inspector does, was not seen
  to crash. See "Parquet and pyarrow" in the README.
- The exception types raised by `inspect()` and the `AnalysisResult` methods are part of the
  contract covered by semantic versioning: `ValueError` for an invalid option or a file whose
  content cannot be read, `OSError` for a file that cannot be opened or written, `ImportError`
  for a missing optional dependency, `UserWarning` for warnings. Their messages are not. See
  "Stability" in the README.
- Package metadata: the MIT license is declared (`license = "MIT"`, so building from source
  needs setuptools 77 or later), and the classifiers add `Environment :: Console` and
  `Typing :: Typed` (the package ships `py.typed`) and move to
  `Development Status :: 5 - Production/Stable`.

### Fixed
- `inspect(df)` with repeated column names (`pd.DataFrame(..., columns=["a", "a"])`) crashed
  with `ValueError: The truth value of a Series is ambiguous` or a `TypeError`, and a Parquet
  file with repeated column names could not be read. They are now renamed as pandas renames a
  repeated CSV header (`a`, `a.1`, `a.2`…), with a warning, so the report is the same as for a
  CSV file. Column names with the same text (`1` and `"1"`) are renamed too: one of them was
  missing from `dtypes`.
- A damaged `.xz` or `.zip` file raised `lzma.LZMAError` or `zipfile.BadZipFile` from
  `inspect()`; it now raises `ValueError`, like the other files whose content cannot be read.

## [0.3.0] - 2026-12-09

Reads JSON, JSON Lines and Parquet files, and lets `--fail-on` tolerate a share of missing values
and duplicate rows. This release has breaking changes: it requires **Python 3.11**,
`ColumnStats.name` is renamed `ColumnStats.column`, and the JSON report moves to
`schema_version` 2. See **Changed**.

### Added
- JSON, JSON Lines and Parquet input, chosen from the file extension (`.json`, `.jsonl`,
  `.ndjson`, `.parquet`, `.pq`, optionally followed by `.gz`, `.bz2` or `.xz` for JSON).
  Any other extension is still read as CSV.
- `--format` (and `format=` in `inspect()`) to set the input format when the extension does not
  tell: `csv`, `json`, `jsonl` or `parquet`.
- `parquet` extra: `pip install 'dataset-inspector[parquet]'` installs pyarrow. Reading a
  Parquet file without it is an error (exit code 1) that says what to install.
- `--max-missing PCT` and `--max-duplicates PCT` set how many issues `--fail-on` tolerates:
  `missing` fails only when a column has more than PCT % missing values, `duplicates` only when
  more than PCT % of the rows are duplicates (`--max-missing 5%`, `--max-duplicates 0.1%`).
  The default, 0, keeps failing on any issue. Given without their check in `--fail-on`, they
  are an invalid argument (exit code 2).
- `AnalysisResult.failed_checks(max_missing=..., max_duplicates=...)`: the same thresholds in
  Python.

### Changed
- **Requires Python 3.11 or later** (3.10 reached end of life in October 2026), and
  numpy 1.23.2 or later (the first numpy with Python 3.11 wheels).
- **Breaking:** `ColumnStats.name` is renamed `ColumnStats.column`, like the column field of
  `MissingInfo`, `AnomalyInfo` and `ImbalanceInfo`. In the JSON report, `basic_stats[].name`
  becomes `basic_stats[].column`, and `schema_version` is now `2`.
  Migration: `stats.name` → `stats.column`, `report["basic_stats"][i]["name"]` →
  `report["basic_stats"][i]["column"]`.
- JSON Schema: `anomalies[].method` and the `ignored_columns` values accept any text instead
  of a closed list (`iqr`/`zscore`, `user`/`id-like`), so that a value added in a minor release
  does not fail the validation of a report against an older copy of the schema. The README
  says which values can be added, and that `--fail-on all` includes checks added later.

### Fixed
- A dataset with nested values (lists, dicts, arrays: JSON objects and arrays, Parquet list and
  struct columns) crashed the analysis with `TypeError: unhashable type`, including through
  `inspect(df)`. Nested values are now compared by content to find duplicate rows, and their
  columns are left out of the class-imbalance check; such a column cannot be the target.
- With pandas older than 3.1, texts that differ only after a NUL character (`"a\x00b"` and
  `"a\x00c"`) were taken to be equal: rows were reported as duplicates when they were not, and
  an identifier column holding such texts was not recognised as one.
- `inspect(df)` with column names that are not text (`pd.DataFrame(array)` has columns `0`,
  `1`, …) put them unchanged in `ColumnStats.name`, `MissingInfo.column`,
  `AnomalyInfo.column`, `ImbalanceInfo.column` and the `ignored_columns` keys, and the JSON
  report did not match its schema. Column names are now always written as text, as in `dtypes`.
- Class imbalance: classes of different types with the same text (`1` and `"1"` in a column of
  mixed types) shared one `value_counts` key, and the count of one of them was lost. They now
  get their type name: `"1 (int)"`, `"1 (str)"`.

## [0.2.0] - 2026-12-07

The public API and the JSON report are now in the form planned for 1.0. This release has
breaking changes for Python users and JSON consumers: see **Changed** and **Removed**.

### Added
- `--fail-on CHECKS` for CI: exit with code 3 when one of the given checks (`missing`,
  `duplicates`, `imbalance`, `anomalies`, or `all`) finds an issue. Errors still exit with
  code 1, invalid arguments with code 2.
- `AnalysisResult.failed_checks(checks)`: the `--fail-on` logic for Python users, returns the
  checks that found an issue.
- JSON report: `schema_version` key (`1`), and a JSON Schema of the report shipped with the
  package (`dataset_inspector/report.schema.json`).
- `ImbalanceInfo` dataclass for class-imbalance results.
- README: "JSON report" and "Stability" sections describing what semantic versioning covers.
- `--sep` and `--encoding` (and `sep=` / `encoding=` in `inspect()`) to read `;`- or
  tab-separated files and non-UTF-8 files. `--sep '\t'` or `--sep tab` for a tab.
- A warning when the file comes out as a single column whose header contains `;`, a tab or
  `|`: it was probably read with the wrong separator. It was silently analysed as one column.
- `--version`.

### Changed
- **Breaking:** `AnalysisResult.class_imbalance` is a list of `ImbalanceInfo`
  (`column`, `value_counts`, `minority_majority_ratio`), empty when no column is imbalanced. It
  was a dict keyed by column, or `None`. In the JSON report, `class_imbalance` is a list of
  objects (was an object or `null`) and the always-true `imbalanced` key is gone;
  `value_counts` keys are strings, most frequent class first.
  Migration: `for info in result.class_imbalance: info.column, info.value_counts`.

### Removed
- **Breaking:** `dataset_inspector` no longer exports `analyze`, `load_csv`,
  `detect_id_columns`, `print_report`, `to_json` and `export_json`. Use `inspect()` and the
  `AnalysisResult` methods: `inspect(df_or_path, ...)`, `result.print_report()`,
  `result.to_json(path)`. The public API is now `inspect`, `AnalysisResult`, `ColumnStats`,
  `MissingInfo`, `AnomalyInfo`, `ImbalanceInfo` and `__version__`.

### Fixed
- On Windows, the CLI crashed with `UnicodeEncodeError` (exit code 1) when its output was
  redirected to a file or a pipe, as in CI. Characters the output encoding cannot represent are
  now replaced.
- The terminal report decided its colours once, from stdout, when the package was imported:
  `result.print_report(file=...)` wrote ANSI escape codes into the file when stdout was a
  terminal. Colours are now decided for the stream written to, and are off when the
  `NO_COLOR` environment variable is set.
- A `--json` path that cannot be written (missing directory, no permission) printed a
  traceback. It is now an error message, with exit code 1.
- A file that is not valid UTF-8 now gets an error message suggesting `--encoding`.

## [0.1.0] - 2026-12-04

### Added
- Python API: `from dataset_inspector import inspect`. `inspect(path_or_dataframe, **options)`
  returns an `AnalysisResult` with `print_report()` and `to_json()` helpers.
- Identifier-like columns (`id`, `user_id`, `userId`, `Unnamed: 0`…) are detected and excluded
  from duplicates, statistics, anomalies and class-imbalance checks.
- `--ignore-cols` to exclude more columns, `--keep-id-cols` to disable the automatic exclusion.
- Configurable thresholds: `--imbalance-threshold`, `--max-categories`, `--iqr-factor`,
  `--z-threshold`.
- Quartiles (q25, q75) in the terminal report.
- JSON report: `ignored_columns` key and a `count` per anomaly.
- Type hints shipped with the package (`py.typed`).

### Changed
- **Requires Python 3.10 or later** (3.9 is end-of-life).
- An unknown `--target` column is now an error (exit code 1) instead of a warning.
- Row numbers are 0-based positions, header excluded, everywhere (anomalies used DataFrame
  index labels before).
- The terminal report lists at most 10 duplicate pairs; the JSON report has them all.
- JSON report lists every anomalous row (was silently capped at 20).

### Fixed
- Duplicates were never found when the file had an identifier column.
- Duplicates were matched by hash only, so a hash collision could pair two different rows.
- Binary (0/1) and boolean columns had their minority value reported as outliers.
- Invalid JSON (`NaN`) for empty numeric columns; `NaN` and `inf` are now written as `null`.
- numpy `RuntimeWarning`s printed for empty or infinite columns.
- Class-imbalance auto-detection relied on a pandas behaviour deprecated in pandas 3 and removed
  in pandas 4.

### Removed
- `requirements.txt` (dependencies are declared in `pyproject.toml`).

## [0.0.2] - 2026-03-26

### Added
- MIT license and README badges.

## [0.0.1] - 2026-03-26

### Added
- First release: CLI with basic statistics, missing values, duplicate rows with
  (first occurrence, duplicate) pairs, class imbalance, IQR / z-score anomaly detection,
  terminal report and JSON export.

[Unreleased]: https://github.com/mqtin/dataset-inspector/compare/v0.4.0...dev
[0.4.0]: https://github.com/mqtin/dataset-inspector/releases/tag/v0.4.0
[0.3.1]: https://github.com/mqtin/dataset-inspector/releases/tag/v0.3.1
[0.3.0]: https://github.com/mqtin/dataset-inspector/releases/tag/v0.3.0
[0.2.0]: https://github.com/mqtin/dataset-inspector/releases/tag/v0.2.0
[0.1.0]: https://github.com/mqtin/dataset-inspector/releases/tag/v0.1.0
[0.0.2]: https://pypi.org/project/dataset-inspector/0.0.2/
[0.0.1]: https://pypi.org/project/dataset-inspector/0.0.1/
