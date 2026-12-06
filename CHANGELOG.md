# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `--fail-on CHECKS` for CI: exit with code 3 when one of the given checks (`missing`,
  `duplicates`, `imbalance`, `anomalies`, or `all`) finds an issue. Errors still exit with
  code 1, invalid arguments with code 2.

### Fixed
- On Windows, the CLI crashed with `UnicodeEncodeError` (exit code 1) when its output was
  redirected to a file or a pipe, as in CI. Characters the output encoding cannot represent are
  now replaced.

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

[Unreleased]: https://github.com/mqtin/dataset-inspector/compare/v0.1.0...dev
[0.1.0]: https://github.com/mqtin/dataset-inspector/releases/tag/v0.1.0
[0.0.2]: https://pypi.org/project/dataset-inspector/0.0.2/
[0.0.1]: https://pypi.org/project/dataset-inspector/0.0.1/
