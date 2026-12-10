# dataset-inspector

![Author](https://img.shields.io/badge/author-mqtin-orange)

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/dataset-inspector?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/dataset-inspector)

![Last commit](https://img.shields.io/github/last-commit/mqtin/dataset-inspector)
![Repo size](https://img.shields.io/github/repo-size/mqtin/dataset-inspector)

![PyPI](https://img.shields.io/pypi/v/dataset-inspector)
![Python versions](https://img.shields.io/pypi/pyversions/dataset-inspector)
![Wheel](https://img.shields.io/pypi/wheel/dataset-inspector)



A lightweight CLI tool to quickly analyze datasets (CSV, JSON, JSON Lines, Parquet) and detect
common issues before training ML models.

## Features

- **Input formats** – CSV, JSON, JSON Lines and Parquet, chosen from the file extension
- **Basic statistics** – mean, std, min, max, median, quartiles for every numeric column
- **Categorical statistics** – count, distinct values and the 5 most frequent values for every
  text, categorical and boolean column
- **Missing values** – per-column count and percentage
- **Duplicate rows** – exact duplicate detection, on every column or on the ones you choose
- **Identifier columns** – `id`, `user_id`, `userId`… are detected and excluded from duplicates, stats and anomalies
- **Class imbalance** – minority/majority ratio check for categorical columns
- **Date columns** – datetime columns and text columns holding dates (`2024-01-31`,
  `31/01/2024`, `01/31/2024`, `31.01.2024`…) are detected, with their earliest and latest date
- **Constant columns** – columns with a single value, or where one value makes up at least 99%
  of the non-missing values (quasi-constant): they carry little or no information for a model
- **Anomaly detection** – IQR or z-score based outlier flagging
- **Terminal report** – clean, colour-coded output
- **JSON export** – optional machine-readable report
- **CI-friendly exit codes** – `--fail-on` makes the command fail when chosen checks find issues

## Installation

```bash
pip install dataset-inspector
pip install 'dataset-inspector[parquet]'  # to read Parquet files (installs pyarrow)
```

## Quick start

```bash
# Analyse the included example dataset
python -m dataset_inspector --input examples/sample.csv

# Specify a target column for class-imbalance check
python -m dataset_inspector --input data.csv --target label

# Use z-score anomaly detection and export JSON
python -m dataset_inspector --input data.csv --anomaly-method zscore --json report.json

# Read a ';'-separated or latin-1 file (default: ',' and utf-8)
python -m dataset_inspector --input data.csv --sep ';' --encoding latin-1
python -m dataset_inspector --input data.tsv --sep '\t'

# JSON, JSON Lines and Parquet files (format chosen from the extension)
python -m dataset_inspector --input data.jsonl.gz
python -m dataset_inspector --input data.parquet
python -m dataset_inspector --input export.txt --format jsonl  # when the extension does not tell

# Exclude columns from the checks (identifier columns are excluded automatically)
python -m dataset_inspector --input data.csv --ignore-cols timestamp,source
python -m dataset_inspector --input data.csv --keep-id-cols  # disable the automatic exclusion

# Find duplicates on some columns only: rows with the same user and date, whatever the rest
# (columns given here are compared even when they look like identifiers)
python -m dataset_inspector --input data.csv --duplicate-cols user_id,date

# Read dates like 01/02/2024 month first (US) instead of day first
python -m dataset_inspector --input data.csv --date-order mdy

# Tune detection thresholds (defaults shown)
python -m dataset_inspector --input data.csv \
    --imbalance-threshold 0.4 \
    --max-categories 20 \
    --iqr-factor 1.5 \
    --z-threshold 3.0 \
    --quasi-constant-threshold 0.99

# Enable verbose / debug logging
python -m dataset_inspector --input data.csv -v
```

If the file comes out as a single column whose header contains `;`, a tab or `|`, a warning
on stderr suggests the right `--sep`. The report is coloured on a terminal only, never when
the [`NO_COLOR`](https://no-color.org) environment variable is set.

## Input formats

The format comes from the file extension; `--format` (or `format=` in Python) sets it when the
extension does not tell.

| Format | Extensions | Notes |
|---|---|---|
| `csv` | any other extension | `--sep` and `--encoding` apply; `.gz`, `.bz2`, `.zip`, `.xz`, `.zst` are decompressed |
| `json` | `.json` | An array of objects, one per row: `[{"age": 25, "label": "a"}, ...]` |
| `jsonl` | `.jsonl`, `.ndjson` | One object per line; blank lines are skipped |
| `parquet` | `.parquet`, `.pq` | Needs pyarrow: `pip install 'dataset-inspector[parquet]'`. Column types are kept |

JSON and JSON Lines files can be compressed (`data.jsonl.gz`, `.bz2`, `.xz`) and read with
`--encoding`. A key missing from an object is a missing value. Text is kept as text, as in a CSV
file: dates written as text are detected (see "Date columns") but not converted.

### Date columns

A column holds dates when its type is a datetime one (Parquet timestamps and dates, a
`datetime64` column of a DataFrame), or when every non-missing value is text writing a date in
one of these formats, the same for the whole column:

| Format | Example |
|---|---|
| `YYYY-MM-DD` (ISO 8601) | `2024-01-31`, `2024-01-31T08:15:00`, `2024-01-31 08:15:00.250+01:00` |
| `YYYY/MM/DD` | `2024/01/31`, `2024/1/31 08:15` |
| `DD/MM/YYYY`, `MM/DD/YYYY` | `31/01/2024`, `01/31/2024 08:15:00` |
| `DD-MM-YYYY`, `MM-DD-YYYY` | `31-01-2024`, `01-31-2024` |
| `DD.MM.YYYY` | `31.01.2024 08:15` |

A time may follow the date (`HH:MM`, `HH:MM:SS`, `HH:MM:SS.fraction`); only ISO 8601 dates may
end with a time zone (`Z`, `+01:00`), and times in a time zone are converted to UTC.

When every value of a column reads both day first and month first, giving other dates
(`01/02/2024`, `03/04/2024`: monthly data dated the 1st often does), the format cannot be told
from the data. The column is read in the order set by `--date-order` (`date_order=` in
Python): `dmy`, day first, by default, or `mdy`, month first. The report flags it as
**ambiguous**, and so does `DateInfo.ambiguous` (`ambiguous` in the JSON report). One value
that reads one way only (`25/04/2024`) is enough to tell the format, whatever `--date-order`.
Dotted dates (`DD.MM.YYYY`) are always read day first.

The report gives each date column's format and its earliest and latest date; date columns are
left out of automatic class-imbalance detection (a date is not a class), unless given as
`--target`. Ignored columns are not checked.

Nested values (lists and objects in JSON, list and struct columns in Parquet) are compared by
content to find duplicate rows, and their columns are left out of the class-imbalance check:
they cannot be `--target`.

Repeated column names are renamed as pandas renames a repeated CSV header: the first column
keeps its name, the next ones become `a.1`, `a.2`…, and a warning lists them. `--target` and
`--ignore-cols` then name the first one. Names are compared as text: in a DataFrame, columns
`1` and `"1"` are repeated too.

### Parquet and pyarrow

The `parquet` extra requires **pyarrow 12 or later**. Older releases read Parquet files
correctly, but pyarrow 10 and 11 have a bug in their shutdown: after a Parquet file is
*written* (`df.to_parquet(...)`), the Python process can crash with a segmentation fault as it
exits (exit code 139), once every few runs. dataset-inspector only reads Parquet files and was
not seen to crash, but a script or a test suite that also writes Parquet files, for example to
prepare the data it then passes to `inspect()`, can.
In a CI pipeline that relies on the exit code of `--fail-on`, that crash reads as a failure.
The bug is [apache/arrow#36069](https://github.com/apache/arrow/issues/36069), fixed in
pyarrow 12.0.0 (May 2023).

## Use in CI

By default the exit code does not depend on what the report finds. Pass `--fail-on` to make the
command fail when some checks find an issue, for example to block a pipeline on a bad dataset:

```bash
dataset-inspector --input data.csv --fail-on missing,duplicates
dataset-inspector --input data.csv --target label --fail-on all --json report.json
```

`--fail-on` takes a comma-separated list of `missing`, `duplicates`, `imbalance`, `anomalies`,
`constant`, or `all`. The report is still printed and the JSON file still written; the failed checks are
listed on stderr.

By default any missing value or duplicate row fails its check. Real datasets often have a few:
set how many are tolerated, as a percentage, with `--max-missing` (per column) and
`--max-duplicates` (of the rows):

```bash
# Fail when a column has more than 5% missing values, or more than 0.1% of rows are duplicates
dataset-inspector --input data.csv --fail-on missing,duplicates --max-missing 5% --max-duplicates 0.1%
```

The `%` sign is optional (`--max-missing 5` is the same). A threshold whose check is not in
`--fail-on` is an invalid argument (exit code 2).

| Exit code | Meaning |
|---|---|
| `0` | Success: no issue found by the checks given to `--fail-on` (or no `--fail-on`) |
| `1` | Error: the file could not be read, an option value is invalid (unknown column, threshold out of range), or the `--json` file could not be written |
| `2` | Invalid command-line arguments (including an unknown `--fail-on` check, or `--max-missing` / `--max-duplicates` without their check) |
| `3` | At least one check given to `--fail-on` found an issue |

`anomalies` flags statistical outliers, which most real datasets have: tune `--iqr-factor` or
`--z-threshold`, or leave it out of `--fail-on`, if it fails too often.

`constant` fails on a constant column, and on a quasi-constant one: a column whose most frequent
value makes up at least `--quasi-constant-threshold` of its non-missing values (default 0.99,
`1` for constant columns only). Missing values are not counted, and a column with fewer than
two non-missing values is skipped. The `--target` column is reported only when it is constant:
a rare class is class imbalance.

## Python API

Use it from a script or a notebook:

```python
from dataset_inspector import inspect

result = inspect("data.csv", target="label")  # or inspect(df) with a pandas DataFrame
result.print_report()  # same report as the CLI

result.categorical_stats  # [CategoricalStats(column='city', count=20, distinct=3, top_values={'Paris': 8, ...})]
result.missing  # [MissingInfo(column='age', count=1, percentage=5.0), ...]
result.duplicate_pairs  # [(first_row, duplicate_row), ...]
result.anomalies  # [AnomalyInfo(column='income', row_indices=[4, 9], method='iqr'), ...]
result.class_imbalance  # [ImbalanceInfo(column='label', value_counts={'a': 9, 'b': 1}, ...)]
result.ignored_columns  # {'id': 'id-like'}
result.date_columns  # [DateInfo(column='signup', format='DD/MM/YYYY', min='2021-03-01', max='2024-12-31', ambiguous=False)]
result.constant_columns  # [ConstantInfo(column='country', value='FR', count=998, percentage=99.8, distinct=2)]
result.to_dict()  # plain dict
result.to_json("report.json")  # strict JSON, also returned as a string

# Same checks as --fail-on: which of them found an issue ([] means clean)
result.failed_checks()  # ['missing', 'duplicates']
result.failed_checks(["imbalance", "anomalies"])  # ['anomalies']
result.failed_checks(max_missing=5, max_duplicates=0.1)  # same as --max-missing / --max-duplicates
```

`inspect()` takes the same options as the CLI, as keyword arguments: `target`, `anomaly_method`,
`ignore_cols`, `auto_ignore_ids`, `duplicate_cols`, `imbalance_threshold`, `max_categories`,
`iqr_factor`, `z_threshold`, `quasi_constant_threshold`, `date_order`, plus `format`, `sep` and `encoding` to
read a file (ignored for a DataFrame).
A CSV file that looks read with the wrong separator emits a `UserWarning`, and so do repeated
column names (see "Input formats").

Row numbers in the report and in the JSON export are **0-based data rows, header excluded**:
row `0` is the first line after the header (line 2 of a CSV file), the first element of a JSON
array, the first non-blank line of a JSON Lines file, the first row of a Parquet file.

## JSON report

The `--json` file (and `result.to_json()`) is described by a JSON Schema shipped with the
package, [`dataset_inspector/report.schema.json`](dataset_inspector/report.schema.json):

```python
import importlib.resources
import json

schema = json.loads(
    importlib.resources.files("dataset_inspector").joinpath("report.schema.json").read_text()
)
```

Its first key, `schema_version` (currently `2`), changes only when an existing key is changed
or removed. New keys can appear in a minor release, so ignore the keys you don't know. So can
new values of the fields that name a choice: an anomaly `method` other than `iqr` and `zscore`,
an `ignored_columns` reason other than `user` and `id-like`, a date `format` not listed in
"Date columns". The schema accepts any text there:
handle the values you don't know.
`NaN` and infinite values are written as `null`. `dtypes` values are pandas dtype names, which
depend on the installed pandas version.

## Stability

From 1.0, the project follows [Semantic Versioning](https://semver.org/). A breaking change
to any of the following requires a new major version:

- the command-line options, the `--fail-on` check names and the exit codes (a check added in
  a minor release is part of `--fail-on all`: list the checks to keep a pipeline unchanged);
- the JSON report keys and their types (see above: new keys and new values of `method`, of
  the `ignored_columns` reasons and of the date `format` can appear in a minor release);
- the Python names exported by `dataset_inspector` (`inspect`, `AnalysisResult`,
  `ColumnStats`, `CategoricalStats`, `MissingInfo`, `AnomalyInfo`, `ImbalanceInfo`,
  `ConstantInfo`, `DateInfo`, `__version__`): their parameters, fields and methods;
- the row-numbering convention (0-based, header excluded);
- the exception types raised by `inspect()` and the `AnalysisResult` methods, and the category
  of their warnings. A subclass of the type below can be raised:

  | Type | When |
  |---|---|
  | `ValueError` | an invalid option (unknown column, threshold out of range, unknown check or format), or a file whose content cannot be read: not valid CSV, JSON or Parquet, not one object per row, a damaged compressed file. Not valid in the given encoding: `UnicodeDecodeError`, a subclass |
  | `OSError` | a file that cannot be opened, or that `to_json(path)` cannot write (`FileNotFoundError` when it does not exist). Some damaged `.gz` and `.bz2` files raise it too |
  | `ImportError` | a Parquet file and pyarrow is not installed (a `.zst` file and zstandard is not installed) |
  | `UserWarning` (a warning) | a CSV file that looks read with the wrong separator, repeated column names |

  Any other exception is a bug: please [report it](https://github.com/mqtin/dataset-inspector/issues).

Not covered, and free to change in any release: the terminal report layout and wording,
messages on stderr and the text of exceptions and warnings, the default thresholds (changes are listed in the CHANGELOG), and the
submodules (`dataset_inspector.analyzer`, `.report`, `.cli`…).

## Project structure

```
dataset_inspector/
├── __init__.py      # public API exports and version
├── __main__.py      # python -m entry point
├── api.py           # inspect(): public Python entry point
├── cli.py           # argument parsing (argparse)
├── analyzer.py      # core analysis logic
├── report.py        # terminal + JSON report formatting
├── report.schema.json  # JSON Schema of the --json report
└── utils.py         # logging helpers
examples/
└── sample.csv       # small demo dataset
```

## Example with IRIS dataset

Output of `dataset-inspector --input iris.csv`:

```text
════════════════════════════════════════════════════════════
  Dataset Inspector – Analysis Report
════════════════════════════════════════════════════════════

Dataset Overview
────────────────────────────────────────────────────────────
  Rows   : 150  (row numbers below are 0-based, header excluded)
  Columns: 5
  Column types:
    • sepal.length: float64
    • sepal.width: float64
    • petal.length: float64
    • petal.width: float64
    • variety: str

Basic Statistics (numeric columns)
────────────────────────────────────────────────────────────
  sepal.length
    mean=5.8433  std=0.8281  min=4.3000  max=7.9000
    q25=5.1000  median=5.8000  q75=6.4000
  sepal.width
    mean=3.0573  std=0.4359  min=2.0000  max=4.4000
    q25=2.8000  median=3.0000  q75=3.3000
  petal.length
    mean=3.7580  std=1.7653  min=1.0000  max=6.9000
    q25=1.6000  median=4.3500  q75=5.1000
  petal.width
    mean=1.1993  std=0.7622  min=0.1000  max=2.5000
    q25=0.3000  median=1.3000  q75=1.8000

Categorical Statistics (text, categorical, boolean columns)
────────────────────────────────────────────────────────────
  variety
    count=150  distinct=3
    top: Setosa (50), Versicolor (50), Virginica (50)

Missing Values
────────────────────────────────────────────────────────────
  No missing values detected.

Constant Columns
────────────────────────────────────────────────────────────
  No constant or quasi-constant columns.

Duplicate Rows
────────────────────────────────────────────────────────────
  1 duplicate row(s) found:
    row 142 is a duplicate of row 101

Class Imbalance
────────────────────────────────────────────────────────────
  No class imbalance detected.

Anomalies
────────────────────────────────────────────────────────────
  sepal.width: 4 outlier(s) [iqr] – rows [15, 32, 33, 60]

════════════════════════════════════════════════════════════
```
