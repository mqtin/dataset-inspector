# dataset-inspector

![Author](https://img.shields.io/badge/author-mqtin-orange)

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/dataset-inspector?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/dataset-inspector)

![Last commit](https://img.shields.io/github/last-commit/mqtin/dataset-inspector)
![Repo size](https://img.shields.io/github/repo-size/mqtin/dataset-inspector)

![PyPI](https://img.shields.io/pypi/v/dataset-inspector)
![Python versions](https://img.shields.io/pypi/pyversions/dataset-inspector)
![Wheel](https://img.shields.io/pypi/wheel/dataset-inspector)



A lightweight CLI tool to quickly analyze CSV datasets and detect common issues before training ML models.

## Features

- **Basic statistics** – mean, std, min, max, median, quartiles for every numeric column
- **Missing values** – per-column count and percentage
- **Duplicate rows** – exact duplicate detection
- **Identifier columns** – `id`, `user_id`, `userId`… are detected and excluded from duplicates, stats and anomalies
- **Class imbalance** – minority/majority ratio check for categorical columns
- **Anomaly detection** – IQR or z-score based outlier flagging
- **Terminal report** – clean, colour-coded output
- **JSON export** – optional machine-readable report
- **CI-friendly exit codes** – `--fail-on` makes the command fail when chosen checks find issues

## Installation

```bash
pip install dataset-inspector
```

## Quick start

```bash
# Analyse the included example dataset
python -m dataset_inspector --input examples/sample.csv

# Specify a target column for class-imbalance check
python -m dataset_inspector --input data.csv --target label

# Use z-score anomaly detection and export JSON
python -m dataset_inspector --input data.csv --anomaly-method zscore --json report.json

# Exclude columns from the checks (identifier columns are excluded automatically)
python -m dataset_inspector --input data.csv --ignore-cols timestamp,source
python -m dataset_inspector --input data.csv --keep-id-cols  # disable the automatic exclusion

# Tune detection thresholds (defaults shown)
python -m dataset_inspector --input data.csv \
    --imbalance-threshold 0.4 \
    --max-categories 20 \
    --iqr-factor 1.5 \
    --z-threshold 3.0

# Enable verbose / debug logging
python -m dataset_inspector --input data.csv -v
```

## Use in CI

By default the exit code does not depend on what the report finds. Pass `--fail-on` to make the
command fail when some checks find an issue, for example to block a pipeline on a bad dataset:

```bash
dataset-inspector --input data.csv --fail-on missing,duplicates
dataset-inspector --input data.csv --target label --fail-on all --json report.json
```

`--fail-on` takes a comma-separated list of `missing`, `duplicates`, `imbalance`, `anomalies`,
or `all`. The report is still printed and the JSON file still written; the failed checks are
listed on stderr.

| Exit code | Meaning |
|---|---|
| `0` | Success: no issue found by the checks given to `--fail-on` (or no `--fail-on`) |
| `1` | Error: the file could not be read, or an option value is invalid (unknown column, threshold out of range) |
| `2` | Invalid command-line arguments (including an unknown `--fail-on` check) |
| `3` | At least one check given to `--fail-on` found an issue |

`anomalies` flags statistical outliers, which most real datasets have: tune `--iqr-factor` or
`--z-threshold`, or leave it out of `--fail-on`, if it fails too often.

## Python API

Use it from a script or a notebook:

```python
from dataset_inspector import inspect

result = inspect("data.csv", target="label")  # or inspect(df) with a pandas DataFrame
result.print_report()  # same report as the CLI

result.missing  # [MissingInfo(column='age', count=1, percentage=5.0), ...]
result.duplicate_pairs  # [(first_row, duplicate_row), ...]
result.anomalies  # [AnomalyInfo(column='income', row_indices=[4, 9], method='iqr'), ...]
result.ignored_columns  # {'id': 'id-like'}
result.to_dict()  # plain dict
result.to_json("report.json")  # strict JSON, also returned as a string
```

`inspect()` takes the same options as the CLI, as keyword arguments: `target`, `anomaly_method`,
`ignore_cols`, `auto_ignore_ids`, `imbalance_threshold`, `max_categories`, `iqr_factor`,
`z_threshold`.

Row numbers in the report and in the JSON export are **0-based data rows, header excluded**:
row `0` is the first line after the header (line 2 of a CSV file).

## Project structure

```
dataset_inspector/
├── __init__.py      # public API exports and version
├── __main__.py      # python -m entry point
├── api.py           # inspect(): public Python entry point
├── cli.py           # argument parsing (argparse)
├── analyzer.py      # core analysis logic
├── report.py        # terminal + JSON report formatting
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

Missing Values
────────────────────────────────────────────────────────────
  No missing values detected.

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
