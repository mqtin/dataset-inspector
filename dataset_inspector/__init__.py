"""Dataset Inspector – lightweight CSV dataset inspector for ML workflows.

Quick start::

    from dataset_inspector import inspect

    result = inspect("data.csv", target="label")
    result.print_report()
"""

__version__ = "0.1.0"

from dataset_inspector.analyzer import (
    AnalysisResult,
    AnomalyInfo,
    ColumnStats,
    MissingInfo,
    analyze,
    detect_id_columns,
    load_csv,
)
from dataset_inspector.api import inspect
from dataset_inspector.report import export_json, print_report, to_json

__all__ = [
    "AnalysisResult",
    "AnomalyInfo",
    "ColumnStats",
    "MissingInfo",
    "__version__",
    "analyze",
    "detect_id_columns",
    "export_json",
    "inspect",
    "load_csv",
    "print_report",
    "to_json",
]
