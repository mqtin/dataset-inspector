"""Dataset Inspector – lightweight dataset inspector (CSV, JSON, Parquet) for ML workflows.

Quick start::

    from dataset_inspector import inspect

    result = inspect("data.csv", target="label")
    result.print_report()
"""

__version__ = "0.4.0"

from dataset_inspector.analyzer import (
    AnalysisResult,
    AnomalyInfo,
    CategoricalStats,
    ColumnStats,
    ConstantInfo,
    DateInfo,
    ImbalanceInfo,
    MissingInfo,
)
from dataset_inspector.api import inspect

# The public API covered by semantic versioning. Submodules (analyzer, report, cli…)
# are implementation details and may change in any release.
__all__ = [
    "AnalysisResult",
    "AnomalyInfo",
    "CategoricalStats",
    "ColumnStats",
    "ConstantInfo",
    "DateInfo",
    "ImbalanceInfo",
    "MissingInfo",
    "__version__",
    "inspect",
]
