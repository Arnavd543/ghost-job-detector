"""Training utilities, leakage-free splits, and model distillation helpers."""

from training.splits import (
    SplitReport,
    assert_split_invariants,
    company_time_split,
    company_time_split_with_report,
)

__all__ = [
    "SplitReport",
    "assert_split_invariants",
    "company_time_split",
    "company_time_split_with_report",
]
