"""Scalar lifetime and dependence analysis for checked execution plans."""

from .dependence import (
    Affine,
    convert_to_affine,
    find_ordered_conflicts,
    prove_region,
)
from .planning import build_execution_plan, format_plan, plan_function
from .proof import ParallelizationError

__all__ = [
    "Affine",
    "ParallelizationError",
    "build_execution_plan",
    "convert_to_affine",
    "find_ordered_conflicts",
    "format_plan",
    "plan_function",
    "prove_region",
]
