"""Explicit orchestration of validation, transforms, schedules, and emission."""

from __future__ import annotations

from compiler.addressing import plan_addressing
from compiler.driver.options import DEFAULT_OPTIONS, CompilerOptions
from compiler.ir import ExecutionPlan, FunctionIR
from compiler.scheduling import schedule_plan
from compiler.transforms import optimize_function


def prepare_function(
    function: FunctionIR, *, options: CompilerOptions = DEFAULT_OPTIONS
) -> tuple[FunctionIR, ExecutionPlan]:
    """
    Optimize the function and plan its regions, schedules and addressing.

    Returns the function as transformed and its plan.
    """
    function, plan = optimize_function(function, options=options)
    plan = schedule_plan(plan, options=options)
    return function, plan_addressing(plan, options=options)
