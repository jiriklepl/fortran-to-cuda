"""Checked execution plan shared by analysis and target emitters."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Literal

from .nodes import Assignment, Block, Expr, Loop, SourceLocation, Symbol


@dataclass(frozen=True)
class RegionReport:
    domain: str
    reads: str
    writes: str
    schedule: str
    raw: str
    war: str
    waw: str
    conservative: bool = False

    # Where the region's independence rests on the source's promise: the loop
    # whose OpenMP directive made it.
    promised_by: str | None = None


@dataclass(frozen=True)
class HostBlock:
    assignments: tuple[Assignment, ...]
    read_symbols: tuple[Symbol, ...] = ()
    write_symbols: tuple[Symbol, ...] = ()


# The threads of a block of every kernel.
CUDA_BLOCK_THREADS = 256


@dataclass(frozen=True)
class RegionSchedule:
    axis_order: tuple[int, ...]
    cuda_threads: int = CUDA_BLOCK_THREADS


@dataclass(frozen=True)
class IntegerRange:
    """Inclusive bounds for a source-width integer value."""

    lower: int
    upper: int


@dataclass(frozen=True)
class SubscriptDecision:
    expression: Expr
    mode: Literal["source", "wide"]
    interval: IntegerRange | None
    reason: str
    occurrences: int = 1


@dataclass(frozen=True)
class RegionAddressing:
    """Uniform region facts; equal subscript expressions share a decision."""

    decisions: tuple[SubscriptDecision, ...]
    iterator_ranges: tuple[tuple[Symbol, IntegerRange], ...]
    wide_iterators: tuple[Symbol, ...]


@dataclass(frozen=True)
class ParallelRegion:
    id: int
    loops: tuple[Loop, ...]
    assignments: tuple[Assignment, ...]
    private_symbols: tuple[Symbol, ...]
    captured_symbols: tuple[Symbol, ...]
    report: RegionReport
    body: Block
    read_symbols: tuple[Symbol, ...] = ()
    write_symbols: tuple[Symbol, ...] = ()

    # None until `schedule_plan` runs.
    # Emission requires a schedule.
    schedule: RegionSchedule | None = None

    addressing: RegionAddressing | None = None

    # Conditions on the values the region starts with under which its iterations
    # are independent.
    # They hold whenever the region runs: whoever starts it checks them first.
    assumptions: tuple[Expr, ...] = ()

    # The loops of the source's nest down to the last of the region's own, in
    # the source's order: its own, and some of its sequential loops.
    # For `do i` around `do j`, where the region runs `j` in parallel and `i` as
    # a sequential loop inside each of its iterations: `(i, j)`.
    # The source evaluates the bounds of each only where every loop before it
    # has an iteration.
    # Empty where they are the region's own loops, in their order.
    source_loops: tuple[Loop, ...] = ()

    def keeps_source_order(self) -> bool:
        """
        Tell whether the region runs the loops of its nest in the source's
        order, where ``source_loops`` is empty.
        """
        return not self.source_loops

    def list_loops_in_source_order(self) -> tuple[Loop, ...]:
        """List ``source_loops``, also where they are the region's own loops."""
        return self.source_loops or self.loops


@dataclass(frozen=True)
class ConditionalRegion:
    condition: Expr
    then_plan: ExecutionPlan
    else_plan: ExecutionPlan
    location: SourceLocation
    read_symbols: tuple[Symbol, ...] = ()
    write_symbols: tuple[Symbol, ...] = ()


@dataclass(frozen=True)
class ExecutionPlan:
    steps: tuple[HostBlock | ParallelRegion | ConditionalRegion, ...]
    reports: tuple[str, ...] = ()

    def map_regions(
        self,
        change: Callable[
            [ParallelRegion], tuple[ParallelRegion, Iterable[str]]
        ],
    ) -> ExecutionPlan:
        """
        Make the plan with each region as ``change`` makes it, those in its
        conditions too.

        ``change`` returns the new region and what it says of it, which goes to
        the reports of the plan that holds the region.
        """
        steps: list[HostBlock | ParallelRegion | ConditionalRegion] = []
        reports = list(self.reports)
        for step in self.steps:
            if isinstance(step, ConditionalRegion):
                step = replace(
                    step,
                    then_plan=step.then_plan.map_regions(change),
                    else_plan=step.else_plan.map_regions(change),
                )
            elif isinstance(step, ParallelRegion):
                step, notes = change(step)
                reports.extend(notes)
            steps.append(step)
        return replace(self, steps=tuple(steps), reports=tuple(reports))

    @property
    def regions(self) -> tuple[ParallelRegion, ...]:
        result: list[ParallelRegion] = []
        for step in self.steps:
            if isinstance(step, ParallelRegion):
                result.append(step)
            elif isinstance(step, ConditionalRegion):
                result.extend(step.then_plan.regions)
                result.extend(step.else_plan.regions)
        return tuple(result)
