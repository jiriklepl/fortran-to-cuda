"""
Execution plans: validated source and proof queries; an unproved region is an
error.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import replace
from itertools import count
from typing import NamedTuple

from compiler.driver.options import (
    DEFAULT_OPTIONS,
    CompilerOptions,
    IndependentLoop,
)
from compiler.ir import (
    Assignment,
    Block,
    ConditionalRegion,
    ExecutionPlan,
    FunctionIR,
    HostBlock,
    If,
    Loop,
    ParallelRegion,
    Reference,
    ScalarType,
    Statement,
    Symbol,
    block_writes,
    list_referenced_symbols,
)

from .dependence import (
    NO_PROMISES,
    Affine,
    convert_to_affine,
    distribute_loop,
    name_value,
    prove_region,
)
from .effects import collect_array_effects, collect_upward_reads, walk_loops
from .proof import ParallelizationError
from .semantics import validate_block, validate_function


class ProofCache:
    """
    The proofs of the nests of one procedure, kept while its statements are
    rearranged.

    Planning the procedure again after two of its nests are joined asks most
    of the questions it asked before: of the same nest, under the same number,
    with the same values known before it and the same scalars read after it.
    """

    def __init__(self) -> None:
        # Each key names its nest by identity, so its value holds the nest: no
        # other can take its identity.
        self._proofs: dict[
            tuple[object, ...],
            tuple[Loop, ParallelRegion | ParallelizationError],
        ] = {}

    def prove(
        self,
        region_id: int,
        loop: Loop,
        environment: Mapping[Symbol, Affine],
        defined: AbstractSet[Symbol],
        later: Block,
        *,
        injective: AbstractSet[str] = frozenset(),
        checked_reads: AbstractSet[str] = frozenset(),
        promises: Mapping[int, IndependentLoop] = NO_PROMISES,
    ) -> ParallelRegion:
        """
        Prove the nest as ``prove_region`` does, from an earlier answer if any.

        Returns the region that ``prove_region`` returns, or raises the
        ParallelizationError that it raises. The answer is the one given
        earlier to the same question where there is one.
        """
        # Of the statements after the nest only the scalars of the nest that
        # they read matter.
        live = collect_upward_reads(later) & block_writes(Block((loop,)))

        key = (
            region_id,
            id(loop),
            frozenset(environment.items()),
            frozenset(defined),
            live,
            frozenset(injective),
            frozenset(checked_reads),
            frozenset(promises.values()),
        )
        known = self._proofs.get(key)
        answer: ParallelRegion | ParallelizationError
        if known is not None:
            _nest, answer = known
        else:
            try:
                answer = prove_region(
                    region_id,
                    loop,
                    environment,
                    defined,
                    later,
                    injective=injective,
                    checked_reads=checked_reads,
                    promises=promises,
                )
            except ParallelizationError as error:
                answer = error

            # A region that runs an inner loop of the nest outside starts at a
            # loop made for it, and what joins nests tells regions apart by the
            # loops they start at: such a region is made anew for every plan.
            if (
                isinstance(answer, ParallelizationError)
                or answer.loops[0] is loop
            ):
                self._proofs[key] = (loop, answer)

        if isinstance(answer, ParallelizationError):
            raise answer.with_traceback(None)
        return answer


class _Reach(NamedTuple):
    """
    What an entry knows at its start of the way to a block of its statements.

    The entry tests the conditions of its regions at its start, each only where
    the IF statements on the way to its region let the source reach it.
    """

    # The symbols that the statements before the block change.
    changed: frozenset[Symbol]

    # Why the entry cannot evaluate the condition of an IF on the way at its
    # start, such as "the IF at f.f90:9 reads 'k', which may change before it".
    # None where it can evaluate that of each.
    untestable: str | None = None


def build_execution_plan(
    function: FunctionIR,
    *,
    options: CompilerOptions = DEFAULT_OPTIONS,
    proofs: ProofCache | None = None,
) -> ExecutionPlan:
    """
    Build the plan of the function.

    The plan holds the function's host statements, and its loop nests as
    regions proved independent. ``proofs`` keeps the proofs for the next plan
    of a function that shares nests with this one.
    """
    return _plan(function, options, proofs, distribute=False)[1]


def plan_function(
    function: FunctionIR,
    *,
    options: CompilerOptions = DEFAULT_OPTIONS,
    proofs: ProofCache | None = None,
) -> tuple[FunctionIR, ExecutionPlan]:
    """
    Plan the function, splitting each loop nest that is no region as it stands.

    Returns the function and its plan. A loop is split as ``distribute_loop``
    allows, and only where every loop it becomes is a region: the function
    then has those loops in its place, so that each step of the plan stands
    for a statement of the function.
    """
    return _plan(function, options, proofs, distribute=True)


def _plan(
    function: FunctionIR,
    options: CompilerOptions,
    proofs: ProofCache | None,
    *,
    distribute: bool,
) -> tuple[FunctionIR, ExecutionPlan]:
    """
    Validate the function and build its plan.

    With ``distribute``, a loop nest that is no region is split as
    ``plan_function`` describes, and the function returned has the loops it
    became.
    """
    validate_function(function)

    proofs = proofs or ProofCache()
    injective = frozenset(name.lower() for name in options.injective_arrays)
    checked_reads = frozenset(name.lower() for name in options.checked_reads)
    promises = {loop.first: loop for loop in options.independent_loops}
    environment = {
        symbol: Affine.make_variable(name_value(symbol))
        for symbol in function.parameters
        if not symbol.rank and symbol.dtype is ScalarType.INTEGER
    }
    defined = {symbol for symbol in function.parameters if not symbol.rank}
    next_region, next_snapshot = count(), count()
    reports: list[str] = []

    def make_snapshot(symbol: Symbol) -> Affine:
        """
        Make a new affine variable for a value of the symbol.

        It stands for a value that host code gives the symbol and that is not
        affine in the other variables.
        """
        return Affine.make_variable(f"h{next(next_snapshot)}_{symbol.id}")

    def build(
        block: Block,
        environment: Mapping[Symbol, Affine],
        defined: AbstractSet[Symbol],
        continuation: Block,
        reach: _Reach,
    ) -> tuple[ExecutionPlan, Block]:
        """
        Build the plan of the block.

        Returns the plan, and the block with the loops split that are split;
        the block itself where none is. ``continuation`` holds the statements
        that run after the block.

        A region that is independent only under a condition is refused where
        ``reach`` says that the entry cannot evaluate an IF around it at its
        start.
        """
        environment, defined = dict(environment), set(defined)
        changed = set(reach.changed)
        steps, host = (
            list[HostBlock | ParallelRegion | ConditionalRegion](),
            list[Assignment](),
        )
        statements: list[Statement] = []

        def flush_host() -> None:
            if host:
                reads, writes = collect_array_effects(Block(tuple(host)))
                steps.append(HostBlock(tuple(host), reads, writes))
                host.clear()

        for index, statement in enumerate(block.statements):
            if isinstance(statement, Assignment):
                if isinstance(statement.target, Reference):
                    symbol = statement.target.symbol
                    if symbol.dtype is ScalarType.INTEGER:
                        value = convert_to_affine(
                            statement.value, environment, {}
                        )
                        environment[symbol] = (
                            value
                            if value is not None
                            else make_snapshot(symbol)
                        )
                    defined.add(symbol)
                changed.add(statement.target.symbol)
                host.append(statement)
                statements.append(statement)
                continue

            flush_host()
            later = Block(
                (*block.statements[index + 1 :], *continuation.statements)
            )
            if isinstance(statement, If):
                inner = _Reach(
                    frozenset(changed),
                    reach.untestable
                    or _explain_untestable_condition(statement, changed),
                )
                then_plan, then_body = build(
                    statement.then_body, environment, defined, later, inner
                )
                else_plan, else_body = build(
                    statement.else_body, environment, defined, later, inner
                )
                reads, writes = collect_array_effects(Block((statement,)))
                steps.append(
                    ConditionalRegion(
                        statement.condition,
                        then_plan,
                        else_plan,
                        statement.location,
                        reads,
                        writes,
                    )
                )
                statements.append(
                    statement
                    if then_body is statement.then_body
                    and else_body is statement.else_body
                    else replace(
                        statement, then_body=then_body, else_body=else_body
                    )
                )
                defined = validate_block(Block((statement,)), defined)
                written = block_writes(statement.then_body) | block_writes(
                    statement.else_body
                )
            else:
                region_id = next(next_region)
                try:
                    region = proofs.prove(
                        region_id,
                        statement,
                        environment,
                        defined,
                        later,
                        injective=injective,
                        checked_reads=checked_reads,
                        promises=promises,
                    )
                    if region.assumptions and reach.untestable is not None:
                        raise ParallelizationError(
                            "Cannot parallelize: the nest is independent only "
                            "under a condition, which the entry would test at "
                            "its start, where it cannot evaluate the IF "
                            f"statements around the nest: {reach.untestable}",
                            statement.location,
                        )
                except ParallelizationError:
                    split = (
                        _split(
                            statement,
                            environment,
                            defined,
                            later,
                            _Reach(frozenset(changed), reach.untestable),
                        )
                        if distribute
                        else None
                    )
                    if split is None:
                        raise

                    plan, loops = split
                    steps.extend(plan.steps)
                    statements.extend(loops.statements)
                else:
                    steps.append(region)
                    statements.append(statement)
                    if not region.keeps_source_order():
                        reports.append(_describe_interchange(region))
                defined = validate_block(Block((statement,)), defined)
                written = block_writes(Block((statement,)))

            changed |= written
            for symbol in written:
                environment.pop(symbol, None)
                if (
                    symbol in defined
                    and symbol.dtype is ScalarType.INTEGER
                    and not symbol.rank
                ):
                    environment[symbol] = make_snapshot(symbol)

        flush_host()
        rewritten = (
            block
            if len(statements) == len(block.statements)
            and all(
                new is old
                for new, old in zip(statements, block.statements, strict=True)
            )
            else Block(tuple(statements))
        )
        return ExecutionPlan(tuple(steps)), rewritten

    def _split(
        loop: Loop,
        environment: Mapping[Symbol, Affine],
        defined: AbstractSet[Symbol],
        later: Block,
        reach: _Reach,
    ) -> tuple[ExecutionPlan, Block] | None:
        """
        Split the loop into loops that are regions.

        Returns their plan and the loops. Returns None where ``distribute_loop``
        allows no split or one of the loops is no region. ``reach`` is that of
        the loop, as ``build`` takes it.
        """
        loops = distribute_loop(
            loop,
            environment,
            defined,
            later,
            injective=injective,
            checked_reads=checked_reads,
        )
        if loops is None:
            return None

        # The distribution goes in the reports before what its loops report.
        place = len(reports)

        try:
            plan, block = build(
                Block(loops), environment, defined, later, reach
            )
        except ParallelizationError:
            return None

        count = len(block.statements)
        reports.insert(
            place,
            f"distribution at {loop.location}: applied; {count} loop{'s' if count != 1 else ''}",
        )
        return plan, block

    plan, body = build(
        function.body, environment, defined, Block(()), _Reach(frozenset())
    )
    rewritten = (
        function if body is function.body else replace(function, body=body)
    )
    return rewritten, replace(plan, reports=tuple(dict.fromkeys(reports)))


def _explain_untestable_condition(
    branch: If, changed: AbstractSet[Symbol]
) -> str | None:
    """
    Say why an entry cannot evaluate the condition of the IF at its start.

    It can where the condition reads only scalar Dummy arguments that no
    statement before the IF changes: their values at the start are those that
    the IF reads. ``changed`` are the symbols that the statements before the IF
    change. Returns None where the entry can.

    For `if (k > 0)` after `k = n - 1` at f.f90:9: "the IF at f.f90:9 reads
    'k', which may change before it".
    """
    for symbol in sorted(
        list_referenced_symbols(branch.condition), key=lambda s: s.id
    ):
        if symbol.rank:
            return (
                f"the IF at {branch.location} reads the array '{symbol.name}'"
            )
        if not symbol.parameter or symbol in changed:
            return f"the IF at {branch.location} reads '{symbol.name}', which may change before it"
    return None


def _describe_interchange(region: ParallelRegion) -> str:
    """
    Describe a region that runs loops of its nest outside loops that stand
    before them in the source.

    For this nest of `f.f90`, where the region runs `i` in parallel and `j`
    inside each of its iterations:

    7   do j = 2, m
    8     do i = 1, n
    9       a(i, j) = a(i, j - 1) + 1

    interchange at f.f90:9: applied; i outside j
    """
    mapped = {loop.iterator for loop in region.loops}
    inside = ", ".join(
        loop.iterator.name
        for loop in region.source_loops
        if loop.iterator not in mapped
    )
    outside = ", ".join(loop.iterator.name for loop in region.loops)

    # The loops that a distribution makes of one nest all stand at the nest's
    # line.
    # The region's first assignment tells them apart.
    return (
        f"interchange at {region.assignments[0].location}: applied; "
        f"{outside} outside {inside}"
    )


def format_plan(plan: ExecutionPlan) -> str:
    lines = list(plan.reports)
    for step in plan.steps:
        if isinstance(step, HostBlock):
            lines.append(
                f"host block: {len(step.assignments)} ordered assignment(s)"
            )
            lines.append(
                f"  array reads: {', '.join(s.name for s in step.read_symbols) or '(none)'}"
            )
            lines.append(
                f"  array writes: {', '.join(s.name for s in step.write_symbols) or '(none)'}"
            )
        elif isinstance(step, ConditionalRegion):
            lines.append(f"host conditional at {step.location}")
            lines.extend(
                "  then: " + line
                for line in format_plan(step.then_plan).splitlines()
            )
            lines.extend(
                "  else: " + line
                for line in format_plan(step.else_plan).splitlines()
            )
        elif isinstance(step, ParallelRegion):
            lines.append(
                f"region {step.id}: {len(step.loops)} mapped dimensions, parallel legality PROVEN"
            )
            lines.append(
                f"  retained sequential loops: {len(tuple(walk_loops(step.body)))}"
            )
            lines.append(
                f"  dependence model: {'conservative' if step.report.conservative else 'exact'}"
            )
            if step.report.promised_by is not None:
                lines.append(
                    "  independence: promised by the OpenMP directive of the loop at "
                    + step.report.promised_by
                )
            lines.append(
                f"  private: {', '.join(s.cpp_name for s in step.private_symbols) or '(none)'}"
            )
            for name in ("domain", "schedule", "raw", "war", "waw"):
                lines.append(
                    f"  {name.upper() if name in {'raw', 'war', 'waw'} else name}: {getattr(step.report, name)}"
                )
    return "\n".join(lines)
