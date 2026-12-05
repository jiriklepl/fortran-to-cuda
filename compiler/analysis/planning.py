"""Execution plans: validated source and proof queries; an unproved region is an error."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from itertools import count

from compiler.driver.options import DEFAULT_OPTIONS, CompilerOptions
from compiler.ir import (
    Assignment,
    Block,
    CompilationError,
    ConditionalRegion,
    ExecutionPlan,
    FunctionIR,
    HostBlock,
    If,
    Loop,
    ParallelRegion,
    Reference,
    ScalarType,
    Symbol,
    block_writes,
)

from .dependence import Affine, affine_expression, prove_region, value_name
from .effects import all_loops, array_effects, upward_reads
from .proof import ParallelizationError, ParallelProof
from .semantics import validate_block, validate_function


class ProofCache:
    """The proofs of the nests of one procedure, kept while its statements are rearranged.

    Planning the procedure again after two of its nests are joined asks most
    of the questions it asked before: of the same nest, under the same number,
    with the same values known before it and the same scalars read after it.
    """

    def __init__(self) -> None:
        # Each key names its nest by identity, so the entry holds the nest: no other can take its identity.
        self._proofs: dict[tuple[object, ...], tuple[Loop, ParallelProof]] = {}

    def prove(
        self,
        region_id: int,
        loop: Loop,
        environment: Mapping[Symbol, Affine],
        defined: AbstractSet[Symbol],
        later: Block,
        *,
        injective: AbstractSet[str] = frozenset(),
    ) -> ParallelProof:
        """What ``prove_region`` answers, from an earlier answer to the same question where there is one."""
        # Of the statements after the nest only the scalars of the nest that they read matter.
        live = upward_reads(later) & block_writes(Block((loop,)))
        key = (region_id, id(loop), frozenset(environment.items()), frozenset(defined), live, frozenset(injective))
        known = self._proofs.get(key)
        if known is not None:
            return known[1]
        proof = prove_region(region_id, loop, environment, defined, later, injective=injective)
        # A region that runs an inner loop of the nest outside starts at a loop made for it, and what joins
        # nests tells regions apart by the loops they start at: such a region is made anew for every plan.
        if proof.region is None or proof.region.loops[0] is loop:
            self._proofs[key] = (loop, proof)
        return proof


def build_execution_plan(
    function: FunctionIR, *, options: CompilerOptions = DEFAULT_OPTIONS, proofs: ProofCache | None = None
) -> ExecutionPlan:
    """The plan of the function: its host statements, and its loop nests as regions proved independent.

    ``proofs`` keeps the proofs for the next plan of a function that shares
    nests with this one.
    """
    validate_function(function)
    proofs = proofs or ProofCache()
    injective = frozenset(name.lower() for name in options.injective_arrays)
    environment = {
        symbol: Affine.variable(value_name(symbol))
        for symbol in function.parameters
        if not symbol.rank and symbol.dtype is ScalarType.INTEGER
    }
    defined = {symbol for symbol in function.parameters if not symbol.rank}
    next_region, next_snapshot = count(), count()

    def snapshot(symbol: Symbol) -> Affine:
        """A parameter for the value that host code gives the symbol and that is not affine in the others."""
        return Affine.variable(f"h{next(next_snapshot)}_{symbol.id}")

    def build(
        block: Block, environment: Mapping[Symbol, Affine], defined: AbstractSet[Symbol], continuation: Block
    ) -> ExecutionPlan:
        environment, defined = dict(environment), set(defined)
        steps, host = list[HostBlock | ParallelRegion | ConditionalRegion](), list[Assignment]()

        def flush_host() -> None:
            if host:
                reads, writes = array_effects(Block(tuple(host)))
                steps.append(HostBlock(tuple(host), reads, writes))
                host.clear()

        for index, statement in enumerate(block.statements):
            if isinstance(statement, Assignment):
                if isinstance(statement.target, Reference):
                    symbol = statement.target.symbol
                    if symbol.dtype is ScalarType.INTEGER:
                        try:
                            environment[symbol] = affine_expression(
                                statement.value, environment, {}, statement.location
                            )
                        except CompilationError:
                            environment[symbol] = snapshot(symbol)
                    defined.add(symbol)
                host.append(statement)
                continue
            flush_host()
            later = Block((*block.statements[index + 1 :], *continuation.statements))
            if isinstance(statement, If):
                then_plan = build(statement.then_body, environment, defined, later)
                else_plan = build(statement.else_body, environment, defined, later)
                reads, writes = array_effects(Block((statement,)))
                steps.append(
                    ConditionalRegion(statement.condition, then_plan, else_plan, statement.location, reads, writes)
                )
                defined = validate_block(Block((statement,)), defined)
                written = block_writes(statement.then_body) | block_writes(statement.else_body)
            else:
                region_id = next(next_region)
                proof = proofs.prove(region_id, statement, environment, defined, later, injective=injective)
                if proof.region is None:
                    failure = proof.failure
                    raise ParallelizationError(
                        failure.reason, failure.location, witness=failure.witness, conservative=failure.conservative
                    )
                steps.append(proof.region)
                defined = validate_block(Block((statement,)), defined)
                written = block_writes(Block((statement,)))
            for symbol in written:
                environment.pop(symbol, None)
                if symbol in defined and symbol.dtype is ScalarType.INTEGER and not symbol.rank:
                    environment[symbol] = snapshot(symbol)
        flush_host()
        return ExecutionPlan(tuple(steps))

    return build(function.body, environment, defined, Block(()))


def format_plan(plan: ExecutionPlan) -> str:
    lines = list(plan.reports)
    for step in plan.steps:
        if isinstance(step, HostBlock):
            lines.append(f"host block: {len(step.assignments)} ordered assignment(s)")
            lines.append(f"  array reads: {', '.join(s.name for s in step.read_symbols) or '(none)'}")
            lines.append(f"  array writes: {', '.join(s.name for s in step.write_symbols) or '(none)'}")
        elif isinstance(step, ConditionalRegion):
            lines.append(f"host conditional at {step.location}")
            lines.extend("  then: " + line for line in format_plan(step.then_plan).splitlines())
            lines.extend("  else: " + line for line in format_plan(step.else_plan).splitlines())
        elif isinstance(step, ParallelRegion):
            lines.append(f"region {step.id}: {len(step.loops)} mapped dimensions, parallel legality PROVEN")
            lines.append(f"  retained sequential loops: {len(tuple(all_loops(step.body)))}")
            lines.append(f"  dependence model: {'conservative' if step.report.conservative else 'exact'}")
            lines.append(f"  private: {', '.join(s.cpp_name for s in step.private_symbols) or '(none)'}")
            for name in ("domain", "schedule", "raw", "war", "waw"):
                lines.append(
                    f"  {name.upper() if name in {'raw', 'war', 'waw'} else name}: {getattr(step.report, name)}"
                )
    return "\n".join(lines)
