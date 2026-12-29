"""
The statements of an entry: host blocks, branches and the launches of its
regions, in the plan's order.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence, Set
from typing import NamedTuple, TypedDict

from compiler.analysis.effects import depends_on_outer
from compiler.emission.common.abi import list_abi_arguments, name_dimension
from compiler.emission.common.c_family import (
    indent,
    name_cpp_type,
    render_assignment,
    render_expression,
    render_query_expression,
)
from compiler.emission.common.loops import write_loop_snapshot, write_row_extent
from compiler.emission.common.names import (
    name_device_pointer,
    name_extent,
    name_handle,
    name_lower,
    name_stride,
    name_worker,
)
from compiler.emission.common.schedules import (
    read_region_schedule,
    write_checked_product,
)
from compiler.emission.cuda.entry_analysis import EntryAnalysis, EntryIdentity
from compiler.emission.cuda.graphs import (
    DIRECT_EFFECTS,
    EffectLine,
    EffectNames,
    generate_merged_launch,
    generate_queued_task,
    is_graph_group_eligible,
)
from compiler.emission.cuda.kernels import generate_launch
from compiler.ir import (
    ArrayAccess,
    ConditionalRegion,
    ExecutionPlan,
    Expr,
    FunctionIR,
    HostBlock,
    IntrinsicCall,
    Literal,
    ParallelRegion,
    Reference,
    ScalarType,
    Symbol,
    walk_expr,
)
from compiler.offload.analysis import Box, Footprint
from compiler.offload.config import OffloadConfig


class GraphLaunchGroup(TypedDict):
    """A launch that an entry queues: its key and the ids of its regions."""

    key: int
    regions: list[int]


class _AccessKind(NamedTuple):
    """One of the two things a task does to an array."""

    label: str

    # The runtime's flag for the whole array, by name and by value.
    whole: str
    bit: int


_READ = _AccessKind("read", "FORT_SCOPE_READ_ALL", 1)
_WRITE = _AccessKind("write", "FORT_SCOPE_WRITE_ALL", 2)

# The types of the scalars whose assignment on the host neither touches storage
# nor computes in floating point.
_SETUP_TYPES = frozenset({ScalarType.INTEGER, ScalarType.LOGICAL})

_INVALID_FOOTPRINT = 'return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "invalid physical entry footprint");'


def _make_declarations(*texts: str) -> list[EffectLine]:
    """Make effect lines that declare storage."""
    return [EffectLine(text, True) for text in texts]


def _make_computations(*texts: str) -> list[EffectLine]:
    """Make effect lines that compute, and declare nothing that must last."""
    return [EffectLine(text, False) for text in texts]


def _compute_whole_flags(reads: bool, writes: bool) -> int:
    """Compute the runtime's flags for an array read or written as a whole."""
    return (_READ.bit if reads else 0) | (_WRITE.bit if writes else 0)


def _collect_expression_reads(expressions: Iterable[Expr]) -> set[Symbol]:
    return {
        node.symbol
        for expression in expressions
        for node in walk_expr(expression)
        if isinstance(node, ArrayAccess)
    }


def _write_exact_section(
    base: str, axis: int, lower: Expr, upper: Expr, extent: str, valid: str
) -> list[str]:
    """
    Write the block that takes one dimension of an exact section.

    The task touches such a section entirely, so it must lie inside the array:
    the entry returns an error where it does not.
    """
    return [
        "{",
        f"    const auto lo = offload::index({render_query_expression(lower)}, {valid});",
        f"    const auto hi = offload::index({render_query_expression(upper)}, {valid});",
        f"    if (!{valid} || lo < 1 || hi < lo || static_cast<unsigned long long>(hi) > {extent})",
        "        " + _INVALID_FOOTPRINT,
        f"    {base}_lower[{axis}] = static_cast<std::size_t>(lo-1);",
        f"    {base}_upper[{axis}] = static_cast<std::size_t>(hi);",
        "}",
    ]


def _write_bounding_section(
    base: str,
    axis: int,
    lower: Expr,
    upper: Expr,
    extent: str,
    valid: str,
    fallback: str,
) -> list[str]:
    """
    Write the block that takes one dimension of a bounding section.

    Such a section bounds what the task may touch. It is cut to the array, and
    ``fallback`` is set where nothing of it is left or its arithmetic left the
    range.
    """
    return [
        "{",
        f"    const auto lo = offload::index({render_query_expression(lower)}, {valid});",
        f"    const auto hi = offload::index({render_query_expression(upper)}, {valid});",
        f"    const auto dim = {extent};",
        f"    if (!{valid} || dim == 0 || hi < 1 || static_cast<unsigned long long>(lo > 0 ? lo : 1) > dim || hi < lo) {{",
        f"        {fallback} = true;",
        "    } else {",
        "        const auto lo_c = lo < 1 ? 1LL : static_cast<long long>(lo);",
        "        const auto hi_c = static_cast<unsigned long long>(hi) > dim ? static_cast<long long>(dim) : static_cast<long long>(hi);",
        f"        {base}_lower[{axis}] = static_cast<std::size_t>(lo_c - 1);",
        f"        {base}_upper[{axis}] = static_cast<std::size_t>(hi_c);",
        "    }",
        "}",
    ]


def _write_sections(
    effect: str,
    kind: _AccessKind,
    footprint: Footprint,
    boxes: Sequence[Box],
    valid: str,
) -> list[EffectLine]:
    """
    Write the lines that hand an array's effect its sections.

    They declare the sections of the array that the task reads or writes.

    Sections of a footprint that is not exact are upper bounds: where one of
    them cannot be stated, the whole array stands for them.
    """
    symbol, label = footprint.symbol, kind.label
    fallback = f"{effect}_{label}_fallback"
    result = (
        []
        if footprint.exact
        else _make_declarations(f"bool {fallback} = false;")
    )
    for index, box in enumerate(boxes):
        base = f"{effect}_{label}_{index}"
        result += _make_declarations(
            f"std::size_t {base}_lower[{symbol.rank}]{{}}, {base}_upper[{symbol.rank}]{{}};"
        )
        for axis, (lower, upper) in enumerate(
            zip(box.lower, box.upper, strict=True)
        ):
            extent = name_dimension(symbol, axis + 1)
            result += _make_computations(
                *(
                    _write_exact_section(
                        base, axis, lower, upper, extent, valid
                    )
                    if footprint.exact
                    else _write_bounding_section(
                        base, axis, lower, upper, extent, valid, fallback
                    )
                )
            )
    items = ", ".join(
        f"{{{effect}_{label}_{index}_lower, {effect}_{label}_{index}_upper}}"
        for index in range(len(boxes))
    )
    result += _make_declarations(
        f"fort_scope_section {effect}_{label}s[] = {{{items}}};"
    )
    given = f"{effect}.{label}_count = {len(boxes)}; {effect}.{label}s = {effect}_{label}s;"
    if not footprint.exact:
        return [
            *result,
            *_make_computations(
                f"if ({fallback}) {{ {effect}.flags |= {kind.whole}; }} else {{ {given} }}"
            ),
        ]

    result += _make_computations(given)
    if kind is _WRITE:
        result += _make_computations(
            f"{effect}.overwrite_count = {len(boxes)}; {effect}.overwrites = {effect}_writes;"
        )
    return result


class EntryBody:
    """
    Writes the statements of one entry.

    It is the site of the entry's merged launches, and it records the key of
    every launch it queues for the entry's report.
    """

    def __init__(
        self,
        function: FunctionIR,
        config: OffloadConfig,
        identity: EntryIdentity,
        analysis: EntryAnalysis,
    ) -> None:
        self.function, self.config, self.identity, self.analysis = (
            function,
            config,
            identity,
            analysis,
        )
        self.arrays = analysis.arrays
        self.capacity = max(len(analysis.arrays), 1)
        self.launches: dict[int, GraphLaunchGroup] = {}
        self._worker_arguments = ", ".join(
            argument.name
            for argument in list_abi_arguments(function.parameters)
        )

        # The merged launches, by the id of their first region and by that of
        # their last.
        self._group_first = {
            group[0].id: group for group in analysis.merged_launches
        }
        self._group_last = {
            group[-1].id: group for group in analysis.merged_launches
        }

    def write_prefetch(self, symbols: Set[Symbol]) -> list[str]:
        """
        Write the block that brings the host's copies of the arrays up to date.

        Host code that reads their elements needs it. Nothing is written
        where none of ``symbols`` is an array of the entry.
        """
        ordered = [symbol for symbol in self.arrays if symbol in symbols]
        if not ordered:
            return []

        result = [
            "{",
            f"    fort_scoped::AccessBatch<{self.capacity}> fort_metadata(fort_context);",
            "    fort_scope_access fort_read{}; fort_read.flags = FORT_SCOPE_READ_ALL;",
        ]
        for symbol in ordered:
            result += [
                f"    FORT_SHARED_CHECK(fort_metadata.add({name_handle(symbol)}, fort_read));"
            ]
        return [
            *result,
            "    FORT_SHARED_CHECK(fort_metadata.begin(false));",
            "    FORT_SHARED_CHECK(fort_metadata.finish());",
            "}",
        ]

    def write_bounds(self, region: ParallelRegion) -> list[str]:
        """
        Write the lines that evaluate the bounds of the region's source loops.

        They evaluate them in the source's order, each only where every loop
        before it has an iteration, and count the region's points, as
        ``fort_internal_total``. For `do i = 1, n` around `do j = 1, 4/n`, where
        the region runs `j` in parallel and `i` as a sequential loop inside it:

        const int fort_internal_upper_outer0 = fort_v1_n;
        ...
        const int fort_internal_upper0 =
            (fort_internal_extent_outer0 > 0) ? ((4 / fort_v1_n)) : 0;
        """
        axes = {loop.iterator: axis for axis, loop in enumerate(region.loops)}
        result: list[str] = []
        evaluated: list[str] = []
        for position, loop in enumerate(region.list_loops_in_source_order()):
            axis = axes.get(loop.iterator)
            suffix = str(axis) if axis is not None else f"_outer{position}"
            active = " && ".join(f"{name_extent(s)} > 0" for s in evaluated)
            reads = self.write_prefetch(
                _collect_expression_reads(loop.list_header_expressions())
            )
            if reads:
                result += [f"if ({active or 'true'}) {{", *indent(reads), "}"]
            if axis is not None and depends_on_outer(region.loops, axis):
                result += write_row_extent(
                    region.loops[: axis + 1], suffix, active
                )
            else:
                result += write_loop_snapshot(loop, suffix, active or None)
            evaluated.append(suffix)
        factors = tuple(
            name_extent(a) for a in read_region_schedule(region).axis_order
        )
        return [*result, *write_checked_product("fort_internal_total", factors)]

    def write_descriptors(
        self, region: ParallelRegion, names: EffectNames = DIRECT_EFFECTS
    ) -> list[EffectLine]:
        """
        Write the lines that declare the region's effects on its arrays.

        The declarations are called what ``names`` says, and the effects are
        collected in an access batch.
        """
        unit = self.analysis.units[region.id]
        result = _make_declarations(
            f"fort_scoped::AccessBatch<{self.capacity}> {names.access}(fort_context);",
            f"bool {names.valid} = true;",
        )
        for footprint in unit.footprints:
            effect = names.effect + footprint.symbol.cpp_name
            result += _make_declarations(f"fort_scope_access {effect}{{}};")
            if self.analysis.protected_footprints[region.id]:
                # Evaluating a section's affine offset can itself read the
                # protected scalar.
                # Conservative native effects need no such evaluation; preserve
                # the payload and its original IF guard.
                flags = _compute_whole_flags(
                    bool(footprint.reads or footprint.full_read),
                    bool(footprint.writes or footprint.full_write),
                )
                result += _make_computations(f"{effect}.flags = {flags};")
            else:
                for kind, boxes, whole in (
                    (_READ, footprint.reads, footprint.full_read),
                    (_WRITE, footprint.writes, footprint.full_write),
                ):
                    if whole:
                        result += _make_computations(
                            f"{effect}.flags |= {kind.whole};"
                        )
                    elif boxes:
                        result += _write_sections(
                            effect, kind, footprint, boxes, names.valid
                        )
            result += _make_computations(
                f"FORT_SHARED_CHECK({names.access}.add({name_handle(footprint.symbol)}, {effect}));"
            )
        return result

    def write_host_block(self, step: HostBlock) -> list[str]:
        """
        Write the assignments of a host block.

        They run inside an access to the arrays they touch.
        """
        executable = [
            render_assignment(assignment) for assignment in step.assignments
        ]
        touched = set(step.read_symbols) | set(step.write_symbols)
        if self._is_local_setup(step, touched):
            return ["fort_entry_work_started=true;", *executable]

        result = [
            "{",
            f"    fort_scoped::AccessBatch<{self.capacity}> fort_host(fort_context);",
        ]
        for symbol in self.arrays:
            if symbol in touched:
                flags = _compute_whole_flags(
                    symbol in step.read_symbols, symbol in step.write_symbols
                )
                effect = f"fort_effect_{symbol.id}"
                result += [
                    f"    fort_scope_access {effect}{{}}; {effect}.flags = {flags};",
                    f"    FORT_SHARED_CHECK(fort_host.add({name_handle(symbol)}, {effect}));",
                ]
        return [
            *result,
            "    FORT_SHARED_CHECK(fort_host.begin(false));",
            "    fort_host.executing();",
            "    fort_entry_work_started=true;",
            *indent(executable),
            "    FORT_SHARED_CHECK(fort_host.finish());",
            "}",
        ]

    def _is_local_setup(self, step: HostBlock, touched: Set[Symbol]) -> bool:
        """
        Tell whether the block only sets up local integers and logicals.

        That is, it only gives local integers and logicals values made of such.

        Layout acquisition has already checked this array-bearing entry's
        context. Pure local integer/logical setup has no coherent storage
        access or floating-point effect to publish. In particular,
        loop-header snapshots must not open empty host transactions.
        """
        if not self.arrays or not touched.isdisjoint(self.arrays):
            return False

        for assignment in step.assignments:
            target = assignment.target
            if (
                not isinstance(target, Reference)
                or target.symbol.parameter
                or target.symbol.dtype not in _SETUP_TYPES
            ):
                return False
            if any(
                (
                    isinstance(node, Reference)
                    and node.symbol.dtype not in _SETUP_TYPES
                )
                or (
                    isinstance(node, (Literal, IntrinsicCall))
                    and node.dtype not in _SETUP_TYPES
                )
                for node in walk_expr(assignment.value)
            ):
                return False
        return True

    def write_queued_task(
        self, step: ParallelRegion, *, accepted: Sequence[str]
    ) -> list[str]:
        """
        Write the attempt to queue the region's launch.

        Nothing is written where the launch must not wait. ``accepted`` runs
        if the runtime took the launch.
        """
        if not is_graph_group_eligible(step, self.analysis.protected):
            return []

        key = self.identity.compute_graph_key("graph", (step,))
        self.launches[key] = {"key": key, "regions": [step.id]}
        return generate_queued_task(
            step,
            arrays=self.arrays,
            capacity=self.capacity,
            access=DIRECT_EFFECTS.access,
            group_key=key,
            accepted=accepted,
        )

    def write_merged_launch(
        self, group: Sequence[ParallelRegion], fallback: Sequence[str]
    ) -> list[str]:
        """
        Write the attempt to queue the group as one launch.

        It goes around ``fallback``, the members' own code.
        """
        key = self.identity.compute_graph_key("group", group)
        self.launches[key] = {
            "key": key,
            "regions": [region.id for region in group],
        }
        return generate_merged_launch(
            group,
            site=self,
            group_key=key,
            fallback=fallback,
            accepted=("fort_entry_work_started = true;",),
            prologue=(self.identity.trace_device(group[0]),),
        )

    def _write_cpu_call(self, step: ParallelRegion) -> list[str]:
        """
        Write the call of the region's host worker.

        It runs on a team of threads unless one is running already.
        """
        bounds = (
            "".join(
                f", {name_lower(a)}, {name_stride(a)}, {name_extent(a)}"
                for a in range(len(step.loops))
            )
            + ", fort_internal_total"
        )
        captures = "".join(
            f", {symbol.cpp_name}" for symbol in self.analysis.captures[step.id]
        )
        arguments = self._worker_arguments + captures + bounds
        return [
            "#ifdef _OPENMP",
            "if (omp_in_parallel()) {",
            f"    {name_worker(step)}({arguments}, 0, 1);",
            "} else {",
            f"    #pragma omp parallel num_threads({self.config.host_threads})",
            "    {",
            f"        {name_worker(step)}({arguments}, omp_get_thread_num(), omp_get_num_threads());",
            "    }",
            "}",
            "#else",
            f"{name_worker(step)}({arguments}, 0, 1);",
            "#endif",
        ]

    def _write_direct_run(self, step: ParallelRegion) -> list[str]:
        """
        Write the lines that run the region now.

        They take the access that the region's effects ask for, then run its
        kernel, or its host worker where the device or the access to it cannot
        be had.
        """
        body = [
            "int fort_status = fort_access.begin(fort_gpu);",
            "if (fort_gpu && (fort_status == FORT_SCOPE_RESOURCE || fort_status == FORT_SCOPE_BOUNDARY)) {",
            "    fort_gpu = false;",
            "    " + self.identity.trace_cpu(step),
            "    fort_status = fort_access.begin(false);",
            "}",
            "FORT_SHARED_CHECK(fort_status);",
            "fort_scoped::GPUCall fort_gpu_call(fort_context);",
            "if (fort_gpu) {",
            "    fort_status = fort_gpu_call.begin();",
            "    if (fort_status == FORT_SCOPE_RESOURCE) {",
            "        fort_access.cancel(); fort_gpu = false;",
            "        " + self.identity.trace_cpu(step),
            "        fort_status = fort_access.begin(false);",
            "    }",
            "    FORT_SHARED_CHECK(fort_status);",
            "}",
        ]
        for symbol in self.arrays:
            pointer = f"static_cast<{name_cpp_type(symbol)} *>(fort_access.device({name_handle(symbol)}))"
            body += [
                f"if (fort_gpu) {name_device_pointer(symbol)} = {pointer};"
            ]
        launch = generate_launch(
            step,
            stream="static_cast<cudaStream_t>(fort_gpu_call.stream)",
            error_check="if (const auto error = cudaGetLastError(); error != cudaSuccess) return fort_scope_execution_error(fort_context, cudaGetErrorString(error));",
            launch_record="FORT_SHARED_CHECK(fort_scope_note_launch(fort_context));",
        )
        return [
            *body,
            "fort_access.executing();",
            "fort_entry_work_started=true;",
            "if (fort_gpu) {",
            *indent(launch),
            "} else {",
            *indent(self._write_cpu_call(step)),
            "}",
            "FORT_SHARED_CHECK(fort_access.finish());",
        ]

    def write_region(self, step: ParallelRegion) -> list[str]:
        """
        Write the block that runs the region where it has a point.

        It queues the region's launch, or failing that runs the region now.
        """
        result = [
            "{",
            *indent(self.write_bounds(step)),
            "    if (fort_internal_total) {",
        ]

        # A CUDA launch captures scalar values before its kernel body.
        # References preserve CPU guards, but cannot make that capture lazy.
        # Keep only the affected worker native; subsequent safe workers can
        # still use the same coherent device allocations.
        protected = self.analysis.protected[step.id]
        body = [
            *(line.text for line in self.write_descriptors(step)),
            f"bool fort_gpu = {'false' if protected else 'fort_gpu_requested'};",
            self.identity.trace_worker(step),
        ]

        enqueue = self.write_queued_task(
            step,
            accepted=(
                "fort_task_queued = true;",
                "fort_entry_work_started = true;",
            ),
        )
        if enqueue:
            body += [
                "bool fort_task_queued = false;",
                *enqueue,
                "if (!fort_task_queued) {",
            ]
        body += self._write_direct_run(step)
        if enqueue:
            body += ["}"]
        return [*result, *indent(body, 2), "    }", "}"]

    def write_execution(self, plan: ExecutionPlan) -> list[str]:
        """Write the statements of the plan, in its order."""
        result: list[str] = []
        group_start = 0
        for step in plan.steps:
            if isinstance(step, ConditionalRegion):
                result += self.write_prefetch(
                    _collect_expression_reads((step.condition,))
                )
                result += [
                    f"if ({render_expression(step.condition)}) {{",
                    *indent(self.write_execution(step.then_plan)),
                    "} else {",
                    *indent(self.write_execution(step.else_plan)),
                    "}",
                ]
            elif isinstance(step, HostBlock):
                result += self.write_host_block(step)
            elif isinstance(step, ParallelRegion):
                if step.id in self._group_first:
                    group_start = len(result)
                result += self.write_region(step)
                if step.id in self._group_last:
                    # The members' own code, emitted just above, is the
                    # fallback.
                    result[group_start:] = self.write_merged_launch(
                        self._group_last[step.id], result[group_start:]
                    )
            else:
                raise TypeError(step)
        return result
