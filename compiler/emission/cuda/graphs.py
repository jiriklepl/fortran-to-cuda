"""
Queue checked device tasks with the runtime, one kernel for a region or one for
a group of regions.

Effects remain per task: the runtime derives external reads in execution order,
so an internal producer can define storage consumed by a later kernel. No
combined INTENT-based overwrite promise is manufactured by emission.

An attempt to queue declares stable storage for the arguments and the effects
of its launches. A rejected attempt falls through to the code that follows it;
errors after the launches are queued are terminal runtime errors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from typing import NamedTuple, Protocol

from compiler.emission.common.c_family import indent, name_cpp_type
from compiler.emission.common.names import name_device_pointer, name_handle
from compiler.emission.common.schedules import read_region_schedule
from compiler.emission.cuda.kernels import (
    KernelArgument,
    list_kernel_arguments,
    name_group_kernel,
    name_kernel,
    render_grid_blocks,
    render_needed_blocks,
)
from compiler.ir import ArrayAccess, ParallelRegion, Symbol, walk_expr


class EffectNames(NamedTuple):
    """What the declarations of a task's effects are called."""

    # The access batch that collects the effects.
    access: str

    # What comes before an array's name in the name of its effect.
    effect: str

    # The flag that says the arithmetic of every section stayed in range.
    valid: str


class EffectLine(NamedTuple):
    """One line of the code that declares a task's effects."""

    text: str

    # Whether the line declares storage that must outlive the block which
    # computes the effects.
    declaration: bool


# The names of the effects of a region that is launched where its effects are
# computed.
DIRECT_EFFECTS = EffectNames("fort_access", "fort_effect_", "fort_valid")


class LaunchSite(Protocol):
    """The entry into which a launch is written."""

    arrays: tuple[Symbol, ...]

    # The most arrays a task binds.
    capacity: int

    def write_bounds(self, region: ParallelRegion) -> list[str]:
        """
        Write the lines that evaluate the bounds of the region's loops.

        They also count its points, as ``fort_internal_total``.
        """
        ...

    def write_descriptors(
        self, region: ParallelRegion, names: EffectNames
    ) -> list[EffectLine]:
        """
        Write the lines that declare the region's effects on its arrays.

        The declarations are called what ``names`` says.
        """
        ...


def is_graph_group_eligible(
    region: ParallelRegion, protected: Mapping[int, Set[Symbol]]
) -> bool:
    """
    Tell whether the region's launch may be queued.

    Host-dependent launch geometry stays at its original execution point: that
    of a region whose source loops read an array in their bounds.
    ``protected`` holds, by region id, the scalar inputs that a launch must
    not read early.
    """
    if protected[region.id]:
        return False
    return not any(
        isinstance(node, ArrayAccess)
        for loop in region.list_loops_in_source_order()
        for expression in loop.list_header_expressions()
        for node in walk_expr(expression)
    )


def _write_task_storage(
    prefix: str,
    capacity: int,
    arguments: Sequence[KernelArgument],
    *,
    sizes: bool,
) -> list[str]:
    """
    Write the declarations of what one task hands the runtime.

    They are its bindings, and its arguments with pointers to them. With
    ``sizes`` the sizes of the arguments are declared too. Every name starts
    with ``prefix``.
    """
    values = [
        f"{prefix}_values.value_{index}" for index in range(len(arguments))
    ]
    lines = [
        f"fort_scope_plan_binding {prefix}_bindings[{capacity}]{{}};",
        f"std::size_t {prefix}_binding_count = 0;",
        f"bool {prefix}_active = false;",
        f"struct {prefix}_arguments {{",
        *(
            f"    {argument.ctype} value_{index}{{}};"
            for index, argument in enumerate(arguments)
        ),
        f"}} {prefix}_values;",
        f"void *{prefix}_parameters[] = {{"
        + ", ".join("&" + value for value in values)
        + "};",
    ]
    if sizes:
        lines.append(
            f"const std::size_t {prefix}_argument_sizes[] = {{"
            + ", ".join(f"sizeof({value})" for value in values)
            + "};"
        )
    return lines


class _Arguments:
    """
    The assignments that give the arguments of the tasks of one attempt their
    values.

    The pointer to an array on the device is known only once the runtime has
    reserved the array, which the attempt asks for after every task is
    prepared; the other values are assigned where the task is prepared.
    """

    def __init__(self, arrays: Sequence[Symbol]) -> None:
        # Per array of the entry, the flags of the tasks that pass its device
        # pointer.
        self.active: dict[Symbol, list[str]] = {symbol: [] for symbol in arrays}

        # The assignments of the device pointers.
        self.updates: list[str] = []

    def write_assignments(
        self, prefix: str, arguments: Sequence[KernelArgument]
    ) -> list[str]:
        """
        Write the assignments of the task's arguments that are known already.

        The device pointers that the task passes are noted, and
        ``write_reservation`` assigns them.
        """
        immediate: list[str] = []
        for index, argument in enumerate(arguments):
            assignment = f"{prefix}_values.value_{index} = {argument.value};"
            if argument.array is None:
                immediate.append(assignment)
            else:
                self.updates.append(f"if ({prefix}_active) {assignment}")
                self.active[argument.array].append(prefix + "_active")
        return immediate

    def write_reservation(self) -> list[str]:
        """
        Write the lines that reserve the arrays that an active task passes.

        After them come the assignments that give the tasks their device
        pointers.
        """
        requested = [
            (symbol, active) for symbol, active in self.active.items() if active
        ]
        if not requested:
            return list(self.updates)

        reserves = [
            f"fort_buffer_t fort_graph_handles[{len(requested)}]{{}};",
            f"void *fort_graph_pointers[{len(requested)}]{{}};",
            "std::size_t fort_graph_reserve_count = 0;",
        ]
        pointers: list[str] = []
        for symbol, active in requested:
            slot = "fort_graph_slot_" + str(symbol.id)
            active_condition = " || ".join(dict.fromkeys(active))
            reserves += [
                f"std::size_t {slot} = 0;",
                f"if ({active_condition}) {{",
                f"    {slot} = fort_graph_reserve_count;",
                f"    fort_graph_handles[fort_graph_reserve_count++] = {name_handle(symbol)};",
                "}",
            ]
            value = f"static_cast<{name_cpp_type(symbol)} *>(fort_graph_pointers[{slot}])"
            pointers += [
                f"if ({active_condition}) {name_device_pointer(symbol)} = {value};"
            ]
        return [
            *reserves,
            "FORT_SHARED_CHECK(fort_scope_device_reserve_many_v1("
            "fort_context, fort_graph_handles, fort_graph_reserve_count, fort_graph_pointers));",
            *pointers,
            *self.updates,
        ]


def _write_kernel_descriptor(
    kernel: str,
    function: str,
    *,
    blocks: str,
    points: str,
    threads: int,
    parameters: str,
    count: int,
) -> list[str]:
    """
    Write the lines that fill the launch descriptor ``kernel``.

    The launch is of ``function`` with the ``count`` arguments of
    ``parameters``, on enough blocks of ``threads`` threads for ``points``
    points, counted in ``blocks``.
    """
    return [
        f"{kernel}.version = FORT_SCOPE_GRAPH_ABI_VERSION;",
        f"{kernel}.function = reinterpret_cast<const void *>({function});",
        f"const std::size_t {blocks} = {render_needed_blocks(points, threads)};",
        f"{kernel}.grid[0] = static_cast<unsigned int>({render_grid_blocks(blocks)});",
        f"{kernel}.grid[1] = {kernel}.grid[2] = 1;",
        f"{kernel}.block[0] = {threads};",
        f"{kernel}.block[1] = {kernel}.block[2] = 1;",
        f"{kernel}.arguments = {parameters};",
        f"{kernel}.argument_count = {count};",
    ]


def _write_attempt(
    attempt: Sequence[str],
    *,
    condition: str,
    accepted: Sequence[str],
    fallback: Sequence[str],
    queued_flag: bool,
) -> list[str]:
    """
    Write a block that runs the lines of ``attempt`` where ``condition`` holds.

    Then ``accepted`` runs if the runtime took the attempt, and ``fallback``
    if it refused for want of a resource or at a boundary; any other refusal
    is the entry's error. ``fallback`` also runs where ``condition`` does not
    hold.

    With ``queued_flag``, ``accepted`` runs only if the attempt set
    ``fort_graph_queued``.
    """
    if queued_flag:
        accepted = ["if (fort_graph_queued) {", *indent(accepted), "}"]
    return [
        "{",
        "    bool fort_graph_done = false;",
        *(["    bool fort_graph_queued = false;"] if queued_flag else []),
        f"    if ({condition}) {{",
        "        const int fort_graph_status = [&]() -> int {",
        *indent(attempt, 3),
        "        }();",
        "        if (!fort_graph_status) {",
        "            fort_graph_done = true;",
        *indent(accepted, 3),
        "        }",
        "        else if (fort_graph_status != FORT_SCOPE_RESOURCE && fort_graph_status != FORT_SCOPE_BOUNDARY)",
        "            return fort_graph_status;",
        "    }",
        "    if (!fort_graph_done) {",
        *indent(fallback, 2),
        "    }",
        "}",
    ]


def generate_queued_task(
    region: ParallelRegion,
    *,
    arrays: Sequence[Symbol],
    capacity: int,
    access: str,
    group_key: int,
    accepted: Sequence[str],
) -> list[str]:
    """
    Write an attempt to queue the launch of the region's kernel.

    The attempt is made where ``fort_gpu`` holds.

    ``access`` names the access batch that the enclosing scope has filled with
    the region's effects, next to the bounds of its loops: the attempt exports
    those effects and computes neither again. ``accepted`` runs if the runtime
    took the task.
    """
    prefix = "fort_graph_0"
    arguments = list_kernel_arguments(region)
    values = _Arguments(arrays)
    code = [
        "if (fort_internal_total) {",
        f"    FORT_SHARED_CHECK({access}.export_bindings({prefix}_bindings, {capacity}, &{prefix}_binding_count));",
        f"    {prefix}_active = true;",
        f"    auto &{prefix}_task = fort_graph_tasks[fort_graph_count++];",
        f"    {prefix}_task.bindings = {prefix}_bindings;",
        f"    {prefix}_task.binding_count = {prefix}_binding_count;",
        *indent(
            _write_kernel_descriptor(
                f"{prefix}_task.kernel",
                name_kernel(region),
                blocks=f"{prefix}_blocks",
                points="fort_internal_total",
                threads=read_region_schedule(region).cuda_threads,
                parameters=f"{prefix}_parameters",
                count=len(arguments),
            )
        ),
        *indent(values.write_assignments(prefix, arguments)),
    ]
    attempt = [
        "fort_scope_graph_task_v1 fort_graph_tasks[1]{};",
        "std::size_t fort_graph_count = 0;",
        *_write_task_storage(prefix, capacity, arguments, sizes=True),
        "{",
        *indent(code),
        "    }",
        "}",
        *values.write_reservation(),
        "if (!fort_graph_count) return FORT_SCOPE_OK;",
        f"return fort_scope_graph_enqueue_v1(fort_context, {group_key}ULL, fort_graph_tasks, {prefix}_argument_sizes);",
    ]
    return _write_attempt(
        attempt,
        condition="fort_gpu",
        accepted=accepted,
        fallback=(),
        queued_flag=False,
    )


def generate_merged_launch(
    regions: Sequence[ParallelRegion],
    *,
    site: LaunchSite,
    group_key: int,
    fallback: Sequence[str],
    accepted: Sequence[str],
    prologue: Sequence[str],
) -> list[str]:
    """
    Write an attempt to queue the regions as the members of one launch.

    The launch is of their group kernel, and the attempt is made where the
    device is asked for.

    Each member's bounds and effects are computed in the attempt. The runtime
    accepts it only when the members' actual sections are independent;
    ``accepted`` then runs only if something was queued, since members without
    a point are left out. ``fallback`` runs where the runtime refused, and the
    lines of ``prologue`` open the attempt.
    """
    threads = {read_region_schedule(region).cuda_threads for region in regions}
    if len(regions) < 2 or len(threads) != 1:
        raise ValueError(
            "A merged launch queues several regions with one block size"
        )

    declarations = [
        *prologue,
        f"fort_scope_graph_member_v1 fort_graph_members[{len(regions)}]{{}};",
        "std::size_t fort_graph_count = 0, fort_graph_points = 0;",
    ]
    all_arguments: list[str] = []
    preparations: list[str] = []
    values = _Arguments(site.arrays)
    for ordinal, region in enumerate(regions):
        prefix = f"fort_graph_{ordinal}"
        names = EffectNames(
            prefix + "_access", prefix + "_effect_", prefix + "_valid"
        )
        effects = site.write_descriptors(region, names)
        arguments = list_kernel_arguments(region)
        declarations += [line.text for line in effects if line.declaration]
        declarations += _write_task_storage(
            prefix, site.capacity, arguments, sizes=False
        )
        all_arguments += [
            f"{prefix}_values.value_{index}" for index in range(len(arguments))
        ]
        code = [
            *site.write_bounds(region),
            "if (fort_internal_total) {",
            *indent([line.text for line in effects if not line.declaration]),
            f"    FORT_SHARED_CHECK({names.access}.export_bindings("
            f"{prefix}_bindings, {site.capacity}, &{prefix}_binding_count));",
            f"    {prefix}_active = true;",
            f"    fort_graph_members[fort_graph_count++] = {{{prefix}_bindings, {prefix}_binding_count}};",
            "    if (fort_internal_total > fort_graph_points) fort_graph_points = fort_internal_total;",
            *indent(values.write_assignments(prefix, arguments)),
        ]
        preparations += ["{", *indent(code), "    }", "}"]
    (block,) = threads
    attempt = [
        *declarations,
        *preparations,
        *values.write_reservation(),
        "if (!fort_graph_count) return FORT_SCOPE_OK;",
        "void *fort_graph_parameters[] = {"
        + ", ".join("&" + value for value in all_arguments)
        + "};",
        "const std::size_t fort_graph_argument_sizes[] = {"
        + ", ".join(f"sizeof({value})" for value in all_arguments)
        + "};",
        "fort_scope_kernel_v1 fort_graph_kernel{};",
        # Every thread strides through each member, so the largest member sizes
        # the grid.
        *_write_kernel_descriptor(
            "fort_graph_kernel",
            name_group_kernel(regions),
            blocks="fort_graph_blocks",
            points="fort_graph_points",
            threads=block,
            parameters="fort_graph_parameters",
            count=len(all_arguments),
        ),
        f"FORT_SHARED_CHECK(fort_scope_graph_enqueue_members_v1(fort_context, {group_key}ULL, &fort_graph_kernel, "
        "fort_graph_argument_sizes, fort_graph_members, fort_graph_count));",
        "fort_graph_queued = true;",
        "return FORT_SCOPE_OK;",
    ]
    return _write_attempt(
        attempt,
        condition="fort_gpu_requested",
        accepted=accepted,
        fallback=fallback,
        queued_flag=True,
    )
