"""Emit CUDA kernels and launches from explicit arbitrary-rank schedules."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

from compiler.emission.common.abi import list_abi_arguments
from compiler.emission.common.c_family import (
    indent,
    name_cpp_type,
    render_cpp_declaration,
)
from compiler.emission.common.loops import (
    write_mapped_coordinates,
    write_sequential_block,
)
from compiler.emission.common.names import (
    name_device_pointer,
    name_extent,
    name_lower,
    name_ordinal,
    name_stride,
)
from compiler.emission.common.schedules import read_region_schedule
from compiler.emission.common.symbols import list_region_symbols
from compiler.ir import CompilationError, block_writes
from compiler.ir.integers import evaluate_integer, fits_integer, write_integer

if TYPE_CHECKING:
    from compiler.ir import Expr, ParallelRegion, Symbol


def name_kernel(region: ParallelRegion) -> str:
    return f"kernel_region_{region.id}_device"


def name_points_function(region: ParallelRegion) -> str:
    """Name the device function that runs the region inside a group kernel."""
    return f"kernel_region_{region.id}_points"


def name_group_kernel(regions: Sequence[ParallelRegion]) -> str:
    return (
        "kernel_group_"
        + "_".join(str(region.id) for region in regions)
        + "_device"
    )


def read_kernel_threads(regions: Sequence[ParallelRegion]) -> int:
    """
    Read the threads of a block of the kernel that runs the regions.

    It is their scheduled size, which the kernel's launch bound and every
    launch of it take. Raises ValueError where the regions' sizes differ: a
    group's kernel has one launch bound.
    """
    threads = {read_region_schedule(region).cuda_threads for region in regions}
    if len(threads) != 1:
        raise ValueError(
            "the regions of one kernel need one scheduled block size, not "
            + ", ".join(map(str, sorted(threads)))
        )
    (size,) = threads
    return size


def _declare_kernel(regions: Sequence[ParallelRegion], name: str) -> str:
    """
    Declare the kernel ``name`` that runs the regions.

    Its launch bound is their scheduled size.
    """
    return f"static __global__ void __launch_bounds__({read_kernel_threads(regions)}) {name}"


def _write_point_body(
    region: ParallelRegion, depth: int, *, device: bool
) -> list[str]:
    """
    Write one iteration of the region.

    It declares the loop variables from their ordinals and the private
    scalars, then runs the body.
    """
    lines = indent(write_mapped_coordinates(region), depth)
    lines.extend(
        indent(
            [
                f"{name_cpp_type(symbol)} {symbol.cpp_name};"
                for symbol in region.private_symbols
            ],
            depth,
        )
    )
    lines.extend(
        write_sequential_block(
            region.body, depth, [0], device=device, addressing=region.addressing
        )
    )
    return lines


def _write_ordinals(region: ParallelRegion, flat: str) -> list[str]:
    """
    Write the lines that take the ordinal of each loop from a point number.

    ``flat`` names the C++ variable that holds the point number; the lines
    change it. The fastest loop comes first.
    """
    axis_order = read_region_schedule(region).axis_order
    lines: list[str] = []
    for position, axis in enumerate(axis_order):
        if position + 1 == len(axis_order):
            # The checked product and point < total prove that the remaining
            # quotient is already below this final extent.
            # Its modulo is the identity, and the subsequent division would be
            # unused.
            lines.append(f"const std::size_t {name_ordinal(axis)} = {flat};")
            continue
        lines.append(
            f"const std::size_t {name_ordinal(axis)} = {flat} % {name_extent(axis)};"
        )
        lines.append(f"{flat} /= {name_extent(axis)};")
    return lines


def _write_kernel_body(region: ParallelRegion) -> list[str]:
    return [*_THREAD_POINT, *_write_point_loop(region)]


# The declarations that open a kernel: how far apart the points of one thread
# are, and its first point.
_THREAD_POINT = (
    "    const std::size_t fort_internal_grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
    "    std::size_t fort_internal_point = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
)


def _write_point_loop(region: ParallelRegion) -> list[str]:
    """
    Write the loop in which a thread runs its own points of the region.

    The thread starts at ``fort_internal_point``. The lower bounds and strides
    fixed at compile time are declared first.
    """
    return [
        *(
            f"    constexpr int {name} = {write_integer(value)};"
            for name, value in _list_fixed_values(region)
        ),
        "    while (fort_internal_point < fort_internal_total) {",
        "        std::size_t fort_internal_index = fort_internal_point;",
        *indent(_write_ordinals(region, "fort_internal_index"), 2),
        *_write_point_body(region, 2, device=True),
        "        if (fort_internal_total - fort_internal_point <= fort_internal_grid_stride) break;",
        "        fort_internal_point += fort_internal_grid_stride;",
        "    }",
    ]


# The largest number of blocks a launch has: blocks beyond it take more points
# each.
MAX_GRID_BLOCKS = 65535


def render_needed_blocks(points: str, threads: str | int) -> str:
    """
    Render the number of blocks that give every point a thread.

    It is a C++ expression for ``points`` points and blocks of ``threads``
    threads.
    """
    return f"({points} - 1) / {threads} + 1"


def render_grid_blocks(blocks: str) -> str:
    """
    Render the number of blocks of a launch that needs ``blocks``.

    It is a C++ expression for at most ``MAX_GRID_BLOCKS``.
    """
    return f"{blocks} > {MAX_GRID_BLOCKS} ? {MAX_GRID_BLOCKS} : {blocks}"


def _read_fixed_value(value: Expr | int) -> int | None:
    """
    Read the value of a loop's bound or step that is fixed at compile time.

    That is a literal or an INTEGER constant expression, such as ``2 + 1``.
    Returns None for any other, and for one that the default INTEGER cannot
    hold: the bounds of the loops evaluate it where they run.
    """
    if isinstance(value, int):
        return value if fits_integer(value) else None
    try:
        return evaluate_integer(value)
    except CompilationError:
        return None


def _list_fixed_values(region: ParallelRegion) -> Iterator[tuple[str, int]]:
    """
    List the lower bounds and strides of the region's loops that are fixed.

    Each is ``(name, value)``. A kernel declares them where it runs instead of
    taking them: it runs only where every loop has an iteration, so where
    the bounds of each loop were evaluated.
    """
    for axis, loop in enumerate(region.loops):
        for name, value in (
            (name_lower(axis), loop.lower),
            (name_stride(axis), loop.step),
        ):
            fixed = _read_fixed_value(value)
            if fixed is not None:
                yield name, fixed


def _list_work_parameters(region: ParallelRegion) -> Iterator[tuple[str, str]]:
    """
    List what follows the arrays and scalars in the parameters of a kernel.

    Each is ``(C++ type, name)``: every loop's lower bound and stride that is
    not fixed, and its extent, then the number of points.
    """
    fixed = {name for name, _value in _list_fixed_values(region)}
    for axis in range(len(region.loops)):
        for name in (name_lower(axis), name_stride(axis)):
            if name not in fixed:
                yield "int", name
        yield "std::size_t", name_extent(axis)
    yield "std::size_t", "fort_internal_total"


class KernelArgument(NamedTuple):
    """One value a launch of a region's kernel passes."""

    ctype: str
    value: str

    # The symbol whose device pointer the value is, or None.
    array: Symbol | None


def list_kernel_arguments(region: ParallelRegion) -> list[KernelArgument]:
    """List what a launch of the region's kernel passes, in order."""
    arguments: list[KernelArgument] = []
    for argument in list_abi_arguments(list_region_symbols(region)):
        pointer = argument.dimension is None and argument.symbol.rank
        value = (
            name_device_pointer(argument.symbol) if pointer else argument.name
        )
        arguments.append(
            KernelArgument(
                f"std::decay_t<decltype({value})>",
                value,
                argument.symbol if pointer else None,
            )
        )
    return [
        *arguments,
        *(
            KernelArgument(ctype, name, None)
            for ctype, name in _list_work_parameters(region)
        ),
    ]


def _list_read_only_arrays(region: ParallelRegion) -> frozenset[Symbol]:
    """
    List the arrays that the region's kernel takes and cannot write.

    Arrays that the region's effects list as written are not among them, nor
    are those that its body assigns, under a condition or in a sequential loop
    too.
    """
    written = set(region.write_symbols) | block_writes(region.body)
    return frozenset(
        symbol
        for symbol in list_region_symbols(region)
        if symbol.rank and symbol not in written
    )


def _list_kernel_parameters(region: ParallelRegion) -> list[str]:
    """
    List the parameters of the region's kernel, as declared.

    The values that the kernel does not change are ``const``.
    """
    read_only = _list_read_only_arrays(region)
    written = block_writes(region.body)
    parameters: list[str] = []
    for argument in list_abi_arguments(list_region_symbols(region)):
        declaration = render_cpp_declaration(
            argument, read_only=argument.symbol in read_only
        )
        value = argument.dimension is not None or not argument.symbol.rank
        if value and (argument.dimension or argument.symbol not in written):
            declaration = "const " + declaration
        parameters.append(declaration)
    return [
        *parameters,
        *(
            f"const {ctype} {name}"
            for ctype, name in _list_work_parameters(region)
        ),
    ]


def _write_signature(prefix: str, parameters: Sequence[str]) -> list[str]:
    lines = [prefix + "("]
    lines.extend(
        indent(
            [
                parameter + ("," if index < len(parameters) - 1 else "")
                for index, parameter in enumerate(parameters)
            ]
        )
    )
    lines.append(") {")
    return lines


def generate_kernel(region: ParallelRegion) -> list[str]:
    lines = _write_signature(
        _declare_kernel((region,), name_kernel(region)),
        _list_kernel_parameters(region),
    )
    lines.extend(_write_kernel_body(region))
    lines.extend(["}", ""])
    return lines


def generate_group_kernel(regions: Sequence[ParallelRegion]) -> list[str]:
    """
    Write one kernel that runs several regions that do not depend on each other.

    Every thread takes its share of the points of each member in turn, so the
    members interleave across threads exactly as independent launches could.
    The parameters are those of the members' own kernels, one member after
    another; a member with no points is passed a zero total.
    """
    lines: list[str] = []
    parameters, calls = list[str](), list[str]()
    for position, region in enumerate(regions):
        own = _list_kernel_parameters(region)
        lines.extend(
            _write_signature(
                f"static __device__ __forceinline__ void {name_points_function(region)}",
                [
                    *own,
                    "const std::size_t fort_internal_grid_stride",
                    "std::size_t fort_internal_point",
                ],
            )
        )

        # The region's point loop: the parameters stand for the declarations
        # that open a kernel.
        lines.extend(_write_point_loop(region))
        lines.extend(["}", ""])
        names: list[str] = []
        for index, parameter in enumerate(own):
            declared_type, _, _name = parameter.rpartition(" ")
            names.append(f"fort_member{position}_{index}")
            parameters.append(f"{declared_type} {names[-1]}")
        calls.append(
            f"    {name_points_function(region)}({', '.join(names)}, fort_internal_grid_stride, fort_internal_point);"
        )
    lines.extend(
        _write_signature(
            _declare_kernel(regions, name_group_kernel(regions)), parameters
        )
    )
    lines.extend(
        [
            "    const std::size_t fort_internal_grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
            "    const std::size_t fort_internal_point = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            *calls,
            "}",
            "",
        ]
    )
    return lines


def generate_launch(
    region: ParallelRegion, *, stream: str, error_check: str, launch_record: str
) -> list[str]:
    """
    Write the launch of the region's kernel on ``stream``.

    It runs the ``fort_internal_total`` points that the region's bounds count,
    then the statements ``error_check`` and ``launch_record``.
    """
    blocks = render_needed_blocks(
        "fort_internal_total", "fort_internal_threads"
    )
    arguments = [argument.value for argument in list_kernel_arguments(region)]
    return [
        "{",
        f"    // Scheduled parallel region {region.id}.",
        "    if (fort_internal_total > 0) {",
        f"        constexpr unsigned int fort_internal_threads = {read_kernel_threads((region,))};",
        f"        const std::size_t fort_internal_needed_blocks = {blocks};",
        "        const unsigned int fort_internal_blocks = static_cast<unsigned int>(",
        f"            {render_grid_blocks('fort_internal_needed_blocks')});",
        f"            {name_kernel(region)}<<<fort_internal_blocks, fort_internal_threads, 0, {stream}>>>(",
        *indent(
            [
                argument + ("," if index < len(arguments) - 1 else "")
                for index, argument in enumerate(arguments)
            ],
            4,
        ),
        "            );",
        "        " + error_check,
        "        " + launch_record,
        "    }",
        "}",
    ]


def generate_cpu_worker(
    region: ParallelRegion, signature: str, name: str
) -> list[str]:
    """
    Write the host worker of a region, a C++ function called ``name``.

    Thread ``tid`` of a team of ``team`` runs its share of the points.
    ``signature`` holds the parameters that come before the bounds of the
    loops.
    """
    bound_params = ", ".join(
        f"int {name_lower(a)}, int {name_stride(a)}, std::size_t {name_extent(a)}"
        for a in range(len(region.loops))
    )
    extra = (
        f", {bound_params}, std::size_t fort_internal_total"
        if bound_params
        else ", std::size_t fort_internal_total"
    )
    return [
        f"static void {name}({signature}{extra}, int tid, int team) {{",
        "    const std::size_t chunk = (fort_internal_total + static_cast<std::size_t>(team) - 1) / static_cast<std::size_t>(team);",
        "    const std::size_t start = static_cast<std::size_t>(tid) * chunk;",
        "    const std::size_t stop = start < fort_internal_total ? (fort_internal_total - start < chunk ? fort_internal_total : start + chunk) : start;",
        "    for (std::size_t flat = start; flat < stop; ++flat) {",
        "        std::size_t remainder = flat;",
        *indent(_write_ordinals(region, "remainder"), 2),
        *_write_point_body(region, 2, device=False),
        "    }",
        "}",
    ]
