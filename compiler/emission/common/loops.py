"""Render Fortran loop bounds and iteration semantics for C++ and CUDA."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from compiler.analysis.affine import (
    Affine,
    convert_to_model,
    name_size,
    name_value,
)
from compiler.analysis.effects import depends_on_outer
from compiler.analysis.iteration_space import Bounds, maximum_trips
from compiler.emission.common.c_family import (
    indent,
    name_wide_iterator,
    render_assignment,
    render_expression,
)
from compiler.emission.common.names import (
    name_extent,
    name_lower,
    name_ordinal,
    name_stride,
    name_upper,
)
from compiler.ir import Assignment, Block, If, Loop, Reference, Size, walk_expr
from compiler.ir.integers import evaluate_integer

if TYPE_CHECKING:
    from compiler.ir import ParallelRegion, RegionAddressing


def _render_loop_step(loop: Loop) -> str:
    return (
        str(loop.step)
        if isinstance(loop.step, int)
        else render_expression(loop.step)
    )


def write_loop_snapshot(
    loop: Loop, suffix: str, active: str | None = None, *, device: bool = False
) -> list[str]:
    """
    Write the lines that evaluate a DO loop's header once and count its trips.

    The lower bound, the upper bound, the stride and the number of iterations
    are declared under the names of ``common/names.py`` with ``suffix``. The
    stride may be positive or negative, as in Fortran. The generated code
    stops where it is zero: with ``device`` as a kernel does, else as host
    code does.

    With ``active``, a C++ condition, the header is evaluated only where it
    holds, and the values are zero elsewhere.
    """
    lower = name_lower(suffix)
    upper = name_upper(suffix)
    stride = name_stride(suffix)
    extent = name_extent(suffix)

    def evaluate(expression: str) -> str:
        return f"({active}) ? ({expression}) : 0" if active else expression

    location = (
        str(loop.location)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
    lines = [
        f"const int {lower} = {evaluate(render_expression(loop.lower))};",
        f"const int {upper} = {evaluate(render_expression(loop.upper))};",
        f"const int {stride} = {evaluate(_render_loop_step(loop))};",
    ]
    condition = f"({active}) && {stride} == 0" if active else f"{stride} == 0"
    failure = (
        [
            f'    printf("%s\\n", "{location}: DO stride must be nonzero");',
            '    asm("trap;");',
        ]
        if device
        else [
            f'    std::cerr << "{location}: DO stride must be nonzero" << std::endl;',
            "    std::abort();",
        ]
    )
    lines.extend(
        [
            f"if ({condition}) {{",
            *failure,
            "}",
            f"const std::size_t {extent} = {stride} > 0 && {upper} >= {lower}",
            f"    ? static_cast<std::size_t>((static_cast<long long>({upper}) - {lower}) / {stride} + 1)",
            f"    : {stride} < 0 && {lower} >= {upper}",
            f"        ? static_cast<std::size_t>((static_cast<long long>({lower}) - {upper})",
            f"            / -static_cast<long long>({stride}) + 1) : 0;",
        ]
    )
    return lines


def render_iteration_value(suffix: str, ordinal: str) -> str:
    return f"static_cast<int>({_render_wide_iteration_value(suffix, ordinal)})"


def _render_wide_iteration_value(suffix: str, ordinal: str) -> str:
    return f"static_cast<long long>({name_lower(suffix)}) + static_cast<long long>({ordinal}) * {name_stride(suffix)}"


def write_mapped_coordinates(
    region: ParallelRegion, *, device: bool
) -> list[str]:
    """
    Write the declarations that give the region's loop variables their values.

    Each is reconstructed from the ordinal of its loop, as the INTEGER of the
    source. A loop variable that the addressing planned wide is, independently,
    declared as a ``long long`` too.

    A triangular row starts at its own j. A parity row starts at
    1+mod(j+k,2). Only ordinals in that row reach the body.
    """
    lines: list[str] = []
    for axis, loop in enumerate(region.loops):
        ordinal = name_ordinal(axis)
        suffix = str(axis)
        if depends_on_outer(region.loops, axis):
            suffix = f"_row{axis}"
            lines.extend(write_loop_snapshot(loop, suffix, device=device))
            lines.append(f"if ({ordinal} < {name_extent(suffix)}) {{")
        lines.append(
            f"const int {loop.iterator.cpp_name} = {render_iteration_value(suffix, ordinal)};"
        )
        if (
            region.addressing is not None
            and loop.iterator in region.addressing.wide_iterators
        ):
            lines.append(
                f"const long long {name_wide_iterator(loop.iterator)} = {_render_wide_iteration_value(suffix, ordinal)};"
            )
    return lines


def write_sequential_block(
    block: Block,
    depth: int,
    counter: list[int],
    *,
    device: bool = False,
    addressing: RegionAddressing | None = None,
) -> list[str]:
    """
    Write the statements of a block that one thread runs in order.

    The lines are indented by ``depth`` levels. ``counter`` holds the number
    that the next loop of the block gets in its names; a caller starts it at
    ``[0]``. With ``device`` the code is that of a kernel, else that of host
    code.
    """
    lines: list[str] = []
    for statement in block.statements:
        if isinstance(statement, Assignment):
            lines.extend(
                indent(
                    [render_assignment(statement, addressing=addressing)], depth
                )
            )
            continue
        if isinstance(statement, If):
            lines.extend(
                indent(
                    [
                        f"if ({render_expression(statement.condition, addressing=addressing)}) {{"
                    ],
                    depth,
                )
            )
            lines.extend(
                write_sequential_block(
                    statement.then_body,
                    depth + 1,
                    counter,
                    device=device,
                    addressing=addressing,
                )
            )
            if statement.else_body.statements:
                lines.extend(indent(["} else {"], depth))
                lines.extend(
                    write_sequential_block(
                        statement.else_body,
                        depth + 1,
                        counter,
                        device=device,
                        addressing=addressing,
                    )
                )
            lines.extend(indent(["}"], depth))
            continue

        suffix = f"_serial{counter[0]}"
        counter[0] += 1
        ordinal = name_ordinal(suffix)
        lines.extend(indent(["{"], depth))
        lines.extend(
            indent(
                write_loop_snapshot(statement, suffix, device=device), depth + 1
            )
        )
        lines.extend(
            indent(
                [
                    f"for (std::size_t {ordinal} = 0; {ordinal} < {name_extent(suffix)}; ++{ordinal}) {{",
                    f"    {statement.iterator.cpp_name} = {render_iteration_value(suffix, ordinal)};",
                ],
                depth + 1,
            )
        )
        lines.extend(
            write_sequential_block(
                statement.body,
                depth + 2,
                counter,
                device=device,
                addressing=addressing,
            )
        )
        lines.extend(
            indent(
                [
                    "}",
                    f"{statement.iterator.cpp_name} = {render_iteration_value(suffix, name_extent(suffix))};",
                ],
                depth + 1,
            )
        )
        lines.extend(indent(["}"], depth))
    return lines


def render_row_extent(loops: tuple[Loop, ...]) -> str:
    """Compute the exact launch extent, including zero for an empty Nest."""
    values: dict[str, str] = {}
    bounds = []
    for loop in loops:
        environment = {}
        for expression in (loop.lower, loop.upper):
            for node in walk_expr(expression):
                if isinstance(node, Reference):
                    name = name_value(node.symbol)
                    environment[node.symbol] = Affine.make_variable(name)
                elif isinstance(node, Size):
                    name = name_size(node.symbol, node.dimension)
                else:
                    continue
                values[name] = (
                    f"static_cast<long long>({render_expression(node)})"
                )
        low = convert_to_model(loop.lower, environment, {})
        high = convert_to_model(loop.upper, environment, {})
        stride = evaluate_integer(loop.make_step_expression())
        assert low is not None
        assert high is not None
        assert stride
        bounds.append(Bounds(name_value(loop.iterator), low, high, stride))

    # ISL prints floor division separately from truncating C++ division.
    text = maximum_trips(bounds).to_C_str()
    return re.sub(
        r"\b\w+\b",
        lambda m: values.get(m[0], m[0] + "LL" if m[0].isdigit() else m[0]),
        text,
    )


def write_row_extent(
    loops: tuple[Loop, ...], suffix: str, active: str
) -> list[str]:
    """The host needs the maximum. Each thread evaluates its own bounds."""
    value = render_row_extent(loops)
    helpers = []
    if "floord(" in value:
        helpers.append(
            "const auto floord = [](long long a, long long b) { return a/b - (a%b < 0); };"
        )
    for name, op in [("min", "<"), ("max", ">")]:
        if name + "(" in value:
            helpers.append(
                f"const auto {name} = [](long long a, long long b) {{ return a {op} b ? a : b; }};"
            )
    if helpers:
        value = "([&]() { " + " ".join(helpers) + f" return {value}; }}())"
    return [
        f"const int {name_lower(suffix)} = 0;",
        f"const int {name_stride(suffix)} = {_render_loop_step(loops[-1])};",
        f"const std::size_t {name_extent(suffix)} = ({active}) ? ({value}) : 0;",
    ]
