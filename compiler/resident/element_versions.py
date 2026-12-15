"""
Versions of routines for calls that hand an element of an array of derived
type.

An **Entry** binds an array of derived type only as its element fields: the
field ``dist`` of all the elements of ``points`` is one array.
A **Helper** whose **Dummy argument** is an object of the type has nothing to
stand for where the **Actual argument** is an element, ``points(i)``.
Such a call gets a version of the routine that takes the element's index and
names the element wherever the routine names the dummy:

    pure function weighted(p, f) result(r)
      type(point), intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = p%dist * f(p%xi, p%yj, p%zk)
    end function

has the version

    pure function weighted_fort_1(p, f) result(r)
      integer, intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = points(p)%dist * f(points(p)%xi, points(p)%yj, points(p)%zk)
    end function weighted_fort_1

and ``w(i) = weighted(points(i), u)`` becomes ``w(i) = weighted_fort_1(i, u)``.
The fields that the version reads are then element fields, as in a nest that
names ``points(i)%dist`` itself.
A call in the version that hands the dummy on to another routine hands the
element, which gets a version again.

The version reads the element where the routine reads the dummy.
That is what the routine does where it only reads the dummy and the array is
the one the call names:

- the dummy is a scalar of the element's type, INTENT(IN), with no other
  attribute;
- the routine names it in its statements only, never as a keyword, and has no
  routines written inside it;
- the array is a variable of a module that the routine sees by the name the
  caller gives it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    find_part,
    kind_of,
    list_actual_arguments,
    list_children,
    read_keyword_argument,
    read_reference_name,
)
from compiler.resident.editing import (
    compile_name_pattern,
    find_closing_parenthesis,
    find_top_level_parts,
    read_code,
    read_comment,
    read_indent,
    rename_in_lines,
)
from compiler.resident.names import Names, Unchanged, list_subscripts
from compiler.resident.procedures import (
    Declaration,
    Procedure,
    TypeDeclaration,
    find_line_span,
    list_dummy_names,
    normalize,
    read_heading,
    read_line_span,
    read_routine_name,
)

# The attributes that keep a dummy argument from standing for an element: the
# version could not read the element where the routine reads the dummy.
_NOT_READ_ONLY = re.compile(
    r"\b(pointer|allocatable|optional|target|value|volatile|asynchronous|save)\b"
)

# An actual argument that is one element of an array: ``points(i)``.
_ELEMENT = re.compile(r"(?is)\s*(\w+)\s*\((.*)\)\s*")


class HandedElement(NamedTuple):
    """
    An element that a call hands to a dummy argument: ``points(i)`` to ``p``.
    """

    # The dummy argument, in lower case.
    dummy: str

    # The array, by the name the caller gives it, in lower case.
    array: str


class _ElementArray(NamedTuple):
    """An array of derived type that an actual argument is one element of."""

    # The array's name, in lower case.
    name: str

    declared: Declaration


def list_handed_elements(
    call: Base, callee: Procedure, caller: Names, called: Names
) -> list[HandedElement]:
    """
    List the elements of arrays of derived type that a call hands to dummy
    arguments of ``callee``.

    ``caller`` and ``called`` are the names of the calling routine and of
    ``callee``.
    Raises ``Unchanged`` where an element goes to a dummy that a version cannot
    take its index for (see the module's description).
    """
    dummies = list_dummy_names(callee.node)
    actuals = _map_actuals(call, dummies)
    if actuals is None:
        return []

    handed: list[HandedElement] = []
    for dummy, actual in actuals.items():
        array = _read_element_array(actual, caller)
        if array is None:
            continue

        declared = called.own.get(dummy)
        if (
            declared is None
            or declared.bounds is not None
            or normalize(declared.dtype) != normalize(array.declared.dtype)
        ):
            raise Unchanged(
                f"{dummy} of {callee.qualified} is not a scalar of the type of {array.name}"
            )
        if "intent(in)" not in declared.attributes.replace(
            " ", ""
        ) or _NOT_READ_ONLY.search(declared.attributes):
            raise Unchanged(
                f"{dummy} of {callee.qualified} is not only read: it is not "
                "INTENT(IN), or has another attribute"
            )

        holder = caller.find_holder(array.name)
        if holder is None:
            raise Unchanged(f"{array.name} is no variable of a module")
        if (
            called.find_holder(array.name) != holder
            or called.find(array.name) != array.declared
        ):
            raise Unchanged(
                f"{callee.qualified} does not see {array.name} by that name"
            )
        handed.append(HandedElement(dummy, array.name))
    return handed


def _map_actuals(call: Base, dummies: Sequence[str]) -> dict[str, Base] | None:
    """
    Map each dummy argument to the actual argument a call gives it, if any.

    ``{"a": x, "c": z}`` for ``call s(x, c=z)`` and the dummies ``a``, ``b``
    and ``c``.
    None for an association that is not plain: an argument without a keyword
    after one with a keyword, more arguments than dummies, or a keyword that is
    no dummy.
    """
    actuals: dict[str, Base] = {}
    keywords = False
    for position, argument in enumerate(list_actual_arguments(call)):
        keyword = read_keyword_argument(argument)
        if keyword is not None:
            keywords = True
            actuals[keyword.name] = keyword.value
        elif keywords or position >= len(dummies):
            return None
        else:
            actuals[dummies[position]] = argument
    return actuals if set(actuals) <= set(dummies) else None


def _read_element_array(actual: Base, caller: Names) -> _ElementArray | None:
    """
    Read the array of derived type that an actual argument is one element of.

    None for an actual argument that is no element of a rank-one array of
    derived type.
    """
    if kind_of(actual) != "Part_Ref":
        return None

    subscripts = list_subscripts(actual)
    if len(subscripts) != 1 or kind_of(subscripts[0]) == "Subscript_Triplet":
        return None

    name = read_reference_name(actual)
    declared = caller.find(name)
    if (
        declared is None
        or not normalize(declared.dtype).startswith("type(")
        or declared.bounds is None
        or "," in declared.bounds
    ):
        return None
    return _ElementArray(name, declared)


def write_element_version(
    callee: Procedure,
    lines: Sequence[str],
    name: str,
    handed: Sequence[HandedElement],
) -> list[str]:
    """
    Write the text of a routine as its version ``name``, which takes the index
    of each element in ``handed`` in place of the element.

    ``lines`` are the lines of the routine's source.
    Raises ``Unchanged`` where the version would not read what the routine reads
    (see the module's description).
    """
    node = callee.node
    if find_part(node, "Internal_Subprogram_Part") is not None:
        raise Unchanged(f"{callee.qualified} has routines written inside it")

    arrays = {item.dummy: item.array for item in handed}
    dummies = compile_name_pattern(sorted(arrays))
    _first, last = read_line_span(node)
    heading = read_heading(node)
    head_first, head_last = read_line_span(heading)
    original = read_routine_name(node)
    header = "".join(lines[head_first - 1 : head_last])
    renamed = re.sub(
        r"(?is)(\b(?:subroutine|function)\s+)" + re.escape(original) + r"\b",
        lambda found: found.group(1) + name,
        header,
        count=1,
    )
    if renamed == header:
        raise Unchanged(f"the heading of {callee.qualified} is not found")
    output = [renamed]

    # The declarations, with each dummy that takes an index declared as one.
    covered = head_last
    for statement in list_children(find_part(node, "Specification_Part")):
        span = (
            find_line_span(statement)
            if kind_of(statement) != "Comment"
            else None
        )
        if span is None:
            continue

        output += lines[covered : span[0] - 1]
        covered = span[1]
        declaration = (
            TypeDeclaration.read(statement)
            if kind_of(statement) == "Type_Declaration_Stmt"
            else None
        )
        kept, indices = (
            declaration.split(arrays) if declaration is not None else ([], [])
        )
        if not indices:
            if any(
                dummies.search(read_code(line))
                for line in lines[span[0] - 1 : span[1]]
            ):
                raise Unchanged(
                    f"{callee.qualified} names the dummy in its declarations"
                )
            output += lines[span[0] - 1 : span[1]]
            continue

        indent = read_indent(lines[span[0] - 1])
        if kept:
            output.append(declaration.write_line(indent, kept))
        output += [
            f"{indent}integer, intent(in) :: {entity}\n" for entity in indices
        ]

    # The statements, which name the element where the routine names the dummy.
    execution = find_part(node, "Execution_Part")
    rest = list(lines[covered:last])
    if execution is not None:
        start, stop = read_line_span(execution)
        body = lines[start - 1 : stop]
        keyword = compile_name_pattern(sorted(arrays), r"\s*=(?!=)")
        if any(keyword.search(read_code(line)) for line in body):
            raise Unchanged(
                f"{callee.qualified} names the dummy as a keyword, or assigns it"
            )

        rest = [
            *lines[covered : start - 1],
            *rename_in_lines(
                body,
                {dummy: f"{array}({dummy})" for dummy, array in arrays.items()},
            ),
            *lines[stop:last],
        ]

    rest[-1] = re.sub(
        r"(?i)(\bend\s*(?:subroutine|function)\s+)"
        + re.escape(original)
        + r"\b",
        lambda found: found.group(1) + name,
        rest[-1],
    )
    output += rest

    if kind_of(heading) == "Function_Stmt" and not re.search(
        r"(?i)\bresult\s*\(", renamed
    ):
        # The result goes by the function's name: in the version, by its own.
        own = compile_name_pattern(original)
        output[1:] = [
            own.sub(name, read_code(line)) + read_comment(line) + "\n"
            for line in output[1:]
        ]
    return output


def write_calls_of_version(
    lines: Sequence[str],
    callee: str,
    dummies: Sequence[str],
    version: str,
    handed: Sequence[HandedElement],
    caller: Names,
) -> list[str]:
    """
    Write the lines of a statement with each of its calls of ``callee``
    calling ``version``, and handing the index of each element of ``handed``
    in place of the element.

    ``dummies`` are those of ``callee``, in order, and ``caller`` the names of
    the routine that holds the statement.
    An index that is no default INTEGER variable goes as ``int(...)``, the kind
    the version takes.
    Raises ``Unchanged`` where a call does not stand on one line, or hands
    another argument where an element goes.
    """
    arrays = {item.dummy: item.array for item in handed}
    called = compile_name_pattern(callee, r"\s*\(")
    changed: list[str] = []
    for line in lines:
        code, comment = read_code(line), read_comment(line)
        written: list[str] = []
        cursor = 0
        for found in called.finditer(code):
            if found.start() < cursor:
                continue

            opening = found.end() - 1
            closing = find_closing_parenthesis(code, opening)
            if closing is None:
                raise Unchanged(f"a call of {callee} goes on over lines")

            arguments = code[opening + 1 : closing]
            parts = [
                arguments[begin:end]
                for begin, end in find_top_level_parts(arguments, ",")
            ]
            for position, part in enumerate(parts):
                keyword = re.match(r"(?is)\s*(\w+)\s*=(?!=)(.*)", part)
                dummy = (
                    keyword.group(1).lower()
                    if keyword is not None
                    else dummies[position]
                    if position < len(dummies)
                    else None
                )
                if dummy not in arrays:
                    continue

                value = keyword.group(2) if keyword is not None else part
                element = _ELEMENT.fullmatch(value)
                if element is None or element.group(1).lower() != arrays[dummy]:
                    raise Unchanged(
                        f"a call of {callee} hands {dummy} another argument"
                    )
                index = element.group(2).strip()
                if not _is_default_integer(index, caller):
                    index = f"int({index})"
                parts[position] = (
                    f"{keyword.group(1)}={index}"
                    if keyword is not None
                    else f" {index}"
                    if position
                    else index
                )

            written += [
                code[cursor : found.start()],
                version,
                "(",
                ",".join(parts),
                ")",
            ]
            cursor = closing + 1
        changed.append("".join(written) + code[cursor:] + comment + "\n")
    return changed


def _is_default_integer(index: str, caller: Names) -> bool:
    """Tell whether an index is a variable of the default INTEGER kind."""
    if not re.fullmatch(r"\w+", index):
        return False
    declared = caller.find(index)
    return declared is not None and normalize(declared.dtype) == "integer"
