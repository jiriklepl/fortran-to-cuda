"""Write array assignments that stand outside every loop as loop nests.

A statement such as

    total = total + field(1:nx,1:ny,1:nz) * weight

is a loop nest that the source does not spell out. Entries are made from loop
nests, so in a selected procedure such a statement is replaced by its nest:

    do fort_arr1_3 = lbound(total,3), ubound(total,3)
      do fort_arr1_2 = lbound(total,2), ubound(total,2)
        do fort_arr1_1 = lbound(total,1), ubound(total,1)
          total(fort_arr1_1, fort_arr1_2, fort_arr1_3) = total(fort_arr1_1, fort_arr1_2, fort_arr1_3) + &
            field(fort_arr1_1 - (lbound(total,1)) + (1), ...) * weight
        end do
      end do
    end do

An array assignment inside a loop needs none of this: the front end already
treats its sections as further loop dimensions.

The nest assigns element by element, in order, where the statement evaluates
its whole right-hand side first. The two agree unless the statement reads
elements it also assigns, so a statement is rewritten only when

* every name in it is declared in the project's sources, in the procedure, its
  hosts or a module that reaches it through USE statements, as a scalar or as
  an array of known rank, and no array is a pointer;
* the assigned array appears on the right only as exactly the same elements;
* the right-hand side combines scalars, whole arrays, array sections and array
  elements by operators and by intrinsic functions that apply element by
  element;
* an allocatable array that is assigned as a whole keeps its shape: it also
  appears on the right as a whole, or the right-hand side is a scalar, or the
  source declares it with its bounds and the preparation made it allocatable
  (see ``storage.keep_automatic_arrays``).

Anything else stays as it is, with the reason in the record.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from fnmatch import fnmatchcase
from typing import TypedDict

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, parse_fortran, part_of
from compiler.resident.procedures import (
    declarations_end,
    heading_of,
    holds_selected,
    line_span,
    normalized,
    procedures_of,
    wrapped,
)

from .anchors import strip_inline_comment
from .names import ELEMENTAL, Modules, Names, Unchanged, subscripts_of

_OPERATIONS = frozenset({"Level_2_Expr", "Level_2_Unary_Expr", "Add_Operand", "Mult_Operand", "Parenthesis",
                         "Level_4_Expr", "And_Operand", "Or_Operand", "Equiv_Operand"})
# The first, last and step texts of a dimension a reference runs over; the step None where none is given.
_Section = tuple[str, str, str | None]


class _ArrayStatementPlace(TypedDict):
    """An array assignment outside loops: its procedure and first line."""

    procedure: str
    line: int


class KeptArrayStatement(_ArrayStatementPlace):
    """An array assignment that stays as it is, and why."""

    reason: str


class LoweredArrayStatement(_ArrayStatementPlace):
    """An array assignment written as a loop nest: the prefix of its loop variables, its arrays and its text."""

    lowered: bool
    tag: str
    arrays: list[str]
    text: str


ArrayStatementRecord = KeptArrayStatement | LoweredArrayStatement


def _operands(node: Base | str, names: Names, found: list[Base], scalar_arrays: set[str] | None = None) -> None:
    """Collect the array-valued references of an expression into ``found``; raise when it has other parts."""
    kind = kind_of(node)
    if isinstance(node, str) or kind.endswith("_Literal_Constant") or kind.startswith("Signed_"):
        return
    if kind == "Name":
        if names.rank(str(node)):
            found.append(node)
    elif kind == "Part_Ref":
        base = str(node.items[0])
        if not names.rank(base):
            raise Unchanged(f"{base} is not an array; a function result has no known shape")
        if any(kind_of(item) == "Subscript_Triplet" for item in subscripts_of(node)):
            found.append(node)
        elif scalar_arrays is not None:
            scalar_arrays.add(base.lower())
        for item in subscripts_of(node):
            if kind_of(item) != "Subscript_Triplet":
                _scalar(item, names)
    elif kind == "Intrinsic_Function_Reference":
        function = str(node.items[0]).lower()
        if function not in ELEMENTAL:
            raise Unchanged(f"the intrinsic {function} is not applied element by element")
        for item in getattr(node.items[1], "items", ()) if node.items[1] is not None else ():
            if kind_of(item) == "Actual_Arg_Spec":
                raise Unchanged(f"the intrinsic {function} is called with a keyword")
            _operands(item, names, found, scalar_arrays)
    elif kind in _OPERATIONS:
        for item in node.items:
            if item is not None:
                _operands(item, names, found, scalar_arrays)
    else:
        raise Unchanged("a part of the statement is neither a scalar nor an array of this file: "
                         + " ".join(str(node).split()))


def _scalar(node: Base, names: Names) -> None:
    found: list[Base] = []
    _operands(node, names, found)
    if found:
        raise Unchanged("an array is used as a subscript: " + " ".join(str(node).split()))


def _sections(reference: Base, names: Names) -> list[_Section]:
    """``(first, last, step)`` texts of each dimension an array-valued reference runs over."""
    if kind_of(reference) == "Name":
        name = str(reference)
        return [(f"lbound({name},{axis})", f"ubound({name},{axis})", None)
                for axis in range(1, names.rank(name) + 1)]
    name = str(reference.items[0])
    result: list[_Section] = []
    subscripts = subscripts_of(reference)
    if len(subscripts) != names.rank(name):
        raise Unchanged(f"{name} is not given a subscript for each dimension")
    for axis, item in enumerate(subscripts, 1):
        if kind_of(item) == "Subscript_Triplet":
            first, last, step = item.items
            result.append((f"lbound({name},{axis})" if first is None else str(first),
                           f"ubound({name},{axis})" if last is None else str(last),
                           None if step is None else str(step)))
    return result


def _element(reference: Base, positions: Iterable[str], names: Names) -> str:
    """The element of an array-valued reference that belongs to the given position in each dimension."""
    if kind_of(reference) == "Name":
        return f"{reference}({', '.join(positions)})"
    positions = iter(positions)
    return f"{reference.items[0]}(" + ", ".join(
        next(positions) if kind_of(item) == "Subscript_Triplet" else str(item) for item in subscripts_of(reference)) + ")"


def _position(variable: str, target: _Section, source: _Section) -> str:
    """Where a section stands when the assigned section stands at ``variable``."""
    (first, _last, step), (other_first, _other_last, other_step) = target, source
    if normalized(step or "1") == normalized(other_step or "1"):
        if normalized(first) == normalized(other_first):
            return variable
        return f"{variable} - ({first}) + ({other_first})"
    return f"({other_first}) + (({variable} - ({first})) / ({step or 1})) * ({other_step or 1})"


def loop_nest(statement: Base, names: Names, number: int, indent: str,
          prefix: str = "fort_arr", shaped: Collection[str] = ()) -> tuple[list[str], list[str], list[str]] | None:
    """The loop nest for one array assignment, or None when the statement assigns no array of this file.

    Its loop variables are ``<prefix><number>_<dimension>``. ``shaped`` are the
    allocatable arrays whose shape no assignment changes.
    """
    target, _, value = statement.items
    kind = kind_of(target)
    if kind == "Name":
        if not names.array(str(target)):
            return None
    elif kind == "Part_Ref":
        if (not names.array(str(target.items[0]))
                or not any(kind_of(item) == "Subscript_Triplet" for item in subscripts_of(target))):
            return None
    else:
        return None
    name = str(target if kind == "Name" else target.items[0]).lower()
    if names.private(name):
        return None
    _operands(target, names, [])
    operands: list[Base] = []
    scalar_arrays: set[str] = set()
    _operands(value, names, operands, scalar_arrays)
    whole = kind == "Name"
    # An element of the target, read anywhere in the value, a subscript included, would be read after the nest
    # has changed it.
    if name in scalar_arrays or any(
            str(reference.items[0]).lower() == name
            and not any(kind_of(item) == "Subscript_Triplet" for item in subscripts_of(reference))
            for reference in walk(value, Fortran2003.Part_Ref)):
        raise Unchanged(f"it reads scalar elements of {name} while assigning to it")
    for operand in operands:
        own = str(operand if kind_of(operand) == "Name" else operand.items[0]).lower()
        if own == name and normalized(operand) != normalized(target):
            raise Unchanged(f"it reads other elements of {name} than it assigns")
    if whole and names.allocatable(name) and name not in shaped and operands \
            and not any(normalized(item) == name for item in operands):
        raise Unchanged(f"it may give {name} a new shape")
    ranges = _sections(target, names)
    variables = [f"{prefix}{number}_{axis}" for axis in range(1, len(ranges) + 1)]
    text = " ".join(str(value).split())
    replaced: dict[str, str] = {}
    for operand in operands:
        own = _sections(operand, names)
        if len(own) != len(ranges):
            raise Unchanged("its arrays do not have the same number of dimensions: " + " ".join(str(operand).split()))
        key = " ".join(str(operand).split())
        replaced[key] = _element(operand, [_position(variable, mine, other) for variable, mine, other
                                           in zip(variables, ranges, own, strict=True)], names)
        if key not in text:
            raise Unchanged("the statement could not be taken apart")
    if replaced:
        # Longer references first: a section holds its array's name.
        pattern = "|".join(r"(?<![\w%])" + re.escape(key) + (r"(?!\w)(?!\s*\()" if re.fullmatch(r"\w+", key) else "")
                           for key in sorted(replaced, key=len, reverse=True))
        text = re.sub(pattern, lambda match: replaced[match.group(0)], text)
    lines: list[str] = []
    for depth, (variable, (first, last, step)) in enumerate(reversed(list(zip(variables, ranges, strict=True)))):
        lines += wrapped(f"do {variable} = {first}, {last}" + (f", {step}" if step else ""), indent + "  " * depth)
    lines += wrapped(f"{_element(target, variables, names)} = {text}", indent + "  " * len(ranges))
    lines += [indent + "  " * depth + "end do\n" for depth in reversed(range(len(ranges)))]
    arrays = sorted({name, *(str(item if kind_of(item) == "Name" else item.items[0]).lower() for item in operands)})
    return lines, variables, arrays


def _assignments(nodes: Iterable[Base]) -> Iterator[tuple[Base, Base | None, Base]]:
    """``(statement node, condition, assignment)`` for the assignments that stand in no loop nest.

    Those are the ones outside every loop, in IF branches too, and those in the
    body of a loop that holds a loop nest beside other statements: such a loop
    runs around nests, and an array assignment in its body is one more of them.
    """
    for node in nodes:
        kind = kind_of(node)
        if kind == "If_Construct":
            yield from _assignments(node.content)
        elif kind == "Block_Nonlabel_Do_Construct":
            body = [item for item in node.content if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}]
            if len(body) > 1 and any(kind_of(item) == "Block_Nonlabel_Do_Construct" for item in body):
                yield from _assignments(node.content)
        elif kind == "If_Stmt" and kind_of(node.items[1]) == "Assignment_Stmt":
            yield node, node.items[0], node.items[1]
        elif kind == "Assignment_Stmt":
            yield node, None, node


def lower_array_statements(text: str, procedures: Iterable[str], sources: Sequence[str] = (),
                           shaped: Collection[tuple[str, str]] = ()) -> tuple[str, list[ArrayStatementRecord]]:
    """Rewrite the array assignments outside loops in the selected procedures of one source.

    ``procedures`` are ``module::name`` values or globs, as in a selection.
    ``sources`` are the texts of the project's other sources: a name that
    reaches the procedure through USE statements is looked up in the module
    that declares it. ``shaped`` are the ``(procedure, array)`` pairs of the
    allocatable arrays that the source declares with their bounds: a
    statement that assigns one as a whole assigns values of its shape.
    Returns the new text and one record per array assignment found: its
    ``procedure`` and ``line``, and the ``reason`` it stays, or ``lowered``
    with ``tag``, the prefix of the nest's loop variables, the ``arrays`` it
    names and its ``text`` as the audit of host statements writes it. An
    array that is working storage of the procedure itself (a local array
    without ALLOCATABLE, SAVE or TARGET) is not looked at.
    """
    patterns = [pattern.lower() for pattern in procedures]
    if not holds_selected(text, patterns):
        return text, []
    lines = text.splitlines(keepends=True)
    edits: list[tuple[int, int, list[str]]] = []
    records: list[ArrayStatementRecord] = []
    number = 0
    modules = Modules(text, sources)
    for scope in procedures_of(parse_fortran(text)):
        if not any(fnmatchcase(scope.qualified, pattern) for pattern in patterns):
            continue
        execution = part_of(scope.node, "Execution_Part")
        if execution is None:
            continue
        names = Names(scope, modules)
        own = {array for procedure, array in shaped if procedure == scope.qualified}
        added: list[str] = []
        for node, condition, statement in _assignments(execution.content):
            first, last = line_span(node)
            record: _ArrayStatementPlace = {"procedure": scope.qualified, "line": first}
            indent = lines[first - 1][:len(lines[first - 1]) - len(lines[first - 1].lstrip())]
            try:
                if getattr(node.item, "label", None) is not None or any(
                        ";" in strip_inline_comment(line.rstrip("\n"))[0] for line in lines[first - 1:last]):
                    if loop_nest(statement, names, 0, indent, shaped=own) is None:
                        continue
                    raise Unchanged("it is labelled or shares its line with another statement")
                made = loop_nest(statement, names, number + 1, indent + ("  " if condition is not None else ""),
                                 shaped=own)
            except Unchanged as reason:
                records.append({**record, "reason": str(reason)})
                continue
            if made is None:
                continue
            number += 1
            nest, variables, arrays = made
            if condition is not None:
                nest = [*wrapped(f"if ({condition}) then", indent), *nest, indent + "end if\n"]
            edits.append((first, last, nest))
            added.extend(variables)
            records.append({**record, "lowered": True, "tag": f"fort_arr{number}_", "arrays": arrays,
                            "text": " ".join(str(node).split())})
        if added:
            heading = line_span(heading_of(scope.node))[1]
            after = declarations_end(scope.node)
            margin = " " * (len(lines[heading - 1]) - len(lines[heading - 1].lstrip()) + 2)
            edits.append((after + 1, after, wrapped("integer :: " + ", ".join(added), margin)))
    for first, last, replacement in sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True):
        lines[first - 1:last] = replacement
    return "".join(lines), records
