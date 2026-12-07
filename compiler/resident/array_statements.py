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

A WHERE statement (``where (mask) a = b``) is such a nest too, which asks the
mask of each element before it assigns the element. An array assignment
inside a loop needs none of this: the front end already treats its sections
as further loop dimensions.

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
from typing import NamedTuple, TypedDict

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, parse_fortran, part_of
from compiler.resident.editing import (
    INDENT,
    Edit,
    Numbered,
    Prefix,
    apply_edits,
    indent_of,
    shares_lines,
    wrapped,
)
from compiler.resident.procedures import (
    Loop,
    Selected,
    declarations_end,
    heading_margin,
    line_span,
    normalized,
    spaced,
)

from .names import ELEMENTAL, Modules, Names, Unchanged, subscripts_of

_OPERATIONS = frozenset({"Level_2_Expr", "Level_2_Unary_Expr", "Add_Operand", "Mult_Operand", "Parenthesis",
                         "Level_4_Expr", "And_Operand", "Or_Operand", "Equiv_Operand"})

class _Section(NamedTuple):
    """The texts of the first and the last element and of the step of a dimension a reference runs over."""

    first: str
    last: str
    step: str | None


class LoopNest(NamedTuple):
    """The loop nest of an array assignment: its lines, its loop variables and the arrays it names."""

    lines: list[str]
    variables: list[str]
    arrays: list[str]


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
        raise Unchanged("a part of the statement is neither a scalar nor an array of this file: " + spaced(node))


def _scalar(node: Base, names: Names) -> None:
    found: list[Base] = []
    _operands(node, names, found)
    if found:
        raise Unchanged("an array is used as a subscript: " + spaced(node))


def _sections(reference: Base, names: Names) -> list[_Section]:
    """Each dimension that an array-valued reference runs over."""
    if kind_of(reference) == "Name":
        name = str(reference)
        return [_Section(f"lbound({name},{axis})", f"ubound({name},{axis})", None)
                for axis in range(1, names.rank(name) + 1)]
    name = str(reference.items[0])
    result: list[_Section] = []
    subscripts = subscripts_of(reference)
    if len(subscripts) != names.rank(name):
        raise Unchanged(f"{name} is not given a subscript for each dimension")
    for axis, item in enumerate(subscripts, 1):
        if kind_of(item) == "Subscript_Triplet":
            first, last, step = item.items
            result.append(_Section(f"lbound({name},{axis})" if first is None else str(first),
                                   f"ubound({name},{axis})" if last is None else str(last),
                                   None if step is None else str(step)))
    return result


def _element(reference: Base, positions: Iterable[str]) -> str:
    """The element of an array-valued reference that belongs to the given position in each dimension."""
    if kind_of(reference) == "Name":
        return f"{reference}({', '.join(positions)})"
    positions = iter(positions)
    return f"{reference.items[0]}(" + ", ".join(
        next(positions) if kind_of(item) == "Subscript_Triplet" else str(item) for item in subscripts_of(reference)) + ")"


def _position(variable: str, target: _Section, source: _Section) -> str:
    """Where a section stands when the assigned section stands at ``variable``."""
    if normalized(target.step or "1") == normalized(source.step or "1"):
        if normalized(target.first) == normalized(source.first):
            return variable
        return f"{variable} - ({target.first}) + ({source.first})"
    steps = f"(({variable} - ({target.first})) / ({target.step or 1}))"
    return f"({source.first}) + {steps} * ({source.step or 1})"


def loop_nest(statement: Base, names: Names, number: int, indent: str,
              prefix: str = Prefix.ARRAY_NEST, shaped: Collection[str] = ()) -> LoopNest | None:
    """The loop nest for one array assignment, or None when the statement assigns no array of this file.

    Its loop variables are ``<prefix><number>_<dimension>``. ``shaped`` are the
    allocatable arrays whose shape no assignment changes. A WHERE statement
    assigns where its mask holds: the nest asks the mask of each element.
    The mask is evaluated before any element is assigned, so it may read of
    the assigned array only the element that is assigned.
    """
    mask = None
    if kind_of(statement) == "Where_Stmt":
        mask, statement = statement.items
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
    masking: list[Base] = []
    if mask is not None:
        _operands(mask, names, masking, scalar_arrays)
    whole = kind == "Name"
    # An element of the target, read anywhere in the value or the mask, a subscript included, would be read after
    # the nest has changed it.
    if name in scalar_arrays or any(
            str(reference.items[0]).lower() == name
            and not any(kind_of(item) == "Subscript_Triplet" for item in subscripts_of(reference))
            for part in (value, mask) if part is not None for reference in walk(part, Fortran2003.Part_Ref)):
        raise Unchanged(f"it reads scalar elements of {name} while assigning to it")
    for operand in (*operands, *masking):
        own = str(operand if kind_of(operand) == "Name" else operand.items[0]).lower()
        if own == name and normalized(operand) != normalized(target):
            raise Unchanged(f"it reads other elements of {name} than it assigns")
    # An assignment under a mask keeps the shape of what it assigns.
    if mask is None and whole and names.allocatable(name) and name not in shaped and operands \
            and not any(normalized(item) == name for item in operands):
        raise Unchanged(f"it may give {name} a new shape")
    ranges = _sections(target, names)
    variables = [f"{prefix}{number}_{axis}" for axis in range(1, len(ranges) + 1)]
    text = _elements_of(spaced(value), operands, names, variables, ranges)
    assigned = f"{_element(target, variables)} = {text}"
    if mask is not None:
        assigned = f"if ({_elements_of(spaced(mask), masking, names, variables, ranges)}) {assigned}"
    lines: list[str] = []
    for depth, (variable, (first, last, step)) in enumerate(reversed(list(zip(variables, ranges, strict=True)))):
        lines += wrapped(f"do {variable} = {first}, {last}" + (f", {step}" if step else ""), indent + INDENT * depth)
    lines += wrapped(assigned, indent + INDENT * len(ranges))
    lines += [indent + INDENT * depth + "end do\n" for depth in reversed(range(len(ranges)))]
    arrays = sorted({name, *(str(item if kind_of(item) == "Name" else item.items[0]).lower()
                             for item in (*operands, *masking))})
    return LoopNest(lines, variables, arrays)


def _elements_of(text: str, operands: Sequence[Base], names: Names, variables: Sequence[str],
                 ranges: Sequence[_Section]) -> str:
    """An array expression's text with each of its array-valued ``operands`` replaced by the element that belongs
    to the nest's position, the assigned section running over ``ranges`` with ``variables``."""
    replaced: dict[str, str] = {}
    for operand in operands:
        own = _sections(operand, names)
        if len(own) != len(ranges):
            raise Unchanged("its arrays do not have the same number of dimensions: " + spaced(operand))
        key = spaced(operand)
        replaced[key] = _element(operand, [_position(variable, mine, other) for variable, mine, other
                                           in zip(variables, ranges, own, strict=True)])
        if key not in text:
            raise Unchanged("the statement could not be taken apart")
    if not replaced:
        return text
    # Longer references first: a section holds its array's name.
    pattern = "|".join(r"(?<![\w%])" + re.escape(key) + (r"(?!\w)(?!\s*\()" if re.fullmatch(r"\w+", key) else "")
                       for key in sorted(replaced, key=len, reverse=True))
    return re.sub(pattern, lambda match: replaced[match.group(0)], text)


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
        elif (loop := Loop.of(node)) is not None:
            if loop.runs_around_nests():
                yield from _assignments(node.content)
        elif kind == "If_Stmt" and kind_of(node.items[1]) == "Assignment_Stmt":
            yield node, node.items[0], node.items[1]
        elif kind in {"Assignment_Stmt", "Where_Stmt"}:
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
    selected = Selected.of(procedures)
    if not selected.may_hold(text):
        return text, []
    lines = text.splitlines(keepends=True)
    edits: list[Edit] = []
    records: list[ArrayStatementRecord] = []
    numbers = Numbered(Prefix.ARRAY_NEST)
    modules = Modules(text, sources)
    for scope in selected.within(parse_fortran(text)):
        execution = part_of(scope.node, "Execution_Part")
        if execution is None:
            continue
        names = Names(scope, modules)
        own = {array for procedure, array in shaped if procedure == scope.qualified}
        added: list[str] = []
        for node, condition, statement in _assignments(execution.content):
            first, last = line_span(node)
            record: _ArrayStatementPlace = {"procedure": scope.qualified, "line": first}
            indent = indent_of(lines[first - 1])
            try:
                if getattr(node.item, "label", None) is not None or shares_lines(lines[first - 1:last]):
                    if loop_nest(statement, names, 0, indent, shaped=own) is None:
                        continue
                    raise Unchanged("it is labelled or shares its line with another statement")
                made = loop_nest(statement, names, numbers.next, indent + (INDENT if condition is not None else ""),
                                 shaped=own)
            except Unchanged as reason:
                records.append({**record, "reason": str(reason)})
                continue
            if made is None:
                continue
            nest, variables, arrays = made
            if condition is not None:
                nest = [*wrapped(f"if ({condition}) then", indent), *nest, indent + "end if\n"]
            edits.append(Edit(first, last, nest))
            added.extend(variables)
            records.append({**record, "lowered": True, "tag": f"{numbers.fresh()}_", "arrays": arrays,
                            "text": spaced(node)})
        if added:
            edits.append(Edit.after(declarations_end(scope.node),
                                    wrapped("integer :: " + ", ".join(added), heading_margin(scope.node, lines))))
    return "".join(apply_edits(lines, edits)), records
