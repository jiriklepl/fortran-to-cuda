"""Write the associate names of an ASSOCIATE construct in a loop out as the variables they stand for.

In a selected procedure,

    do j = 1, size(points)
      associate(p => points(j))
        if (p%k > 0) flux(p%i) = flux(p%i) + p%weight
      end associate
    end do

means what

    do j = 1, size(points)
        if (points(j)%k > 0) flux(points(j)%i) = flux(points(j)%i) + points(j)%weight
    end do

means, and a loop nest of that form can become an entry. A construct in the
body of a loop is written so when each of its selectors is a variable whose
subscripts are scalars (a name, an element, or a path of components through
elements) and nothing in the construct changes which variable a selector
designates: no name in its subscripts is changed, and its base is not
allocated, deallocated or pointed elsewhere. The associate name then stands
for the same variable wherever it is used. A construct with another selector
(a section, an expression) stays as it is.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import TypedDict

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Assignment_Stmt,
    Associate_Construct,
    Call_Stmt,
    Deallocate_Stmt,
    Label_Do_Stmt,
    Name,
    Nonlabel_Do_Stmt,
    Nullify_Stmt,
    Pointer_Assignment_Stmt,
    Read_Stmt,
    Section_Subscript_List,
)
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import children_of, kind_of, parse_fortran
from compiler.resident.editing import Edit, apply_edits
from compiler.resident.procedures import Loop, Selected, line_span, spaced

# The statements by which the body of a construct may change a name: what it assigns, a loop's variable, what a
# call may change through its arguments, and what an input statement reads into.
_CHANGING = (Assignment_Stmt, Nonlabel_Do_Stmt, Label_Do_Stmt, Call_Stmt, Read_Stmt)
# The statements by which it may give a selector's base other storage.
_REASSOCIATING = (Pointer_Assignment_Stmt, Allocate_Stmt, Deallocate_Stmt, Nullify_Stmt)


class AssociationRecord(TypedDict, total=False):
    """One ASSOCIATE construct in a loop of a selected procedure: the ``names`` written out, or the ``reason`` it
    stays."""

    procedure: str
    line: int
    names: list[str]
    reason: str


def expand_associations(text: str, procedures: Iterable[str]) -> tuple[str, list[AssociationRecord]]:
    """Write out the ASSOCIATE constructs in the loops of the selected procedures of one source.

    ``procedures`` are ``module::name`` values or globs, as in a selection.
    Returns the new text and one record per construct looked at, with the
    line it stood at in the text as given. One construct is written out at a
    time, and the text parsed again: a construct inside another is looked at
    with the names of the outer one written out.
    """
    selected = Selected.of(procedures)
    if "associate" not in text.lower() or not selected.may_hold(text):
        return text, []
    records: list[AssociationRecord] = []
    kept: set[tuple[str, int]] = set()
    removed = 0
    while True:
        lines = text.splitlines(keepends=True)
        edit = None
        for scope in selected.within(parse_fortran(text)):
            for construct in walk(scope.node, Associate_Construct):
                first = line_span(construct)[0]
                if not _in_loop(construct, scope.node) or (scope.qualified, first) in kept:
                    continue
                reason = _why_kept(construct)
                if reason is not None:
                    kept.add((scope.qualified, first))
                    records.append({"procedure": scope.qualified, "line": first + removed, "reason": reason})
                    continue
                edit = Edit(*line_span(construct), _written_out(construct, lines))
                records.append({"procedure": scope.qualified, "line": first + removed,
                                "names": [str(name).lower() for name, _ in _associations(construct)]})
                break
            if edit is not None:
                break
        if edit is None:
            return text, records
        text = "".join(apply_edits(lines, [edit]))
        # The records keep the lines of the text as given; the kept constructs those of the text as it is now.
        dropped = (edit.last - edit.first + 1) - len(edit.lines)
        kept = {(procedure, line - dropped if line > edit.last else line) for procedure, line in kept}
        removed += dropped


def _in_loop(construct: Base, procedure: Base) -> bool:
    """Whether a construct stands in the body of a loop of the procedure."""
    node = getattr(construct, "parent", None)
    while node is not None and node is not procedure:
        if Loop.of(node) is not None:
            return True
        node = getattr(node, "parent", None)
    return False


def _associations(construct: Base) -> list[tuple[Base, Base]]:
    """The ``(associate name, selector)`` pairs of a construct."""
    return [(item.items[0], item.items[2]) for item in children_of(construct.content[0].items[1])]


def _why_kept(construct: Base) -> str | None:
    """Why a construct stays as it is; None where its names may be written out."""
    subscripted: set[str] = set()
    bases: set[str] = set()
    for name, selector in _associations(construct):
        if not _variable(selector):
            return f"the selector of {name} is no variable with scalar subscripts: {spaced(selector)}"
        subscripted.update(str(item).lower() for subscripts in walk(selector, Section_Subscript_List)
                           for item in walk(subscripts, Name))
        bases.add(_base(selector))
    for statement in construct.content[1:-1]:
        changed = {name for item in walk(statement, _CHANGING) for name in _changed_names(item)} & subscripted
        if changed:
            return f"the construct changes {', '.join(sorted(changed))}, which a selector's subscripts read"
        moved = {_base(item.items[0]) if kind_of(item) == "Pointer_Assignment_Stmt" else name
                 for item in walk(statement, _REASSOCIATING) for name in _changed_names(item)} & bases
        if moved:
            return f"the construct gives {', '.join(sorted(moved))} other storage"
    return None


def _variable(selector: Base) -> bool:
    """Whether a selector is a name, an element, or a path of components through elements, all subscripts scalar."""
    kind = kind_of(selector)
    if kind == "Name":
        return True
    if kind == "Part_Ref":
        return kind_of(selector.items[0]) == "Name" and all(
            kind_of(item) not in {"Subscript_Triplet", "Array_Constructor"} for item in children_of(selector.items[1]))
    if kind == "Data_Ref":
        return all(_variable(part) for part in selector.items)
    return False


def _base(designator: Base) -> str:
    """The name of the variable a designator starts from, in lower case."""
    return str(next(iter(walk(designator, Name)))).lower() if kind_of(designator) != "Name" else str(designator).lower()


def _changed_names(statement: Base) -> set[str]:
    """The names that a statement may change, in lower case: every name it hands to a call or reads into."""
    kind = kind_of(statement)
    if kind in {"Assignment_Stmt", "Pointer_Assignment_Stmt"}:
        return {_base(statement.items[0])}
    if kind in {"Nonlabel_Do_Stmt", "Label_Do_Stmt"}:
        control = statement.items[-1]
        return {str(control.items[0]).lower()} if kind_of(control) == "Loop_Control" and control.items[0] else set()
    return {str(item).lower() for item in walk(statement, Name)}


def _written_out(construct: Base, lines: list[str]) -> list[str]:
    """The lines of a construct's body with each associate name replaced by its selector."""
    body_first = line_span(construct.content[0])[1] + 1
    body_last = line_span(construct.content[-1])[0] - 1
    # A selector is a variable, without strings: its components are spelled together.
    replacements = {str(name).lower(): re.sub(r"\s*%\s*", "%", spaced(selector))
                    for name, selector in _associations(construct)}
    # A name of its own: not a component, nor the associate name of an inner construct.
    pattern = re.compile(r"(?<![%\w])(" + "|".join(map(re.escape, replacements)) + r")(?!\w)(?!\s*=>)", re.IGNORECASE)

    def replaced(match: re.Match[str]) -> str:
        # The keyword of an argument (``f(x, p = 1)``) is no use of the name.
        before, after = match.string[:match.start()].rstrip(), match.string[match.end():].lstrip()
        if before.endswith(("(", ",")) and after.startswith("=") and not after.startswith("=="):
            return match.group(0)
        return replacements[match.group(1).lower()]

    written: list[str] = []
    for line in lines[body_first - 1:body_last]:
        code, comment = _split_comment(line)
        written.append(_outside_strings(code, lambda part: pattern.sub(replaced, part)) + comment)
    return written


def _split_comment(line: str) -> tuple[str, str]:
    """A line's code and what follows it: its comment and its end, outside character literals."""
    quote = None
    for position, character in enumerate(line):
        if quote is not None:
            if character == quote:
                quote = None
        elif character in "'\"":
            quote = character
        elif character == "!":
            return line[:position], line[position:]
    code = line.rstrip("\n")
    return code, line[len(code):]


def _outside_strings(code: str, change: Callable[[str], str]) -> str:
    """``code`` with ``change`` applied to its parts outside character literals."""
    parts = re.split(r"('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")", code)
    return "".join(part if index % 2 else change(part) for index, part in enumerate(parts))
