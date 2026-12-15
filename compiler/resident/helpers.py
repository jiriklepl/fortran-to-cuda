"""
The procedures that selected procedures call, written in a form a loop nest can
take in.

A loop nest that calls a procedure can only be an entry when the procedure's
statements can be inlined into it: the same statements, in a form the device
code is made from. These things in such a procedure are rewritten, in the
prepared source and only there:

* A call that leaves out optional arguments gets a copy of the procedure of
  its own, without the absent dummies. ``present`` of each dummy is the
  constant it is at that call, and the branches those constants decide are
  folded away::

      call WMFlatStress(ustar, dist, vel, wall, tan_vel, distance)

  calls ``wmflatstress_fort_1``, which has no ``tan_vect`` and in which
  ``if (present(tan_vect)) tan_vect = tan_vect_loc`` is gone. The copy stands
  right after the procedure. It is made only where nothing names an absent
  dummy once the branches are folded.
* A RETURN that leaves before the end becomes the end of a branch whose ELSE
  holds the statements that follow. That is done where it is exact: each
  RETURN is the last statement of an IF branch, or a one-line IF, outside
  loops, and what follows is needed in one branch only.
* A local pointer that the first statements of a loop's body point at the
  element the loop variable selects, ``p => points(i)``, and that is used
  only for its fields, is replaced by that element: ``p%ustar`` becomes
  ``points(i)%ustar``. That is done in the selected procedures as well.
* A SELECT CASE on a variable, or on a component of one, becomes an IF
  construct with one condition per CASE and the CASE DEFAULT as its ELSE, in
  these procedures and in the selected ones.
* An ASSOCIATE construct that only names variables (an array, an element, a
  component, none of which its statements can change the place of) is
  written out: its statements name the variables themselves (see
  ``associations.write_out_association``). That is done in the selected procedures as
  well.
* A counted loop that an EXIT or a CYCLE leaves becomes one that runs every
  iteration to its end: ``if (c) cycle`` becomes ``if (.not. (c)) then``
  around the statements that follow; an EXIT clears a flag that guards the
  whole body, set before the loop; and one at the end of a branch of an IF
  construct clears a flag that guards what follows the construct. That is
  done in the selected procedures as well, where each EXIT or CYCLE stands
  in the loop's body itself or ends such a branch, and for an EXIT where
  nothing reads the loop variable after the loop: it is then what the loop
  counts to.
* An assignment to a whole small array of rank two or more, such as
  ``g = real(grads, wide)`` for two 3 by 3 matrices, becomes the assignments
  of its elements. That is
  done where the procedure itself declares every variable of the statement,
  the arrays with the same constant bounds, and the right side is made of
  operators and elemental intrinsic functions: each element then depends on
  the elements at its own place only. In a selected procedure it is done
  inside loops; an array assignment outside them becomes a loop nest (see
  ``array_statements``).
* A loop without control that counts its iterations up to a cap, such as an
  iteration to convergence that gives up after fifty tries, becomes its body,
  for the first iteration, which always runs, followed by a counted loop over
  the others, whose body runs while a flag says the loop has not been left;
  each EXIT clears the flag and the statements after it are guarded by it.
  The two run the same statements in the same order.

The calls followed are those in the selected procedures and in the procedures
they call; the selected procedures themselves keep their statements. What
cannot be rewritten stays as it is, with the reason in its record.

``prepare_helpers`` follows the calls inside one source: a name is the
procedure of the caller, of its hosts or of its module.
``prepare_helpers_across`` follows them through the sources of a project as
well, where a name reaches the caller from the module that defines the
procedure, through a USE statement of the caller, of its hosts or of its
module, with a rename or without.
A CALL statement that leaves out optional arguments of such a
procedure calls its version too: the module declares the version PUBLIC and
the caller names it in a USE statement of its own. A reference to such a
function is followed, and keeps the arguments it has; a name that a module
passes on from another, and a generic name, are not followed. A procedure
that is selected itself gets no version for a caller of another source: its
loop nests are entries under its own name, which is the one name that the
edits of a description know it by.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    find_statement_of,
    kind_of,
    list_children,
    parse_fortran,
    parse_fortran_once,
    read_designator,
    read_item_span,
    walk_ancestors,
)
from compiler.resident.editing import (
    INDENT,
    Edit,
    Prefix,
    apply_edits,
    change_outside_literals,
    compile_name_pattern,
    read_code,
    read_comment,
    read_indent,
)
from compiler.resident.procedures import (
    LOOP,
    SMALL_ARRAY_ELEMENTS,
    Loop,
    Procedure,
    Selected,
    TypeDeclaration,
    collect_escaping_names,
    declare,
    find_called,
    find_line_span,
    list_dummy_names,
    list_procedures,
    list_type_declarations,
    read_constant_bounds,
    read_declarations,
    read_entity_name,
    read_heading,
    read_line_span,
)

from .associations import write_out_association
from .element_versions import (
    HandedElement,
    list_handed_elements,
    write_calls_of_version,
    write_element_version,
)
from .names import (
    ELEMENTAL,
    MODULE_LINE,
    Import,
    Modules,
    Names,
    Unchanged,
    list_brought_from,
    list_subscripts,
    read_imports,
)
from .specialize import Decider, Folder

_PRESENT = re.compile(r"(?i)\bpresent\s*\(\s*([a-z]\w*)\s*\)")
_INTEGER = re.compile(r"-?\d+")

# Each rewrite takes one step per round; a procedure has few of them.
_ROUNDS = 64

# How the numbers are found in a text that the flags and counters of rewritten
# loops carry, and those of the flags that say a RETURN was reached: a rewrite
# takes the number after the greatest.
_LOOP_NAMES = re.compile(
    rf"(?i)\b(?:{Prefix.LOOP_GOES}|{Prefix.ITERATION_GOES}|{Prefix.LOOP_TRIP})(\d+)\b"
)
_LEFT_NAMES = re.compile(rf"(?i)\b{Prefix.RETURNED}(\d+)\b")

# How much of the name of a procedure a version of it keeps: a name is no longer
# than 63 characters.
_BASE_LENGTH = 50


class VersionRecord(TypedDict):
    """
    A call that leaves out optional arguments: the ``version`` it calls now, or
    the ``reason`` it stays.
    """

    caller: str
    callee: str
    line: int
    absent: list[str]
    reason: NotRequired[str]
    version: NotRequired[str]


class ElementVersionRecord(TypedDict):
    """
    A call that hands elements of arrays of derived type: the ``version`` it
    calls now, or the ``reason`` it stays (see ``element_versions``).
    """

    caller: str
    callee: str
    line: int

    # The array whose element each dummy argument takes: ``{"p": "points"}``.
    handed: dict[str, str]

    reason: NotRequired[str]
    version: NotRequired[str]


class RewriteRecord(TypedDict):
    """
    A rewrite of a procedure (``pointer``, ``cases``, ``associate``, ``left``,
    ``elements``, ``returns`` or ``loop``), or the ``reason`` it has none.
    """

    procedure: str
    pointer: NotRequired[int]
    associate: NotRequired[int]
    cases: NotRequired[int]
    left: NotRequired[int]
    elements: NotRequired[int]
    returns: NotRequired[bool]
    loop: NotRequired[int]
    reason: NotRequired[str]


HelperRecord = VersionRecord | ElementVersionRecord | RewriteRecord


class _Literals(Decider):
    """
    Decides conditions made of the logical constants that ``present`` became.
    """

    def decide_atom(self, node: Base) -> bool | None:
        return (
            str(node.items[0]).upper() == ".TRUE."
            if kind_of(node) == "Logical_Literal_Constant"
            else None
        )


def _list_optional_dummies(scope: Procedure) -> tuple[list[str], set[str]]:
    """
    List the dummy arguments of a procedure, in order, and those of them that
    are OPTIONAL.

    For ``subroutine s(a, b)`` with ``real, optional :: b``: ``["a", "b"]`` and
    ``{"b"}``. The names are in lower case.
    """
    heading = read_heading(scope.node)

    # The procedure's name: the names of its dummies are of its class.
    own_name: Base = heading.items[1]

    dummies = (
        [str(name).lower() for name in walk(heading.items[2], type(own_name))]
        if len(heading.items) > 2 and heading.items[2] is not None
        else []
    )
    optional = {
        read_entity_name(entity)
        for declaration in list_type_declarations(scope.node)
        if "OPTIONAL" in map(str.upper, declaration.attributes)
        for entity in declaration.entities
    }
    optional |= {
        str(name).lower()
        for statement in list_children(
            find_part(scope.node, "Specification_Part")
        )
        if kind_of(statement) == "Optional_Stmt"
        for name in walk(statement, type(own_name))
    }
    return dummies, optional & set(dummies)


def _find_given_dummies(call: Base, dummies: Sequence[str]) -> set[str] | None:
    """
    Find the dummy arguments that a call gives an actual argument to.

    ``dummies`` are those of the procedure called, in order. For
    ``call s(x, c=z)`` and the dummies ``a``, ``b`` and ``c``: ``{"a", "c"}``.

    Returns None for an association that is not plain: an argument without a
    keyword after one with a keyword, more arguments than dummies, or a
    keyword that is no dummy.
    """
    arguments = (
        list(getattr(call.items[1], "items", ()))
        if call.items[1] is not None
        else []
    )
    given: set[str] = set()
    keywords = False
    for position, argument in enumerate(arguments):
        if kind_of(argument) in {"Actual_Arg_Spec", "Component_Spec"}:
            keywords = True
            given.add(str(argument.items[0]).lower())
        elif keywords or position >= len(dummies):
            return None
        else:
            given.add(dummies[position])
    return given if given <= set(dummies) else None


def _copy(
    scope: Procedure,
    lines: list[str],
    name: str,
    absent: frozenset[str],
    optional: set[str],
) -> list[str] | None:
    """
    Write the text of a procedure as a version without ``absent``, called
    ``name``.

    ``absent`` are the optional dummy arguments that the version leaves out,
    ``optional`` all the optional ones of the procedure, and ``lines`` the
    lines of its source. In the version no dummy is OPTIONAL, ``present`` of
    each optional dummy is the constant it is there, and the branches those
    constants decide are folded away.

    Returns None where that is not exact: the header is not found on its
    lines, or the statements name an absent dummy once the branches are
    folded.
    """
    _first, last = read_line_span(scope.node)
    heading = read_heading(scope.node)
    head_first, head_last = read_line_span(heading)
    original = str(heading.items[1])
    text = "".join(lines[head_first - 1 : head_last])
    pattern = re.compile(
        r"(?is)(\b(?:subroutine|function)\s+)"
        + re.escape(original)
        + r"(\s*\()([^)]*)(\))"
    )
    match = pattern.search(text)
    if match is None:
        return None

    kept = [
        item.strip()
        for item in match.group(3).replace("&", " ").split(",")
        if item.strip() and item.strip().lower() not in absent
    ]
    header = (
        text[: match.start()]
        + match.group(1)
        + name
        + match.group(2)
        + ", ".join(kept)
        + match.group(4)
        + text[match.end() :]
    )
    output = [header if header.endswith("\n") else header + "\n"]

    covered = head_last
    for statement in list_children(find_part(scope.node, "Specification_Part")):
        span = (
            find_line_span(statement)
            if kind_of(statement) != "Comment"
            else None
        )
        if span is None:
            continue

        output += lines[covered : span[0] - 1]
        covered = span[1]
        if kind_of(statement) == "Optional_Stmt":
            continue

        declaration = (
            TypeDeclaration.read(statement)
            if kind_of(statement) == "Type_Declaration_Stmt"
            else None
        )
        if declaration is None or not declaration.split(absent | optional)[1]:
            output += lines[span[0] - 1 : span[1]]
            continue

        entities = declaration.split(absent)[0]
        if entities:
            output.append(
                declaration.write_line(
                    read_indent(lines[span[0] - 1]),
                    entities,
                    [
                        item
                        for item in declaration.attributes
                        if item.upper() != "OPTIONAL"
                    ],
                )
            )

    # The statements, with present() of each dummy the constant it is here, and
    # what that decides folded away.
    execution = find_part(scope.node, "Execution_Part")
    rest = lines[covered:last]
    if execution is not None:
        start, stop = read_line_span(execution)
        body = [
            _PRESENT.sub(
                lambda found: (
                    (
                        ".false."
                        if found.group(1).lower() in absent
                        else ".true."
                    )
                    if found.group(1).lower() in optional
                    else found.group(0)
                ),
                line,
            )
            for line in lines[start - 1 : stop]
        ]
        wrapped = parse_fortran_once(
            "subroutine fort_fold\n" + "".join(body) + "end subroutine\n"
        )
        folded_execution = find_part(
            next(
                node
                for node in walk(wrapped)
                if kind_of(node) == "Subroutine_Subprogram"
            ),
            "Execution_Part",
        )
        folded = (
            Folder(["\n", *body], _Literals(), one_line=True).fold(
                list(folded_execution.content)
            )
            if folded_execution is not None
            else []
        )
        rest = [*lines[covered : start - 1], *folded, *lines[stop:last]]

    ending = rest[-1]
    rest[-1] = re.sub(
        r"(?i)(\bend\s*(?:subroutine|function)\s+)"
        + re.escape(original)
        + r"\b",
        lambda found: found.group(1) + name,
        ending,
    )
    output += rest

    if kind_of(heading) == "Function_Stmt" and not re.search(
        r"(?i)\bresult\s*\(", header
    ):
        # The result goes by the function's name: in the copy, by the copy's.
        own = compile_name_pattern(original)
        output[1:] = [
            own.sub(name, read_code(line)) + read_comment(line) + "\n"
            for line in output[1:]
        ]

    used = compile_name_pattern(sorted(absent))
    if any(used.search(read_code(line)) for line in output[1:]):
        return None
    return output


def _count_returns(node: Base) -> int:
    return sum(1 for item in walk(node) if kind_of(item) == "Return_Stmt")


def _read_branches(
    construct: Base,
) -> tuple[list[tuple[Base, list[Base]]], Base]:
    """
    Read the parts of an IF construct.

    Returns its branches and its END IF statement. A branch is the statement
    that opens it (IF, ELSE IF or ELSE) and the statements of its body,
    without the comments.
    """
    branches: list[tuple[Base, list[Base]]] = []
    end: Base | None = None
    for item in construct.content:
        if kind_of(item) in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}:
            branches.append((item, []))
        elif kind_of(item) == "End_If_Stmt":
            end = item
        elif branches and kind_of(item) != "Comment":
            branches[-1][1].append(item)
    if end is None:
        raise ValueError("An IF construct without END IF")
    return branches, end


def _take_out_return(
    statements: Sequence[Base], lines: list[str]
) -> Edit | str | None:
    """
    Build one edit that takes a RETURN out of a statement list that ends where
    the procedure does.

    Returns None where the list has no RETURN, and a string with the reason
    where a RETURN stands where it cannot be taken out.

    A RETURN among the statements goes with all that follows it. Where an IF
    statement returns:

        if (done) return
        x = 1

    becomes

        if (.not. (done)) then
        x = 1
        end if

    A RETURN that ends a branch of an IF construct goes, and the statements
    that follow the construct move to the end of its one other branch, or
    into a new ELSE.
    """
    # A directive after the last statement goes with what precedes it: it may
    # close a region that opened among the statements.
    # Other comment lines there stay where they are.
    closing = [
        item
        for item in statements[
            max(
                (
                    position
                    for position, item in enumerate(statements)
                    if kind_of(item) != "Comment"
                ),
                default=-1,
            )
            + 1 :
        ]
        if str(item).lstrip().startswith("!$")
    ]

    statements = [item for item in statements if kind_of(item) != "Comment"]
    for position, statement in enumerate(statements):
        if not _count_returns(statement):
            continue

        last = position == len(statements) - 1
        first_line, last_line = read_line_span(statement)
        final = max(
            [
                read_line_span(statements[-1])[1],
                *(read_item_span(item)[1] for item in closing),
            ]
        )

        if kind_of(statement) == "Return_Stmt":
            # Nothing after it runs: it and what follows go.
            return Edit(first_line, read_line_span(statements[-1])[1], [])

        if kind_of(statement) == "If_Construct":
            branches, end = _read_branches(statement)
            if last:
                # Each branch ends where the procedure does.
                for _header, body in branches:
                    edit = _take_out_return(body, lines)
                    if edit is not None:
                        return edit
                return "a RETURN in a branch cannot be taken out"

            returning: list[tuple[Base, list[Base]]] = []
            staying: list[tuple[Base, list[Base]]] = []
            for header, body in branches:
                if (
                    not _count_returns(header)
                    and body
                    and kind_of(body[-1]) == "Return_Stmt"
                    and _count_returns_among(body) == 1
                ):
                    returning.append((header, body))
                elif _count_returns_among(body):
                    return "a RETURN inside a branch is not its last statement"
                else:
                    staying.append((header, body))

            explicit_else = any(
                kind_of(header) == "Else_Stmt" for header, _ in branches
            )
            if len(staying) + (not explicit_else) != 1:
                return "the statements after an early RETURN would be needed in two branches"

            rest = lines[last_line:final]
            replacement: list[str] = []
            cursor = first_line
            ending = read_line_span(end)[0]
            for header, body in branches:
                if (header, body) in returning:
                    stop = read_line_span(body[-1])
                    replacement += lines[cursor - 1 : stop[0] - 1]
                    cursor = stop[1] + 1
                elif (header, body) in staying:
                    following = next(
                        (
                            read_line_span(other)[0]
                            for other, _ in branches
                            if read_line_span(other)[0]
                            > read_line_span(header)[0]
                        ),
                        ending,
                    )
                    replacement += lines[cursor - 1 : following - 1] + rest
                    cursor = following

            if not explicit_else:
                indent = read_indent(lines[ending - 1])
                replacement += (
                    lines[cursor - 1 : ending - 1] + [indent + "else\n"] + rest
                )
                cursor = ending

            replacement += lines[cursor - 1 : last_line]
            return Edit(first_line, final, replacement)

        if (
            kind_of(statement) == "If_Stmt"
            and kind_of(statement.items[1]) == "Return_Stmt"
        ):
            indent = read_indent(lines[first_line - 1])
            rest = lines[last_line:final]
            return Edit(
                first_line,
                final,
                [
                    f"{indent}if (.not. ({statement.items[0]})) then\n",
                    *rest,
                    f"{indent}end if\n",
                ],
            )

        return "a RETURN inside a loop or another construct cannot be taken out"
    return None


def _flag_returns(
    statements: Sequence[Base], lines: list[str], flag: str
) -> list[str] | None:
    """
    Write the lines of ``statements`` with each RETURN setting ``flag``, and
    what may follow one guarded by it.

    For the flag ``fort_left_1``:

        if (done) return
        x = 1

    becomes

        if (done) fort_left_1 = .true.
        if (.not. fort_left_1) then
        x = 1
        end if

    Returns None where a RETURN stands in a loop or in another construct than
    IF.
    """
    output: list[str] = []
    statements = [item for item in statements if kind_of(item) != "Comment"]
    for position, statement in enumerate(statements):
        first, last = read_line_span(statement)
        indent = read_indent(lines[first - 1])
        if not _count_returns(statement):
            output += lines[first - 1 : last]
            continue

        if kind_of(statement) == "Return_Stmt":
            # Nothing after it in this list runs.
            return output + [f"{indent}{flag} = .true.\n"]

        if (
            kind_of(statement) == "If_Stmt"
            and kind_of(statement.items[1]) == "Return_Stmt"
        ):
            output.append(
                f"{indent}if ({statement.items[0]}) {flag} = .true.\n"
            )
        elif kind_of(statement) == "If_Construct":
            branches, end = _read_branches(statement)
            for header, body in branches:
                inner = _flag_returns(body, lines, flag)
                if inner is None:
                    return None
                output += (
                    lines[
                        read_line_span(header)[0] - 1 : read_line_span(header)[
                            1
                        ]
                    ]
                    + inner
                )
            output += lines[read_line_span(end)[0] - 1 : read_line_span(end)[1]]
        else:
            return None

        if position < len(statements) - 1:
            rest = _flag_returns(statements[position + 1 :], lines, flag)
            if rest is None:
                return None

            return output + [
                f"{indent}if (.not. {flag}) then\n",
                *rest,
                f"{indent}end if\n",
            ]
    return output


def _count_returns_among(statements: Iterable[Base]) -> int:
    return sum(_count_returns(item) for item in statements)


# What a comparison of a counter with a number adds to the number: the counter
# at which ``i > 50`` is first true is 51.
_RELATION = {">=": 0, ".GE.": 0, ">": 1, ".GT.": 1, "==": 0, ".EQ.": 0}


def _list_exits(nodes: Iterable[object]) -> list[Base]:
    """
    List the EXIT statements among ``nodes`` and inside them that leave the
    loop around them (see ``_list_leaves``).
    """
    return [
        leave for leave in _list_leaves(nodes) if kind_of(leave) == "Exit_Stmt"
    ]


def _find_trip_bound(
    statements: Sequence[Base], loop: Base, body: Sequence[Base]
) -> int | None:
    """
    Find how many iterations a loop without control can make at most.

    ``loop`` is one of ``statements``, and ``body`` are its statements. For

        i = 0
        do
            i = i + 1
            call step(x)
            if (i >= 50) exit
        end do

    it is 50.

    Returns None if that is not known. It is known where the loop counts: its
    body adds one to an INTEGER variable at the top level, the last statement
    before the loop that sets that variable sets it to a constant, and a
    statement at the top level of the body, after the addition, leaves the
    loop once the variable reaches a constant.
    """
    before = [
        item
        for item in statements[: statements.index(loop)]
        if kind_of(item) != "Comment"
    ]
    for increment in body:
        if (
            kind_of(increment) != "Assignment_Stmt"
            or kind_of(increment.items[0]) != "Name"
        ):
            continue

        counter = str(increment.items[0]).lower()
        if str(increment.items[2]).replace(" ", "").lower() not in {
            f"{counter}+1",
            f"1+{counter}",
        }:
            continue

        if (
            sum(
                1
                for item in walk(body)
                if kind_of(item) == "Assignment_Stmt"
                and str(item.items[0]).lower() == counter
            )
            != 1
        ):
            continue

        setting = [
            item
            for item in before
            if any(
                kind_of(node) == "Assignment_Stmt"
                and str(node.items[0]).lower() == counter
                for node in walk(item)
            )
        ]
        if (
            not setting
            or kind_of(setting[-1]) != "Assignment_Stmt"
            or any(
                kind_of(node) == "Call_Stmt"
                for item in before[before.index(setting[-1]) :]
                for node in walk(item)
            )
        ):
            continue

        start = str(setting[-1].items[2]).replace(" ", "")
        if not _INTEGER.fullmatch(start):
            continue

        for item in body[body.index(increment) + 1 :]:
            condition = None
            if (
                kind_of(item) == "If_Stmt"
                and kind_of(item.items[1]) == "Exit_Stmt"
            ):
                condition = item.items[0]
            elif kind_of(item) == "If_Construct":
                branches, _end = _read_branches(item)
                if (
                    len(branches) == 1
                    and branches[0][1]
                    and kind_of(branches[0][1][-1]) == "Exit_Stmt"
                ):
                    condition = branches[0][0].items[0]

            cap = (
                _find_cap(condition, counter) if condition is not None else None
            )
            if cap is not None:
                trips = cap - int(start)
                return trips if trips >= 1 else None
    return None


def _find_cap(condition: Base, counter: str) -> int | None:
    """
    Find the value of ``counter`` at which ``condition`` is surely true.

    For the counter ``i``, it is 50 for ``i >= 50`` and for
    ``i >= 50 .or. x > 1``, and 51 for ``i > 50``. Returns None where the
    condition compares the counter with no number.
    """
    while kind_of(condition) == "Parenthesis":
        condition = condition.items[1]

    if (
        kind_of(condition) in {"Or_Operand", "Equiv_Operand"}
        and str(condition.items[1]).upper() == ".OR."
    ):
        found = [
            _find_cap(side, counter)
            for side in (condition.items[0], condition.items[2])
        ]
        found = [value for value in found if value is not None]
        return min(found) if found else None

    if (
        kind_of(condition) == "Level_4_Expr"
        and str(condition.items[0]).lower() == counter
        and str(condition.items[1]).upper() in _RELATION
        and _INTEGER.fullmatch(str(condition.items[2]).replace(" ", ""))
    ):
        return (
            int(str(condition.items[2]))
            + _RELATION[str(condition.items[1]).upper()]
        )
    return None


class _Capped(NamedTuple):
    """
    The edit that writes a loop without control as a counted loop, and the flag
    and the counter it uses.
    """

    edit: Edit
    flag: str
    trip: str


def _write_counted_loop(
    statements: Sequence[Base], lines: Sequence[str], number: int
) -> _Capped | str | None:
    """
    Build one edit that writes a loop without control, which counts its
    iterations up to a cap, as a counted loop.

    The first such loop among ``statements`` and inside them is written.
    ``number`` is what the names of its flag and of its counter end with.
    With the number 1, a loop that makes at most 50 iterations (see
    ``_find_trip_bound``)

        do
            i = i + 1
            call step(x)
            if (i >= 50) exit
        end do

    becomes

        fort_go_1 = .true.
            i = i + 1
            call step(x)
            if (i >= 50) fort_go_1 = .false.
        do fort_trip_1 = 2, 50
          if (fort_go_1) then
            i = i + 1
            call step(x)
            if (i >= 50) fort_go_1 = .false.
          end if
        end do

    Returns None where there is no loop without control, and a string with
    the reason where one cannot be written so.
    """
    for statement in statements:
        if kind_of(statement) not in {"If_Construct", LOOP}:
            continue

        if kind_of(statement) == "If_Construct":
            for _header, body in _read_branches(statement)[0]:
                edit = _write_counted_loop(body, lines, number)
                if edit is not None:
                    return edit
            continue

        opening, inside = Loop(statement).statement, Loop(statement).list_body()
        if opening.items[1] is not None:
            edit = _write_counted_loop(inside, lines, number)
            if edit is not None:
                return edit
            continue

        body = inside
        trips = _find_trip_bound(statements, statement, body)
        if trips is None or any(
            kind_of(item) in {"Cycle_Stmt", "Goto_Stmt", "Return_Stmt"}
            for item in walk(statement)
        ):
            return "a loop without control whose iterations are not counted"

        flag, trip = (
            f"{Prefix.LOOP_GOES}{number}",
            f"{Prefix.LOOP_TRIP}{number}",
        )
        indent = read_indent(lines[read_line_span(opening)[0] - 1])

        # The body with each EXIT clearing the flag, and what follows one
        # guarded by the flag.
        inner: list[str] = []
        open_guards = 0
        for position, item in enumerate(body):
            first, last = read_line_span(item)
            text = lines[first - 1 : last]
            leaves = _list_exits([item])
            if leaves:
                if kind_of(item) == "Exit_Stmt":
                    text = [f"{indent}    {flag} = .false.\n"]
                elif (
                    kind_of(item) == "If_Stmt"
                    and kind_of(item.items[1]) == "Exit_Stmt"
                ):
                    text = [
                        f"{indent}    if ({item.items[0]}) {flag} = .false.\n"
                    ]
                elif kind_of(item) == "If_Construct" and all(
                    not _list_exits(body_part)
                    or (
                        kind_of(body_part[-1]) == "Exit_Stmt"
                        and len(_list_exits(body_part)) == 1
                    )
                    for _header, body_part in _read_branches(item)[0]
                ):
                    text = list(text)
                    for leave in leaves:
                        line = read_line_span(leave)[0] - first
                        text[line] = re.sub(
                            r"(?i)\bexit\b",
                            f"{flag} = .false.",
                            text[line],
                            count=1,
                        )
                else:
                    return "an EXIT that is not the last statement of a branch"

            inner += text
            if leaves and position < len(body) - 1:
                inner.append(f"{indent}    if ({flag}) then\n")
                open_guards += 1
        inner += [f"{indent}    end if\n"] * open_guards

        # The first iteration always runs: written ahead of the loop, what it
        # sets is set after the loop too.
        replacement = [f"{indent}{flag} = .true.\n", *inner]
        if trips > 1:
            replacement += [
                f"{indent}do {trip} = 2, {trips}\n",
                f"{indent}  if ({flag}) then\n",
                *inner,
                f"{indent}  end if\n",
                f"{indent}end do\n",
            ]
        return _Capped(
            Edit(*read_line_span(statement), replacement), flag, trip
        )
    return None


# The kinds of nodes that an expression which works element by element is made
# of, besides names and references: arithmetic operators, parentheses, numbers,
# and the names and argument lists of intrinsic functions.
_OPERATIONS = {
    "Level_2_Expr",
    "Level_2_Unary_Expr",
    "Add_Operand",
    "Mult_Operand",
    "Parenthesis",
    "Level_3_Expr",
    "Actual_Arg_Spec_List",
    "Actual_Arg_Spec",
    "Real_Literal_Constant",
    "Int_Literal_Constant",
    "Signed_Real_Literal_Constant",
    "Signed_Int_Literal_Constant",
    "Intrinsic_Name",
}


def _subscript_arrays(
    value: object, arrays: Collection[str], subscripts: str
) -> object:
    """
    Write an expression of whole arrays as the expression of their elements at
    ``subscripts``.

    For the arrays ``a`` and ``b`` and the subscripts ``2,1``, ``2 * b``
    becomes ``2 * b(2, 1)``. ``value`` is a node of the parse tree, or the
    items of one, and is not changed itself. A reference that has subscripts
    already stays as it is.
    """
    if isinstance(value, (tuple, list)):
        return type(value)(
            _subscript_arrays(part, arrays, subscripts) for part in value
        )

    if not isinstance(value, Base):
        return value

    if kind_of(value) == "Name":
        return (
            Fortran2003.Part_Ref(f"{value}({subscripts})")
            if str(value).lower() in arrays
            else value
        )

    if kind_of(value) == "Part_Ref":
        return value

    result = copy.copy(value)
    if hasattr(value, "items"):
        result.items = _subscript_arrays(value.items, arrays, subscripts)
    return result


# Intrinsic functions whose second argument is the kind of the result.
_CONVERSIONS = frozenset(
    {"real", "int", "nint", "floor", "ceiling", "aint", "anint"}
)


def _write_element_assignments(
    scope: Procedure, lines: Sequence[str], inside_loops: bool
) -> Edit | None:
    """
    Build one edit that writes the assignment of a small array of rank two or
    more as those of its elements.

    For ``real :: a(2,2), b(2,2)``, the statement ``a = 2 * b`` becomes

        a(1, 1) = 2 * b(1, 1)
        a(2, 1) = 2 * b(2, 1)
        a(1, 2) = 2 * b(1, 2)
        a(2, 2) = 2 * b(2, 2)

    With ``inside_loops`` only an assignment inside a loop is written so.
    Returns None where the procedure has no such assignment (see the
    module's description for what it takes).
    """
    execution = find_part(scope.node, "Execution_Part")
    if execution is None:
        return None

    declared = read_declarations(scope.node)
    shapes = {
        name: bounds
        for name, item in declared.items()
        if item.bounds is not None
        and (bounds := read_constant_bounds(item.bounds)) is not None
    }
    scalars = {name for name, item in declared.items() if item.bounds is None}

    def is_elemental(
        value: object, bounds: tuple[tuple[int, int], ...]
    ) -> bool:
        """
        Check whether an expression gives each element from scalars and the
        elements at its own place.

        ``bounds`` are the constant bounds of the array assigned to, which
        every whole array in the expression must have.
        """
        if isinstance(value, (tuple, list)):
            return all(is_elemental(part, bounds) for part in value)

        if not isinstance(value, Base):
            return True

        kind = kind_of(value)
        if kind == "Name":
            return (
                str(value).lower() in scalars
                or shapes.get(str(value).lower()) == bounds
            )

        if kind == "Intrinsic_Function_Reference":
            function = str(value.items[0]).lower()
            arguments = (
                list(list_children(value.items[1]))
                if value.items[1] is not None
                else []
            )
            if (
                function in _CONVERSIONS
                and len(arguments) == 2
                and kind_of(arguments[1]) != "Actual_Arg_Spec"
            ):
                # The kind converted to is a constant wherever it is declared:
                # in a host or a module too.
                arguments = arguments[:1]
            return function in ELEMENTAL and is_elemental(arguments, bounds)

        if kind == "Part_Ref":
            # One element of an array the procedure declares, at scalar
            # subscripts: a scalar.
            array = declared.get(str(value.items[0]).lower())
            return (
                array is not None
                and array.bounds is not None
                and all(
                    kind_of(subscript) != "Subscript_Triplet"
                    and is_elemental(subscript, ())
                    for subscript in (
                        list_children(value.items[1])
                        if kind_of(value.items[1]) == "Section_Subscript_List"
                        else (value.items[1],)
                    )
                )
            )

        return kind in _OPERATIONS and is_elemental(
            getattr(value, "items", ()), bounds
        )

    for statement in walk(execution, Fortran2003.Assignment_Stmt):
        target, _operator, value = statement.items
        bounds = (
            shapes.get(str(target).lower())
            if kind_of(target) == "Name"
            else None
        )

        # A statement of its own, on lines of its own.
        if (
            bounds is None
            or len(bounds) < 2
            or getattr(statement, "item", None) is None
        ):
            continue

        extents = [upper - lower + 1 for lower, upper in bounds]
        if not 1 <= math.prod(
            extents
        ) <= SMALL_ARRAY_ELEMENTS or not is_elemental(value, bounds):
            continue

        # One element of the array itself would be read after it was assigned.
        if any(
            str(reference.items[0]).lower() == str(target).lower()
            for reference in walk(value, Fortran2003.Part_Ref)
        ):
            continue

        if inside_loops and not any(
            kind_of(above) in _LOOPS for above in walk_ancestors(statement)
        ):
            continue

        first, last = read_item_span(statement)
        code = [read_code(line) for line in lines[first - 1 : last]]
        if any(";" in line for line in code) or not code[
            0
        ].lstrip().lower().startswith(str(target).lower()):
            continue

        margin = read_indent(lines[first - 1])
        arrays = set(shapes)
        places = product(
            *(range(lower, upper + 1) for lower, upper in reversed(bounds))
        )
        return Edit(
            first,
            last,
            [
                f"{margin}{_subscript_arrays(target, arrays, place)} = {_subscript_arrays(value, arrays, place)}\n"
                for place in (
                    ",".join(map(str, reversed(item))) for item in places
                )
            ],
        )
    return None


_LEAVES = {"Exit_Stmt", "Cycle_Stmt"}
_LOOPS = frozenset({LOOP, "Block_Label_Do_Construct"})


def _list_leaves(nodes: Iterable[object]) -> list[Base]:
    """
    List the EXIT and CYCLE statements among ``nodes`` and inside them that
    belong to the loop around them.

    Those inside a loop among ``nodes`` belong to that loop, and are not
    listed.
    """
    found: list[Base] = []
    for node in nodes:
        if not isinstance(node, Base) or kind_of(node) in _LOOPS:
            continue

        if kind_of(node) in _LEAVES:
            found.append(node)
        else:
            found += _list_leaves(
                getattr(node, "content", None)
                or getattr(node, "items", None)
                or ()
            )
    return found


def _is_read_outside(procedure: Base, loop: Base, variable: str) -> bool:
    """
    Check whether anything outside ``loop`` may read ``variable`` as the loop
    leaves it.

    Nothing does where every other mention of it stands in a loop that counts
    with it, which sets it first.
    """
    for name in walk(procedure, Fortran2003.Name):
        if str(name).lower() != variable:
            continue

        node: Base | None = name
        while (
            node is not None
            and node is not loop
            and not (kind_of(node) == LOOP and Loop(node).variable == variable)
        ):
            node = node.parent

        if node is None and kind_of(name.parent) not in {
            "Entity_Decl",
            "Entity_Decl_List",
        }:
            return True
    return False


class _Left(NamedTuple):
    """
    The edit that writes a loop which EXIT or CYCLE leave as one that runs to
    its end, and the flags it uses.
    """

    edit: Edit
    flags: list[str]


def _write_left_loop(
    procedure: Base,
    statements: Sequence[Base],
    lines: Sequence[str],
    number: int,
) -> _Left | None:
    """
    Build one edit that writes a counted loop which EXIT or CYCLE leave as one
    that runs to its end.

    ``statements`` are searched for such a loop, the innermost first, and
    ``number`` is what the names of its flags end with. The loop

        do k = 1, n
          c = c + 1
          if (k > 3) cycle
          a(k) = 0
        end do

    becomes

        do k = 1, n
          c = c + 1
          if (.not. (k > 3)) then
          a(k) = 0
          end if
        end do

    Returns the edit and the flags it uses, or None where there is no such
    loop. A loop that cannot be written so is left as it is.
    """
    for statement in statements:
        if kind_of(statement) == "If_Construct":
            for _header, part in _read_branches(statement)[0]:
                edit = _write_left_loop(procedure, part, lines, number)
                if edit is not None:
                    return edit

        if kind_of(statement) != LOOP:
            continue

        opening, closing = Loop(statement).statement, statement.content[-1]
        inside = Loop(statement).list_body(comments=True)
        edit = _write_left_loop(
            procedure,
            [item for item in inside if kind_of(item) != "Comment"],
            lines,
            number,
        )
        if edit is not None:
            return edit

        leaves = _list_leaves(inside)
        variable = Loop(statement).variable

        # A leave that names its construct may leave another loop than this one.
        if (
            not leaves
            or variable is None
            or kind_of(closing) != "End_Do_Stmt"
            or any(leave.items[1] is not None for leave in leaves)
        ):
            continue

        exits = any(kind_of(leave) == "Exit_Stmt" for leave in leaves)
        if exits and _is_read_outside(procedure, statement, variable):
            continue

        go, on = (
            f"{Prefix.LOOP_GOES}{number}",
            f"{Prefix.ITERATION_GOES}{number}",
        )
        first = read_line_span(opening)[0]
        margin = read_indent(lines[first - 1]) + INDENT
        used: list[str] = [go] if exits else []

        def write_rest(
            items: Sequence[Base],
            done: int,
            margin: str = margin,
            go: str = go,
            on: str = on,
            used: list[str] = used,
        ) -> list[str] | None:
            """
            Write the statements of the body from here on, with what follows a
            leave under its condition.

            ``done`` is the last line written already. The lines of a
            statement are written once: with a comment after it on its line,
            and with a statement that shares its line.

            Returns None, and the loop stays as it is, where a statement that
            leaves the loop shares its line with another, or stands where it
            cannot be taken out.
            """
            output: list[str] = []
            for position, item in enumerate(items):
                kind = kind_of(item)
                start, stop = (
                    read_item_span(item)
                    if kind == "Comment"
                    else read_line_span(item)
                )
                own = _list_leaves([item])
                if start <= done:
                    if own:
                        return None
                    continue

                text = list(lines[start - 1 : stop])
                if not own:
                    output += text
                    done = stop
                    continue

                if any(
                    kind_of(other) != "Comment"
                    and read_line_span(other)[0] <= stop
                    for other in items[position + 1 :]
                ):
                    return None

                if kind in _LEAVES:
                    # Nothing after it runs in this iteration.
                    return output + (
                        [f"{margin}{go} = .false.\n"]
                        if kind == "Exit_Stmt"
                        else []
                    )

                rest = write_rest(items[position + 1 :], stop)
                if rest is None:
                    return None

                follows = any(
                    kind_of(other) != "Comment"
                    for other in items[position + 1 :]
                )
                if kind == "If_Stmt" and kind_of(item.items[1]) in _LEAVES:
                    if kind_of(item.items[1]) == "Exit_Stmt":
                        return output + [
                            f"{margin}if ({item.items[0]}) then\n",
                            f"{margin}  {go} = .false.\n",
                            *([f"{margin}else\n", *rest] if follows else rest),
                            f"{margin}end if\n",
                        ]

                    return output + (
                        [
                            f"{margin}if (.not. ({item.items[0]})) then\n",
                            *rest,
                            f"{margin}end if\n",
                        ]
                        if follows
                        else rest
                    )

                if kind != "If_Construct" or any(
                    _list_leaves(part)
                    and (
                        kind_of(part[-1]) not in _LEAVES
                        or len(_list_leaves(part)) != 1
                    )
                    for _header, part in _read_branches(item)[0]
                ):
                    return None

                for leave in own:
                    line = read_line_span(leave)[0] - start
                    word, cleared = (
                        ("exit", f"{on} = .false.; {go} = .false.")
                        if kind_of(leave) == "Exit_Stmt"
                        else ("cycle", f"{on} = .false.")
                    )
                    text[line] = re.sub(
                        rf"(?i)\b{word}\b", cleared, text[line], count=1
                    )

                if on not in used:
                    used.append(on)

                return output + [
                    f"{margin}{on} = .true.\n",
                    *text,
                    *(
                        [
                            f"{margin}if ({on}) then\n",
                            *rest,
                            f"{margin}end if\n",
                        ]
                        if follows
                        else rest
                    ),
                ]
            return output

        head, tail = read_line_span(opening), read_line_span(closing)
        body = write_rest(inside, head[1])
        if body is None:
            continue

        replacement = [
            *([f"{margin[:-2]}{go} = .true.\n"] if exits else []),
            *lines[head[0] - 1 : head[1]],
            *(
                [f"{margin}if ({go}) then\n", *body, f"{margin}end if\n"]
                if exits
                else body
            ),
            *lines[tail[0] - 1 : tail[1]],
        ]
        return _Left(Edit(head[0], tail[1], replacement), used)
    return None


def _find_reached(
    text: str, selected: Selected, also: Collection[str] = ()
) -> tuple[dict[str, Procedure], set[str]]:
    """
    Find the procedures of a text that its selected procedures reach by calls.

    ``also`` are procedures of the text that other sources reach: what they
    call is reached too. Returns the procedures of the text by qualified
    name, such as ``walls::flat_visc``, and the qualified names of those
    reached, the selected ones and those of ``also`` among them.
    """
    tree = parse_fortran(text)
    scopes = {scope.qualified: scope for scope in list_procedures(tree)}
    reached: set[str] = set()
    pending = [
        scope
        for name, scope in scopes.items()
        if name in selected or name in also
    ]
    while pending:
        scope = pending.pop()
        if scope.qualified in reached:
            continue

        reached.add(scope.qualified)
        execution = find_part(scope.node, "Execution_Part")
        for call in walk(execution) if execution is not None else ():
            # Calls, and references to functions of the source.
            if kind_of(call) in {
                "Call_Stmt",
                "Part_Ref",
                "Function_Reference",
                "Structure_Constructor",
            } and kind_of(call.items[0]) in {"Name", "Type_Name"}:
                callee = find_called(scope, str(call.items[0]).lower(), scopes)
                if callee is not None:
                    pending.append(callee)
    return scopes, reached


class _Versioning:
    """
    The versions of routines for calls that leave out optional arguments or
    hand elements of arrays of derived type, and the edits that add them.

    ``versions`` holds the name of each version made so far, by its routine and
    the dummies it is without, or, for a version that takes indices of
    elements, by its routine and ``dummy->array`` for each element (see
    ``element_versions``).
    """

    def __init__(
        self,
        lines: list[str],
        scopes: Mapping[str, Procedure],
        versions: dict[tuple[str, frozenset[str]], str],
    ) -> None:
        self.lines, self.scopes, self.versions = lines, scopes, versions
        self.edits: list[Edit] = []

    def ensure_version(
        self, callee: Procedure, absent: frozenset[str], optional: set[str]
    ) -> str:
        """
        Find the name of the version of ``callee`` without ``absent``, and make
        the version if it is not there yet.

        A new version is added right after the procedure, under the
        procedure's name with a number: ``flat_stress_fort_1`` for
        ``flat_stress``. ``optional`` are all the optional dummy arguments of
        ``callee``.

        Raises ``Unchanged`` where the statements name an absent dummy, and
        ValueError where what the absent dummies decide cannot be folded away
        (see ``specialize.Folder``).
        """
        key = (callee.qualified, absent)
        if key not in self.versions:
            name = self._find_free_name(callee)
            copy = _copy(callee, self.lines, name, absent, optional)
            if copy is None:
                raise Unchanged("the statements name an absent dummy")

            self._add(key, callee, name, copy)
        return self.versions[key]

    def ensure_element_version(
        self, callee: Procedure, handed: Sequence[HandedElement]
    ) -> str:
        """
        Find the name of the version of ``callee`` that takes the indices of
        the elements ``handed``, and make the version if it is not there yet.

        Raises ``Unchanged`` where such a version would not read what
        ``callee`` reads (see ``element_versions``).
        """
        key = (
            callee.qualified,
            frozenset(f"{item.dummy}->{item.array}" for item in handed),
        )
        if key not in self.versions:
            name = self._find_free_name(callee)
            self._add(
                key,
                callee,
                name,
                write_element_version(callee, self.lines, name, handed),
            )
        return self.versions[key]

    def _find_free_name(self, callee: Procedure) -> str:
        """
        Find a name for a new version: the routine's name with a number,
        ``flat_stress_fort_1`` for ``flat_stress``.
        """
        base = callee.qualified.rsplit("::", 1)[-1][:_BASE_LENGTH]
        taken = {item.rsplit("::", 1)[-1] for item in self.scopes} | set(
            self.versions.values()
        )
        number = 1
        while f"{base}{Prefix.VERSION}{number}" in taken:
            number += 1
        return f"{base}{Prefix.VERSION}{number}"

    def _add(
        self,
        key: tuple[str, frozenset[str]],
        callee: Procedure,
        name: str,
        copy: Sequence[str],
    ) -> None:
        """Add the version ``name`` right after its routine."""
        self.versions[key] = name
        self.edits.append(
            Edit.insert_after(read_line_span(callee.node)[1], ["\n", *copy])
        )


class _Reference(NamedTuple):
    """
    A reference to a function of the source: the function, and the optional
    dummies it leaves out, of all it has.
    """

    call: Base
    callee: Procedure
    absent: frozenset[str]
    optional: set[str]


def _make_optional_versions(
    text: str,
    selected: Selected,
    versions: dict[tuple[str, frozenset[str]], str],
    also: Collection[str] = (),
) -> tuple[str, list[VersionRecord]]:
    """
    Make one round of versions for the calls that leave out optional
    arguments.

    The calls are those in the procedures that ``selected`` and ``also``
    reach (see ``_find_reached``). ``versions`` holds the versions the text
    has already, and gets the new ones. Returns the new text and one record
    per call.
    """
    lines = text.splitlines(keepends=True)
    scopes, reached = _find_reached(text, selected, also)
    versioning = _Versioning(lines, scopes, versions)
    edits = versioning.edits
    records: list[VersionRecord] = []
    for qualified in sorted(reached):
        scope = scopes[qualified]
        execution = find_part(scope.node, "Execution_Part")

        # The references of each statement to functions that are given fewer
        # arguments than they take.
        references: dict[int, tuple[Base, list[_Reference]]] = {}
        for call in walk(execution) if execution is not None else ():
            # A reference whose arguments are all plain values reads like the
            # constructor of a structure.
            if kind_of(call) in {
                "Part_Ref",
                "Function_Reference",
                "Structure_Constructor",
            } and kind_of(call.items[0]) in {"Name", "Type_Name"}:
                callee = find_called(scope, str(call.items[0]).lower(), scopes)
                if (
                    callee is None
                    or kind_of(read_heading(callee.node)) != "Function_Stmt"
                ):
                    continue

                dummies, optional = _list_optional_dummies(callee)
                given = _find_given_dummies(call, dummies)
                if optional and given is not None:
                    statement = find_statement_of(call)
                    references.setdefault(id(statement), (statement, []))[
                        1
                    ].append(
                        _Reference(
                            call, callee, frozenset(optional - given), optional
                        )
                    )
                continue

            if kind_of(call) != "Call_Stmt" or kind_of(call.items[0]) != "Name":
                continue

            callee = find_called(scope, str(call.items[0]).lower(), scopes)
            if callee is None:
                continue

            dummies, optional = _list_optional_dummies(callee)
            given = _find_given_dummies(call, dummies)
            if not optional or given is None or optional <= given:
                continue

            absent = frozenset(optional - given)

            # A call in an IF statement stands on the lines of the IF statement.
            first, _last = read_line_span(find_statement_of(call))
            record: VersionRecord = {
                "caller": qualified,
                "callee": callee.qualified,
                "line": first,
                "absent": sorted(absent),
            }

            name = str(call.items[0])
            if not re.match(
                r"(?i)\s*call\s+" + re.escape(name) + r"\b", lines[first - 1]
            ):
                records.append(
                    {
                        **record,
                        "reason": "the call is not a statement of its own",
                    }
                )
                continue

            try:
                version = versioning.ensure_version(callee, absent, optional)
            except (Unchanged, ValueError) as error:
                records.append({**record, "reason": str(error)})
                continue

            changed = re.sub(
                r"(?i)(\s*call\s+)" + re.escape(name) + r"\b",
                lambda found, version=version: found.group(1) + version,
                lines[first - 1],
                count=1,
            )
            edits.append(Edit(first, first, [changed]))
            records.append({**record, "version": version})

        # A function of the source that a statement refers to without some of
        # its optional arguments: the reference names the version without them.
        # One statement is rewritten once, for all its references.
        for statement, found in references.values():
            first, last = read_line_span(statement)
            changed = lines[first - 1 : last]
            for callee, absent, optional in {
                (item.callee.qualified, item.absent): (
                    item.callee,
                    item.absent,
                    item.optional,
                )
                for item in found
                if item.absent
            }.values():
                name = callee.qualified.rsplit("::", 1)[-1]
                record = {
                    "caller": qualified,
                    "callee": callee.qualified,
                    "line": first,
                    "absent": sorted(absent),
                }
                if (
                    len(
                        {item.absent for item in found if item.callee is callee}
                    )
                    > 1
                ):
                    records.append(
                        {
                            **record,
                            "reason": "one statement leaves out different arguments of it",
                        }
                    )
                    continue

                try:
                    version = versioning.ensure_version(
                        callee, absent, optional
                    )
                except (Unchanged, ValueError) as error:
                    records.append({**record, "reason": str(error)})
                    continue

                reference = compile_name_pattern(name, r"(?=\s*\()")
                changed = [
                    reference.sub(version, read_code(line))
                    + read_comment(line)
                    + "\n"
                    for line in changed
                ]
                records.append({**record, "version": version})

            if changed != lines[first - 1 : last]:
                edits.append(Edit(first, last, changed))
    return "".join(apply_edits(lines, edits)), records


# The nodes that call a routine: a CALL statement, and the references that may
# be function references.
_CALLING = frozenset(
    {"Call_Stmt", "Part_Ref", "Function_Reference", "Structure_Constructor"}
)


class _Handing(NamedTuple):
    """The calls of one routine in one statement that hand it elements."""

    # The name the statement calls the routine by, as written.
    written: str

    callee: Procedure
    handed: list[HandedElement]


class _HandingStatement(NamedTuple):
    """A statement whose calls hand elements."""

    statement: Base

    # The calls, by the lower-case name the statement calls each routine by.
    calls: dict[str, _Handing]


def _list_handing(
    scope: Procedure,
    find: Callable[[str], Procedure | None],
    read_names: Callable[[Procedure], Names],
    records: list[ElementVersionRecord],
) -> dict[int, _HandingStatement]:
    """
    List the statements of a routine whose calls hand elements of arrays of
    derived type to the routines that ``find`` finds by name, by their ``id``.

    ``read_names`` reads the names of a routine.
    A call that hands an element to a dummy that no version can take, and a
    statement whose calls of one routine hand different elements, get a record
    with the reason in ``records`` (see ``element_versions``).
    """
    execution = find_part(scope.node, "Execution_Part")
    found: dict[int, _HandingStatement] = {}
    for call in walk(execution) if execution is not None else ():
        if kind_of(call) not in _CALLING or kind_of(
            read_designator(call)
        ) not in {"Name", "Type_Name"}:
            continue

        written = str(read_designator(call))
        callee = find(written.lower())
        if callee is None:
            continue

        statement = find_statement_of(call)
        first, _last = read_line_span(statement)
        record: ElementVersionRecord = {
            "caller": scope.qualified,
            "callee": callee.qualified,
            "line": first,
            "handed": {},
        }
        try:
            handed = list_handed_elements(
                call, callee, read_names(scope), read_names(callee)
            )
        except Unchanged as error:
            records.append({**record, "reason": str(error)})
            continue
        if not handed:
            continue

        calls = found.setdefault(
            id(statement), _HandingStatement(statement, {})
        ).calls
        before = calls.setdefault(
            written.lower(), _Handing(written, callee, handed)
        )
        if before.handed != handed:
            records.append(
                {
                    **record,
                    "handed": {item.dummy: item.written for item in handed},
                    "reason": "one statement hands it different elements",
                }
            )
            calls[written.lower()] = _Handing(written, callee, [])
    return found


def _version_handing(
    statement: Base,
    calls: Iterable[_Handing],
    lines: Sequence[str],
    caller: Procedure,
    names: Names,
    ensure: Callable[[Procedure, Sequence[HandedElement]], str],
    records: list[ElementVersionRecord],
) -> list[str]:
    """
    Write the lines of a statement with its calls that hand elements calling
    the versions that take their indices.

    ``caller`` is the routine that holds the statement, and ``names`` its names.
    ``ensure`` finds or makes the version of a routine for its elements.
    Each call gets a record in ``records``.
    """
    first, last = read_line_span(statement)
    changed = list(lines[first - 1 : last])
    for written, callee, handed in calls:
        record: ElementVersionRecord = {
            "caller": caller.qualified,
            "callee": callee.qualified,
            "line": first,
            "handed": {item.dummy: item.written for item in handed},
        }
        if not handed:
            continue

        dummies = list_dummy_names(callee.node)
        try:
            # The calls are written once before the version is made: a call
            # that cannot be written leaves no version behind.
            write_calls_of_version(
                changed, written, dummies, written, handed, names
            )
            version = ensure(callee, handed)
        except Unchanged as error:
            records.append({**record, "reason": str(error)})
            continue

        changed = write_calls_of_version(
            changed, written, dummies, version, handed, names
        )
        records.append({**record, "version": version})
    return changed


def _make_element_versions(
    text: str,
    selected: Selected,
    versions: dict[tuple[str, frozenset[str]], str],
    also: Collection[str] = (),
    others: Sequence[str] = (),
) -> tuple[str, list[ElementVersionRecord]]:
    """
    Make one round of versions for the calls that hand elements of arrays of
    derived type to routines of the text (see ``element_versions``).

    The calls are those in the routines that ``selected`` and ``also`` reach.
    ``versions`` holds the versions the text has already, and gets the new ones;
    ``others`` are the other sources of the project, where the modules that the
    routines use are found.
    Returns the new text and one record per call.
    """
    lines = text.splitlines(keepends=True)
    scopes, reached = _find_reached(text, selected, also)
    versioning = _Versioning(lines, scopes, versions)
    modules = Modules(text, others)
    known: dict[str, Names] = {}

    def read_names(scope: Procedure) -> Names:
        if scope.qualified not in known:
            known[scope.qualified] = Names(scope, modules)
        return known[scope.qualified]

    records: list[ElementVersionRecord] = []
    edits: list[Edit] = []
    for qualified in sorted(reached):
        scope = scopes[qualified]
        found = _list_handing(
            scope,
            lambda name, scope=scope: find_called(scope, name, scopes),
            read_names,
            records,
        )
        for statement, calls in found.values():
            first, last = read_line_span(statement)
            changed = _version_handing(
                statement,
                calls.values(),
                lines,
                scope,
                read_names(scope),
                versioning.ensure_element_version,
                records,
            )
            if changed != lines[first - 1 : last]:
                edits.append(Edit(first, last, changed))
    return "".join(apply_edits(lines, [*versioning.edits, *edits])), records


class _Pointed(NamedTuple):
    """
    A loop whose body points a pointer at the element its variable selects: the
    loop, the statement, the variable.
    """

    loop: Base
    statement: Base
    variable: str


def _replace_element_pointer(
    scope: Procedure, lines: Sequence[str]
) -> Edit | None:
    """
    Build an edit that writes ``p%field`` as ``points(i)%field`` where
    ``p => points(i)`` opens the body of i's loop.

    The loop

        do i = 1, n
          p => points(i)
          res(i) = p%v
        end do

    becomes

        do i = 1, n
          res(i) = points(i)%v
        end do

    The pointer is a local scalar pointer that is used for nothing but its
    fields, and only in loops whose body it opens by such a statement, at the
    top level, pointing at the element the loop variable selects. One loop is
    rewritten per call. Returns None where the procedure has no such pointer.
    """
    execution = find_part(scope.node, "Execution_Part")

    # A pointer that leaves the procedure, or that a procedure inside it names,
    # points at what it is set to.
    dummies = collect_escaping_names(scope.node) | {
        str(name).lower()
        for name in walk(
            find_part(scope.node, "Internal_Subprogram_Part") or (),
            Fortran2003.Name,
        )
    }

    pointers: set[str] = set()
    for declaration in list_type_declarations(scope.node):
        attributes = {item.upper() for item in declaration.attributes}
        if "POINTER" in attributes and "SAVE" not in attributes:
            pointers |= {
                name
                for entity in declaration.entities
                if entity.items[1] is None
                and (name := read_entity_name(entity)) not in dummies
            }

    if execution is None or not pointers:
        return None

    opened: dict[str, list[_Pointed]] = {}
    for loop in walk(execution, Fortran2003.Block_Nonlabel_Do_Construct):
        variable = Loop(loop).variable
        if variable is None:
            continue

        for statement in loop.content:
            if (
                kind_of(statement) == "Pointer_Assignment_Stmt"
                and str(statement.items[0]).lower() in pointers
            ):
                target = statement.items[2]
                if (
                    kind_of(target) == "Part_Ref"
                    and kind_of(target.items[0]) == "Name"
                    and [
                        str(item).lower()
                        for item in getattr(target.items[1], "items", ())
                    ]
                    == [variable]
                ):
                    opened.setdefault(
                        str(statement.items[0]).lower(), []
                    ).append(_Pointed(loop, statement, variable))

    for name, places in sorted(opened.items()):
        assignments = [
            item
            for item in walk(execution)
            if kind_of(item) == "Pointer_Assignment_Stmt"
            and str(item.items[0]).lower() == name
        ]
        uses = [
            item
            for item in walk(execution)
            if kind_of(item) == "Name"
            and str(item).lower() == name
            and not any(
                item is assignment.items[0] for assignment in assignments
            )
        ]
        fields = [
            item
            for item in walk(execution)
            if kind_of(item) == "Data_Ref"
            and kind_of(item.items[0]) == "Name"
            and str(item.items[0]).lower() == name
        ]
        spans = [
            (read_line_span(statement)[1], read_line_span(loop)[1])
            for loop, statement, _variable in places
        ]
        if (
            len(assignments) != len(places)
            or len(uses) != len(fields)
            or not all(
                any(
                    after < read_item_span(find_statement_of(item))[0] <= stop
                    for after, stop in spans
                )
                for item in fields
            )
        ):
            continue

        loop, statement, variable = places[0]
        first, last = read_line_span(statement)
        stop = read_line_span(loop)[1]
        if any(
            other is not statement and first <= read_line_span(other)[0] <= stop
            for other in assignments
        ):
            continue

        element = f"{statement.items[2].items[0]}({variable})"
        pattern = compile_name_pattern(name, r"(\s*%)")

        def replace_pointer(
            code: str,
            pattern: re.Pattern[str] = pattern,
            element: str = element,
        ) -> str:
            return pattern.sub(lambda found: element + found.group(1), code)

        return Edit(
            first,
            stop,
            [
                change_outside_literals(line, replace_pointer)
                for line in lines[last:stop]
            ],
        )
    return None


def _is_variable(node: Base) -> bool:
    """
    Check whether an expression is a variable, or a component of one or of an
    element that names or integers select.

    ``x``, ``w%count`` and ``points(m)%component`` are; ``a(m)`` and
    ``points(m + 1)%component`` are not. Reading it again reads the same
    value: nothing in it is computed.
    """
    if kind_of(node) == "Name":
        return True

    # The component of a function's result cannot be written so: what stands
    # before a ``%`` with subscripts is an element of an array.
    return kind_of(node) == "Data_Ref" and all(
        kind_of(part) == "Name"
        or (
            kind_of(part) == "Part_Ref"
            and kind_of(part.items[0]) == "Name"
            and all(
                kind_of(item) in {"Name", "Int_Literal_Constant"}
                for item in list_subscripts(part)
            )
        )
        for part in node.items
    )


def _rewrite_select_case(scope: Procedure, lines: Sequence[str]) -> Edit | None:
    """
    Build an edit that writes one SELECT CASE construct of the procedure as an
    IF construct.

    The construct

        select case (k)
        case (1)
          x = 1
        case (2:3, 7)
          x = 2
        case default
          x = 0
        end select

    becomes

        if (k == (1)) then
          x = 1
        else if ((k >= (2) .and. k <= (3)) .or. k == (7)) then
          x = 2
        else
          x = 0
        end if

    Each CASE becomes a condition on the selector, which is evaluated once
    per condition: that is done where the selector is a variable or a
    component of one (``points(m)%component``). A CASE DEFAULT becomes the
    ELSE, wherever it stands, since no two cases share a value. A selector
    compared with LOGICAL values is left as it is. Returns None where the
    procedure has no construct that can be written so.
    """
    execution = find_part(scope.node, "Execution_Part")
    for construct in walk(execution) if execution is not None else ():
        if kind_of(construct) != "Case_Construct":
            continue

        opening = construct.content[0]
        if (
            kind_of(opening) != "Select_Case_Stmt"
            or not _is_variable(opening.items[0])
            or getattr(opening.item, "name", None)
        ):
            continue

        selector = str(opening.items[0])
        cases: list[tuple[Base, list[Base]]] = []
        default: tuple[Base, list[Base]] | None = None
        current: tuple[Base, list[Base]] | None = None
        for item in construct.content[1:-1]:
            if kind_of(item) == "Case_Stmt":
                current = (item, [])
                if item.items[0].items[0] is None:
                    default = current
                else:
                    cases.append(current)
            elif current is not None and not (
                kind_of(item) == "Comment"
                and read_item_span(item)[0] == read_line_span(current[0])[0]
            ):
                current[1].append(item)

        if any(
            "logical" in kind_of(value).lower()
            for case, _body in cases
            for value in walk(case)
        ):
            continue

        # A statement on its CASE's line, after a semicolon, cannot be written
        # without the CASE.
        if any(
            kind_of(item) != "Comment"
            and read_line_span(item)[0] == read_line_span(case)[0]
            for case, body in (
                *cases,
                *((default,) if default is not None else ()),
            )
            for item in body
        ):
            continue

        def write_condition(case: Base, selector: str = selector) -> str:
            terms: list[str] = []
            for value in case.items[0].items[0].items:
                if kind_of(value) == "Case_Value_Range":
                    low, high = value.items
                    parts = (
                        [f"{selector} >= ({low})"] if low is not None else []
                    ) + (
                        [f"{selector} <= ({high})"] if high is not None else []
                    )
                    terms.append("(" + " .and. ".join(parts) + ")")
                else:
                    terms.append(f"{selector} == ({value})")
            return " .or. ".join(terms)

        def emit_body(items: Iterable[Base]) -> list[str]:
            # Lines are written whole and once: the second statement of a line,
            # or the comment after a statement, is written with it.
            emitted: list[str] = []
            written = 0
            for item in items:
                start, stop = read_line_span(item)
                if stop > written:
                    emitted += lines[max(start, written + 1) - 1 : stop]
                    written = stop
            return emitted

        first, last = read_line_span(construct)
        indent = read_indent(lines[first - 1])
        output: list[str] = []
        for position, (case, body) in enumerate(cases):
            output.append(
                f"{indent}{'if' if position == 0 else 'else if'} ({write_condition(case)}) then\n"
            )
            output += emit_body(body)

        if default is not None:
            body = emit_body(default[1])
            output += ([f"{indent}else\n"] if cases else []) + body

        if cases:
            output.append(f"{indent}end if\n")
        return Edit(first, last, output)
    return None


class _Move(NamedTuple):
    """
    An edit that was applied: the lines it replaced, and how many lines it added
    to the text.
    """

    first: int
    last: int
    added: int


def _move_line(line: int, moves: Iterable[_Move]) -> int:
    """
    Find where a line of the text is after the edits made since, in their
    order.

    Raises ValueError where one of the edits replaced the line.
    """
    for first, last, added in moves:
        if line > last:
            line += added
        elif line >= first:
            raise ValueError("A rewrite changed lines of another procedure")
    return line


def _parse_alone(lines: Sequence[str], first: int, last: int) -> Base:
    """
    Parse the procedure on lines ``first`` to ``last`` on its own, at the same
    line numbers, and return its node.
    """
    tree = parse_fortran_once(
        "\n" * (first - 1) + "".join(lines[first - 1 : last])
    )
    (node,) = (
        item
        for item in list_children(tree)
        if kind_of(item) in {"Subroutine_Subprogram", "Function_Subprogram"}
    )
    return node


@dataclass
class _Step:
    """
    A procedure that is rewritten one step at a time: as it was parsed last, in
    the lines and text of its source.
    """

    scope: Procedure
    lines: list[str]
    text: str

    # Whether the procedure is a selected one: it keeps its RETURN statements
    # and its loops without control.
    selected: bool

    @property
    def execution(self) -> Base | None:
        return find_part(self.scope.node, "Execution_Part")

    def find_free_number(self, numbered: re.Pattern[str]) -> int:
        """
        Find the number after the greatest that the names ``numbered`` finds in
        the text carry.

        For the names of the loops' flags and counters, it is 3 where the text
        has ``fort_go_1`` and ``fort_trip_2``, and 1 where it has none.
        """
        return 1 + max(
            (int(found) for found in numbered.findall(self.text)), default=0
        )


class _Rewrite(NamedTuple):
    """
    A step of rewriting a procedure: its edits and its record; no edits where
    the record says why it has none.
    """

    edits: list[Edit]
    record: RewriteRecord


def _try_pointer_rule(step: _Step) -> _Rewrite | None:
    """Try to replace a pointer at the element that a loop variable selects."""
    found = _replace_element_pointer(step.scope, step.lines)
    return (
        None
        if found is None
        else _Rewrite(
            [found], {"procedure": step.scope.qualified, "pointer": found.first}
        )
    )


def _try_cases_rule(step: _Step) -> _Rewrite | None:
    """Try to write a SELECT CASE construct as an IF construct."""
    found = _rewrite_select_case(step.scope, step.lines)
    return (
        None
        if found is None
        else _Rewrite(
            [found], {"procedure": step.scope.qualified, "cases": found.first}
        )
    )


def _try_associate_rule(step: _Step) -> _Rewrite | None:
    """Try to write out an ASSOCIATE construct that only names variables."""
    found = (
        write_out_association(step.execution, step.lines)
        if step.execution is not None
        else None
    )
    return (
        None
        if found is None
        else _Rewrite(
            [found],
            {"procedure": step.scope.qualified, "associate": found.first},
        )
    )


def _try_left_rule(step: _Step) -> _Rewrite | None:
    """
    Try to write a counted loop that EXIT or CYCLE leave as one that runs to
    its end, and declare its flags.
    """
    execution = step.execution
    left = (
        _write_left_loop(
            step.scope.node,
            list(execution.content),
            step.lines,
            step.find_free_number(_LOOP_NAMES),
        )
        if execution is not None
        else None
    )
    if left is None:
        return None

    edits = (
        [
            left.edit,
            declare(
                step.scope.node,
                step.lines,
                [f"logical :: {flag}" for flag in left.flags],
            ),
        ]
        if left.flags
        else [left.edit]
    )
    return _Rewrite(
        edits, {"procedure": step.scope.qualified, "left": left.edit.first}
    )


def _try_elements_rule(step: _Step) -> _Rewrite | None:
    """
    Try to write the assignment of a small array as those of its elements.
    """
    found = _write_element_assignments(
        step.scope, step.lines, inside_loops=step.selected
    )
    return (
        None
        if found is None
        else _Rewrite(
            [found],
            {"procedure": step.scope.qualified, "elements": found.first},
        )
    )


def _try_returns_rule(step: _Step) -> _Rewrite | None:
    """
    Try to take one RETURN out of the procedure, or all of them with a flag
    that says one was reached.
    """
    execution = step.execution
    if execution is None or not _count_returns(execution):
        return None

    record: RewriteRecord = {"procedure": step.scope.qualified, "returns": True}
    found = _take_out_return(list(execution.content), step.lines)
    if found is not None and not isinstance(found, str):
        return _Rewrite([found], record)

    # Where the statements after a RETURN cannot simply become a branch, a flag
    # says it was reached.
    flag = f"{Prefix.RETURNED}{step.find_free_number(_LEFT_NAMES)}"
    flagged = _flag_returns(list(execution.content), step.lines, flag)
    if flagged is None:
        return _Rewrite(
            [],
            {
                "procedure": step.scope.qualified,
                "reason": found or "a RETURN stays",
            },
        )

    start, stop = read_line_span(execution)
    indent = read_indent(step.lines[start - 1])
    return _Rewrite(
        [
            Edit(start, stop, [f"{indent}{flag} = .false.\n", *flagged]),
            declare(step.scope.node, step.lines, [f"logical :: {flag}"]),
        ],
        record,
    )


def _try_capped_rule(step: _Step) -> _Rewrite | None:
    """
    Try to write a loop without control that counts to a cap as a counted
    loop, and declare its flag and its counter.
    """
    execution = step.execution
    found = (
        _write_counted_loop(
            list(execution.content),
            step.lines,
            step.find_free_number(_LOOP_NAMES),
        )
        if execution is not None
        else None
    )
    if isinstance(found, str):
        return _Rewrite(
            [], {"procedure": step.scope.qualified, "reason": found}
        )

    if found is None:
        return None

    declared = declare(
        step.scope.node,
        step.lines,
        [f"logical :: {found.flag}", f"integer :: {found.trip}"],
    )
    return _Rewrite(
        [found.edit, declared],
        {"procedure": step.scope.qualified, "loop": found.edit.first},
    )


# The rewrites, in the order they are tried, each with whether a selected
# procedure gets it too.
# Each gives a step, or None where the procedure has nothing for it to rewrite.
# A pointer to the element of a list, a SELECT CASE, an ASSOCIATE construct, a
# counted loop that EXIT or CYCLE leave and the assignment of a small array are
# rewritten in any procedure; the RETURN statements and the loops without
# control only in those the selected ones call.
_RULES: tuple[tuple[Callable[[_Step], _Rewrite | None], bool], ...] = (
    (_try_pointer_rule, True),
    (_try_cases_rule, True),
    (_try_associate_rule, True),
    (_try_left_rule, True),
    (_try_elements_rule, True),
    (_try_returns_rule, False),
    (_try_capped_rule, False),
)


def _rewrite(step: _Step) -> _Rewrite | None:
    """
    Find the next step of rewriting a procedure: that of the first rule of
    ``_RULES`` that has one.

    Returns None where there is none. A step without edits says in its
    record why a rewrite cannot be made; the procedure gets no more of them
    then.
    """
    for rule, selected_too in _RULES:
        if selected_too or not step.selected:
            made = rule(step)
            if made is not None:
                return made
    return None


class _CallKey(NamedTuple):
    """
    What tells the record of one call that leaves out optional arguments from
    that of another, whatever line the call stands on.
    """

    caller: str
    callee: str
    absent: tuple[str, ...]
    has_version: bool

    # The name of the version the call calls now, or 0 for a call that stays.
    version: str | int


def prepare_helpers(
    text: str,
    procedures: Iterable[str],
    also: Collection[str] = (),
    versions: dict[tuple[str, frozenset[str]], str] | None = None,
    others: Sequence[str] = (),
) -> tuple[str, list[HelperRecord]]:
    """
    Rewrite what the selected routines call so that their nests can take it
    in.

    ``procedures`` are the selected ``module::name`` patterns.
    ``also`` are the qualified names of routines of the text that are called
    from other sources by what is selected there: they are rewritten like those
    the selected routines of the text call.
    ``versions`` holds the versions the text has already, by routine and absent
    dummies, and gets those made here.
    ``others`` are the other sources of the project, where the modules that the
    routines use are found.

    Returns the new text and one record per rewrite, each with a ``reason``
    instead where the rewrite cannot be made:

    - optional versions: ``caller``, ``callee``, ``line``, ``absent`` and the
      ``version`` called now;
    - versions for elements: ``handed`` in place of ``absent`` (see
      ``element_versions``);
    - RETURN statements taken out: ``procedure`` and ``returns``;
    - counted loops: ``procedure`` and ``loop``.
    """
    selected = Selected.make(procedures)
    if not also and not selected.may_hold(text):
        return text, []

    by_call: dict[_CallKey, VersionRecord] = {}
    by_element: dict[str, ElementVersionRecord] = {}
    if versions is None:
        versions = {}

    for _round in range(_ROUNDS):
        text, handing = _make_element_versions(
            text, selected, versions, also, others
        )

        # A call that stays is seen again in every round, at a line that may
        # have moved.
        by_element.update(
            (
                repr(
                    sorted(
                        (key, str(value))
                        for key, value in record.items()
                        if key != "line"
                    )
                ),
                record,
            )
            for record in handing
        )

        text, found = _make_optional_versions(text, selected, versions, also)

        # A call that stays is seen again in every round, at a line that may
        # have moved.
        by_call.update(
            (
                _CallKey(
                    record["caller"],
                    record["callee"],
                    tuple(record["absent"]),
                    "version" in record,
                    record.get("version") or 0,
                ),
                record,
            )
            for record in found
        )

        if not any("version" in record for record in [*found, *handing]):
            break

    records: list[HelperRecord] = [*by_call.values(), *by_element.values()]

    # The rewrites of a procedure change its own lines only, and do not change
    # what it calls: one procedure is rewritten after the other, and parsed
    # alone again after each rewrite.
    scopes, reached = _find_reached(text, selected, also)
    moves: list[_Move] = []
    for qualified in sorted(reached):
        first, last = (
            _move_line(line, moves)
            for line in read_line_span(scopes[qualified].node)
        )
        node = scopes[qualified].node if not moves else None
        for _round in range(_ROUNDS):
            lines = text.splitlines(keepends=True)
            if node is None:
                node = _parse_alone(lines, first, last)
            made = _rewrite(
                _Step(
                    Procedure(qualified, node),
                    lines,
                    text,
                    qualified in selected,
                )
            )
            if made is None:
                break

            records.append(made.record)
            if not made.edits:
                break

            for edit in sorted(made.edits, reverse=True):
                added = len(edit.lines) - (edit.last - edit.first + 1)
                lines[edit.first - 1 : edit.last] = edit.lines
                moves.append(_Move(edit.first, edit.last, added))
                last += added
            text, node = "".join(lines), None
        else:
            raise ValueError(
                f"The procedures that {qualified} calls take more than {_ROUNDS} rewrites"
            )
    return text, records


class _ScopeNames(NamedTuple):
    """What a scope declares, and what its USE statements bring."""

    # The scope itself: as long as it is kept, no other node gets its ``id``,
    # which is what the names are kept by.
    node: Base
    declared: frozenset[str]
    imports: list[Import]


class _Definition[Source: Hashable](NamedTuple):
    """
    Where a module procedure is defined: its source, the procedure and the
    lower-case name of its module.
    """

    source: Source
    procedure: Procedure
    module: str


class _Elsewhere[Source: Hashable]:
    """
    The module procedures that the names of a project's procedures mean where
    their own source has none.

    It answers for the texts as they are when it is asked, and keeps what it
    read of the scopes that ask: one is made for each look through them.
    """

    def __init__(self, texts: Mapping[Source, str]) -> None:
        self.texts = texts
        self.modules: dict[str, Source] = {}
        for source, text in texts.items():
            for module in MODULE_LINE.findall(text):
                self.modules.setdefault(module.lower(), source)
        self._scopes: dict[int, _ScopeNames] = {}
        self._procedures: dict[str, dict[str, Procedure]] = {}
        self._declared: dict[tuple[str, str], bool] = {}

    def _read_scope(self, node: Base) -> tuple[frozenset[str], list[Import]]:
        """Read what a scope declares, and what its USE statements bring."""
        kept = self._scopes.get(id(node))
        if kept is None:
            kept = self._scopes[id(node)] = _ScopeNames(
                node,
                frozenset(read_declarations(node)),
                list(read_imports(node)),
            )
        return kept.declared, kept.imports

    def _find_procedure(
        self, source: Source, qualified: str
    ) -> Procedure | None:
        """
        Find the procedure of a source by its qualified name, such as
        ``walls::flat_stress``; None where the source has none.
        """
        text = self.texts[source]
        name = qualified.rsplit("::", 1)[-1]

        # Most names that a module may bring are variables: a source is parsed
        # for one it declares a procedure of.
        if (text, name) not in self._declared:
            self._declared[text, name] = (
                re.search(
                    rf"(?im)^[ \t]*(?:[a-z]+[ \t]+)*(?:subroutine|function)[ \t]+{re.escape(name)}\b",
                    text,
                )
                is not None
            )
        if not self._declared[text, name]:
            return None

        if text not in self._procedures:
            self._procedures[text] = {
                item.qualified: item
                for item in list_procedures(parse_fortran(text))
            }
        return self._procedures[text].get(qualified)

    def find_definition(
        self, scope: Procedure, name: str
    ) -> _Definition[Source] | None:
        """
        Find the module procedure that ``name`` means in ``scope``, with the
        source that defines it and its module.

        For ``call flat_stress(u)`` in a procedure under
        ``use walls, only: flat_stress``, it is ``walls::flat_stress`` of the
        source that holds ``module walls``.

        Returns None where the scope or one of its hosts declares the name,
        where no USE statement of theirs brings it from the module that
        defines it, and where their USE statements may bring it from more
        than one.
        """
        found: dict[str, _Definition[Source]] = {}
        for node in (scope.node, *scope.hosts):
            declared, imports = self._read_scope(node)
            if name in declared:
                return None

            for brought in list_brought_from(imports, name):
                module, original_name = brought.module, brought.original_name
                source = self.modules.get(module)
                procedure = (
                    self._find_procedure(source, f"{module}::{original_name}")
                    if source is not None
                    else None
                )
                if source is not None and procedure is not None:
                    found[procedure.qualified] = _Definition(
                        source, procedure, module
                    )
        return next(iter(found.values())) if len(found) == 1 else None


class _VersionElsewhere[Source: Hashable](NamedTuple):
    """A version made in another source."""

    source: Source

    # The version's qualified name: ``module::version``.
    version: str


class _ElementsElsewhere[Source: Hashable](NamedTuple):
    """
    What the calls of one routine that hand elements to routines of other
    sources change.
    """

    # The edits of the routine's lines.
    edits: list[Edit]

    # The USE statements that the routine needs.
    used: list[str]

    # The ``id`` of each statement that the edits cover.
    statements: set[int]

    made: list[_VersionElsewhere[Source]]
    records: list[ElementVersionRecord]


def _version_elsewhere[Source: Hashable](
    scope: Procedure,
    source: Source,
    texts: dict[Source, str],
    elsewhere: _Elsewhere[Source],
    versions: dict[Source, dict[tuple[str, frozenset[str]], str]],
    selected: Selected,
) -> _ElementsElsewhere[Source]:
    """
    Make the calls of a routine of ``source`` that hand elements of arrays of
    derived type to routines of other sources call versions there that take
    their indices (see ``element_versions``).

    A version stands right after its routine in the routine's source, which
    declares it PUBLIC; ``texts`` gets the new text of that source.
    A selected routine gets no version: the edits of a description name it.
    """
    lines = texts[source].splitlines(keepends=True)
    defined: dict[str, _Definition[Source]] = {}

    def find(name: str) -> Procedure | None:
        definition = elsewhere.find_definition(scope, name)
        if definition is None:
            return None
        defined[definition.procedure.qualified] = definition
        return definition.procedure

    known: dict[int, Names] = {}

    def read_names(routine: Procedure) -> Names:
        if id(routine.node) not in known:
            home = defined.get(routine.qualified)
            own = texts[home.source if home is not None else source]
            known[id(routine.node)] = Names(
                routine,
                Modules(own, [text for text in texts.values() if text != own]),
            )
        return known[id(routine.node)]

    result: _ElementsElsewhere[Source] = _ElementsElsewhere(
        edits=[], used=[], statements=set(), made=[], records=[]
    )

    def ensure(callee: Procedure, handed: Sequence[HandedElement]) -> str:
        other, _defined, module = defined[callee.qualified]
        if other == source:
            raise Unchanged(
                "the routine is of another module of the same source"
            )
        if callee.qualified in selected:
            raise Unchanged(
                "the routine is selected, in another source: the edits of a "
                "description name it there"
            )

        # The routine as its source stands now: versions made in this round
        # may have moved its lines.
        theirs = texts[other].splitlines(keepends=True)
        scopes = {
            item.qualified: item
            for item in list_procedures(parse_fortran(texts[other]))
        }
        fresh = scopes[callee.qualified]
        versioning = _Versioning(theirs, scopes, versions[other])
        version = versioning.ensure_element_version(fresh, handed)
        if versioning.edits:
            texts[other] = _publish_version(
                "".join(apply_edits(theirs, versioning.edits)), fresh, version
            )
            result.made.append(_VersionElsewhere(other, f"{module}::{version}"))

        use = f"use {module}, only: {version}"
        if use not in result.used and not any(
            item.module == module and version in item.names
            for item in read_imports(scope.node)
        ):
            result.used.append(use)
        return version

    for statement, calls in _list_handing(
        scope, find, read_names, result.records
    ).values():
        first, last = read_line_span(statement)
        changed = _version_handing(
            statement,
            calls.values(),
            lines,
            scope,
            read_names(scope),
            ensure,
            result.records,
        )
        if changed != lines[first - 1 : last]:
            result.statements.add(id(statement))
            result.edits.append(Edit(first, last, changed))
    return result


def _publish_version(text: str, callee: Procedure, version: str) -> str:
    """
    Write ``text`` with the version of a module procedure declared PUBLIC,
    right before the module's CONTAINS.

    The line added is ``public :: flat_stress_fort_1`` for that version. A
    text that has such a line already is returned as it is.
    """
    if re.search(
        rf"(?im)^[ \t]*public[ \t]*::[ \t]*{re.escape(version)}[ \t]*$", text
    ):
        return text

    lines = text.splitlines(keepends=True)
    first = read_line_span(
        list_children(find_part(callee.hosts[-1], "Module_Subprogram_Part"))[0]
    )[0]
    return "".join(
        apply_edits(
            lines,
            [
                Edit.insert_before(
                    first,
                    [
                        f"{read_indent(lines[first - 1])}{INDENT}public :: {version}\n"
                    ],
                )
            ],
        )
    )


def prepare_helpers_across[Source: Hashable](
    texts: Mapping[Source, str], procedures: Iterable[str]
) -> tuple[dict[Source, str], list[tuple[Source, HelperRecord]]]:
    """
    Run ``prepare_helpers`` on the sources of a project, and follow the calls
    that lead from one of them into another.

    ``texts`` are the sources, by whatever names them, and ``procedures`` the
    selected ``module::name`` patterns. Returns their new texts and the
    records, each with its source.

    A procedure that the selected procedures of another source reach by calls
    is rewritten like one they reach in their own; a CALL statement that
    leaves out optional arguments of a procedure of another module calls the
    version without them, which the module declares PUBLIC and the calling
    procedure names in a USE statement of its own, unless that procedure is
    selected itself (see the module's description for the names that are
    followed).
    """
    selected = Selected.make(procedures)
    texts = dict(texts)
    also: dict[Source, set[str]] = {source: set() for source in texts}
    versions: dict[Source, dict[tuple[str, frozenset[str]], str]] = {
        source: {} for source in texts
    }
    records: dict[Source, dict[str, HelperRecord]] = {
        source: {} for source in texts
    }

    def keep(source: Source, found: Iterable[HelperRecord]) -> None:
        # A source is rewritten again when another reaches more of it: what
        # stays is found again, on a line that may have moved.
        for record in found:
            records[source].setdefault(
                repr(
                    sorted(
                        (key, value)
                        for key, value in record.items()
                        if key != "line"
                    )
                ),
                record,
            )

    pending = set(texts)
    for _round in range(_ROUNDS):
        for source in [item for item in texts if item in pending]:
            texts[source], found = prepare_helpers(
                texts[source],
                selected,
                also[source],
                versions[source],
                [text for other, text in texts.items() if other != source],
            )
            keep(source, found)

        pending = set()
        elsewhere = _Elsewhere(texts)
        for source in texts:
            text = texts[source]
            if not also[source] and not selected.may_hold(text):
                continue

            lines = text.splitlines(keepends=True)
            scopes, reached = _find_reached(text, selected, also[source])
            edits: list[Edit] = []
            for qualified in sorted(reached):
                scope = scopes[qualified]
                execution = find_part(scope.node, "Execution_Part")

                # The calls that hand elements to routines of other sources.
                handing = _version_elsewhere(
                    scope, source, texts, elsewhere, versions, selected
                )
                keep(source, handing.records)
                edits += handing.edits
                used: list[str] = list(handing.used)
                for made in handing.made:
                    also[made.source].add(made.version)
                    pending.add(made.source)

                for call in walk(execution) if execution is not None else ():
                    if kind_of(call) not in {
                        "Call_Stmt",
                        "Part_Ref",
                        "Function_Reference",
                        "Structure_Constructor",
                    } or kind_of(call.items[0]) not in {"Name", "Type_Name"}:
                        continue

                    # A statement that hands elements calls the version that
                    # takes their indices; its optional arguments wait for the
                    # next round.
                    if id(find_statement_of(call)) in handing.statements:
                        continue

                    name = str(call.items[0]).lower()
                    if find_called(scope, name, scopes) is not None:
                        continue

                    defined = elsewhere.find_definition(scope, name)
                    if defined is None:
                        continue

                    other, callee, module = defined
                    if (
                        callee.qualified not in also[other]
                        and callee.qualified not in selected
                    ):
                        also[other].add(callee.qualified)
                        pending.add(other)

                    if kind_of(call) != "Call_Stmt":
                        continue

                    dummies, optional = _list_optional_dummies(callee)
                    given = _find_given_dummies(call, dummies)
                    if not optional or given is None or optional <= given:
                        continue

                    absent = frozenset(optional - given)
                    first, _last = read_line_span(find_statement_of(call))
                    record: VersionRecord = {
                        "caller": qualified,
                        "callee": callee.qualified,
                        "line": first,
                        "absent": sorted(absent),
                    }

                    written = str(call.items[0])
                    if not re.match(
                        r"(?i)\s*call\s+" + re.escape(written) + r"\b",
                        lines[first - 1],
                    ):
                        keep(
                            source,
                            [
                                {
                                    **record,
                                    "reason": "the call is not a statement of its own",
                                }
                            ],
                        )
                        continue

                    if other == source:
                        keep(
                            source,
                            [
                                {
                                    **record,
                                    "reason": "the procedure is of another module of the same source",
                                }
                            ],
                        )
                        continue

                    if callee.qualified in selected:
                        keep(
                            source,
                            [
                                {
                                    **record,
                                    "reason": "the procedure is selected, in another source: "
                                    "the edits of a description name it there",
                                }
                            ],
                        )
                        continue

                    theirs = texts[other].splitlines(keepends=True)
                    versioning = _Versioning(
                        theirs,
                        {
                            item.qualified: item
                            for item in list_procedures(
                                parse_fortran(texts[other])
                            )
                        },
                        versions[other],
                    )
                    try:
                        version = versioning.ensure_version(
                            callee, absent, optional
                        )
                    except (Unchanged, ValueError) as error:
                        keep(source, [{**record, "reason": str(error)}])
                        continue

                    if (
                        compile_name_pattern(version).search(text)
                        and f"use {module}, only: {version}" not in text
                    ):
                        keep(
                            source,
                            [
                                {
                                    **record,
                                    "reason": f"the calling source has a {version} of its own",
                                }
                            ],
                        )
                        continue

                    changed = _publish_version(
                        "".join(apply_edits(theirs, versioning.edits)),
                        callee,
                        version,
                    )
                    if changed != texts[other]:
                        texts[other] = changed
                        also[other].add(f"{module}::{version}")
                        pending.add(other)

                    edits.append(
                        Edit(
                            first,
                            first,
                            [
                                re.sub(
                                    r"(?i)(\s*call\s+)"
                                    + re.escape(written)
                                    + r"\b",
                                    lambda found, version=version: (
                                        found.group(1) + version
                                    ),
                                    lines[first - 1],
                                    count=1,
                                )
                            ],
                        )
                    )

                    if f"use {module}, only: {version}" not in used and not any(
                        item.module == module and version in item.names
                        for item in read_imports(scope.node)
                    ):
                        used.append(f"use {module}, only: {version}")

                    keep(source, [{**record, "version": version}])

                if used:
                    last = read_line_span(read_heading(scope.node))[1]
                    margin = read_indent(lines[last - 1]) + INDENT
                    edits.append(
                        Edit.insert_after(
                            last, [f"{margin}{line}\n" for line in used]
                        )
                    )
            if edits:
                texts[source] = "".join(apply_edits(lines, edits))
                pending.add(source)

        if not pending:
            break
    else:
        raise ValueError(
            f"The calls between the sources take more than {_ROUNDS} rounds of rewrites"
        )
    return texts, [
        (source, record)
        for source in texts
        for record in records[source].values()
    ]
