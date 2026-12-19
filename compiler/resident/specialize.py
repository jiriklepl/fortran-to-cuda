"""
The specialization of a routine: a second body for the case that declared
conditions hold.

Branches on run-time configuration keep nests apart that one launch could
run together: each branch is its own entry, and the host decides between them
at every call. When the application can say which values its configuration has
while its fields stay on the device, the branches those values decide are
folded away in a copy of the body, and the nests that remain end up next to
each other. The original body stays for every other case::

    if (<the conditions>) then
      <body with the decided branches folded>
    else
      <original body>
    end if
"""

from __future__ import annotations

import operator
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.resolver import UNKNOWN
from compiler.frontend.syntax import (
    find_part,
    get_argument_list,
    get_item_span,
    get_left_operand,
    get_pointer_target,
    kind_of,
    list_children,
    list_entity_names,
    parse_alone,
    parse_fortran,
    unwrap_substring,
    walk_ancestors,
)
from compiler.resident.associations import (
    Change,
    Scopes,
    calls_function,
    list_call_argument_references,
    list_changed_references,
    list_changes,
    list_given_names,
)
from compiler.resident.editing import (
    INTEGER_LITERAL,
    Edit,
    apply_edits,
    read_indent,
    shares_lines,
)
from compiler.resident.named_constants import IntegerConstants
from compiler.resident.names import (
    Aliasing,
    Modules,
    Names,
    Variable,
    list_path_parts,
    read_path,
)
from compiler.resident.procedures import (
    LOOP,
    Procedure,
    collapse_blanks,
    list_names_in,
    list_procedures,
    normalize,
)
from compiler.scopes.segments import read_statement_span

# Every comparison of two known integers is decided, not only the equalities a
# condition may state.
_RELATIONS: dict[str, Callable[[int, int], bool]] = {
    "==": operator.eq,
    ".EQ.": operator.eq,
    "/=": operator.ne,
    ".NE.": operator.ne,
    "<": operator.lt,
    ".LT.": operator.lt,
    "<=": operator.le,
    ".LE.": operator.le,
    ">": operator.gt,
    ".GT.": operator.gt,
    ">=": operator.ge,
    ".GE.": operator.ge,
}


# The symbol of each relation that is written with letters.
_SYMBOLS = {
    ".EQ.": "==",
    ".NE.": "/=",
    ".LT.": "<",
    ".LE.": "<=",
    ".GT.": ">",
    ".GE.": ">=",
}

# Each relation as it reads once its sides are swapped: `a < b` is `b > a`.
_MIRRORED = {"==": "==", "/=": "/=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}


class Decider(ABC):
    """
    What decides the conditions of the IF statements and constructs that a
    ``Folder`` folds.
    """

    @abstractmethod
    def decide_atom(self, node: Base) -> bool | None:
        """
        Decide a condition without ``.not.``, ``.and.`` or ``.or.`` at its top.

        Returns True, False, or None when ``node`` is not decided.
        """

    def decide(self, node: Base) -> bool | None:
        """
        Decide the condition ``node``.

        Returns True, False, or None when it is not decided. A ``.not.``,
        ``.and.`` or ``.or.`` is decided from its operands: ``a .or. b`` is
        true as soon as one of them is.
        """
        kind = kind_of(node)
        if kind == "Parenthesis":
            return self.decide(node.items[1])

        if kind == "And_Operand" and str(node.items[0]).upper() == ".NOT.":
            value = self.decide(node.items[1])
            return None if value is None else not value

        if kind in {"Or_Operand", "Equiv_Operand"} and str(
            node.items[1]
        ).upper() in {".AND.", ".OR."}:
            both = str(node.items[1]).upper() == ".AND."
            sides = [self.decide(node.items[0]), self.decide(node.items[2])]
            if (not both) in sides:
                return not both
            return both if sides == [both, both] else None

        return self.decide_atom(node)


class _Bound(NamedTuple):
    """The tightest bound that the conditions give an expression on one side."""

    # None where no condition bounds the expression on that side.
    constant: int | None

    # Whether the expression cannot be the constant itself: `x > 0`, and not
    # `x >= 0`.
    strict: bool


class Conditions(Decider):
    """
    What a set of conditions ``expression <relation> integer constant`` decides
    about other conditions.

    An equality gives the expression its value. Another relation bounds it:
    ``viscosity > 0`` decides ``viscosity <= 0``, for instance. A LOGICAL
    variable, or ``.not.`` one, gives the variable its value.
    """

    def __init__(self, conditions: Iterable[str], constants: Mapping[str, int]):
        self.constants = constants

        # The value of each expression that a condition gives one, by the
        # expression's text without blanks, in lower case.
        self.known: dict[str, int] = {}

        # What bounds each other expression, as relations and their constants:
        # `(">", 0)` for `viscosity > 0`.
        self.bounds: dict[str, list[tuple[str, int]]] = {}

        # The names in what the conditions test, in lower case.
        self.names: set[str] = set()

        # The variable paths in what the conditions test, each in lower case:
        # ``["cfg", "mode"]`` for ``cfg%mode``.
        self.paths: list[list[str]] = []

        # The value of each LOGICAL variable that a condition states or negates.
        self.truths: dict[str, bool] = {}

        for text in conditions:
            node = parse_alone(Fortran2003.Expr, text)

            # A LOGICAL variable, or its negation, is a value of its own.
            negated = (
                kind_of(node) == "And_Operand"
                and str(node.items[0]).upper() == ".NOT."
            )
            variable = node.items[1] if negated else node
            if kind_of(variable) in {"Name", "Data_Ref"}:
                self.truths[normalize(variable)] = not negated
                self.names |= {
                    str(name).lower()
                    for name in walk(variable, Fortran2003.Name)
                }
                self.paths += _collect_tested_paths(variable)
                continue

            relation = (
                _SYMBOLS.get(str(node.items[1]).upper(), str(node.items[1]))
                if kind_of(node) == "Level_4_Expr"
                else None
            )
            if relation not in _MIRRORED or relation == "/=":
                raise ValueError(
                    "An assumed condition has the form <expression> <relation> <integer constant>: "
                    + text
                )

            value = self._find_value(node.items[2])
            if value is None:
                raise ValueError(
                    "The constant of an assumed condition has no known integer value: "
                    + text
                )

            left = get_left_operand(node)
            key = normalize(left)
            if relation == "==":
                if self.known.setdefault(key, value) != value:
                    raise ValueError(
                        "Assumed conditions contradict each other: " + text
                    )
            else:
                self.bounds.setdefault(key, []).append((relation, value))

            self.names |= {
                str(name).lower() for name in walk(left, Fortran2003.Name)
            }
            self.paths += _collect_tested_paths(left)

    def _decide_from_bounds(
        self, key: str, relation: str, value: int
    ) -> bool | None:
        """
        Decide ``key <relation> value`` from the bounds known for ``key``.

        Returns True or False where the bounds make it so, None if neither:
        with ``viscosity > 0`` known, ``viscosity <= 0`` is False and
        ``viscosity > 1`` is not decided.
        """
        lower, upper = _Bound(None, False), _Bound(None, False)
        for bound, constant in self.bounds.get(key, ()):
            if bound in {">", ">="} and (
                lower.constant is None
                or constant > lower.constant
                or (constant == lower.constant and bound == ">")
            ):
                lower = _Bound(constant, bound == ">")

            if bound in {"<", "<="} and (
                upper.constant is None
                or constant < upper.constant
                or (constant == upper.constant and bound == "<")
            ):
                upper = _Bound(constant, bound == "<")

        # Every x > value.
        above = lower.constant is not None and (
            lower.constant > value or (lower.constant == value and lower.strict)
        )

        # Every x >= value.
        at_least = lower.constant is not None and lower.constant >= value

        # Every x < value.
        below = upper.constant is not None and (
            upper.constant < value or (upper.constant == value and upper.strict)
        )

        # Every x <= value.
        at_most = upper.constant is not None and upper.constant <= value

        # For each relation: what makes it true, and what makes it false.
        holds, fails = {
            ">": (above, at_most),
            ">=": (at_least, below),
            "<": (below, at_least),
            "<=": (at_most, above),
            "==": (False, above or below),
            "/=": (above or below, False),
        }[relation]
        return True if holds else False if fails else None

    def _find_value(self, node: Base) -> int | None:
        """
        Find the integer value of an expression.

        It is the value a condition gives the expression, that of an integer
        literal, or that of a named constant. None for any other expression.
        """
        if kind_of(node) == "Parenthesis":
            return self._find_value(node.items[1])

        key = normalize(node)
        if key in self.known:
            return self.known[key]

        if INTEGER_LITERAL.match(key):
            return int(key)
        return self.constants.get(key) if kind_of(node) == "Name" else None

    def decide_atom(self, node: Base) -> bool | None:
        """
        Decide a LOGICAL variable or a comparison.

        Returns True, False, or None when the conditions do not decide it.
        """
        kind = kind_of(node)
        if kind in {"Name", "Data_Ref"} and normalize(node) in self.truths:
            return self.truths[normalize(node)]

        if kind == "Level_4_Expr" and str(node.items[1]).upper() in _RELATIONS:
            left, right = (
                self._find_value(node.items[0]),
                self._find_value(node.items[2]),
            )
            if left is not None and right is not None:
                return _RELATIONS[str(node.items[1]).upper()](left, right)

            relation = _SYMBOLS.get(
                str(node.items[1]).upper(), str(node.items[1])
            )
            if right is not None and normalize(node.items[0]) in self.bounds:
                return self._decide_from_bounds(
                    normalize(node.items[0]), relation, right
                )

            if left is not None and normalize(node.items[2]) in self.bounds:
                return self._decide_from_bounds(
                    normalize(node.items[2]), _MIRRORED[relation], left
                )

        return None


def _decides(node: Base, conditions: Decider, one_line: bool) -> bool:
    """
    Tell whether the conditions decide an IF somewhere in ``node``.

    An IF statement counts only with ``one_line``.
    """
    kinds = {
        "If_Then_Stmt",
        "Else_If_Stmt",
        *(("If_Stmt",) if one_line else ()),
    }
    return any(
        kind_of(item) in kinds and conditions.decide(item.items[0]) is not None
        for item in walk(node)
    )


def _collect_leading_lines(
    comments: Iterable[Base], lines: Sequence[str]
) -> list[str]:
    """
    Collect the lines of the comments that the parser put in front of a
    construct.

    Blank lines among them count too, but only lines of their own do: a
    comment at the end of the line before belongs to that line, which is
    written with its statement.
    """
    found: list[str] = []
    for item in comments:
        if getattr(item, "item", None) is None:
            continue

        text = lines[get_item_span(item)[0] - 1 : get_item_span(item)[1]]
        if all(
            not line.strip() or line.lstrip().startswith("!") for line in text
        ):
            found += text

    return found


class _Branch(NamedTuple):
    """
    A branch of an IF construct: the statement that opens it, its statements,
    and what the conditions say of it.
    """

    header: Base
    body: list[Base]
    value: bool | None


class Folder:
    """
    Writes the source lines of statements with the IFs that conditions decide
    folded away.

    Every decided IF construct is folded, and with ``one_line`` every
    decided IF statement. Lines are written whole and once: a statement on
    a line already written, the second of two on a line or the comment
    after a statement, is written with it. ``covered`` is the last line
    written or folded away, ``decided`` the number of branches and IF
    statements that were decided. A decided IF must have its first and last
    lines to itself: ValueError otherwise.
    """

    def __init__(
        self, lines: Sequence[str], conditions: Decider, one_line: bool = False
    ) -> None:
        self.lines, self.conditions, self.one_line = lines, conditions, one_line
        self.covered = 0
        self.decided = 0

    def fold(self, nodes: Iterable[Base]) -> list[str]:
        """Write the lines of ``nodes`` with their decided IFs folded away."""
        output: list[str] = []
        for node in nodes:
            first, last = read_statement_span(node)
            kind = kind_of(node)
            if (
                self.one_line
                and kind == "If_Stmt"
                and (value := self.conditions.decide(node.items[0])) is not None
            ):
                self._check_alone(first, last)
                self.decided += 1
                if value:
                    output.append(
                        read_indent(self.lines[first - 1])
                        + str(node.items[1])
                        + "\n"
                    )

                self.covered = max(self.covered, last)
            elif kind == LOOP and _decides(
                node, self.conditions, self.one_line
            ):
                output += self._fold_loop(node)
            elif kind == "If_Construct" and _decides(
                node, self.conditions, self.one_line
            ):
                output += self._fold_if_construct(node, first, last)
            else:
                # Nothing in it is decided: it stays as it is, wherever its
                # lines stand.
                output += self._write_unwritten_lines(first, last)

        return output

    def _write_unwritten_lines(self, first: int, last: int) -> list[str]:
        """
        Write those of the lines ``first`` to ``last`` that are not yet written
        or folded away.

        They count as written from then on.
        """
        if last <= self.covered:
            return []

        lines = list(self.lines[max(first, self.covered + 1) - 1 : last])
        self.covered = last
        return lines

    def _check_alone(self, first: int, last: int) -> None:
        """
        Check that a decided IF has its first and last lines to itself.

        Raises ValueError where it shares one with another statement.
        """
        if shares_lines(self.lines[first - 1 : first]) or shares_lines(
            self.lines[last - 1 : last]
        ):
            raise ValueError(
                "A decided IF shares a line with another statement: "
                + self.lines[first - 1].strip()
            )

    def _fold_loop(self, node: Base) -> list[str]:
        """
        Write a loop whose body holds decided branches, with those folded away.

        They are decided like any others. What lies between the loop's
        statements stays as it is.
        """
        position = next(
            index
            for index, item in enumerate(node.content)
            if kind_of(item) == "Nonlabel_Do_Stmt"
        )
        opening, ending = node.content[position], node.content[-1]
        output = _collect_leading_lines(node.content[:position], self.lines)
        output += self._write_unwritten_lines(*get_item_span(opening))
        for item in node.content[position + 1 : -1]:
            if kind_of(item) == "Comment":
                continue

            output += self._write_unwritten_lines(
                self.covered + 1, read_statement_span(item)[0] - 1
            )
            output += self.fold([item])

        return output + self._write_unwritten_lines(
            self.covered + 1, get_item_span(ending)[1]
        )

    def _fold_if_construct(
        self, node: Base, first: int, last: int
    ) -> list[str]:
        """
        Write an IF construct without the branches that the conditions rule out.

        Where they rule out every branch before one they choose, the
        statements of that branch are all that is written. Otherwise a branch
        they rule out goes, a branch they choose becomes the ELSE, and an
        ELSE IF that is now the first branch becomes the IF. With
        ``bc(west) == PERIODIC`` known:

            if (mode==2) then
              u(1) = 0
            else if (bc(west)/=PERIODIC) then
              u(1) = 2
            else
              u(1) = 3
            end if

        becomes

            if (mode==2) then
              u(1) = 0
            else
              u(1) = 3
            end if
        """
        self._check_alone(first, last)
        output: list[str] = []
        branches: list[tuple[Base, list[Base]]] = []
        for item in node.content:
            if kind_of(item) in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}:
                branches.append((item, []))
            elif kind_of(item) == "End_If_Stmt":
                break
            elif branches:
                branches[-1][1].append(item)
            else:
                # A comment the parser attached in front of the construct's
                # first statement.
                output += _collect_leading_lines([item], self.lines)

        kept: list[_Branch] = []
        for header, body in branches:
            value = (
                True
                if kind_of(header) == "Else_Stmt"
                else self.conditions.decide(header.items[0])
            )
            if value is False:
                self.decided += 1
                continue

            kept.append(_Branch(header, body, value))
            if value:
                self.decided += kind_of(header) != "Else_Stmt"
                break

        if kept and kept[0].value:
            self.covered = max(self.covered, get_item_span(kept[0].header)[1])
            output += self.fold(kept[0].body)
        elif kept:
            for position, branch in enumerate(kept):
                start, stop = get_item_span(branch.header)
                text = list(self.lines[start - 1 : stop])
                if branch.value:
                    text = [read_indent(text[0]) + "else\n"]
                elif position == 0 and kind_of(branch.header) == "Else_If_Stmt":
                    text = [
                        re.sub(
                            r"(?i)^(\s*)else\s*if\b", r"\1if", text[0], count=1
                        ),
                        *text[1:],
                    ]

                output += text
                self.covered = max(self.covered, stop)
                output += self.fold(branch.body)

            end = get_item_span(node.content[-1])
            output += self.lines[end[0] - 1 : end[1]]

        # The construct's lines are written or folded away, the comment after
        # its END IF with them.
        self.covered = max(self.covered, last)
        return output


def specialize(
    text: str,
    procedures: Iterable[str],
    conditions: Sequence[str],
    constants: IntegerConstants,
) -> str:
    """
    Give each of ``procedures`` a specialization, a second body for the case
    that ``conditions`` hold.

    ``procedures`` are routine keys of ``text``, written ``module::name`` (see
    ``procedures.collect_unit_names``). ``conditions`` are Fortran comparisons
    ``<expression> <relation> <integer constant>``, or LOGICAL variables and
    their negations, that the routines can evaluate; ``constants`` are the
    integer named constants of the sources (see
    ``named_constants.collect_integer_constants``), of which a routine reads
    those that it sees. An IF branch is folded when the conditions decide it.
    A routine tests the conditions once at entry and runs the original body
    when they do not hold, so nothing it calls may change what they test: that
    is not checked where a callee reaches a tested variable as a module
    variable or by host association.

    Raises ValueError when the conditions decide no branch of a routine, when
    a condition calls a function other than an intrinsic one, or when a
    tested variable is one that the routine's statements cannot speak for:
    the sources do not show its declaration, or it is VOLATILE,
    ASYNCHRONOUS, BIND(C), a coarray, or in COMMON or EQUIVALENCE (see
    ``_find_tested_variables``).
    Raises it too when a statement of a routine may change a tested variable
    by any of its names, or a name whose meaning the sources do not show
    (see ``associations.list_changes`` and
    ``associations.Scopes.find_variable``).
    A statement may change a tested variable also where it passes the
    variable to a function reference or defined operation (see
    ``associations.calls_function``), targets it with a pointer assignment,
    changes a variable that may alias it through TARGET or POINTER, or makes
    it VOLATILE or ASYNCHRONOUS in a BLOCK construct.
    Raises it as well when a statement gives a tested name to an index or to
    an associate name of another variable, reads a namelist group whose
    objects the sources do not show, or when the body cannot be written
    twice.
    """
    scopes = {
        scope.qualified: scope for scope in list_procedures(parse_fortran(text))
    }
    lines = text.splitlines(keepends=True)
    modules = Modules(constants.resolver)
    edits: list[Edit] = []
    for name in procedures:
        scope = scopes.get(name.lower())
        if scope is None:
            raise ValueError(f"Expected the procedure {name} to specialize")

        known = Conditions(conditions, constants.find_values(scope))
        edits.append(
            _specialize_procedure(
                scope, Names(scope, modules), name, lines, conditions, known
            )
        )

    return "".join(apply_edits(lines, edits, ties_by_text=True))


def _refuse_calling_conditions(
    conditions: Iterable[str], scopes: Scopes, name: str
) -> None:
    """
    Refuse conditions of the routine ``name`` that call a function that is
    not intrinsic, as ``get_mode() == 1`` does: it may read what no tested
    variable shows.

    ``abs(mode) == 1`` is kept.
    """
    for text in conditions:
        condition = parse_alone(Fortran2003.Expr, text)
        if any(calls_function(node, node, scopes) for node in walk(condition)):
            raise ValueError(
                f"An assumed condition of {name} calls a function: {text}"
            )


def _find_tested_variables(
    known: Conditions, names: Names, name: str
) -> frozenset[Variable]:
    """
    Find the variables that the conditions ``known`` test in the routine
    ``name``, whose names are ``names``, without named constants.

    Raises ValueError where a tested variable is one that the routine's
    statements cannot speak for: the sources do not show what its name means
    or where it is declared, or code may reach it without naming it, as it
    may a VOLATILE variable (see ``Names.find_exposure``).
    """
    tested: set[Variable] = set()
    for base in sorted(
        {path[0] for path in known.paths} - known.constants.keys()
    ):
        variable = names.find_variable(base)
        if variable is UNKNOWN:
            raise ValueError(
                f"An assumed condition of {name} tests {base}, whose meaning the sources do not show"
            )
        if variable is None:
            raise ValueError(
                f"An assumed condition of {name} tests {base}, whose declaration no source shows"
            )

        exposure = names.find_exposure(base)
        if exposure is not None:
            raise ValueError(
                f"An assumed condition of {name} tests {base}, which is {exposure}"
            )
        tested.add(variable)
    return frozenset(tested)


def _collect_tested_paths(node: Base) -> list[list[str]]:
    """
    Collect the variable paths that a tested expression reads:
    ``[["cfg", "mode"]]`` for ``cfg%mode``, ``[["bc"], ["west"]]`` for
    ``bc(west)``.
    """
    kind = kind_of(node)
    if kind in {"Data_Ref", "Part_Ref"}:
        path = read_path(node)
        nested = [
            sub
            for part in list_path_parts(node)
            if kind_of(part) == "Part_Ref"
            and (subscripts := get_argument_list(part)) is not None
            for sub in _collect_tested_paths(subscripts)
        ]
        return ([path] if path is not None else []) + nested
    if kind == "Name":
        return [[str(node).lower()]]
    return [
        path
        for child in list_children(node)
        for path in _collect_tested_paths(child)
    ]


def _may_alias_tested(
    statement: Base,
    calls: Sequence[Base],
    aliasing: Aliasing,
    scopes: Scopes,
) -> bool:
    """
    Tell whether ``statement`` may change a tested variable through pre-existing
    TARGET or POINTER aliasing.
    """
    if not (aliasing.target or aliasing.pointer):
        return False

    references = [
        *list_changed_references(statement),
        *(
            ref
            for call in calls
            for ref in list_call_argument_references(call, scopes)
        ),
    ]
    # A store through a pointer, or into a TARGET dummy, which may share its
    # storage with another TARGET.
    return any(
        scopes.may_designate_pointer(ref.node, ref.node)
        or (ref.whole_object and scopes.may_hold_pointer(ref.node, ref.node))
        or scopes.may_designate_target(ref.node, ref.node)
        for ref in references
    )


def _list_exposed_names(statement: Base) -> list[Change]:
    """
    List the names that a VOLATILE or ASYNCHRONOUS statement of a BLOCK
    construct gives the attribute, each at the construct: while it runs,
    code may change them without naming them.
    """
    if kind_of(statement) not in {"Volatile_Stmt", "Asynchronous_Stmt"}:
        return []

    block = next(
        above
        for above in walk_ancestors(statement)
        if kind_of(above) == "Block_Construct"
    )
    return [Change(name, block) for name in list_entity_names(statement)]


def _list_targeted_names(statement: Base) -> set[str]:
    """
    List the lower-case base names that pointer assignments in ``statement``
    target: ``mode`` for ``p => mode``, ``p => mode(1)``, or ``p => mode(1:2)``.
    """
    targeted: set[str] = set()
    for item in walk(statement, Fortran2003.Pointer_Assignment_Stmt):
        target = unwrap_substring(get_pointer_target(item))
        first = list_path_parts(target)[0]
        path = read_path(unwrap_substring(first))
        if path is not None:
            targeted.add(path[0])
    return targeted


def _specialize_procedure(
    procedure: Procedure,
    names: Names,
    name: str,
    lines: Sequence[str],
    conditions: Iterable[str],
    known: Conditions,
) -> Edit:
    """
    Give one routine its specialization for the case that ``known`` holds.

    Returns the edit that writes the body twice, as the module shows:
    ``names`` are those of ``procedure``, ``conditions`` the texts that the
    IF tests, and ``known`` what they decide. Raises ValueError as
    ``specialize`` says.
    """
    execution = find_part(procedure.node, "Execution_Part")
    if execution is None:
        raise ValueError(f"Procedure {name} has no executable statements")

    scopes = Scopes(procedure, names)
    aliasing = names.read_aliasing(known.paths)

    _refuse_calling_conditions(conditions, scopes, name)
    tested = _find_tested_variables(known, names, name)

    for node in walk(execution):
        item = getattr(node, "item", None)
        if item is not None and (
            getattr(item, "label", None) is not None
            or getattr(item, "name", None)
        ):
            raise ValueError(
                f"Procedure {name} has a labelled or named statement; its body cannot be written twice"
            )

        # A statement counts with its parts, such as its specifiers.
        if not kind_of(node).endswith("_Stmt"):
            continue

        # The conditions are tested once, at entry: the body must not be able to
        # change them.
        changes = list_changes(node, procedure, names)
        unknown = changes.describe_unknown_groups()
        if unknown is not None:
            raise ValueError(
                f"Procedure {name} {unknown}: " + collapse_blanks(node)
            )

        # Each name that the statement may change, targets with a pointer,
        # passes to a function or makes VOLATILE, with the node whose scopes
        # say what it means.
        calls = [
            expr for expr in walk(node) if calls_function(expr, expr, scopes)
        ]
        changed = [
            *changes.named,
            *(Change(target, node) for target in _list_targeted_names(node)),
            *_list_exposed_names(node),
            *(
                Change(called, node)
                for expr in calls
                for called in list_names_in(expr)
            ),
        ]
        changed_variables = {
            scopes.find_variable(change.name, change.at) for change in changed
        } | changes.object_variables

        # Where the body gives a tested name to another variable, an IF on
        # that name could be decided as if it tested the variable.
        hiding = {
            item.name for item in list_given_names(node) if not item.whole
        }

        # A name whose meaning the sources do not show may be another name of
        # a tested variable.
        changes_tested = UNKNOWN in changed_variables or bool(
            changed_variables & tested
        )
        if (
            hiding & known.names
            or changes_tested
            or _may_alias_tested(node, calls, aliasing, scopes)
        ):
            raise ValueError(
                f"Procedure {name} may change what an assumed condition tests: "
                + collapse_blanks(node)
            )

    first, last = read_statement_span(execution)
    folder = Folder(lines, known)
    folded = folder.fold(execution.content)
    if not folder.decided:
        raise ValueError(f"The assumed conditions decide no branch of {name}")

    original = list(lines[first - 1 : last])
    indent = read_indent(original[0])
    test = (" .and. &\n" + indent + "    ").join(
        "(" + condition.strip() + ")" for condition in conditions
    )
    return Edit(
        first,
        last,
        [
            f"{indent}if ({test}) then\n",
            *folded,
            f"{indent}else\n",
            *original,
            f"{indent}end if\n",
        ],
    )
