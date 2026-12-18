"""
The specialization of a routine: a second body for the case that declared
conditions hold.

Branches on run-time configuration keep loop nests apart that one launch could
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

from compiler.frontend.syntax import (
    find_part,
    kind_of,
    parse_alone,
    parse_fortran,
    read_argument_list,
    read_item_span,
    read_keyword_argument,
    read_pointer_target,
    walk_ancestors,
)
from compiler.resident.associations import (
    ChangedReference,
    Scopes,
    calls_function,
    list_changed_names,
    list_changed_references,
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
    DEFINED_OPERATIONS,
    Modules,
    Names,
    list_path_parts,
    read_path,
)
from compiler.resident.procedures import (
    LOOP,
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

            key = normalize(node.items[0])
            if relation == "==":
                if self.known.setdefault(key, value) != value:
                    raise ValueError(
                        "Assumed conditions contradict each other: " + text
                    )
            else:
                self.bounds.setdefault(key, []).append((relation, value))

            self.names |= {
                str(name).lower()
                for name in walk(node.items[0], Fortran2003.Name)
            }
            self.paths += _collect_tested_paths(node.items[0])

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

        text = lines[read_item_span(item)[0] - 1 : read_item_span(item)[1]]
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
        output += self._write_unwritten_lines(*read_item_span(opening))
        for item in node.content[position + 1 : -1]:
            if kind_of(item) == "Comment":
                continue

            output += self._write_unwritten_lines(
                self.covered + 1, read_statement_span(item)[0] - 1
            )
            output += self.fold([item])

        return output + self._write_unwritten_lines(
            self.covered + 1, read_item_span(ending)[1]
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
            self.covered = max(self.covered, read_item_span(kept[0].header)[1])
            output += self.fold(kept[0].body)
        elif kept:
            for position, branch in enumerate(kept):
                start, stop = read_item_span(branch.header)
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

            end = read_item_span(node.content[-1])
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
    sources: Sequence[str] = (),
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
    those that it sees. ``sources`` are the texts of the project's other
    sources, used to resolve cross-module arrays and TARGET, POINTER and
    EQUIVALENCE declarations. An IF branch is folded when the conditions decide
    it. A routine tests the conditions once at entry and runs the original body
    when they do not hold, so nothing it calls may change what they test: that
    is not checked where a callee reaches a tested variable as a module
    variable or through COMMON.

    Raises ValueError when the conditions decide no branch of a routine, when
    a statement of a routine may change a variable they name (see
    ``associations.list_changed_names``), passes it or an active associate
    alias to a function reference or defined operation (see
    ``associations.calls_function``), targets it with a pointer assignment,
    changes a variable that may alias it through TARGET, POINTER or
    EQUIVALENCE, or gives its name to an index or to an associate name of
    another variable, or when its body cannot be written twice.
    """
    scopes = {
        scope.qualified: scope for scope in list_procedures(parse_fortran(text))
    }
    modules = Modules(text, sources)
    lines = text.splitlines(keepends=True)
    edits: list[Edit] = []
    for name in procedures:
        scope = scopes.get(name.lower())
        if scope is None:
            raise ValueError(f"Expected the procedure {name} to specialize")

        known = Conditions(conditions, constants.find_values(scope))
        edits.append(
            _specialize_procedure(
                scope.node,
                name,
                lines,
                conditions,
                known,
                Scopes(scope, Names(scope, modules)),
            )
        )

    return "".join(apply_edits(lines, edits, ties_by_text=True))


# AST kinds of variable references that may designate storage.
_REFERENCE_KINDS = frozenset({"Name", "Part_Ref", "Data_Ref", "Substring"})


class _Aliasing(NamedTuple):
    """Whether any tested variable is a TARGET, a POINTER, or in EQUIVALENCE."""

    target: bool
    pointer: bool
    equivalence: bool


def _collect_tested_paths(node: Base) -> list[list[str]]:
    """
    Collect the variable paths that a tested expression reads:
    ``[["cfg", "mode"]]`` for ``cfg%mode``, ``[["bc"], ["west"]]`` for
    ``bc(west)``.
    """
    kind = kind_of(node)
    if kind == "Data_Ref":
        path = read_path(node)
        nested = [
            sub
            for part in node.items
            if kind_of(part) == "Part_Ref"
            for sub in _collect_tested_paths(part.items[1])
        ]
        return ([path] if path is not None else []) + nested
    if kind == "Part_Ref":
        path = read_path(node)
        return ([path] if path is not None else []) + _collect_tested_paths(
            node.items[1]
        )
    if kind == "Name":
        return [[str(node).lower()]]
    children = getattr(node, "items", None)
    if children is None:
        children = getattr(node, "content", ())
    if isinstance(children, str):
        return []
    return [
        path
        for child in children
        if child is not None and not isinstance(child, str)
        for path in _collect_tested_paths(child)
    ]


def _read_tested_aliasing(
    paths: Iterable[Sequence[str]], names: Names
) -> _Aliasing:
    """
    Tell whether any tested variable has the TARGET or POINTER attribute or
    appears in an EQUIVALENCE statement.
    """
    has_target = False
    has_pointer = False
    has_equivalence = False
    for path in paths:
        found = names.find_named(path[0])
        if found is None:
            continue

        has_target = has_target or found.is_target
        has_pointer = has_pointer or found.is_pointer
        has_equivalence = has_equivalence or found.is_equivalenced
        if len(path) > 1 and found.located is not None:
            for end in range(1, len(path)):
                component = names.find_component_of(found, path[1 : end + 1])
                if component is not None:
                    has_pointer = has_pointer or component.is_pointer
                    has_target = has_target or component.is_target
    return _Aliasing(has_target, has_pointer, has_equivalence)


def _list_call_argument_references(expr: Base) -> list[ChangedReference]:
    """
    List the variable references passed to a function reference or defined
    operation ``expr``.
    """
    kind = kind_of(expr)
    if kind in DEFINED_OPERATIONS:
        return [
            ChangedReference(item, True)
            for item in expr.items
            if isinstance(item, Base) and kind_of(item) in _REFERENCE_KINDS
        ]

    found: list[ChangedReference] = []
    if kind == "Data_Ref":
        parts = list_path_parts(expr)
        if kind_of(parts[0]) != "Part_Ref":
            found.append(ChangedReference(parts[0], True))
        call_nodes = [part for part in parts if kind_of(part) == "Part_Ref"]
    else:
        call_nodes = [expr]

    for call in call_nodes:
        listed = read_argument_list(call)
        if listed is None:
            continue

        arguments = getattr(listed, "items", (listed,))
        for argument in arguments:
            keyword = read_keyword_argument(argument)
            value = argument if keyword is None else keyword.value
            if isinstance(value, Base) and kind_of(value) in _REFERENCE_KINDS:
                found.append(ChangedReference(value, True))
    return found


def _may_alias_tested(
    statement: Base,
    calls: Sequence[Base],
    aliasing: _Aliasing,
    scopes: Scopes,
) -> bool:
    """
    Tell whether ``statement`` may change a tested variable through pre-existing
    TARGET, POINTER or EQUIVALENCE aliasing.
    """
    if not (aliasing.target or aliasing.pointer or aliasing.equivalence):
        return False

    references = [
        *list_changed_references(statement),
        *(
            ref
            for call in calls
            for ref in _list_call_argument_references(call)
        ),
    ]
    for ref in references:
        if (aliasing.target or aliasing.pointer) and (
            scopes.may_alias_pointer(ref.node, ref.node)
            or (
                ref.whole_object and scopes.may_hold_pointer(ref.node, ref.node)
            )
        ):
            return True
        if aliasing.pointer and scopes.may_alias_target(ref.node, ref.node):
            return True
        if aliasing.equivalence and scopes.may_alias_equivalenced(
            ref.node, ref.node
        ):
            return True
    return False


def _list_targeted_names(statement: Base) -> set[str]:
    """
    List the lower-case base names that pointer assignments in ``statement``
    target: ``mode`` for ``p => mode`` or ``p => mode(1)``.
    """
    targeted: set[str] = set()
    for item in walk(statement, Fortran2003.Pointer_Assignment_Stmt):
        target = read_pointer_target(item)
        path = read_path(target)
        if path is not None:
            targeted.add(path[0])
        elif kind_of(target) == "Substring":
            targeted.update(list_names_in(target.items[0]))
    return targeted


def _specialize_procedure(
    procedure: Base,
    name: str,
    lines: Sequence[str],
    conditions: Iterable[str],
    known: Conditions,
    scopes: Scopes,
) -> Edit:
    """
    Give one routine its specialization for the case that ``known`` holds.

    Returns the edit that writes the body twice, as the module shows:
    ``conditions`` are the texts that the IF tests, and ``known`` is what
    they decide. Raises ValueError as ``specialize`` says.
    """
    execution = find_part(procedure, "Execution_Part")
    if execution is None:
        raise ValueError(f"Procedure {name} has no executable statements")

    aliasing = _read_tested_aliasing(known.paths, scopes.names)

    # Each associate name of a tested variable, with the construct in which it
    # is that variable under another name.
    aliases: list[tuple[str, Base | None]] = []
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
        # Where the body gives a tested variable's name to another variable,
        # an IF on that name could be decided as if it tested the variable.
        tested = known.names | {
            alias
            for alias, construct in aliases
            if any(above is construct for above in walk_ancestors(node))
        }
        given = list_given_names(node)
        hiding = {item.name for item in given if not item.whole}
        calls = [
            expr for expr in walk(node) if calls_function(expr, expr, scopes)
        ]
        called = {
            called_name for expr in calls for called_name in list_names_in(expr)
        }
        if (
            (
                list_changed_names(node)
                | _list_targeted_names(node)
                | called
                | hiding
            )
            & tested
        ) or _may_alias_tested(node, calls, aliasing, scopes):
            raise ValueError(
                f"Procedure {name} may change what an assumed condition tests: "
                + collapse_blanks(node)
            )

        aliases += [
            (item.name, node.parent) for item in given if item.base in tested
        ]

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
