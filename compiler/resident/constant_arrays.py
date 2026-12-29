"""
Read an array that is only ever given one constant as that constant.

A routine may keep a mask in an array of its own that, the way it is called,
holds one value everywhere: a version without an optional argument, for
instance, is left with the default of what the argument would have refined:

    integer, allocatable :: use(:, :)
    allocate(use(0:m, 1:n))
    do j = 1, n
      do i = 0, m
        use(i, j) = 1
      end do
    end do
    do j = 1, n
      do i = 1, m
        if (use(i - 1, j) /= 0) u(i, j) = u(i, j) + t(i - 1, j)
      end do
    end do
    deallocate(use)

On a device such an array is a field that one nest writes and another reads
back. Every statement that gives the array a value gives it the same constant,
so an element that has a value has that one, and a read of an element that has
none is no valid read. Each read becomes the constant, and the statements that
assign, allocate and deallocate the array go with its declaration, together
with the loops and the IF constructs that they leave empty:

    do j = 1, n
      do i = 1, m
        if (1 /= 0) u(i, j) = u(i, j) + t(i - 1, j)
      end do
    end do

An emptied construct stays where its condition or its bounds call a function,
or it holds a directive that does not go with a loop. A loop that goes takes
its directives with it. Labels stay on CONTINUE statements, since a GOTO may
name them.

The array is an allocatable INTEGER or LOGICAL array of default kind that the
routine declares for itself and that is no dummy argument. It stays where
anything but assignments of one constant to it or to its elements could give it
a value, or where it is used other than element by element: as an argument, in
input or output, in an inquiry, or by an internal routine. It also stays where a
loop that would go leaves its variable to another statement or routine.
A statement that names the array and would go keeps it if it has a label,
shares its lines or calls a function. A read that continues over lines or
calls a function in a subscript keeps it too. The record holds the reason.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base

from compiler.frontend.changed_references import list_reassociated_objects
from compiler.frontend.openmp import (
    LOOP_CONSTRUCTS,
    NAME,
    Directive,
    join_directive,
    read_openmp_line,
    read_parts,
)
from compiler.frontend.syntax import (
    find_parent_begun_by,
    find_statement_of,
    get_assignment_target,
    get_condition,
    get_conditional_statement,
    get_label,
    get_parent,
    get_reference_name,
    kind_of,
    list_children,
    list_written_in,
    require_part,
    walk_ancestors,
    walk_nodes,
    widen_to_one_line_if,
)
from compiler.resident.editing import (
    Code,
    Edit,
    compile_name_pattern,
    read_indent,
    shares_lines,
    wrap_statement,
)
from compiler.resident.routines import (
    LOOP,
    Loop,
    Rewrite,
    RoutinePatterns,
    collect_escaping_names,
    list_dummy_names,
    list_names_in,
    list_type_declarations,
    normalize,
    read_declarations,
    read_line_span,
)
from compiler.scopes.resident_syntax import (
    collect_assigned_names,
    find_target_base,
)
from compiler.scopes.segments import REDUCTION_LINE, is_loop_marker

from .associations import Scopes, calls_function
from .callees import OperandRanks, may_run_redefined_operator
from .names import (
    DEFINED_OPERATIONS,
    ELEMENTAL,
    Modules,
    Names,
    Reach,
    Unchanged,
    list_subscripts,
)

# A constant an element can be read as: an integer without a kind, or a truth
# value.
_INTEGER = re.compile(r"[+-]?\d+")
_LOGICAL = re.compile(r"\.(?:true|false)\.")

# A choice between two constants that a constant decides, as the pass for
# private LOGICAL arrays writes one.
_CHOICE = re.compile(r"merge\(([^,()]+),([^,()]+),\.(true|false)\.\)")

# The statements that may read an element: none of them gives its arguments a
# value.
_READING = frozenset(
    {
        "Assignment_Stmt",
        "If_Stmt",
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Nonlabel_Do_Stmt",
        "Select_Case_Stmt",
        "Case_Stmt",
    }
)


class _Varied(Unchanged):
    """
    An array is given more than one constant: it is none that this pass looks
    at.
    """


class ConstantArrayRecord(TypedDict):
    """
    An array that only one constant is assigned to: read as that ``constant``,
    or the ``reason`` it stays.
    """

    routine: str
    array: str
    constant: NotRequired[str]
    reason: NotRequired[str]


def _read_constant(value: Base, logical: bool) -> str:
    """
    Read the constant that an assigned expression is, as a read of an element
    is then written.

    ``logical`` says that the array is LOGICAL, not INTEGER. For ``(+1)`` and
    for ``merge(1, 0, .true.)`` the constant is ``1``. Raises ``_Varied``, an
    ``Unchanged``, for an expression that is no such constant.
    """
    text = normalize(value)
    while text.startswith("(") and text.endswith(")") and "(" not in text[1:-1]:
        text = text[1:-1]

    chosen = _CHOICE.fullmatch(text)
    if chosen is not None:
        text = chosen.group(1) if chosen.group(3) == "true" else chosen.group(2)

    if not (_LOGICAL if logical else _INTEGER).fullmatch(text):
        raise _Varied("it is assigned more than a constant")

    return text.lstrip("+") if not logical else text


def _calls(node: Base, scopes: Scopes) -> bool:
    """
    Tell whether an expression may call a function that is no intrinsic one, by
    its name or through an operator.
    """
    return any(
        calls_function(item, node, scopes)
        or may_run_redefined_operator(item, scopes)
        for item in walk_nodes(node)
    )


def _list_content(node: Base) -> list[Base]:
    """
    List the statements and constructs a construct holds, without its own
    statements and without comments.

    Its own statements are those that open and close a loop or an IF
    construct, such as ``do i = 1, n`` and ``end do``.
    """
    own = {
        "Nonlabel_Do_Stmt",
        "End_Do_Stmt",
        "If_Then_Stmt",
        "End_If_Stmt",
        "Comment",
    }
    return [item for item in node.content if kind_of(item) not in own]


# Blanks between OpenMP directive words are optional in Fortran.
_LOOP_NAMES = frozenset(
    name.replace(" ", "")
    for name in (
        *LOOP_CONSTRUCTS,
        "target parallel do",
        "target parallel do simd",
        "target teams distribute parallel do",
        "target teams distribute parallel do simd",
    )
)


def _read_openmp(lines: Sequence[str], index: int) -> Directive | None:
    """Read an OpenMP directive starting at the given line index."""
    if (
        index == len(lines)
        or (opening := read_openmp_line(lines[index])) is None
    ):
        return None
    following = ((i, lines[i]) for i in range(index + 1, len(lines)))
    directive = join_directive(index, opening, following)
    if directive is None:
        raise Unchanged("unclear OpenMP loop directives")
    return directive


def _is_comment(line: str) -> bool:
    """OpenMP ignores all other comments, including !$fort directives."""
    return not line.strip() or line.lstrip().startswith("!")


def _find_comment_start(lines: Sequence[str], first: int) -> int:
    """Find the start index of the comments before line ``first``."""
    start = first - 1
    while start and _is_comment(lines[start - 1]):
        start -= 1
    return start


def _check_statement_directives(statement: Base, lines: Sequence[str]) -> None:
    """Keep a statement that an OpenMP directive such as ATOMIC may govern."""
    first, _ = read_line_span(statement)
    index = _find_comment_start(lines, first)
    while index < first - 1:
        directive = _read_openmp(lines, index)
        if directive is None:
            index += 1
            continue
        if not directive.words.startswith("end "):
            raise Unchanged("an OpenMP directive governs a statement")
        index = directive.lines[-1] + 1


def _check_loop_clauses(directive: Directive, words: str) -> None:
    """Drop only known clauses with simple names or literal arguments."""
    parts = read_parts(directive.text)
    if not parts:
        raise Unchanged("unclear OpenMP loop directives")

    for part in parts[len(words.split()) :]:
        if part.word not in {
            "collapse",
            "default",
            "if",
            "nowait",
            "num_threads",
            "ordered",
            "private",
            "safelen",
            "schedule",
            "shared",
            "simdlen",
        } or any(
            token != ","
            and not NAME.fullmatch(token)
            and not _INTEGER.fullmatch(token)
            and not _LOGICAL.fullmatch(token.lower())
            for token in part.arguments or ()
        ):
            raise Unchanged("an OpenMP loop clause may have effects")


def _list_loop_directives(loop: Base, lines: Sequence[str]) -> set[int]:
    """List directives to remove, raising Unchanged for unclear ownership."""
    first, last = read_line_span(loop)
    start = _find_comment_start(lines, first)
    attached: set[int] = set()
    name = ""
    while start < first - 1:
        line = lines[start]
        opening = _read_openmp(lines, start)
        if opening is None:
            if is_loop_marker(line) or REDUCTION_LINE.match(line):
                attached.add(start + 1)
            start += 1
            continue

        start = opening.lines[-1] + 1
        words = opening.words
        if words.startswith("end "):
            continue

        # Drop trailing clauses without arguments, as in "do ordered".
        while words and words.replace(" ", "") not in _LOOP_NAMES:
            words = words.rpartition(" ")[0]
        if not words or name:
            raise Unchanged("unclear OpenMP loop directives")
        _check_loop_clauses(opening, words)
        name = words.replace(" ", "")
        attached.update(i + 1 for i in opening.lines)

    if name:
        for index in range(last, len(lines)):
            if not _is_comment(lines[index]):
                break
            closing = _read_openmp(lines, index)
            if closing is None:
                continue
            words = closing.words.removesuffix(" nowait").replace(" ", "")
            if not words or (words.startswith("end") and words != "end" + name):
                raise Unchanged("unclear OpenMP loop directives")
            if words == "end" + name:
                _check_loop_clauses(closing, closing.words)
                attached.update(i + 1 for i in closing.lines)
            break
    return attached


def _holds_directive(
    node: Base, lines: Sequence[str], removed: set[int]
) -> bool:
    """
    Check for surviving directives between the opening and closing lines.

    fparser can put a leading comment in the construct it precedes.
    """
    first, last = read_line_span(node)
    return any(
        number not in removed and lines[number - 1].lstrip().startswith("!$")
        for number in range(first + 1, last)
    )


def _goes(node: Base, gone: Mapping[int, Base]) -> bool:
    """Tell whether a node, or a construct that holds it, is among ``gone``."""
    return any(id(part) in gone for part in (node, *walk_ancestors(node)))


def _mark_gone(node: Base, gone: dict[int, Base], lines: Sequence[str]) -> None:
    """
    Note in ``gone`` a statement or a construct that goes.

    Raises ``Unchanged`` for a statement that does not stand on lines of its
    own, has a label or may leave a directive behind.
    """
    first, last = read_line_span(node)
    simple = kind_of(node) not in {LOOP, "If_Construct"}
    if get_label(node) is not None or (
        simple and shares_lines(lines[first - 1 : last])
    ):
        raise Unchanged(
            "a statement that names it shares its lines, or has a label"
        )

    if kind_of(node) != LOOP:
        _check_statement_directives(node, lines)
    if simple and _holds_directive(node, lines, set()):
        raise Unchanged("a directive interrupts a statement")

    gone[id(node)] = node


def _mark_emptied(
    gone: dict[int, Base],
    removed: set[int],
    lines: Sequence[str],
    scopes: Scopes,
) -> None:
    """
    Note in ``gone`` the loops and the IF constructs of one branch that hold
    nothing but what goes: they go too.

    A construct stays if it holds a directive that stays or its opening
    statement calls a function.
    """
    for node in list(gone.values()):
        for parent in walk_ancestors(node):
            if id(parent) in gone:
                continue
            if kind_of(parent) == LOOP:
                statement = Loop(parent).statement
            elif kind_of(parent) == "If_Construct" and not any(
                kind_of(item) in {"Else_If_Stmt", "Else_Stmt"}
                for item in parent.content
            ):
                statement = require_part(parent, "If_Then_Stmt")
            else:
                break

            if (
                any(id(item) not in gone for item in _list_content(parent))
                or _calls(statement, scopes)
                or _holds_directive(parent, lines, removed)
            ):
                break

            if kind_of(parent) == LOOP:
                removed.update(_list_loop_directives(parent, lines))
            _mark_gone(parent, gone, lines)


def _check_directives(
    lines: Sequence[str],
    routine: Base,
    removed: set[int],
    reads: Mapping[str, str],
    array: str | None,
) -> None:
    """Check directives that stay for array names and loop variable reads."""
    first, last = read_line_span(routine)
    named = compile_name_pattern(array) if array else None
    observes = compile_name_pattern(reads) if reads else None
    index = first - 1
    while index < last:
        line = lines[index]
        if index + 1 in removed or not line.lstrip().startswith("!$"):
            index += 1
            continue
        if re.match(r"\s*!\$\s*&", line):
            raise Unchanged("an OpenMP conditional line may split a name")

        directive = _read_openmp(lines, index)
        index = directive.lines[-1] + 1 if directive else index + 1
        text = directive.text if directive else line
        if named and named.search(text):
            raise Unchanged("a directive names it")

        if not observes or is_loop_marker(line):
            continue
        if directive and (parts := read_parts(text)):
            text = " ".join(
                token
                for part in parts
                if part.word not in {"private", "shared"}
                for token in part.arguments or ()
            )
        if match := observes.search(text):
            # Case-insensitive matches can include Unicode such as ı for i.
            reason = reads.get(
                match[0].lower(), "a directive may read a loop variable"
            )
            raise Unchanged(reason)


def _check_removal(
    gone: Mapping[int, Base],
    removed: set[int],
    execution: Base,
    lines: Sequence[str],
    scopes: Scopes,
    array: str | None = None,
) -> None:
    """
    Check whether a directive or statement needs what would go.

    Only a local scalar that no internal routine names can be checked by
    looking at the routine's own statements alone.
    """
    counted = {
        variable
        for node in gone.values()
        if kind_of(node) == LOOP
        and (variable := Loop(node).variable) is not None
    }
    groups = scopes.names.resolver.find_scope_names(
        scopes.routine.node
    ).namelists
    namelists: dict[str, str] = {}
    for group, names in groups.items():
        if array is not None and array in names:
            raise Unchanged(f"namelist {group} names it")
        if members := counted & names:
            namelists[group] = (
                f"namelist {group} names loop variable {min(members)}"
            )

    reads = {
        name: f"a directive reads loop variable {name}" for name in counted
    }
    _check_directives(
        lines, scopes.routine.node, removed, reads | namelists, array
    )
    escaping = collect_escaping_names(scopes.routine.node)
    for name in sorted(counted):
        if name in escaping or not scopes.names.is_own_scalar(name):
            raise Unchanged(f"loop variable {name} is not local to one call")
        if scopes.names.find_reach(name) != Reach.NOTHING:
            raise Unchanged(f"an internal routine names loop variable {name}")

    for item in walk_nodes(execution):
        if kind_of(item) != "Name":
            continue

        name = str(item).lower()
        if name in namelists:
            raise Unchanged(namelists[name])
        if name not in counted or _goes(item, gone):
            continue

        statement = find_statement_of(item)

        # A statement that stays may count with the variable, stand in a loop
        # that does, or assign it.
        counts = (
            kind_of(statement) == "Nonlabel_Do_Stmt"
            and Loop(get_parent(statement)).variable == name
            and not any(
                part is item
                for bound in Loop(get_parent(statement)).limits
                for part in walk_nodes(bound)
            )
        )
        inside = any(
            kind_of(part) == LOOP and Loop(part).variable == name
            for part in walk_ancestors(
                get_parent(statement)
                if kind_of(statement) == "Nonlabel_Do_Stmt"
                else statement
            )
        )
        if not (
            counts
            or inside
            or (
                kind_of(statement) == "Assignment_Stmt"
                and statement.items[0] is item
            )
        ):
            raise Unchanged(
                f"a loop that would go leaves {name} to a later statement"
            )


def _mask_split_names(code: Code) -> str:
    """Keep either half of ``u&\n&se`` from matching as a separate name."""
    return re.sub(
        r"\b\w+(?:&\s*&\w+)+", lambda match: " " * len(match[0]), code.masked
    )


class _Read(NamedTuple):
    """An element reference and the statement that uses it."""

    reference: Base
    statement: Base


class _Array:
    """
    One array of a routine that may hold one constant: what goes, and what its
    reads become.
    """

    def __init__(
        self,
        name: str,
        logical: bool,
        execution: Base,
        lines: Sequence[str],
        scopes: Scopes,
    ) -> None:
        self.name, self.lines, self.scopes = name, lines, scopes

        # The constant that every assignment gives the array.
        # None until an assignment is seen.
        self.constant: str | None = None

        # The statements and constructs that go, by id.
        self.gone: dict[int, Base] = {}

        writes: list[Base] = []
        reads: list[_Read] = []
        others: list[Base] = []
        for item in walk_nodes(execution):
            if kind_of(item) != "Name" or str(item).lower() != name:
                continue

            statement = find_statement_of(item)
            if kind_of(statement) == "If_Stmt":
                action = get_conditional_statement(statement)
                if any(part is action for part in walk_ancestors(item)):
                    statement = action

            kind = kind_of(statement)
            if kind in {"Allocate_Stmt", "Deallocate_Stmt"} and any(
                item is changed
                for changed in list_reassociated_objects(statement)
            ):
                writes.append(statement)
                continue

            reference = find_parent_begun_by(item, "Part_Ref")
            variable = reference or item
            if (
                kind == "Assignment_Stmt"
                and get_assignment_target(statement) is variable
            ):
                self._note_assignment(statement, logical)
                writes.append(statement)
            elif reference is not None:
                reads.append(_Read(reference, statement))
            else:
                others.append(item)

        if self.constant is None:
            raise Unchanged("nothing assigns it a constant")

        # Only check whether statements can go once all assignments agree.
        for statement in writes:
            if kind_of(statement) == "Assignment_Stmt":
                whole = widen_to_one_line_if(statement)
                if _calls(whole, self.scopes):
                    raise Unchanged(
                        "a statement that assigns it calls a function"
                    )
                _mark_gone(whole, self.gone, self.lines)
            else:
                self._note_allocation(statement)

        self.directives: set[int] = set()
        _mark_emptied(self.gone, self.directives, lines, scopes)
        continued: Counter[tuple[int, int]] = Counter()
        for read in reads:
            if not _goes(read.reference, self.gone):
                self._check_read(read.reference, read.statement)
                first, last = read_line_span(find_statement_of(read.reference))
                if first != last:
                    continued[first, last] += 1

        for (first, last), count in continued.items():
            self._check_line_breaks(first, last, count)

        if any(not _goes(item, self.gone) for item in others):
            raise Unchanged("it is used by more than its elements")

        _check_removal(
            self.gone, self.directives, execution, lines, scopes, name
        )

    def _note_allocation(self, statement: Base) -> None:
        """
        Note that the statement which allocates or deallocates the array goes.

        Raises ``Unchanged`` where the statement cannot go: it names other
        arrays or options, its bounds or condition call a function, or the
        condition needs the array.
        """
        typed, listed, options = (
            statement.items
            if kind_of(statement) == "Allocate_Stmt"
            else (None, *statement.items)
        )
        if (
            typed is not None
            or options is not None
            or len(getattr(listed, "items", ())) != 1
        ):
            raise Unchanged(
                "a statement allocates it with other arrays, or with options"
            )

        if _calls(statement, self.scopes):
            raise Unchanged("its bounds call a function")

        whole = widen_to_one_line_if(statement)
        if whole is not statement:
            condition = get_condition(whole)
            if _calls(condition, self.scopes):
                raise Unchanged("its allocation condition calls a function")
            if self.name in list_names_in(condition):
                raise Unchanged("it is used by more than its elements")

        _mark_gone(whole, self.gone, self.lines)

    def _note_assignment(self, statement: Base, logical: bool) -> None:
        """
        Note the constant that a statement assigns to the array or to one of
        its elements.

        Raises ``_Varied`` where it assigns to a section, no constant or
        another constant than an earlier statement.
        """
        target = statement.items[0]
        if kind_of(target) == "Part_Ref" and any(
            kind_of(item) == "Subscript_Triplet"
            for item in list_subscripts(target)
        ):
            raise _Varied("it is assigned by sections")

        constant = _read_constant(statement.items[2], logical)
        if self.constant not in {None, constant}:
            raise _Varied("it is assigned more than one constant")

        self.constant = constant

    def _check_line_breaks(self, first: int, last: int, count: int) -> None:
        """
        Check that each read in a continued statement fits on one line.

        Replacing a read must leave every line break for its comment. Count
        the matches too, since a line break can split the name itself.
        """
        code = Code(self.lines[first - 1 : last])
        pattern = compile_name_pattern(self.name)
        reads = list(
            code.list_references(pattern, text=_mask_split_names(code))
        )
        if len(reads) != count or any(
            closing is None or "\n" in code.masked[match.start() : closing]
            for match, _, closing in reads
        ):
            raise Unchanged("a read continues over lines")

    def _check_read(self, reference: Base, statement: Base) -> None:
        """
        Check that a read is a plain read of one element.

        Raises ``Unchanged`` for a section or a read of unknown rank, a read
        whose subscripts call a function, a read in a statement that may give
        its arguments a value, and a read as an argument of a function that is
        not an elemental intrinsic one.
        The function of an operator cannot change its operands.
        """
        if kind_of(statement) in {"Assignment_Stmt", "If_Stmt", "If_Then_Stmt"}:
            _check_statement_directives(
                widen_to_one_line_if(statement), self.lines
            )

        rank = OperandRanks(self.scopes).infer_rank(reference)
        if rank.minimum:
            raise Unchanged("it is read by sections")

        if any(
            _calls(item, self.scopes) for item in list_subscripts(reference)
        ):
            raise Unchanged("a subscript that reads it calls a function")

        if not rank.exact:
            raise Unchanged("the rank of a subscript is unknown")

        if kind_of(statement) not in _READING:
            raise Unchanged(f"a {kind_of(statement)} names it")

        for part in walk_ancestors(reference):
            if part is statement:
                break

            if kind_of(part) in DEFINED_OPERATIONS:
                continue

            if calls_function(part, statement, self.scopes) or (
                kind_of(part) == "Intrinsic_Function_Reference"
                and get_reference_name(part) not in ELEMENTAL
            ):
                raise Unchanged("it is an argument of a function")


def _fold(
    execution: Base, lines: Sequence[str], scopes: Scopes
) -> tuple[list[Edit], list[ConstantArrayRecord]]:
    """
    Make the edits that read the arrays of a routine which hold one constant as
    that constant, and a record for each candidate.

    ``execution`` is the executable part of the routine and ``lines`` are the
    lines of its source.
    """
    scope = scopes.routine
    own, dummies = (
        read_declarations(scope.node),
        set(list_dummy_names(scope.node)),
    )

    # What the internal routines name of this one's: not what they declare
    # themselves.
    inner: set[str] = set()
    for item in list_written_in(scope.node):
        inner |= {
            str(part).lower()
            for part in walk_nodes(item)
            if kind_of(part) == "Name"
        } - set(read_declarations(item))

    assigned = collect_assigned_names([execution], target=find_target_base)
    records: list[ConstantArrayRecord] = []
    arrays: list[_Array] = []
    for name, declared in sorted(own.items()):
        dtype = declared.dtype.lower().replace(" ", "")
        if (
            name not in assigned
            or name in dummies
            or declared.bounds is None
            or declared.initialized
            or declared.attributes.replace(" ", "") != "allocatable"
            or dtype not in {"integer", "logical"}
        ):
            continue

        try:
            array = _Array(name, dtype == "logical", execution, lines, scopes)
            if name in inner:
                raise Unchanged("an internal routine names it")
        except _Varied:
            continue
        except Unchanged as kept:
            records.append(
                {
                    "routine": scope.qualified,
                    "array": name,
                    "reason": str(kept),
                }
            )
            continue

        arrays.append(array)

    if not arrays:
        return [], records

    first, last = read_line_span(execution)
    code = Code(lines[first - 1 : last])

    # Where each line begins in the code.
    starts = [0]
    for line in code.masked.split("\n"):
        starts.append(starts[-1] + len(line) + 1)

    # What goes of all of them, and the constructs that only together they leave
    # empty.
    gone: dict[int, Base] = {
        key: node for array in arrays for key, node in array.gone.items()
    }
    directives = {line for array in arrays for line in array.directives}
    together = dict(gone)
    combined = directives.copy()
    try:
        _mark_emptied(together, combined, lines, scopes)
        _check_removal(together, combined, execution, lines, scopes)
        gone, directives = together, combined
    except Unchanged:
        # Such a construct stays, empty.
        pass

    # The numbers of the lines that go.
    removed = {
        number
        for node in gone.values()
        for number in range(
            read_line_span(node)[0], read_line_span(node)[1] + 1
        )
    }

    removed.update(directives)

    changes: list[tuple[int, int, str]] = []

    # What takes the place of the labelled lines of constructs that go.
    label_lines = {
        read_line_span(item)[0]: f"{label} continue\n"
        for node in gone.values()
        for item in list_children(node)
        if (label := get_label(item)) is not None
    }

    masked = _mask_split_names(code)
    for array in arrays:
        assert array.constant is not None

        # A negative constant keeps its sign apart from an operator before it.
        written = (
            array.constant
            if not array.constant.startswith("-")
            else "(" + array.constant + ")"
        )
        pattern = compile_name_pattern(array.name)
        for match, opening, closing in code.list_references(
            pattern, text=masked
        ):
            number = first + bisect_right(starts, match.start()) - 1
            if number in removed or lines[number - 1].lstrip().startswith("!$"):
                continue

            if code.masked[opening : opening + 1] != "(":
                raise ValueError(
                    f"{scope.qualified}: {array.name} is used by more than its elements"
                )

            changes.append(
                (match.start(), code.require_closing(closing) + 1, written)
            )

        records.append(
            {
                "routine": scope.qualified,
                "array": array.name,
                "constant": array.constant,
            }
        )

    applied_until = -1
    for start, end, written in sorted(
        changes, key=lambda change: (change[0], change[0] - change[1])
    ):
        if start < applied_until:
            continue
        code.change(start, end, written)
        applied_until = end
    edits = [
        Edit(
            first,
            last,
            [
                label_lines.get(number, line)
                for number, line in enumerate(code.write_lines(), first)
                if number not in removed or number in label_lines
            ],
        )
    ]

    # Directives around the first or last loop can fall outside the span of
    # the executable statements.
    edits.extend(
        Edit(number, number, [])
        for number in removed
        if not first <= number <= last
    )

    # The declarations lose the arrays, and go where they declare nothing else.
    folded = {array.name for array in arrays}
    for declaration in list_type_declarations(scope.node):
        others, mine = declaration.split(folded)
        if mine:
            start, end = read_line_span(declaration.statement)
            edits.append(
                Edit(
                    start,
                    end,
                    wrap_statement(
                        declaration.write_statement(others),
                        read_indent(lines[start - 1]),
                    )
                    if others
                    else [],
                )
            )

    return edits, records


def fold_constant_arrays(
    text: str, routines: RoutinePatterns, sources: Sequence[str] = ()
) -> tuple[str, list[ConstantArrayRecord]]:
    """
    Read the arrays of the selected routines of one source that hold one
    constant as that constant.

    ``routines`` are ``module::name`` values or globs, as in a selection;
    ``sources`` are the texts of the project's other sources, where names that
    reach a routine through USE statements are declared. Returns the new text
    and a record for each array that was looked at (see the module).
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None or not re.search(r"(?i)\ballocatable\b", text):
        return text, []

    modules = Modules.read(text, sources)
    records: list[ConstantArrayRecord] = []
    for scope, execution in rewrite.list_routines():
        scopes = Scopes(scope, Names(scope, modules))
        edits, noted = _fold(execution, rewrite.lines, scopes)
        rewrite.edits += edits
        records += noted

    return (rewrite.write_result() if rewrite.edits else text), records
