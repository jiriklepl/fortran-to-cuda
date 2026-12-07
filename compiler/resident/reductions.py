"""Rewrite loop nests that only accumulate scalars so that the device can run them.

A nest such as

    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          p = abs(u(i,j,k)) / dx
          umax = max(umax, p)
          if (v(i,j,k) > 0) count = count + 1
        end do
      end do
    end do

leaves nothing behind but ``umax`` and ``count``. No array element records one
iteration's result, so the nest cannot become an ordinary entry. It is replaced
by nests that can, and a few host statements:

* a nest gives each of up to ``SLOTS`` device threads every ``SLOTS``-th
  iteration of the original nest, in the original order, and stores what the
  thread accumulated in one element of a partial-result array;
* a second nest folds those partial results into ``FINAL`` values;
* the host brings the ``FINAL`` values back and folds them into the variables.

A nest of at most ``DIRECT`` iterations skips the middle step: ``FINAL``
threads take every ``FINAL``-th iteration. Nests that directly follow each
other bring their values back in one trip, unless a later one reads what an
earlier one accumulates. So do the nests over the arrays that loops around a
nest choose (``do j``, ``do i``, ``do k = 1, size(faces(i, j)%points)``): the
loops are written again, to start every array's nests before the one trip and
to fold every array's values after it. The original nest stays in place for
the time the values are not on the device.

A variable that a later nest reads does not come back at all: it is kept as
the one element of an array, the final values are folded into it by a nest,
and the scalar statements and the conditions between the nests that only
it decides are written for the device (``_keep_on_device``).

Maximum, minimum, integer sums and logical accumulation give the same result in
any order, so such nests are rewritten wherever they are found. A sum of reals
depends on the order of its terms: it is rewritten only where the source says
the order is free, with an OpenMP ``reduction`` clause (which the preparation
turns into the directive below) or with the directive itself:

    !$fort reduction(+: total) [private(p, q)]

or in a procedure whose sums the description leaves in any order (its
``reorder_sums``, the ``unordered`` of the passes here).

The device order is fixed, so a run repeats its sums exactly, but they differ
in rounding from a serial host sum. A nest in the body of another loop is
rewritten only with the directive, whatever it accumulates: without it the
outer loop may be a nest whose every iteration accumulates for itself. ``private`` names scalars the nest
assigns that carry no value out of it; without it, such a scalar must be
declared in the procedure and not be named again after the nest.

A nest may also sum into elements of an array that its outer loops choose,
beside whatever else it does:

    !$fort reduction(+: profile)
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          profile(k) = profile(k) + flux(i,j,k)
          ...

Each element is the sum of what one iteration of the loop over ``k`` adds, one
term after another: as an entry, the nest would run the two inner loops inside
each of ``nz`` device threads. Where the directive (or the OpenMP clause) says
the order is free, ``lower_element_sums`` sums per iteration of all the loops
but the innermost first, into an array the procedure keeps, and a nest after it
adds those sums to the elements: the device runs one short loop in each of
many threads, twice. The order is fixed, and it is the same on the host.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import inside, kind_of, parse_fortran, parse_fortran_once, part_of, required_part
from compiler.resident.editing import (
    INDENT,
    Edit,
    Numbered,
    Prefix,
    apply_edits,
    closing_parenthesis,
    code_of,
    comment_of,
    indent_of,
    margin_of,
    name_pattern,
    renamed_lines,
    split_comment,
)
from compiler.resident.procedures import (
    LOOP,
    NEST_STATEMENTS,
    Counting,
    Loop,
    Procedure,
    Selected,
    declarations_end,
    declare,
    escaping_names,
    heading_of,
    line_span,
    names_in,
    normalized,
    procedures_of,
)
from compiler.scopes.segments import REDUCTION_LINE, collapsed_loops, parse_license

from .storage import allocation_lines

SLOTS = 65536
FINAL = 256
# A nest with at most this many iterations stores FINAL partial results directly.
DIRECT = SLOTS
# The nests a rewrite writes: SLOTS partial results, their fold into FINAL values, and FINAL partial results
# stored directly.
LOWERED_NESTS = 3
# What the name of the loop variable ends with that runs over the one element of an array which keeps a value on
# the device.
_ONE = "_one"
# A line that opens a loop without a name or a label, and one that closes a loop.
_DO_LINE = re.compile(r"(?i)\s*do\b")
_END_DO_LINE = re.compile(r"(?i)\s*end\s*do\b")


def switch(tag: str, compiled: bool = True) -> str:
    """The declaration of a rewritten reduction that says whether its nests run, as the rewrite writes it."""
    return f"logical, parameter :: {tag}compiled = {'.true.' if compiled else '.false.'}"


def original_marker(tag: str) -> str:
    """The comment that stands in the original nest of a rewritten reduction, which runs where its nests do not."""
    return f"! {tag}original"

_OPERATORS = {"+": "+", "-": "+", "max": "max", "min": "min", ".or.": ".or.", ".and.": ".and.",
              "ior": None, "iand": None, "ieor": None, "*": None, ".eqv.": None, ".neqv.": None}
# The names under which a rewritten nest uses what gives a REAL maximum or minimum its first value.
_IEEE_VALUE = f"{Prefix.REDUCTION}_ieee_value"
_NEGATIVE_INFINITY, _POSITIVE_INFINITY = f"{Prefix.REDUCTION}_negative_inf", f"{Prefix.REDUCTION}_positive_inf"
# An integer that counts the iterations of any nest.
_WIDE = "integer(selected_int_kind(18))"
_DIRECTIVE = re.compile(r"\s*!\$")


@dataclass(frozen=True)
class _Tag:
    """The prefix of the names that the rewrite of one nest introduces, and the families of names made of it.

    As text it is the prefix: ``f"{tag}slot"`` is the name of the nest's
    ``slot``.
    """

    prefix: str

    @classmethod
    def of(cls, number: int) -> _Tag:
        """The tag of the ``number``-th rewritten nest of a source."""
        return cls(f"{Prefix.REDUCTION}{number}_")

    def __str__(self) -> str:
        return self.prefix

    def low(self, axis: int) -> str:
        """The lower bound of the ``axis``-th loop."""
        return f"{self}l{axis}"

    def stride(self, axis: int) -> str:
        """The step of the ``axis``-th loop."""
        return f"{self}s{axis}"

    def trips(self, axis: int) -> str:
        """The number of iterations of the ``axis``-th loop."""
        return f"{self}n{axis}"

    def copy(self, name: str) -> str:
        """The nest's own copy of a scalar it assigns or counts with."""
        return f"{self}v_{name}"

    def accumulator(self, index: int) -> str:
        """What one device thread accumulates of the ``index``-th variable."""
        return f"{self}a{index}"

    def partial(self, index: int) -> str:
        """The array of the partial results of the ``index``-th variable."""
        return f"{self}p{index}"

    def final(self, index: int) -> str:
        """The array of the final values of the ``index``-th variable."""
        return f"{self}q{index}"

    def identity(self, index: int) -> str:
        """The value a maximum or minimum of the ``index``-th variable starts from."""
        return f"{self}i{index}"


class _Declared(NamedTuple):
    """What a scope declares of a variable: its type text, its attribute text, and whether it is an array."""

    dtype: str
    attributes: str
    array: bool


def _declaration(name: str, scope: Base) -> _Declared | None:
    """The declaration of a variable that one scope declares itself, or None."""
    statement = part_of(scope, "Function_Stmt")
    if statement is not None:
        result = str(statement.items[3].items[0] if statement.items[3] is not None else statement.items[1]).lower()
        prefix = statement.items[0]
        typed = next((item for item in getattr(prefix, "items", ()) if kind_of(item) == "Intrinsic_Type_Spec"), None)
        if typed is None and kind_of(prefix) == "Intrinsic_Type_Spec":
            typed = prefix
        if result == name and typed is not None:
            return _Declared(str(typed), "", False)
    specification = part_of(scope, "Specification_Part")
    for node in (specification.content if specification is not None else ()):
        if kind_of(node) != "Type_Declaration_Stmt":
            continue
        dtype, attributes, entities = node.items
        for entity in entities.items:
            if str(entity.items[0]).lower() == name:
                attrs = str(attributes).lower() if attributes is not None else ""
                return _Declared(str(dtype), attrs, entity.items[1] is not None or "dimension" in attrs)
    return None


def _declared(name: str, scope: Procedure) -> tuple[_Declared | None, int | None]:
    """The declaration of a variable in the innermost scope of a procedure that declares it, and how far out that is."""
    return next(((found, index) for index, found in enumerate(
        _declaration(name, item) for item in (scope.node, *scope.hosts)) if found is not None), (None, None))


def _category(dtype: str) -> str | None:
    text = " ".join(dtype.lower().split())
    if text.startswith(("real", "double precision")):
        return "real"
    return {"integer": "integer", "logical": "logical"}.get(text)


def _leads_sum(value: Base, leading: Callable[[Base], bool]) -> bool:
    """Whether ``value`` is a chain of additions and subtractions that what ``leading`` accepts leads."""
    node = value
    while kind_of(node) == "Level_2_Expr" and len(node.items) == 3:
        node = node.items[0]
    return leading(node)


def _operator(statement: Base, name: str) -> str | None:
    """How one assignment to ``name`` accumulates, or None when it does something else."""
    value = statement.items[2]
    kind = kind_of(value)
    occurrences = names_in(value).count(name)
    if kind == "Logical_Literal_Constant" and not occurrences:
        return ".or." if str(value).lower() == ".true." else ".and."
    if occurrences != 1:
        return None
    if kind == "Level_2_Expr":
        # name + a - b ...: the variable leads a chain of additions, or closes one addition.
        if kind_of(value.items[2]) == "Name" and str(value.items[2]).lower() == name:
            return "+" if value.items[1] == "+" else None
        return "+" if _leads_sum(value, lambda node: kind_of(node) == "Name" and str(node).lower() == name) else None
    if kind == "Intrinsic_Function_Reference" and str(value.items[0]).lower() in {"max", "min"}:
        arguments = getattr(value.items[1], "items", ())
        if any(kind_of(item) == "Name" and str(item).lower() == name for item in arguments):
            return str(value.items[0]).lower()
        return None
    if kind in {"Equiv_Operand", "Or_Operand"} and any(
            kind_of(item) == "Name" and str(item).lower() == name for item in (value.items[0], value.items[2])):
        return str(value.items[1]).lower()
    return None


class _Reduction(NamedTuple):
    """How a nest accumulates a variable: the operator, the category of its type, and its type text."""

    operator: str
    category: str
    dtype: str


@dataclass
class _Nest:
    loops: list[Counting]  # the loops of the rectangular prefix, outermost first
    body: tuple[int, int]  # first and last line of the innermost prefix loop's body
    reductions: dict[str, _Reduction]  # by the variable the nest accumulates
    temporaries: dict[str, str]  # scalar the nest assigns -> type text


class _Lowered(TypedDict):
    """The lines that replace one nest, the declarations they need, and the names of its flag and folded results."""

    setup: list[str]
    device: list[str]
    host: list[str]
    bounds: list[str]
    declarations: list[str]
    infinity: bool
    on: str
    indent: str
    finals: list[str]
    folded: list[str]
    nests: int


class _ReductionPlace(TypedDict):
    """A nest that only accumulates scalars: its procedure and first line."""

    procedure: str
    line: int


class KeptReduction(_ReductionPlace):
    """A nest that stays as it is, and why."""

    reason: str


class RewrittenReduction(_ReductionPlace):
    """A rewritten nest: the prefix of the names its rewrite introduced, and the variables it accumulates."""

    tag: str
    variables: list[str]
    # The nest stands in loops that go from array to array, and the values of all the arrays come back at once.
    listed: NotRequired[bool]
    # The variables whose values stay on the device, and the nests the rewrite wrote.
    kept: NotRequired[list[str]]
    nests: NotRequired[int]


ReductionRecord = KeptReduction | RewrittenReduction


def _prefix(nest: Base, assigned: Collection[str]) -> tuple[list[Counting], Base]:
    """The loops of the nest's rectangular prefix, outermost first, and the innermost of them.

    A loop with a bound that names something the nest assigns runs inside each
    iteration of the ones around it: the prefix ends before it.
    """
    loops: list[Counting] = []
    innermost, bound = nest, set(assigned)
    loop = Loop.of(nest)
    while loop is not None and (counting := loop.counting()) is not None \
            and not any(name in bound for limit in loop.limits for name in names_in(limit)):
        loops.append(counting)
        innermost = loop.node
        bound.add(counting.variable)
        loop = loop.inner()
    return loops, innermost


def _statements(nest: Base) -> Iterator[tuple[Base, str | None]]:
    """The assignments, the DO statements and what else matters of a nest, in the order of the source.

    Each comes with why a nest that holds it is none of loops, conditions
    and assignments alone: a directive inside the nest, a statement of
    another kind, a loop that does not count. None for an assignment and
    for the statement of a loop that counts.
    """
    opening = line_span(nest)[0]
    for node in walk(nest):
        kind = kind_of(node)
        if kind == "Comment":
            # A comment before the DO statement belongs to the construct, but not to the loop.
            if _DIRECTIVE.match(str(node)) and node.item is not None and node.item.span[0] > opening:
                yield node, "a directive inside the nest"
        elif kind.endswith("_Stmt") and kind not in NEST_STATEMENTS:
            yield node, "a statement other than assignments, IF and DO: " + kind
        elif kind == "Nonlabel_Do_Stmt":
            counts = node.items[1] is not None and node.items[1].items[1] is not None
            yield node, None if counts else "a loop that is not counted"
        elif kind == "Assignment_Stmt":
            yield node, None


def _mentions(nest: Base) -> Counter[str]:
    """How often a nest names each name."""
    return Counter(names_in(nest))


def _analyse(nest: Base, scope: Procedure, operators: Mapping[str, str], private: Collection[str], lines: Sequence[str],
             last_line: int, unordered: bool) -> _Nest | str | None:
    """Describe ``nest`` when it only accumulates scalars the rewrite can handle; otherwise say why not.

    A sum of reals needs a stated order, or a procedure whose sums the description leaves in any order
    (``unordered``).
    """
    assigned: dict[str, list[Base]] = {}
    obstacle: str | None = None
    for node, why in _statements(nest):
        if why is not None:
            obstacle = obstacle or why
        elif kind_of(node) == "Assignment_Stmt":
            if kind_of(node.items[0]) != "Name":
                obstacle = obstacle or "an assignment to an array element or a field"
            else:
                assigned.setdefault(str(node.items[0]).lower(), []).append(node)
    counts = _mentions(nest)
    reductions: dict[str, str] = {}
    for name, statements in assigned.items():
        found = {_operator(statement, name) for statement in statements}
        operator = _OPERATORS.get(next(iter(found))) if len(found) == 1 and None not in found else None
        # Every mention of the variable is its own accumulation: the target, and itself once on the right.
        mentions = sum(1 + names_in(statement.items[2]).count(name) for statement in statements)
        if operator is not None and counts[name] == mentions:
            reductions[name] = operator
    if not reductions:
        return None
    if obstacle is not None:
        return obstacle
    described: dict[str, _Reduction] = {}
    for name, operator in reductions.items():
        (declaration, _), stated = _declared(name, scope), operators.get(name)
        if declaration is None or declaration.array \
                or re.search(r"\b(parameter|pointer|allocatable)\b", declaration.attributes):
            return f"no scalar declaration of {name} in the procedure, its host or its module"
        category = _category(declaration.dtype)
        if category is None or (category == "logical") != (operator in {".or.", ".and."}):
            return f"{name} has a type its accumulation is not rewritten for: {declaration.dtype}"
        if stated is not None and _OPERATORS.get(stated) != operator:
            return f"{name} accumulates with {operator}, not with the stated {stated}"
        if operator == "+" and category == "real" and stated is None and not unordered:
            return (f"the sum {name} depends on the order of its terms; a reduction(+: {name}) directive, an "
                    "OpenMP clause or the description's reorder_sums says the order is free")
        described[name] = _Reduction(operator, category, declaration.dtype)

    loops, innermost = _prefix(nest, assigned)
    if not loops:
        return "loop bounds that the nest computes"
    if any(loop.variable in assigned for loop in loops):
        return "an assignment to a loop variable"
    body = (line_span(Loop(innermost).statement)[1] + 1, line_span(Loop(innermost).end)[0] - 1)

    inner_variables = {str(statement.items[1].items[1][0]).lower() for statement in walk(innermost)
                       if kind_of(statement) == "Nonlabel_Do_Stmt"} - {loops[-1].variable}
    escaping = escaping_names(scope.node)
    temporaries: dict[str, str] = {}
    after = "".join(code_of(line) + "\n" for line in lines[line_span(nest)[1]:last_line])
    following = _following(nest, scope.node)
    for name in sorted((set(assigned) | inner_variables) - set(described)):
        declaration, depth = _declared(name, scope)
        if declaration is None or declaration.array or _category(declaration.dtype) is None:
            return f"no scalar declaration of {name} in the procedure, its host or its module"
        if name not in private:
            # The rewritten nest computes it in a copy, so the variable itself must not be needed afterwards.
            if depth != 0 or "save" in declaration.attributes or name in escaping:
                return f"{name} is not local to the procedure and no private clause names it"
            if _read_first(following, {name}, set()) is not None if following is not None \
                    else name_pattern(name).search(after):
                return f"{name} is read after the nest and no private clause names it"
        temporaries[name] = declaration.dtype
    carried = _read_first(Loop(innermost).body(), set(temporaries), set())
    if carried is not None:
        # Each iteration computes in copies of its own: none sees the value an iteration before it left.
        return f"{carried} carries a value from one iteration to the next"

    return _Nest(loops, body, described, temporaries)


# The statements that end the part of a construct a statement stands in: what runs next follows the construct.
_PART_ENDS = frozenset({"Else_If_Stmt", "Else_Stmt", "End_If_Stmt", "Case_Stmt", "End_Select_Stmt",
                        "End_Block_Stmt", "End_Associate_Stmt"})
# What may go back to a statement before the nest.
_JUMPS = frozenset({"Goto_Stmt", "Computed_Goto_Stmt", "Arithmetic_If_Stmt"})


def _following(nest: Base, procedure: Base) -> list[Base] | None:
    """The statements that run after a nest, in their order, to the end of the procedure; None where that is not
    known: the nest stands in a loop, whose next iteration runs what stands before it, or a jump may go back."""
    if any(kind_of(item) in _JUMPS for item in walk(procedure)):
        return None
    found: list[Base] = []
    node = nest
    while True:
        parent = getattr(node, "parent", None)
        if parent is None or Loop.of(parent) is not None or not hasattr(parent, "content"):
            return None
        index = next(position for position, item in enumerate(parent.content) if item is node)
        if kind_of(parent) == "Execution_Part":
            return found + list(parent.content[index + 1:])
        for item in parent.content[index + 1:]:
            if kind_of(item) in _PART_ENDS:
                break
            found.append(item)
        node = parent


def _read_first(statements: Sequence[Base], names: Collection[str], assigned: set[str]) -> str | None:
    """The first of ``names`` that the statements read before they assign it, where ``assigned`` holds those
    assigned before them; None where they read none so. Adds those that the statements assign in every case.

    A branch, and the body of a loop, may not run: what they assign counts
    within them only, but for what all branches of an IF construct with an
    ELSE assign. A loop leaves its variable assigned.
    """
    def first(read: Iterable[str]) -> str | None:
        return next((name for name in read if name in names and name not in assigned), None)

    for node in statements:
        kind = kind_of(node)
        if kind == "Assignment_Stmt":
            target = node.items[0]
            found = first([*names_in(node.items[2]), *(names_in(target.items[1:]) if kind_of(target) != "Name"
                                                        else [])])
            if found is not None:
                return found
            if kind_of(target) == "Name":
                assigned.add(str(target).lower())
        elif kind == "If_Stmt":
            found = first(names_in(node.items[0])) or _read_first([node.items[1]], names, set(assigned))
            if found is not None:
                return found
        elif kind == LOOP:
            loop = Loop(node)
            found = first(names_in(loop.limits)) or _read_first(
                loop.body(), names, assigned | ({loop.variable} if loop.variable else set()))
            if found is not None:
                return found
            if loop.variable:
                assigned.add(loop.variable)
        elif kind == "If_Construct":
            # What every branch assigns is assigned after the construct, where one of them always runs.
            branches: list[set[str]] = []
            for item in node.content:
                part = kind_of(item)
                if part in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}:
                    branches.append(set(assigned))
                    found = first(names_in(item.items[0])) if part != "Else_Stmt" else None
                elif part not in {"End_If_Stmt", "Comment"}:
                    found = _read_first([item], names, branches[-1])
                else:
                    found = None
                if found is not None:
                    return found
            if any(kind_of(item) == "Else_Stmt" for item in node.content):
                assigned.update(set.intersection(*branches))
        elif kind != "Comment":
            found = first(names_in(node))
            if found is not None:
                return found
    return None


def _over_one_array(nest: Base) -> Base:
    """The nest inside ``nest`` that runs over one array, where the loops around it choose the array.

        do j = 1, 2
          do i = 1, 6
            do k = 1, size(faces(i, j)%points)
              total = total + faces(i, j)%points(k)%flux

    Each element of ``faces`` has a list of its own, and the loops over
    ``i`` and ``j`` go from list to list: they run around the nest over the
    elements of one list, which accumulates once for each. ``nest`` itself
    where its loops choose no array.
    """
    loop = Loop(nest)
    while True:
        inner = loop.inner()
        if loop.variable is None or inner is None:
            return loop.node
        variable = loop.variable
        # An element of an array component of the element that the loop's variable selects.
        if not any(len(reference.items) >= 3 and kind_of(reference.items[0]) == "Part_Ref"
                   and kind_of(reference.items[1]) == "Part_Ref" and variable in names_in(reference.items[0].items[1])
                   for reference in walk(inner.node) if kind_of(reference) == "Data_Ref"):
            return loop.node
        loop = inner


class _Operation(NamedTuple):
    """How a nest accumulates with one operator.

    ``start`` is what an accumulator starts from, None for the identity of
    its type; ``taken(into, value)`` is the statement that takes a value
    into what accumulates.
    """

    start: str | None
    taken: Callable[[str, str], str]


# A logical accumulates one way only: .or. can turn true, .and. can turn false. Its partial results are integers.
_OPERATIONS = {
    "max": _Operation(None, lambda into, value: f"{into} = max({into}, {value})"),
    "min": _Operation(None, lambda into, value: f"{into} = min({into}, {value})"),
    "+": _Operation("0", lambda into, value: f"{into} = {into} + {value}"),
    ".or.": _Operation(".false.", lambda into, value: f"if ({value} /= 0) {into} = .true."),
    ".and.": _Operation(".true.", lambda into, value: f"if ({value} == 0) {into} = .false.")}


@dataclass
class _Folds:
    """The statements of a rewritten nest that depend on what it accumulates, one group for each purpose."""

    declarations: list[str] = field(default_factory=lambda: [])
    # The first values of the identities, and of the accumulators of one thread.
    initial: list[str] = field(default_factory=lambda: [])
    start: list[str] = field(default_factory=lambda: [])
    # A partial result into an accumulator; a final value into its variable, on the host or on the device.
    fold: list[str] = field(default_factory=lambda: [])
    merge: list[str] = field(default_factory=lambda: [])
    stay: list[str] = field(default_factory=lambda: [])
    # What stores each accumulator as a partial result and as a final value.
    store_partial: list[list[str]] = field(default_factory=lambda: [])
    store_final: list[list[str]] = field(default_factory=lambda: [])
    infinity: bool = False


def _stored(target: str, accumulator: str, logical: bool) -> list[str]:
    """The statements that store an accumulator in ``target``: a logical as one or zero."""
    if logical:
        return [f"if ({accumulator}) then", f"  {target} = 1", "else", f"  {target} = 0", "end if"]
    return [f"{target} = {accumulator}"]


def _folds(tag: _Tag, reductions: Mapping[str, _Reduction], place: str, listed: bool, kept: Mapping[str, str]
           ) -> _Folds:
    """What a rewritten nest declares and does for each variable it accumulates.

    ``place`` is where a final value stands in its array.
    """
    folds = _Folds()
    for index, (name, (operator, category, dtype)) in enumerate(reductions.items(), 1):
        accumulator, partial, final = tag.accumulator(index), tag.partial(index), tag.final(index)
        operation = _OPERATIONS[operator]
        stored = "integer" if category == "logical" else dtype
        # A scalar that lives only inside a compiled nest is a one-byte logical there.
        folds.declarations.append(f"{'logical(1)' if category == 'logical' else dtype} :: {accumulator}")
        if listed:
            folds.declarations += [f"{stored}, save, target :: {partial}({SLOTS})",
                                   f"{stored}, allocatable, save :: {final}(:)"]
        else:
            folds.declarations.append(f"{stored}, save, target :: {partial}({SLOTS}), {final}({FINAL})")
        start = operation.start
        if start is None:
            start = tag.identity(index)
            folds.declarations.append(f"{dtype} :: {start}")
            if category == "real":
                folds.infinity = True
                sign = _NEGATIVE_INFINITY if operator == "max" else _POSITIVE_INFINITY
                folds.initial.append(f"{start} = {_IEEE_VALUE}({name}, {sign})")
            else:
                folds.initial.append(f"{start} = " + (f"-huge({name}) - 1" if operator == "max" else f"huge({name})"))
        folds.start.append(f"{accumulator} = {start}")
        folds.fold.append(operation.taken(accumulator, f"{partial}({tag}t)"))
        if name in kept:
            folds.stay.append(operation.taken(f"{kept[name]}({tag}one)", f"{final}({place})"))
        else:
            folds.merge.append(operation.taken(name, f"{final}({place})"))
        folds.store_partial.append(_stored(f"{partial}({tag}slot)", accumulator, category == "logical"))
        folds.store_final.append(_stored(f"{final}({place})", accumulator, category == "logical"))
    return folds


def _lowered(nest: Base, info: _Nest, tag: _Tag, lines: Sequence[str], listed: bool = False,
             kept: Mapping[str, str] | None = None) -> _Lowered:
    """Text that replaces the nest, and the declarations it needs; ``tag`` begins the names it introduces.

    ``listed`` is for a nest that loops go around from array to array: its
    final values go behind those of the arrays before it (``base``), into an
    array that holds them for all the arrays. ``kept`` names, for the
    variables whose value stays on the device, the array of one element that
    holds it: a nest folds the final values into it, in the order the host
    would.
    """
    kept = kept or {}
    first, last = line_span(nest)
    original = lines[first - 1:last]
    indent = indent_of(original[0])
    copies = {name: tag.copy(name) for name in (*info.temporaries, *(loop.variable for loop in info.loops))}
    accumulators = {name: tag.accumulator(index) for index, name in enumerate(info.reductions, 1)}
    # Where a final value stands in its array.
    folds = _folds(tag, info.reductions, f"{tag}base + {tag}slot" if listed else f"{tag}slot", listed, kept)

    declarations = [
        switch(str(tag)),
        f"logical :: {tag}on, {tag}now",
        f"{_WIDE} :: {tag}wide",
        f"integer :: {tag}slot, {tag}t, {tag}o, {tag}total, {tag}used, {tag}last",
        *(f"integer :: {tag.low(axis)}, {tag.stride(axis)}, {tag.trips(axis)}, {copies[loop.variable]}"
          for axis, loop in enumerate(info.loops, 1)),
        *(f"{dtype} :: {copies[name]}" for name, dtype in info.temporaries.items())]
    if listed:
        declarations += [f"integer :: {tag}list, {tag}lists, {tag}base",
                         f"{_WIDE}, allocatable, save :: {tag}wides(:)"]
    declarations += folds.declarations

    def put(depth: int, items: Iterable[str]) -> list[str]:
        return [indent + INDENT * depth + item + "\n" for item in items]

    def partial_results(depth: int, limit: str, stride: int, store: Iterable[list[str]]) -> list[str]:
        """The nest that gives each of ``limit`` slots every ``stride``-th iteration and stores what it accumulates."""
        nest_text = put(depth, [f"do {tag}slot = 1, {limit}", *("  " + item for item in folds.start),
                                f"  do {tag}t = {tag}slot, {tag}total, {stride}"])
        if len(info.loops) == 1:
            nest_text += put(depth + 2, [f"{copies[info.loops[0].variable]} = {tag}l1 + ({tag}t - 1) * {tag}s1"])
        else:
            nest_text += put(depth + 2, [f"{tag}o = {tag}t - 1"])
            for axis in range(len(info.loops), 1, -1):
                nest_text += put(depth + 2, [
                    f"{copies[info.loops[axis - 1].variable]} = "
                    f"{tag.low(axis)} + mod({tag}o, {tag.trips(axis)}) * {tag.stride(axis)}",
                    f"{tag}o = {tag}o / {tag.trips(axis)}"])
            nest_text += put(depth + 2, [f"{copies[info.loops[0].variable]} = {tag}l1 + {tag}o * {tag}s1"])
        nest_text += renamed_lines(lines[info.body[0] - 1:info.body[1]], {**copies, **accumulators})
        nest_text += put(depth + 1, ["end do"])
        for items in store:
            nest_text += put(depth + 1, items)
        return nest_text + put(depth, ["end do"])

    # The directive is all this text says about the domain, so the nests read as plain Fortran.
    setup = put(0, [f"{tag}wide = -1", f"{tag}now = .false.", f"!$fort active({tag}now)",
                    f"if ({tag}compiled) then", f"  if ({tag}now) then"])
    bounds = [item for axis, loop in enumerate(info.loops, 1) for item in (
        f"{tag.low(axis)} = {loop.lower}", f"{tag.stride(axis)} = {loop.step}",
        f"{tag.trips(axis)} = max(0, (({loop.upper}) - {tag.low(axis)} + {tag.stride(axis)}) / {tag.stride(axis)})")]
    setup += put(2, bounds)
    setup += put(2, [f"{tag}wide = " + " * ".join(
        [f"int({tag}n1, kind({tag}wide))", *(tag.trips(axis) for axis in range(2, len(info.loops) + 1))])])
    setup += put(0, ["  end if", "end if",
                     # One default integer counts the iterations: a nest with more of them stays on the host.
                     f"{tag}on = {tag}wide > 0 .and. {tag}wide <= huge({tag}total)"])
    device = put(0, [f"if ({tag}on) then", f"  {tag}total = int({tag}wide)", f"  {tag}last = min({FINAL}, {tag}total)",
                     *("  " + item for item in folds.initial), f"  if ({tag}total <= {DIRECT}) then"])
    # A short nest gives FINAL slots every FINAL-th iteration; the host folds what they store.
    device += partial_results(2, f"{tag}last", FINAL, folds.store_final)
    # A long one gives SLOTS slots every SLOTS-th iteration, and a second nest folds their results.
    device += put(1, ["else", f"  {tag}used = min({SLOTS}, {tag}total)"])
    device += partial_results(2, f"{tag}used", SLOTS, folds.store_partial)
    device += put(2, [f"do {tag}slot = 1, {tag}last", *("  " + item for item in folds.start),
                      f"  do {tag}t = {tag}slot, {tag}used, {FINAL}", *("    " + item for item in folds.fold),
                      "  end do"])
    for items in folds.store_final:
        device += put(3, items)
    device += put(0, ["    end do", "  end if", "end if"])
    host = put(0, [f"if ({tag}on) then",
                   # What stays on the device is folded there, by one thread: the order is the host's.
                   *([f"  do {tag}one = 1, 1", f"    do {tag}slot = 1, {tag}last",
                      *("      " + item for item in folds.stay), "    end do", "  end do"] if folds.stay else []),
                   *([f"  do {tag}slot = 1, {tag}last", "    !$fort host", *("    " + item for item in folds.merge),
                      "  end do"] if folds.merge else []),
                   # A completed DO leaves its variable one step past the last iteration.
                   *(f"  {loop.variable} = {tag.low(axis)} + {tag.trips(axis)} * {tag.stride(axis)}"
                     for axis, loop in enumerate(info.loops, 1)),
                   "else",
                   # The nest of one array among others is the host's, which needs all values back. Any other
                   # is host code like a nest that does not compile, and gets the access it needs.
                   *([f"  !$fort publish if({tag}wide /= 0)"] if listed else [])])
    header = line_span(Loop(nest).statement)[1] - first + 1
    host += [*original[:header], indent + "  " + ("!$fort host" if listed else original_marker(str(tag))) + "\n",
             *original[header:]]
    host += put(0, ["end if"])
    if folds.stay:
        declarations.append(f"integer :: {tag}one")
    finals = [tag.final(index) for index in range(1, len(info.reductions) + 1)]
    return {"setup": setup, "device": device, "host": host, "bounds": bounds, "declarations": declarations,
            "infinity": folds.infinity, "on": f"{tag}on", "indent": indent, "finals": finals,
            "folded": [final for final, name in zip(finals, info.reductions, strict=True) if name not in kept],
            "nests": LOWERED_NESTS + bool(folds.stay)}


def marker_before(lines: Sequence[str], first: int) -> tuple[int, re.Match[str]] | None:
    """The ``!$fort reduction`` line that stands before line ``first``, blank lines apart: its index and its match."""
    stated = first - 2
    while stated >= 0 and not lines[stated].strip():
        stated -= 1
    marker = REDUCTION_LINE.match(lines[stated]) if stated >= 0 else None
    return None if marker is None else (stated, marker)


def _margin(scope: Procedure, lines: Sequence[str]) -> str:
    """What the declarations of a procedure are indented by, from the first line of its heading."""
    return margin_of(lines[line_span(heading_of(scope.node))[0] - 1])


class ElementSums(TypedDict):
    """A nest that sums into elements of arrays, and the arrays whose sums it now takes one outer iteration at a time."""

    procedure: str
    line: int
    arrays: list[str]


def _adds_to(statement: Base, name: str) -> bool:
    """``a(s) = a(s) + ...`` or ``a(s) = ... + a(s)``, with nothing else of the array ``a`` on the right."""
    element, value = normalized(statement.items[0]), statement.items[2]
    if kind_of(value) != "Level_2_Expr" or names_in(value).count(name) != 1:
        return False
    if value.items[1] == "+" and normalized(value.items[2]) == element:
        return True
    return _leads_sum(value, lambda node: normalized(node) == element)


class _Summand(NamedTuple):
    """The element of an array that a nest only sums into, as the nest writes it, and the type text of the array."""

    element: str
    dtype: str


def _element_sums(nest: Base, scope: Procedure, summed: Collection[str] | None, first_line: str
                  ) -> tuple[list[Counting], dict[str, _Summand]]:
    """The prefix loops of ``nest`` and, for each array it only sums into elements of, the element and its type text.

    The arrays are those ``summed`` names (a directive's names with ``+``;
    any array for None) whose every mention in the nest is one of
    ``a(s) = a(s) + ...``, with one ``s`` that names nothing the nest assigns
    and not the variable of the innermost prefix loop. For None, ``s`` also
    leaves out an outer loop: where the outer loops choose every element, each
    is summed in an iteration of its own already. No array when the nest holds
    what the rewrite does not take: fewer than two prefix loops, a directive,
    a statement other than assignments, IF and DO.
    """
    nothing: tuple[list[Counting], dict[str, _Summand]] = ([], {})
    targets: set[str] = set()
    sums: dict[str, list[Base]] = {}
    for node, why in _statements(nest):
        if why is not None:
            return nothing
        if kind_of(node) == "Nonlabel_Do_Stmt":
            targets.add(str(node.items[1].items[1][0]).lower())
            continue
        target = node.items[0]
        name = str(target.items[0] if kind_of(target) == "Part_Ref" else target).lower()
        targets.add(names_in(target)[0] if kind_of(target) not in {"Name", "Part_Ref"} else name)
        if kind_of(target) == "Part_Ref" and (summed is None or name in summed):
            sums.setdefault(name, []).append(node)
    loops, _ = _prefix(nest, targets)
    if len(loops) < 2 or not _DO_LINE.match(first_line):
        return nothing
    free = {loop.variable for loop in loops[:-1]}
    counts = _mentions(nest)
    found: dict[str, _Summand] = {}
    for name, statements in sums.items():
        elements = {normalized(statement.items[0]) for statement in statements}
        declaration, _depth = _declared(name, scope)
        if len(elements) != 1 or declaration is None or not declaration.array \
                or _category(declaration.dtype) not in {"real", "integer"} or "pointer" in declaration.attributes:
            continue
        element = statements[0].items[0]
        subscripts = set(names_in(element.items[1]))
        if subscripts & (targets - free) or name in subscripts or (summed is None and free <= subscripts):
            continue

        # Every mention of the array is its own sum: the element, and itself once on the right.
        if all(_adds_to(statement, name) for statement in statements) and counts[name] == 2 * len(statements):
            found[name] = _Summand(str(element), declaration.dtype)
    return loops, found


def _replaced_element(lines: Sequence[str], name: str, element: str, new: str) -> tuple[list[str], int]:
    """``lines`` with every ``name(...)`` that is ``element`` written as ``new``, and how many there were."""
    pattern = name_pattern(name, r"\s*\(")
    replaced = 0
    result: list[str] = []
    for line in lines:
        code, comment = split_comment(line)
        cursor, parts = 0, []
        for match in pattern.finditer(code):
            if match.start() < cursor:
                continue
            closing = closing_parenthesis(code, match.end() - 1)
            if closing is None or normalized(code[match.start():closing + 1]) != normalized(element):
                continue
            parts += [code[cursor:match.start()], new]
            cursor = closing + 1
            replaced += 1
        result.append("".join(parts) + code[cursor:] + comment + "\n")
    return result, replaced


def _around(statements: Iterable[str], loops: Sequence[Counting], indent: str) -> list[str]:
    """The lines of ``loops``, outermost first, around ``statements``."""
    depth = len(loops)
    return [*(f"{indent}{INDENT * level}do {loop.variable} = {loop.lower}, {loop.upper}, {loop.step}\n"
              for level, loop in enumerate(loops)),
            *(f"{indent}{INDENT * depth}{statement}\n" for statement in statements),
            *(f"{indent}{INDENT * level}end do\n" for level in reversed(range(depth)))]


class _Summed(NamedTuple):
    """The lines that take the place of a nest and its directive, and the declarations of the arrays they use."""

    lines: list[str]
    declarations: list[str]


def _summed_in_parts(nest: Base, loops: Sequence[Counting], found: Mapping[str, _Summand], number: int,
                     body: list[str], marker: str | None) -> _Summed | None:
    """A nest that sums into elements, the ``number``-th of its source, summing one outer iteration at a time.

    ``body`` are the lines of the nest and ``marker`` is the line of its
    directive, if it has one. None where an element is written over several
    lines: the nest stays as it is.
    """
    outer = loops[:-1]
    # The innermost of the outer loops runs along the first dimension.
    position = ", ".join(loop.variable for loop in reversed(outer))
    lower = [f"min({loop.lower}, {loop.upper})" for loop in reversed(outer)]
    upper = [f"max({loop.lower}, {loop.upper})" for loop in reversed(outer)]
    indent = indent_of(body[0])
    declarations: list[str] = []
    setup: list[str] = []
    zero: list[str] = []
    fold: list[str] = []
    for index, (name, (element, dtype)) in enumerate(sorted(found.items()), 1):
        partial = f"{Prefix.ELEMENT_SUMS}{number}_p{index}"
        body, replaced = _replaced_element(body, name, element, f"{partial}({position})")
        if replaced != 2 * sum(1 for statement in walk(nest) if kind_of(statement) == "Assignment_Stmt"
                               and normalized(statement.items[0]) == normalized(element)):
            return None
        declarations.append(f"{dtype}, allocatable, save :: {partial}({', '.join(':' * len(outer))})")
        setup += allocation_lines(
            partial,
            f"any(lbound({partial}) > [{', '.join(lower)}]) .or. any(ubound({partial}) < [{', '.join(upper)}])",
            ", ".join(f"{low}:{high}" for low, high in zip(lower, upper, strict=True)))
        zero.append(f"{partial}({position}) = 0")
        fold.append(f"{element} = {element} + {partial}({position})")
    return _Summed([*(indent + line + "\n" for line in setup), *_around(zero, outer, indent),
                    *([marker] if marker is not None else []), *body, *_around(fold, outer, indent)], declarations)


def lower_element_sums(text: str, procedures: Iterable[str], *, unordered: Iterable[str] = ()
                       ) -> tuple[str, list[ElementSums]]:
    """Let the nests of the selected procedures that sum into array elements sum one outer iteration at a time.

    A nest under ``!$fort reduction(+: a)`` that mentions the array ``a`` only
    as ``a(s) = a(s) + term``, where ``s`` is the same everywhere and names
    nothing the nest's innermost loop changes, becomes

        allocate the partial sums: one for each iteration of the loops but the innermost
        a nest that sets them to zero
        the nest, adding each term to the partial sum of its iteration
        a nest that adds each partial sum to a(s)

    so that only the innermost loop has to run its iterations one after
    another. The partial sums are an allocatable array that the procedure
    saves; it is allocated anew only when the loops leave its bounds. The
    directive stays before the nest for what else it names. In the
    procedures ``unordered`` names, whose sums the description leaves in
    any order, a nest that no loop holds sums so without a directive, where
    some outer loop does not choose the element. ``procedures`` and
    ``unordered`` are ``module::name`` values or globs, as in a selection.
    Returns the new text and a record per rewritten nest.
    """
    lines = text.splitlines(keepends=True)
    selected, unordered = Selected.of(procedures), Selected.of(unordered)
    if not selected.may_hold(text) or not (unordered or any(REDUCTION_LINE.match(line) for line in lines)):
        return text, []
    edits: list[Edit] = []
    records: list[ElementSums] = []
    numbers = Numbered(Prefix.ELEMENT_SUMS)
    for scope in selected.within(parse_fortran(text)):
        execution = part_of(scope.node, "Execution_Part")
        if execution is None:
            continue
        declarations: list[str] = []
        free = scope.qualified in unordered
        for nest in walk(execution):
            if kind_of(nest) != LOOP:
                continue
            first, last = line_span(nest)
            stated = marker_before(lines, first)
            if any(start <= first <= end for start, end, _ in edits) \
                    or stated is None and (not free or inside(nest, {LOOP}, execution)):
                continue
            named = None if stated is None else \
                {name for name, operator in parse_license(stated[1].group(0))[0].items() if operator == "+"}
            loops, found = _element_sums(nest, scope, named, lines[first - 1])
            if not found:
                continue
            summed = _summed_in_parts(nest, loops, found, numbers.next, lines[first - 1:last],
                                      None if stated is None else lines[stated[0]])
            if summed is None:
                continue
            numbers.take()
            declarations += summed.declarations
            edits.append(Edit(first if stated is None else stated[0] + 1, last, summed.lines))
            records.append({"procedure": scope.qualified, "line": first, "arrays": sorted(found)})
        if declarations:
            edits.append(declare(scope.node, lines, declarations, _margin(scope, lines)))
    return "".join(apply_edits(lines, edits)), records


class ElementAccumulators(TypedDict):
    """A nest that accumulated into ``elements`` that its loops do not choose, and now accumulates in scalars."""

    procedure: str
    line: int
    elements: list[str]


_NO_PLAIN_ARRAY = re.compile(r"\b(pointer|target|volatile|asynchronous)\b")


def _accumulated_elements(nest: Base, scope: Procedure) -> dict[str, tuple[Base, str]] | None:
    """Of each array whose one element ``nest`` assigns, where nothing the nest assigns chooses the element, that
    element and the array's type text; None where the nest holds anything else that a nest of scalars would not.

    The array is the procedure's own, a local or a dummy, so that nothing
    the nest calls can reach it, and it is a plain one (no pointer, target,
    volatile or asynchronous one); its subscripts name variables and
    constants.
    """
    assigned: set[str] = set()
    written: dict[str, list[Base]] = {}
    for node, why in _statements(nest):
        if why is not None:
            return None
        if kind_of(node) == "Nonlabel_Do_Stmt":
            assigned.add(str(node.items[1].items[1][0]).lower())
            continue
        target = node.items[0]
        if kind_of(target) not in {"Name", "Part_Ref"}:
            return None
        name = str(target if kind_of(target) == "Name" else target.items[0]).lower()
        assigned.add(name)
        if kind_of(target) == "Part_Ref":
            written.setdefault(name, []).append(target)
    found: dict[str, tuple[Base, str]] = {}
    for name, targets in written.items():
        element = targets[0]
        declaration, depth = _declared(name, scope)
        listed = element.items[1]
        subscripts = listed.items if kind_of(listed) == "Section_Subscript_List" else (listed,)
        if len({normalized(target) for target in targets}) != 1 or declaration is None or depth != 0 \
                or not declaration.array or _NO_PLAIN_ARRAY.search(declaration.attributes) \
                or _category(declaration.dtype) is None \
                or any(kind_of(item) == "Subscript_Triplet" or not _plain(item) for item in subscripts) \
                or set(names_in(listed)) & assigned:
            return None
        found[name] = (element, declaration.dtype)
    return found


def lower_element_accumulators(text: str, procedures: Iterable[str]) -> tuple[str, list[ElementAccumulators]]:
    """Let the nests of the selected procedures that accumulate into an element accumulate in a scalar instead.

    A nest such as::

        do k = 1, nz
          do j = 1, ny
            flux(west) = flux(west) + u(0,j,k) * area(j,k)
          end do
        end do

    adds to one element of a small array, which no loop of it chooses. It
    becomes::

        fort_elt1 = flux(west)
        do k = 1, nz
          do j = 1, ny
            fort_elt1 = fort_elt1 + u(0,j,k) * area(j,k)
          end do
        end do
        flux(west) = fort_elt1

    which computes the same values in the same order, and is a nest that
    only accumulates scalars (see ``lower_reductions``). That is done for a
    nest that assigns nothing but scalars and such elements, each array
    mentioned only as its one element, where ``lower_reductions`` looks at
    it: a nest in no loop, or one under a ``!$fort reduction`` directive,
    which then names the scalar of each array it names. ``procedures`` are
    ``module::name`` values or globs, as in a selection. Returns the new text
    and a record per nest.
    """
    lines = text.splitlines(keepends=True)
    selected = Selected.of(procedures)
    if not selected.may_hold(text):
        return text, []
    edits: list[Edit] = []
    records: list[ElementAccumulators] = []
    numbers = Numbered(Prefix.ELEMENT_VALUE)
    for scope in selected.within(parse_fortran(text)):
        execution = part_of(scope.node, "Execution_Part")
        if execution is None:
            continue
        declarations: list[str] = []
        for run, in_loop in _runs(execution):
            for nest in run:
                first, last = line_span(nest)
                stated = marker_before(lines, first)
                if (in_loop and stated is None) or not _DO_LINE.match(lines[first - 1]) \
                        or not _END_DO_LINE.match(lines[last - 1]):
                    continue
                found = _accumulated_elements(nest, scope)
                if not found:
                    continue
                body = lines[first - 1:last]
                counts = _mentions(nest)
                scalars: dict[str, str] = {}
                for name, (element, _dtype) in sorted(found.items()):
                    scalar = f"{Prefix.ELEMENT_VALUE}{numbers.next + len(scalars)}"
                    body, replaced = _replaced_element(body, name, str(element), scalar)
                    if replaced != counts[name]:
                        break
                    scalars[name] = scalar
                else:
                    numbers.take(len(scalars))
                    indent = indent_of(lines[first - 1])
                    loaded = [f"{indent}{scalars[name]} = {found[name][0]}\n" for name in sorted(found)]
                    stored = [f"{indent}{found[name][0]} = {scalars[name]}\n" for name in sorted(found)]
                    declarations += [f"{found[name][1]} :: {scalars[name]}" for name in sorted(found)]
                    start = first
                    if stated is not None:
                        # The directive stands right before the nest, and says of each scalar what it says of
                        # the array.
                        operators = parse_license(stated[1].group(0))[0]
                        clauses = "".join(f" reduction({operators[name]}: {scalars[name]})"
                                          for name in sorted(found) if name in operators)
                        start = stated[0] + 1
                        body = [lines[stated[0]].rstrip("\n") + clauses + "\n", *lines[stated[0] + 1:first - 1],
                                *body]
                    edits.append(Edit(start, last, [*loaded, *body, *stored]))
                    records.append({"procedure": scope.qualified, "line": first,
                                    "elements": [str(found[name][0]) for name in sorted(found)]})
        if declarations:
            edits.append(declare(scope.node, lines, declarations, _margin(scope, lines)))
    return "".join(apply_edits(lines, edits)), records


class IterationSums(TypedDict):
    """A loop at ``line`` each of whose iterations sums into the scalars ``sums``, which the device now sums in parts."""

    procedure: str
    line: int
    sums: list[str]


class _First(NamedTuple):
    """The statement that gives a sum its first value in each iteration, and the type text of the sum."""

    statement: Base
    dtype: str


class _IterationSum(NamedTuple):
    """A loop whose iterations each sum a nest's terms into scalars.

    How it counts, the nest that sums, the first value of each sum, and the
    statements after the nest.
    """

    counting: Counting
    nest: Base
    sums: dict[str, _First]
    after: list[Base]


def _iteration_sums(loop: Base, scope: Procedure, lines: Sequence[str], unordered: bool) -> _IterationSum | None:
    """What makes a loop one whose iterations each sum a nest's terms into scalars; None for any other loop.

    A sum of reals is one only where the description leaves its order free (``unordered``).
    """
    counting = Loop(loop).counting()
    if counting is None:
        return None
    body = Loop(loop).body()
    nests = [index for index, item in enumerate(body) if kind_of(item) == LOOP]
    if len(nests) != 1 or not nests[0] or collapsed_loops(comment_of(lines[line_span(loop)[0] - 1])) > 1:
        return None
    first, nest, after = body[:nests[0]], body[nests[0]], body[nests[0] + 1:]
    # The nest holds loops, conditions and sums, and assigns nothing else.
    sums: dict[str, list[Base]] = {}
    assigned = {counting.variable}
    for node, why in _statements(nest):
        if why is not None:
            return None
        if kind_of(node) == "Nonlabel_Do_Stmt":
            assigned.add(str(node.items[1].items[1][0]).lower())
        elif kind_of(node.items[0]) != "Name":
            return None
        else:
            sums.setdefault(str(node.items[0]).lower(), []).append(node)
    counts = _mentions(nest)
    assigned.update(sums)
    found: dict[str, _First] = {}
    for statement in first:
        # Before the nest stands the first value of each sum, which is the same for every term's order.
        name = str(statement.items[0]).lower() if kind_of(statement) == "Assignment_Stmt" \
            and kind_of(statement.items[0]) == "Name" else None
        declaration = _declared(name, scope)[0] if name is not None else None
        if name is None or name not in sums or name in found or declaration is None or declaration.array \
                or _category(declaration.dtype) not in ({"real", "integer"} if unordered else {"integer"}) \
                or declaration.attributes \
                or set(names_in(statement.items[2])) & assigned:
            return None
        found[name] = _First(statement, declaration.dtype)
    if set(found) != set(sums) or not found or any(set(names_in(limit)) & assigned for limit in Loop(loop).limits):
        return None
    # The nest has a loop to spare: one that can run its iterations at once around the innermost.
    if len(_prefix(nest, set(sums))[0]) < 2:
        return None
    for name, statements in sums.items():
        if counts[name] != 2 * len(statements) \
                or not all(_operator(statement, name) == "+" for statement in statements):
            return None
    if not _apart(nest, [first.statement for first in found.values()], after):
        return None
    return _IterationSum(counting, nest, found, after)


def _apart(nest: Base, firsts: Sequence[Base], after: Sequence[Base]) -> bool:
    """Whether the statements after a nest leave alone what the nest and the first values of its sums read.

    The loop becomes three, and the nests of all iterations run before the
    statements after any of them: those may only be assignments, IF and DO,
    and none may change what the nest reads, in any iteration.
    """
    changed: set[str] = set()
    for statement in after:
        for node, why in _statements(statement):
            if why is not None:
                return False
            if kind_of(node) == "Nonlabel_Do_Stmt":
                changed.add(str(node.items[1].items[1][0]).lower())
            else:
                changed.add(names_in(node.items[0])[0])
    read = set(names_in(nest)).union(*(names_in(first.items[2]) for first in firsts))
    return not changed & read


def _summed_by_iteration(found: _IterationSum, number: int, lines: Sequence[str], first: int, last: int) -> _Summed:
    """The three loops that take the place of a loop whose iterations sum, on lines ``first`` to ``last``.

    The arrays of the sums are numbered from ``number`` on.
    """
    variable, lower, upper = found.counting.variable, found.counting.lower, found.counting.upper
    indent = indent_of(lines[first - 1])
    names = {name: f"{Prefix.ITERATION_SUMS}{number + index}" for index, name in enumerate(sorted(found.sums))}
    start, end = line_span(found.nest)
    body: list[str] = []
    for line in lines[start - 1:end]:
        code, comment = split_comment(line)
        for name, array in names.items():
            code = name_pattern(name).sub(f"{array}({variable})", code)
        body.append(code + comment + "\n")
    declarations: list[str] = []
    setup: list[str] = []
    for name, array in names.items():
        declarations.append(f"{found.sums[name].dtype}, allocatable, save :: {array}(:)")
        setup += allocation_lines(
            array, f"lbound({array}, 1) > min({lower}, {upper}) .or. ubound({array}, 1) < max({lower}, {upper})",
            f"min({lower}, {upper}):max({lower}, {upper})")
    given = [f"{indent}  {array}({variable}) = {found.sums[name].statement.items[2]}\n"
             for name, array in names.items()]
    taken = [f"{indent}  {name} = {array}({variable})\n" for name, array in names.items()]
    after = found.after
    rest = lines[line_span(after[0])[0] - 1:line_span(after[-1])[1]] if after else []
    return _Summed([*(indent + line + "\n" for line in setup),
                    lines[first - 1], *given, lines[last - 1],
                    f"{indent}!$fort reduction(+: {', '.join(names.values())})\n",
                    lines[first - 1], *body, lines[last - 1],
                    lines[first - 1], *taken, *rest, lines[last - 1]], declarations)


def lower_iteration_sums(text: str, procedures: Iterable[str], *, unordered: Iterable[str] = ()
                         ) -> tuple[str, list[IterationSums]]:
    """Let the device sum in parts what each iteration of a loop sums into a scalar, in the selected procedures.

    A profile of a field is a sum over each of its planes::

        do k = 1, nz
          s = 0
          do j = 1, ny
            do i = 1, nx
              if (inside(i,j,k)) s = s + u(i,j,k)
            end do
          end do
          profile(k) = s
        end do

    The source adds the terms of a plane in the order of its loops, which
    one thread of the device would have to do for each plane. The loop
    becomes three, with the sums of all iterations in an array that the
    procedure saves::

        do k = 1, nz
          sums(k) = 0
        end do
        !$fort reduction(+: sums)
        do k = 1, nz
          do j = 1, ny
            do i = 1, nx
              if (inside(i,j,k)) sums(k) = sums(k) + u(i,j,k)
            end do
          end do
        end do
        do k = 1, nz
          s = sums(k)
          profile(k) = s
        end do

    and the second is then summed like any nest that sums into the elements
    of an array (see ``lower_element_sums``): the terms of each innermost
    loop first, then those sums. That is not the order of the source: the
    last bits of a sum of reals can differ from those of the host's, as they
    do between two orders of any sum, so such a sum is taken only in the
    procedures ``unordered`` names (patterns as in a selection), those whose
    sums the description leaves in any order. It is done for a loop that
    holds, in this order, the first values of the sums, one nest of at least
    two loops that only adds to them (under conditions or not), and whatever
    uses them. Returns the new text and a record per loop.
    """
    lines = text.splitlines(keepends=True)
    selected, unordered = Selected.of(procedures), Selected.of(unordered)
    if not selected.may_hold(text):
        return text, []
    edits: list[Edit] = []
    records: list[IterationSums] = []
    numbers = Numbered(Prefix.ITERATION_SUMS)
    for scope in selected.within(parse_fortran(text)):
        execution = part_of(scope.node, "Execution_Part")
        if execution is None:
            continue
        declarations: list[str] = []
        for loop in walk(execution):
            if kind_of(loop) != LOOP:
                continue
            first, last = line_span(loop)
            if any(start <= first <= end for start, end, _ in edits) or marker_before(lines, first) is not None \
                    or not _DO_LINE.match(lines[first - 1]) or not _END_DO_LINE.match(lines[last - 1]):
                continue
            found = _iteration_sums(loop, scope, lines, scope.qualified in unordered)
            if found is None:
                continue
            summed = _summed_by_iteration(found, numbers.take(len(found.sums)), lines, first, last)
            declarations += summed.declarations
            edits.append(Edit(first, last, summed.lines))
            records.append({"procedure": scope.qualified, "line": first, "sums": sorted(found.sums)})
        if declarations:
            edits.append(declare(scope.node, lines, declarations, _margin(scope, lines)))
    return "".join(apply_edits(lines, edits)), records


_PLAIN_INTRINSICS = {"abs", "max", "min", "real", "int", "dble", "nint", "sqrt", "sign", "mod", "modulo", "kind"}


def _plain(expression: Base | None) -> bool:
    """Whether an expression names only scalars: no element, no section and no call but of a numeric intrinsic."""
    for node in walk(expression):
        kind = kind_of(node)
        if kind in {"Part_Ref", "Function_Reference", "Array_Constructor", "Structure_Constructor", "Array_Section",
                    "Section_Subscript_List", "Procedure_Designator"}:
            return False
        if kind == "Intrinsic_Function_Reference" and str(node.items[0]).lower() not in _PLAIN_INTRINSICS:
            return False
    return True


def _named(name: str, text: str) -> bool:
    """Whether lower-case ``text`` names the variable ``name`` (not a field of that name)."""
    return name_pattern(name).search(text) is not None


class _Cell(NamedTuple):
    """Where the value of a variable stays on the device: the array of one element that holds it, and its type text."""

    array: str
    dtype: str


def _kept_values(scope: Procedure, lines: Sequence[str], nests: Sequence[tuple[Base, _Nest]], taken: int
                 ) -> dict[str, _Cell]:
    """The variables of a procedure whose accumulated value stays on the device, each with where it stays.

    Such a variable is the procedure's own and plain: a scalar it declares
    on one line with no attribute and no first value, that is no dummy, no
    function result and no loop variable, and that no directive and no
    internal procedure names. Kept as the one element of an array, it is to
    host statements what any array is: they ask for it where they name it.
    So the rewrite is right whatever uses the variable; it is made where a
    nest reads it, which is where it saves the way to the host and back.
    ``taken`` is the number of the variables kept before in the source.
    """
    execution = required_part(scope.node, "Execution_Part")
    internal = part_of(scope.node, "Internal_Subprogram_Part")
    inner_names = set(names_in(internal)) if internal is not None else set()
    loop_variables = {str(node.items[1].items[1][0]).lower() for node in walk(scope.node)
                      if kind_of(node) == "Nonlabel_Do_Stmt" and node.items[1] is not None
                      and node.items[1].items[1] is not None}
    first, last = line_span(scope.node)
    directives = " ".join(comment_of(line).lower() for line in lines[first - 1:last]
                          if "!$" in line and not REDUCTION_LINE.match(line))
    specification = part_of(scope.node, "Specification_Part")
    accumulated = {name: reduction.dtype for _nest, info in nests
                   for name, reduction in info.reductions.items() if reduction.category != "logical"}
    own = {id(nest) for nest, _info in nests}
    escaping = escaping_names(scope.node)
    cells: dict[str, _Cell] = {}
    for name, dtype in sorted(accumulated.items()):
        declared = [(node, entity) for node in (specification.content if specification is not None else ())
                    if kind_of(node) == "Type_Declaration_Stmt" for entity in node.items[2].items
                    if str(entity.items[0]).lower() == name]
        if len(declared) != 1 or name in escaping or name in loop_variables or name in inner_names \
                or _named(name, directives):
            continue
        node, entity = declared[0]
        span = line_span(node)
        if node.items[1] is not None or any(item is not None for item in entity.items[1:]) or span[0] != span[1] \
                or lines[span[0] - 1].rstrip().endswith("&"):
            continue
        # Its declaration is all the specifications say of it (no SAVE, COMMON, NAMELIST or EQUIVALENCE names it).
        if specification is not None and sum(
                _named(name, code_of(line).lower())
                for line in lines[line_span(specification)[0] - 1:line_span(specification)[1]]) != 1:
            continue
        # A nest that reads the value without accumulating it: what the device runs with it.
        reads = any(kind_of(loop) == LOOP and id(loop) not in own
                    and not inside(loop, {LOOP}, execution) and name in names_in(loop)
                    and not any(kind_of(item) == "Assignment_Stmt" and kind_of(item.items[0]) == "Name"
                                and str(item.items[0]).lower() == name for item in walk(loop))
                    for loop in walk(execution))
        if reads:
            cells[name] = _Cell(f"{Prefix.KEPT_VALUE}{taken + len(cells) + 1}", dtype)
    return cells


class _Decided(NamedTuple):
    """An IF construct that a kept value decides: its condition, the nests it holds, and its first and last line."""

    condition: str
    nests: list[Base]
    span: tuple[int, int]


def _decided_nests(construct: Base, cells: Collection[str], execution: Base, lines: Sequence[str], end: int
                   ) -> _Decided | None:
    """An IF construct that a kept value decides and whose nests can ask it, or None.

    The construct has one branch, a condition of kept values and constants
    on one line, and nothing but loop nests in it. Its loops then run
    whatever the value is: their bounds must be safe to ask for, nothing in
    them may change the value, and nothing after the construct may ask
    where a loop variable was left.
    """
    if kind_of(construct) != "If_Construct" or inside(construct, {LOOP}, execution):
        return None
    # Comments before the IF statement belong to the construct.
    opening = required_part(construct, "If_Then_Stmt")
    body = [item for item in construct.content[construct.content.index(opening) + 1:-1] if kind_of(item) != "Comment"]
    named = set(names_in(opening.items[0]))
    if not named or not named <= set(cells) or not _plain(opening.items[0]) or not body \
            or any(kind_of(item) != LOOP for item in body):
        return None
    statements = [item for nest in body for item in walk(nest)]
    controls = [item.items[1] for item in statements if kind_of(item) == "Nonlabel_Do_Stmt"]
    if any(control is None or control.items[1] is None or not all(_plain(limit) for limit in control.items[1][1])
           for control in controls) \
            or any(kind_of(item) in {"Call_Stmt", "Function_Reference"}
                   or (kind_of(item) == "Assignment_Stmt" and set(names_in(item.items[0])) & named)
                   for item in statements):
        return None
    span = (line_span(opening)[0], line_span(construct.content[-1])[1])
    after = " ".join(code_of(line).lower() for line in lines[span[1]:end])
    if any(_named(str(control.items[1][0]).lower(), after) for control in controls):
        return None
    match = re.match(r"(?i)\s*if\s*\((.*)\)\s*then\s*$", code_of(lines[span[0] - 1]))
    if match is None or line_span(opening)[0] != line_span(opening)[1]:
        return None
    return _Decided(match.group(1).strip(), body, span)


def _asked_in_nests(decided: _Decided, lines: Sequence[str]) -> Edit:
    """The edit that takes the condition of an IF construct into the innermost loop of each nest it holds."""
    first, last = decided.span
    replacement: list[str] = []
    cursor = first + 1
    for nest in decided.nests:
        innermost = Loop(nest).chain()[-1]
        opened, closed = line_span(innermost.statement)[1], line_span(innermost.end)[0]
        deep = indent_of(lines[opened - 1]) + INDENT
        replacement += [*lines[cursor - 1:opened], f"{deep}if ({decided.condition}) then\n",
                        *lines[opened:closed - 1], f"{deep}end if\n", *lines[closed - 1:line_span(nest)[1]]]
        cursor = line_span(nest)[1] + 1
    replacement += lines[cursor - 1:last - 1]
    return Edit(first, last, replacement)


def _keep_on_device(text: str, kept: Mapping[str, Mapping[str, _Cell]]) -> str:
    """Write the variables ``kept`` names as the elements that hold them, and keep the host from asking for them.

    Every mention becomes ``array(1)``. Three kinds of statement would have
    the host ask for the value where only the device needs it, and are
    written for the device:

    * the nest that folds the final values of a rewritten nest (written by
      the rewrite itself);
    * an assignment to the variable from scalars, which becomes a loop of one
      iteration: ``mean = mean / count``;
    * an IF construct of one branch that the variable decides and that holds
      nothing but loop nests: the condition goes into each nest.

    Any other statement that names the variable is host code that names an
    array, and gets its value where it stands.
    """
    lines = text.splitlines(keepends=True)
    edits: list[Edit] = []
    for scope in procedures_of(parse_fortran_once(text)):
        cells = kept.get(scope.qualified)
        execution = part_of(scope.node, "Execution_Part")
        if not cells or execution is None:
            continue
        first, last = line_span(execution)
        # The lines keep their numbers: what follows reads the tree of the text before.
        lines[first - 1:last] = renamed_lines(lines[first - 1:last],
                                              {name: f"{cell.array}(1)" for name, cell in cells.items()})
        margin = _margin(scope, lines)
        for node in required_part(scope.node, "Specification_Part").content:
            if kind_of(node) != "Type_Declaration_Stmt":
                continue
            rest = [entity for entity in node.items[2].items if str(entity.items[0]).lower() not in cells]
            mine = [cells[str(entity.items[0]).lower()] for entity in node.items[2].items
                    if str(entity.items[0]).lower() in cells]
            if mine:
                edits.append(Edit(*line_span(node), [
                    *([f"{margin}{node.items[0]} :: {', '.join(str(entity) for entity in rest)}\n"] if rest else []),
                    *(f"{margin}{dtype}, save, target :: {cell}(1)\n{margin}integer :: {cell}{_ONE}\n"
                      for cell, dtype in mine)]))
        decided: list[tuple[int, int]] = []
        for construct in walk(execution):
            found = _decided_nests(construct, cells, execution, lines, line_span(scope.node)[1])
            if found is not None:
                edits.append(_asked_in_nests(found, lines))
                decided.append(found.span)
        for statement in walk(execution):
            if kind_of(statement) != "Assignment_Stmt" or kind_of(statement.items[0]) != "Name" \
                    or str(statement.items[0]).lower() not in cells or not _plain(statement.items[2]) \
                    or kind_of(statement.parent) == "If_Stmt" or inside(statement, {LOOP}, execution):
                continue
            span = line_span(statement)
            if span[0] != span[1] or any(low <= span[0] <= high for low, high in decided):
                continue
            cell = cells[str(statement.items[0]).lower()].array
            indent = indent_of(lines[span[0] - 1])
            edits.append(Edit(span[0], span[1], [
                f"{indent}do {cell}{_ONE} = 1, 1\n",
                "  " + lines[span[0] - 1].replace(f"{cell}(1)", f"{cell}({cell}{_ONE})"),
                f"{indent}end do\n"]))
    return "".join(apply_edits(lines, edits))


def _runs(node: Base, in_loop: bool = False) -> Iterator[tuple[list[Base], bool]]:
    """Loop nests that directly follow each other, in every statement sequence of a procedure.

    Each run comes with whether it stands in the body of a loop. A loop
    whose body holds a nest beside other statements may run around
    nests (an iteration, a time loop) or be a nest itself, with an
    accumulation of its own in every iteration; the source says which
    by stating the order of the accumulation there.
    """
    run: list[Base] = []
    for item in getattr(node, "content", ()):
        kind = kind_of(item)
        if kind == LOOP:
            run.append(item)
            continue
        if kind == "Comment":
            continue
        if run:
            yield run, in_loop
            run = []
        if kind in {"If_Construct", "Block_Construct", "Associate_Construct"}:
            yield from _runs(item, in_loop)
    if run:
        yield run, in_loop
    for item in getattr(node, "content", ()):
        if (loop := Loop.of(item)) is not None and loop.runs_around_nests():
            yield from _runs(item, True)


class _Part(NamedTuple):
    """A nest that is rewritten: what it accumulates, and the text that takes its place."""

    nest: Base
    info: _Nest
    lowered: _Lowered


def _assigned_by(nest: Base, info: _Nest) -> set[str]:
    """The scalars a nest gives values of its own: its loop variables and its temporaries."""
    return {counting.variable for node in walk(nest)
            if (loop := Loop.of(node)) is not None and (counting := loop.counting()) is not None} \
        | set(info.temporaries)


class _ProcedureReductions:
    """The nests of one procedure that only accumulate scalars: what they are, and the edits that rewrite them."""

    def __init__(self, scope: Procedure, execution: Base, lines: Sequence[str], unordered: bool) -> None:
        self.scope, self.execution, self.lines, self.unordered = scope, execution, lines, unordered
        self.last_line = line_span(scope.node.content[-1])[1]
        self.edits: list[Edit] = []
        self.records: list[ReductionRecord] = []
        self.declarations: list[str] = []
        self.infinity = False
        self._analysed: dict[int, tuple[Base, _Nest | str | None]] = {}

    def analysed(self, outer: Base, in_loop: bool) -> tuple[Base, _Nest | str | None]:
        """The nest of ``outer`` that accumulates, and what it accumulates or why it stays as it is."""
        if id(outer) not in self._analysed:
            self._analysed[id(outer)] = self._analyse(outer, in_loop)
        return self._analysed[id(outer)]

    def _analyse(self, outer: Base, in_loop: bool) -> tuple[Base, _Nest | str | None]:
        stated = marker_before(self.lines, line_span(outer)[0])
        operators: Mapping[str, str]
        private: Collection[str]
        operators, private = parse_license(stated[1].group(0)) if stated else ({}, set())
        # What is said of the loops that choose an array is said of the nest over each array.
        nest = _over_one_array(outer)
        first, last = line_span(nest)
        if (_DO_LINE.match(self.lines[first - 1]) and _END_DO_LINE.match(self.lines[last - 1])
                and (stated is not None or not in_loop)):
            return nest, _analyse(nest, self.scope, operators, private, self.lines, self.last_line, self.unordered)
        return nest, None

    def accumulating(self) -> list[tuple[Base, _Nest]]:
        """The nests that only accumulate scalars the rewrite can handle, each with what it accumulates."""
        found = [self.analysed(outer, in_loop) for run, in_loop in _runs(self.execution) for outer in run]
        return [(nest, info) for nest, info in found if isinstance(info, _Nest)]

    def rewrite(self, cells: Mapping[str, _Cell], numbers: Numbered) -> None:
        """Rewrite the nests; ``cells`` are the variables whose values stay on the device."""
        for run, in_loop in _runs(self.execution):
            group: list[_Part] = []
            accumulated: set[str] = set()
            for outer in run:
                nest, info = self.analysed(outer, in_loop)
                record: _ReductionPlace = {"procedure": self.scope.qualified, "line": line_span(nest)[0]}
                if isinstance(info, str):
                    self.records.append({**record, "reason": info})
                if info is None or isinstance(info, str):
                    self._emit(group)
                    group, accumulated = [], set()
                    continue
                # Nests share one trip to the host unless a later one reads what an earlier one leaves (what it
                # accumulates, the last values of its loop variables and of its temporaries), or one of them stands
                # in loops of its own. The device parts of a group run before its host parts.
                own = _assigned_by(nest, info)
                if group and ((set(names_in(nest)) - own) & accumulated - set(info.reductions)
                              or not all(item in run for item in (*(part.nest for part in group), nest))):
                    self._emit(group)
                    group, accumulated = [], set()
                tag = _Tag.of(numbers.take())
                repeated = self._around(outer, nest, info) if nest is not outer else None
                staying = {name: cells[name].array for name in info.reductions if name in cells}
                part = _lowered(nest, info, tag, self.lines, listed=repeated is not None, kept=staying)
                self.declarations += part["declarations"]
                self.infinity |= part["infinity"]
                rewritten: RewrittenReduction = {**record, "tag": str(tag), "variables": sorted(info.reductions)}
                if staying:
                    rewritten["kept"], rewritten["nests"] = sorted(staying), part["nests"]
                self.records.append(rewritten)
                if repeated is not None:
                    # The loops around the nest are rewritten with it: the nest of each array runs before any
                    # value is asked for.
                    self._emit(group)
                    group, accumulated = [], set()
                    self._emit_listed(outer, part, tag, *repeated)
                    rewritten["listed"] = True
                    continue
                group.append(_Part(nest, info, part))
                accumulated |= set(info.reductions) | own
            self._emit(group)
        if self.declarations:
            self._declare()

    def _emit(self, group: Sequence[_Part]) -> None:
        """One replacement for nests whose results can come back together; none for no nest."""
        if not group:
            return
        lines = self.lines
        first, last = line_span(group[0].nest)[0], line_span(group[-1].nest)[1]
        parts = [item.lowered for item in group]
        indent = parts[0]["indent"]
        replacement = [line for part in parts for line in part["setup"]]
        replacement += [line for part in parts for line in part["device"]]
        condition = " .or. ".join(part["on"] for part in parts)
        # What stays on the device is not asked for.
        if any(part["folded"] for part in parts):
            replacement.append(
                f"{indent}!$fort observe({', '.join(name for part in parts for name in part['folded'])})"
                f" if({condition})\n")
        previous = first
        for nest, _info, part in group:
            # Comments between the nests stay with the nest they precede.
            between = lines[previous - 1:line_span(nest)[0] - 1]
            replacement += [line for line in between if line.strip() and not REDUCTION_LINE.match(line)]
            replacement += part["host"]
            previous = line_span(nest)[1] + 1
        self.edits.append(Edit(first, last, replacement))

    def _around(self, outer: Base, nest: Base, info: _Nest) -> tuple[list[str], list[str]] | None:
        """The DO and END DO lines of the loops that go from array to array around ``nest``, if they can be repeated.

        They are written three times: to count the arrays, to run the
        nest for each, and to take each array's values on the host.
        """
        lines = self.lines
        (first, last), (inner_first, inner_last) = line_span(outer), line_span(nest)
        head = [code_of(line).rstrip() + "\n" for line in lines[first - 1:inner_first - 1]]
        tail = [code_of(line).rstrip() + "\n" for line in lines[inner_last:last]]
        head, tail = [line for line in head if line.strip()], [line for line in tail if line.strip()]
        if not head or len(head) != len(tail) or any(line.rstrip().endswith("&") for line in head) \
                or not all(re.match(r"(?i)\s*do\s+\w+\s*=", line) for line in head) \
                or not all(re.match(r"(?i)\s*end\s*do\s*$", line) for line in tail):
            return None
        # What the nest assigns must not decide which arrays the loops go to.
        assigned = {*info.reductions, *info.temporaries}
        if any(assigned & set(re.findall(r"\w+", line.lower())) for line in head):
            return None
        return head, tail

    def _emit_listed(self, outer: Base, part: _Lowered, tag: _Tag, head: Sequence[str], tail: Sequence[str]) -> None:
        """The replacement of loops around a nest: every array's nests first, then one trip for all their values."""
        first, last = line_span(outer)
        indent = part["indent"]
        margin = indent_of(self.lines[first - 1])

        def put(items: Iterable[str], nested: bool = True) -> list[str]:
            return [(indent if nested else margin) + item + "\n" for item in items]

        def loops(body: Sequence[str], first: Sequence[str] = ()) -> list[str]:
            return [*head, *put([*first, f"{tag}list = {tag}list + 1"]), *body, *tail]

        # Counting the arrays is the host's: no nest to try.
        replacement = put([f"{tag}lists = 0", f"{tag}list = 0"], False) \
            + loops(put([f"{tag}lists = {tag}list"]), ["!$fort host"])
        for final in part["finals"]:
            replacement += put(allocation_lines(final, f"size({final}) < {FINAL} * {tag}lists",
                                                f"max(1, {FINAL} * {tag}lists)"), False)
        replacement += put([f"if (allocated({tag}wides)) then",
                            f"  if (size({tag}wides) < {tag}lists) deallocate({tag}wides)",
                            "end if",
                            f"if (.not. allocated({tag}wides)) allocate({tag}wides(max(1, {tag}lists)))",
                            f"{tag}list = 0", f"{tag}base = 0"], False)
        # The values of one array stand behind those of the arrays before it, so that what the device wrote
        # of the array of final values is one piece.
        advance = put([f"if ({tag}on) {tag}base = {tag}base + {tag}last"])
        replacement += loops([*part["setup"], *put([f"{tag}wides({tag}list) = {tag}wide"]), *part["device"], *advance])
        replacement += put([*([f"!$fort observe({', '.join(part['folded'])}) if({tag}base > 0)"]
                              if part["folded"] else []),
                            f"{tag}list = 0", f"{tag}base = 0"], False)
        replacement += loops([*put([f"{tag}wide = {tag}wides({tag}list)",
                                    f"{tag}on = {tag}wide > 0 .and. {tag}wide <= huge({tag}total)",
                                    f"if ({tag}on) then", *("  " + item for item in part["bounds"]),
                                    f"  {tag}total = int({tag}wide)", f"  {tag}last = min({FINAL}, {tag}total)",
                                    "end if"]),
                              *part["host"], *advance])
        self.edits.append(Edit(first, last, replacement))

    def _declare(self) -> None:
        """Declare what the rewritten nests use: what they take from a module, then their variables."""
        margin = _margin(self.scope, self.lines)
        uses: list[str] = []
        if self.infinity:
            uses += [f"use, intrinsic :: ieee_arithmetic, only: {_IEEE_VALUE} => ieee_value, &",
                     f"  {_NEGATIVE_INFINITY} => ieee_negative_inf, {_POSITIVE_INFINITY} => ieee_positive_inf"]
        heading = line_span(heading_of(self.scope.node))[1]
        declarations = self.declarations
        if declarations_end(self.scope.node) == heading:
            uses, declarations = uses + declarations, []
        if uses:
            self.edits.append(Edit.after(heading, [margin + item + "\n" for item in uses]))
        if declarations:
            self.edits.append(declare(self.scope.node, self.lines, declarations, margin))


def lower_reductions(text: str, procedures: Iterable[str], *, unordered: Iterable[str] = ()
                     ) -> tuple[str, list[ReductionRecord]]:
    """Rewrite the accumulating loop nests of the selected procedures in one source.

    ``procedures`` are ``module::name`` values or globs, as in a selection;
    in those ``unordered`` names, a sum of reals needs no stated order.
    The new text reaches the residency domain through directives only.
    Returns it and one record per nest that only accumulates scalars: its ``procedure``
    and ``line``, and either ``reason``, why it stays as it is, or ``tag``,
    the prefix of the names the rewrite introduced, with ``variables``.
    ``!$fort reduction`` lines are consumed either way.
    """
    lines = text.splitlines(keepends=True)
    selected, unordered = Selected.of(procedures), Selected.of(unordered)
    if not selected.may_hold(text):
        return text, []
    edits: list[Edit] = []
    records: list[ReductionRecord] = []
    kept_values: dict[str, dict[str, _Cell]] = {}
    numbers = Numbered(Prefix.REDUCTION)
    for scope in selected.within(parse_fortran(text)):
        execution = part_of(scope.node, "Execution_Part")
        if execution is None:
            continue
        procedure = _ProcedureReductions(scope, execution, lines, scope.qualified in unordered)
        # A value that only nests use after the nest that accumulates it stays on the device.
        cells = _kept_values(scope, lines, procedure.accumulating(), sum(len(item) for item in kept_values.values()))
        if cells:
            kept_values[scope.qualified] = cells
        procedure.rewrite(cells, numbers)
        edits += procedure.edits
        records += procedure.records
    # A stated order is used or not; either way the line has done its work.
    replaced = [(first, last) for first, last, _ in edits if last >= first]
    for index, line in enumerate(lines):
        if REDUCTION_LINE.match(line) and not any(first <= index + 1 <= last for first, last in replaced):
            edits.append(Edit(index + 1, index + 1, ["\n"]))
    for first, last, _replacement in edits:
        if any(first <= other_first <= last and (other_first, other_last) != (first, last)
               for other_first, other_last, _ in edits if other_last >= other_first):
            # A marker line inside a replaced nest cannot occur: nests with directives are not rewritten.
            raise ValueError("Overlapping reduction rewrites")
    text = "".join(apply_edits(lines, edits))
    return (_keep_on_device(text, kept_values) if kept_values else text), records
