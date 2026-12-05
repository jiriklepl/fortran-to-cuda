"""Take back two things a loop nest does for the cache of a CPU.

A nest that is written for a cache works through its points strip by strip,
and keeps what one strip needs twice in a scratch array that fits the cache:

    !$omp parallel do private(i, li, line)
    do bi = 1, n, strip
      do i = bi - 1, min(bi + strip - 1, n) + 1
        li = i - bi + 1
        line(li) = u(i) * u(i)
      end do
      do i = bi, min(bi + strip - 1, n)
        li = i - bi + 1
        v(i) = line(li + 1) - line(li - 1)
      end do
    end do

On a device every point is computed for itself. Its loops count through the
points, and it has no cache for a scratch array to fit.

``forward_scratch_arrays`` reads a scratch array as what defines it. The
array is one that an OpenMP directive made private and that no dimension for
the iterations could be given to (``compiler.resident.private_arrays`` has
been through the source before). One perfect nest assigns each of its
elements once, by statements that hold nothing but assignments; what follows
that nest in the same block reads elements, and every element it reads is
shown to be one the nest assigned in the same pass through the block. Each
read then becomes the expression that defined the element, and the nest
goes:

      do i = bi, min(bi + strip - 1, n)
        li = i - bi + 1
        v(i) = (u(i + 1) * u(i + 1)) - (u(i - 1) * u(i - 1))
      end do

``join_strips`` then makes one loop of a loop over strips and the loop over
the points of a strip, for each of the loops that the directive let run in
any order, where nothing but the bounds names the strip:

    do i = 1, n

A step that is no positive constant is asked first, since no strip runs with
a step below one.

Both leave an array or a loop as it is where one of these things cannot be
shown, and say so in their records.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    ancestors,
    index_of,
    kind_of,
    parse_fortran,
    parse_fortran_once,
    part_of,
    statement_of,
)
from compiler.resident.editing import Edit, apply_edits, comment_of, indent_of, wrapped
from compiler.resident.procedures import (
    LOOP,
    NEST_STATEMENTS,
    Loop,
    Procedure,
    Selected,
    line_span,
    names_in,
    normalized,
)
from compiler.scopes.segments import PRIVATE_MARKER, collapsed_loops, private_marker, private_names

from .names import Modules, Names, subscripts_of

# How deep the least and the greatest of forms are opened to compare two forms, and how many scalars deep a
# subscript is followed to the statements that give them their values.
_CHOICES_OPENED = 6
_SCALARS_FOLLOWED = 8


class ScratchRecord(TypedDict):
    """A private scratch array: ``forwarded``, with the ``line`` of the loop it was private to, or the ``reason`` it stays."""

    procedure: str
    array: str
    line: NotRequired[int]
    forwarded: NotRequired[bool]
    reason: NotRequired[str]


class StripRecord(TypedDict):
    """A nest over strips at ``line`` whose ``loops`` were joined with the loops over their points."""

    procedure: str
    line: int
    loops: int


class _Kept(Exception):
    """Why something stays as it is."""


class _Form:
    """An integer expression as a sum of whole multiples of its parts, and a constant.

    A part is a name, the least or the greatest of several forms (``min``,
    ``max``), or any other expression that is no sum, difference or multiple:
    it counts as equal to another with the same text.
    """

    def __init__(self, terms: Mapping[str, int] | None = None, constant: int = 0,
                 inside: Mapping[str, frozenset[str]] | None = None,
                 choices: Mapping[str, tuple[str, tuple[_Form, ...]]] | None = None) -> None:
        self.terms = {part: factor for part, factor in (terms or {}).items() if factor}
        self.constant = constant
        # The names in each part, and what a part is the least or the greatest of.
        self.inside = {part: (inside or {})[part] for part in self.terms}
        self.choices = {part: choice for part, choice in (choices or {}).items() if part in self.terms}

    def plus(self, other: _Form, factor: int = 1) -> _Form:
        terms = dict(self.terms)
        for part, count in other.terms.items():
            terms[part] = terms.get(part, 0) + factor * count
        return _Form(terms, self.constant + factor * other.constant, {**self.inside, **other.inside},
                     {**self.choices, **other.choices})

    def times(self, factor: int) -> _Form:
        return _Form({part: factor * count for part, count in self.terms.items()}, factor * self.constant,
                     self.inside, self.choices)

    def names(self) -> set[str]:
        return {name for names in self.inside.values() for name in names}

    def only(self, part: str) -> _Form:
        return _Form({part: 1}, 0, self.inside, self.choices)

    def given(self, values: Mapping[str, _Form]) -> _Form:
        """The form with each name that has a value replaced by it."""
        result = _Form(constant=self.constant)
        for part, factor in self.terms.items():
            if part in values:
                result = result.plus(values[part], factor)
            elif not self.inside[part] & set(values):
                result = result.plus(self.only(part), factor)
            elif part in self.choices:
                kind, forms = self.choices[part]
                result = result.plus(_choice(kind, [form.given(values) for form in forms]), factor)
            else:
                raise _Kept(f"{part} is no sum of the loops' variables")
        return result

    def text(self) -> str:
        pieces = [("-" if factor < 0 else "+") + ("" if abs(factor) == 1 else f"{abs(factor)}*")
                  + (f"({part})" if abs(factor) != 1 and _divides(part) else part)
                  for part, factor in sorted(self.terms.items())]
        if self.constant or not pieces:
            pieces.append(("-" if self.constant < 0 else "+") + str(abs(self.constant)))
        return "".join(pieces).lstrip("+")


def _divides(part: str) -> bool:
    """Whether a part's text divides outside parentheses: a factor before it would be a dividend."""
    depth = 0
    for character in part:
        depth += (character == "(") - (character == ")")
        if character == "/" and depth == 0:
            return True
    return False


def _choice(kind: str, forms: Sequence[_Form]) -> _Form:
    part = kind + "(" + ",".join(sorted(form.text() for form in forms)) + ")"
    return _Form({part: 1}, 0, {part: frozenset(name for form in forms for name in form.names())},
                 {part: (kind, tuple(forms))})


def _form(node: Base) -> _Form:
    kind = kind_of(node)
    if kind == "Name":
        name = str(node).lower()
        return _Form({name: 1}, 0, {name: frozenset({name})})
    if kind == "Int_Literal_Constant" and str(node).isdigit():
        return _Form(constant=int(str(node)))
    if kind == "Parenthesis":
        return _form(node.items[1])
    if kind == "Level_2_Expr" and node.items[1] in {"+", "-"}:
        return _form(node.items[0]).plus(_form(node.items[2]), 1 if node.items[1] == "+" else -1)
    if kind == "Level_2_Unary_Expr" and node.items[0] in {"+", "-"}:
        return _form(node.items[1]).times(1 if node.items[0] == "+" else -1)
    if kind == "Add_Operand" and node.items[1] == "*":
        left, right = _form(node.items[0]), _form(node.items[2])
        if not left.terms:
            return right.times(left.constant)
        if not right.terms:
            return left.times(right.constant)
    if kind == "Intrinsic_Function_Reference" and str(node.items[0]).lower() in {"min", "max"} \
            and kind_of(node.items[1]) == "Actual_Arg_Spec_List":
        return _choice(str(node.items[0]).lower(), [_form(item) for item in node.items[1].items])
    part = normalized(node)
    return _Form({part: 1}, 0, {part: frozenset(names_in(node))})


def _never_above(low: _Form, high: _Form, depth: int = 0) -> bool:
    """Whether ``low <= high`` whatever their parts are.

    The least of several forms is below what one of them is below, and above
    what all of them are above; the greatest the other way round.
    """
    difference = high.plus(low, -1)
    if not difference.terms:
        return difference.constant >= 0
    if depth > _CHOICES_OPENED:
        return False
    for form, upper in ((high, True), (low, False)):
        for part, (kind, forms) in form.choices.items():
            if form.terms[part] != 1:
                continue
            rest = form.plus(form.only(part), -1)
            each = [_never_above(low, rest.plus(item), depth + 1) if upper else
                    _never_above(rest.plus(item), high, depth + 1) for item in forms]
            return all(each) if (kind == "min") == upper else any(each)
    return False


class _Counted(NamedTuple):
    """How a DO construct counts: its variable in lower case, its bounds and its step, None where it has none."""

    variable: str
    lower: Base
    upper: Base
    step: Base | None


def _counted(node: Base) -> _Counted:
    """How a DO construct counts; ``_Kept`` for one that does not."""
    loop = Loop(node)
    limits = loop.limits
    if loop.variable is None or len(limits) not in {2, 3}:
        raise _Kept("a loop does not count")
    return _Counted(loop.variable, limits[0], limits[1], limits[2] if len(limits) == 3 else None)


def _assigned(nodes: Iterable[Base]) -> set[str]:
    """The names that statements give a value: scalars and arrays they assign, and the variables of their loops."""
    found: set[str] = set()
    for node in nodes:
        for item in walk(node):
            if kind_of(item) == "Assignment_Stmt":
                found.update(names_in(item.items[0])[:1])
            elif kind_of(item) == "Loop_Control" and item.items[1]:
                found.add(str(item.items[1][0]).lower())
    return found


# The statements that open a part of a construct: what stands before one is not always run before what follows.
_PARTS = frozenset({"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt", "Select_Case_Stmt", "Case_Stmt", "Where_Construct_Stmt",
                    "Elsewhere_Stmt", "Masked_Elsewhere_Stmt"})


def _before(node: Base, top: Base) -> Iterator[Base]:
    """The statements that always run before ``node`` in the pass through the loops and branches it stands in."""
    while node is not top and node.parent is not None:
        siblings = node.parent.content if hasattr(node.parent, "content") else ()
        place = next((index for index, item in enumerate(siblings) if item is node), 0)
        for item in reversed(siblings[:place]):
            if kind_of(item) in _PARTS:
                break
            yield item
        node = node.parent


def _has_value(reference: Base, top: Base) -> bool:
    """Whether a name is given its value where it is read: by a loop it stands in, or by a statement before it."""
    name = str(reference).lower()
    statement = statement_of(reference)
    if kind_of(statement) == "Assignment_Stmt" and statement.items[0] is reference:
        return True
    if kind_of(statement) == "Nonlabel_Do_Stmt" and kind_of(statement.items[1]) == "Loop_Control" \
            and statement.items[1].items[1] and statement.items[1].items[1][0] is reference:
        return True
    node = statement
    while node is not top and node.parent is not None:
        node = node.parent
        if kind_of(node) == LOOP and _counted(node).variable == name:
            return True
    return any(kind_of(item) == "Assignment_Stmt" and normalized(item.items[0]) == name
               for item in _before(statement, top))


# What may follow a nest that assigns a scratch array, in its block.
_ACTIONS = NEST_STATEMENTS | {"Continue_Stmt", "Cycle_Stmt", "Comment"}


def _name_pattern(names: Iterable[str]) -> re.Pattern[str]:
    return re.compile(r"(?<![\w%])(?<!\d\.)(" + "|".join(re.escape(name) for name in sorted(names)) + r")(?!\w)",
                      re.IGNORECASE)


class _Range(NamedTuple):
    """A loop that counts by one: its variable and its bounds."""

    variable: str
    lower: _Form
    upper: _Form


class _Place(NamedTuple):
    """A subscript of an assigned element: the variable of the loop that runs it, and what is added to it."""

    variable: str
    added: _Form


class _Element(NamedTuple):
    """The elements a nest assigns of one array: their subscripts, and the text of what an element is."""

    places: list[_Place]
    text: str


class _Producer:
    """A perfect nest that assigns scratch arrays element by element, and what each element is."""

    def __init__(self, nest: Base, names: Names, block: Sequence[Base]) -> None:
        self.nest = nest
        self.loops: list[_Range] = []
        chain = Loop(nest).chain()
        for loop in chain:
            counted = _counted(loop.node)
            if counted.step is not None:
                raise _Kept("the nest that assigns it does not count by one")
            self.loops.append(_Range(counted.variable, _form(counted.lower), _form(counted.upper)))
        statements = chain[-1].body()
        if any(kind_of(item) != "Assignment_Stmt" for item in statements):
            raise _Kept("the nest that assigns it holds more than assignments")
        self.variables = [variable for variable, _lower, _upper in self.loops]
        changed = _assigned(block)
        for _variable, lower, upper in self.loops:
            if (lower.names() | upper.names()) & changed:
                raise _Kept("the bounds of the nest that assigns it change in the block")
        # The scalars of the nest's statements: as sums of its variables where they are sums, and as text.
        sums: dict[str, _Form] = {}
        texts: dict[str, str] = {}
        self.scalars: set[str] = set()
        self.elements: dict[str, _Element] = {}
        for statement in statements:
            target, value = statement.items[0], statement.items[2]
            text = str(value)
            if "'" in text or '"' in text:
                raise _Kept("the nest that assigns it holds a character constant")
            if texts:
                text = _name_pattern(texts).sub(lambda match: "(" + texts[match.group(1).lower()] + ")", text)
            if kind_of(target) == "Name":
                name = str(target).lower()
                if name in self.scalars or name in self.variables or not names.own_scalar(name):
                    raise _Kept(f"the nest that assigns it changes {name}")
                self.scalars.add(name)
                texts[name] = text
                with suppress(_Kept):
                    sums[name] = _form(value).given(sums)
                continue
            if kind_of(target) != "Part_Ref":
                raise _Kept("the nest that assigns it assigns more than scalars and elements")
            array = str(target.items[0]).lower()
            if array in self.elements:
                raise _Kept(f"{array} is assigned twice")
            places: list[_Place] = []
            for subscript in subscripts_of(target):
                if kind_of(subscript) == "Subscript_Triplet":
                    raise _Kept(f"{array} is assigned by sections")
                form = _form(subscript).given(sums)
                counted = [variable for variable in self.variables if variable in form.terms]
                if len(counted) != 1 or form.terms[counted[0]] != 1:
                    raise _Kept(f"a subscript of {array} is not one variable of the loops and what is added to it")
                added = form.plus(form.only(counted[0]), -1)
                if added.names() & (changed | self.scalars):
                    raise _Kept(f"a subscript of {array} changes in the block")
                places.append(_Place(counted[0], added))
            if sorted(variable for variable, _added in places) != sorted(self.variables):
                raise _Kept(f"{array} has no element for each iteration of the nest that assigns it")
            # What the element is made of may not change before it is read.
            used = set(names_in(parse_expression(text)))
            if used & (changed - set(self.variables)):
                raise _Kept(f"what {array} is assigned from changes in the block")
            self.elements[array] = _Element(places, text)

    def bounds(self, variable: str) -> tuple[_Form, _Form]:
        return next((lower, upper) for name, lower, upper in self.loops if name == variable)


def parse_expression(text: str) -> Base:
    """The tree of an expression."""
    tree = parse_fortran_once(f"subroutine fort_s()\nfort_x = {text}\nend subroutine\n")
    return next(item for item in walk(tree) if kind_of(item) == "Assignment_Stmt").items[2]


def _reads(producer: _Producer, array: str, reference: Base, top: Base, block: Sequence[Base]) -> str:
    """What an element that is read was assigned: the defining expression at the place of the read."""
    places, text = producer.elements[array]
    subscripts = subscripts_of(reference)
    if len(subscripts) != len(places) or any(kind_of(item) == "Subscript_Triplet" for item in subscripts):
        raise _Kept(f"{array} is read by more than its elements")
    statement = statement_of(reference)
    if kind_of(statement) == "Nonlabel_Do_Stmt":
        raise _Kept(f"{array} is read by the bounds of a loop")
    # The loops the read stands in, inside the block, and what the scalars before it are.
    loops: dict[str, tuple[_Form, _Form]] = {}
    node = statement
    while node is not top:
        node = node.parent
        if kind_of(node) == LOOP:
            counted = _counted(node)
            if counted.step is not None:
                raise _Kept(f"a loop that reads {array} does not count by one")
            loops[counted.variable] = (_form(counted.lower), _form(counted.upper))
    changed = _assigned(block)

    def value(form: _Form, place: Base, depth: int = 0) -> _Form:
        """The form in the variables of the loops, with each scalar as the one statement before ``place`` gives it."""
        known: dict[str, _Form] = {}
        for name in sorted(form.names() & changed - set(loops)):
            given = [item for item in walk(top) if kind_of(item) == "Assignment_Stmt"
                     and normalized(item.items[0]) == name]
            before = [item for item in _before(place, top) if any(item is other for other in given)]
            if len(given) != 1 or len(before) != 1 or depth > _SCALARS_FOLLOWED:
                raise _Kept(f"{name}, in a subscript of {array}, has no one value where it is read")
            known[name] = value(_form(given[0].items[2]), given[0], depth + 1)
        return form.given(known)

    shifted: dict[str, str] = {}
    for (variable, added), subscript in zip(places, subscripts, strict=True):
        index = value(_form(subscript), statement).plus(added, -1)
        lower, upper = producer.bounds(variable)
        counted = [name for name in loops if name in index.terms]
        low = high = index
        if len(counted) == 1 and abs(index.terms[counted[0]]) == 1:
            first, last = (value(bound, _loop_of(statement, counted[0], top)) for bound in loops[counted[0]])
            if (first.names() | last.names()) & set(loops):
                raise _Kept(f"a loop that reads {array} is bounded by another")
            ends = {counted[0]: first}, {counted[0]: last}
            low, high = (index.given(end) for end in (ends if index.terms[counted[0]] == 1 else ends[::-1]))
        elif counted:
            raise _Kept(f"a subscript of {array} is not one variable of the loops and what is added to it")
        if not (_never_above(lower, low) and _never_above(high, upper)):
            raise _Kept(f"{array} may be read where the nest before did not assign it")
        shifted[variable] = index.text()
    return _name_pattern(shifted).sub(lambda match: "(" + shifted[match.group(1).lower()] + ")", text)


def _loop_of(node: Base, variable: str, top: Base) -> Base:
    while node is not top:
        node = node.parent
        if kind_of(node) == LOOP and _counted(node).variable == variable:
            return node
    raise _Kept("a loop is not found")


def _scratch(scope: Procedure, lines: Sequence[str], names: Names) -> dict[str, int]:
    """The private arrays of run-time size that a procedure holds as it declares them, by the line of their loop."""
    found: dict[str, int] = {}
    for node in walk(scope.node):
        if kind_of(node) != LOOP:
            continue
        first = line_span(Loop(node).statement)[1]
        for name in sorted(private_names(comment_of(lines[first - 1]))):
            declared = names.own.get(name)
            if declared is not None and declared.bounds is not None and names.private(name) \
                    and re.search(r"[a-z]", declared.bounds):
                found.setdefault(name, first)
    return found


def _block(nest: Base) -> tuple[list[Base], list[Base]]:
    """The statements that one pass runs through with a nest, and those of them after it."""
    # A loop's own statement is none of them.
    block = [item for item in nest.parent.content if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt"}]
    return block, block[index_of(block, nest) + 1:]


class _Assigning(NamedTuple):
    """A nest that assigns scratch arrays, and those arrays."""

    nest: Base
    arrays: list[str]


class _Rewritten(NamedTuple):
    """A statement that reads scratch arrays, and its text with what defines the elements in their place."""

    statement: Base
    text: str


@dataclass
class _Plan:
    """A nest that assigns scratch arrays and goes: its arrays, and the statements that read them, by their id."""

    nest: Base
    arrays: list[str]
    rewritten: dict[int, _Rewritten]


class _Forwarding:
    """The scratch arrays of a procedure, the nests that assign them, and why an array stays as it is."""

    def __init__(self, execution: Base, scratch: Collection[str], names: Names) -> None:
        self.execution, self.names = execution, names
        self.reasons: dict[str, str] = {}
        # The nests that assign each array: a procedure may use one scratch array in several blocks, each of
        # which assigns it before it reads it. And the arrays of each nest, by the nest's id.
        self.assigning: dict[str, list[Base]] = {}
        self.nests: dict[int, _Assigning] = {}
        for array in sorted(scratch):
            for statement in walk(execution):
                if kind_of(statement) != "Assignment_Stmt" or names_in(statement.items[0])[:1] != [array]:
                    continue
                if kind_of(statement.parent) != LOOP:
                    self.reasons[array] = "a statement outside the loops assigns it"
                    continue
                nest = statement.parent
                while kind_of(nest.parent) == LOOP and len(Loop(nest.parent).body()) == 1:
                    nest = nest.parent
                arrays = self.nests.setdefault(id(nest), _Assigning(nest, [])).arrays
                if array not in arrays:
                    arrays.append(array)
                self.assigning.setdefault(array, []).append(nest)
            if array not in self.assigning:
                self.reasons.setdefault(array, "nothing assigns it")

    def _owner(self, name: Base, array: str) -> Base | None:
        """The nest that assigns the element a use of the array names: the one it stands in, or after in its block."""
        above = (*ancestors(name), name)
        for nest in self.assigning.get(array, ()):
            if any(part is nest for part in above) or any(part is item for item in _block(nest)[1] for part in above):
                return nest
        return None

    def _reads(self, nest: Base, arrays: Collection[str]) -> dict[int, _Rewritten]:
        """The statements that read what ``nest`` assigns, each with the defining expressions in place of the reads.

        Raises ``_Kept`` where the nest has to stay.
        """
        block, later = _block(nest)
        if any(kind_of(item) in _PARTS for item in later):
            raise _Kept("the nest that assigns it stands in a branch that others follow")
        producer = _Producer(nest, self.names, block)
        if sorted(producer.elements) != sorted(arrays):
            raise _Kept("the nest that assigns it assigns other arrays too")
        for item in (nest, *later):
            for part in walk(item):
                if getattr(part, "item", None) is not None and kind_of(part) not in _ACTIONS:
                    raise _Kept(f"a {kind_of(part)} follows the nest that assigns it")
                if kind_of(part) == "Part_Ref" and not self.names.array(str(part.items[0])):
                    raise _Kept(f"{str(part.items[0]).lower()} may be a function")
        # Every use of the arrays that is this nest's: the assignment, and reads of elements in what follows.
        rewritten: dict[int, _Rewritten] = {}
        done: set[tuple[int, str]] = set()
        for name in walk(self.execution):
            if kind_of(name) != "Name" or str(name).lower() not in arrays:
                continue
            array = str(name).lower()
            mine = self._owner(name, array)
            if mine is None:
                raise _Kept(f"{array} is used where no nest of its block assigned it before")
            if mine is not nest:
                continue
            if any(part is nest for part in ancestors(name)):
                if kind_of(name.parent) == "Part_Ref" and statement_of(name).items[0] is name.parent:
                    continue
                raise _Kept(f"the nest that assigns {array} reads it")
            top = next(item for item in later if any(part is item for part in (*ancestors(name), name)))
            if kind_of(name.parent) != "Part_Ref" or name.parent.items[0] is not name:
                raise _Kept(f"{array} is used beyond the elements that the block reads after assigning them")
            statement = statement_of(name)
            if kind_of(statement) == "Assignment_Stmt" and any(
                    part is statement.items[0] for part in (*ancestors(name), name)):
                raise _Kept(f"{array} is assigned again")
            expression = _reads(producer, array, name.parent, top, block)
            if (id(statement), str(name.parent)) in done:
                continue  # The same element, read a second time by the statement.
            done.add((id(statement), str(name.parent)))
            text = rewritten[id(statement)].text if id(statement) in rewritten else str(statement)
            found = re.compile(r"(?<![\w%])" + re.escape(str(name.parent)))
            if not found.search(text):
                raise _Kept(f"a read of {array} is not found in its statement")
            rewritten[id(statement)] = _Rewritten(
                statement, found.sub(lambda _match, new=expression: "(" + new + ")", text))
        # Nothing else may depend on the nest: its scalars and variables get their values anew where they are read.
        for name in walk(self.execution):
            if kind_of(name) == "Name" and str(name).lower() in {*producer.scalars, *producer.variables} \
                    and not any(part is nest for part in ancestors(name)) and not _has_value(name, self.execution):
                raise _Kept(f"{str(name).lower()} keeps its value from the nest that assigns it")
        return rewritten

    def plans(self) -> list[_Plan]:
        """The nests that go, with all their arrays: an array goes only if it goes from every block that uses it."""
        plans: dict[int, _Plan] = {}
        for nest, arrays in self.nests.values():
            try:
                plans[id(nest)] = _Plan(nest, arrays, self._reads(nest, arrays))
            except _Kept as kept:
                for array in arrays:
                    self.reasons.setdefault(array, str(kept))
        while True:
            lost = [key for key, plan in plans.items() if any(array in self.reasons for array in plan.arrays)]
            if not lost:
                return list(plans.values())
            for key in lost:
                for array in plans.pop(key).arrays:
                    self.reasons.setdefault(array, "another array of the nest that assigns it stays")


def _forward(scope: Procedure, lines: Sequence[str], names: Names) -> tuple[list[Edit], list[ScratchRecord], set[str]]:
    """The edits that forward the scratch arrays of a procedure, a record for each array, and the arrays forwarded."""
    execution = part_of(scope.node, "Execution_Part")
    changes: list[Edit] = []
    if execution is None:
        return changes, [], set()
    scratch = _scratch(scope, lines, names)
    forwarding = _Forwarding(execution, scratch, names)
    forwarded: set[str] = set()
    for plan in forwarding.plans():
        changes.append(Edit(*line_span(plan.nest), []))
        for statement, text in plan.rewritten.values():
            start, end = line_span(statement)
            changes.append(Edit(start, end, wrapped(text, indent_of(lines[start - 1]))))
        forwarded.update(plan.arrays)
    records: list[ScratchRecord] = [
        {"procedure": scope.qualified, "array": array, "line": scratch[array], "forwarded": True}
        if array in forwarded else {"procedure": scope.qualified, "array": array, "reason": forwarding.reasons[array]}
        for array in sorted(scratch)]
    return changes, records, forwarded


def forward_scratch_arrays(text: str, procedures: Iterable[str], sources: Sequence[str] = ()
                           ) -> tuple[str, list[ScratchRecord]]:
    """Read the private scratch arrays of the selected procedures of one source as what defines them.

    ``procedures`` are ``module::name`` values or globs, as in a selection;
    ``sources`` are the texts of the project's other sources, where names
    that reach a procedure through USE statements are declared. Returns the
    new text and a record for each array (see the module).
    """
    selected = Selected.of(procedures)
    if PRIVATE_MARKER.search(text) is None or not selected.may_hold(text):
        return text, []
    modules = Modules(text, sources)
    lines = text.splitlines(keepends=True)
    changes: list[Edit] = []
    records: list[ScratchRecord] = []
    for scope in selected.within(parse_fortran(text)):
        found, noted, forwarded = _forward(scope, lines, Names(scope, modules))
        records += noted
        changes += found
        if forwarded:
            # The arrays are no longer used: no loop needs to hear of them.
            first, last = line_span(scope.node)
            taken = {start for start, _end, _new in found}
            for number in range(first, last + 1):
                if number not in taken and PRIVATE_MARKER.search(lines[number - 1]):
                    kept = private_names(lines[number - 1]) - forwarded
                    changes.append(Edit(number, number, [PRIVATE_MARKER.sub(
                        lambda _match, kept=kept: private_marker(kept), lines[number - 1])]))
    return "".join(apply_edits(lines, changes, ties_by_text=True)), records


class _Strip(NamedTuple):
    """A loop over strips: its DO construct, its bounds and the width of a strip."""

    node: Base
    lower: _Form
    upper: _Form
    step: _Form


def _strips(top: Base, lines: Sequence[str]) -> tuple[list[_Strip], list[Base], str] | None:
    """The loops over strips that start at a loop, the loops over their points, and what must hold of the steps."""
    line = lines[line_span(Loop(top).statement)[1] - 1]
    allowed = collapsed_loops(comment_of(line))
    strips: list[_Strip] = []
    node = top
    while len(strips) < allowed:
        counted = _counted(node)
        inner = Loop(node).body()
        if counted.step is None or len(inner) != 1 or kind_of(inner[0]) != LOOP:
            break
        strips.append(_Strip(node, _form(counted.lower), _form(counted.upper), _form(counted.step)))
        node = inner[0]
    if not strips:
        return None
    points: list[Base] = []
    open_strips = {_counted(strip.node).variable: strip for strip in strips}
    while open_strips:
        if kind_of(node) != LOOP:
            return None
        counted = _counted(node)
        begin = _form(counted.lower)
        if counted.step is not None or len(begin.terms) != 1 or begin.constant \
                or next(iter(begin.terms)) not in open_strips or begin.terms[next(iter(begin.terms))] != 1:
            return None
        strip = open_strips.pop(next(iter(begin.terms)))
        # The last point of the strip: min(strip + step - 1, the last point of all).
        end = begin.plus(strip.step).plus(_Form(constant=1), -1)
        if not _equal(_form(counted.upper), _choice("min", [end, strip.upper])):
            return None
        points.append(node)
        inner = Loop(node).body()
        if open_strips and len(inner) != 1:
            return None
        node = inner[0] if inner else node
    conditions = [f"{strip.step.text()} >= 1" for strip in strips if strip.step.terms or strip.step.constant < 1]
    return strips, points, " .and. ".join(conditions)


def _equal(one: _Form, other: _Form) -> bool:
    return _never_above(one, other) and _never_above(other, one)


def _unread(top: Base, execution: Base, private: set[str], names: Names) -> list[Base]:
    """The statements of a nest that give a private scalar a value nothing reads."""
    read = {str(name).lower() for name in walk(execution) if kind_of(name) == "Name"
            and not (kind_of(statement_of(name)) == "Assignment_Stmt" and statement_of(name).items[0] is name)}
    return [item for item in walk(top) if kind_of(item) == "Assignment_Stmt" and kind_of(item.items[0]) == "Name"
            and str(item.items[0]).lower() in private - read and names.own_scalar(str(item.items[0]).lower())
            and all(names.array(str(part.items[0])) for part in walk(item.items[2]) if kind_of(part) == "Part_Ref")]


def _names_of(statement: Base) -> set[int]:
    """The ids of the names in a statement."""
    return {id(name) for name in walk(statement) if kind_of(name) == "Name"}


def _join(scope: Procedure, lines: Sequence[str], names: Names) -> tuple[list[Edit], list[StripRecord]]:
    """The edits that join the loops over strips of a procedure with the loops over their points, and their records."""
    execution = part_of(scope.node, "Execution_Part")
    changes: list[Edit] = []
    records: list[StripRecord] = []
    if execution is None:
        return changes, records
    # Joined nests that stand next to each other under one condition share its IF construct.
    opened: tuple[Base, str] | None = None
    for top in [node for node in walk(execution) if kind_of(node) == LOOP]:
        try:
            found = _strips(top, lines)
            if found is None:
                continue
            strips, points, condition = found
            variables = {_counted(strip.node).variable for strip in strips}
            fixed = set().union(*(strip.lower.names() | strip.upper.names() | strip.step.names() for strip in strips))
            if fixed & _assigned([top]):
                continue
            opening = line_span(Loop(top).statement)[1]
            unread = _unread(top, execution, private_names(lines[opening - 1]), names)
            gone = {id(name) for statement in unread for name in walk(statement)}
            # Nothing but the bounds of the loops over the points may name a strip.
            bounds = set().union(*(_names_of(Loop(node).statement) for node in points))
            own = set().union(*(_names_of(Loop(strip.node).statement) for strip in strips))
            if any(kind_of(name) == "Name" and str(name).lower() in variables and id(name) not in bounds | own | gone
                   and (any(part is top for part in ancestors(name)) or not _has_value(name, execution))
                   for name in walk(execution)):
                continue
        except _Kept:
            continue
        first = line_span(top)[0]
        changes += [Edit(*line_span(statement), []) for statement in unread]
        indent = indent_of(lines[first - 1])
        private = private_names(lines[opening - 1]) - variables
        before = [item for item in top.parent.content[:index_of(top.parent.content, top)] if kind_of(item) != "Comment"]
        joins = opened is not None and condition and opened[1] == condition and before and before[-1] is opened[0]
        for place, strip in enumerate(strips):
            start, end = line_span(Loop(strip.node).statement), line_span(Loop(strip.node).end)
            guarded = condition and place == 0
            changes.append(Edit(*start, [f"{indent}if ({condition}) then\n"] if guarded and not joins else []))
            changes.append(Edit(*end, [f"{indent}end if\n"] if guarded else []))
        if joins:
            # The IF construct of the nest before goes on to the end of this one.
            closing = line_span(Loop(opened[0]).end)
            changes[:] = [change for change in changes if change[:2] != closing]
            changes.append(Edit(*closing, []))
        opened = (top, condition) if condition else None
        for place, node in enumerate(points):
            counted = _counted(node)
            strip = next(item for item in strips
                         if _form(counted.lower).terms.get(_counted(item.node).variable) == 1)
            marker = "  " + private_marker(private, len(points)) if place == 0 else ""
            changes.append(Edit(*line_span(Loop(node).statement), [
                f"{indent}do {counted.variable} = {strip.lower.text()}, {strip.upper.text()}{marker}\n"]))
        records.append({"procedure": scope.qualified, "line": first, "loops": len(strips)})
    return changes, records


def join_strips(text: str, procedures: Iterable[str], sources: Sequence[str] = ()) -> tuple[str, list[StripRecord]]:
    """Make one loop of each loop over strips and the loop over a strip's points, in the selected procedures.

    A statement of such a nest that gives a private scalar a value which
    nothing reads goes with the strips. ``sources`` are the project's other
    sources, as for ``forward_scratch_arrays``. Returns the new text and a
    record for each nest that was joined (see the module).
    """
    selected = Selected.of(procedures)
    if PRIVATE_MARKER.search(text) is None or not selected.may_hold(text):
        return text, []
    modules = Modules(text, sources)
    lines = text.splitlines(keepends=True)
    changes: list[Edit] = []
    records: list[StripRecord] = []
    for scope in selected.within(parse_fortran(text)):
        found, noted = _join(scope, lines, Names(scope, modules))
        changes += found
        records += noted
    return "".join(apply_edits(lines, changes, ties_by_text=True)), records
