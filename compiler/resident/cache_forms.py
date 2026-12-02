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
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from fnmatch import fnmatchcase
from typing import NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, parse_fortran, part_of
from compiler.resident.procedures import (
    Procedure,
    holds_selected,
    line_span,
    names_in,
    normalized,
    procedures_of,
    wrapped,
)
from compiler.scopes.segments import PRIVATE_MARKER, collapsed_loops, private_marker, private_names

from .anchors import strip_inline_comment
from .names import Modules, Names, subscripts_of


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
        pieces = [("-" if factor < 0 else "+") + ("" if abs(factor) == 1 else f"{abs(factor)}*") + part
                  for part, factor in sorted(self.terms.items())]
        if self.constant or not pieces:
            pieces.append(("-" if self.constant < 0 else "+") + str(abs(self.constant)))
        return "".join(pieces).lstrip("+")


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
    if depth > 6:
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


def _loop(node: Base) -> tuple[str, Base, Base, Base | None]:
    """The variable, bounds and step of a counted DO construct."""
    statement = next(item for item in node.content if kind_of(item) == "Nonlabel_Do_Stmt")
    control = statement.items[1]
    counted = control.items[1] if control is not None and kind_of(control) == "Loop_Control" else None
    if not counted or len(counted[1]) not in {2, 3}:
        raise _Kept("a loop does not count")
    return str(counted[0]).lower(), counted[1][0], counted[1][1], counted[1][2] if len(counted[1]) == 3 else None


def _body(node: Base) -> list[Base]:
    return [item for item in node.content if kind_of(item) not in {"Comment", "Nonlabel_Do_Stmt", "End_Do_Stmt"}]


def _is_loop(node: Base) -> bool:
    return kind_of(node) == "Block_Nonlabel_Do_Construct"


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


def _statement(node: Base) -> Base:
    """The statement a node stands in: what has source lines of its own."""
    while getattr(node, "item", None) is None:
        node = node.parent
    return node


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
    statement = _statement(reference)
    if kind_of(statement) == "Assignment_Stmt" and statement.items[0] is reference:
        return True
    if kind_of(statement) == "Nonlabel_Do_Stmt" and kind_of(statement.items[1]) == "Loop_Control" \
            and statement.items[1].items[1] and statement.items[1].items[1][0] is reference:
        return True
    node = statement
    while node is not top and node.parent is not None:
        node = node.parent
        if _is_loop(node) and _loop(node)[0] == name:
            return True
    return any(kind_of(item) == "Assignment_Stmt" and normalized(item.items[0]) == name
               for item in _before(statement, top))


_ACTIONS = frozenset({"Assignment_Stmt", "Nonlabel_Do_Stmt", "End_Do_Stmt", "If_Then_Stmt", "Else_If_Stmt", "Else_Stmt",
                      "End_If_Stmt", "If_Stmt", "Continue_Stmt", "Cycle_Stmt", "Comment"})


def _name_pattern(names: Iterable[str]) -> re.Pattern[str]:
    return re.compile(r"(?<![\w%])(?<!\d\.)(" + "|".join(re.escape(name) for name in sorted(names)) + r")(?!\w)",
                      re.IGNORECASE)


class _Producer:
    """A perfect nest that assigns scratch arrays element by element, and what each element is."""

    def __init__(self, nest: Base, names: Names, block: Sequence[Base]) -> None:
        self.nest = nest
        self.loops: list[tuple[str, _Form, _Form]] = []
        node = nest
        while True:
            variable, lower, upper, step = _loop(node)
            if step is not None:
                raise _Kept("the nest that assigns it does not count by one")
            self.loops.append((variable, _form(lower), _form(upper)))
            inner = _body(node)
            if len(inner) == 1 and _is_loop(inner[0]):
                node = inner[0]
                continue
            break
        statements = _body(node)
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
        # Each array's subscripts, as the variable and what is added to it, and the text of its elements.
        self.elements: dict[str, tuple[list[tuple[str, _Form]], str]] = {}
        for statement in statements:
            target, value = statement.items[0], statement.items[2]
            text = str(value)
            if "'" in text or '"' in text:
                raise _Kept("the nest that assigns it holds a character constant")
            if texts:
                text = _name_pattern(texts).sub(lambda match: "(" + texts[match.group(1).lower()] + ")", text)
            if kind_of(target) == "Name":
                name = str(target).lower()
                if name in self.scalars or name in self.variables or not _own_scalar(names, name):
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
            places: list[tuple[str, _Form]] = []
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
                places.append((counted[0], added))
            if sorted(variable for variable, _added in places) != sorted(self.variables):
                raise _Kept(f"{array} has no element for each iteration of the nest that assigns it")
            # What the element is made of may not change before it is read.
            used = set(names_in(parse_expression(text)))
            if used & (changed - set(self.variables)):
                raise _Kept(f"what {array} is assigned from changes in the block")
            self.elements[array] = (places, text)

    def bounds(self, variable: str) -> tuple[_Form, _Form]:
        return next((lower, upper) for name, lower, upper in self.loops if name == variable)


def parse_expression(text: str) -> Base:
    """The tree of an expression."""
    tree = parse_fortran(f"subroutine fort_s()\nfort_x = {text}\nend subroutine\n")
    return next(item for item in walk(tree) if kind_of(item) == "Assignment_Stmt").items[2]


def _own_scalar(names: Names, name: str) -> bool:
    found = names.own.get(name)
    return (found is not None and found[2] is None and name not in names.dummies and not names.program
            and not re.search(r"\b(allocatable|pointer|target|save)\b", found[1]) and not found[3])


def _reads(producer: _Producer, array: str, reference: Base, top: Base, block: Sequence[Base]) -> str:
    """What an element that is read was assigned: the defining expression at the place of the read."""
    places, text = producer.elements[array]
    subscripts = subscripts_of(reference)
    if len(subscripts) != len(places) or any(kind_of(item) == "Subscript_Triplet" for item in subscripts):
        raise _Kept(f"{array} is read by more than its elements")
    statement = _statement(reference)
    if kind_of(statement) == "Nonlabel_Do_Stmt":
        raise _Kept(f"{array} is read by the bounds of a loop")
    # The loops the read stands in, inside the block, and what the scalars before it are.
    loops: dict[str, tuple[_Form, _Form]] = {}
    node = statement
    while node is not top:
        node = node.parent
        if _is_loop(node):
            variable, lower, upper, step = _loop(node)
            if step is not None:
                raise _Kept(f"a loop that reads {array} does not count by one")
            loops[variable] = (_form(lower), _form(upper))
    changed = _assigned(block)

    def value(form: _Form, place: Base, depth: int = 0) -> _Form:
        """The form in the variables of the loops, with each scalar as the one statement before ``place`` gives it."""
        known: dict[str, _Form] = {}
        for name in sorted(form.names() & changed - set(loops)):
            given = [item for item in walk(top) if kind_of(item) == "Assignment_Stmt"
                     and normalized(item.items[0]) == name]
            before = [item for item in _before(place, top) if any(item is other for other in given)]
            if len(given) != 1 or len(before) != 1 or depth > 8:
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
        if _is_loop(node) and _loop(node)[0] == variable:
            return node
    raise _Kept("a loop is not found")


def _scratch(scope: Procedure, lines: Sequence[str], names: Names) -> dict[str, int]:
    """The private arrays of run-time size that a procedure still holds as it declares them, by the line of their loop."""
    found: dict[str, int] = {}
    for node in walk(scope.node):
        if not _is_loop(node):
            continue
        first = line_span(next(item for item in node.content if kind_of(item) == "Nonlabel_Do_Stmt"))[1]
        for name in sorted(private_names(strip_inline_comment(lines[first - 1].rstrip("\n"))[1])):
            declared = names.own.get(name)
            if declared is not None and declared[2] is not None and names.private(name) \
                    and re.search(r"[a-z]", declared[2]):
                found.setdefault(name, first)
    return found


def _forward(scope: Procedure, lines: Sequence[str], names: Names
             ) -> tuple[list[tuple[int, int, list[str]]], list[ScratchRecord], set[str]]:
    execution = part_of(scope.node, "Execution_Part")
    changes: list[tuple[int, int, list[str]]] = []
    records: list[ScratchRecord] = []
    if execution is None:
        return changes, records, set()
    scratch = _scratch(scope, lines, names)
    # The nests that assign each array: a procedure may use one scratch array in several blocks, each of
    # which assigns it before it reads it. And the arrays of each nest.
    reasons: dict[str, str] = {}
    nests: dict[int, tuple[Base, list[str]]] = {}
    assigning: dict[str, list[Base]] = {}
    for array in sorted(scratch):
        for statement in walk(execution):
            if kind_of(statement) != "Assignment_Stmt" or names_in(statement.items[0])[:1] != [array]:
                continue
            if not _is_loop(statement.parent):
                reasons[array] = "a statement outside the loops assigns it"
                continue
            nest = statement.parent
            while _is_loop(nest.parent) and len(_body(nest.parent)) == 1:
                nest = nest.parent
            nests.setdefault(id(nest), (nest, []))
            if array not in nests[id(nest)][1]:
                nests[id(nest)][1].append(array)
            assigning.setdefault(array, []).append(nest)
        if array not in assigning:
            reasons.setdefault(array, "nothing assigns it")

    def blocks(nest: Base) -> tuple[list[Base], list[Base]]:
        """The statements that one pass runs through with the nest, and those of them after it."""
        # A loop's own statement is none of them.
        block = [item for item in nest.parent.content if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt"}]
        return block, block[next(index for index, item in enumerate(block) if item is nest) + 1:]

    def owner(name: Base, array: str) -> Base | None:
        """The nest that assigns the element a use of the array names: the one it stands in, or after in its block."""
        above = (*_ancestors(name), name)
        for nest in assigning.get(array, ()):
            if any(part is nest for part in above) or any(part is item for item in blocks(nest)[1] for part in above):
                return nest
        return None

    plans: dict[int, tuple[Base, list[str], dict[int, tuple[Base, str]]]] = {}
    for nest, arrays in nests.values():
        try:
            block, later = blocks(nest)
            if any(kind_of(item) in _PARTS for item in later):
                raise _Kept("the nest that assigns it stands in a branch that others follow")
            producer = _Producer(nest, names, block)
            if sorted(producer.elements) != sorted(arrays):
                raise _Kept("the nest that assigns it assigns other arrays too")
            for item in (nest, *later):
                for part in walk(item):
                    if getattr(part, "item", None) is not None and kind_of(part) not in _ACTIONS:
                        raise _Kept(f"a {kind_of(part)} follows the nest that assigns it")
                    if kind_of(part) == "Part_Ref" and not names.array(str(part.items[0])):
                        raise _Kept(f"{str(part.items[0]).lower()} may be a function")
            # Every use of the arrays that is this nest's: the assignment, and reads of elements in what follows.
            rewritten: dict[int, tuple[Base, str]] = {}
            done: set[tuple[int, str]] = set()
            for name in walk(execution):
                if kind_of(name) != "Name" or str(name).lower() not in arrays:
                    continue
                array = str(name).lower()
                mine = owner(name, array)
                if mine is None:
                    raise _Kept(f"{array} is used where no nest of its block assigned it before")
                if mine is not nest:
                    continue
                if any(part is nest for part in _ancestors(name)):
                    if kind_of(name.parent) == "Part_Ref" and _statement(name).items[0] is name.parent:
                        continue
                    raise _Kept(f"the nest that assigns {array} reads it")
                top = next(item for item in later if any(part is item for part in (*_ancestors(name), name)))
                if kind_of(name.parent) != "Part_Ref" or name.parent.items[0] is not name:
                    raise _Kept(f"{array} is used beyond the elements that the block reads after assigning them")
                statement = _statement(name)
                if kind_of(statement) == "Assignment_Stmt" and any(
                        part is statement.items[0] for part in (*_ancestors(name), name)):
                    raise _Kept(f"{array} is assigned again")
                expression = _reads(producer, array, name.parent, top, block)
                if (id(statement), str(name.parent)) in done:
                    continue  # The same element, read a second time by the statement.
                done.add((id(statement), str(name.parent)))
                _node, text = rewritten.get(id(statement), (statement, str(statement)))
                found = re.compile(r"(?<![\w%])" + re.escape(str(name.parent)))
                if not found.search(text):
                    raise _Kept(f"a read of {array} is not found in its statement")
                rewritten[id(statement)] = (statement, found.sub(lambda _match, new=expression: "(" + new + ")", text))
            # Nothing else may depend on the nest: its scalars and variables get their values anew where they are read.
            for name in walk(execution):
                if kind_of(name) == "Name" and str(name).lower() in {*producer.scalars, *producer.variables} \
                        and not any(part is nest for part in _ancestors(name)) and not _has_value(name, execution):
                    raise _Kept(f"{str(name).lower()} keeps its value from the nest that assigns it")
            plans[id(nest)] = (nest, arrays, rewritten)
        except _Kept as kept:
            for array in arrays:
                reasons.setdefault(array, str(kept))
    # An array goes only if it goes from every block that uses it, and a nest only with all its arrays.
    while True:
        lost = [key for key, (_nest, arrays, _rewritten) in plans.items() if any(array in reasons for array in arrays)]
        if not lost:
            break
        for key in lost:
            for array in plans.pop(key)[1]:
                reasons.setdefault(array, "another array of the nest that assigns it stays")
    forwarded: set[str] = set()
    for nest, arrays, rewritten in plans.values():
        first, last = line_span(nest)
        changes.append((first, last, []))
        for statement, text in rewritten.values():
            start, end = line_span(statement)
            line = lines[start - 1]
            changes.append((start, end, wrapped(text, line[:len(line) - len(line.lstrip())])))
        forwarded.update(arrays)
    records += [{"procedure": scope.qualified, "array": array, "line": scratch[array], "forwarded": True}
                if array in forwarded else {"procedure": scope.qualified, "array": array, "reason": reasons[array]}
                for array in sorted(scratch)]
    return changes, records, forwarded


def _ancestors(node: Base) -> Iterator[Base]:
    while getattr(node, "parent", None) is not None:
        node = node.parent
        yield node


def _selected(text: str, patterns: Sequence[str]) -> Iterator[Procedure]:
    for scope in procedures_of(parse_fortran(text)):
        if any(fnmatchcase(scope.qualified, pattern) for pattern in patterns):
            yield scope


def _changed(lines: list[str], changes: Iterable[tuple[int, int, list[str]]]) -> list[str]:
    for first, last, new in sorted(changes, reverse=True):
        lines[first - 1:last] = new
    return lines


def forward_scratch_arrays(text: str, procedures: Iterable[str], sources: Sequence[str] = ()
                           ) -> tuple[str, list[ScratchRecord]]:
    """Read the private scratch arrays of the selected procedures of one source as what defines them.

    ``procedures`` are ``module::name`` values or globs, as in a selection;
    ``sources`` are the texts of the project's other sources, where names
    that reach a procedure through USE statements are declared. Returns the
    new text and a record for each array (see the module).
    """
    patterns = [pattern.lower() for pattern in procedures]
    if PRIVATE_MARKER.search(text) is None or not holds_selected(text, patterns):
        return text, []
    modules = Modules(text, sources)
    lines = text.splitlines(keepends=True)
    changes: list[tuple[int, int, list[str]]] = []
    records: list[ScratchRecord] = []
    for scope in _selected(text, patterns):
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
                    changes.append((number, number, [PRIVATE_MARKER.sub(
                        lambda _match, kept=kept: private_marker(kept), lines[number - 1])]))
    return "".join(_changed(lines, changes)), records


def _strips(top: Base, lines: Sequence[str]) -> tuple[list[tuple[Base, _Form, _Form, _Form]], list[Base], str] | None:
    """The loops over strips that start at a loop, the loops over their points, and what must hold of the steps."""
    line = lines[line_span(next(item for item in top.content if kind_of(item) == "Nonlabel_Do_Stmt"))[1] - 1]
    allowed = collapsed_loops(strip_inline_comment(line.rstrip("\n"))[1])
    strips: list[tuple[Base, _Form, _Form, _Form]] = []
    node = top
    while len(strips) < allowed:
        variable, lower, upper, step = _loop(node)
        inner = _body(node)
        if step is None or len(inner) != 1 or not _is_loop(inner[0]):
            break
        strips.append((node, _form(lower), _form(upper), _form(step)))
        node = inner[0]
    if not strips:
        return None
    points: list[Base] = []
    open_strips = {_loop(strip)[0]: (lower, upper, step) for strip, lower, upper, step in strips}
    while open_strips:
        if not _is_loop(node):
            return None
        variable, lower, upper, step = _loop(node)
        begin = _form(lower)
        if step is not None or len(begin.terms) != 1 or begin.constant or next(iter(begin.terms)) not in open_strips \
                or begin.terms[next(iter(begin.terms))] != 1:
            return None
        strip = next(iter(begin.terms))
        _first, last, width = open_strips.pop(strip)
        # The last point of the strip: min(strip + step - 1, the last point of all).
        end = begin.plus(width).plus(_Form(constant=1), -1)
        if not _equal(_form(upper), _choice("min", [end, last])):
            return None
        points.append(node)
        inner = _body(node)
        if open_strips and len(inner) != 1:
            return None
        node = inner[0] if inner else node
    conditions = [f"{step.text()} >= 1" for _strip, _lower, _upper, step in strips if step.terms or step.constant < 1]
    return strips, points, " .and. ".join(conditions)


def _equal(one: _Form, other: _Form) -> bool:
    return _never_above(one, other) and _never_above(other, one)


def _unread(top: Base, execution: Base, private: set[str], names: Names) -> list[Base]:
    """The statements of a nest that give a private scalar a value nothing reads."""
    read = {str(name).lower() for name in walk(execution) if kind_of(name) == "Name"
            and not (kind_of(_statement(name)) == "Assignment_Stmt" and _statement(name).items[0] is name)}
    return [item for item in walk(top) if kind_of(item) == "Assignment_Stmt" and kind_of(item.items[0]) == "Name"
            and str(item.items[0]).lower() in private - read and _own_scalar(names, str(item.items[0]).lower())
            and all(names.array(str(part.items[0])) for part in walk(item.items[2]) if kind_of(part) == "Part_Ref")]


def _join(scope: Procedure, lines: Sequence[str], names: Names
          ) -> tuple[list[tuple[int, int, list[str]]], list[StripRecord]]:
    execution = part_of(scope.node, "Execution_Part")
    changes: list[tuple[int, int, list[str]]] = []
    records: list[StripRecord] = []
    if execution is None:
        return changes, records
    # Joined nests that stand next to each other under one condition share its IF construct.
    opened: tuple[Base, str] | None = None
    for top in [node for node in walk(execution) if _is_loop(node)]:
        try:
            found = _strips(top, lines)
            if found is None:
                continue
            strips, points, condition = found
            variables = {_loop(strip)[0] for strip, _lower, _upper, _step in strips}
            fixed = set().union(*(lower.names() | upper.names() | step.names() for _strip, lower, upper, step in strips))
            if fixed & _assigned([top]):
                continue
            marked = line_span(next(item for item in top.content if kind_of(item) == "Nonlabel_Do_Stmt"))[1]
            unread = _unread(top, execution, private_names(lines[marked - 1]), names)
            gone = {id(name) for statement in unread for name in walk(statement)}
            # Nothing but the bounds of the loops over the points may name a strip.
            bounds = {id(name) for node in points for name in walk(next(
                item for item in node.content if kind_of(item) == "Nonlabel_Do_Stmt")) if kind_of(name) == "Name"}
            own = {id(name) for strip, _lower, _upper, _step in strips for name in walk(next(
                item for item in strip.content if kind_of(item) == "Nonlabel_Do_Stmt")) if kind_of(name) == "Name"}
            if any(kind_of(name) == "Name" and str(name).lower() in variables and id(name) not in bounds | own | gone
                   and (any(part is top for part in _ancestors(name)) or not _has_value(name, execution))
                   for name in walk(execution)):
                continue
        except _Kept:
            continue
        first, last = line_span(top)
        changes += [(*line_span(statement), []) for statement in unread]
        opening = line_span(next(item for item in top.content if kind_of(item) == "Nonlabel_Do_Stmt"))[1]
        indent = lines[first - 1][:len(lines[first - 1]) - len(lines[first - 1].lstrip())]
        private = private_names(lines[opening - 1]) - variables
        before = [item for item in top.parent.content[:next(
            index for index, item in enumerate(top.parent.content) if item is top)] if kind_of(item) != "Comment"]
        joins = opened is not None and condition and opened[1] == condition and before and before[-1] is opened[0]
        for place, (strip, _lower, _upper, _step) in enumerate(strips):
            start = line_span(next(item for item in strip.content if kind_of(item) == "Nonlabel_Do_Stmt"))
            end = line_span(next(item for item in reversed(strip.content) if kind_of(item) == "End_Do_Stmt"))
            guarded = condition and place == 0
            changes.append((start[0], start[1], [f"{indent}if ({condition}) then\n"] if guarded and not joins else []))
            changes.append((end[0], end[1], [f"{indent}end if\n"] if guarded else []))
        if joins:
            # The IF construct of the nest before goes on to the end of this one.
            closing = line_span(next(item for item in reversed(opened[0].content) if kind_of(item) == "End_Do_Stmt"))
            changes[:] = [change for change in changes if change[:2] != closing]
            changes.append((closing[0], closing[1], []))
        opened = (top, condition) if condition else None
        for place, node in enumerate(points):
            variable = _loop(node)[0]
            _strip, lower, upper, _step = next(item for item in strips if _form(_loop(node)[1]).terms.get(
                _loop(item[0])[0]) == 1)
            start = line_span(next(item for item in node.content if kind_of(item) == "Nonlabel_Do_Stmt"))
            marker = "  " + private_marker(private, len(points)) if place == 0 else ""
            changes.append((start[0], start[1], [f"{indent}do {variable} = {lower.text()}, {upper.text()}{marker}\n"]))
        records.append({"procedure": scope.qualified, "line": first, "loops": len(strips)})
    return changes, records


def join_strips(text: str, procedures: Iterable[str], sources: Sequence[str] = ()) -> tuple[str, list[StripRecord]]:
    """Make one loop of each loop over strips and the loop over a strip's points, in the selected procedures.

    A statement of such a nest that gives a private scalar a value which
    nothing reads goes with the strips. ``sources`` are the project's other
    sources, as for ``forward_scratch_arrays``. Returns the new text and a
    record for each nest that was joined (see the module).
    """
    patterns = [pattern.lower() for pattern in procedures]
    if PRIVATE_MARKER.search(text) is None or not holds_selected(text, patterns):
        return text, []
    modules = Modules(text, sources)
    lines = text.splitlines(keepends=True)
    changes: list[tuple[int, int, list[str]]] = []
    records: list[StripRecord] = []
    for scope in _selected(text, patterns):
        found, noted = _join(scope, lines, Names(scope, modules))
        changes += found
        records += noted
    return "".join(_changed(lines, changes)), records
