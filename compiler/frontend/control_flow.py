"""
Which values the statements that run after a **Nest** read before they set them.

``ControlFlow`` follows every way that control can take through the statements
of a **Routine**. Its caller describes what each statement reads and sets, and
so decides what a value is: a name, or the variable that a name stands for.

    do i = 1, size(x)
      p = abs(x(i))
    end do
    if (k == 1) p = 3
    y(1) = p

With the Nest as ``nest``, the value that it leaves in ``p`` is still needed,
since ``k`` may be 2:

    flow = ControlFlow(list_children(execution_part))
    reads = flow.find_later_reads([nest], ["i", "p"], describe)
    assert reads.keys() == {"p"}
    assert str(reads["p"].statement) == "y(1) = p"
    assert reads["p"].certain

For ``y(1) = p``, ``describe`` returns ``Effects(reads={"p"})``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    get_condition,
    get_conditional_statement,
    get_construct_name,
    get_label,
    get_left_construct_name,
    get_specifier,
    kind_of,
    list_actual_arguments,
    list_children,
    walk_parent_pairs,
)


class Effects[Value: Hashable](NamedTuple):
    """
    What a part of a statement does with the values asked about.

    It reads values before it sets any. Other values may be named too.
    """

    reads: Collection[Value] = ()

    # Those it always gives a new value, which leaves nothing of the old one.
    # An assignment to an element does not set an array.
    sets: Collection[Value] = ()

    # Those it may read or set, where the caller cannot tell.
    unsure: Collection[Value] = ()


class FirstRead(NamedTuple):
    """
    The first statement that may read a value before it is set.

    Statements below the selection come first, in the order of the source.
    """

    statement: Base

    # Whether a path is known on which the statement reads the value.
    # Otherwise the caller was unsure of the statement, or the flow does not
    # know where it leads.
    certain: bool


# Describe a part of the source that runs as one:
# - a statement without its label, such as an assignment, a CALL or a RETURN;
# - a WHERE or FORALL construct;
# - the ``Loop_Control`` of a counted DO or a DO CONCURRENT, which reads the
#   bounds once and sets the variable of a counted DO;
# - the expression that an IF, a DO WHILE, a SELECT CASE, an arithmetic IF or a
#   computed GO TO decides by;
# - an ASSOCIATE, SELECT TYPE or SELECT RANK statement;
# - the ``Specification_Part`` of a BLOCK construct.
#
# Within an ASSOCIATE or a BLOCK, a name can stand for another variable.
type Describe[Value: Hashable] = Callable[[Base], Effects[Value]]


# What runs and goes on to the next statement, or to a label that it names (see
# ``_list_escape_labels``).
_PLAIN = frozenset(
    {
        "Allocate_Stmt",
        "Assignment_Stmt",
        "Backspace_Stmt",
        "Call_Stmt",
        "Close_Stmt",
        "Deallocate_Stmt",
        "Endfile_Stmt",
        "Flush_Stmt",
        "Forall_Construct",
        "Forall_Stmt",
        "Inquire_Stmt",
        "Nullify_Stmt",
        "Open_Stmt",
        "Pointer_Assignment_Stmt",
        "Print_Stmt",
        "Read_Stmt",
        "Rewind_Stmt",
        "Wait_Stmt",
        "Where_Construct",
        "Where_Stmt",
        "Write_Stmt",
    }
)

# What only leads to the next statement.
_INERT = frozenset(
    {
        "Comment",
        "Continue_Stmt",
        "Data_Stmt",
        "End_Do_Stmt",
        "Entry_Stmt",
        "Format_Stmt",
    }
)

# What no other statement follows.
_LAST = frozenset({"Error_Stop_Stmt", "Return_Stmt", "Stop_Stmt"})

# The constructs whose statements the flow follows one by one.
#
# A Specification_Part here is not the first of its BLOCK.
# fparser puts comments, FORMAT and INCLUDE lines between the statements into
# one, most of them within an Implicit_Part.
_CONSTRUCTS = frozenset(
    {
        "Action_Term_Do_Construct",
        "Associate_Construct",
        "Block_Construct",
        "Block_Label_Do_Construct",
        "Block_Nonlabel_Do_Construct",
        "Case_Construct",
        "Critical_Construct",
        "If_Construct",
        "Implicit_Part",
        "Select_Rank_Construct",
        "Select_Type_Construct",
        "Specification_Part",
    }
)

# The statements that divide an IF or a SELECT construct after its first one.
_DIVIDING = frozenset(
    {
        "Case_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "End_Select_Stmt",
        "End_Select_Type_Stmt",
        "Select_Rank_Case_Stmt",
        "Type_Guard_Stmt",
    }
)

# The specifiers of input and output statements that name a label to go to.
_ESCAPES = frozenset({"END", "EOR", "ERR"})


@dataclass
class _Place:
    """A point that control passes."""

    # What runs there, None where nothing does.
    part: Base | None = None

    # The statement that a message about the place names, where it has one.
    statement: Base | None = None

    # The places that control goes to once ``part`` has run.
    following: list[int] = field(default_factory=list)

    # Those it goes to where ``part`` does not complete, as at the end of the
    # file that a READ statement with ``end=`` reads.
    escapes: list[int] = field(default_factory=list)

    # Whether control may also go on in a way that the flow does not know.
    unknown: bool = False


class _Jump(NamedTuple):
    """A way to a label, which may stand further down in the source."""

    # The place that control comes from.
    place: int

    label: int

    # Whether the statement does not complete where it goes there.
    escapes: bool = False


class _Enclosing(NamedTuple):
    """A construct around a statement, which EXIT may leave."""

    name: str | None
    end: int

    # Where the next trip of a loop starts, None for any other construct.
    trip: int | None = None


class _Branch(NamedTuple):
    """The statement that opens a branch, or ends a construct, and the rest."""

    opening: Base
    body: list[Base]


class ControlFlow:
    """
    Every way that control can take through a sequence of statements.

    They are those of an ``Execution_Part``, or a part of them such as the body
    of a loop. The tree must not change while the flow is in use.

    Comments count for nothing. That includes OpenMP directives and the lines
    that only OpenMP compiles, such as ``!$ y = p``.
    """

    def __init__(self, statements: Sequence[Base]) -> None:
        # Kept with their ids, so that no other node takes one.
        self._statements = tuple(statements)

        # In the order of the source, but for the ends of constructs.
        self._places: list[_Place] = []

        # The places inside each statement and construct, by its ``id``.
        self._inside: dict[int, range] = {}

        # The constructs around the statement being added, from the outside in.
        self._enclosing: list[_Enclosing] = []

        # The place of each label, and the ways to labels.
        self._labels: dict[int, int] = {}
        self._jumps: list[_Jump] = []

        # What adds a construct, by the kind of its first statement.
        self._openers = {
            "Associate_Stmt": self._add_block,
            "Block_Stmt": self._add_block,
            "Critical_Stmt": self._add_block,
            "If_Then_Stmt": self._add_if,
            "Label_Do_Stmt": self._add_loop,
            "Nonlabel_Do_Stmt": self._add_loop,
            "Select_Case_Stmt": self._add_select,
            "Select_Rank_Stmt": self._add_select,
            "Select_Type_Stmt": self._add_select,
        }

        self._start = self._add_place()
        self._add_sequence(self._statements, self._start)
        self._connect_jumps()

    def find_later_reads[Value: Hashable](
        self,
        selection: Collection[Base],
        values: Collection[Value],
        describe: Describe[Value],
    ) -> dict[Value, FirstRead]:
        """
        Find the ``values`` that may be read after the end of ``selection``
        before they are set.

        A value that is not in the result is not read so. The selection is a
        **Nest**, or several that run one after another. What it reads itself
        when it runs again is not reported: that is for the caller to check.

        Whoever needs the values once the **Routine** returns, such as its
        caller, is not reported either.
        """
        if not selection:
            raise ValueError("later reads of an empty selection")

        inside: set[int] = set()
        for node in selection:
            places = self._inside.get(id(node))
            if places is None:
                raise ValueError(f"a {kind_of(node)} that is not in the flow")
            inside.update(places)

        for place in sorted(inside):
            if self._places[place].unknown:
                read = FirstRead(self._get_statement(place), certain=False)
                return dict.fromkeys(values, read)

        starts = {
            following
            for place in inside
            for following in (
                *self._places[place].following,
                *self._places[place].escapes,
            )
        }
        return self._follow(starts, values, describe, excluded=inside)

    def find_first_reads[Value: Hashable](
        self, values: Collection[Value], describe: Describe[Value]
    ) -> dict[Value, FirstRead]:
        """
        Find the ``values`` that may be read before they are set, from the first
        statement on.

        For the body of a loop, an iteration may read these from the one before
        it. A CYCLE of that loop leaves the body, so all are unknown there.
        """
        return self._follow({self._start}, values, describe)

    def _follow[Value: Hashable](
        self,
        starts: Iterable[int],
        values: Collection[Value],
        describe: Describe[Value],
        excluded: Collection[int] = (),
    ) -> dict[Value, FirstRead]:
        """
        Find the first read of each value from ``starts`` on, without entering
        the places in ``excluded``.
        """
        found: dict[Value, FirstRead] = {}

        # The values that have come to each place without being set, and those
        # of them that have yet to be followed from there.
        reached: defaultdict[int, set[Value]] = defaultdict(set)
        waiting: dict[int, set[Value]] = {}

        # The waiting places, in the order of the source.
        # What stands above ``excluded`` comes last, since only a loop or a jump
        # leads there.
        after = max(excluded, default=-1)
        queue: list[tuple[bool, int]] = []

        def send(place: int, held: set[Value]) -> None:
            arriving = held - reached[place]
            if not arriving or place in excluded:
                return

            reached[place] |= arriving
            if place not in waiting:
                waiting[place] = set()
                heappush(queue, (place < after, place))
            waiting[place] |= arriving

        def report(held: Iterable[Value], place: int, certain: bool) -> None:
            for value in held:
                if value not in found or certain > found[value].certain:
                    statement = self._get_statement(place)
                    found[value] = FirstRead(statement, certain)

        for place in starts:
            send(place, set(values))

        while queue:
            _, number = heappop(queue)
            place = self._places[number]
            held = {
                value
                for value in waiting.pop(number)
                if value not in found or not found[value].certain
            }
            if not held:
                continue

            effects = (
                describe(place.part)
                if place.part is not None
                else Effects[Value]()
            )
            report(held.intersection(effects.reads), number, True)
            held.difference_update(effects.reads)
            report(held.intersection(effects.unsure), number, False)
            held.difference_update(effects.unsure)
            if place.unknown:
                report(held, number, False)

            for following in place.escapes:
                send(following, held)
            for following in place.following:
                send(following, held.difference(effects.sets))
        return found

    def _get_statement(self, place: int) -> Base:
        """Read the statement of a place that has one."""
        statement = self._places[place].statement
        assert statement is not None
        return statement

    def _add_place(
        self,
        before: int | None = None,
        part: Base | None = None,
        statement: Base | None = None,
    ) -> int:
        """
        Add a place that control reaches from ``before``.

        Without ``before``, nothing leads there yet.
        """
        place = len(self._places)
        self._places.append(_Place(part, statement))
        if before is not None:
            self._connect(before, place)
        return place

    def _connect(self, place: int, following: int) -> None:
        self._places[place].following.append(following)

    def _add_label(self, statement: Base, place: int) -> int:
        """Add a place that jumps to the label of a statement lead to."""
        label = get_label(statement)
        if label is None:
            return place

        self._labels[label] = labelled = self._add_place(place)
        return labelled

    def _connect_jumps(self) -> None:
        """Lead each jump to its label."""
        for number, label, escapes in self._jumps:
            place = self._places[number]
            target = self._labels.get(label)
            if target is not None:
                (place.escapes if escapes else place.following).append(target)
            elif not _is_end_label(self._get_statement(number), label):
                place.unknown = True

    # The methods below add statements that control comes to from ``place``, and
    # return the place that it leaves them from.

    def _add_sequence(self, nodes: Sequence[Base], place: int) -> int:
        """Add statements and constructs that stand one after another."""
        for index, node in enumerate(nodes):
            first = len(self._places)
            place = self._add_label(node, place)
            add_opened = self._openers.get(kind_of(node))
            if add_opened is not None:
                # The rest stands in the construct that this statement opens.
                # That also holds for ``do 10 j = 1, m`` inside ``do 10 i = 1,
                # n``: fparser reads loops that share an end as one construct.
                return add_opened(node, nodes[index + 1 :], place)

            place = self._add_node(node, node, place)
            self._inside[id(node)] = range(first, len(self._places))
        return place

    def _add_node(self, node: Base, statement: Base, place: int) -> int:
        """
        Add one statement or construct.

        ``statement`` is the logical IF around ``node``, or else ``node``.
        """
        kind = kind_of(node)
        if kind in _INERT:
            return place
        if kind in _CONSTRUCTS:
            return self._add_sequence(list_children(node), place)
        if kind == "If_Stmt":
            place = self._add_place(place, get_condition(node), statement)
            end = self._add_place(place)
            action = get_conditional_statement(node)
            self._connect(self._add_node(action, statement, place), end)
            return end
        if kind == "Goto_Stmt":
            place = self._add_place(place, None, statement)
            self._add_jumps(place, node.items)
            return self._add_place()
        if kind == "Arithmetic_If_Stmt":
            decision, *labels = node.items
            place = self._add_place(place, decision, statement)
            self._add_jumps(place, labels)
            return self._add_place()
        if kind == "Computed_Goto_Stmt":
            # The next statement runs where the number chooses no label.
            labels, decision = node.items
            place = self._add_place(place, decision, statement)
            self._add_jumps(place, list_children(labels))
            return place
        if kind in {"Cycle_Stmt", "Exit_Stmt"}:
            place = self._add_place(place, None, statement)
            target = self._find_target(node)
            if target is not None:
                self._connect(place, target)
            else:
                self._places[place].unknown = True
            return self._add_place()

        part = node if kind in _PLAIN or kind in _LAST else None
        place = self._add_place(place, part, statement)
        if kind in _PLAIN:
            self._add_jumps(place, _list_escape_labels(node), escapes=True)
            return place

        if kind not in _LAST:
            self._places[place].unknown = True
        return self._add_place()

    def _add_jumps(
        self, place: int, labels: Iterable[Base], escapes: bool = False
    ) -> None:
        """Add the ways from a place to labels."""
        self._jumps += [
            _Jump(place, int(str(label)), escapes) for label in labels
        ]

    def _find_target(self, statement: Base) -> int | None:
        """
        Find the place that an EXIT or a CYCLE leads to, None where the
        construct is not in the flow.
        """
        name = get_left_construct_name(statement)
        for construct in reversed(self._enclosing):
            if (
                construct.trip is not None
                if name is None
                else construct.name == name
            ):
                return (
                    construct.end
                    if kind_of(statement) == "Exit_Stmt"
                    else construct.trip
                )
        return None

    def _add_loop(self, header: Base, body: Sequence[Base], place: int) -> int:
        """Add a DO statement and what it repeats."""
        control = find_part(header, "Loop_Control")
        condition = control.items[0] if control is not None else None
        if control is not None and condition is None:
            # A counted loop reads its bounds once, before the first trip.
            place = self._add_place(place, control, header)

        # A DO WHILE reads its condition before each trip.
        # A DO without control has no other end than EXIT.
        trip = self._add_place(place, condition, header)
        end = self._add_place(trip if control is not None else None)

        self._enclosing.append(_Enclosing(_read_name(header), end, trip))
        self._connect(self._add_sequence(body, trip), trip)
        self._enclosing.pop()
        return end

    def _add_if(self, header: Base, rest: Sequence[Base], place: int) -> int:
        """Add the branches of an IF construct."""
        end = self._add_place()
        self._enclosing.append(_Enclosing(_read_name(header), end))
        for opening, body in _divide(header, rest):
            kind = kind_of(opening)
            if kind == "End_If_Stmt":
                self._connect(self._add_label(opening, place), end)
            elif kind == "Else_Stmt":
                self._connect(self._add_sequence(body, place), end)
                place = self._add_place()
            else:
                # The next condition is read where this one does not hold.
                place = self._add_place(place, get_condition(opening), opening)
                self._connect(self._add_sequence(body, place), end)
        self._enclosing.pop()
        return end

    def _add_select(
        self, header: Base, rest: Sequence[Base], place: int
    ) -> int:
        """Add the branches of a SELECT construct, of which one runs at most."""
        end = self._add_place()
        self._enclosing.append(_Enclosing(_read_name(header), end))

        part = header
        if kind_of(header) == "Select_Case_Stmt":
            (part,) = header.items
        place = self._add_place(place, part, header)

        first, *branches, ending = _divide(header, rest)
        place = self._add_sequence(first.body, place)
        for _, body in branches:
            self._connect(self._add_sequence(body, place), end)
        if any(_is_default(opening) for opening, _ in branches):
            place = self._add_place()
        self._connect(self._add_label(ending.opening, place), end)
        self._enclosing.pop()
        return end

    def _add_block(self, header: Base, rest: Sequence[Base], place: int) -> int:
        """Add the statements of an ASSOCIATE, BLOCK or CRITICAL construct."""
        end = self._add_place()
        self._enclosing.append(_Enclosing(_read_name(header), end))

        *body, ending = rest
        if kind_of(header) == "Associate_Stmt":
            place = self._add_place(place, header, header)
        elif body and kind_of(body[0]) == "Specification_Part":
            declarations, *body = body
            place = self._add_place(place, declarations, header)

            # fparser counts lines before the first statement as declarations,
            # though an INCLUDE line may bring statements.
            self._places[place].unknown = any(
                kind_of(item) == "Include_Stmt"
                or kind_of(item).startswith("Cpp_")
                for item in walk(declarations)
            )

        place = self._add_sequence(body, place)
        self._connect(self._add_label(ending, place), end)
        self._enclosing.pop()
        return end


def _read_name(header: Base) -> str | None:
    """Read the lower-case name of the construct that a statement opens."""
    name = get_construct_name(header)
    return name.lower() if name is not None else None


def _divide(header: Base, rest: Sequence[Base]) -> list[_Branch]:
    """
    Divide a construct at the statements that open its branches and end it.

    ``rest`` is what stands after its first statement, ``header``.
    """
    branches = [_Branch(header, [])]
    for node in rest:
        if kind_of(node) in _DIVIDING:
            branches.append(_Branch(node, []))
        else:
            branches[-1].body.append(node)
    return branches


def _is_default(opening: Base) -> bool:
    """Tell CASE DEFAULT, CLASS DEFAULT or RANK DEFAULT from other branches."""
    _, choice, *_ = str(opening).upper().split()
    return choice == "DEFAULT"


def _list_escape_labels(statement: Base) -> list[Base]:
    """
    List the labels that a statement may go to in place of the next one.

    20 for ``read (5, 10, end=20) n``, whose format is 10, and both labels for
    ``call find(n, *10, *20)``.
    """
    if kind_of(statement) == "Call_Stmt":
        return [
            label
            for argument in list_actual_arguments(statement)
            if kind_of(argument) == "Alt_Return_Spec"
            for label in list_children(argument)
        ]
    return [
        value
        for part in list_children(statement)
        if kind_of(part).endswith("_Spec_List")
        for keyword, value in map(get_specifier, list_children(part))
        if keyword in _ESCAPES
    ]


def _is_end_label(statement: Base, label: int) -> bool:
    """
    Tell whether ``label`` stands at the end of the **Routine** that holds
    ``statement``, as in ``99 end subroutine``.
    """
    return any(
        kind_of(child) == "Execution_Part"
        and get_label(list_children(parent)[-1]) == label
        for child, parent in walk_parent_pairs(statement)
    )
