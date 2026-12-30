"""
Which values the statements that run after a **Nest** read before they set them.

``ControlFlow`` follows the ways that control can take through the statements
of a **Routine**: along loops, branches, EXIT, CYCLE, RETURN and STOP. Its
caller describes what each statement reads and sets.

    do i = 1, size(x)
      p = abs(x(i))
    end do
    if (k == 1) p = 3
    y(1) = p

With the Nest as ``nest``, the value that it leaves in ``p`` is still needed,
since ``k`` may be 2:

    flow = ControlFlow(list_children(execution_part))
    reads = flow.find_later_reads([nest], ["i", "p"], describe)
    assert reads == Reads(certain={"p"}, unknown=set())

For ``y(1) = p``, ``describe`` returns ``Effects(reads={"p"})``.

Any other statement, such as one that may go to a label, leads to an unknown
place: every value that comes there may be read.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_loop_condition,
    find_part,
    get_condition,
    get_conditional_statement,
    get_construct_name,
    get_left_construct_name,
    get_selector,
    get_specifier,
    kind_of,
    list_children,
)


class Effects(NamedTuple):
    """
    What a part of a statement does with the values asked about.

    It reads values before it sets any. Other values may be named too.
    """

    reads: Collection[str] = ()

    # Those it always gives a new value, which leaves nothing of the old one.
    # An assignment to an element does not set an array.
    sets: Collection[str] = ()

    # Those it may read or set, where the caller cannot tell.
    unsure: Collection[str] = ()


class Reads(NamedTuple):
    """The values that may be read before they are set."""

    # Those that a statement on a known path reads.
    certain: set[str]

    # Those for which the caller was unsure of a statement, or where control
    # goes on in a way that is not known.
    unknown: set[str]

    @property
    def possible(self) -> set[str]:
        return self.certain | self.unknown


# Describe a part of the source that runs as one:
# - a statement, such as an assignment, a CALL or a RETURN;
# - a WHERE or FORALL construct;
# - the ``Loop_Control`` of a counted DO or a DO CONCURRENT, which reads the
#   bounds once and sets the variable of a counted DO;
# - the expression that an IF, a DO WHILE or a SELECT CASE decides by;
# - an ASSOCIATE or SELECT TYPE statement;
# - the ``Specification_Part`` of a BLOCK construct.
#
# Within an ASSOCIATE or a BLOCK, a name can stand for another variable.
type Describe = Callable[[Base], Effects]


# What runs and goes on to the next statement, unless it names a label to go to.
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
    {"Comment", "Continue_Stmt", "Data_Stmt", "End_Do_Stmt", "Format_Stmt"}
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
        "Type_Guard_Stmt",
    }
)


@dataclass
class _Place:
    """A point that control passes."""

    # What runs there, None where nothing does.
    part: Base | None = None

    # Whether control goes on from there in a way that the flow does not know.
    unknown: bool = False

    # The places that control goes to once ``part`` has run.
    following: list[int] = field(default_factory=list)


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
    The ways that control can take through a sequence of statements.

    They are those of an ``Execution_Part``, or a part of them such as the body
    of a loop. The tree must not change while the flow is in use.

    Comments count for nothing, OpenMP directives among them: the preparation of
    a **Selected routine** removes those.
    """

    def __init__(self, statements: Sequence[Base]) -> None:
        # Kept with their ids, so that no other node takes one.
        self._statements = tuple(statements)
        self._places: list[_Place] = []

        # The places inside each statement and construct, by its ``id``.
        self._inside: dict[int, range] = {}

        # The constructs around the statement being added, from the outside in.
        self._enclosing: list[_Enclosing] = []

        # What adds a construct, by the kind of its first statement.
        self._openers = {
            "Associate_Stmt": self._add_block,
            "Block_Stmt": self._add_block,
            "Critical_Stmt": self._add_block,
            "If_Then_Stmt": self._add_if,
            "Label_Do_Stmt": self._add_loop,
            "Nonlabel_Do_Stmt": self._add_loop,
            "Select_Case_Stmt": self._add_select,
            "Select_Type_Stmt": self._add_select,
        }

        self._start = self._add_place()
        self._add_sequence(self._statements, self._start)

    def find_later_reads(
        self,
        selection: Collection[Base],
        values: Collection[str],
        describe: Describe,
    ) -> Reads:
        """
        Find the ``values`` that may be read after the end of ``selection``
        before they are set.

        The selection is a **Nest**, or several that run one after another. What
        it reads itself when it runs again is not reported: that is for the
        caller to check. Whoever needs the values once the **Routine** returns,
        such as its caller, is not reported either.

        All are unknown where the selection stands in a construct that the flow
        does not follow.
        """
        inside: set[int] = set()
        for node in selection:
            places = self._inside.get(id(node))
            if places is None:
                return Reads(set(), set(values))
            inside.update(places)

        if any(self._places[place].unknown for place in inside):
            return Reads(set(), set(values))

        starts = {
            following
            for place in inside
            for following in self._places[place].following
        }
        return self._follow(starts - inside, values, describe, inside)

    def find_first_reads(
        self, values: Collection[str], describe: Describe
    ) -> Reads:
        """
        Find the ``values`` that may be read before they are set, from the first
        statement on.

        For the body of a loop, an iteration may read these from the one before
        it.
        """
        return self._follow({self._start}, values, describe, frozenset())

    def _follow(
        self,
        starts: Iterable[int],
        values: Collection[str],
        describe: Describe,
        excluded: Collection[int],
    ) -> Reads:
        """
        Find what is read from ``starts`` on, without entering the places in
        ``excluded``.
        """
        certain: set[str] = set()
        unknown: set[str] = set()

        # The values that have come to each place without being set, and those
        # that have yet to be followed from one.
        reached: defaultdict[int, set[str]] = defaultdict(set)
        waiting = [(place, set(values)) for place in starts]
        while waiting:
            number, arriving = waiting.pop()
            held = arriving - reached[number] - certain
            if not held:
                continue

            reached[number] |= held
            place = self._places[number]
            if place.unknown:
                unknown |= held
                continue

            if place.part is not None:
                effects = describe(place.part)
                certain |= held.intersection(effects.reads)
                held.difference_update(effects.reads)
                unknown |= held.intersection(effects.unsure)
                held.difference_update(effects.unsure, effects.sets)
            waiting += [
                (following, held)
                for following in place.following
                if following not in excluded
            ]
        return Reads(certain, unknown - certain)

    def _add_place(
        self,
        before: int | None = None,
        part: Base | None = None,
        *,
        unknown: bool = False,
    ) -> int:
        """
        Add a place that control reaches from ``before``.

        Without ``before``, nothing leads there yet.
        """
        place = len(self._places)
        self._places.append(_Place(part, unknown))
        if before is not None:
            self._connect(before, place)
        return place

    def _connect(self, place: int, following: int) -> None:
        self._places[place].following.append(following)

    # The methods below add statements that control comes to from ``place``, and
    # return the place that it leaves them from.

    def _add_sequence(self, nodes: Sequence[Base], place: int) -> int:
        """Add statements and constructs that stand one after another."""
        for index, node in enumerate(nodes):
            add_opened = self._openers.get(kind_of(node))
            if add_opened is not None:
                # The rest stands in the construct that this statement opens.
                # That also holds for ``do 10 j = 1, m`` inside ``do 10 i = 1,
                # n``: fparser reads loops that share an end as one construct.
                return add_opened(node, nodes[index + 1 :], place)

            first = len(self._places)
            place = self._add_node(node, place)
            self._inside[id(node)] = range(first, len(self._places))
        return place

    def _add_node(self, node: Base, place: int) -> int:
        """Add one statement or construct."""
        kind = kind_of(node)
        if kind in _INERT:
            return place
        if kind in _CONSTRUCTS:
            return self._add_sequence(list_children(node), place)
        if kind == "If_Stmt":
            place = self._add_place(place, get_condition(node))
            end = self._add_place(place)
            action = get_conditional_statement(node)
            self._connect(self._add_node(action, place), end)
            return end
        if kind in _PLAIN and not _names_label_to_go_to(node):
            return self._add_place(place, node)

        target = None
        if kind in _LAST:
            self._add_place(place, node)
        elif (
            kind in {"Cycle_Stmt", "Exit_Stmt"}
            and (target := self._find_target(node)) is not None
        ):
            self._connect(place, target)
        else:
            self._add_place(place, unknown=True)
        return self._add_place()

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
        condition = (
            find_loop_condition(control) if control is not None else None
        )
        if control is not None and condition is None:
            # A counted loop reads its bounds once, before the first trip.
            place = self._add_place(place, control)

        # A DO WHILE reads its condition before each trip.
        # A DO without control has no other end than EXIT.
        trip = self._add_place(place, condition)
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
                self._connect(place, end)
            elif kind == "Else_Stmt":
                self._connect(self._add_sequence(body, place), end)
                place = self._add_place()
            else:
                # The next condition is read where this one does not hold.
                place = self._add_place(place, get_condition(opening))
                self._connect(self._add_sequence(body, place), end)
        self._enclosing.pop()
        return end

    def _add_select(
        self, header: Base, rest: Sequence[Base], place: int
    ) -> int:
        """Add the branches of a SELECT construct, of which one runs at most."""
        end = self._add_place()
        self._enclosing.append(_Enclosing(_read_name(header), end))

        chosen = kind_of(header) == "Select_Case_Stmt"
        place = self._add_place(
            place, get_selector(header) if chosen else header
        )

        first, *branches, _ = _divide(header, rest)
        place = self._add_sequence(first.body, place)
        for _, body in branches:
            self._connect(self._add_sequence(body, place), end)
        if not any(_is_default(opening) for opening, _ in branches):
            self._connect(place, end)
        self._enclosing.pop()
        return end

    def _add_block(self, header: Base, rest: Sequence[Base], place: int) -> int:
        """Add the statements of an ASSOCIATE, BLOCK or CRITICAL construct."""
        end = self._add_place()
        self._enclosing.append(_Enclosing(_read_name(header), end))

        body = rest
        if kind_of(header) == "Associate_Stmt":
            place = self._add_place(place, header)
        elif kind_of(rest[0]) == "Specification_Part":
            declarations, *body = rest

            # fparser counts lines before the first statement as declarations,
            # though an INCLUDE line may bring statements.
            place = self._add_place(
                place,
                declarations,
                unknown=any(
                    kind_of(item) == "Include_Stmt"
                    for item in walk(declarations)
                ),
            )

        *body, _ = body
        self._connect(self._add_sequence(body, place), end)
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
    """Tell CASE DEFAULT or CLASS DEFAULT from other branches."""
    _, choice, *_ = str(opening).upper().split()
    return choice == "DEFAULT"


def _names_label_to_go_to(statement: Base) -> bool:
    """
    Tell whether a statement may go to a label in place of the next statement.

    It does for ``read (5, 10, end=20) n``, but not for its format 10, and for
    ``call find(n, *20)``.
    """
    for item in walk(statement):
        if kind_of(item) == "Alt_Return_Spec":
            return True
        if (
            kind_of(item).endswith("_Spec")
            and find_part(item, "Label") is not None
            and get_specifier(item).keyword not in {None, "FMT"}
        ):
            return True
    return False
