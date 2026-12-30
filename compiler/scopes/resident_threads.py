"""
The **Routines** that the threads of OpenMP constructs may run.

The arrays that live from call to call, the **Entries** and the residency
domain serve one thread. What the constructs of the prepared sources may call
therefore stays as it is written (see ``find_threaded_routines``).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.openmp import (
    NAME,
    join_directive,
    read_construct_name,
    read_openmp_line,
    read_parts,
    takes_loop,
)
from compiler.frontend.syntax import (
    find_part,
    find_statement_of,
    get_actual_value,
    get_first_line,
    get_parent,
    is_declared_pure,
    kind_of,
    list_reference_parts,
)
from compiler.resident.associations import Scopes
from compiler.resident.callees import (
    TRANSFERRING,
    Callees,
    DummyRoutine,
    resolve_name_at,
)
from compiler.resident.editing import OPENMP_ONLY_LINE
from compiler.resident.routines import list_routines, read_line_span
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_calls import list_given_routines
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_overloads import Overloads

# A construct with one of these words in its name hands its statements to a
# team, or to whichever of its threads runs a task.
_THREADING = frozenset({"parallel", "teams", "task", "taskloop"})

# The statements that open a DO loop.
_OPENING_LOOPS = frozenset({"Nonlabel_Do_Stmt", "Label_Do_Stmt"})

# A METADIRECTIVE names directives of which the compiler takes one.
_METADIRECTIVE = re.compile(r"(?i)\s*(?:begin\s+)?metadirective\b")

# How fixed form also writes the start of a directive.
_FIXED_SENTINEL = re.compile(r"(?i)^[c*](?=\$omp)")

# The clauses that combine the results of threads.
_REDUCING = frozenset({"reduction", "in_reduction", "task_reduction"})


class ThreadedRoutines(NamedTuple):
    """What the threads of the constructs of some sources may run."""

    # By routine that threads may run: the routines whose constructs may
    # reach it.
    # PURE ones are left out, since they share nothing from call to call.
    holders: dict[str, list[str]]

    # Whether threads make an **Opaque call**, which may run any routine.
    opaque: bool

    # By routine that a selection can name: the directives that open its
    # constructs, which selecting it removes.
    removable: dict[str, list[str]]


class _Directive(NamedTuple):
    """An OpenMP directive, with its lines counted from one."""

    first: int
    last: int
    text: str

    # The words that name its construct (see ``openmp.read_construct_name``).
    # Of a METADIRECTIVE, those that make threads.
    name: str

    # Whether all its lines were found, and it opens the construct it names.
    known: bool

    def makes_threads(self) -> bool:
        """Tell whether it opens a construct whose statements threads run."""
        words = self.name.split()
        return words[:1] != ["end"] and not _THREADING.isdisjoint(words)


def _list_directives(lines: Sequence[str]) -> Iterator[_Directive]:
    """
    List the OpenMP directives of a source.

    ``openmp.list_directives`` raises for one that it cannot read. Here such a
    directive still says which construct it opens.
    """
    remaining = iter(
        enumerate(_FIXED_SENTINEL.sub("!", line) for line in lines)
    )
    for index, line in remaining:
        opening = read_openmp_line(line)
        if opening is None:
            continue

        whole = join_directive(index, opening, remaining)
        text = opening if whole is None else whole.text
        chooses = _METADIRECTIVE.match(text) is not None
        yield _Directive(
            index + 1,
            (index if whole is None else whole.lines[-1]) + 1,
            text,
            " ".join(
                sorted(word for word in _THREADING if word in text.lower())
            )
            if chooses
            else read_construct_name(text),
            known=whole is not None and not chooses,
        )


def holds_threads(text: str) -> bool:
    """Tell whether a source has a construct whose statements threads run."""
    return any(
        directive.makes_threads()
        for directive in _list_directives(text.splitlines())
    )


class _Span(NamedTuple):
    """Lines of a source, from the first to the last."""

    first: int
    last: int

    def holds(self, line: int) -> bool:
        return self.first <= line <= self.last


class _Source(NamedTuple):
    """What a routine stands in: its source, and its own lines there."""

    lines: list[str]
    directives: list[_Directive]
    node: Base
    span: _Span


@dataclass
class _Calls:
    """What some statements of a routine may call."""

    # The routines of the sources that they call or hand to a call.
    targets: set[str] = field(default_factory=set[str])

    # The **Dummy arguments** that they call or hand on.
    dummies: set[DummyRoutine] = field(default_factory=set[DummyRoutine])

    # Whether they may call something else.
    opaque: bool = False


def _find_construct(
    directives: Sequence[_Directive], opening: _Directive, routine: Base
) -> _Span | None:
    """
    Find the lines of the construct that a directive of ``routine`` opens.

    ``directives`` are those of the source. The lines go up to the end
    directive, or to the end of the DO loop that a loop directive takes.
    Returns None where that is not found.
    """
    if not opening.known:
        return None

    if takes_loop(opening.name):
        following = min(
            (
                node
                for node in walk(routine)
                if kind_of(node).endswith("_Stmt")
                and (get_first_line(node) or 0) > opening.last
            ),
            key=lambda node: get_first_line(node) or 0,
            default=None,
        )
        if following is None or kind_of(following) not in _OPENING_LOOPS:
            return None
        _, last = read_line_span(get_parent(following))
        return _Span(opening.first, last)

    # A construct of the same name may nest in it.
    depth = 0
    for directive in directives:
        if directive.first < opening.first:
            continue
        if directive.name == opening.name:
            depth += 1
        elif directive.name == "end " + opening.name:
            depth -= 1
        if depth == 0:
            return _Span(opening.first, directive.first)
    return None


def _includes_lines(part: Base | None, spans: Collection[_Span]) -> bool:
    """
    Tell whether an INCLUDE line of a part of a routine stands in these lines.

    The file it names is not read.
    """
    return any(
        kind_of(node) == "Include_Stmt"
        and (line := get_first_line(node)) is not None
        and any(span.holds(line) for span in spans)
        for node in walk(part)
    )


def _pick_named(handed: Callees, name: Base) -> Callees:
    """
    Pick the routine that a generic name hands on: its specific routine of the
    same name, or any where a USE statement gives the generic name another.
    """
    same = tuple(
        target
        for target in handed.routines
        if target.routine.rpartition("::")[2] == str(name).lower()
    )
    return handed._replace(routines=same or handed.routines)


class _ThreadedCalls:
    """The calls that the threads of the constructs of the sources make."""

    def __init__(self, facts: ExportFacts) -> None:
        self.facts = facts
        self.model = facts.get_call_model()
        self.overloads = Overloads(facts)

        # Where each routine stands.
        self.sources: dict[str, _Source] = {}

        # The lines of the constructs, by the routine that holds them, and the
        # directives that open them as the source writes them.
        self.constructs: dict[str, list[_Span]] = {}
        self.openings: dict[str, list[str]] = {}

        # Whether a construct stands in none of the routines, such as in a
        # main program without a PROGRAM statement.
        self.has_other_construct = False

        # What the statements of each routine call.
        self._called: dict[str, _Calls] = {}

        analysis = facts.analysis
        for text, tree in zip(analysis.texts, analysis.trees, strict=True):
            self._read_constructs(text, tree)

    def _read_constructs(self, text: str, tree: Base) -> None:
        """Find the routines of a source and the constructs they hold."""
        lines = text.splitlines()
        directives = list(_list_directives(lines))
        sources = {
            routine.qualified: _Source(
                lines,
                directives,
                routine.node,
                _Span(*read_line_span(routine.node)),
            )
            for routine in list_routines(tree, self.model.units)
        }
        self.sources |= sources

        for directive in directives:
            if not directive.makes_threads():
                continue

            # An internal routine stands inside the lines of its host.
            holder = max(
                (
                    name
                    for name, source in sources.items()
                    if source.span.holds(directive.first)
                ),
                key=lambda name: sources[name].span.first,
                default=None,
            )
            if holder is None:
                self.has_other_construct = True
                continue

            self.openings.setdefault(holder, []).append(
                "\n".join(lines[directive.first - 1 : directive.last]).strip()
            )

            # Without its end, any statement may stand in the construct.
            self.constructs.setdefault(holder, []).append(
                _find_construct(directives, directive, sources[holder].node)
                or sources[holder].span
            )

    def follow(self, holder: str) -> tuple[Collection[str], bool]:
        """
        Follow the calls in the constructs of a routine.

        Returns the routines that their threads may run, and whether those
        threads may run others, too.
        A call of a **Dummy argument** in a routine that threads call runs what
        they handed it, which counts at that call. In statements of a call
        that threads did not make, any caller may have handed the routine.
        """
        spans = self.constructs[holder]
        inside = self._read_calls(holder, spans)
        inside.opaque |= _includes_lines(self.sources[holder].node, spans)
        supplied: dict[DummyRoutine, list[str]] = {}
        unknown = inside.dummies
        while True:
            for dummy in unknown:
                supplied[dummy] = [
                    name
                    for name in list_given_routines(self.facts, *dummy)
                    if name in self.sources
                ]
            entered = compute_closure(
                sorted(inside.targets.union(*supplied.values())),
                lambda name: sorted(self._read_called(name).targets),
            )

            # An internal routine sees the dummy arguments of its host.
            # Threads share the call of the host that holds the construct, or
            # that handed the internal routine on.
            shared = (holder + "::", *chain.from_iterable(supplied.values()))
            unknown = {
                dummy
                for name in entered
                for dummy in self._read_called(name).dummies
                if dummy.routine != name
                and any(
                    inner.startswith(dummy.routine + "::") for inner in shared
                )
            } - supplied.keys()
            if not unknown:
                break

        calls = [inside, *map(self._read_called, entered)]
        return entered, any(item.opaque for item in calls) or bool(
            supplied.keys() - self.facts.complete_callbacks
        )

    def _read_called(self, name: str) -> _Calls:
        """Read what all statements of a routine call, once."""
        if name not in self._called:
            source = self.sources[name]
            called = self._read_calls(name, [source.span])

            # A file for the specifications, such as ``mpif.h``, calls nothing.
            called.opaque |= _includes_lines(
                find_part(source.node, "Execution_Part"), [source.span]
            )
            self._called[name] = called
        return self._called[name]

    def _read_calls(self, name: str, spans: Collection[_Span]) -> _Calls:
        """Read what the statements of a routine in these lines call."""
        calls = _Calls()
        source, scopes = self.sources[name], self.model.scopes[name]
        for site, callees in self.overloads.list_calls(name):
            line = get_first_line(find_statement_of(site.node))
            if line is None or any(span.holds(line) for span in spans):
                self._add_callees(callees, calls)
                self._add_handed_routines(site, scopes, calls)

        for directive in source.directives:
            if any(span.holds(directive.first) for span in spans):
                self._add_clauses(directive, scopes, calls)

        # A line that only OpenMP compiles is left only where the source does
        # not parse with it (see ``change_summaries.write_openmp_source``).
        calls.opaque |= any(
            OPENMP_ONLY_LINE.match(line)
            for span in spans
            for line in source.lines[span.first - 1 : span.last]
        ) or self._runs_unnamed_routine(scopes.routine.node, spans)
        return calls

    def _runs_unnamed_routine(
        self, routine: Base, spans: Collection[_Span]
    ) -> bool:
        """
        Tell whether statements in these lines may run a routine that they do
        not name: a FINAL binding, or defined input or output.
        """
        transferring = (
            TRANSFERRING if self.model.routines.defines_io else frozenset[str]()
        )
        finalizations = self.facts.finalizations
        if not finalizations and not transferring:
            return False
        return any(
            (id(node) in finalizations or kind_of(node) in transferring)
            and (line := get_first_line(find_statement_of(node))) is not None
            and any(span.holds(line) for span in spans)
            for node in walk(routine)
        )

    def _add_callees(self, callees: Callees, calls: _Calls) -> None:
        """Add the routines that a call may run."""
        calls.targets.update(
            target.routine
            for target in callees.routines
            if target.routine in self.sources
        )
        calls.dummies.update(callees.dummies)

        # Of a **Dummy argument**, ``unresolved`` says only that it is one.
        calls.opaque |= bool(
            callees.missing or (callees.unresolved and not callees.dummies)
        )

    def _add_handed_routines(
        self, site: CallSite, scopes: Scopes, calls: _Calls
    ) -> None:
        """
        Add the routines that a call hands to what it calls.

        The routine called may call them, and **Outside code** calls no other
        routines.
        """
        for actual in site.call.actuals:
            value = get_actual_value(actual)
            if kind_of(value) == "Name":
                handed = resolve_name_at(
                    str(value).lower(), value, scopes, self.model.routines
                )
                if handed is not None:
                    self._add_callees(_pick_named(handed, value), calls)
            elif kind_of(value) in {"Data_Ref", "Proc_Component_Ref"}:
                component = str(list_reference_parts(value)[-1]).lower()
                if component in self.model.routines.pointer_components:
                    calls.opaque = True

    def _add_clauses(
        self, directive: _Directive, scopes: Scopes, calls: _Calls
    ) -> None:
        """
        Add the functions that the clauses of a directive name, such as
        ``count`` of ``num_threads(count(n))``.

        A reduction may run the combiner that a source declares for it.
        """
        routines = self.model.routines
        for part in read_parts(directive.text) or ():
            if part.word in _REDUCING and routines.declares_reductions:
                calls.opaque = True

            arguments = part.arguments or ()
            for place, name in enumerate(arguments[:-1]):
                if arguments[place + 1] != "(" or not NAME.fullmatch(name):
                    continue

                found = (
                    routines.bindings.get(name.lower())
                    if place > 0 and arguments[place - 1] == "%"
                    else resolve_name_at(
                        name.lower(), scopes.routine.node, scopes, routines
                    )
                )
                if found is not None:
                    self._add_callees(found, calls)


def find_threaded_routines(facts: ExportFacts) -> ThreadedRoutines:
    """
    Find the routines that the threads of the constructs of the sources run.

    Those are the routines that a construct calls, and all that they call in
    turn. A construct is one that makes a team or a task, in a routine or a
    main program. In

        !$omp parallel do
        do j = 1, m
          call column(q(:,j))
        end do

    of ``sweeps::sweep``, threads run ``columns::column`` and whatever it
    calls: ``{"columns::column": ["sweeps::sweep"]}``.
    A call counts wherever it may run a routine: as a function reference, by
    a generic or a type-bound name, and through a **Dummy argument** where
    threads hand the routine on.
    A C library may start threads of its own, and a file that an INCLUDE line
    names may hold a whole construct: neither is looked for.
    ``facts`` have their finalizations collected, since FINAL bindings that
    threads run are calls, too.
    """
    threads = _ThreadedCalls(facts)
    holders: dict[str, list[str]] = {}
    opaque = threads.has_other_construct
    for holder in sorted(threads.constructs):
        entered, calls_others = threads.follow(holder)
        opaque |= calls_others
        for name in sorted(entered):
            if not is_declared_pure(threads.model.scopes[name].routine.node):
                holders.setdefault(name, []).append(holder)
    return ThreadedRoutines(
        holders,
        opaque,
        {
            holder: openings
            for holder, openings in threads.openings.items()
            if holder in facts.analysis.routines
            # Configuring does not read those of fixed form.
            and all(opening.startswith("!") for opening in openings)
        },
    )
