"""
The procedures that selected code calls: which are looked at like it, and what
the others do with arrays.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Binding, Routine
from compiler.frontend.syntax import (
    find_statement_of,
    kind_of,
    list_children,
    read_item_span,
    walk_ancestors,
)
from compiler.ir import CompilationError
from compiler.scopes.reach import compute_closure, invert_edges
from compiler.scopes.resident_calls import (
    find_procedure,
    is_followable,
    list_call_sites,
    list_called,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_loops import holds_entries
from compiler.scopes.resident_syntax import DO_CONSTRUCT, OPAQUE
from compiler.scopes.resident_uses import (
    ArrayUses,
    collect_array_uses,
    list_fields_inside,
)
from compiler.scopes.segments import (
    group_nodes,
    read_directive,
    read_statement_span,
)


def find_launching_procedures(
    facts: ExportFacts, selected: Collection[str]
) -> set[str]:
    """
    Find the procedures in whose calls an entry may run.

    Those are the selected procedures that hold a loop, which is what becomes an
    entry, and whatever reaches one of them by calls. Looked at is what the
    selected procedures reach by calls of procedures that could be followed (see
    ``is_followable``).
    """
    analysis = facts.analysis
    calls: dict[str, set[str]] = {}

    def note_followable_calls(name: str) -> set[str]:
        calls[name] = {
            callee
            for callee in list_called(facts, name)
            if is_followable(analysis, callee)
        }
        return calls[name]

    compute_closure(selected, note_followable_calls)

    holders = [
        name
        for name in selected
        if (routine := analysis.routines.get(name)) is not None
        and routine.execution is not None
        and any(
            kind_of(item) == DO_CONSTRUCT for item in walk(routine.execution)
        )
    ]
    callers = invert_edges(calls)
    return set(compute_closure(holders, lambda name: callers.get(name, ())))


def _find_threaded_statements(execution: Base) -> tuple[set[int], bool]:
    """
    Find the statements that stand in a procedure's OpenMP parallel constructs.

    Returns them by identity, and whether the procedure has an OpenMP directive
    outside of the constructs: such a procedure is made to be called by the
    threads of a construct elsewhere.
    """
    inside: set[int] = set()
    orphaned = False

    def scan(sequence: Sequence[Base]) -> None:
        nonlocal orphaned
        for group in group_nodes(sequence):
            if isinstance(group, tuple):
                inside.update(id(item) for node in group for item in walk(node))
            elif kind_of(group) == "Comment":
                orphaned = orphaned or read_directive(group) is not None
            elif isinstance(getattr(group, "content", None), list):
                scan(tuple(group.content))

    scan(tuple(list_children(execution)))
    return inside, orphaned


def _find_threaded_statements_of(routine: Routine) -> tuple[set[int], bool]:
    """
    Find the statements of ``routine`` in its OpenMP parallel constructs.

    The result is that of ``_find_threaded_statements``. A procedure whose
    directives are not understood is taken as one made for threads elsewhere,
    with no statement in a construct.
    """
    try:
        return _find_threaded_statements(routine.execution)
    except CompilationError:
        return set(), True


# What asks for the number of its thread or the size of its team, in a statement
# or a conditional line (``!$``).
_TEAM = re.compile(r"\bomp_get_(?:thread_num|num_threads)\b", re.IGNORECASE)

# What hands a procedure to C, which may call it on a thread of its own.
_TO_C = re.compile(r"\bc_funloc\s*\(\s*(\w+)\s*\)", re.IGNORECASE)


@dataclass
class _Reach:
    """
    What the selected procedures reach by calls, as far as the calls could be
    followed.
    """

    # The procedures reached, the selected ones among them.
    seen: set[str]

    # By procedure: what it calls where entries may run around the call.
    calls: dict[str, set[str]]

    # What an OpenMP parallel construct calls, and the procedures with OpenMP
    # directives that belong to a construct elsewhere: threads run them.
    threaded: set[str]

    # What a loop that holds no entries calls: the host runs it once per
    # iteration.
    looped: set[str]


class Followed(NamedTuple):
    """What ``find_followed_procedures`` finds."""

    # The followed procedures, and those of them in whose calls an entry may
    # run.
    followed: list[str]
    reaching: list[str]

    # All the procedures in whose calls an entry may run (see
    # ``find_launching_procedures``).
    launching: set[str]


def _is_beside_entries(
    facts: ExportFacts,
    routine: Routine,
    call: Base,
    launching: Collection[str],
    nests: bool,
    entered: dict[int, bool],
) -> bool:
    """
    Tell whether a call stands in a loop that holds no entries.

    ``holds_entries`` says that of a loop, from ``launching`` and ``nests``.
    ``entered`` keeps the answer for each loop of the procedure, by identity.
    """
    for above in walk_ancestors(call):
        if above is routine.execution:
            break

        if kind_of(above) == DO_CONSTRUCT:
            if id(above) not in entered:
                entered[id(above)] = holds_entries(
                    facts, routine, above, launching, nests
                )
            if not entered[id(above)]:
                return True
    return False


def _follow_calls(
    facts: ExportFacts,
    selected: Collection[str],
    launching: Collection[str],
    serialized: Collection[str] = (),
) -> _Reach:
    """
    Follow the calls of the selected procedures and of what they call.

    A call is followed where entries may run around it: what an OpenMP parallel
    construct calls, and what a loop that holds no entries calls, is set apart
    (see ``_Reach``). The OpenMP directives of a ``serialized`` procedure are
    taken as gone: one thread runs it, and whatever it calls.
    """
    analysis = facts.analysis
    reach = _Reach(set(selected), {}, set(), set())
    pending = list(selected)
    while pending:
        current = pending.pop()
        routine = analysis.routines.get(current)
        if routine is None or routine.execution is None:
            continue

        threaded, orphaned = (
            (set(), False)
            if current in serialized
            else _find_threaded_statements_of(routine)
        )
        if orphaned:
            reach.threaded.add(current)

        entered: dict[int, bool] = {}
        for call, names in list_call_sites(facts, routine):
            if not names:
                continue

            barred = (
                reach.threaded
                if id(call) in threaded
                else reach.looped
                if _is_beside_entries(
                    facts,
                    routine,
                    call,
                    launching,
                    current in selected,
                    entered,
                )
                else None
            )
            for name in names:
                if barred is not None:
                    barred.add(name)
                    continue

                reach.calls.setdefault(current, set()).add(name)
                if name not in reach.seen and is_followable(analysis, name):
                    reach.seen.add(name)
                    pending.append(name)
    return reach


def _find_procedures_naming_arrays(
    facts: ExportFacts, names: Collection[str]
) -> tuple[set[str], set[str]]:
    """
    Find the procedures among ``names`` that name an array not local to them.

    Returns them, and those that are not understood. A procedure that formats a
    number names none. The call of one that is not understood is judged where it
    stands, as one that may do anything.
    """
    naming: set[str] = set()
    unknown: set[str] = set()
    for name in sorted(names):
        routine = facts.analysis.routines[name]
        try:
            arrays = collect_array_uses(
                facts, routine, tuple(list_children(routine.execution))
            ).arrays
        except CompilationError:
            unknown.add(name)
            continue

        if any(not root.startswith(name + "::") for root in arrays):
            naming.add(name)
    return naming, unknown


def find_reached_selection(
    facts: ExportFacts, selected: Collection[str]
) -> list[str]:
    """
    Find the procedures that a selection reaches by calls where its entries run.

    They are to be selected with it. Those are what ``find_followed_procedures``
    would follow, once they are selected: a loop that calls one launches entries
    then (see ``find_reachable_procedures``), and one thread runs each of them,
    for its OpenMP directives go. So a procedure called by the threads of a
    parallel construct of a reached one is reached too, and so is one with
    OpenMP directives that belong to a construct elsewhere, where every
    procedure that calls it is selected: none of them is left with threads to
    run it. A procedure whose statements name it, other than in a call that is
    understood, counts as one that calls it. What a team of threads computes
    otherwise than one thread (see ``_find_team_bound``) keeps its team, and is
    not reached, nor is a procedure handed to C (see ``_find_handed_to_c``).
    Every procedure the selection may reach is taken to be selected at first;
    what that does not bear out goes, until nothing else does.
    """
    analysis = facts.analysis
    anticipated = find_reachable_procedures(facts, selected)
    orphaned = {
        name
        for name in anticipated
        if (routine := analysis.routines.get(name)) is not None
        and routine.execution is not None
        and _find_threaded_statements_of(routine)[1]
    }

    called = _collect_callers(facts)
    callers = {
        name: called.get(name, set()) | naming
        for name, naming in _find_naming_procedures(facts, orphaned).items()
    }

    team = _find_team_bound(facts, anticipated)
    serialized = set(anticipated) - team - _find_handed_to_c(facts, anticipated)
    while True:
        followed = find_followed_procedures(
            facts,
            selected,
            anticipated=anticipated,
            serialized=serialized,
            excluded=team,
        ).followed
        chosen = {*selected, *followed}
        settled = {
            name
            for name in serialized & chosen
            if name not in orphaned or callers.get(name, set()) <= chosen
        }
        if settled == serialized:
            return followed

        serialized = settled


def _find_team_bound(
    facts: ExportFacts, procedures: Collection[str]
) -> set[str]:
    """
    Find the given procedures that need their team of threads.

    They compute otherwise when one thread runs what a team runs: one that asks
    for its thread number or the size of its team (a stream of random numbers
    for each thread, a share of the work for each), and one whose parallel
    constructs call such a procedure in turn, or that is made for the threads of
    a construct elsewhere and calls one.
    """
    analysis = facts.analysis
    asking = {
        name
        for name, routine in analysis.routines.items()
        if routine.execution is not None
        and _TEAM.search(str(routine.execution))
    }
    found = asking & set(procedures)
    for name in sorted(set(procedures) - found) if asking else ():
        routine = analysis.routines.get(name)
        if routine is None or routine.execution is None:
            continue

        threaded, orphaned = _find_threaded_statements_of(routine)
        by_threads = {
            callee
            for call, names in list_call_sites(facts, routine)
            if orphaned or id(call) in threaded
            for callee in names
        }
        if _collect_with_their_calls(facts, by_threads) & asking:
            found.add(name)
    return found


def _find_handed_to_c(
    facts: ExportFacts, procedures: Collection[str]
) -> set[str]:
    """
    Find the given procedures whose address some procedure hands to C.

    It does so with ``c_funloc``. C may call such a procedure on a thread of its
    own, at any time, while entries run: what it does stays host code that asks
    the domain nothing. A procedure is known here by its name alone.
    """
    handed = {
        match.group(1).lower()
        for routine in facts.analysis.routines.values()
        if routine.execution is not None
        for match in _TO_C.finditer(str(routine.execution))
    }
    return {
        name
        for name in procedures
        if name.rsplit("::", 1)[-1].lower() in handed
    }


def _find_naming_procedures(
    facts: ExportFacts, procedures: Collection[str]
) -> dict[str, set[str]]:
    """
    Find the procedures whose statements name each of the given ones.

    A given procedure is looked for by its name in the source. The result has,
    for each, the procedures that name it.
    """
    words = {
        name: re.compile(
            rf"\b{re.escape(name.rsplit('::', 1)[-1])}\b", re.IGNORECASE
        )
        for name in procedures
    }
    found: dict[str, set[str]] = {name: set() for name in procedures}
    if not words:
        return found

    for qualified, routine in facts.analysis.routines.items():
        text = str(routine.execution) if routine.execution is not None else ""
        for name, word in words.items():
            if qualified != name and word.search(text):
                found[name].add(qualified)
    return found


def find_reachable_procedures(
    facts: ExportFacts, selected: Collection[str]
) -> set[str]:
    """
    Find the procedures that the selected ones reach by calls, in turn.

    They are procedures of the sources that could be followed. Selecting what
    the selected procedures reach needs the procedures that will launch entries
    once selected: a loop that calls one holds entries then, and the calls in it
    are followed.
    """
    return {
        name
        for name in _collect_with_their_calls(facts, selected)
        if is_followable(facts.analysis, name)
    }


def _collect_with_their_calls(
    facts: ExportFacts, procedures: Collection[str]
) -> set[str]:
    """
    Collect the given procedures and all that they call in turn, by any call.
    """
    return set(
        compute_closure(
            sorted(procedures), lambda name: list_called(facts, name)
        )
    )


def find_followed_procedures(
    facts: ExportFacts,
    selected: Collection[str],
    *,
    anticipated: Collection[str] = (),
    serialized: Collection[str] = (),
    excluded: Collection[str] = (),
) -> Followed:
    """
    Find the procedures to follow among those the selected ones reach by calls.

    The statements of a followed procedure are looked at like those of a
    selected one. A call from a selected procedure into host code that is not
    followed is judged where it stands, by everything the called procedure may
    do. A procedure that is followed gets the access its own statements need,
    where they need it, and its calls are followed in turn; its loop nests stay
    on the host.

    The statements of a followed procedure ask the domain. That is worth its
    cost where the host runs between entries, and nowhere else: not once per
    point, and not in every iteration of a loop that is host code as a whole.
    One thread must run them, too. Not followed, wherever else it is called, is
    therefore what is called in a loop that holds no entries (see
    ``holds_entries``: a loop over the elements of arrays, or one whose calls
    come to no entry), what an OpenMP parallel construct calls, a procedure with
    OpenMP directives that belong to a construct elsewhere, and whatever one of
    these calls in turn. A ``serialized`` procedure is about to be selected, and
    to lose its OpenMP directives (see ``_follow_calls``). That a loop that
    holds no entries calls it in turn does not keep it from being followed: once
    selected, it is called there as a selected procedure may be called anywhere.
    An ``excluded`` procedure is not followed either, nor is one handed to C
    (see ``_find_handed_to_c``).

    Followed are those of the reached procedures that have to do with arrays:
    they name one that is not a local of their own, or reach a procedure that
    does or that is selected.
    """
    chosen = set(selected)

    # Procedures that are about to be selected launch entries as well (see
    # ``find_reachable_procedures``).
    launching = find_launching_procedures(facts, {*selected, *anticipated})

    reach = _follow_calls(facts, selected, launching, serialized)
    naming, unknown = _find_procedures_naming_arrays(facts, reach.seen - chosen)
    barred = (
        _collect_with_their_calls(facts, reach.threaded)
        | _collect_with_their_calls(facts, reach.looped) - set(serialized)
        | set(excluded)
        | _find_handed_to_c(facts, reach.seen)
    ) - chosen

    seen = reach.seen - unknown - barred
    callers = invert_edges(reach.calls)
    kept = set(
        compute_closure(
            (chosen | naming) - barred,
            lambda name: callers.get(name, set()) & seen,
        )
    )

    followed = kept - chosen
    return Followed(sorted(followed), sorted(followed & launching), launching)


@dataclass(frozen=True)
class Stays:
    """
    The procedures that open a stay on the device, by qualified name.

    One that holds ``enter`` leaves the stay open when it returns, so the
    stay goes on in its callers; one that holds ``stay`` closes it again with
    ``end stay`` (see ``compiler.resident.directives``).
    """

    entering: frozenset[str] = frozenset()
    staying: frozenset[str] = frozenset()


def _collect_callers(facts: ExportFacts) -> dict[str, set[str]]:
    """
    Collect the procedures that call each procedure, by whatever call.

    One whose calls are not understood calls none.
    """
    calls: dict[str, list[str]] = {}
    for name in facts.analysis.routines:
        try:
            calls[name] = list_called(facts, name)
        except CompilationError:
            continue
    return invert_edges(calls)


# The residency directives that open a stay, and those that may end one (see
# ``compiler.resident.directives``).
_OPENING = re.compile(r"^\s*!\$fort\s+(?:enter|stay)\b", re.IGNORECASE)
_CLOSING = re.compile(
    r"^\s*!\$fort\s+(?:leave|close|end\s+stay)\b", re.IGNORECASE
)


def _list_own_nodes(routine: Routine) -> list[Base]:
    """
    List the nodes of a procedure's own statements and comments.

    Those of its internal procedures are left out.
    """
    assert routine.execution is not None
    found: list[Base] = []
    pending = [routine.execution.parent or routine.execution]
    while pending:
        node = pending.pop()
        if kind_of(node) == "Internal_Subprogram_Part":
            continue

        found.append(node)
        pending += [
            child
            for child in reversed(getattr(node, "content", None) or ())
            if isinstance(child, Base)
        ]
    return found


def find_stay_spans(
    facts: ExportFacts, procedure: str, opening: Collection[str]
) -> list[tuple[int, int]] | None:
    """
    Find the lines of a procedure that may run while a stay is open.

    Returns them as spans, each with its first and its last line; None where
    none can be told apart.

    A stay opens at an ``enter`` or ``stay`` directive, and comes back from a
    call of a procedure of ``opening``, which leave one open. It may be open in
    a loop that holds such a place, and from the first place on, up to a
    directive that may end it after the last place, outside every construct.

    For a procedure with ``!$fort enter`` on line 11 and nothing else to do with
    stays, whose last statement stands on line 12: ``[(11, 12)]``.
    """
    routine = facts.analysis.routines[procedure]
    if routine.execution is None:
        return None

    nodes = _list_own_nodes(routine)
    places = [
        read_item_span(node)[0]
        for node in nodes
        if kind_of(node) == "Comment"
        and node.item is not None
        and _OPENING.match(str(node))
    ]
    places += [
        read_statement_span(find_statement_of(site.node))[0]
        for site in list_call_sites(facts, routine)
        if not set(site.names).isdisjoint(opening)
    ]
    if not places:
        return None

    end = read_statement_span(routine.execution)[1]
    closing = [
        read_item_span(node)[0]
        for node in routine.execution.content
        if kind_of(node) == "Comment"
        and node.item is not None
        and _CLOSING.match(str(node))
        and read_item_span(node)[0] > max(places)
    ]

    spans = [(min(places), min(closing, default=end))]
    for node in nodes:
        if kind_of(node) == DO_CONSTRUCT:
            first, last = read_statement_span(node)
            if any(first <= place <= last for place in places):
                spans.append((first, last))
    return spans


def find_held_procedures(
    facts: ExportFacts,
    stays: Stays,
    launching: Collection[str],
    looked_at: Collection[str],
) -> tuple[list[str], list[str]]:
    """
    Find the procedures whose statements may run while a stay is open.

    Those ``looked_at`` already are left out. Those are the procedures that open
    a stay, and whatever calls one that opens it with ``enter``, in turn: the
    stay goes on after the call. Their statements are looked at like those of a
    followed procedure; what they call is judged where it stands, by all it may
    do. Returns them, and those of them in whose calls an entry may run: they
    reach a procedure of ``launching`` or one of them that opens a stay.
    """
    if not stays.entering and not stays.staying:
        return [], []

    callers = _collect_callers(facts)
    opening = {
        name
        for name in stays.entering | stays.staying
        if name in facts.analysis.routines
    }
    entering = opening & stays.entering

    # One that only stays closes its stay again: what calls it is in none.
    held = opening | set(
        compute_closure(
            sorted(entering),
            lambda name: callers.get(name, set()) - (opening - entering),
        )
    )

    reaching = set(
        compute_closure(
            sorted(set(launching) | entering),
            lambda name: callers.get(name, set()) & held,
        )
    )

    held -= set(looked_at)
    return sorted(held), sorted(held & reaching)


class OutsideArray(TypedDict):
    """
    An array that a host procedure touches and that is not its own (see
    ``build_host_procedure_records``).
    """

    binding: Binding
    host: str | None
    passed: bool
    written: bool
    released: bool


class HostRecord(TypedDict):
    """
    What a procedure outside the selection does with arrays (see
    ``build_host_procedure_records``).
    """

    used: list[str]
    calls: list[str]
    opaque: bool
    outside: dict[str, OutsideArray]
    inside: list[str]


def build_host_procedure_records(
    facts: ExportFacts, selected: Collection[str]
) -> tuple[Callable[[str], HostRecord | None], dict[str, HostRecord]]:
    """
    Build the records of what procedures outside the selection do with arrays.

    Returns a function from a name to a record, and all the records that the
    function has made, by name.

    The function answers None for a selected procedure, which sees to its own
    arrays, and for one that is no procedure of the sources: a library procedure
    sees only what it is handed. A record has the arrays the procedure ``used``
    other than by passing them whole, by resource; the procedures it ``calls``;
    ``opaque`` where a call of it may reach a procedure of the sources that is
    not known; and under ``outside`` the arrays it touches that are not its own
    dummies or locals, each with whether it is only ``passed`` whole to
    procedures, may be ``written`` or ``released``, and the ``host`` procedure
    it belongs to if it is no module array (an internal procedure sees the
    variables of its host). Under ``inside`` stand the fields it reaches in
    elements of arrays of derived type that none of these arrays stands for
    (``list_fields_inside``).

    For a procedure that only doubles its dummy argument ``arr``:

        {
            "used": ["argument::arr"],
            "calls": [],
            "opaque": False,
            "outside": {},
            "inside": [],
        }
    """
    analysis = facts.analysis
    records: dict[str, HostRecord] = {}

    def scan(name: str) -> HostRecord | None:
        if name in records:
            return records[name]

        routine = find_procedure(analysis, name)
        if name in selected or routine is None or routine.execution is None:
            return None

        try:
            uses = collect_array_uses(
                facts, routine, tuple(list_children(routine.execution))
            )
        except CompilationError:
            uses = ArrayUses(
                arrays={},
                calls={OPAQUE},
                elsewhere=set(),
                written=set(),
                released=set(),
                sections=set(),
                objects={},
                through=set(),
                pointers=set(),
            )

        calls = uses.calls

        outside: dict[str, OutsideArray] = {}
        for root, binding in uses.arrays.items():
            # A pointer of its own may point at anything: what a write through
            # it changes, the callers cannot name.
            if root.startswith(name + "::") and root in uses.through:
                calls = calls | {OPAQUE}

            # An array of an object the procedure is handed is the object's:
            # whoever hands it on names it.
            entity = root.rsplit("::", 1)[-1].split("%", 1)[0]
            own = root.startswith(name + "::") or (
                root.startswith("argument::") and entity in routine.arguments
            )
            if own:
                continue

            # A variable of a module is everyone's, and so is an array
            # component of one object of a module, or an element field of an
            # array of a module.
            # Any other is the host routine's.
            variable = root.split("%", 1)[0]
            host = (
                None
                if variable.count("::") == 1
                and variable.split("::", 1)[0] in analysis.modules
                else name.rsplit("::", 1)[0]
            )
            outside[root] = {
                "binding": binding,
                "host": host,
                "passed": root not in uses.elsewhere,
                "written": root in uses.written,
                "released": root in uses.released,
            }

        try:
            inside = list_fields_inside(
                analysis, routine, tuple(list_children(routine.execution))
            )
        except CompilationError:
            inside, calls = [], calls | {OPAQUE}

        records[name] = {
            "used": sorted(uses.elsewhere),
            "calls": sorted(calls - {OPAQUE}),
            "opaque": OPAQUE in calls,
            "outside": outside,
            "inside": inside,
        }
        return records[name]

    return scan, records
