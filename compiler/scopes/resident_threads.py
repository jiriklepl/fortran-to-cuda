"""
The **Routines** that the threads of OpenMP constructs may run.

The arrays that live from call to call, the **Entries** and the residency
domain serve one thread. What the constructs of the prepared sources may call
therefore stays as it is written (see ``find_threaded_routines``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.accepted_forms import find_refusals
from compiler.frontend.openmp import NAME, join_directive, read_openmp_line
from compiler.frontend.syntax import (
    find_statement_of,
    get_actual_value,
    get_designator,
    get_first_line,
    kind_of,
    list_reference_parts,
)
from compiler.resident.callees import (
    INTRINSIC,
    Callee,
    Callees,
    resolve_name_at,
)
from compiler.resident.names import read_generic_specs
from compiler.resident.routines import list_routines, read_line_span
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_calls import (
    list_direct_sites,
    list_given_routines,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts

# How fixed form also starts a line that OpenMP reads.
# No line of free form starts so.
_FIXED_SENTINEL = re.compile(r"(?im)^[c*](?=\$)")

# What opens or ends a construct whose statements a team runs, or whichever of
# its threads takes up a task.
# A METADIRECTIVE that may choose such a construct counts.
_THREADING = re.compile(r"(?i)(?!cancel).*(?:parallel|teams|\btask(?:loop)?\b)")

# The name of a construct that holds one DO loop, and may go without an end.
_HOLDING_LOOP = re.compile(r"(?i)[a-z\s]*(?:do|simd|loop|distribute)\b")

# An operator, which may run a routine of a source.
_OPERATOR = re.compile(r"\.[a-z]+\.|\*\*|//|[=/<>]=|[-+*/<>]")

# A routine of the OpenMP library, which calls nothing back, unless a source
# defines one of such a name.
_OPENMP_ROUTINE = re.compile(r"(?i)omp_\w+")

_C_FUNLOC = Callee(INTRINSIC + "c_funloc")

# A line that only OpenMP reads and that may hold a call that is not read:
# where the source does not parse with it, or where fixed form puts a digit
# after the sentinel.
_UNREAD = re.compile(r"(?i)\s*!\$(?:[\s&\d]|omp\d|$)")


def unify_sentinels(text: str) -> str:
    """
    Start each line that OpenMP reads as free form does: ``!$omp`` for
    ``C$OMP``, and ``!$`` for ``C$``.
    """
    return _FIXED_SENTINEL.sub("!", text)


class ThreadedRoutines(NamedTuple):
    """What the threads of the constructs of some sources may run."""

    # By routine that threads may run: the routines whose constructs may
    # reach it.
    holders: Mapping[str, Sequence[str]]

    # Whether threads make an **Opaque call**, which may run any routine.
    opaque: bool


class _Lines(NamedTuple):
    """Some lines of a source, counted from one."""

    source: Sequence[str]

    # The OpenMP directives of the whole source, by their first lines.
    directives: Mapping[int, str]

    first: int
    last: int

    def holds(self, line: int) -> bool:
        return self.first <= line <= self.last


class _Calls(NamedTuple):
    """What some statements may call: these routines, or if opaque, any."""

    targets: set[str]
    opaque: bool


def _list_directives(lines: Sequence[str]) -> Iterator[tuple[int, str]]:
    """List the OpenMP directives of a source, each with its first line."""
    remaining = iter(enumerate(lines, 1))
    for number, line in remaining:
        opening = read_openmp_line(line)
        if opening is not None:
            whole = join_directive(number, opening, remaining)
            yield number, (opening if whole is None else whole.text).strip()


def _find_last_line(opening: int, routine: _Lines, node: Base) -> int:
    """
    Find the last line of the construct that a directive of a routine opens.

    That is the end of the DO loop after the directive of a loop. Any other
    construct goes to its end directive, or, where that is not found, to the
    end of the routine.
    """
    if _HOLDING_LOOP.match(routine.directives[opening]):
        spans = [
            read_line_span(loop)
            for loop in walk(node)
            if kind_of(loop).endswith("_Do_Construct")
        ]

        # Where several loops start on that line, the outermost ends last.
        return min(
            (span for span in spans if span[0] > opening),
            key=lambda span: (span[0], -span[1]),
            default=(opening, routine.last),
        )[1]

    depth = 0
    for number, directive in routine.directives.items():
        if number >= opening and _THREADING.match(directive):
            depth += -1 if directive.lower().startswith("end") else 1
            if depth == 0:
                return number
    return routine.last


def _list_handed(
    facts: ExportFacts, name: str, site: CallSite
) -> Iterator[tuple[str, Callees | None]]:
    """List each routine that a call hands on, by name, with what may run."""
    model = facts.get_call_model()
    for value in map(get_actual_value, site.call.actuals):
        if kind_of(value) == "Name":
            written = str(value).lower()
            yield (
                written,
                resolve_name_at(
                    written, value, model.scopes[name], model.routines
                ),
            )
        elif kind_of(value) in {"Data_Ref", "Proc_Component_Ref"}:
            part = str(list_reference_parts(value)[-1]).lower()
            if part in model.routines.pointer_components:
                yield part, Callees(unresolved=f"calls the pointer {part}")


def _read_callbacks(facts: ExportFacts) -> _Calls:
    """
    Read which routines the sources hand to code that they do not show.

    It may keep each and call it later: ``compare`` of
    ``call register(compare)``, and of ``c_funloc(compare)`` anywhere.
    """
    targets: set[str] = set()
    opaque = False
    for name in facts.get_call_model().scopes:
        for site in list_direct_sites(facts, name):
            taking = site.call.callees
            if (
                taking.outside
                or taking.reason is not None
                or _C_FUNLOC in taking.routines
            ):
                for _, given in _list_handed(facts, name, site):
                    if given is not None:
                        targets.update(each.routine for each in given.routines)
                        opaque |= given.reason is not None
    return _Calls(targets, opaque)


def _read_calls(
    facts: ExportFacts, name: str, lines: _Lines, *, in_construct: bool
) -> _Calls:
    """
    Read what the statements of a routine in these lines may call.

    A call may run each routine of a generic name, an operator or assignment,
    and each routine that it is handed.
    """
    model = facts.get_call_model()
    scopes, routines = model.scopes[name], model.routines
    clauses = " ".join(
        directive.lower()
        for number, directive in lines.directives.items()
        if lines.holds(number)
    )
    found = [
        (written, callees)
        for written in NAME.findall(clauses)
        for callees in (
            routines.bindings.get(written),
            resolve_name_at(written, scopes.routine.node, scopes, routines),
        )
    ]
    found += [
        (symbol, routines.operators.get(spec))
        for symbol in _OPERATOR.findall(clauses)
        for spec in read_generic_specs(f"operator({symbol})")
    ]

    opaque = any(map(_UNREAD.match, lines.source[lines.first - 1 : lines.last]))
    for site in list_direct_sites(facts, name):
        line = get_first_line(find_statement_of(site.node))
        if line is not None and not lines.holds(line):
            continue

        found.append((str(get_designator(site.node)), site.call.callees))
        found += _list_handed(facts, name, site)

    targets: set[str] = set()
    for written, callees in found:
        if callees is None or (
            _OPENMP_ROUTINE.fullmatch(written) and not callees.routines
        ):
            continue

        # Of a **Dummy argument**, ``unresolved`` says only that it is one.
        # A function may give a pointer to any routine.
        called = {target.routine for target in callees.routines}
        targets |= called
        opaque |= bool(
            callees.missing
            or (callees.unresolved and not callees.dummies)
            or called & routines.pointer_results
        )
        if callees.outside:
            callbacks = facts.answers(
                "handed callbacks", (), lambda: _read_callbacks(facts)
            )
            targets |= callbacks.targets
            opaque |= callbacks.opaque

            # The description names what runs only the routines it is handed.
            if not all(code.described for code in callees.outside):
                targets |= routines.bound_to_c | routines.outside_overrides
        for dummy in callees.dummies:
            # Threads that call a routine hand it its own dummy arguments,
            # which count at that call.
            # Any others may come from a caller that is not known.
            if in_construct or dummy.routine != name:
                targets.update(list_given_routines(facts, *dummy))
                opaque = True
    return _Calls(targets, opaque)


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
    What is not certain counts as run by threads.
    Threads that a C library starts are not looked for.
    """
    model = facts.get_call_model()
    places: dict[str, _Lines] = {}
    constructs: list[tuple[str, _Lines]] = []
    for text, tree in zip(
        facts.analysis.texts, facts.analysis.trees, strict=True
    ):
        source = unify_sentinels(text).splitlines()
        directives = dict(_list_directives(source))
        nodes = {
            routine.qualified: routine.node for routine in list_routines(tree)
        }
        inside = {
            name: _Lines(source, directives, *read_line_span(node))
            for name, node in nodes.items()
        }
        places |= inside
        for number, directive in directives.items():
            if not _THREADING.match(directive) or directive.lower().startswith(
                "end"
            ):
                continue

            # An internal routine stands inside the lines of its host.
            # Outside every routine stand declarations alone, such as a
            # DECLARE VARIANT that names a construct.
            holder = max(
                (name for name in inside if inside[name].holds(number)),
                key=lambda name: inside[name].first,
                default=None,
            )
            if holder is None:
                continue

            last = _find_last_line(number, inside[holder], nodes[holder])
            constructs.append(
                (holder, inside[holder]._replace(first=number, last=last))
            )

    # A form that would stop the preparation can still stand on a ``C$`` line
    # or in what the project's edit writes.
    opaque = any(find_refusals(tree).source for tree in facts.analysis.trees)

    # These run routines that no statement names.
    routines = model.routines
    opaque |= bool(constructs) and (
        routines.defines_io or routines.declares_reductions
    )

    @cache
    def read_called(name: str) -> _Calls:
        return _read_calls(facts, name, places[name], in_construct=False)

    holders: dict[str, set[str]] = {}
    for holder, lines in constructs:
        calls = _read_calls(facts, holder, lines, in_construct=True)
        entered = compute_closure(
            calls.targets & places.keys(),
            lambda name: read_called(name).targets & places.keys(),
        )
        opaque |= (
            calls.opaque
            # Nothing tells all that the body of a refused routine runs.
            or not routines.refused.keys().isdisjoint({holder, *entered})
            or any(read_called(name).opaque for name in entered)
        )
        for name in entered:
            holders.setdefault(name, set()).add(holder)
    return ThreadedRoutines(
        {name: sorted(found) for name, found in holders.items()}, opaque
    )
