"""
The **Threaded routines** of some sources.

The arrays that live from call to call, the **Entries** and the residency
domain serve one thread. A **Threaded routine** therefore stays as it is
written (see ``find_threaded_routines``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.accepted_forms import find_refusals
from compiler.frontend.openmp import (
    LOOP_CONSTRUCTS,
    NAME,
    Directive,
    find_construct_end,
    list_directives,
)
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
from compiler.resident.editing import OPENMP_ONLY_LINE
from compiler.resident.names import read_generic_specs
from compiler.resident.routines import list_routines, read_line_span
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_calls import (
    list_direct_sites,
    list_given_routines,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_syntax import is_do_construct

# The words of each directive known to start no threads, up to its first
# clause with arguments.
# Any other counts as a construct, such as a METADIRECTIVE that may choose one.
_SERIAL = re.compile(
    r"""(?x)
    (?:end|atomic|cancel|cancellation|declare|flush)(?:\ .+)?
    | (?:barrier|critical|depobj|distribute|do|loop|masked|master|ordered
        |requires|scan|scope|sections?|simd|single|taskgroup|taskwait|taskyield
        |threadprivate|workshare)
      (?:\ (?:nowait|ordered|simd|threads))*
    """
)

# An operator, which may run a routine of a source.
_OPERATOR = re.compile(r"\.[a-z]+\.|\*\*|//|[=/<>]=|[-+*/<>]")

_C_FUNLOC = Callee(INTRINSIC + "c_funloc")

# A routine of the OpenMP library, which calls nothing back, unless a source
# defines one of such a name.
_OPENMP_ROUTINE = re.compile(r"(?i)omp_\w+")


class ThreadedRoutines(NamedTuple):
    """The **Threaded routines** of some sources."""

    # By **Threaded routine**: the routines whose constructs may reach it.
    holders: Mapping[str, Sequence[str]]

    # Whether threads make an **Opaque call**, which may run any routine.
    opaque: bool


class _Lines(NamedTuple):
    """Some lines of a source, counted from one."""

    # The OpenMP directives of the routine that holds the lines.
    directives: Sequence[Directive]

    first: int
    last: int

    def holds(self, line: int) -> bool:
        return self.first <= line <= self.last


class _Calls(NamedTuple):
    """What some statements may call: these routines, or if opaque, any."""

    targets: set[str]
    opaque: bool


def _get_line(directive: Directive) -> int:
    """Get the first line of a directive, counted from one."""
    return directive.lines[0] + 1


def _starts_threads(directive: Directive) -> bool:
    """
    Tell whether a team may run what follows a directive, or whichever of its
    threads takes up a task.
    """
    # ``critical (update)`` has no word without arguments.
    words = directive.words or directive.text.partition("(")[0].strip().lower()
    return _SERIAL.fullmatch(words) is None


def _find_last_line(opening: Directive, routine: _Lines, node: Base) -> int:
    """
    Find the last line of the construct that a directive of a routine opens.

    That is the end of the DO loop after the directive of a loop, or the end
    directive of any other construct. Where that is not found, it is the end
    of the routine.
    """
    first = _get_line(opening)
    words = f" {opening.words} "
    if any(f" {name} " in words for name in LOOP_CONSTRUCTS):
        spans = [
            read_line_span(loop) for loop in walk(node) if is_do_construct(loop)
        ]

        # Where several loops start on that line, the outermost ends last.
        return min(
            (span for span in spans if span[0] > first),
            key=lambda span: (span[0], -span[1]),
            default=(first, routine.last),
        )[1]

    following = (
        (_get_line(directive), directive.words)
        for directive in routine.directives
        if _get_line(directive) > first
    )
    end = find_construct_end(opening.words, following)
    return routine.last if end is None else end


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
        directive.text.lower()
        for directive in lines.directives
        if lines.holds(_get_line(directive))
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

    opaque = False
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
    Find the **Threaded routines** of the sources.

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
    opaque = False
    for text, tree in zip(
        facts.analysis.texts, facts.analysis.trees, strict=True
    ):
        source = text.splitlines()

        # Only an edit of the project can still write a form that is not
        # accepted, or a line that does not parse in a build with OpenMP.
        opaque |= bool(find_refusals(tree).source) or any(
            map(OPENMP_ONLY_LINE.match, source)
        )

        directives = list(list_directives(source))
        nodes = {
            routine.qualified: routine.node for routine in list_routines(tree)
        }
        inside: dict[str, _Lines] = {}
        for name, node in nodes.items():
            first, last = read_line_span(node)
            inside[name] = _Lines(
                [
                    each
                    for each in directives
                    if first <= _get_line(each) <= last
                ],
                first,
                last,
            )
        places |= inside

        for directive in filter(_starts_threads, directives):
            # An internal routine stands inside the lines of its host.
            # Outside every routine stand declarations alone.
            number = _get_line(directive)
            holder = max(
                (name for name in inside if inside[name].holds(number)),
                key=lambda name: inside[name].first,
                default=None,
            )
            if holder is None:
                continue

            last = _find_last_line(directive, inside[holder], nodes[holder])
            constructs.append(
                (holder, inside[holder]._replace(first=number, last=last))
            )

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
