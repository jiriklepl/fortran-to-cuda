"""
Numerical entries for a caller-owned residency domain.

This producer deliberately has no placement or lifetime policy. It exports
source-backed numerical entry nests through the same extraction used by checked
source scopes. The owner retains scalar control flow, native effects and
allocation epochs. Every exported entry still goes through ordinary numerical
lowering and dependence analysis before it can execute on a device.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import kind_of, walk_ancestors
from compiler.ir import CompilationError
from compiler.resident.callees import OutsideCall
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_callbacks import collect_callbacks
from compiler.scopes.resident_calls import (
    find_routine,
    list_call_sites,
    list_called,
)
from compiler.scopes.resident_compile import (
    compile_resident_entries,
    compile_resident_entry,
    make_compiling_pool,
)
from compiler.scopes.resident_copies import CopiedCall, find_copied_calls
from compiler.scopes.resident_export import (
    Exported,
    ExportSetting,
    export_followed,
    export_selected,
    export_split,
    make_host_statement_id,
)
from compiler.scopes.resident_facts import BoundProcedures as _BoundProcedures
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import (
    HostRecord,
    Stays,
    build_host_procedure_records,
    find_epoch_exits,
    find_followed_procedures,
    find_held_procedures,
    find_reached_selection,
    find_stay_spans,
    is_opaque_call,
)
from compiler.scopes.resident_records import (
    RetriedExport,
    Temporary,
    make_rejection,
)
from compiler.scopes.resident_syntax import DO_CONSTRUCT, OPAQUE
from compiler.scopes.resident_temporaries import _list_temporaries

__all__ = [
    "_BoundProcedures",
    "compile_resident_entries",
    "compile_resident_entry",
    "export_resident_entries",
    "find_followed_procedures",
    "make_host_statement_id",
    "list_reached_procedures",
    "make_compiling_pool",
]

# A main program, or a routine inside one, as a selection names it: the program
# is the first group.
_PROGRAM = re.compile(r"(\$program::[a-z][a-z0-9_]*)(?:::|$)")

# The PROGRAM statement of a source: the name of the program is the first group.
_PROGRAM_STATEMENT = re.compile(r"(?im)^[ \t]*program[ \t]+([a-z]\w*)")

# The start of the issue by which the analysis keeps a main program from being
# exported.
_PROGRAM_FRAME = "original program frame"

# The characters that make a selection a glob pattern.
_GLOB = "*?["


def _list_programs(procedures: Iterable[str]) -> tuple[str, ...]:
    """
    List the main programs that ``procedures`` name, or name a routine inside
    of.

    For ``$program::main::step`` it is ``$program::main``.
    """
    return tuple(
        sorted(
            {
                match.group(1)
                for name in procedures
                if (match := _PROGRAM.match(name.lower()))
            }
        )
    )


def _build_analysis(
    paths: Sequence[Path], programs: Sequence[str]
) -> SourceEffects:
    """
    Build the analysis of the sources that an export looks at the routines of,
    with ``programs`` as routines.

    A main program is analysed as a routine only when it, or a routine inside
    it, is asked for by name.
    """
    analysis = SourceEffects(paths, program_roots=tuple(programs))
    analysis.element_fields = True

    # The body of a module function holds nests like any subroutine's.
    for name, routine in analysis.numerical_helpers.items():
        if routine.source_kind == "function" and name not in analysis.routines:
            analysis.routines[name] = routine

    # So does the body of a main program that was asked for.
    # Its variables live as long as the run, like a module's; the analysis keeps
    # a program frame for call ownership only until it is selected here.
    for name in programs:
        routine = analysis.routines.get(name)
        if routine is not None:
            routine.issues[:] = [
                issue
                for issue in routine.issues
                if not issue.startswith(_PROGRAM_FRAME)
            ]

            # A scalar of the frame is working storage of its nests like a
            # routine's local: nothing returns to find it changed, and a later
            # read in the frame is seen by the liveness check.
            for binding in routine.scope.bindings.values():
                if not binding.rank:
                    binding.attributes = binding.attributes - {"save"}
    return analysis


def list_reached_procedures(
    paths: Iterable[Path], procedures: Sequence[str]
) -> list[str]:
    """
    List the routines that the given ones reach by calls where their entries
    run, by qualified name.

    Those are the routines an export of them would follow (see
    ``find_followed_procedures``), with the loops that call a routine which
    would launch entries once selected counted among those that hold entries
    (see ``find_reachable_procedures``): the code that runs where their entries
    run, wherever it stands, with what one thread runs once they are selected
    (see ``find_reached_selection``). One thread must run what is selected: a
    routine that the threads of a construct elsewhere call is not among them.
    """
    analysis = _build_analysis(tuple(paths), _list_programs(procedures))
    facts = ExportFacts(analysis)
    return find_reached_selection(
        facts, _resolve_procedures(analysis, procedures)
    )


def _read_program_names(paths: Iterable[Path]) -> set[str]:
    """
    Read the main programs of the sources, by qualified name.

    For ``program main`` it is ``$program::main``.
    """
    return {
        "$program::" + match.group(1).lower()
        for path in paths
        for match in _PROGRAM_STATEMENT.finditer(
            path.read_text(errors="replace")
        )
    }


def _find_reentering_callees(
    facts: ExportFacts, calls: Iterable[CopiedCall], stays: Stays
) -> set[str]:
    """Find routines reached by an untracked component across a stay opening."""
    # An Opaque call can reach any routine, but not a main program.
    opening = stays.entering | stays.staying
    if not opening:
        return set()

    can_reenter = any(not _PROGRAM.fullmatch(name) for name in opening)

    def visit(name: str) -> Iterable[str]:
        routine = find_routine(facts.analysis, name)
        if routine is None or routine.execution is None:
            return ()

        targets: set[str] = set()
        for site in list_call_sites(facts, routine):
            if not site.names and is_opaque_call(facts, routine, site.node):
                return (OPAQUE,)
            targets.update(site.names)
        return targets

    unsafe: set[str] = set()
    for call in calls:
        if "untracked" not in call:
            continue

        # The exit before DO WHILE only guards the first evaluation.
        # The loop body may open another stay before the next one.
        repeated = call.get("repeated") and (
            can_reenter or call["procedure"] in opening
        )
        reached = compute_closure(call["callees"] or [OPAQUE], visit)
        if OPAQUE in reached:
            if repeated or can_reenter:
                return {
                    name
                    for name in facts.analysis.routines
                    if not _PROGRAM.fullmatch(name)
                }
        elif repeated or not opening.isdisjoint(reached):
            unsafe.update(reached)
    return unsafe


def _keep_untracked_arrays_on_host(
    exports: Iterable[Exported],
    host_procedures: Mapping[str, HostRecord],
    reentering: Collection[str],
) -> None:
    """
    Reject Entries whose arrays Host access cannot track.

    A call handing over an untracked component may open another stay.
    Keep all nests reached by such a call on the host.

    A routine that the selection calls and that is not selected may reach the
    fields of an array that one object holds in a way no access names: through a
    pointer it makes of an address it is handed, or through an object of a type
    that extends the one its caller knows. Wherever such a routine runs, every
    value would come back first (see ``HostAudit.collect_reached``). Kept on the
    host, the field needs nothing there. An entry that the export may still
    split (``descends``) stays.
    """
    unnamed = {
        field
        for record in host_procedures.values()
        for field in record["inside"]
    }
    for export in exports:
        kept: list[Any] = []
        for entry in export.entries:
            reached = sorted(
                {
                    of
                    for resource in entry.get("resources", ())
                    if (of := resource.get("of")) in unnamed
                }
            )
            if entry["procedure"] in reentering:
                reason = "a call handing over an untracked component may open another stay"
            elif reached and not entry.get("descends"):
                reason = (
                    "host code that the selection calls reaches fields the entry would keep where "
                    "no access names them: " + ", ".join(reached)
                )
            else:
                kept.append(entry)
                continue

            export.rejected.append(
                make_rejection(
                    {
                        "procedure": entry["procedure"],
                        "source": entry["source"],
                        "first_line": entry["first_line"],
                        "last_line": entry["last_line"],
                        "reason": reason,
                    },
                    entry.get("alternative_of", ()),
                    entry["host_code"],
                )
            )

        export.entries[:] = kept


def _list_callees_of(
    facts: ExportFacts, procedures: Iterable[str]
) -> dict[str, list[str]]:
    """
    List what each of the given routines calls or references, by whatever call.
    """
    found: dict[str, list[str]] = {}
    for name in sorted(procedures):
        routine = facts.analysis.routines.get(name)
        if routine is not None and routine.execution is not None:
            found[name] = sorted(
                {
                    callee
                    for site in list_call_sites(facts, routine)
                    for callee in site.names
                }
            )
    return found


def _resolve_procedures(
    analysis: SourceEffects, procedures: Iterable[str] | None
) -> list[str]:
    """
    Resolve names or glob patterns to the routines they select.

    The routines come in the order of the selection, each once, and all of them
    without ``procedures``. Raises ``CompilationError`` for a name that is no
    routine, and for a pattern that matches none.
    """
    available = sorted(analysis.routines)
    if procedures is None:
        return available

    selected: dict[str, None] = {}
    for spec in procedures:
        pattern = spec.lower()
        if any(character in pattern for character in _GLOB):
            matches = [name for name in available if fnmatchcase(name, pattern)]
            if not matches:
                raise CompilationError(
                    "Resident procedure pattern matched no routines: " + spec
                )
        elif pattern in analysis.routines:
            matches = [pattern]
        else:
            raise CompilationError("Resident procedure is unavailable: " + spec)

        selected.update(dict.fromkeys(matches))
    return list(selected)


def _find_called_in_loops(
    facts: ExportFacts, callers: Collection[str]
) -> set[str]:
    """
    Find the routines that any routine of ``callers`` calls inside a DO loop,
    directly or through other calls.
    """
    direct: set[str] = set()
    for caller in callers:
        routine = facts.analysis.routines.get(caller)
        if routine is None or routine.execution is None:
            continue

        for call, names in list_call_sites(facts, routine):
            if not names:
                continue

            for above in walk_ancestors(call):
                if above is routine.execution:
                    break

                if kind_of(above) == DO_CONSTRUCT:
                    direct.update(names)
                    break

    return set(
        compute_closure(sorted(direct), lambda name: list_called(facts, name))
    )


def export_resident_entries(
    paths: Iterable[Path],
    procedures: Sequence[str] | None,
    directory: Path,
    *,
    stays: Stays | None = None,
    outside_calls: Mapping[str, set[OutsideCall]] | None = None,
) -> dict[str, Any]:
    """
    Export resident numerical entries for explicit routines or glob patterns.

    The result names followed routines under ``followed`` and those that
    reach a selected routine in turn under ``reaching``.
    Their host statements, including their nests, are listed with those
    of the selected routines.
    This includes routines and main programs whose statements may run
    during a stay.

    Besides ``entries`` and ``rejected``, the result lists ``host_statements``:
    the statements of the selected routines that stay host code and name arrays,
    each with its span, the arrays and whether a residency directive directly
    precedes it or sits inside it (``acknowledged``). They run beside the
    entries, so each one that touches an array an entry binds needs the host to
    hold current values.

    A loop whose body holds a nest beside other statements, or one nest
    while its iterations may depend on each other (see ``resident_loops``), may
    be a nest itself, or a loop the host has to run around nests (an iteration,
    a time loop, a sweep). When it cannot be exported, its body is exported in
    its place. When it can, its entry is marked ``descends`` and its body is
    exported too: the entries, rejections and host statements of the body
    carry ``alternative_of``, the spans of the loops they replace, outermost
    first, and count only where none of those loops compiled as an entry (see
    ``compile_resident_entries``). An entry that such a loop shares with other
    nests is marked the same way, with each of its nests as the alternative.

    ``copies`` lists the calls that would hand the selected and the followed
    routines copies of arrays (see ``find_copied_calls``).

    ``list_temporaries`` takes the lines of generated epoch exits by routine
    and returns the temporary arrays eligible for Lent storage.
    """
    paths = tuple(paths)
    stays = stays or Stays()
    programs = _list_programs(procedures or ())
    if stays.entering or stays.staying:
        # A stay that outlasts its routine goes on in the callers, up to the
        # main program, which may open one.
        programs = tuple(sorted({*programs, *_read_program_names(paths)}))

    analysis = _build_analysis(paths, programs)
    directory.mkdir(parents=True, exist_ok=False)
    facts = ExportFacts(analysis)
    selected_routines = _resolve_procedures(analysis, procedures)
    facts.callbacks = collect_callbacks(
        facts, selected_routines, outside_calls or {}
    )

    followed, reaching, launching = find_followed_procedures(
        facts, selected_routines
    )
    held, held_reaching = find_held_procedures(
        facts, stays, launching, {*selected_routines, *followed}
    )
    followed, reaching = (
        sorted({*followed, *held}),
        sorted({*reaching, *held_reaching}),
    )
    launching = {*launching, *held_reaching}

    asking = {*selected_routines, *followed}
    host_procedure, host_procedures = build_host_procedure_records(
        facts, asking
    )
    setting = ExportSetting(
        facts,
        directory,
        host_procedure,
        launching,
        asking,
        called_in_loops=_find_called_in_loops(facts, asking),
    )
    exports = [
        export_selected(setting, procedure) for procedure in selected_routines
    ]
    exports += [
        export_followed(setting, procedure)
        for procedure in followed
        if procedure not in held
    ]

    # Of a routine whose statements may run in a stay, only those that may run
    # while it is open are host code that needs anything.
    opening = {*stays.entering, *held_reaching}
    for procedure in held:
        export = export_followed(setting, procedure)
        spans = find_stay_spans(facts, procedure, opening)
        if spans is not None:
            export.host_statements[:] = [
                item
                for item in export.host_statements
                if any(
                    first <= item["first_line"] <= last for first, last in spans
                )
            ]

        exports.append(export)

    def list_temporaries(
        generated: Mapping[str, set[int]],
    ) -> list[Temporary]:
        """Find what may use Lent storage once generated exits are known."""
        exits = find_epoch_exits(facts, selected_routines, generated)
        return [
            item
            for name in selected_routines
            for item in _list_temporaries(
                analysis, analysis.routines[name], name, exits.get(name, ())
            )
        ]

    def retry(procedure: str, first: int, last: int) -> RetriedExport:
        """
        Export the nests of a span that was exported as one entry, each as an
        entry of its own.
        """
        export = export_split(setting, procedure, {(first, last)})
        return {
            "source_inputs": analysis.sources,
            "entries": export.entries,
            "rejected": export.rejected,
            "host_statements": export.host_statements,
        }

    # Calls that would hand the routines that see to their arrays copies, and
    # what stands in for the copies.
    copies = find_copied_calls(
        facts,
        asking,
        launching,
        host_procedures,
    )

    _keep_untracked_arrays_on_host(
        exports, host_procedures, _find_reentering_callees(facts, copies, stays)
    )

    return {
        "version": 2,
        "kind": "caller_owned_resident_entries",
        "source_inputs": analysis.sources,
        "entries": [item for export in exports for item in export.entries],
        "rejected": [item for export in exports for item in export.rejected],
        "host_statements": [
            item for export in exports for item in export.host_statements
        ],
        "list_temporaries": list_temporaries,
        "retry": retry,
        "followed": followed,
        "reaching": reaching,
        "callees": _list_callees_of(facts, asking),
        "copies": copies,
        "forwarders": {
            name: {
                **record,
                "outside": {
                    root: {
                        key: value
                        for key, value in item.items()
                        if key != "binding"
                    }
                    for root, item in record["outside"].items()
                },
            }
            for name, record in sorted(host_procedures.items())
        },
    }
