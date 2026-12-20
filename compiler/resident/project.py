"""
Prepare the sources of an application whose selected nests stay on the
device.

A ``ResidentProject`` names the application's Fortran sources and the
routines whose nests become compiled entries. ``prepare`` preprocesses the
sources, exports and compiles the entries, puts their calls back in place and
expands the residency directives. What it returns says which file the resident
build compiles for each original source and which entry directories to add;
``compiler.resident.build`` turns that into executables.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple, NotRequired, TypedDict

from compiler.frontend.resolver import map_held_modules
from compiler.frontend.syntax import parse_fortran
from compiler.resident.array_statements import (
    lower_array_statements,
    lower_section_operations,
)
from compiler.resident.associations import expand_associations
from compiler.resident.cache_forms import forward_scratch_arrays, join_strips
from compiler.resident.change_summaries import (
    ChangeSummaries,
    summarize_changes,
)
from compiler.resident.configure import configure_sources
from compiler.resident.constant_arrays import fold_constant_arrays
from compiler.resident.copies import CopyWriter
from compiler.resident.directives import expand_directives, find_stay_holders
from compiler.resident.files import make_distinct_name, write_record
from compiler.resident.helpers import prepare_helpers_across
from compiler.resident.inlining import InlineRecord, inline_calls
from compiler.resident.list_gathers import gather_lists, guard_list_gathers
from compiler.resident.named_constants import (
    IntegerConstants,
    collect_integer_constants,
)
from compiler.resident.private_arrays import expand_private_arrays
from compiler.resident.procedures import (
    Selected,
    collect_unit_names,
)
from compiler.resident.reductions import (
    LOWERED_NESTS,
    lower_element_accumulators,
    lower_element_sums,
    lower_iteration_sums,
    lower_reductions,
    lower_scattered_sums,
    write_original_marker,
)
from compiler.resident.specialize import specialize
from compiler.resident.storage import (
    keep_automatic_arrays,
    lend_storage,
    make_arrays_addressable,
)
from compiler.resident.switches import (
    SwitchBranches,
    find_switch_branches,
    write_switch,
)
from compiler.scopes.reach import compute_closure, invert_edges
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    export_resident_entries,
    list_reached_procedures,
    make_compiling_pool,
    make_host_statement_id,
)
from compiler.scopes.resident_records import ListChoiceReason
from compiler.scopes.resident_splice import (
    collect_bound_fields,
    collect_bound_resources,
    may_be_kept,
    may_hold_kept,
    splice_resident_entries,
)

# What ``ResidentProject.edit`` returns: the texts it changed, by original path,
# and the sources it adds, by plain file name.
EditedTexts = Mapping[Path | str, str] | Mapping[Path, str] | Mapping[str, str]

# What a preparation writes into its directory: the preprocessed sources, those
# a pass changed, the exported entry nests, the compiled entries, the sources
# with the entry calls, and the resident sources.
CONFIGURED, REWRITTEN, EXTRACTED, SPLICED, SOURCES = (
    "configured",
    "rewritten",
    "extracted",
    "spliced",
    "sources",
)
ENTRIES = "entries"

# Where a selection that reaches from routines is configured once with those
# alone, to find what they reach.
REACH = "reach"

# The record of a preparation (see ``PreparedProject``).
PREPARED = "prepared.json"

# The packages of entries that the written sources call, as the preparation
# settled them.
PACKAGES = "packages.json"

# The kinds of access the audit gives host code: to the arrays it touches, to
# every value (all come back first), or none (the values stop being kept on the
# device).
ARRAYS, PUBLISH, LEAVE = "arrays", "publish", "leave"


class Need(NamedTuple):
    """What the audit says a piece of host code needs."""

    # The names of the arrays, as the code can name them.
    arrays: list[str]

    # ARRAYS, PUBLISH or LEAVE.
    access: str

    # The records of the arrays, for
    # ``resident_splice.write_host_access_block``.
    records: list[dict[str, Any]]


class ResidentSource(TypedDict):
    """
    A source: its ``original`` file (None for one an edit added) and the
    ``resident`` file built in its place.
    """

    original: str | None
    resident: str
    changed: bool


class SelectionSummary(TypedDict):
    """What the selection compiled (see ``_summarize``)."""

    entries: int
    nests: int
    rejected: list[dict[str, Any]]
    descended: NotRequired[list[dict[str, Any]]]


class AuditFinding(TypedDict):
    """A host statement that touches an array an entry binds (see ``audit``)."""

    id: str
    procedure: str
    source: str
    first_line: int
    last_line: int
    arrays: list[str]
    calls: list[str]
    text: str
    access: str

    # The test of a call that hands the array over only where it holds (see
    # ``compiler.resident.copies``).
    unless: NotRequired[str]


class PreparedProject(TypedDict):
    """What ``prepare`` returns and writes as ``prepared.json``."""

    version: int
    kind: str
    defines: list[str]
    sources: list[ResidentSource]
    entries: list[str]
    selection: SelectionSummary
    directives: int
    audit: list[AuditFinding]
    inlined: list[InlineRecord]
    associations: list[dict[str, Any]]
    helpers: list[dict[str, Any]]
    section_operations: list[dict[str, Any]]
    array_statements: list[dict[str, Any]]
    reductions: list[dict[str, Any]]
    element_sums: list[dict[str, Any]]
    scattered_sums: list[dict[str, Any]]
    iteration_sums: list[dict[str, Any]]
    element_accumulators: list[dict[str, Any]]
    private_arrays: list[dict[str, Any]]
    constant_arrays: list[dict[str, Any]]
    gathered_lists: list[dict[str, Any]]
    strips: list[dict[str, Any]]
    automatic: list[dict[str, Any]]
    followed: list[str]
    temporaries: list[dict[str, str]]
    copies: list[dict[str, Any]]


@dataclass(frozen=True)
class Assumption:
    """
    Conditions that usually hold when some selected routines run.

    ``conditions`` are comparisons ``<expression> <relation> <integer
    constant>``, or LOGICAL variables and their negations. Each of the
    ``procedures`` (exact names) gets a specialization, a second body with the
    branches they decide folded away, used while they hold, so that nests
    the branches kept apart can share an entry and a launch (see
    ``compiler.resident.specialize``). The routines are selected with the
    selection's own.
    """

    procedures: tuple[str, ...]
    conditions: tuple[str, ...]


@dataclass(frozen=True)
class Selection:
    """
    The routines whose nests become entries, and how their entries are
    compiled.

    - ``procedures`` are ``module::name`` values or globs over them; an internal
      routine is ``host::name`` after its host's name, an external routine
      ``$external::name``. A pattern that begins with none of these, ``name`` or
      ``host::name``, names its routine in whichever module it stands, like
      ``*::name``.
    - ``inline`` names routines (``module::name``) whose calls from the selected
      routines are replaced by their statements, so that the nests of several
      calls in a row can share entries and launches; a call that keeps its nest
      on the host is replaced without being named (see
      ``compiler.resident.inlining``); a call that cannot be replaced exactly
      stays a call.
    - ``assumptions`` are selected too, with their conditions.
    - ``minimum_nests`` is the number of source nests that must end up
      compiled; fewer is an error, so lost coverage is not silent.
    - With ``native_rejections`` off, a nest the compiler rejects is left
      exactly as it is, for code the activation condition makes unreachable.
    - ``reach`` names routines that are selected with all that the selection
      reaches by calls where its entries run (see
      ``resident_entries.list_reached_procedures``), so that the selection need
      not name it.
    - In the routines ``reorder_sums`` names, a sum of reals may be summed in
      parts, in an order of the compiler's, as if an OpenMP ``reduction`` clause
      said so: its last bits can differ from the host's (see
      ``compiler.resident.reductions``).
    - ``outside_code`` names, by name or pattern, routines without a body in
      the sources that are **Outside code** (see
      ``change_summaries.summarize_changes``).
    """

    procedures: tuple[str, ...]
    inline: tuple[str, ...] = ()
    assumptions: tuple[Assumption, ...] = ()
    minimum_nests: int = 0
    native_rejections: bool = True
    reach: tuple[str, ...] = ()
    reorder_sums: tuple[str, ...] = ()
    outside_code: tuple[str, ...] = ()

    @property
    def selected(self) -> Selected:
        """The selected routines, those of the assumptions among them."""
        return Selected.make(
            (
                *self.procedures,
                *(
                    name
                    for item in self.assumptions
                    for name in item.procedures
                ),
            )
        )


@dataclass(frozen=True)
class ResidentProject:
    """
    An application and what of it stays on the device.

    - ``sources`` are all Fortran sources that the selected routines and the
      modules they use live in.
    - ``include`` lists the directories that preprocessing searches for included
      files after each source's own.
    - ``rewrites`` maps a source to the functions from text to text that are
      applied to it before export.
    - ``edit(texts)`` gets the text of every source, by original path, after the
      entry calls are in place and before directives are expanded; it returns
      the texts it changed, and may add new sources under a plain file name. It
      is how directives and residency code reach sources the application does
      not own.
    - ``native(rejected, original)`` may return the replacement for a rejected
      nest instead of the default, which publishes the device values first.
    - ``addressable`` lists the sources whose own arrays (module arrays,
      allocatable locals) get the TARGET attribute a binding needs, as paths or,
      where a file name is unique, as names; None means every source. Dummy
      arrays get it in every source (see ``storage.make_arrays_addressable``).
    - With ``follow``, the routines that the selected ones call are looked at as
      well, and those they call in turn: their statements get access to arrays
      where they stand, and their nests stay on the host (see
      ``resident_entries.find_followed_procedures``). Without it, a call into
      such a routine is judged where it stands, by all that the routine may do.
    """

    sources: tuple[Path, ...]
    selection: Selection
    defines: tuple[str, ...] = ()
    include: tuple[Path, ...] = ()
    rewrites: Mapping[Path, tuple[Callable[[str], str], ...]] = field(
        default_factory=lambda: {}
    )
    edit: Callable[[dict[Path, str]], EditedTexts] | None = None
    native: Callable[[dict[str, Any], str], str | None] | None = None
    addressable: tuple[str | Path, ...] | None = None
    follow: bool = True


def _collect_launching(
    packages: Sequence[Mapping[str, Any]], calls: Mapping[str, Iterable[str]]
) -> set[str]:
    """
    Collect the routines in whose calls an entry runs.

    They are the routines with entries, and those that call one of them in turn,
    by the ``calls`` of each.
    """
    callers = invert_edges(calls)
    return set(
        compute_closure(
            {
                item["entry_nests"]["procedure"]
                for package in packages
                for item in package["entries"]
            },
            lambda name: callers.get(name, ()),
        )
    )


class HostAudit:
    """
    The judgment on the host code of the routines that see to their own arrays.

    Those are the ``selected`` routines and the ones the export followed.
    The code is a host statement, or a nest that stays on the host, as the
    export describes them.
    """

    def __init__(
        self,
        extracted: Mapping[str, Any],
        packages: Sequence[Mapping[str, Any]],
        selected: Selected,
        gathered: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        self.selected = selected
        self.bound = collect_bound_resources(packages)
        gathered = [record for record in gathered if record.get("compiled")]
        self.gatherers = {
            f"{record['procedure']}::{record['tag'].removesuffix('_')}"
            for record in gathered
        }
        self.gathered_tables = {
            table["resource"]
            for record in gathered
            for table in record.get("tables", ())
        }

        # Fields of elements that host code may reach in an array no item of it
        # names (``inside``).
        self.fields = collect_bound_fields(packages)

        self.forwarders: Mapping[str, Any] = extracted.get("forwarders", {})
        self.followed = set(extracted.get("followed", ()))

        # The routines in whose calls an entry runs: those with entries of their
        # own, and those that call one of them, themselves or through the host
        # routines they call.
        self.launching = _collect_launching(
            packages,
            {
                **extracted.get("callees", {}),
                **{
                    name: record["calls"]
                    for name, record in self.forwarders.items()
                },
            },
        )

        # An array that host code hands to a call in which entries may run may
        # stay on the device when the call returns, kept under the name the
        # callee gives it: whether the domain holds it is asked where host code
        # names it.
        self.bound = self.bound | {
            item["resource"]
            for statement in extracted.get("host_statements", ())
            if any(self.reaches(call) for call in statement["calls"])
            for item in statement["arrays"]
            if item.get("handed")
        }

    def _is_theirs(self, item: Mapping[str, Any], calls: Sequence[str]) -> bool:
        """
        Check whether host code hands an array to its calls, and they see to it.

        A routine that sees to its own arrays sees to one handed whole. A
        section only one with entries sees to: a followed routine asks for its
        dummy argument, which is no array the domain keeps.
        """
        return bool(item["handed"]) and all(
            self.is_covered(call, entries=bool(item.get("section")))
            for call in calls
        )

    def is_covered(
        self,
        call: str,
        visiting: tuple[str, ...] = (),
        *,
        entries: bool = False,
    ) -> bool:
        """
        Check whether ``call`` names a selected routine, or a wrapper around
        such routines.

        With ``entries``, a followed routine does not count. ``visiting`` are
        the wrappers on the way to this one.
        """
        if call in self.selected:
            return not (entries and call in self.followed)

        wrapper = self.forwarders.get(call)
        return bool(
            wrapper
            and call not in visiting
            and not any(
                may_be_kept(resource, self.bound)
                for resource in wrapper["used"]
            )
            and all(
                self.is_covered(item, (*visiting, call), entries=entries)
                for item in wrapper["calls"]
            )
        )

    def reaches(self, call: str) -> bool:
        """
        Check whether an entry may run in a call (see ``launching``).

        A selected routine without entries, which calls none that has one, runs
        host code only: what a call into it hands over stays handed.
        """
        return call in self.launching

    def collect_reached(
        self, calls: Iterable[str]
    ) -> tuple[dict[str, dict[str, bool]], bool]:
        """
        Collect the arrays that the host routines behind ``calls`` touch without
        being handed them.

        Each array comes with whether it may be ``written`` or ``released``. An
        array that a routine only passes whole to selected routines, or to
        wrappers around them, is theirs. The flag that is returned too says that
        a call may reach a routine that is not known.
        """
        found: dict[str, dict[str, bool]] = {}
        opaque = False
        for name in compute_closure(
            calls,
            lambda name: (
                self.forwarders[name]["calls"]
                if name in self.forwarders
                else ()
            ),
        ):
            record = self.forwarders.get(name)
            if record is None:
                continue

            opaque = (
                opaque
                or record["opaque"]
                or not self.fields.isdisjoint(record.get("inside", ()))
            )
            handed_on = all(self.is_covered(call) for call in record["calls"])
            for root, item in record["outside"].items():
                if item["passed"] and handed_on:
                    continue

                known = found.setdefault(
                    root, {"written": False, "released": False}
                )
                known.update(
                    written=known["written"] or item["written"],
                    released=known["released"] or item["released"],
                )
        return found, opaque

    def find_need(self, code: Mapping[str, Any]) -> Need | None:
        """Find what a piece of host code needs; None where it needs nothing."""
        items = {
            item["resource"]: (
                item
                if may_hold_kept(item, self.bound)
                else {**item, "gathered": True}
            )
            for item in code["arrays"]
            if may_hold_kept(item, self.bound)
            or (
                item["access"] != "read"
                and item["resource"] in self.gathered_tables
            )
        }
        if code.get("acknowledged"):
            return None

        touched, opaque = self.collect_reached(code["calls"])
        opaque = (
            opaque
            or code.get("opaque", False)
            or not self.fields.isdisjoint(code.get("inside", ()))
        )
        forgets = False

        # The arrays that routines behind the calls touch on their own, where
        # the code cannot see when.
        behind: set[str] = set()
        for item in code.get("reached", ()):
            use = touched.get(item["resource"])
            held = may_hold_kept(item, self.bound)
            if use is None or not (
                held
                or (
                    (use["written"] or use["released"])
                    and item["resource"] in self.gathered_tables
                )
            ):
                continue

            behind.add(item["resource"])

            # What the code cannot name, it cannot ask for alone.
            opaque = opaque or item.get("unnameable", False)

            forgets = forgets or use["released"]
            access = "write" if use["written"] else "read"
            known = items.get(
                item["resource"],
                {
                    **item,
                    "access": "read",
                    **({} if held else {"gathered": True}),
                },
            )
            items[item["resource"]] = {
                **known,
                "handed": False,
                "access": known["access"]
                if known["access"] != "read"
                else access,
            }

        kept = [
            items[resource]
            for resource in sorted(items)
            if not items[resource].get("unnameable")
        ]
        arrays = _list_host_names(kept)
        if forgets:
            # Host code in there may deallocate an array: nothing of it may stay
            # registered.
            return Need(arrays, LEAVE, kept)

        if opaque:
            # What the code reaches is not all known, or cannot be named here:
            # every value comes back first.
            return Need(arrays, PUBLISH, kept)

        if not arrays:
            # The fields it reaches through the lists of a table are asked for
            # where the statements stand.
            return Need([], ARRAYS, []) if code.get("through") else None

        if (
            all(self._is_theirs(item, code["calls"]) for item in kept)
            and code["calls"]
            and not code.get("through")
        ):
            return None

        # A loop statement that reads an array while entries run in its loop
        # cannot be given it.
        if code["kind"] == "Nonlabel_Do_Stmt":
            return Need(arrays, LEAVE, kept)

        if any(self.reaches(call) for call in code["calls"]):
            # The statement reads its own arrays before its calls run, and a
            # function it references may not change what the rest of the
            # statement reads: an array it only reads can come back first, and
            # the entries in the calls find it on the device still.
            # One it hands whole to routines that see to their own arrays is
            # theirs.
            # Anything else, a call into host code that itself reaches selected
            # routines cannot simply be given: the entries in there need it on
            # the device.
            rest = [
                item
                for item in kept
                if not self._is_theirs(item, code["calls"])
            ]
            if code.get("through") or any(
                item["access"] != "read" or item["resource"] in behind
                for item in rest
            ):
                return Need(arrays, LEAVE, kept)

            return Need(_list_host_names(rest), ARRAYS, rest)

        # No entry runs in the calls.
        # The routines they come to may ask for arrays where their statements
        # stand: the code takes the arrays before it and holds none across it
        # (see ``write_host_access_block``).
        return Need(arrays, ARRAYS, kept)

    def list_findings(
        self, statements: Iterable[Mapping[str, Any]]
    ) -> list[tuple[AuditFinding, dict[str, Any]]]:
        """
        List the host statements that need something, each with its record for
        the access generated around it.
        """
        found: list[tuple[AuditFinding, dict[str, Any]]] = []
        for statement in statements:
            need = self.find_need(statement)
            if need is not None:
                found.append(
                    (
                        {
                            "id": statement["id"],
                            "procedure": statement["procedure"],
                            # Lines of the preprocessed source the entries were
                            # exported from.
                            "source": statement["source"],
                            "first_line": statement["first_line"],
                            "last_line": statement["last_line"],
                            "arrays": need.arrays,
                            "calls": statement["calls"],
                            "text": statement["text"],
                            "access": need.access,
                        },
                        {
                            **statement,
                            "arrays": need.records,
                            "gathering": statement["procedure"]
                            in self.gatherers,
                        },
                    )
                )
        return found


def audit(
    extracted: Mapping[str, Any],
    packages: Sequence[Mapping[str, Any]],
    selected: Selected,
) -> list[AuditFinding]:
    """
    List the host statements of the selected routines that touch an array an
    entry binds.

    Compiled entries keep such an array's newest values on the device, so a host
    statement in the same routine that names it needs them brought back first,
    and the device needs to hear of what the statement changes. The preparation
    generates that around each statement listed here (see
    ``resident_splice.write_host_access_block``). A statement is not listed when
    a residency directive directly precedes it or sits inside it (the source
    sees to it), or when all it does with arrays is pass them whole to routines
    that are selected themselves or that only pass them on to such routines. A
    call through a type-bound procedure counts as a call of every routine bound
    under that name in the type family of the object.

    ``access`` is ``arrays`` for access to the arrays the statement touches,
    ``publish`` where every value comes back first (what the statement reaches
    is not all known, or cannot be named where it stands), and ``leave`` where
    no access to arrays can be right and the values stop being kept on the
    device instead: a call into host code that itself reaches selected
    routines or that may deallocate a kept array, and a loop statement that
    reads an array while entries run in the loop.

    A dummy array counts whatever it is called: the array it is associated with
    may be one that an entry elsewhere binds under another name. So do the
    arrays that a called host routine, or one it calls, uses without being
    handed them: module arrays, and variables of the calling routine seen by its
    internal routines.

    The list is for reading: each finding is a place where arrays may travel.
    The audit looks inside the selected routines and follows their calls.
    """
    return [
        finding
        for finding, _statement in HostAudit(
            extracted, packages, selected
        ).list_findings(extracted["host_statements"])
    ]


class _Sources:
    """
    The text of each project source as the passes leave it, and the file the
    export reads it from.

    A text that a pass changes is written to ``rewritten/`` under the name of
    the file it was read from; ``changed`` are the sources that a pass changed.
    """

    def __init__(
        self, directory: Path, files: Iterable[tuple[Path, Path]]
    ) -> None:
        self.directory, self.files = directory, dict(files)
        self.texts = {
            original: path.read_text() for original, path in self.files.items()
        }
        self.changed: set[Path] = set()

    def update(self, original: Path, text: str) -> None:
        if text == self.texts[original]:
            return

        path = self.directory / REWRITTEN / self.files[original].name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        self.files[original], self.texts[original] = path, text
        self.changed.add(original)

    def rewrite_across(
        self,
        rewrite: Callable[
            [Mapping[Path, str]],
            tuple[Mapping[Path, str], Iterable[tuple[Path, Mapping[str, Any]]]],
        ],
    ) -> list[dict[str, Any]]:
        """
        Apply ``rewrite(texts) -> (texts, records)`` to all sources at once, for
        a pass that may change one source for another's sake.

        Each record comes with its source; returns them, each with its
        ``source``.
        """
        texts, records = rewrite(self.texts)
        for original, text in texts.items():
            self.update(original, text)
        return [{**record, "source": original} for original, record in records]

    def list_others(self, original: Path) -> list[str]:
        """
        List the texts of the other sources, for what a pass looks up in the
        modules a source uses.
        """
        return [
            text for source, text in self.texts.items() if source != original
        ]

    def rewrite_each(
        self,
        rewrite: Callable[[Path, str], tuple[str, Iterable[Mapping[str, Any]]]],
    ) -> list[dict[str, Any]]:
        """
        Apply ``rewrite(original, text) -> (text, records)`` to every source.

        Returns the records, each with its ``source``.
        """
        found: list[dict[str, Any]] = []
        for original in self.files:
            text, records = rewrite(original, self.texts[original])
            self.update(original, text)
            found += [{**record, "source": original} for record in records]
        return found


def _qualify(
    name: str,
    units: Collection[str],
    programs: Mapping[str, str],
    elsewhere: str,
) -> str:
    """
    Write a routine's name as a pattern over qualified names.

    ``units`` are the first parts of such names (see ``collect_unit_names``). A
    name whose first part is one of them, or a glob, is taken as it is. Any
    other names its routine wherever it stands: ``stress`` and ``stress::face``
    become ``*::stress`` and ``*::stress::face``. The name of a main program
    becomes ``$program::box``. Where only a main program holds a routine of that
    name, the names are what the program calls them, such as
    ``$program::box::report`` (``programs``: the text of each program after its
    PROGRAM statement, by its name; ``elsewhere``: all other text).
    """
    first, separator, _ = name.lower().partition("::")
    if separator and (first in units or any(mark in first for mark in "*?[")):
        return name

    declared = re.compile(
        rf"(?im)^[ \t]*(?:[a-z]+[ \t]+)*(?:subroutine|function)[ \t]+{re.escape(first)}\b"
    )
    for program, body in programs.items():
        if first == program:
            return "$program::" + name
        if declared.search(body) and not declared.search(elsewhere):
            return f"$program::{program}::{name}"
    return "*::" + name


def _specialize_procedures(
    sources: _Sources,
    assumption: Assumption,
    constants: IntegerConstants,
    summaries: ChangeSummaries,
) -> None:
    """
    Give the routines of an assumption their specializations for its
    conditions, where ``summaries`` show that nothing they run changes what
    the conditions test.

    Raises ``ValueError`` for a name that does not name exactly one routine.
    """
    by_source: dict[Path, list[str]] = {}
    for name in assumption.procedures:
        # A pattern may name the routine, such as one for whichever module it
        # stands in, if it names one.
        named = Selected.make([name])
        found = [
            (original, scope.qualified)
            for original, text in sources.texts.items()
            if named.may_hold(text)
            for scope in named.select_from(parse_fortran(text))
        ]
        if len(found) != 1:
            raise ValueError(
                f"Assumed conditions need the name of one procedure: {name} names {len(found)}"
            )

        by_source.setdefault(found[0][0], []).append(found[0][1])

    for original, names in by_source.items():
        sources.update(
            original,
            specialize(
                sources.texts[original],
                names,
                assumption.conditions,
                constants,
                summaries,
            ),
        )


def _list_rewritten_spans(
    sources: _Sources,
    record: Mapping[str, Any],
    items: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    List the spans of ``items`` that hold a nest which one rewrite wrote.

    Such a span names the tag of the rewrite's ``record``.
    """
    lines = sources.texts[record["source"]].splitlines()
    return [
        item
        for item in items
        if item["procedure"] == record["procedure"]
        and record["tag"]
        in "\n".join(lines[item["first_line"] - 1 : item["last_line"]])
    ]


def _settle_reductions(
    package: dict[str, Any],
    lowered: Sequence[dict[str, Any]],
    chosen: Selected,
    sources: _Sources,
    host_nests: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """
    Keep a rewritten reduction's entries only where all its nests compiled;
    return the package without the rest.

    A rewritten reduction runs on the device only when all its nests compiled.
    Otherwise its original nest runs, a nest that does not compile like any
    other, and what the rewrite added is left out of the entries and the
    report. Where they compiled, the original nest runs only where they do
    not: it is host code for the audit, not a rejected nest, and
    ``host_nests`` gets it by the identity of the record. Each record of
    ``lowered`` is marked ``compiled``, or gets the ``reason`` it is not.
    """
    for record in lowered:
        if record["procedure"] not in chosen:
            continue

        own = [
            item
            for item in package["entries"]
            if _find_reduction(item["entry_nests"], lowered) is record
        ]
        record["compiled"] = sum(
            len(item["entry_nests"]["source_loop_spans"]) for item in own
        ) == record.get("nests", LOWERED_NESTS)
        original = _list_original_spans(sources, record, package["rejected"])
        if record["compiled"]:
            if original:
                host_nests[id(record)] = [
                    {**item, "source": str(sources.files[record["source"]])}
                    for item in original
                ]
                package = {
                    **package,
                    "rejected": [
                        item
                        for item in package["rejected"]
                        if item not in original
                    ],
                }
            continue

        mine = [
            item
            for item in _list_rewritten_spans(
                sources, record, package["rejected"]
            )
            if item not in original
        ]

        # A nest that was tried piece by piece says why at its outermost loop;
        # the pieces only add that they do not stand on their own.
        opened = [
            item
            for item in _list_rewritten_spans(
                sources, record, package.get("descended", ())
            )
            if item
            not in _list_original_spans(
                sources, record, package.get("descended", ())
            )
        ]
        record["reason"] = (
            "; ".join(sorted({item["reason"] for item in opened or mine}))
            or "its nests were not exported"
        )

        # The original nest stays with the host, for why its rewritten nests do
        # not compile.
        rejected = [
            {
                **item,
                "reason": "its sums in parts do not compile: "
                + record["reason"],
            }
            if item in original
            else item
            for item in package["rejected"]
            if item not in mine
        ]
        package = {
            **package,
            "entries": [item for item in package["entries"] if item not in own],
            "rejected": rejected,
            "descended": [
                item
                for item in package.get("descended", ())
                if item not in opened
            ],
        }
    return package


def _list_original_spans(
    sources: _Sources,
    record: Mapping[str, Any],
    items: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    List the spans of ``items`` that hold the original nest of a rewritten
    reduction.

    Such a span names the marker of the reduction's ``record``.
    """
    lines = sources.texts[record["source"]].splitlines()
    marker = write_original_marker(record["tag"])
    return [
        item
        for item in items
        if item["procedure"] == record["procedure"]
        and marker
        in "\n".join(lines[item["first_line"] - 1 : item["last_line"]])
    ]


def _find_reduction(
    entry: Mapping[str, Any], lowered: Iterable[dict[str, Any]]
) -> dict[str, Any] | None:
    """
    Find the rewritten nest that an exported entry belongs to.

    The names of the entry's dummy arguments (its ``parameters``) carry the tag
    of the nest. Returns None for an entry of no rewritten nest.
    """
    return next(
        (
            record
            for record in lowered
            if record["procedure"] == entry["procedure"]
            and any(
                parameter["name"].startswith(record["tag"])
                for parameter in entry["parameters"]
            )
        ),
        None,
    )


def _settle_array_statements(
    package: dict[str, Any],
    array_statements: Iterable[dict[str, Any]],
    chosen: Selected,
    sources: _Sources,
    host_nests: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """
    Take the nests of array assignments that did not compile out of the
    rejections; return the package.

    Such a nest stays in place and runs on the host, as the statement did: it
    is host code for the audit, not a rejected nest. Its record says so
    (``lowered`` is false, with the ``reason``), and ``host_nests`` gets the
    nests of each such record, by the record's identity.
    """
    for record in array_statements:
        if "tag" not in record or record["procedure"] not in chosen:
            continue

        mine = _list_rewritten_spans(sources, record, package["rejected"])
        if mine:
            record.update(
                lowered=False,
                reason="; ".join(sorted({item["reason"] for item in mine})),
            )
            host_nests[id(record)] = [
                {**item, "source": str(sources.files[record["source"]])}
                for item in mine
            ]
            package = {
                **package,
                "rejected": [
                    item for item in package["rejected"] if item not in mine
                ],
            }
    return package


class _GatherSwitch(NamedTuple):
    """The decision on a gather and where each alternative stands."""

    record: dict[str, Any]
    branches: SwitchBranches

    def find_idle_span(self) -> tuple[int, int]:
        """Return the lines of the branch that will not run."""
        return (
            self.branches.original
            if self.record["compiled"]
            else self.branches.rewritten
        )


class _SettledGathers(NamedTuple):
    """The active branches and the failed gathers to report on their pieces."""

    package: dict[str, Any]
    piece_failures: list[_GatherSwitch]


def _settle_gathers(
    package: dict[str, Any],
    gathered: Iterable[dict[str, Any]],
    sources: _Sources,
) -> _SettledGathers:
    """
    Keep the nest that reads gathered copies of lists where all of it
    compiled and no active entry writes a gathered field on the device, else
    the original nest beside it.

    The two stand in the branches of a switch (see
    ``compiler.resident.switches``), so only one of them runs.
    What the export found, also of the loops inside a nest, belongs to the
    branch whose lines it stands in.
    Mark each gather ``compiled`` or record its failure and give that reason
    to the rejected original nest. Return the package for the active branches
    and the gathers whose failures the summary should report on pieces.
    """
    switches: list[_GatherSwitch] = []
    for record in gathered:
        routine = record["procedure"]
        branches = find_switch_branches(
            sources.texts[record["source"]], record["tag"]
        )
        switches.append(_GatherSwitch(record, branches))
        failed = [
            item
            for key in ("rejected", "descended")
            for item in package.get(key, ())
            if _stands_in(item, routine, branches.rewritten)
        ]
        record["compiled"] = not failed and any(
            _stands_in(item["entry_nests"], routine, branches.rewritten)
            for item in package["entries"]
        )
        if not record["compiled"]:
            record["reason"] = (
                "the nest that reads gathered copies does not compile: "
                + (
                    "; ".join(sorted({item["reason"] for item in failed}))
                    or "it was not exported"
                )
            )

    # Turning a switch off can expose another writer in the original nest.
    changed = bool(switches)
    while changed:
        changed = False
        written_fields: set[str] = set()
        for entry in package["entries"]:
            entry_nests = entry["entry_nests"]
            if any(
                _stands_in(
                    entry_nests,
                    switch.record["procedure"],
                    switch.find_idle_span(),
                )
                for switch in switches
            ):
                continue

            written = set(entry_nests["written_resources"])
            for resource in entry_nests["resources"]:
                if resource["resource"] in written and "of" in resource:
                    written_fields.add(
                        resource.get("field_origin", resource["of"])
                    )

        for switch in switches:
            record = switch.record
            if not record["compiled"]:
                continue

            overlap = sorted(
                {
                    field.split("::")[-1]
                    for field in record["fields"]
                    for written in written_fields
                    if _is_same_field(field, written)
                }
            )
            if overlap:
                record["compiled"] = False
                record["reason"] = (
                    "an entry writes a gathered field on the device: "
                    + ", ".join(overlap)
                )
                changed = True

    piece_failures = []
    for switch in switches:
        routine = switch.record["procedure"]
        idle = switch.find_idle_span()

        if not switch.record["compiled"]:
            rejected = _give_original_reason(package["rejected"], switch)
            if rejected is None:
                piece_failures.append(switch)
            else:
                package = {**package, "rejected": rejected}

        package = {
            **package,
            **{
                key: [
                    item
                    for item in package[key]
                    if not _stands_in(
                        item.get("entry_nests", item), routine, idle
                    )
                ]
                for key in (
                    "entries",
                    "rejected",
                    "descended",
                    "host_statements",
                )
                if key in package
            },
        }
    return _SettledGathers(package, piece_failures)


def _give_original_reason(
    rejected: Sequence[dict[str, Any]], switch: _GatherSwitch
) -> list[dict[str, Any]] | None:
    """
    Give the gather's reason to the original nest in the rejections.

    The branch ends with the nest (see ``write_switch_construct``), and the
    loops inside it end before it. Return None if no rejection covers it.
    """
    original = switch.branches.original
    nest = min(
        (
            item
            for item in rejected
            if _stands_in(item, switch.record["procedure"], original)
            and item["last_line"] == original[1]
        ),
        key=lambda item: item["first_line"],
        default=None,
    )
    if nest is None:
        return None

    return [
        {**item, "reason": switch.record["reason"]} if item is nest else item
        for item in rejected
    ]


def _report_piece(
    item: dict[str, Any], failures: Sequence[_GatherSwitch]
) -> dict[str, Any]:
    """Append the gather failure to a List choice only in the summary."""
    if isinstance(item.get("reason"), ListChoiceReason):
        for switch in failures:
            if _stands_in(
                item, switch.record["procedure"], switch.branches.original
            ):
                reason = f"{item['reason']} ({switch.record['reason']})"
                return {**item, "reason": reason}
    return item


def _is_same_field(gathered: str, written: str) -> bool:
    """
    Tell whether a gathered field, ``module::type%field``, may be the one an
    entry writes: ``module::type%field`` or ``type%field``.

    A side that names no module of the type (a type a main program or a
    routine declares, ``$program::point%n`` or ``::point%n``) matches by the
    type's name alone.
    """
    gathered_module, _, gathered_field = gathered.rpartition("::")
    written_module, _, written_field = written.rpartition("::")
    return gathered_field == written_field and (
        gathered_module == written_module
        or not gathered_module.isidentifier()
        or not written_module.isidentifier()
    )


def _stands_in(
    item: Mapping[str, Any], routine: str, span: tuple[int, int]
) -> bool:
    """
    Tell whether what the export found of the routine ``routine`` stands
    within the first and last lines of ``span``.
    """
    first, last = span
    return (
        item["procedure"] == routine
        and first <= item["first_line"]
        and item["last_line"] <= last
    )


def _compile(
    selected: Selected,
    extracted: Mapping[str, Any],
    directory: Path,
    *,
    host_threads: int,
    pool: ProcessPoolExecutor | None,
) -> dict[str, Any]:
    """
    Compile the entries of the selected routines (see
    ``compile_resident_entries``).
    """
    group = {
        **extracted,
        "entries": [
            item
            for item in extracted["entries"]
            if item["procedure"] in selected
        ],
        "rejected": [
            item
            for item in extracted["rejected"]
            if item["procedure"] in selected
        ],
    }

    def expand(entry_nests: Mapping[str, Any]) -> Mapping[str, Any]:
        """
        Export the nests of an entry that did not compile, each as an entry of
        its own.
        """
        return extracted["retry"](
            entry_nests["procedure"],
            entry_nests["first_line"],
            entry_nests["last_line"],
        )

    return compile_resident_entries(
        group,
        directory / ENTRIES,
        host_threads=host_threads,
        expand=expand,
        pool=pool,
    )


def _count_nests(package: Mapping[str, Any]) -> int:
    """Count the source nests that the entries of a package cover."""
    return sum(
        len(item["entry_nests"]["source_loop_spans"])
        for item in package["entries"]
    )


def _summarize(
    package: Mapping[str, Any], piece_failures: Sequence[_GatherSwitch]
) -> SelectionSummary:
    """Summarize what the selection compiled."""
    summary: SelectionSummary
    summary = {
        "entries": len(package["entries"]),
        "nests": _count_nests(package),
        "rejected": [
            _report_piece(item, piece_failures) for item in package["rejected"]
        ],
    }
    if package.get("descended"):
        # Loops the host runs around entries: each did not compile as a nest of
        # its own.
        summary["descended"] = package["descended"]
    return summary


@dataclass(frozen=True)
class PassRecords:
    """
    What each pass over the text of the sources did (see ``prepare`` for what a
    record says).
    """

    inlined: list[InlineRecord]
    associations: list[dict[str, Any]]
    automatic: list[dict[str, Any]]
    private_arrays: list[dict[str, Any]]
    strips: list[dict[str, Any]]
    helpers: list[dict[str, Any]]
    gathered_lists: list[dict[str, Any]]
    constant_arrays: list[dict[str, Any]]
    section_operations: list[dict[str, Any]]
    array_statements: list[dict[str, Any]]
    element_accumulators: list[dict[str, Any]]
    iteration_sums: list[dict[str, Any]]
    element_sums: list[dict[str, Any]]
    scattered_sums: list[dict[str, Any]]
    reductions: list[dict[str, Any]]


def rewrite_sources(
    sources: _Sources, selection: Selection
) -> tuple[PassRecords, Selection]:
    """
    Run the passes that write the selected routines in a form whose nests
    can be exported.

    Returns their records, and the selection with the routines the passes added
    to it: the versions of selected routines for calls that leave out optional
    arguments or hand elements.
    """
    selected = selection.selected
    constants = collect_integer_constants(sources.texts.values())

    # Calls are replaced first, so that assumed conditions also fold what the
    # calls brought in.
    inlined: list[InlineRecord] = []
    for original in list(sources.files):
        text, records = inline_calls(
            sources.texts[original],
            selected.patterns,
            selection.inline,
            constants,
            sources.list_others(original),
        )
        sources.update(original, text)
        inlined += records

    # Specialization changes nothing that a summary counts.
    # Summaries hold for each assumption and calls in private array loops.
    summaries = summarize_changes(
        sources.texts.values(), selection.outside_code
    )
    for assumption in selection.assumptions:
        _specialize_procedures(sources, assumption, constants, summaries)

    # An associate name in a loop is the variable it stands for, so that the
    # loop's nests can name it.
    associations = sources.rewrite_each(
        lambda original, text: expand_associations(
            text, selected, sources.list_others(original)
        )
    )

    # An automatic array that a loop uses lives from call to call, so that an
    # entry can bind it.
    automatic = sources.rewrite_each(
        lambda _original, text: keep_automatic_arrays(text, selected, constants)
    )

    # A private array of run-time size gets elements for each iteration of the
    # loops it is private to.
    private_arrays = sources.rewrite_each(
        lambda _original, text: expand_private_arrays(
            text, selected, summaries=summaries
        )
    )

    # One that could get none, a scratch array of a nest written for a cache, is
    # read as what defines it, and the nest's loops over strips and over a
    # strip's points become loops over the points.
    forwarded = sources.rewrite_each(
        lambda original, text: forward_scratch_arrays(
            text, selected, sources.list_others(original)
        )
    )

    # Report successful forwarding.
    # If both passes refuse, keep the reason the array could not be expanded.
    scratch = {
        (record["procedure"], record["array"]): record for record in forwarded
    }
    kept = []
    for record in private_arrays:
        key = (record["procedure"], record["array"])
        if "reason" not in record or key not in scratch:
            kept.append(record)
        elif "reason" in scratch[key]:
            scratch[key] = record

    private_arrays = kept + list(scratch.values())

    strips = sources.rewrite_each(
        lambda original, text: join_strips(
            text, selected, sources.list_others(original)
        )
    )

    # What the selected routines call is written in a form their nests can
    # take in.
    helpers = sources.rewrite_across(
        lambda texts: prepare_helpers_across(texts, selected)
    )

    # A call that leaves out optional arguments, or hands an element, now calls
    # a version of its routine.
    # The version of a selected routine is selected with it: its nests are
    # those of the routine, and become entries too.
    selection = replace(
        selection,
        procedures=(
            *selection.procedures,
            *sorted(
                {
                    record["callee"].rsplit("::", 1)[0]
                    + "::"
                    + record["version"]
                    for record in helpers
                    if "version" in record and record["callee"] in selected
                }
            ),
        ),
    )
    selected = selection.selected

    # A nest that goes from element to element of a table reads gathered
    # copies of the lists the elements hold, also through a Helper of another
    # source.
    gathered_lists = sources.rewrite_across(
        lambda texts: gather_lists(texts, selected)
    )

    # An array that every assignment gives one constant is read as the constant:
    # a version without an optional argument is left with such an array where
    # the argument would have refined a default.
    constant_arrays = sources.rewrite_each(
        lambda original, text: fold_constant_arrays(
            text, selected, sources.list_others(original)
        )
    )

    # In a nest, the array operations of run-time extent become the loops they
    # stand for.
    section_operations = sources.rewrite_each(
        lambda original, text: lower_section_operations(
            text, selected, sources.list_others(original)
        )
    )

    # Array assignments outside loops become the nests they stand for.
    # One of the kept automatic arrays has the shape its declaration gives it.
    shaped = {(record["procedure"], record["array"]) for record in automatic}
    array_statements = sources.rewrite_each(
        lambda original, text: lower_array_statements(
            text, selected, sources.list_others(original), shaped
        )
    )

    # A loop each of whose iterations sums the terms of a nest into a scalar
    # keeps the sums of all its iterations in an array, so that the device can
    # sum them in parts like the sums below.
    # A nest that accumulates into an element that its loops do not choose
    # accumulates in a scalar instead.
    element_accumulators = sources.rewrite_each(
        lambda original, text: lower_element_accumulators(
            text, selected, sources.list_others(original)
        )
    )

    # Sums of reals are taken where the source or the description leaves their
    # order free.
    unordered = selection.reorder_sums
    iteration_sums = sources.rewrite_each(
        lambda original, text: lower_iteration_sums(
            text,
            selected,
            unordered=unordered,
            sources=sources.list_others(original),
        )
    )

    # A nest that sums into elements of an array, in an order the source left
    # free, sums one iteration of its outer loops at a time first, so that only
    # its innermost loop is left to run inside each parallel iteration.
    element_sums = sources.rewrite_each(
        lambda original, text: lower_element_sums(
            text,
            selected,
            unordered=unordered,
            sources=sources.list_others(original),
        )
    )

    # A nest that sums into elements that its own values choose, in an order the
    # source left free, sums into a copy of the arrays for each of many slots
    # first, so that the slots can run at once.
    scattered_sums = sources.rewrite_each(
        lambda original, text: lower_scattered_sums(
            text,
            selected,
            unordered=unordered,
            sources=sources.list_others(original),
        )
    )

    # Nests that only accumulate scalars get a form whose partial results the
    # device can store.
    reductions = sources.rewrite_each(
        lambda original, text: lower_reductions(
            text,
            selected,
            unordered=unordered,
            sources=sources.list_others(original),
        )
    )
    return PassRecords(
        inlined,
        associations,
        automatic,
        private_arrays,
        strips,
        helpers,
        gathered_lists,
        constant_arrays,
        section_operations,
        array_statements,
        element_accumulators,
        iteration_sums,
        element_sums,
        scattered_sums,
        reductions,
    ), selection


def _make_report_records(
    records: Iterable[Mapping[str, Any]], keys: Collection[str]
) -> list[dict[str, Any]]:
    """
    Make the records for the report from those of a pass.

    They are without the keys that only the preparation uses, and have their
    source as text.
    """
    return [
        {
            key: str(value) if key == "source" else value
            for key, value in record.items()
            if key not in keys
        }
        for record in records
    ]


def prepare(
    project: ResidentProject,
    directory: Path,
    *,
    fortran: str,
    host_threads: int = 4,
    jobs: int = 1,
) -> PreparedProject:
    """
    Write the resident variant of the application's sources into ``directory``.

    The directory must not exist. The entries are compiled ``jobs`` at a time,
    which changes nothing of what is written.

    Returns, and writes as ``prepared.json``:

    - ``sources``: one record per project source with the ``original`` file and
      the ``resident`` file the resident build compiles in its place (the
      original itself when nothing changed), followed by the sources an edit
      added, whose ``original`` is None;
    - ``entries``: the directories of the compiled entries;
    - ``selection``: what the selection compiled;
    - ``audit``: the host statements that touch bound arrays (see ``audit``);
    - ``inlined``: the calls the selection asked to replace by the callee's
      statements, each ``inlined`` or with the ``reason`` it stays a call;
    - ``helpers``: the rewrites of the routines the selected ones call (see
      ``compiler.resident.helpers``);
    - ``section_operations``: the statements of nests whose array operations of
      run-time extent became loops, or the ``reason`` they stay (see
      ``lower_section_operations``);
    - ``array_statements``: the array assignments outside loops in the selected
      routines, each ``lowered`` to its nest or with the ``reason`` it
      stays host code (see ``compiler.resident.array_statements``);
    - ``reductions``: the nests that only accumulate scalars, each with
      ``compiled`` or the ``reason`` it stays on the host (see
      ``compiler.resident.reductions``), with ``element_accumulators``,
      ``iteration_sums``, ``element_sums`` and ``scattered_sums``, the nests
      those passes wrote before;
    - ``private_arrays``: the arrays of run-time size that a loop's OpenMP
      directive made private, each ``expanded`` over the loops of a nest (see
      ``compiler.resident.private_arrays``), ``forwarded`` to where it is read
      (see ``compiler.resident.cache_forms``) or with the ``reason`` it stays as
      it is;
    - ``gathered_lists``: the nests that read the lists of the elements of a
      table where they choose the element, each with the ``lists`` it reads
      gathered copies of and whether that nest ``compiled``, and with the
      ``reason`` it reads them as they are where it does not (see
      ``compiler.resident.list_gathers``);
    - ``constant_arrays``: the arrays that every assignment gives one constant,
      each read as that ``constant`` or with the ``reason`` it stays (see
      ``compiler.resident.constant_arrays``);
    - ``strips``: the nests whose loops over strips were joined with the loops
      over a strip's points (see ``compiler.resident.cache_forms``);
    - ``automatic``: the automatic arrays that now live from call to call (see
      ``storage.keep_automatic_arrays``);
    - ``temporaries``: the arrays a selected routine allocates and deallocates
      in each call, whose storage the domain lends instead (see
      ``storage.lend_storage``);
    - ``copies``: the calls that would hand a routine that sees to its arrays a
      copy, each with the test of contiguity it runs and the temporaries it
      manages otherwise, or the end of the stay on the device before it (see
      ``compiler.resident.copies``).
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)

    project = _qualify_selection(project)
    if project.selection.reach:
        project = _select_reached(
            project, directory, fortran=fortran, jobs=jobs
        )
    sources = _configure(project, directory, fortran=fortran, jobs=jobs)

    edited: dict[Path, str] = {}
    added: dict[str, str] = {}
    if project.edit is not None:
        # An edit whose place is not in the sources fails here, not once every
        # entry has been compiled.
        # The edit itself is made to the texts as they come out of the
        # preparation.
        edited, added = _apply_edit(project.edit, sources.texts)

    # Host code that runs while a stay is open is looked at, wherever the source
    # or the edit opens it.
    stays = find_stay_holders(
        [*{**sources.texts, **edited}.values(), *added.values()]
    )

    passes, selection = rewrite_sources(sources, project.selection)
    selected = selection.selected
    lowered = [record for record in passes.reductions if "tag" in record]
    gathered = [record for record in passes.gathered_lists if "tag" in record]

    extracted = export_resident_entries(
        list(sources.files.values()),
        selected.patterns,
        directory / EXTRACTED,
        follow=project.follow,
        stays=stays,
    )
    followed: list[str] = extracted["followed"]

    # The nests of the array assignments that stay on the host, by the identity
    # of the assignment's record.
    host_nests: dict[int, list[dict[str, Any]]] = {}
    with make_compiling_pool(jobs) or nullcontext() as pool:
        package = _compile(
            selected, extracted, directory, host_threads=host_threads, pool=pool
        )
        package = _settle_reductions(
            package, lowered, selected, sources, host_nests
        )
        package = _settle_array_statements(
            package, passes.array_statements, selected, sources, host_nests
        )
        package, piece_failures = _settle_gathers(package, gathered, sources)
        if _count_nests(package) < selection.minimum_nests:
            raise ValueError(
                f"Entries cover {_count_nests(package)} loop nests; at least {selection.minimum_nests} are required"
            )

        # What the selected routines call is host code that is looked at where
        # it stands.
        # Where the selection leaves its rejected nests exactly as they are,
        # they are no host code that is judged.
        host = _find_host_access(
            extracted,
            [
                package
                if selection.native_rejections
                else {**package, "rejected": []}
            ],
            selected.extend_with(followed),
            passes.array_statements,
            lowered,
            host_nests,
            sources,
            gathered=gathered,
        )

        spliced = splice_resident_entries(
            host.packages,
            directory / SPLICED,
            native=project.native,
            host=host.accessed,
            kept=host.kept,
        )
        texts, touched, added = _build_final_texts(
            project,
            sources,
            spliced,
            host.temporaries,
            [*lowered, *gathered],
            gathered=gathered,
        )

        # What stands in for the copies that calls would hand routines that see
        # to their arrays, written as the sources are written out: whether an
        # array is a target shows there.
        copies = CopyWriter(sources.files, extracted["copies"], host.findings)
        records, directives = _write_sources(
            project, directory / SOURCES, texts, touched, added, pool, copies
        )

    summary = _summarize(
        host.packages[0] if selection.native_rejections else package,
        piece_failures,
    )
    result: PreparedProject
    result = {
        "version": 1,
        "kind": "resident_application",
        "defines": list(project.defines),
        "sources": records,
        "entries": [
            item["directory"]
            for package in host.packages
            for item in package["entries"]
        ],
        "selection": summary,
        "directives": directives,
        "audit": copies.audit,
        "inlined": passes.inlined,
        "associations": _make_report_records(passes.associations, ()),
        "helpers": _make_report_records(passes.helpers, ()),
        "section_operations": _make_report_records(
            passes.section_operations, ()
        ),
        "array_statements": _make_report_records(
            passes.array_statements, {"tag", "arrays", "text"}
        ),
        "reductions": _make_report_records(passes.reductions, {"tag"}),
        "element_sums": _make_report_records(passes.element_sums, ()),
        "scattered_sums": _make_report_records(passes.scattered_sums, ()),
        "iteration_sums": _make_report_records(passes.iteration_sums, ()),
        "element_accumulators": _make_report_records(
            passes.element_accumulators, ()
        ),
        "private_arrays": _make_report_records(passes.private_arrays, ()),
        "constant_arrays": _make_report_records(passes.constant_arrays, ()),
        "gathered_lists": _make_report_records(
            passes.gathered_lists, {"tag", "fields", "tables"}
        ),
        "strips": _make_report_records(passes.strips, ()),
        "automatic": _make_report_records(passes.automatic, ()),
        "followed": followed,
        "temporaries": [
            {"procedure": item["procedure"], "name": item["name"]}
            for item in host.temporaries
        ],
        "copies": copies.records,
    }
    write_record(directory / PACKAGES, host.packages)
    write_record(directory / PREPARED, result)
    return result


def _qualify_selection(project: ResidentProject) -> ResidentProject:
    """
    Write the names of a project's selection as the patterns over qualified
    names they stand for.

    Returns the project with that selection.
    """
    units: set[str] = set()
    programs: dict[str, str] = {}
    elsewhere: list[str] = []
    for source in project.sources:
        text = source.read_text(errors="replace")
        units |= collect_unit_names(text)
        program = re.search(r"(?im)^[ \t]*program[ \t]+([a-z_]\w*)", text)
        if program is not None:
            programs[program.group(1).lower()] = text[program.end() :]
        elsewhere.append(text if program is None else text[: program.start()])
    outside = "\n".join(elsewhere)

    def qualify_all(names: Iterable[str]) -> tuple[str, ...]:
        return tuple(_qualify(name, units, programs, outside) for name in names)

    selection = project.selection
    return replace(
        project,
        selection=replace(
            selection,
            procedures=qualify_all(selection.procedures),
            inline=qualify_all(selection.inline),
            assumptions=tuple(
                replace(item, procedures=qualify_all(item.procedures))
                for item in selection.assumptions
            ),
            reach=qualify_all(selection.reach),
            reorder_sums=qualify_all(selection.reorder_sums),
        ),
    )


def _select_reached(
    project: ResidentProject, directory: Path, *, fortran: str, jobs: int
) -> ResidentProject:
    """
    Select the routines that a project's selection reaches from, and all that
    the selection reaches.

    Returns the project with them selected. What it reaches is found in the
    sources configured with those routines selected, as their passes see them.
    """
    selection = project.selection
    roots = replace(
        project,
        selection=replace(
            selection,
            procedures=(*selection.procedures, *selection.reach),
            reach=(),
        ),
    )
    sources = _configure(roots, directory / REACH, fortran=fortran, jobs=jobs)
    reached = list_reached_procedures(
        list(sources.files.values()), roots.selection.selected.patterns
    )
    return replace(
        roots,
        selection=replace(
            roots.selection, procedures=(*roots.selection.procedures, *reached)
        ),
    )


def _configure(
    project: ResidentProject, directory: Path, *, fortran: str, jobs: int
) -> _Sources:
    """
    Preprocess the project's sources and apply the rewrites that the project
    names.
    """
    configured = configure_sources(
        project.sources,
        project.selection.selected,
        directory / CONFIGURED,
        fortran=fortran,
        defines=project.defines,
        include=project.include,
        jobs=jobs,
    )
    originals = [
        Path(item["original"]["path"]) for item in configured["sources"]
    ]
    rewrites = {
        path.resolve(): functions
        for path, functions in project.rewrites.items()
    }
    unknown = set(rewrites) - set(originals)
    if unknown:
        raise ValueError(
            "Rewrites name files that are not project sources: "
            + ", ".join(sorted(map(str, unknown)))
        )

    sources = _Sources(
        directory,
        (
            (original, Path(item["prepared"]["path"]))
            for item, original in zip(
                configured["sources"], originals, strict=True
            )
        ),
    )

    for original in originals:
        text = sources.texts[original]
        for rewrite in rewrites.get(original, ()):
            text = rewrite(text)
        sources.update(original, text)

    _refuse_modules_held_twice(sources.texts)
    return sources


def _refuse_modules_held_twice(texts: Mapping[Path, str]) -> None:
    """
    Refuse sources that hold one module twice: the passes assume one source
    per module (see ``resolver.Resolver``).

    Raises ``ValueError`` naming the module and the sources.
    """
    holding = map_held_modules(texts)
    for module, held in holding.items():
        if len(held) > 1:
            raise ValueError(
                f"module {module} is held by {', '.join(map(str, held))}: "
                "the sources may hold each module once"
            )


class _FinalTexts(NamedTuple):
    """What ``_build_final_texts`` returns."""

    # The text of each source with the entry calls in place, by original path.
    texts: dict[Path, str]

    # The sources that a pass, the entry calls, the lent storage or the edit
    # changed.
    touched: set[Path]

    # The sources that the project's edit adds, by plain file name.
    added: dict[str, str]


def _build_final_texts(
    project: ResidentProject,
    sources: _Sources,
    spliced: Mapping[str, Any],
    temporaries: Iterable[Mapping[str, Any]],
    switched: Iterable[Mapping[str, Any]],
    *,
    gathered: Iterable[Mapping[str, Any]] = (),
) -> _FinalTexts:
    """
    Build the text of each source with the entry calls in place.

    The texts take the spliced sources, lend the storage of the temporaries,
    turn off the switch of each rewrite that did not compile (see
    ``compiler.resident.switches``), and get the project's edit.
    """
    replaced = {
        item["original"]["path"]: Path(item["replacement"]["path"])
        for item in spliced["sources"]
    }
    texts: dict[Path, str] = {}
    touched = set(sources.changed)
    for original in sources.files:
        before = str(sources.files[original].resolve())
        texts[original] = (
            replaced[before].read_text()
            if before in replaced
            else sources.texts[original]
        )
        if before in replaced:
            touched.add(original)

    by_source: dict[str, dict[str, list[str]]] = {}
    for item in temporaries:
        by_source.setdefault(item["source"], {}).setdefault(
            item["procedure"], []
        ).append(item["name"])

    for original in sources.files:
        names = by_source.get(
            str(sources.files[original].resolve())
        ) or by_source.get(str(sources.files[original]))
        if names:
            texts[original] = lend_storage(texts[original], names)
            touched.add(original)

    for record in switched:
        if not record.get("compiled"):
            # Its original nest runs instead, as host code.
            if texts[record["source"]].count(write_switch(record["tag"])) != 1:
                raise ValueError(
                    "Lost the switch of the rewritten nest in "
                    + record["procedure"]
                )

            texts[record["source"]] = texts[record["source"]].replace(
                write_switch(record["tag"]),
                write_switch(record["tag"], compiled=False),
            )

    gathers_by_source: dict[Path, list[Mapping[str, Any]]] = {}
    for record in gathered:
        if record.get("compiled"):
            gathers_by_source.setdefault(record["source"], []).append(record)

    for source_path, records in gathers_by_source.items():
        updated = guard_list_gathers(texts[source_path], records)
        if updated != texts[source_path]:
            texts[source_path] = updated
            touched.add(source_path)

    added: dict[str, str] = {}
    if project.edit is not None:
        changed, added = _apply_edit(project.edit, texts)
        touched.update(
            key for key, text in changed.items() if text != texts[key]
        )
        texts.update(changed)
    return _FinalTexts(texts, touched, added)


def _apply_edit(
    edit: Callable[[dict[Path, str]], EditedTexts], texts: Mapping[Path, str]
) -> tuple[dict[Path, str], dict[str, str]]:
    """
    Apply a project's edit to the texts.

    Returns what it makes of them: the sources it changes, and those it adds by
    file name.
    """
    changed: dict[Path, str] = {}
    added: dict[str, str] = {}
    for key, text in edit(dict(texts)).items():
        if key in texts:
            changed[Path(key)] = text
        elif Path(key).name != str(key):
            raise ValueError(
                "An edit may add sources only under a plain file name: "
                + str(key)
            )
        else:
            added[str(key)] = text
    return changed, added


class _HostAccess(NamedTuple):
    """What ``_host_access`` finds."""

    # The temporary arrays whose storage the domain lends.
    temporaries: list[dict[str, Any]]

    findings: list[AuditFinding]

    # The host code that gets access generated around it.
    accessed: list[dict[str, Any]]

    # The packages, with what each nest that stays on the host needs.
    packages: list[dict[str, Any]]

    # The arrays that entries may keep on the device (see ``HostAudit``).
    kept: set[str]


def _list_host_names(items: Iterable[Mapping[str, Any]]) -> list[str]:
    """
    List the names of arrays as host code names them.

    A module array that it reaches through a call goes by the name its module
    gives it.
    """
    return [
        item["use"][1] + item["name"][len(item["name"].split("%", 1)[0]) :]
        if item.get("use")
        else item["name"]
        for item in items
    ]


def _judge_nest(nest: dict[str, Any], judge: HostAudit) -> dict[str, Any]:
    """
    Judge a nest that stays on the host.

    Returns it with the arrays it needs and whether the values leave the device
    for it. A nest that lists no arrays is returned as it is.
    """
    if "arrays" not in nest:
        return nest

    need = judge.find_need(nest)
    return {
        **nest,
        "arrays": need.records if need else [],
        "leave": bool(need and need.access == LEAVE),
        "publish": bool(need and need.access == PUBLISH),
    }


def _find_host_access(
    extracted: Mapping[str, Any],
    packages: Sequence[dict[str, Any]],
    watched: Selected,
    array_statements: Iterable[dict[str, Any]],
    reductions: Iterable[dict[str, Any]],
    host_nests: Mapping[int, list[dict[str, Any]]],
    sources: _Sources,
    *,
    gathered: Iterable[Mapping[str, Any]] = (),
) -> _HostAccess:
    """
    Find the access that the host code of the watched routines needs.

    It judges what gets access generated around it, and which kind.
    ``host_nests`` are the nests of the array assignments that stay on the host
    (see ``_settle_array_statements``) and the original nests of the rewritten
    reductions whose nests compiled (see ``_settle_reductions``).
    """
    # Temporary arrays of the selected routines that entries keep on the device:
    # the domain lends their storage, so their ALLOCATE and DEALLOCATE are no
    # host statements that need anything.
    resources = {
        resource["resource"]
        for package in packages
        for item in package["entries"]
        for resource in item["entry_nests"]["resources"]
        if resource["rank"]
    }
    temporaries = [
        item
        for item in extracted.get("temporaries", ())
        if item["resource"] in resources
    ]
    lent = {
        (item["source"], *span)
        for item in temporaries
        for key in ("allocate", "deallocate")
        for span in item[key]
    }

    # Host statements in the body of a loop count where the host runs the loop,
    # not where it is an entry.
    reached = [
        item
        for item in extracted["host_statements"]
        if not item.get("alternative_of")
    ]
    reached += [
        item
        for package in packages
        for item in package.get("host_statements", ())
    ]
    reached = [
        item
        for item in reached
        if (item["source"], item["first_line"], item["last_line"]) not in lent
    ]

    judge = HostAudit(extracted, packages, watched, gathered=gathered)
    audited = judge.list_findings(reached)
    findings = [finding for finding, _statement in audited]

    # A nest that stays on the host is host code like any statement, and is
    # judged the same way.
    # So are the statements of an entry, for where the entry does not run them:
    # they get what they need then.
    judged = [
        {
            **package,
            "entries": [
                {
                    **item,
                    "entry_nests": {
                        **item["entry_nests"],
                        "fallback": _judge_nest(
                            dict(item["entry_nests"].get("host_code", {})),
                            judge,
                        ),
                    },
                }
                for item in package["entries"]
            ],
            "rejected": [
                _judge_nest(nest, judge) for nest in package["rejected"]
            ],
        }
        for package in packages
    ]

    # Each of them gets the **Host access** it needs generated around it.
    accessed = [
        {
            **statement,
            "leave": finding["access"] == LEAVE,
            "publish": finding["access"] == PUBLISH,
        }
        for finding, statement in audited
    ]

    for record in array_statements:
        # The nests of an array assignment that stay on the host are host code
        # like the statement: a dummy argument among its arrays may be
        # associated with one an entry elsewhere binds under another name.
        nests = (
            [
                _judge_nest(nest, judge)
                for nest in host_nests.get(id(record), ())
            ]
            if record.get("lowered") is False
            else []
        )
        needing = [
            nest
            for nest in nests
            if nest["arrays"] or nest["leave"] or nest["publish"]
        ]
        if needing:
            access = (
                LEAVE
                if any(nest["leave"] for nest in needing)
                else PUBLISH
                if any(nest["publish"] for nest in needing)
                else ARRAYS
            )

            # The same finding, with the same id, that the statement gives where
            # it is not rewritten.
            findings.append(
                {
                    "id": make_host_statement_id(
                        record["procedure"], record["text"]
                    ),
                    "procedure": record["procedure"],
                    "source": str(sources.files[record["source"]]),
                    "first_line": record["line"],
                    "last_line": record["line"],
                    "arrays": sorted(
                        {
                            item["name"]
                            for nest in needing
                            for item in nest["arrays"]
                        }
                    ),
                    "calls": [],
                    "text": record["text"],
                    "access": access,
                }
            )
            accessed += needing

    for record in reductions:
        # The original nest of a reduction runs where its rewritten nests do
        # not, as host code: no finding of the audit, since it does not run
        # while they do.
        nests = [
            _judge_nest(nest, judge) for nest in host_nests.get(id(record), ())
        ]
        accessed += [
            nest
            for nest in nests
            if nest["arrays"] or nest["leave"] or nest["publish"]
        ]
    return _HostAccess(temporaries, findings, accessed, judged, judge.bound)


def _make_addressable(arguments: tuple[str, bool]) -> str:
    """
    Apply ``make_arrays_addressable`` to a text.

    ``arguments`` are the text and whether its own arrays are bound: one value,
    for a pool of processes.
    """
    text, own = arguments
    return make_arrays_addressable(text, own=own)


def _write_sources(
    project: ResidentProject,
    output: Path,
    texts: Mapping[Path, str],
    touched: Collection[Path],
    added: Mapping[str, str],
    pool: ProcessPoolExecutor | None,
    finish: Callable[[Path, str], str],
) -> tuple[list[ResidentSource], int]:
    """
    Write each changed source into ``output``.

    Before that it expands the directives, adds TARGET where bindings need it,
    and has ``finish`` write the calls that copies would be handed to anew
    (``finish`` gets a source's original path and its text).

    Returns one record per source and the number of directives expanded. Each
    text is parsed for its arrays, in the processes of ``pool`` where there is
    one.
    """
    bindable_sources = (
        None
        if project.addressable is None
        else {
            item if isinstance(item, str) else item.resolve()
            for item in project.addressable
        }
    )
    output.mkdir()
    records: list[ResidentSource] = []
    directives, names = 0, set(added)
    expanded = {
        original: expand_directives(text, origin=original.stem.lower())
        for original, text in texts.items()
    }

    # Every source's dummy arrays get the attribute; the arrays of its own only
    # where they are bound.
    tasks = [
        (
            text,
            bindable_sources is None
            or original in bindable_sources
            or original.name in bindable_sources,
        )
        for original, (text, _directives) in expanded.items()
    ]
    bindable = list(
        pool.map(_make_addressable, tasks)
        if pool is not None
        else map(_make_addressable, tasks)
    )

    for (original, (text, found)), bound in zip(
        expanded.items(), bindable, strict=True
    ):
        bound = finish(original, bound)
        directives += len(found)
        changed = original in touched or bool(found) or bound != text
        resident = original
        if changed:
            name = original.name
            if name in names:
                name = make_distinct_name(original)
            names.add(name)
            resident = output / name
            resident.write_text(bound)
        records.append(
            {
                "original": str(original),
                "resident": str(resident),
                "changed": changed,
            }
        )

    for name, text in added.items():
        text, found = expand_directives(text, origin=Path(name).stem.lower())
        directives += len(found)
        (output / name).write_text(text)
        records.append(
            {"original": None, "resident": str(output / name), "changed": True}
        )
    return records, directives
