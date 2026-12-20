"""
What a preparation yields, so that two preparations can be compared.

An application's sources change under its description, and so does the compiler.
A change may leave every edit in place and every selected routine selected, and
still cost what the description was written for: a nest that no longer
compiles stays on the host, one that compiles may run fewer of its loops at
once, and a host statement that newly reaches entries ends the stay on the
device wherever it runs. None of these stops a build, and the results stay
right.

``compute_yield`` says what a preparation made of the selected routines, in
terms that do not depend on where the sources are, on their line numbers or on
the module a routine stands in. Every preparation writes it down; ``compare``
tells what one has worse or better than another, such as the one made before the
sources or the compiler changed.

Two preparations can match in every count and still cover other **Nests**:
``compare_entries`` tells which **Entries** one has that the other does not.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple, NotRequired, TypedDict

from compiler.resident.editing import Prefix
from compiler.resident.project import PACKAGES, PREPARED

# Where the application writes the selection and **Host accesses**.
RESIDENT = "resident"
HOST_ACCESSES = "host-accesses.json"


class Yield(TypedDict):
    """What a preparation made of the selected routines."""

    # Source nests that entries cover, by routine.
    compiled: dict[str, int]

    # Nests that stay on the host, by routine.
    host: dict[str, int]

    # Sequential loops of entries, by routine.
    sequential: dict[str, int]

    # Host statements that take arrays from the device where they run, by
    # routine, excluding generated gather routines.
    accesses: dict[str, int]

    # Host statements of generated gather routines that take arrays from the
    # device, by owning routine.
    # Absent in records written by older compilers (see ``normalize_yield``).
    gather_accesses: NotRequired[dict[str, int]]

    # Host code that ends the stay on the device where it runs, as
    # ``procedure: statement``.
    leaves: list[str]

    # Host code that brings every value back first.
    publishes: list[str]


# What stands for a nest that stays on the host, which has no one statement
# to show.
_NEST = "(a loop nest)"

# Matches a generated gather routine name after dropping its module prefix:
# ``<owner>::fort_gath1`` or ``<owner>::fort_gath1_count``.
_GATHER_ROUTINE = re.compile(
    rf"^(.+)::{re.escape(Prefix.GATHER)}\d+(?:_count)?\Z"
)


class _NormalizedAccesses(NamedTuple):
    """Regular and gather host access counts separated by owning routine."""

    accesses: dict[str, int]
    gather_accesses: dict[str, int]


class Comparison(NamedTuple):
    """What one preparation yields worse or better than another, and notes."""

    worse: list[str]
    better: list[str]
    gather_costs: list[str]
    added_sequential: list[str]


def _drop_module(procedure: str) -> str:
    """
    Drop the module from the qualified name of a routine.

    A yield names ``flow::step`` as ``step``: a routine may leave its module for
    another.
    """
    return procedure.split("::", 1)[-1]


def _read_gather_owner(procedure: str) -> str | None:
    """
    Return the owning routine of a generated gather routine, or None.

    Given ``scalar_ib::fort_gath1_count``, returns ``scalar_ib``.
    """
    match = _GATHER_ROUTINE.match(procedure)
    return match.group(1) if match is not None else None


def _normalize_accesses(yielded: Yield) -> _NormalizedAccesses:
    """Move any gather routine entries from ``accesses`` to gather counts."""
    accesses: Counter[str] = Counter()
    gather_accesses: Counter[str] = Counter(yielded.get("gather_accesses", {}))
    for procedure, count in yielded["accesses"].items():
        owner = _read_gather_owner(procedure)
        if owner is not None:
            gather_accesses[owner] += count
        else:
            accesses[procedure] += count

    return _NormalizedAccesses(
        dict(sorted(accesses.items())),
        dict(sorted(gather_accesses.items())),
    )


def normalize_yield(yielded: Yield) -> Yield:
    """
    Return a copy of ``yielded`` with gather accesses moved under their owner.

    Older records lack ``gather_accesses`` and keep ``<owner>::fort_gathN`` and
    ``<owner>::fort_gathN_count`` in ``accesses``.
    """
    normalized = _normalize_accesses(yielded)
    return {
        "compiled": yielded["compiled"],
        "host": yielded["host"],
        "sequential": yielded["sequential"],
        "accesses": normalized.accesses,
        "gather_accesses": normalized.gather_accesses,
        "leaves": yielded["leaves"],
        "publishes": yielded["publishes"],
    }


def compute_yield(
    packages: Iterable[Mapping[str, Any]],
    summary: Mapping[str, Any],
    audit: Iterable[Mapping[str, Any]],
) -> Yield:
    """
    Compute the yield of a preparation from its packages of entries, its
    selection's summary and its audit.
    """
    compiled: Counter[str] = Counter()
    host: Counter[str] = Counter()
    sequential: Counter[str] = Counter()

    # The host code that ends the stay on the device, and the host code that
    # brings every value back, each as ``procedure: statement``.
    found: dict[str, list[str]] = {"leave": [], "publish": []}
    for package in packages:
        for item in package["entries"]:
            compiled[_drop_module(item["entry_nests"]["procedure"])] += len(
                item["entry_nests"]["source_loop_spans"]
            )
            sequential[_drop_module(item["entry_nests"]["procedure"])] += sum(
                region["sequential_loops"]
                for region in item["entry"]["region_execution"]
            )

    for rejected in summary["rejected"]:
        host[_drop_module(rejected["procedure"])] += 1
        for access in found:
            if rejected.get(access):
                found[access].append(
                    f"{_drop_module(rejected['procedure'])}: {_NEST}"
                )

    accesses: Counter[str] = Counter()
    gather_accesses: Counter[str] = Counter()
    for finding in audit:
        procedure = _drop_module(finding["procedure"])
        if finding["access"] in found:
            found[finding["access"]].append(
                f"{procedure}: {' '.join(finding['text'].split())}"
            )
        elif (owner := _read_gather_owner(procedure)) is not None:
            gather_accesses[owner] += 1
        else:
            accesses[procedure] += 1

    return {
        "compiled": dict(sorted(compiled.items())),
        "host": dict(sorted(host.items())),
        "sequential": {
            procedure: loops
            for procedure, loops in sorted(sequential.items())
            if loops
        },
        "accesses": dict(sorted(accesses.items())),
        "gather_accesses": dict(sorted(gather_accesses.items())),
        "leaves": sorted(found["leave"]),
        "publishes": sorted(found["publish"]),
    }


def collect_reasons(summary: Mapping[str, Any]) -> dict[str, list[str]]:
    """
    Collect the reasons why nests stay on the host, by routine, without the
    files the reasons name.
    """
    reasons: dict[str, list[str]] = {}
    for rejected in summary["rejected"]:
        # A reason of the entry's compilation begins with the file and line it
        # was compiled from.
        reason = re.sub(
            r"^/\S+:\d+(?: \(inlined through [^)]*\))?: ",
            "",
            str(rejected["reason"]),
        )
        known = reasons.setdefault(_drop_module(rejected["procedure"]), [])
        if reason not in known:
            known.append(reason)

    return reasons


def _collect_access_statements(
    audit: Iterable[Mapping[str, Any]], *, gather: bool
) -> dict[str, list[str]]:
    """
    Collect non-``leave``, non-``publish`` host statements that take arrays from
    the device, either for generated gather routines or for all other routines.
    """
    statements: dict[str, list[str]] = {}
    for finding in audit:
        if finding["access"] in {"leave", "publish"}:
            continue

        procedure = _drop_module(finding["procedure"])
        owner = _read_gather_owner(procedure)
        if gather != (owner is not None):
            continue

        key = owner if owner is not None else procedure
        statements.setdefault(key, []).append(" ".join(finding["text"].split()))

    return statements


def collect_statements(
    audit: Iterable[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """
    Collect the non-gather host statements that take arrays from the device, by
    routine, as the sources write them.

    A statement of several lines is written on one, with a single blank between
    its words.
    """
    return _collect_access_statements(audit, gather=False)


def collect_gather_statements(
    audit: Iterable[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """
    Collect host statements of generated gather routines that take arrays from
    the device, keyed by owning routine.
    """
    return _collect_access_statements(audit, gather=True)


def compare(
    before: Yield,
    found: Yield,
    reasons: Mapping[str, list[str]],
    statements: Mapping[str, list[str]] = MappingProxyType({}),
    *,
    gather_statements: Mapping[str, list[str]] = MappingProxyType({}),
    before_entries: Mapping[EntryKey, Sequence[int]] | None = None,
    found_entries: Mapping[EntryKey, Sequence[int]] | None = None,
) -> Comparison:
    """
    Compare a yield with the one ``before`` it.

    Returns what it has worse, what it has better, informational gather-cost
    notes and sequential-loop notes for added **Entries**.
    Worse is a routine with more nests on the host, more sequential loops,
    more non-gather host statements that take arrays from the device, more
    gather host statements without an added **Entry** in the owning routine,
    or more host statements that end the stay on the device or bring every
    value back. How many nests entries cover is not compared: a nest that moves
    to another routine is lost only if it ends up on the host or behind a host
    statement, which shows there. ``reasons`` gives, by routine, why nests of
    ``found`` stay on the host, ``statements`` its non-gather host statements
    that take arrays, and ``gather_statements`` its gather host statements by
    owning routine.
    """
    worse: list[str] = []
    better: list[str] = []
    gather_costs: list[str] = []
    added_sequential: list[str] = []

    before_accesses = _normalize_accesses(before)
    found_accesses = _normalize_accesses(found)

    routines_with_added_entry: set[str] | None = None
    if before_entries is not None and found_entries is not None:
        routines_with_added_entry = _find_routines_with_more_entries(
            found_entries, before_entries
        )

    def compare_counts(
        now: Mapping[str, int],
        earlier: Mapping[str, int],
        sentence: str,
        detail: Callable[[str], str],
    ) -> None:
        """
        Write a ``sentence`` for each routine whose count differs, and its
        ``detail`` where the count grew.

        The sentence goes to ``worse`` where the count grew and to ``better``
        where it fell.
        """
        for procedure in sorted({*now, *earlier}):
            count, before_count = (
                now.get(procedure, 0),
                earlier.get(procedure, 0),
            )
            if count != before_count:
                (worse if count > before_count else better).append(
                    f"{procedure}: "
                    + sentence.format(now=count, earlier=before_count)
                    + (detail(procedure) if count > before_count else "")
                )

    def write_reasons(procedure: str) -> str:
        """Write the first three reasons of a routine, in parentheses."""
        listed = "; ".join(reasons.get(procedure, ())[:3])
        return f" ({listed})" if listed else ""

    def format_statements(
        source: Mapping[str, list[str]], procedure: str
    ) -> str:
        """
        Write the first twelve statements of a routine, each on a line of its
        own.
        """
        # A yield keeps their number, not their text: which are new is for the
        # reader to tell.
        return "".join(
            f"\n      {statement}"
            for statement in source.get(procedure, ())[:12]
        )

    compare_counts(
        found["host"],
        before["host"],
        "{now} loop nests stay on the host, {earlier} before",
        write_reasons,
    )

    # A loop that no longer runs its iterations at once costs time and nothing
    # else: no nest is lost.
    if before_entries is not None and found_entries is not None:
        compared_sequential = _compare_entry_sequential(
            before["sequential"],
            found["sequential"],
            before_entries,
            found_entries,
        )
        now_sequential = compared_sequential.now
        earlier_sequential = compared_sequential.earlier
        added_sequential = compared_sequential.added_sequential
    else:
        now_sequential = found["sequential"]
        earlier_sequential = before["sequential"]

    compare_counts(
        now_sequential,
        earlier_sequential,
        "entries run {now} loops one iteration after another, {earlier} before",
        lambda _procedure: "",
    )
    compare_counts(
        found_accesses.accesses,
        before_accesses.accesses,
        "{now} host statements take arrays from the device, {earlier} before",
        lambda procedure: format_statements(statements, procedure),
    )

    for procedure in sorted(
        {*found_accesses.gather_accesses, *before_accesses.gather_accesses}
    ):
        count = found_accesses.gather_accesses.get(procedure, 0)
        before_count = before_accesses.gather_accesses.get(procedure, 0)
        if count == before_count:
            continue

        sentence = (
            f"{procedure}: gather runs {count} host statements taking arrays "
            f"from the device, {before_count} before"
        )
        if count < before_count:
            better.append(sentence)
        elif (
            routines_with_added_entry is not None
            and procedure in routines_with_added_entry
        ):
            gather_costs.append(sentence)
        else:
            worse.append(
                sentence + format_statements(gather_statements, procedure)
            )

    for key, effect in (
        ("leaves", "end the stay on the device"),
        ("publishes", "bring every value back"),
    ):
        # By routine and number, like the others: a statement whose text
        # changed, such as a call with one more argument, is the statement it
        # was.
        # Where there are more, those not seen before are shown.
        now, earlier = (
            Counter(statement.split(": ", 1)[0] for statement in yielded[key])
            for yielded in (found, before)
        )
        unseen = sorted((Counter(found[key]) - Counter(before[key])).elements())
        compare_counts(
            now,
            earlier,
            "{now} host statements " + effect + ", {earlier} before",
            lambda procedure, unseen=unseen: "".join(
                f"\n      {statement.split(': ', 1)[1]}"
                for statement in unseen
                if statement.split(": ", 1)[0] == procedure
            ),
        )

    return Comparison(worse, better, gather_costs, added_sequential)


class EntryKey(NamedTuple):
    """
    An **Entry** of a preparation, as another preparation of the same sources
    would have it.
    """

    # The **Routine key** of the **Routine** whose **Nests** the **Entry**
    # covers, as ``module::name``, such as ``flow::outer::scale``.
    routine: str

    # The first and the last line of each of the **Entry nests**.
    spans: tuple[tuple[int, int], ...]

    def format(self) -> str:
        """Write the key as ``flow::step, lines 10-20, 22-30``."""
        lines = ", ".join(f"{first}-{last}" for first, last in self.spans)
        return f"{self.routine}, lines {lines}"


class EntryChanges(NamedTuple):
    """
    The **Entries** of one preparation that another has not, each as often
    as it has more of them, sorted.
    """

    added: list[EntryKey]
    removed: list[EntryKey]


class AddedEntry(NamedTuple):
    """An added **Entry** and the count of its **Sequential loops**."""

    key: EntryKey
    sequential_loops: int

    def format(self) -> str:
        """
        Write the entry as ``flow::step, lines 10-20``, adding its sequential
        loop count when non-zero.
        """
        if not self.sequential_loops:
            return self.key.format()

        noun = "loop" if self.sequential_loops == 1 else "loops"
        return (
            f"{self.key.format()} ({self.sequential_loops} sequential {noun})"
        )


class _MatchedEntryCounts(NamedTuple):
    """Matched sequential-loop counts for one **EntryKey**, plus extras."""

    matched_before: list[int]
    matched_found: list[int]
    extra: list[int]


def _read_entry_nests(item: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read the **Entry nests** record, accepting the legacy ``region`` key."""
    if "region" in item and "entry_nests" not in item:
        return item["region"]
    return item["entry_nests"]


def _read_entry_key(item: Mapping[str, Any]) -> EntryKey:
    """Read the ``EntryKey`` of one package entry item."""
    nests = _read_entry_nests(item)
    procedure = nests["procedure"]
    spans = tuple((first, last) for first, last in nests["source_loop_spans"])
    return EntryKey(procedure, spans)


def _match_entry_counts(
    before: Sequence[int], found: Sequence[int]
) -> _MatchedEntryCounts:
    """
    Pair occurrences of one **EntryKey** without depending on input order.

    Identical counts match first; remaining occurrences pair smallest to
    smallest up to the base multiplicity, leaving surplus counts in ``extra``.
    """
    before_counts = Counter(before)
    found_counts = Counter(found)
    common = before_counts & found_counts
    matched_before = sorted(common.elements())
    matched_found = list(matched_before)

    rem_before = sorted((before_counts - common).elements())
    rem_found = sorted((found_counts - common).elements())
    paired = min(len(rem_before), len(rem_found))
    matched_before.extend(rem_before[:paired])
    matched_found.extend(rem_found[:paired])
    return _MatchedEntryCounts(
        matched_before, matched_found, rem_found[paired:]
    )


def collect_entry_sequential(
    packages: Iterable[Mapping[str, Any]],
) -> dict[EntryKey, list[int]]:
    """
    Collect each **Entry**'s sequential loop count, grouped by ``EntryKey``.

    Multiple entries sharing a key keep sorted counts.
    """
    counts: dict[EntryKey, list[int]] = {}
    for package in packages:
        for item in package["entries"]:
            key = _read_entry_key(item)
            loops = sum(
                region["sequential_loops"]
                for region in item["entry"]["region_execution"]
            )
            counts.setdefault(key, []).append(loops)

    return {key: sorted(loops) for key, loops in counts.items()}


def list_added_entries(
    before: Mapping[EntryKey, Sequence[int]],
    found: Mapping[EntryKey, Sequence[int]],
) -> list[AddedEntry]:
    """
    List **Entries** added in ``found`` with their sequential loop counts.

    When an ``EntryKey`` appears more times in ``found`` than in ``before``,
    unchanged occurrences match first and the surplus entries are added.
    """
    added: list[AddedEntry] = []
    for key in sorted(found):
        matched = _match_entry_counts(before.get(key, ()), found[key])
        for loops in matched.extra:
            added.append(AddedEntry(key, loops))

    return added


class _SequentialComparison(NamedTuple):
    """Per-routine sequential totals for comparison, plus added-entry notes."""

    earlier: dict[str, int]
    now: dict[str, int]
    added_sequential: list[str]


def _find_routines_with_more_entries(
    more: Mapping[EntryKey, Sequence[int]],
    fewer: Mapping[EntryKey, Sequence[int]],
) -> set[str]:
    """
    Find unqualified **Routine** names where ``more`` has higher multiplicity
    than ``fewer`` for at least one ``EntryKey``.
    """
    return {
        _drop_module(key.routine)
        for key, loops in more.items()
        if len(loops) > len(fewer.get(key, ()))
    }


def _group_keys_by_routine(
    entries: Mapping[EntryKey, Sequence[int]],
) -> dict[str, list[EntryKey]]:
    """
    Group ``EntryKey`` values by the unqualified name of their **Routine**.
    """
    grouped: dict[str, list[EntryKey]] = {}
    for key in entries:
        grouped.setdefault(_drop_module(key.routine), []).append(key)
    return grouped


def _compare_entry_sequential(
    before_totals: Mapping[str, int],
    found_totals: Mapping[str, int],
    before_entries: Mapping[EntryKey, Sequence[int]],
    found_entries: Mapping[EntryKey, Sequence[int]],
) -> _SequentialComparison:
    """
    Build per-routine sequential totals for matched **Entries**, falling back to
    routine totals when a routine lost at least one **Entry**.
    """
    before_by_routine = _group_keys_by_routine(before_entries)
    found_by_routine = _group_keys_by_routine(found_entries)
    routines_with_removed_entry = _find_routines_with_more_entries(
        before_entries, found_entries
    )

    now: dict[str, int] = {}
    earlier: dict[str, int] = {}
    routines = sorted(
        {
            *before_totals,
            *found_totals,
            *before_by_routine,
            *found_by_routine,
        }
    )
    for procedure in routines:
        if procedure in routines_with_removed_entry or (
            procedure not in before_by_routine
            and procedure not in found_by_routine
        ):
            now[procedure] = found_totals.get(procedure, 0)
            earlier[procedure] = before_totals.get(procedure, 0)
            continue

        matched_now = 0
        matched_earlier = 0
        for key in before_by_routine.get(procedure, ()):
            matched = _match_entry_counts(
                before_entries[key], found_entries.get(key, ())
            )
            matched_earlier += sum(matched.matched_before)
            matched_now += sum(matched.matched_found)
        now[procedure] = matched_now
        earlier[procedure] = matched_earlier

    added_sequential = [
        entry.format()
        for entry in list_added_entries(before_entries, found_entries)
        if entry.sequential_loops
        and _drop_module(entry.key.routine) not in routines_with_removed_entry
    ]
    return _SequentialComparison(earlier, now, added_sequential)


def count_entry_keys(
    packages: Iterable[Mapping[str, Any]],
) -> Counter[EntryKey]:
    """
    Count the **Entries** of the packages of a preparation by their keys.

    Paths and generated names are not part of a key, so the preparations of
    one application in two directories have the same keys.
    """
    counts: Counter[EntryKey] = Counter()
    for package in packages:
        for item in package["entries"]:
            counts[_read_entry_key(item)] += 1

    return counts


def compare_entries(
    before: Counter[EntryKey], found: Counter[EntryKey]
) -> EntryChanges:
    """
    Compare the **Entries** ``found`` with those ``before``, each counted by
    its key (see ``count_entry_keys``).

    An **Entry** that ``found`` has twice and ``before`` once is added once.
    """
    return EntryChanges(
        added=sorted((found - before).elements()),
        removed=sorted((before - found).elements()),
    )


class Preparation(NamedTuple):
    """What a preparation contributes to a yield comparison."""

    yields: Yield

    entries: Counter[EntryKey]

    # None if an earlier preparation lacks packages.json.
    entry_sequential: dict[EntryKey, list[int]] | None

    reasons: dict[str, list[str]]
    statements: dict[str, list[str]]
    gather_statements: dict[str, list[str]]


def collect_preparation(
    yielded: Yield,
    packages: Sequence[Mapping[str, Any]] | None,
    selection: Mapping[str, Any] | None = None,
    audit: Sequence[Mapping[str, Any]] = (),
) -> Preparation:
    """Collect comparison data from the available preparation records."""
    return Preparation(
        yielded,
        count_entry_keys(packages) if packages is not None else Counter(),
        collect_entry_sequential(packages) if packages is not None else None,
        collect_reasons(selection) if selection is not None else {},
        collect_statements(audit),
        collect_gather_statements(audit),
    )


def _read_record(path: Path) -> Any:
    """Read one JSON record, naming missing or unreadable files."""
    if not path.is_file():
        raise ValueError(f"{path} is missing")

    try:
        record = json.loads(path.read_text())
        if record is None:
            raise ValueError("expected a record, got null")
        return record
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} does not read: {error}") from None


def read_preparation(folder: Path, *, earlier: bool = False) -> Preparation:
    """
    Read a preparation for comparison.

    Only --compare accepts an earlier yield without packages.json and
    without the records explaining why the yield changed.
    """
    record = folder / PREPARED
    packages = folder / PACKAGES
    try:
        yielded = _read_record(record).get("yields")
        if yielded is None:
            raise ValueError(
                f"{record} does not say what its preparation yields: prepare it again"
            )

        if earlier:
            return collect_preparation(
                yielded, _read_record(packages) if packages.is_file() else None
            )

        return collect_preparation(
            yielded,
            _read_record(packages),
            _read_record(folder / RESIDENT / PREPARED)["selection"],
            _read_record(folder / HOST_ACCESSES),
        )
    except KeyError as error:
        raise ValueError(f"a record lacks {error}") from None
    except (AttributeError, TypeError) as error:
        raise ValueError(f"a record is malformed: {error}") from None


def _print_totals(label: str, entries: Counter[EntryKey]) -> None:
    """Print the total **Entries** and **Nests** covered."""
    nests = sum(len(key.spans) * count for key, count in entries.items())
    print(f"{label}: {entries.total()} entries covering {nests} nests")


def _print_lines(title: str, lines: Sequence[str]) -> None:
    """Print a title and its lines, indented, or nothing without lines."""
    if lines:
        print(f"{title}:")
        for line in lines:
            print(f"  {line}")


def print_comparison(
    base: str,
    before: Preparation,
    head: str,
    found: Preparation,
    *,
    raise_on_worse: bool = False,
) -> Comparison:
    """Print yield changes and differences in known **Entries**."""
    if before.entry_sequential is not None:
        _print_totals(base, before.entries)
    _print_totals(head, found.entries)

    comparison = compare(
        before.yields,
        found.yields,
        found.reasons,
        found.statements,
        gather_statements=found.gather_statements,
        before_entries=before.entry_sequential,
        found_entries=found.entry_sequential,
    )
    _print_lines(f"Better than {base}", comparison.better)
    if not raise_on_worse:
        _print_lines(f"Worse than {base}", comparison.worse)
    _print_lines("Gather cost", comparison.gather_costs)

    if (
        before.entry_sequential is not None
        and found.entry_sequential is not None
    ):
        added = list_added_entries(
            before.entry_sequential, found.entry_sequential
        )
        removed = compare_entries(before.entries, found.entries).removed
        _print_lines(
            f"Entries added ({len(added)})", [entry.format() for entry in added]
        )
        _print_lines(
            f"Entries removed ({len(removed)})",
            [key.format() for key in removed],
        )

    if raise_on_worse and comparison.worse:
        raise ValueError(
            f"{head} yields less than {base}:\n"
            + "\n".join(f"  {line}" for line in comparison.worse)
        )
    return comparison
