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
counts that do not depend on where the sources are, on their line numbers or on
the module a routine stands in. Every preparation writes it down; ``compare``
tells what one has worse or better than another, such as the one made before the
sources or the compiler changed. A yield also says where the host code that
costs the stay on the device is, and under what condition: ``compare`` lists
what changed there for the reader, and grades only a condition that was lost.

Two preparations can match in every count and still cover other **Nests**:
``compare_entries`` tells which **Entries** one has that the other does not.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import PurePath
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, TypedDict

from compiler.resident.editing import Prefix
from compiler.resident.files import read_copied_name


class HostExit(TypedDict):
    """
    Host code that ends the stay on the device where it runs, or brings every
    value back first: a statement, or a **Nest** that stays on the host.
    """

    # The **Routine key** of its routine.
    routine: str

    # The name of the file its lines are in, without the digits that tell
    # copies apart, and the lines; None where the record does not say.
    source: str | None
    first_line: int | None
    last_line: int | None

    # The statement, or ``_NEST`` for a **Nest**.
    text: str

    # Where it does not end the stay: such as ``cb is bump`` for a call
    # through ``cb``. None where it always does.
    unless: str | None


class HostNest(TypedDict):
    """A **Nest** of the selected routines that stays on the host, and why."""

    # The **Routine key** of its routine.
    routine: str

    # None where the record does not say.
    first_line: int | None
    last_line: int | None

    # Without the files it names.
    reason: str


class HostCode(TypedDict):
    """Where host code costs the stay on the device, and why."""

    # Host code that ends the stay on the device where it runs, sorted by
    # routine and lines.
    leaves: list[HostExit]

    # Host code that brings every value back first, sorted alike.
    publishes: list[HostExit]

    # **Nests** that stay on the host, sorted alike.
    rejected: list[HostNest]


class Yield(HostCode):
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
    gather_accesses: dict[str, int]


# What stands for a nest that stays on the host, which has no one statement
# to show.
_NEST = "(a loop nest)"

# Matches the folders of an absolute path in a reason, but not the slashes of
# a division such as ``a/b/c`` or of an array constructor such as ``(/1, 2/)``.
_FOLDERS = re.compile(r"(?<![\w)\]()])/(?:[\w.+-]+/){2,}")

# Matches a generated gather routine name after dropping its module prefix:
# ``<owner>::fort_gath1`` or ``<owner>::fort_gath1_count``.
_GATHER_ROUTINE = re.compile(
    rf"^(.+)::{re.escape(Prefix.GATHER)}\d+(?:_count)?\Z"
)


class _Effect(NamedTuple):
    """What host code does to the stay on the device, as a report says it."""

    singular: str
    plural: str
    gerund: str


# The effects of the code of a yield's ``leaves`` and ``publishes``.
_EFFECTS: dict[Literal["leaves", "publishes"], _Effect] = {
    "leaves": _Effect(
        "ends the stay on the device",
        "end the stay on the device",
        "ending the stay on the device",
    ),
    "publishes": _Effect(
        "brings every value back",
        "bring every value back",
        "bringing every value back",
    ),
}


class _Span(NamedTuple):
    """The first and the last line of host code."""

    first: int
    last: int

    def overlaps(self, other: _Span) -> bool:
        """Tell whether the two spans share a line."""
        return self.first <= other.last and other.first <= self.last

    def holds(self, other: _Span) -> bool:
        """Tell whether ``other`` lies inside this span."""
        return self.first <= other.first and other.last <= self.last

    def format(self) -> str:
        """Write the span as ``line 12`` or ``lines 12-20``."""
        if self.first == self.last:
            return f"line {self.first}"
        return f"lines {self.first}-{self.last}"


def _read_span(item: HostExit | HostNest) -> _Span | None:
    """Read the lines of host code, where its record says them."""
    first, last = item["first_line"], item["last_line"]
    if first is None:
        return None
    return _Span(first, first if last is None else last)


def _group[Item, Key](
    items: Iterable[Item], key: Callable[[Item], Key]
) -> dict[Key, list[Item]]:
    """Group items by ``key``, keeping their order."""
    grouped: dict[Key, list[Item]] = {}
    for item in items:
        grouped.setdefault(key(item), []).append(item)
    return grouped


def _read_routine(item: HostExit | HostNest) -> str:
    """Read the name of the routine of host code within its module."""
    return _drop_module(item["routine"])


def _list_by_routine(
    routines: Mapping[str, str], lines: Mapping[str, list[str]], title: str = ""
) -> list[str]:
    """
    Write the ``lines`` of each routine under its key in ``routines``, as
    ``m::step, <title>:`` and a line each.
    """
    suffix = f", {title}" if title else ""
    return [
        f"{routines[routine]}{suffix}:"
        + "".join(f"\n    {line}" for line in lines[routine])
        for routine in sorted(lines)
    ]


class _Pair(NamedTuple):
    """Host code of a yield and what it was before."""

    before: HostExit
    now: HostExit


class _PairedExits(NamedTuple):
    """
    The host code of two yields, each paired with what it was before, and what
    has no partner.
    """

    paired: list[_Pair]
    added: list[HostExit]
    removed: list[HostExit]


def _pair_exits(
    before: Sequence[HostExit], found: Sequence[HostExit]
) -> _PairedExits:
    """
    Pair host code ``found`` with that ``before`` by routine and text, and by
    order within the routine where a text repeats.

    A routine goes by its name within its module, as in counts.
    """

    def key(item: HostExit) -> tuple[str, str]:
        return _read_routine(item), item["text"]

    earlier, now = _group(before, key), _group(found, key)
    paired: list[_Pair] = []
    added: list[HostExit] = []
    removed: list[HostExit] = []
    for text in sorted({*earlier, *now}):
        earlier_items, now_items = earlier.get(text, []), now.get(text, [])
        paired += map(_Pair, earlier_items, now_items)
        removed += earlier_items[len(now_items) :]
        added += now_items[len(earlier_items) :]

    return _PairedExits(paired, added, removed)


def _format_exit(item: HostExit, *, condition: bool = False) -> str:
    """
    Write host code as ``CALL cb(x) (flow.f90, line 12)``, or without its
    file and lines where the record does not say; with ``condition``, followed
    by ``unless cb is bump`` where it has one.
    """
    written = item["text"]
    span = _read_span(item)
    if span is not None:
        lines = span.format()
        written += (
            f" ({item['source']}, {lines})" if item["source"] else f" ({lines})"
        )

    if condition and item["unless"] is not None:
        written += f" unless {item['unless']}"
    return written


def _list_host_code(
    before: Sequence[HostExit],
    found: Sequence[HostExit],
    pairs: _PairedExits,
    effect: _Effect,
) -> list[str]:
    """
    Note how much host code has an ``effect`` on each side and how much of it
    always does, then, by routine and in the order of lines, the code that has
    no partner on the other side or whose condition changed.
    """
    if not before and not found:
        return []

    def count_unconditional(items: Sequence[HostExit]) -> int:
        return sum(item["unless"] is None for item in items)

    notes = [
        f"{len(found)} {effect.plural}, "
        f"{count_unconditional(found)} of them unconditionally; "
        f"{len(before)} before, {count_unconditional(before)} unconditionally"
    ]

    def describe(item: HostExit) -> str:
        """Write host code and whether it always has the effect."""
        kind = "unconditional" if item["unless"] is None else "conditional"
        return f"{kind}: {_format_exit(item, condition=True)}"

    # Each changed item, the newer where paired, with its line of the report.
    changed = [
        (
            pair.now,
            f"{describe(pair.now)}, before "
            + (
                "unconditional"
                if pair.before["unless"] is None
                else f"unless {pair.before['unless']}"
            ),
        )
        for pair in pairs.paired
        if pair.before["unless"] != pair.now["unless"]
    ]
    changed += [(item, f"added, {describe(item)}") for item in pairs.added]
    changed += [(item, f"removed, {describe(item)}") for item in pairs.removed]
    changed.sort(key=lambda change: change[0]["first_line"] or 0)

    by_routine = _group(changed, lambda change: _read_routine(change[0]))
    return notes + _list_by_routine(
        {
            routine: items[0][0]["routine"]
            for routine, items in by_routine.items()
        },
        {
            routine: [line for _item, line in items]
            for routine, items in by_routine.items()
        },
        effect.gerund,
    )


def _list_host_nests(
    before: Sequence[HostNest], found: Sequence[HostNest]
) -> list[str]:
    """
    List the **Nests** on the host of each routine where they changed, as
    ``m::step:`` and a line for each nest before and now.

    A nest now that lies inside one nest before of its routine, and overlaps no
    other, says so: a nest that was split may cost what it did, or not.
    """

    def format_nest(nest: HostNest) -> str:
        """
        Write a nest as ``lines 10-20: why``, or its reason alone, with the
        first clause of the reason: the rest can be a dependence relation of
        thousands of characters.
        """
        reason, cut, _rest = nest["reason"].partition("; ")
        if cut:
            reason += "; ..."

        span = _read_span(nest)
        return reason if span is None else f"{span.format()}: {reason}"

    def find_container(
        nest: HostNest, candidates: Sequence[HostNest]
    ) -> _Span | None:
        """
        Find the lines of the one candidate the nest overlaps, if it lies
        inside it.
        """
        span = _read_span(nest)
        if span is None:
            return None

        overlapping = [
            other
            for other in map(_read_span, candidates)
            if other is not None and other.overlaps(span)
        ]
        if len(overlapping) == 1 and overlapping[0].holds(span):
            return overlapping[0]
        return None

    def identify(nests: Sequence[HostNest]) -> list[tuple[_Span | None, str]]:
        """Identify nests by their lines and reasons, for comparison."""
        return [(_read_span(nest), nest["reason"]) for nest in nests]

    earlier, now = _group(before, _read_routine), _group(found, _read_routine)
    keys: dict[str, str] = {}
    lines: dict[str, list[str]] = {}
    for routine in sorted({*earlier, *now}):
        earlier_nests, now_nests = (
            earlier.get(routine, []),
            now.get(routine, []),
        )
        if identify(earlier_nests) == identify(now_nests):
            continue

        keys[routine] = (now_nests or earlier_nests)[0]["routine"]
        listed = lines[routine] = [
            f"before: {format_nest(nest)}" for nest in earlier_nests
        ]
        for nest in now_nests:
            line = f"now: {format_nest(nest)}"
            container = find_container(nest, earlier_nests)
            if container is not None:
                line += f" (inside {container.format()} before)"
            listed.append(line)

    return _list_by_routine(keys, lines)


class Comparison(NamedTuple):
    """What one preparation yields worse or better than another, and notes."""

    worse: list[str]
    better: list[str]
    gather_costs: list[str]
    added_sequential: list[str]

    # How much host code ends the stay on the device or brings every value
    # back, on each side, and where it changed by routine. Notes that grade
    # nothing.
    host_code: list[str]

    # The **Nests** on the host of each routine where they changed, on each
    # side, noting those that lie inside one of before. Notes that grade
    # nothing.
    host_nests: list[str]


def _drop_module(routine: str) -> str:
    """
    Drop the module from the qualified name of a routine.

    A yield names ``flow::step`` as ``step``: a routine may leave its module for
    another.
    """
    return routine.split("::", 1)[-1]


def _read_gather_owner(routine: str) -> str | None:
    """
    Return the owning routine of a generated gather routine, or None.

    Given ``scalar_ib::fort_gath1_count``, returns ``scalar_ib``.
    """
    match = _GATHER_ROUTINE.match(routine)
    return match.group(1) if match is not None else None


def compute_yield(
    entries: Mapping[EntryKey, Sequence[int]],
    summary: Mapping[str, Any],
    audit: Iterable[Mapping[str, Any]],
) -> Yield:
    """
    Compute the yield of a preparation from its entries, its
    selection's summary and its audit.
    """
    compiled: Counter[str] = Counter()
    host: Counter[str] = Counter()
    sequential: Counter[str] = Counter()
    for key, counts in entries.items():
        routine = _drop_module(key.routine)
        compiled[routine] += len(key.spans) * len(counts)
        sequential[routine] += sum(counts)

    for rejected in summary["rejected"]:
        host[_drop_module(rejected["routine"])] += 1

    accesses: Counter[str] = Counter()
    gather_accesses: Counter[str] = Counter()
    for finding in audit:
        routine = _drop_module(finding["routine"])
        if finding["access"] in {"leave", "publish"}:
            continue

        if (owner := _read_gather_owner(routine)) is not None:
            gather_accesses[owner] += 1
        else:
            accesses[routine] += 1

    return {
        "compiled": dict(sorted(compiled.items())),
        "host": dict(sorted(host.items())),
        "sequential": {
            routine: loops
            for routine, loops in sorted(sequential.items())
            if loops
        },
        "accesses": dict(sorted(accesses.items())),
        "gather_accesses": dict(sorted(gather_accesses.items())),
        **locate_host_code(summary, audit),
    }


def locate_host_code(
    summary: Mapping[str, Any], audit: Iterable[Mapping[str, Any]]
) -> HostCode:
    """
    Locate the host code that costs the stay on the device, from a selection's
    summary and an audit.

    Every preparation writes both, including those whose yields do not say
    where their host code is.
    """
    found: dict[str, list[HostExit]] = {"leave": [], "publish": []}
    rejected: list[HostNest] = []
    for nest in summary["rejected"]:
        first_line, last_line = nest.get("first_line"), nest.get("last_line")
        rejected.append(
            {
                "routine": nest["routine"],
                "first_line": first_line,
                "last_line": last_line,
                "reason": _drop_files(str(nest["reason"])),
            }
        )
        for access, exits in found.items():
            if nest.get(access):
                exits.append(
                    {
                        "routine": nest["routine"],
                        "source": _read_source_name(nest.get("source")),
                        "first_line": first_line,
                        "last_line": last_line,
                        "text": _NEST,
                        "unless": None,
                    }
                )

    for finding in audit:
        exits = found.get(finding["access"])
        if exits is not None:
            exits.append(
                {
                    "routine": finding["routine"],
                    "source": _read_source_name(finding.get("source")),
                    "first_line": finding.get("first_line"),
                    "last_line": finding.get("last_line"),
                    "text": " ".join(finding["text"].split()),
                    "unless": finding.get("unless") or None,
                }
            )

    def order(
        item: HostExit | HostNest, last: str
    ) -> tuple[str, int, int, str]:
        """Order by routine, then by lines, where known, then by ``last``."""
        return (
            item["routine"],
            item["first_line"] or 0,
            item["last_line"] or 0,
            last,
        )

    return {
        "leaves": sorted(
            found["leave"], key=lambda item: order(item, item["text"])
        ),
        "publishes": sorted(
            found["publish"], key=lambda item: order(item, item["text"])
        ),
        "rejected": sorted(
            rejected, key=lambda item: order(item, item["reason"])
        ),
    }


def _read_source_name(source: object) -> str | None:
    """Read the name of the file of a record's ``source``, if it has one."""
    if not isinstance(source, str) or not source:
        return None

    return read_copied_name(PurePath(source).name)


def _drop_files(reason: str) -> str:
    """
    Drop the file and line that a reason of an entry's compilation begins
    with, and the folders of the files it names further on, which depend on
    where the preparation is.
    """
    # Such a reason begins with the file and line it was compiled from.
    reason = re.sub(r"^/\S+:\d+(?: \(inlined through [^)]*\))?: ", "", reason)
    return _FOLDERS.sub("", reason)


def collect_reasons(summary: Mapping[str, Any]) -> dict[str, list[str]]:
    """
    Collect the reasons why nests stay on the host, by routine, without the
    files the reasons name.
    """
    reasons: dict[str, list[str]] = {}
    for rejected in summary["rejected"]:
        reason = _drop_files(str(rejected["reason"]))
        known = reasons.setdefault(_drop_module(rejected["routine"]), [])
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

        routine = _drop_module(finding["routine"])
        owner = _read_gather_owner(routine)
        if gather != (owner is not None):
            continue

        key = owner if owner is not None else routine
        statements.setdefault(key, []).append(" ".join(finding["text"].split()))

    return statements


def collect_statements(
    audit: Iterable[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Collect host statements outside gathers by routine."""
    return _collect_access_statements(audit, gather=False)


def collect_gather_statements(
    audit: Iterable[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Collect host statements in gathers by the routine that owns them."""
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
    host_code: list[str] = []

    def compare_counts(
        now: Mapping[str, int],
        earlier: Mapping[str, int],
        sentence: str,
        detail: Callable[[str], str],
        *,
        gather_cost_in: Collection[str] = (),
    ) -> None:
        """
        Write a ``sentence`` for each routine whose count differs, and its
        ``detail`` where the count grew.

        A higher count is worse unless the routine gained a gather cost.
        A lower count is always better.
        """
        for routine in sorted({*now, *earlier}):
            count, before_count = (
                now.get(routine, 0),
                earlier.get(routine, 0),
            )
            if count == before_count:
                continue

            message = f"{routine}: " + sentence.format(
                now=count, earlier=before_count
            )
            if count < before_count:
                better.append(message)
            elif routine in gather_cost_in:
                gather_costs.append(message)
            else:
                worse.append(message + detail(routine))

    def write_reasons(routine: str) -> str:
        """Write the first three reasons of a routine, in parentheses."""
        listed = "; ".join(reasons.get(routine, ())[:3])
        return f" ({listed})" if listed else ""

    def format_statements(source: Mapping[str, list[str]], routine: str) -> str:
        """
        Write the first twelve statements of a routine, each on a line of its
        own.
        """
        # A yield keeps their number, not their text: which are new is for the
        # reader to tell.
        return "".join(
            f"\n      {statement}" for statement in source.get(routine, ())[:12]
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
        routines_with_added_entry = _find_routines_with_more_entries(
            found_entries, before_entries
        )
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
        routines_with_added_entry = set()
        now_sequential = found["sequential"]
        earlier_sequential = before["sequential"]

    compare_counts(
        now_sequential,
        earlier_sequential,
        "entries run {now} loops one iteration after another, {earlier} before",
        lambda _routine: "",
    )
    compare_counts(
        found["accesses"],
        before["accesses"],
        "{now} host statements take arrays from the device, {earlier} before",
        lambda routine: format_statements(statements, routine),
    )

    compare_counts(
        found["gather_accesses"],
        before["gather_accesses"],
        "gather runs {now} host statements taking arrays from the device, {earlier} before",
        lambda routine: format_statements(gather_statements, routine),
        gather_cost_in=routines_with_added_entry,
    )

    for key, effect in _EFFECTS.items():
        pairs = _pair_exits(before[key], found[key])

        # By routine and number, like the others: a statement whose text
        # changed, such as a call with one more argument, is the statement it
        # was.
        # Where there are more, those not paired with one before are shown.
        compare_counts(
            Counter(map(_read_routine, found[key])),
            Counter(map(_read_routine, before[key])),
            "{now} host statements " + effect.plural + ", {earlier} before",
            lambda routine, added=pairs.added: "".join(
                f"\n      {_format_exit(item, condition=True)}"
                for item in added
                if _drop_module(item["routine"]) == routine
            ),
        )

        host_code += _list_host_code(before[key], found[key], pairs, effect)

        # Code that ended the stay only under a condition, and now does always.
        # A condition that changed otherwise grades nothing.
        worse += [
            f"{pair.now['routine']}: {_format_exit(pair.now)} now "
            f"{effect.singular} unconditionally, before only unless "
            f"{pair.before['unless']}"
            for pair in pairs.paired
            if pair.before["unless"] is not None and pair.now["unless"] is None
        ]

    return Comparison(
        worse,
        better,
        gather_costs,
        added_sequential,
        host_code,
        _list_host_nests(before["rejected"], found["rejected"]),
    )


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


def _read_entry_key(item: Mapping[str, Any]) -> EntryKey:
    """Read the ``EntryKey`` of one package entry item."""
    nests = item["entry_nests"]
    routine = nests["routine"]
    spans = tuple((first, last) for first, last in nests["source_loop_spans"])
    return EntryKey(routine, spans)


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
    for routine in routines:
        if routine in routines_with_removed_entry or (
            routine not in before_by_routine and routine not in found_by_routine
        ):
            now[routine] = found_totals.get(routine, 0)
            earlier[routine] = before_totals.get(routine, 0)
            continue

        matched_now = 0
        matched_earlier = 0
        for key in before_by_routine.get(routine, ()):
            matched = _match_entry_counts(
                before_entries[key], found_entries.get(key, ())
            )
            matched_earlier += sum(matched.matched_before)
            matched_now += sum(matched.matched_found)
        now[routine] = matched_now
        earlier[routine] = matched_earlier

    added_sequential = [
        entry.format()
        for entry in list_added_entries(before_entries, found_entries)
        if entry.sequential_loops
        and _drop_module(entry.key.routine) not in routines_with_removed_entry
    ]
    return _SequentialComparison(earlier, now, added_sequential)


def compare_entries(
    before: Counter[EntryKey], found: Counter[EntryKey]
) -> EntryChanges:
    """
    Compare the **Entries** ``found`` with those ``before``, each counted by
    its key.

    An **Entry** that ``found`` has twice and ``before`` once is added once.
    """
    return EntryChanges(
        added=sorted((found - before).elements()),
        removed=sorted((before - found).elements()),
    )
