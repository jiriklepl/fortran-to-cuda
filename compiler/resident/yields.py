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

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple, TypedDict


class Yield(TypedDict):
    """What a preparation made of the selected routines."""

    # Source nests that entries cover, by routine.
    compiled: dict[str, int]

    # Nests that stay on the host, by routine.
    host: dict[str, int]

    # Sequential loops of entries, by routine.
    sequential: dict[str, int]

    # Host statements that take arrays from the device where they run, by
    # routine.
    accesses: dict[str, int]

    # Host code that ends the stay on the device where it runs, as
    # ``procedure: statement``.
    leaves: list[str]

    # Host code that brings every value back first.
    publishes: list[str]


# What stands for a nest that stays on the host, which has no one statement
# to show.
_NEST = "(a loop nest)"


def _drop_module(procedure: str) -> str:
    """
    Drop the module from the qualified name of a routine.

    A yield names ``flow::step`` as ``step``: a routine may leave its module for
    another.
    """
    return procedure.split("::", 1)[-1]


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
    for finding in audit:
        if finding["access"] in found:
            found[finding["access"]].append(
                f"{_drop_module(finding['procedure'])}: {' '.join(finding['text'].split())}"
            )
        else:
            accesses[_drop_module(finding["procedure"])] += 1

    return {
        "compiled": dict(sorted(compiled.items())),
        "host": dict(sorted(host.items())),
        "sequential": {
            procedure: loops
            for procedure, loops in sorted(sequential.items())
            if loops
        },
        "accesses": dict(sorted(accesses.items())),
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


def collect_statements(
    audit: Iterable[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """
    Collect the host statements that take arrays from the device, by routine, as
    the sources write them.

    A statement of several lines is written on one, with a single blank between
    its words.
    """
    statements: dict[str, list[str]] = {}
    for finding in audit:
        if finding["access"] not in {"leave", "publish"}:
            statements.setdefault(
                _drop_module(finding["procedure"]), []
            ).append(" ".join(finding["text"].split()))

    return statements


def compare(
    before: Yield,
    found: Yield,
    reasons: Mapping[str, list[str]],
    statements: Mapping[str, list[str]] = MappingProxyType({}),
) -> tuple[list[str], list[str]]:
    """
    Compare a yield with the one ``before`` it.

    Returns what it has worse and what it has better, each as sentences.
    Worse is a routine with more nests on the host, more sequential loops
    or more host statements that take arrays
    from the device, end the stay on it or bring every value back, each counted
    by routine. How many nests entries cover is not compared: a nest that moves
    to another routine is lost only if it ends up on the host or behind a host
    statement, which shows there. ``reasons`` gives, by routine, why nests of
    ``found`` stay on the host, and ``statements`` its host statements that take
    arrays, of which a routine that has more than before shows its own.
    """
    worse: list[str] = []
    better: list[str] = []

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

    def write_statements(procedure: str) -> str:
        """
        Write the first twelve statements of a routine, each on a line of its
        own.
        """
        # A yield keeps their number, not their text: which are new is for the
        # reader to tell.
        return "".join(
            f"\n      {statement}"
            for statement in statements.get(procedure, ())[:12]
        )

    compare_counts(
        found["host"],
        before["host"],
        "{now} loop nests stay on the host, {earlier} before",
        write_reasons,
    )

    # A loop that no longer runs its iterations at once costs time and nothing
    # else: no nest is lost.
    compare_counts(
        found["sequential"],
        before["sequential"],
        "entries run {now} loops one iteration after another, {earlier} before",
        lambda _procedure: "",
    )
    compare_counts(
        found["accesses"],
        before["accesses"],
        "{now} host statements take arrays from the device, {earlier} before",
        write_statements,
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

    return worse, better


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
            # The base revision may have written the old package key.
            if "region" in item and "entry_nests" not in item:
                nests = item["region"]
            else:
                nests = item["entry_nests"]

            procedure = nests["procedure"]
            spans = tuple(
                (first, last) for first, last in nests["source_loop_spans"]
            )
            counts[EntryKey(procedure, spans)] += 1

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
