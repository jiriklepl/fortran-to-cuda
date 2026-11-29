"""What a preparation yields, recorded so that a later one is compared with it.

An application's sources change under its description. A change may leave
every edit in place and every selected procedure selected, and still cost
what the description was written for: a loop nest that no longer compiles
stays on the host, one that compiles may run fewer of its loops at once, and
a host statement that newly reaches entries ends the stay on the device
wherever it runs. None of these stops a build, and the results stay right.

``yield_of`` says what a preparation made of the selected procedures, in
terms that do not depend on where the sources are, on their line numbers or
on the module a procedure stands in;
``compare`` tells what of it is worse or better than a recorded yield.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, TypedDict


class Yield(TypedDict):
    """What a preparation made of the selected procedures."""

    # Source loop nests that entries cover, by procedure.
    compiled: dict[str, int]
    # Loop nests that stay on the host, by procedure.
    host: dict[str, int]
    # Loops that entries run one iteration after another, inside the loops they run at once, by procedure.
    sequential: dict[str, int]
    # Host statements that take arrays from the device where they run, by procedure.
    accesses: dict[str, int]
    # Host code that ends the stay on the device where it runs, as ``procedure: statement``.
    leaves: list[str]
    # Host code that brings every value back first.
    publishes: list[str]


# What stands for a loop nest that stays on the host, which has no one statement to show.
_NEST = "(a loop nest)"


def _named(procedure: str) -> str:
    """A procedure as the record names it: without its module, which it may leave for another."""
    return procedure.split("::", 1)[-1]


def yield_of(packages: Iterable[Mapping[str, Any]], selections: Iterable[Mapping[str, Any]],
             audit: Iterable[Mapping[str, Any]]) -> Yield:
    """The yield of a preparation: of its packages of entries, its selection summaries and its audit."""
    compiled: Counter[str] = Counter()
    host: Counter[str] = Counter()
    sequential: Counter[str] = Counter()
    found: dict[str, list[str]] = {"leave": [], "publish": []}
    for package in packages:
        for item in package["entries"]:
            compiled[_named(item["region"]["procedure"])] += len(item["region"]["source_loop_spans"])
            sequential[_named(item["region"]["procedure"])] += sum(
                region["sequential_loops"] for region in item["entry"]["region_execution"])
    for summary in selections:
        for region in summary["rejected"]:
            host[_named(region["procedure"])] += 1
            for access in found:
                if region.get(access):
                    found[access].append(f"{_named(region['procedure'])}: {_NEST}")
    accesses: Counter[str] = Counter()
    for finding in audit:
        if finding["access"] in found:
            found[finding["access"]].append(f"{_named(finding['procedure'])}: {' '.join(finding['text'].split())}")
        else:
            accesses[_named(finding["procedure"])] += 1
    return {"compiled": dict(sorted(compiled.items())), "host": dict(sorted(host.items())),
            "sequential": {procedure: loops for procedure, loops in sorted(sequential.items()) if loops},
            "accesses": dict(sorted(accesses.items())),
            "leaves": sorted(found["leave"]), "publishes": sorted(found["publish"])}


def reasons_of(selections: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Why loop nests stay on the host, by procedure, without the files the reasons name."""
    reasons: dict[str, list[str]] = {}
    for summary in selections:
        for region in summary["rejected"]:
            # A reason of the entry's compilation begins with the file and line it was compiled from.
            reason = re.sub(r"^/\S+:\d+(?: \(inlined through [^)]*\))?: ", "", str(region["reason"]))
            known = reasons.setdefault(_named(region["procedure"]), [])
            if reason not in known:
                known.append(reason)
    return reasons


def statements_of(audit: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """The host statements that take arrays from the device, by procedure, as the sources write them."""
    statements: dict[str, list[str]] = {}
    for finding in audit:
        if finding["access"] not in {"leave", "publish"}:
            statements.setdefault(_named(finding["procedure"]), []).append(" ".join(finding["text"].split()))
    return statements


def compare(expected: Yield, found: Yield, reasons: Mapping[str, list[str]],
            statements: Mapping[str, list[str]] = MappingProxyType({})) -> tuple[list[str], list[str]]:
    """What a yield has worse than the expected one, and what it has better, each as sentences.

    Worse is a procedure with fewer loop nests covered by entries, more on
    the host, more loops that entries run one iteration after another or
    more host statements that take arrays from the device, and host code
    that newly ends the stay on the device or brings every value back. ``reasons`` gives, by procedure, why nests stay on the host, and
    ``statements`` the host statements that take arrays, of which a procedure
    that has more than expected shows its own.
    """
    worse: list[str] = []
    better: list[str] = []
    for procedure in sorted({*expected["compiled"], *expected["host"], *found["compiled"], *found["host"]}):
        covered = found["compiled"].get(procedure, 0), expected["compiled"].get(procedure, 0)
        staying = found["host"].get(procedure, 0), expected["host"].get(procedure, 0)
        if covered[0] < covered[1] or staying[0] > staying[1]:
            parts = []
            if covered[0] != covered[1]:
                parts.append(f"entries cover {covered[0]} loop nests, {covered[1]} expected")
            if staying[0] != staying[1]:
                parts.append(f"{staying[0]} stay on the host, {staying[1]} expected")
            why = "; ".join(reasons.get(procedure, ())[:3])
            worse.append(f"{procedure}: " + ", ".join(parts) + (f" ({why})" if why and staying[0] > staying[1] else ""))
        elif covered[0] > covered[1] or staying[0] < staying[1]:
            better.append(f"{procedure}: entries cover {covered[0]} loop nests and {staying[0]} stay on the host, "
                          f"{covered[1]} and {staying[1]} expected")
    for procedure in sorted({*expected["sequential"], *found["sequential"]}):
        now, before = found["sequential"].get(procedure, 0), expected["sequential"].get(procedure, 0)
        if now != before:
            # A loop that no longer runs its iterations at once costs time and nothing else: no nest is lost.
            (worse if now > before else better).append(
                f"{procedure}: entries run {now} loops one iteration after another, {before} expected")
    for procedure in sorted({*expected["accesses"], *found["accesses"]}):
        now, before = found["accesses"].get(procedure, 0), expected["accesses"].get(procedure, 0)
        if now != before:
            # The record keeps their number, not their text: which are new is for the reader to tell.
            shown = "".join(f"\n      {statement}" for statement in statements.get(procedure, ())[:12])
            (worse if now > before else better).append(
                f"{procedure}: {now} host statements take arrays from the device, {before} expected"
                + (shown if now > before else ""))
    for key, effect in (("leaves", "ends the stay on the device"), ("publishes", "brings every value back")):
        now, before = Counter(found[key]), Counter(expected[key])
        for statement in sorted((now - before).elements()):
            procedure, text = statement.split(": ", 1)
            worse.append(f"{procedure} now {effect} at: {text}")
        for statement in sorted((before - now).elements()):
            procedure, text = statement.split(": ", 1)
            better.append(f"{procedure} no longer {effect} at: {text}")
    return worse, better
