"""Read and report preparations using the compiler's yield calculations."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from compiler.resident.application import HOST_ACCESSES, RESIDENT
from compiler.resident.project import PACKAGES, PREPARED
from compiler.resident.yields import (
    Comparison,
    EntryKey,
    Yield,
    collect_entry_sequential,
    collect_gather_statements,
    collect_reasons,
    collect_statements,
    compare,
    compare_entries,
    list_added_entries,
    locate_host_code,
)


def count_entry_keys(
    entries: Mapping[EntryKey, Sequence[int]],
) -> Counter[EntryKey]:
    """Count each **Entry** once for each recorded sequential loop count."""
    return Counter({key: len(counts) for key, counts in entries.items()})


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
    entries: dict[EntryKey, list[int]] | None,
    selection: Mapping[str, Any] | None = None,
    audit: Sequence[Mapping[str, Any]] = (),
) -> Preparation:
    """Collect comparison data from the available preparation records."""
    return Preparation(
        yielded,
        count_entry_keys(entries) if entries is not None else Counter(),
        entries,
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


def _locates_host_code(yielded: Mapping[str, Any]) -> bool:
    """
    Tell whether a yield says where its host code is, which those of earlier
    preparations do not.
    """
    return "rejected" in yielded and all(
        isinstance(item, Mapping)
        for key in ("leaves", "publishes")
        for item in yielded[key]
    )


def read_preparation(folder: Path, *, earlier: bool = False) -> Preparation:
    """
    Read a preparation for comparison.

    Only --compare accepts an earlier yield without packages.json and
    without the records explaining why the yield changed. A yield that does
    not say where its host code is takes it from the preparation's selection
    and audit.
    """
    record = folder / PREPARED
    packages = folder / PACKAGES
    try:
        yielded = _read_record(record).get("yields")
        if yielded is None:
            raise ValueError(
                f"{record} does not say what its preparation yields: prepare it again"
            )

        if "gather_accesses" not in yielded:
            raise ValueError(
                f"{record} lacks gather_accesses: prepare it again with the current compiler"
            )

        # Each preparation keeps the records that say where its host code is,
        # in case its yield does not.
        resident = folder / RESIDENT / PREPARED
        if not _locates_host_code(yielded):
            raw = _read_record(resident)
            yielded.update(locate_host_code(raw["selection"], raw["audit"]))

        if earlier and not packages.is_file():
            return collect_preparation(yielded, None)

        records = _read_record(packages)
        if any(
            "entry_nests" not in entry
            for package in records
            for entry in package["entries"]
        ):
            raise ValueError(
                f"{packages} lacks entry_nests: prepare it again with the current compiler"
            )

        entries = collect_entry_sequential(records)
        if earlier:
            return collect_preparation(yielded, entries)

        selection = _read_record(resident)["selection"]
        if not isinstance(selection, Mapping):
            raise ValueError(f"{resident} has no selection record")

        return collect_preparation(
            yielded,
            entries,
            selection,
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
    _print_lines(
        "Host code that ends the stay or brings every value back",
        comparison.host_code,
    )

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

    _print_lines(
        f"Loop nests on the host that differ from {base}", comparison.host_nests
    )

    if raise_on_worse and comparison.worse:
        raise ValueError(
            f"{head} yields less than {base}:\n"
            + "\n".join(f"  {line}" for line in comparison.worse)
        )
    return comparison
