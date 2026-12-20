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
    count_entry_keys,
    list_added_entries,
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

        resident = folder / RESIDENT / PREPARED
        selection = _read_record(resident)["selection"]
        if not isinstance(selection, Mapping):
            raise ValueError(f"{resident} has no selection record")

        return collect_preparation(
            yielded,
            _read_record(packages),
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
