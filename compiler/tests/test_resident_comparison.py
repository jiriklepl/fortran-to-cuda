"""
How two preparations compare by their records.

**Entries** pair by the text of their **Nests**, which decides the
**Sequential loops** that count as new.
"""

import json
from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.resident.comparison import (
    Preparation,
    print_comparison,
    read_preparation,
)
from compiler.resident.yields import collect_entry_sequential, compute_yield

ONE = "do i=1,n; x(i)=1; end do\n"
TWO = "do i=1,n; y(i)=2; end do\n"
SUM = "do i=1,n; s=s+x(i); end do\n"

# What the report says when a routine runs more **Sequential loops**.
CHARGE = "step: entries run 1 loops one iteration after another, 0 before"


class Entry(NamedTuple):
    """An **Entry** of **Nests** of one line each."""

    lines: tuple[int, ...]
    sequential: int = 0
    routine: str = "m::step"

    # The file that holds the lines, `step.f90` in the preparation.
    source: str = "step.f90"


def write_records(folder: Path, entries, source: str = "", audit=()) -> None:
    """Write the records of a preparation, and the source of its **Nests**."""
    packages = [
        {
            "entries": [
                {
                    "entry_nests": {
                        "routine": entry.routine,
                        "source": str(folder / entry.source),
                        "source_loop_spans": [
                            [line, line] for line in entry.lines
                        ],
                    },
                    "entry": {
                        "region_execution": [
                            {"sequential_loops": entry.sequential}
                        ]
                    },
                }
            ]
        }
        for entry in entries
    ]
    selection = {"rejected": []}
    yields = compute_yield(
        collect_entry_sequential(packages), selection, list(audit)
    )
    records = {
        "prepared.json": {"yields": yields},
        "packages.json": packages,
        "resident/prepared.json": {
            "selection": selection,
            "audit": list(audit),
        },
        "host-accesses.json": list(audit),
    }
    for path, record in records.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(json.dumps(record))
    (folder / "step.f90").write_text(source)


def compare_in_turn(folder: Path, before, now) -> None:
    """Print how a second preparation in one folder compares to the first."""
    preparations: list[Preparation] = []
    for entries, source in (before, now):
        write_records(folder, entries, source)
        preparations.append(read_preparation(folder))
    print_comparison("base", preparations[0], "head", preparations[1])


@pytest.mark.parametrize("sequential", [0, 1])
def test_loop_of_added_entry_is_apart_from_moved_entry(
    tmp_path, capsys, sequential
):
    # The added entry takes the old lines of the first one.
    compare_in_turn(
        tmp_path,
        ([Entry((1,)), Entry((2,))], ONE + TWO),
        (
            [Entry((1,), 1), Entry((2,), sequential), Entry((3,))],
            SUM + ONE + TWO,
        ),
    )
    out = capsys.readouterr().out
    assert "Entries added (1):\n  m::step, lines 1-1 (1 sequential loop)" in out
    assert (
        "Entries moved (2):\n"
        "  m::step, lines 1-1 -> 2-2\n"
        "  m::step, lines 2-2 -> 3-3\n"
    ) in out
    assert "Entries removed" not in out
    assert (CHARGE in out) == bool(sequential)


def test_repeated_nests_pair_in_source_order(tmp_path, capsys):
    pair = ONE + TWO
    compare_in_turn(
        tmp_path,
        ([Entry((3, 4)), Entry((5, 6)), Entry((7,))], "\n\n" + pair * 2 + SUM),
        ([Entry((5,)), Entry((3, 4)), Entry((1, 2))], pair * 2 + SUM),
    )
    assert (
        "Entries moved (3):\n"
        "  m::step, lines 3-3, 4-4 -> 1-1, 2-2\n"
        "  m::step, lines 5-5, 6-6 -> 3-3, 4-4\n"
        "  m::step, lines 7-7 -> 5-5\n"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("before", "now", "source"),
    [
        ([Entry((1,))], [Entry((3,)), Entry((4,))], SUM * 2 + ONE * 2),
        ([Entry((1, 2))], [Entry((3,)), Entry((4,))], SUM * 2 + ONE + TWO),
        ([Entry((1,)), Entry((2,))], [Entry((3, 4))], SUM * 2 + ONE + TWO),
        ([Entry((1, 2))], [Entry((3, 4))], SUM * 2 + TWO + ONE),
        ([Entry((1,))], [Entry((3,))], SUM),
        ([Entry((1,))], [Entry((3,), routine="n::step")], SUM * 2 + ONE),
    ],
    ids=[
        "ambiguous",
        "split",
        "merged",
        "reordered",
        "source cut off",
        "other module",
    ],
)
def test_entry_without_clear_partner_charges_added_loop(
    tmp_path, capsys, before, now, source
):
    compare_in_turn(
        tmp_path, (before, ONE + TWO), ([Entry((2,), 1), *now], source)
    )
    out = capsys.readouterr().out
    assert CHARGE in out
    assert "Entries removed" in out
    assert "Entries moved" not in out


@pytest.mark.parametrize("reverse", [False, True])
def test_entry_that_two_sources_place_differently_has_no_partner(
    tmp_path, capsys, reverse
):
    (tmp_path / "other.f90").write_text(ONE + TWO)
    copies = [Entry((2,)), Entry((2,), source="other.f90")]
    if reverse:
        copies.reverse()

    compare_in_turn(tmp_path, ([Entry((1,))] * 2, ONE), (copies, TWO + ONE))
    out = capsys.readouterr().out
    assert "Entries removed (2)" in out
    assert "Entries moved" not in out


def test_preparation_before_located_host_code_uses_its_audit(tmp_path, capsys):
    call = {
        "routine": "m::step",
        "source": "/out/rewritten/0f3a91c2b7d4_step.f90",
        "first_line": 14,
        "last_line": 14,
        "text": "CALL show(x)",
        "access": "leave",
    }
    earlier, later = tmp_path / "earlier", tmp_path / "later"
    write_records(earlier, [], audit=[{**call, "unless": "show is bump"}])
    write_records(later, [], audit=[call])

    # Yields once named the statement alone.
    record = earlier / "prepared.json"
    prepared = json.loads(record.read_text())
    prepared["yields"]["leaves"] = ["step: CALL show(x)"]
    del prepared["yields"]["rejected"]
    record.write_text(json.dumps(prepared))

    print_comparison(
        "base", read_preparation(earlier), "head", read_preparation(later)
    )
    assert (
        "CALL show(x) (step.f90, line 14) now ends the stay on the device "
        "unconditionally, before only unless show is bump"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("path", "text", "message"),
    [
        ("packages.json", None, "packages.json is missing"),
        ("packages.json", "[", "packages.json does not read"),
        ("packages.json", '[{"entries": [{}]}]', "lacks entry_nests"),
        ("prepared.json", "{}", "does not say what its preparation yields"),
        ("prepared.json", '{"yields": {}}', "lacks gather_accesses"),
        ("resident/prepared.json", '{"selection": 1}', "no selection record"),
    ],
)
def test_incomplete_preparation_names_its_record(tmp_path, path, text, message):
    write_records(tmp_path, [Entry((1,))], ONE)
    (tmp_path / path).unlink()
    if text is not None:
        (tmp_path / path).write_text(text)

    with pytest.raises(ValueError, match=message):
        read_preparation(tmp_path)
