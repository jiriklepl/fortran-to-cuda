"""
`scripts/check_elmm.py`: its comparisons on records and generated files
written here, and the whole command on small temporary repositories that hold
the compiler, `benchmarks/cdu` and a tiny application.

Two tests prepare CDU, to run the command on a real application.
The other tests that prepare use the tiny application, which takes a fraction
of CDU's time.
"""

import fcntl
import json
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from itertools import combinations, product
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.files import make_distinct_name
from compiler.resident.yields import (
    EntryKey,
    collect_entry_sequential,
    compute_yield,
)
from compiler.tests.resident_application_support import find_fortran_compiler
from scripts.check_elmm import (
    CANNOT_COMPARE,
    OTHER_ENTRIES,
    SAME,
    UNMET,
    WORSE,
    SetupError,
    Side,
    compare_files,
    compare_preparations,
    print_refusals,
    read_preparation,
)
from scripts.tests.git_support import ROOT, read_environment
from scripts.tests.git_support import Repository as GitRepository

# The command, relative to a repository.
CHECK_SCRIPT = Path("scripts/check_elmm.py")
CDU = "benchmarks/cdu/cdu.toml"

# The tiny application's description and its source with the nest, in the
# repositories; the test data is in `TINY_DATA`.
TINY = "tiny/tiny.toml"
TINY_SOURCE = "tiny/src/tiny.f90"
TINY_DATA = Path(__file__).parent / "tiny"

# Relative to the temporary directory used by the repository fixture.
PREPARATION_LOCK = Path("cache/ftc/check-elmm/prepare.lock")

# Variables that name folders where the preprocessor looks for headers.
HEADER_PATHS = ("CPATH", "C_INCLUDE_PATH")

# Seconds to wait for progress and between checks of a running comparison.
PROGRESS_TIMEOUT = 60
POLL_INTERVAL = 0.05

# The tests that prepare run the compiler's preprocessing.
needs_fortran = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)


def make_entry(routine, *spans, directory="/out", sequential=0):
    """
    Make the record of an **Entry** whose **Entry nests** have `spans`.

    Its paths lie in `directory`.
    """
    return {
        "entry_nests": {
            "routine": routine,
            "source": f"{directory}/configured/step.f90",
            "source_loop_spans": [list(span) for span in spans],
        },
        "directory": f"{directory}/entries/a1",
        "entry": {"region_execution": [{"sequential_loops": sequential}]},
    }


def write_preparation(folder, entries, rejected=(), audit=(), *, source=None):
    """
    Write the records of a preparation of `entries` into `folder`, where
    `rejected` are the routines of **Nests** that stay on the host, or their
    records.

    Returns the side whose preparation it is.
    """
    side = Side(folder.name, "0" * 40, folder)
    packages = [{"entries": [entry]} for entry in entries]
    if source is not None:
        path = side.preparation / "step.f90"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        for entry in entries:
            entry["entry_nests"]["source"] = str(path)

    selection = {
        "rejected": [
            {"routine": nest, "reason": "Cannot parallelize"}
            if isinstance(nest, str)
            else nest
            for nest in rejected
        ]
    }
    audit_list = list(audit)
    records = {
        "prepared.json": {
            "yields": compute_yield(
                collect_entry_sequential(packages), selection, audit_list
            ),
            "packages": str(side.preparation / "packages.json"),
        },
        "packages.json": packages,
        "resident/prepared.json": {"selection": selection, "audit": audit_list},
        "host-accesses.json": audit_list,
    }
    for path, record in records.items():
        file = side.preparation / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(record))
    return side


def compare_sides(base: Side, head: Side) -> int:
    """Compare two fixture preparations and return the exit status."""
    return compare_preparations(
        base.label, read_preparation(base), head.label, read_preparation(head)
    )


ENTRIES = [
    make_entry("m::step", (10, 20)),
    make_entry("m::walls", (5, 8), (9, 12)),
]


def test_same_entries_and_yield_exit_0(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base", [dict(entry, region={}) for entry in ENTRIES]
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::walls", (5, 8), (9, 12), directory="/other"),
            make_entry("m::step", (10, 20), directory="/other"),
        ],
    )

    assert compare_sides(base, head) == SAME
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 2 entries covering 3 nests\n"
        "head yields what base does, with the same entries.\n"
    )


def test_comparison_keeps_entries_read_before_reusing_directory(
    tmp_path, capsys
):
    side = write_preparation(tmp_path, ENTRIES)
    before = read_preparation(side)
    write_preparation(tmp_path, ENTRIES[:1], rejected=["m::walls"])

    assert (
        compare_preparations("base", before, "head", read_preparation(side))
        == WORSE
    )
    out = capsys.readouterr().out
    assert "base: 2 entries covering 3 nests" in out
    assert "head: 1 entries covering 1 nests" in out
    assert "Entries removed (1):" in out
    assert "m::walls, lines 5-8, 9-12" in out


FIRST = "do i=1,n; x(i)=1; end do\n"
SECOND = "do i=1,n; y(i)=2; end do\n"
THIRD = "do i=1,n; z(i)=0; end do\n"


@pytest.mark.parametrize(
    ("sequential", "status"), [(0, OTHER_ENTRIES), (1, WORSE)]
)
def test_added_loop_is_separate_from_moved_entry_at_reused_range(
    tmp_path, capsys, sequential, status
):
    base = write_preparation(
        tmp_path / "base",
        [make_entry("m::step", (1, 1)), make_entry("m::step", (2, 2))],
        source=FIRST + SECOND,
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::step", (1, 1), sequential=1),
            make_entry("m::step", (2, 2), sequential=sequential),
            make_entry("m::step", (3, 3)),
        ],
        source=THIRD + FIRST + SECOND,
    )

    assert compare_sides(base, head) == status
    out = capsys.readouterr().out
    assert "Entries added (1):\n  m::step, lines 1-1 (1 sequential loop)" in out
    assert (
        "Entries moved (2):\n  m::step, lines 1-1 -> 2-2\n  m::step, lines 2-2 -> 3-3"
        in out
    )
    assert "Entries removed" not in out
    if sequential:
        assert (
            "step: entries run 1 loops one iteration after another, 0 before"
            in out
        )


def test_moves_pair_repeated_nests_in_source_order_when_directory_is_reused(
    tmp_path, capsys
):
    # The second copy takes the first copy's lines.
    # Packages arrive in reverse order in the head preparation.
    pair = FIRST + SECOND
    base = write_preparation(
        tmp_path,
        [
            make_entry("m::step", (3, 3), (4, 4)),
            make_entry("m::step", (5, 5), (6, 6)),
            make_entry("m::step", (7, 7)),
        ],
        source="\n\n" + pair * 2 + THIRD,
    )
    before = read_preparation(base)
    head = write_preparation(
        tmp_path,
        [
            make_entry("m::step", (5, 5)),
            make_entry("m::step", (3, 3), (4, 4)),
            make_entry("m::step", (1, 1), (2, 2)),
        ],
        source=pair * 2 + THIRD,
    )

    assert (
        compare_preparations("base", before, "head", read_preparation(head))
        == SAME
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
        ([(1,)], [(3,), (4,)], THIRD + THIRD + FIRST + FIRST),
        ([(1, 2)], [(3,), (4,)], THIRD + THIRD + FIRST + SECOND),
        ([(1,), (2,)], [(3, 4)], THIRD + THIRD + FIRST + SECOND),
        ([(1, 2)], [(3, 4)], THIRD + THIRD + SECOND + FIRST),
        ([(1,)], [(3,)], None),
        ([(1,)], [(3,)], THIRD),
    ],
    ids=["ambiguous", "split", "merge", "reordered", "missing", "truncated"],
)
def test_unresolved_removal_charges_added_loop_to_routine(
    tmp_path, capsys, before, now, source
):
    def make_entries(groups):
        return [
            make_entry("m::step", *((line, line) for line in group))
            for group in groups
        ]

    base = write_preparation(
        tmp_path / "base", make_entries(before), source=FIRST + SECOND
    )
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::step", (2, 2), sequential=1), *make_entries(now)],
        source=source,
    )

    assert compare_sides(base, head) == WORSE
    out = capsys.readouterr().out
    assert (
        "step: entries run 1 loops one iteration after another, 0 before" in out
    )
    assert "Entries removed" in out
    assert "Entries moved" not in out


@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_spans_require_consistent_sources(
    tmp_path, capsys, conflict, reverse
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::step", (1, 1))] * 2, source=FIRST
    )
    source = tmp_path / "configured/step.f90"
    source.parent.mkdir()
    source.write_text(SECOND + FIRST)
    if conflict:
        other = tmp_path / "other/configured/step.f90"
        other.parent.mkdir(parents=True)
        other.write_text(FIRST + SECOND)

    entries = [
        make_entry("m::step", (2, 2), directory=tmp_path),
        make_entry("m::step", (2, 2), directory=tmp_path / "other"),
    ]
    if reverse:
        entries.reverse()

    head = write_preparation(tmp_path / "head", entries)
    assert compare_sides(base, head) == OTHER_ENTRIES
    out = capsys.readouterr().out
    assert "Entries removed (2)" in out
    assert "Entries moved" not in out


def test_partial_evidence_rules_out_pairing_different_nests_at_same_lines(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::step", (1, 1))], source=FIRST
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::step", (1, 1)),
            make_entry("m::step", (2, 2), sequential=1),
            make_entry("m::step", (3, 3)),
        ],
        source=SECOND + FIRST,
    )

    assert compare_sides(base, head) == WORSE
    assert "Entries removed (1)" in capsys.readouterr().out


def test_missing_copy_cannot_prove_move(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::step", (1, 1))], source=FIRST
    )
    # The source stops before line 3, which could hold another copy.
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::step", (2, 2)),
            make_entry("m::step", (3, 3), sequential=1),
        ],
        source=SECOND + FIRST,
    )

    assert compare_sides(base, head) == WORSE
    assert "Entries moved" not in capsys.readouterr().out


def test_same_named_routines_cannot_exchange_entries(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::step", (1, 1))], source=FIRST
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("other::step", (2, 2)),
            make_entry("m::step", (1, 1), sequential=1),
        ],
        source=SECOND + FIRST,
    )

    assert compare_sides(base, head) == WORSE
    out = capsys.readouterr().out
    assert "Entries moved" not in out
    assert "Entries removed (1):\n  m::step, lines 1-1" in out


def test_same_counts_in_other_entries_exit_2(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", ENTRIES)
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::step", (10, 20)),
            make_entry("m::walls", (5, 8)),
            make_entry("m::walls", (9, 12)),
        ],
    )

    assert compare_sides(base, head) == OTHER_ENTRIES
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 3 entries covering 3 nests\n"
        "Entries added (2):\n"
        "  m::walls, lines 5-8\n"
        "  m::walls, lines 9-12\n"
        "Entries removed (1):\n"
        "  m::walls, lines 5-8, 9-12\n"
        "head yields no less than base, with other entries.\n"
    )


def test_worse_yield_exits_1_and_lists_entries_too(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", ENTRIES)
    head = write_preparation(
        tmp_path / "head", ENTRIES[1:], rejected=["m::step"]
    )

    assert compare_sides(base, head) == WORSE
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 1 entries covering 2 nests\n"
        "Worse than base:\n"
        "  step: 1 loop nests stay on the host, 0 before (Cannot parallelize)\n"
        "Entries removed (1):\n"
        "  m::step, lines 10-20\n"
        "Nests on the host that differ from base:\n"
        "  m::step:\n"
        "    now: Cannot parallelize\n"
        "head yields less than base.\n"
    )

    # The other way round, the yield is better and the entry added.
    assert compare_sides(head, base) == OTHER_ENTRIES
    assert "Better than head:\n  step: 0 loop nests stay on the host" in (
        capsys.readouterr().out
    )


def test_added_entry_with_sequential_loops_and_gather_exits_2(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4))], rejected=["m::ib"]
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::ib", (1, 4)),
            make_entry("m::ib", (10, 14), sequential=1),
            make_entry("m::ib", (20, 24), sequential=2),
        ],
        audit=[
            {
                "routine": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            },
            {
                "routine": "m::ib::fort_gath1_count",
                "text": "t = size(p(e)%ip)",
                "access": "read",
            },
        ],
    )

    assert compare_sides(base, head) == OTHER_ENTRIES
    out = capsys.readouterr().out
    assert "Worse than base:" not in out
    assert (
        "Better than base:\n  ib: 0 loop nests stay on the host, 1 before\n"
        in out
    )
    assert (
        "Gather cost:\n"
        "  ib: gather runs 2 host statements taking arrays from the device, "
        "0 before\n" in out
    )
    assert (
        "Entries added (2):\n"
        "  m::ib, lines 10-14 (1 sequential loop)\n"
        "  m::ib, lines 20-24 (2 sequential loops)\n" in out
    )
    assert "head yields no less than base, with other entries.\n" in out


def test_matched_entry_sequential_increase_exits_1_beside_added_entry(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4), sequential=0)]
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::ib", (1, 4), sequential=1),
            make_entry("m::ib", (10, 14), sequential=1),
        ],
    )

    assert compare_sides(base, head) == WORSE
    out = capsys.readouterr().out
    assert (
        "Worse than base:\n"
        "  ib: entries run 1 loops one iteration after another, 0 before\n"
        in out
    )


def test_removed_and_added_entry_with_sequential_increase_exits_1(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4), sequential=0)]
    )
    head = write_preparation(
        tmp_path / "head", [make_entry("m::ib", (2, 5), sequential=1)]
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "Worse than base:\n"
        "  ib: entries run 1 loops one iteration after another, 0 before\n"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize("line", [1, 2])
def test_gather_increase_without_added_entry_exits_1_with_statements(
    tmp_path, capsys, line
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 1))], source=FIRST
    )
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (line, line))],
        source="\n" * (line - 1) + FIRST,
        audit=[
            {
                "routine": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            }
        ],
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "Worse than base:\n"
        "  ib: gather runs 1 host statements taking arrays from the device, "
        "0 before\n"
        "      c(n) = p(e)%c\n" in capsys.readouterr().out
    )


def test_added_entry_in_other_module_cannot_exempt_moved_entry_gather(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 1))], source=FIRST
    )
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (2, 2)), make_entry("other::ib", (1, 1))],
        source=SECOND + FIRST,
        audit=[
            {
                "routine": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            }
        ],
    )

    assert compare_sides(base, head) == WORSE
    out = capsys.readouterr().out
    assert "ib: gather runs 1 host statements" in out
    assert "Gather cost" not in out


def test_gather_decrease_reports_as_better(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base",
        [make_entry("m::ib", (1, 4))],
        audit=[
            {
                "routine": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            }
        ],
    )
    head = write_preparation(tmp_path / "head", [make_entry("m::ib", (1, 4))])

    assert compare_sides(base, head) == SAME
    assert (
        "Better than base:\n"
        "  ib: gather runs 0 host statements taking arrays from the device, "
        "1 before\n" in capsys.readouterr().out
    )


def test_leave_in_gather_routine_exits_1(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", [make_entry("m::ib", (1, 4))])
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (1, 4)), make_entry("m::ib", (10, 14))],
        audit=[
            {
                "routine": "m::ib::fort_gath1",
                "text": "CALL bad(a)",
                "access": "leave",
            }
        ],
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "ib::fort_gath1: 1 host statements end the stay on the device, "
        "0 before" in capsys.readouterr().out
    )


# A call that ends the stay on the device, as an audit finds it.
CALL_CB = {
    "routine": "m::step",
    "source": "/out/rewritten/0f3a91c2b7d4_step.f90",
    "first_line": 14,
    "last_line": 14,
    "text": "CALL cb(x)",
    "access": "leave",
}


def test_base_before_located_host_code_is_read_from_its_records(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", ENTRIES, audit=[{**CALL_CB, "unless": "cb is bump"}]
    )

    # The yield as preparations wrote it before it said where host code is.
    record = base.preparation / "prepared.json"
    prepared = json.loads(record.read_text())
    prepared["yields"]["leaves"] = ["step: CALL cb(x)"]
    del prepared["yields"]["rejected"]
    record.write_text(json.dumps(prepared))
    head = write_preparation(tmp_path / "head", ENTRIES, audit=[CALL_CB])

    assert compare_sides(base, head) == WORSE
    assert (
        "Worse than base:\n"
        "  m::step: CALL cb(x) (step.f90, line 14) now ends the stay on the "
        "device unconditionally, before only unless cb is bump\n"
    ) in capsys.readouterr().out


def test_report_lists_changed_host_code_with_lines_and_conditions(
    tmp_path, capsys
):
    calls = [
        {**CALL_CB, "first_line": line, "last_line": line} for line in (14, 30)
    ]
    base = write_preparation(
        tmp_path / "base",
        ENTRIES,
        audit=[{**call, "access": "publish"} for call in calls],
    )
    head = write_preparation(
        tmp_path / "head",
        ENTRIES,
        audit=[{**call, "unless": "cb is bump"} for call in calls],
    )

    assert compare_sides(base, head) == WORSE
    out = capsys.readouterr().out
    assert (
        "Host code that ends the stay or brings every value back:\n"
        "  2 end the stay on the device, 0 of them unconditionally; "
        "0 before, 0 unconditionally\n"
        "  m::step, ending the stay on the device:\n"
        "    added, conditional: CALL cb(x) (step.f90, line 14) unless cb is "
        "bump\n"
        "    added, conditional: CALL cb(x) (step.f90, line 30) unless cb is "
        "bump\n"
        "  0 bring every value back, 0 of them unconditionally; "
        "2 before, 2 unconditionally\n"
        "  m::step, bringing every value back:\n"
        "    removed, unconditional: CALL cb(x) (step.f90, line 14)\n"
        "    removed, unconditional: CALL cb(x) (step.f90, line 30)\n"
    ) in out


def test_report_notes_split_nest_inside_one_of_base_beside_entries(
    tmp_path, capsys
):
    def nest(first, last, reason):
        return {
            "routine": "m::step",
            "first_line": first,
            "last_line": last,
            "reason": f"/out/extracted/fort_inline_1.f90:3: {reason}",
        }

    base = write_preparation(
        tmp_path / "base", ENTRIES, rejected=[nest(30, 90, "unresolved helper")]
    )
    head = write_preparation(
        tmp_path / "head",
        ENTRIES,
        rejected=[nest(32, 40, "needs a definition"), nest(85, 95, "too wide")],
    )

    assert compare_sides(base, head) == WORSE
    assert capsys.readouterr().out.endswith(
        "Nests on the host that differ from base:\n"
        "  m::step:\n"
        "    before: lines 30-90: unresolved helper\n"
        "    now: lines 32-40: needs a definition (inside lines 30-90 before)\n"
        "    now: lines 85-95: too wide\n"
        "head yields less than base.\n"
    )


def test_incomplete_preparation_names_revision_and_report(tmp_path):
    base = write_preparation(tmp_path / "base", ENTRIES)
    record = base.preparation / "prepared.json"

    record.write_text(json.dumps({"packages": "packages.json"}))
    with pytest.raises(SetupError) as error:
        read_preparation(base)
    assert str(error.value) == (
        f"the preparation of base ({'0' * 40}) is incomplete: {record} does "
        "not say what its preparation yields: prepare it again; "
        f"its report is in {base.folder}"
    )

    record.unlink()
    with pytest.raises(SetupError, match=f"{record} is missing"):
        read_preparation(base)


def test_null_selection_is_incomplete_preparation(tmp_path):
    base = write_preparation(tmp_path / "base", ENTRIES)
    record = base.preparation / "resident/prepared.json"
    record.write_text(json.dumps({"selection": None}))

    with pytest.raises(SetupError) as error:
        read_preparation(base)
    assert f"base ({base.commit}) is incomplete" in str(error.value)
    assert "selection" in str(error.value)
    assert f"its report is in {base.folder}" in str(error.value)


def test_entry_with_old_routine_key_is_incomplete_preparation(tmp_path):
    base = write_preparation(tmp_path / "base", ENTRIES)
    packages = base.preparation / "packages.json"
    entry = make_entry("m::step", (1, 3))
    nests = entry["entry_nests"]
    nests["procedure"] = nests.pop("routine")
    packages.write_text(json.dumps([{"entries": [entry]}]))

    with pytest.raises(
        SetupError, match="is incomplete: a record lacks 'routine'"
    ):
        read_preparation(base)


def write_generated(folder, files, entries=None, sources=(), rewritten=None):
    """
    Write a preparation of generated `files`, texts by path, into `folder`.

    `entries` gives the **Routine key** and lines of the **Entry** in each
    of its folders. The lines are those of `configured/step.f90` in `folder`.
    `sources` gives the paths of the originals, and `rewritten` the names in
    `resident/sources` of those that the compiler rewrote.
    Returns the side whose preparation it is.
    """
    side = Side(folder.name, "0" * 40, folder)
    side.preparation.mkdir(parents=True)
    records = {
        "resident/entries/device-entries.json": {
            "entries": [
                {
                    **make_entry(key.routine, *key.spans, directory=folder),
                    "directory": str(side.preparation / directory),
                }
                for directory, key in (entries or {}).items()
            ]
        },
        "prepared.json": {
            "sources": [
                {
                    "original": str(folder / path),
                    "resident": str(
                        side.preparation / "resident/sources" / rewritten[path]
                        if rewritten and path in rewritten
                        else folder / path
                    ),
                }
                for path in sources
            ]
        },
    }
    texts = {path: json.dumps(record) for path, record in records.items()}
    for path, text in {**files, **texts}.items():
        file = side.preparation / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    return side


# The folders of two **Entries**.
STEP = "resident/entries/0f3a91c2b7d40011"
WALLS = "resident/entries/77aa91c2b7d40022"

STEP_ENTRY = {STEP: EntryKey("m::step", ((10, 20),))}
BOTH_ENTRIES = {**STEP_ENTRY, WALLS: EntryKey("m::walls", ((5, 8),))}


def test_files_on_one_side_are_listed_with_counts_for_each(tmp_path, capsys):
    base = write_generated(
        tmp_path / "base",
        {
            f"{STEP}/shared_entry.cu": "int step;\n",
            f"{WALLS}/shared_entry.cu": "int walls;\n",
            f"{WALLS}/runtime.hpp": "#pragma once\n",
            "resident/sources/flow.f90": "module flow\n",
        },
        BOTH_ENTRIES,
    )
    head = write_generated(
        tmp_path / "head",
        {
            f"{STEP}/shared_entry.cu": "int step;\n",
            "resident/sources/flow.f90": "module flow\n",
            "application/extra.f90": "module extra\n",
        },
        STEP_ENTRY,
    )

    compare_files(base, head)
    assert capsys.readouterr().out == (
        "Generated files: 2 compared, 0 changed, 2 only in base, "
        "1 only in head\n"
        "Generated files only in base (2):\n"
        f"  {WALLS}/runtime.hpp (m::walls, lines 5-8)\n"
        f"  {WALLS}/shared_entry.cu (m::walls, lines 5-8)\n"
        "Generated files only in head (1):\n"
        "  application/extra.f90\n"
    )


def write_step(
    folder,
    *,
    digit,
    graph,
    member="3",
    site="5338653481534593679",
    digest="a" * 64,
    source="flow.f90",
):
    """
    Write a preparation of one **Entry** whose hashes consist of `digit`.

    Its graph IDs start with `graph`. The other values are ones that a
    comparison must not take for a hash or an ID.
    """
    name = digit * 12
    trace = digit * 64
    copied = "export/src/flow.f90"
    copy = f"resident/configured/{make_distinct_name(folder / copied)}"
    return write_generated(
        folder,
        {
            f"resident/entries/{digit * 16}/shared_entry.cu": dedent(f"""\
                // Compiler numerical build contract: separate-v1 {trace}
                namespace generated_kernels::fort_shared_{name} {{}}
                extern "C" int cpp_fort_shared_{name}(fort_scope_t c) {{
                    fort_scoped::TracePosition fort_entry_trace(c, "{trace}", "");
                    fort_scoped::TracePosition fort_worker_trace(c, "{trace}", fort_gpu ? "{trace}" : "{trace}");
                    fort_worker_trace.implementation("{trace}");
                    std::cerr << "{folder}/preparation/resident/extracted/fort_inline_{name}.f90:9: DO stride";
                    std::cerr << "{folder}/preparation/{copy}:9: DO stride";
                    std::cerr << "{folder}/preparation/resident/entries/{digit * 16}/runtime.hpp";
                    return fort_scope_graph_enqueue_v1(c, {graph}1ULL, tasks, {member});
                    CHECK(fort_scope_graph_enqueue_members_v1(c, {graph}2ULL, &kernel, {member}));
                }}
                """),
            f"resident/extracted/fort_inline_{name}.f90": dedent(f"""\
                module fort_inline_{name}
                end module fort_inline_{name}
                """),
            copy: dedent(f"""\
                print *, "{folder}/export/src/{source}"
                print *, "{digest}"
                """),
            "resident/sources/flow.f90": dedent(f"""\
                use fort_shared_{name}, only: fort_device_run => run
                use flow, only: fort_{digit * 16} => long_name
                call resident%work({site}_c_int64_t, fort_{digit * 16})
                """),
        },
        {f"resident/entries/{digit * 16}": EntryKey("m::step", ((10, 20),))},
        [copied],
    )


def test_roots_hashes_and_graph_ids_do_not_count(tmp_path, capsys):
    base = write_step(tmp_path / "base", digit="a", graph="1236711829371856")
    head = write_step(tmp_path / "cache/f0/head", digit="7", graph="98")

    compare_files(base, head)
    assert capsys.readouterr().out == (
        "Generated files: 4 compared, 0 changed, 0 only in base, "
        "0 only in head\n"
    )


@pytest.mark.parametrize(
    ("change", "file"),
    [
        ({"site": "5338653481534593670"}, "resident/sources/flow.f90"),
        ({"member": "4"}, f"resident/entries/{'a' * 16}/shared_entry.cu"),
        ({"digest": "b" * 64}, "resident/configured/"),
        ({"source": "walls.f90"}, "resident/configured/"),
    ],
    ids=["long-integer", "statement", "digest-in-source", "path"],
)
def test_value_beside_masked_ones_counts_as_changed(
    tmp_path, capsys, change, file
):
    base = write_step(tmp_path / "base", digit="a", graph="12")
    head = write_step(tmp_path / "head", digit="a", graph="12", **change)

    compare_files(base, head)
    out = capsys.readouterr().out
    assert "4 compared, 1 changed" in out
    assert f"\n  {file}" in out


@pytest.mark.parametrize(
    "path",
    [
        "application/src/flow.f90",
        f"{STEP}/shared_entry.cu",
        f"{STEP}/runtime.hpp",
    ],
)
def test_change_in_each_file_type_names_file(tmp_path, capsys, path):
    files = {
        "application/src/flow.f90": "x = 1\n",
        f"{STEP}/shared_entry.cu": "x = 1;\n",
        f"{STEP}/runtime.hpp": "x = 1;\n",
        f"{STEP}/compiler-report.json": "{}\n",
    }
    base = write_generated(tmp_path / "base", files)
    head = write_generated(
        tmp_path / "head",
        {
            **files,
            path: files[path].replace("1", "2"),
            f"{STEP}/compiler-report.json": "[]\n",
        },
    )

    compare_files(base, head)
    assert capsys.readouterr().out == (
        "Generated files: 3 compared, 1 changed, 0 only in base, "
        "0 only in head\n"
        "Generated files changed (1):\n"
        f"  {path}\n"
    )


class Written(NamedTuple):
    """The files of an **Entry** at one line."""

    # The first digits of its hash.
    digits: str

    line: int
    nests: str
    cuda: str
    routine: str = "m::step"


def write_entries(folder, *entries, files=None, source=None):
    """
    Write a preparation of `entries` and other `files`.

    The `source` that their lines refer to has the nests of each on its line,
    if not given.
    """
    texts = dict(files or {})
    keys = {}
    lines = {}
    for entry in entries:
        directory = f"resident/entries/{entry.digits}0000"
        keys[directory] = EntryKey(entry.routine, ((entry.line, entry.line),))
        lines[entry.line] = entry.nests.strip()
        texts |= {
            f"{directory}/shared_entry.cu": entry.cuda,
            f"{directory}/runtime.hpp": "#pragma once\n",
            f"resident/extracted/fort_inline_{entry.digits}.f90": entry.nests,
        }

    configured = folder / "configured/step.f90"
    configured.parent.mkdir(parents=True)
    configured.write_text(
        source
        or "\n".join(lines.get(line, "") for line in range(1, max(lines) + 1))
    )
    return write_generated(folder, texts, keys)


ONE = "x = 1;\n"
TWO = "x = 2;\n"

# How the code of an **Entry** can change, and which of its files do.
CHANGES = pytest.mark.parametrize(
    ("nests", "cuda", "changed"),
    [
        (FIRST, ONE, []),
        (FIRST, TWO, ["shared_entry.cu"]),
        (FIRST + "\n", ONE, ["fort_inline_"]),
        (FIRST + "\n", TWO, ["shared_entry.cu", "fort_inline_"]),
    ],
    ids=["same", "other-cuda", "other-nests", "both"],
)


def write_same_source(folder, *entries):
    """
    Write `entries` whose source has the same nests on every line.

    It also names its folder, as `__FILE__` does.
    """
    source = f'{FIRST * 30}print *, "{folder}/export/step.f90"\n'
    return write_entries(folder, *entries, source=source)


# The lines of two **Entries** in the head, by what happened to its source.
# In the base, they are at lines 10 and 20.
HEAD_LINES = {
    "same": (10, 20),
    # The first takes the line of the second.
    "moved": (20, 30),
    # Each takes the line of the other.
    "reordered": (20, 10),
}


class PairedCase(NamedTuple):
    """An **Entry** of both sides and another one beside it."""

    # A key of `HEAD_LINES`.
    source: str

    # Which of "routine", "text" and "cuda" differ between the two.
    # The text is that of their nests in the source.
    apart: tuple[str, ...]

    # What changed in the **Entry**: "nothing", "cuda" or "text".
    change: str

    # Which sides have the other one: "both", "base" or "head".
    other: str

    # Which of the two the **Entry** is in the base: "first" or "second".
    position: str

    def format(self) -> str:
        """Write the choices as a test ID."""
        apart = "+".join(self.apart) or "alike"
        return "-".join(
            (self.source, apart, self.change, self.other, self.position)
        )

    def has_answer(self) -> bool:
        """Say whether the files tell which **Entry** is the same."""
        # The text cannot change in a source that is the same.
        if self.source == "same":
            return self.change != "text"
        if "routine" in self.apart:
            return True
        if self.other == "both" or self.change == "nothing":
            return bool(self.apart)
        if self.change == "cuda":
            return "text" in self.apart

        # If only the head has the other one, it can have the old text.
        return "cuda" in self.apart and (
            "text" in self.apart or self.other == "base"
        )

    def write(self, folder: Path, side: str) -> Side:
        """Write the preparation of the base or the head."""
        digit, lines, change, last = "a", HEAD_LINES["same"], "nothing", "\n"
        if side == "head":
            digit, lines, change = "b", HEAD_LINES[self.source], self.change

            # Without this, the source stays the same where **Entries** with
            # equal text exchange their lines.
            if self.source != "same":
                last = "! changed\n"

        line, other_line = lines if self.position == "first" else lines[::-1]
        entry = Written(
            digit * 11 + "1",
            line,
            FIRST,
            "x = 3;\n" if change == "cuda" else ONE,
        )
        other = Written(
            digit * 11 + "2",
            other_line,
            FIRST,
            TWO if "cuda" in self.apart else ONE,
            routine="m::other" if "routine" in self.apart else "m::step",
        )
        texts = {
            line: THIRD if change == "text" else FIRST,
            other_line: SECOND if "text" in self.apart else FIRST,
            40: last,
        }
        return write_entries(
            folder / side,
            entry,
            *([other] if self.other in ("both", side) else []),
            source="".join(texts.get(index, "\n") for index in range(1, 41)),
        )


# Every choice of properties, from none to all three.
APART = [
    properties
    for count in range(4)
    for properties in combinations(("routine", "text", "cuda"), count)
]

PAIRED_CASES = [
    case
    for values in product(
        HEAD_LINES,
        APART,
        ("nothing", "cuda", "text"),
        ("both", "base", "head"),
        ("first", "second"),
    )
    if (case := PairedCase(*values)).has_answer()
]


@pytest.mark.parametrize("case", PAIRED_CASES, ids=PairedCase.format)
def test_entry_pairs_with_itself_beside_other(tmp_path, capsys, case):
    compare_files(case.write(tmp_path, "base"), case.write(tmp_path, "head"))

    out = capsys.readouterr().out
    changed = int(case.change == "cuda")
    alone = {side: 3 if case.other == side else 0 for side in ("base", "head")}
    assert (
        f"{6 if case.other == 'both' else 3} compared, {changed} changed, "
        f"{alone['base']} only in base, {alone['head']} only in head" in out
    )
    assert out.count("aaaaaaaaaaa1") == out.count("bbbbbbbbbbb1") == changed
    assert out.count("aaaaaaaaaaa2") == alone["base"]
    assert out.count("bbbbbbbbbbb2") == alone["head"]


def test_change_with_other_folder_hashes_names_right_entry(tmp_path, capsys):
    # The first two **Entries** have the same nests and code.
    # All lines move by one, so one **Entry** takes the lines of another.
    base = write_entries(
        tmp_path / "base",
        Written("aaaaaaaaaaa1", 9, FIRST, ONE),
        Written("aaaaaaaaaaa2", 10, FIRST, ONE),
        Written("aaaaaaaaaaa3", 11, SECOND, ONE),
    )
    head = write_entries(
        tmp_path / "head",
        Written("bbbbbbbbbbb3", 10, FIRST, ONE),
        Written("bbbbbbbbbbb2", 11, FIRST, ONE),
        Written("bbbbbbbbbbb1", 12, SECOND, TWO),
    )

    compare_files(base, head)
    assert capsys.readouterr().out == (
        "Generated files: 9 compared, 1 changed, 0 only in base, "
        "0 only in head\n"
        "Generated files changed (1):\n"
        "  resident/entries/aaaaaaaaaaa30000/shared_entry.cu "
        "(m::step, lines 11-11) -> "
        "resident/entries/bbbbbbbbbbb10000/shared_entry.cu "
        "(m::step, lines 12-12)\n"
    )


@CHANGES
@pytest.mark.parametrize("shift", [1, 5])
def test_moved_copies_of_repeated_nests_pair_in_order(
    tmp_path, capsys, shift, nests, cuda, changed
):
    def write_copies(folder, copies, line, *, nests=FIRST, cuda=ONE):
        """Write two copies, whose modules a source uses in order."""
        return write_entries(
            folder,
            Written(copies[0], line, nests, f"fort_shared_{copies[0]}\n{cuda}"),
            Written(
                copies[1], line + 1, FIRST, f"fort_shared_{copies[1]}\n{ONE}"
            ),
            files={
                "resident/sources/flow.f90": "".join(
                    f"use fort_shared_{copy}\n" for copy in copies
                )
            },
        )

    base = write_copies(tmp_path / "base", ["aaaaaaaaaaa1", "aaaaaaaaaaa2"], 1)

    # The hashes do not follow the order of the lines.
    head = write_copies(
        tmp_path / "head",
        ["bbbbbbbbbbb2", "bbbbbbbbbbb1"],
        1 + shift,
        nests=nests,
        cuda=cuda,
    )

    compare_files(base, head)
    first, *listed = capsys.readouterr().out.splitlines()
    assert f"7 compared, {len(changed)} changed, 0 only in base" in first
    for file, line in zip(changed, listed[1:], strict=True):
        assert file in line
        assert line.count("(m::step, lines 1-1) -> ") == 1
        assert line.endswith(f"(m::step, lines {1 + shift}-{1 + shift})")


def test_entry_with_same_cuda_from_longer_nests_is_compared(tmp_path, capsys):
    base = write_entries(
        tmp_path / "base", Written("aaaaaaaaaaa1", 1, FIRST, ONE)
    )
    head = write_entries(
        tmp_path / "head",
        Written("bbbbbbbbbbb1", 2, FIRST + "\n", ONE),
        files={"resident/extracted/fort_inline_bbbbbbbbbbb2.f90": SECOND},
    )

    compare_files(base, head)
    assert capsys.readouterr().out == (
        "Generated files: 3 compared, 1 changed, 0 only in base, "
        "1 only in head\n"
        "Generated files changed (1):\n"
        "  resident/extracted/fort_inline_aaaaaaaaaaa1.f90 "
        "(m::step, lines 1-1) -> "
        "resident/extracted/fort_inline_bbbbbbbbbbb1.f90 "
        "(m::step, lines 2-2)\n"
        "Generated files only in head (1):\n"
        "  resident/extracted/fort_inline_bbbbbbbbbbb2.f90\n"
    )


def test_unrelated_nests_outside_entries_are_not_paired(tmp_path, capsys):
    base = write_generated(
        tmp_path / "base",
        {"resident/extracted/fort_inline_aaaaaaaaaaa1.f90": FIRST},
    )
    head = write_generated(
        tmp_path / "head",
        {"resident/extracted/fort_inline_bbbbbbbbbbb1.f90": SECOND},
    )

    compare_files(base, head)
    assert "0 compared, 0 changed, 1 only in base, 1 only in head" in (
        capsys.readouterr().out
    )


@CHANGES
@pytest.mark.parametrize(
    ("write", "line", "missing", "kept"),
    [
        (write_same_source, 2, "aaaaaaaaaaa1", "aaaaaaaaaaa2"),
        # Nothing tells which copy moved.
        (write_entries, 9, "aaaaaaaaaaa2", "aaaaaaaaaaa1"),
    ],
    ids=["same-source", "moved"],
)
def test_missing_copy_of_repeated_nests_is_listed(
    tmp_path, capsys, nests, cuda, changed, write, line, missing, kept
):
    base = write(
        tmp_path / "base",
        Written("aaaaaaaaaaa1", 1, FIRST, ONE),
        Written("aaaaaaaaaaa2", 2, FIRST, ONE),
    )
    head = write(
        tmp_path / "head",
        Written("bbbbbbbbbbb2", line, nests, cuda),
    )

    compare_files(base, head)
    out = capsys.readouterr().out
    assert (
        f"3 compared, {len(changed)} changed, 3 only in base, 0 only in head"
        in out
    )
    assert out.count(missing) == 3
    assert out.count(kept) == len(changed)


@pytest.mark.parametrize(
    ("line", "nests"),
    [(2, FIRST), (1, FIRST), (1, SECOND)],
    ids=["moved", "same-source", "other-nests"],
)
def test_entry_of_other_routine_is_not_paired(tmp_path, capsys, line, nests):
    base = write_entries(
        tmp_path / "base", Written("aaaaaaaaaaa1", 1, FIRST, ONE)
    )
    head = write_entries(
        tmp_path / "head",
        Written("bbbbbbbbbbb1", line, nests, ONE, routine="m::other"),
    )

    compare_files(base, head)
    assert "0 compared, 0 changed, 3 only in base, 3 only in head" in (
        capsys.readouterr().out
    )


def test_repeated_nests_outside_entries_pair_in_order(tmp_path, capsys):
    def write_modules(folder, digit, count):
        """Write modules of the same **Entry nests** without an **Entry**."""
        return write_generated(
            folder,
            {
                f"resident/extracted/fort_inline_{digit * 11}{index}.f90": FIRST
                for index in range(count)
            },
        )

    base = write_modules(tmp_path / "base", "a", 2)
    head = write_modules(tmp_path / "head", "b", 3)

    compare_files(base, head)
    assert capsys.readouterr().out == (
        "Generated files: 2 compared, 0 changed, 0 only in base, "
        "1 only in head\n"
        "Generated files only in head (1):\n"
        "  resident/extracted/fort_inline_bbbbbbbbbbb2.f90\n"
    )


def test_lost_entry_is_not_paired_with_new_copy_in_same_source(
    tmp_path, capsys
):
    base = write_same_source(
        tmp_path / "base",
        Written("aaaaaaaaaaa1", 10, FIRST, ONE),
        Written("aaaaaaaaaaa2", 20, FIRST, ONE),
    )
    head = write_same_source(
        tmp_path / "head",
        Written("bbbbbbbbbbb2", 20, FIRST, TWO),
        Written("bbbbbbbbbbb3", 30, FIRST, ONE),
    )

    compare_files(base, head)
    out = capsys.readouterr().out
    assert "3 compared, 1 changed, 3 only in base, 3 only in head" in out
    assert out.count("aaaaaaaaaaa1") == out.count("bbbbbbbbbbb3") == 3


def test_entries_that_take_lines_of_others_pair_by_their_nests(
    tmp_path, capsys
):
    # The head lost the first of three **Nests**, and the others moved up.
    base = write_entries(
        tmp_path / "base",
        Written("aaaaaaaaaaa1", 10, FIRST, ONE),
        Written("aaaaaaaaaaa2", 20, SECOND, ONE),
        Written("aaaaaaaaaaa3", 30, THIRD, ONE),
    )
    head = write_entries(
        tmp_path / "head",
        Written("bbbbbbbbbbb2", 10, SECOND, ONE),
        Written("bbbbbbbbbbb3", 20, THIRD, ONE),
    )

    compare_files(base, head)
    out = capsys.readouterr().out
    assert "6 compared, 0 changed, 3 only in base, 0 only in head" in out
    assert out.count("aaaaaaaaaaa1") == 3


def test_edit_of_one_source_leaves_lines_of_other_ones(tmp_path, capsys):
    def write_sources(folder, *entries):
        """Write `entries`, where `m::other` has a source of its own."""
        side = write_entries(folder, *entries)
        (folder / "configured/other.f90").write_text(FIRST * 30)
        path = side.preparation / "resident/entries/device-entries.json"
        record = json.loads(path.read_text())
        for entry in record["entries"]:
            nests = entry["entry_nests"]
            if nests["routine"] == "m::other":
                nests["source"] = f"{folder}/configured/other.f90"
        path.write_text(json.dumps(record))
        return side

    # In the edited source, one **Entry** takes the line of another.
    # In the other one, the head has a new copy of an **Entry** that changed.
    base = write_sources(
        tmp_path / "base",
        Written("aaaaaaaaaaa1", 10, FIRST, ONE),
        Written("aaaaaaaaaaa2", 11, SECOND, ONE),
        Written("aaaaaaaaaaa3", 20, FIRST, ONE, routine="m::other"),
    )
    head = write_sources(
        tmp_path / "head",
        Written("bbbbbbbbbbb1", 11, FIRST, ONE),
        Written("bbbbbbbbbbb2", 12, SECOND, ONE),
        Written("bbbbbbbbbbb3", 20, FIRST, TWO, routine="m::other"),
        Written("bbbbbbbbbbb4", 15, FIRST, ONE, routine="m::other"),
    )

    compare_files(base, head)
    out = capsys.readouterr().out
    assert "9 compared, 1 changed, 0 only in base, 3 only in head" in out
    assert out.count("aaaaaaaaaaa3") == out.count("bbbbbbbbbbb3") == 1
    assert out.count("bbbbbbbbbbb4") == 3


def test_moved_entries_of_several_nests_pair_by_all_of_them(tmp_path, capsys):
    def write_nests(folder, line, entries):
        """
        Write a source with three **Nests** from `line` on, and `entries`.

        They give the CUDA of each **Entry** by its folder and by the distance
        between its two **Nests**, of which the first is the same for all.
        """
        source = folder / "configured/step.f90"
        source.parent.mkdir(parents=True)
        source.write_text("\n" * (line - 1) + FIRST + SECOND + THIRD)
        return write_generated(
            folder,
            {
                f"{directory}/shared_entry.cu": cuda
                for (directory, _), cuda in entries.items()
            },
            {
                directory: EntryKey(
                    "m::step",
                    ((line, line), (line + distance, line + distance)),
                )
                for directory, distance in entries
            },
        )

    lost, kept, moved = (
        f"resident/entries/{digits}0000"
        for digits in ("aaaaaaaaaaa1", "aaaaaaaaaaa2", "bbbbbbbbbbb2")
    )
    base = write_nests(tmp_path / "base", 1, {(lost, 1): ONE, (kept, 2): ONE})
    head = write_nests(tmp_path / "head", 2, {(moved, 2): TWO})

    compare_files(base, head)
    out = capsys.readouterr().out
    assert "1 compared, 1 changed, 1 only in base, 0 only in head" in out
    assert f"  {kept}/shared_entry.cu (m::step, lines 1-1, 3-3) -> " in out
    assert f"only in base (1):\n  {lost}/shared_entry.cu" in out


def test_entry_with_other_nests_in_source_pairs_by_lines(tmp_path, capsys):
    base = write_entries(
        tmp_path / "base", Written("aaaaaaaaaaa1", 1, FIRST, ONE)
    )
    head = write_entries(
        tmp_path / "head",
        Written("bbbbbbbbbbb1", 1, SECOND, TWO),
        Written("bbbbbbbbbbb2", 2, THIRD, TWO),
    )

    compare_files(base, head)
    out = capsys.readouterr().out
    assert "3 compared, 2 changed, 0 only in base, 3 only in head" in out
    assert out.count("bbbbbbbbbbb2") == 3


@pytest.mark.parametrize(
    ("without", "having"), [("base", "head"), ("head", "base")]
)
def test_nests_with_entry_on_one_side_keep_their_module(
    tmp_path, capsys, without, having
):
    module = "resident/extracted/fort_inline_0f3a91c2b7d4.f90"
    cuda = f"{STEP}/shared_entry.cu"
    sides = {
        without: write_generated(tmp_path / without, {module: FIRST}),
        having: write_generated(
            tmp_path / having, {module: SECOND, cuda: ONE}, STEP_ENTRY
        ),
    }

    compare_files(sides["base"], sides["head"])
    out = capsys.readouterr().out
    assert "1 compared, 1 changed, " in out
    assert out.endswith(
        f"Generated files only in {having} (1):\n"
        f"  {cuda} (m::step, lines 10-20)\n"
    )


@pytest.mark.parametrize(
    ("key", "old"), [("routine", "procedure"), ("entry_nests", "region")]
)
def test_entry_of_record_with_old_key_is_named(tmp_path, capsys, key, old):
    base = write_generated(
        tmp_path / "base", {f"{STEP}/shared_entry.cu": ONE}, STEP_ENTRY
    )
    record = base.preparation / "resident/entries/device-entries.json"
    record.write_text(record.read_text().replace(f'"{key}"', f'"{old}"'))
    head = write_generated(
        tmp_path / "head", {f"{STEP}/shared_entry.cu": TWO}, STEP_ENTRY
    )

    compare_files(base, head)
    assert capsys.readouterr().out.endswith(
        "Generated files changed (1):\n"
        f"  {STEP}/shared_entry.cu (m::step, lines 10-20)\n"
    )


@pytest.mark.parametrize(
    ("record", "text"),
    [
        ("prepared.json", '{"sources": [{"original": null}]}'),
        ("prepared.json", "{}"),
        ("resident/entries/device-entries.json", '{"entries": [{}]}'),
        ("resident/entries/device-entries.json", None),
    ],
)
def test_record_that_does_not_name_files_cannot_be_compared(
    tmp_path, record, text
):
    side = write_generated(tmp_path / "base", {})
    if text is None:
        (side.preparation / record).unlink()
    else:
        (side.preparation / record).write_text(text)

    with pytest.raises(SetupError, match=f"of base .*{record}"):
        compare_files(side, side)


def test_folders_sharing_first_digits_stay_apart(tmp_path, capsys):
    files = {
        f"resident/entries/aaaaaaaaaaaa000{digit}/shared_entry.cu": "x;\n"
        for digit in range(3)
    }
    base = write_generated(tmp_path / "base", files)
    del files["resident/entries/aaaaaaaaaaaa0001/shared_entry.cu"]
    head = write_generated(tmp_path / "head", files)

    compare_files(base, head)
    assert capsys.readouterr().out == (
        "Generated files: 2 compared, 0 changed, 1 only in base, "
        "0 only in head\n"
        "Generated files only in base (1):\n"
        "  resident/entries/aaaaaaaaaaaa0001/shared_entry.cu\n"
    )


def write_source_copies(folder, texts):
    """
    Write a copy of each source in `texts`, which gives their texts by path.

    As the compiler does, name it by the hash of the source's path.
    """
    return write_generated(
        folder,
        {
            f"resident/configured/{make_distinct_name(folder / source)}": text
            for source, text in texts.items()
        },
        sources=texts,
    )


def test_exchanged_copies_of_same_named_sources_count_as_changed(
    tmp_path, capsys
):
    first, second = "export/one/flow.f90", "export/two/flow.f90"
    base = write_source_copies(tmp_path / "base", {first: "x\n", second: "y\n"})
    head = write_source_copies(tmp_path / "head", {first: "y\n", second: "x\n"})

    compare_files(base, head)
    assert "2 compared, 2 changed, 0 only in base" in capsys.readouterr().out


def test_missing_copy_is_not_paired_with_that_of_other_source(tmp_path, capsys):
    base = write_source_copies(
        tmp_path / "base", {"export/one/flow.f90": "x\n"}
    )
    head = write_source_copies(
        tmp_path / "head", {"export/two/flow.f90": "x\n"}
    )

    compare_files(base, head)
    assert "0 compared, 0 changed, 1 only in base, 1 only in head" in (
        capsys.readouterr().out
    )


def test_rewritten_source_pairs_when_other_of_same_name_is_lost(
    tmp_path, capsys
):
    first, second = "export/one/flow.f90", "export/two/flow.f90"

    # Only the first rewritten source of a name keeps it.
    hashed = make_distinct_name(tmp_path / "base" / second)
    base = write_generated(
        tmp_path / "base",
        {
            "resident/sources/flow.f90": "module one\n",
            f"resident/sources/{hashed}": "module two\n",
        },
        sources=[first, second],
        rewritten={first: "flow.f90", second: hashed},
    )
    head = write_generated(
        tmp_path / "head",
        {"resident/sources/flow.f90": "module two\n"},
        sources=[first, second],
        rewritten={second: "flow.f90"},
    )

    compare_files(base, head)
    assert capsys.readouterr().out == (
        "Generated files: 1 compared, 0 changed, 1 only in base, "
        "0 only in head\n"
        "Generated files only in base (1):\n"
        "  resident/sources/flow.f90\n"
    )


def test_hash_replaced_by_masked_form_counts_as_changed(tmp_path, capsys):
    file = "resident/sources/flow.f90"
    base = write_generated(
        tmp_path / "base", {file: f"use fort_shared_{'0' * 12}\n"}
    )
    head = write_generated(tmp_path / "head", {file: "use fort_shared_*\n"})

    compare_files(base, head)
    assert "1 compared, 1 changed" in capsys.readouterr().out


def write_calls(folder, modules, calls, *, comment="!"):
    """
    Write the interface of an **Entry** in each folder of `modules`.

    A module's name repeats the digit that `modules` gives, and a source calls
    the **Entries** with the digits of `calls` in order.
    """
    files = {
        f"{directory}/shared_interface.f90": dedent(f"""\
            module fort_shared_{digit * 12}
            {comment} {directory}
            end module fort_shared_{digit * 12}
            """)
        for directory, digit in modules.items()
    }
    files["resident/sources/flow.f90"] = "".join(
        f"use fort_shared_{digit * 12}\n" for digit in calls
    )
    return write_generated(folder, files)


@pytest.mark.parametrize(
    ("modules", "calls", "comment", "counts"),
    [
        (
            {STEP: "0", WALLS: "1"},
            "10",
            "!",
            "3 compared, 1 changed, 0 only in base, 0 only in head",
        ),
        (
            {STEP: "0", WALLS: "1"},
            "10",
            "! Changed",
            "3 compared, 3 changed, 0 only in base, 0 only in head",
        ),
        (
            {STEP: "0", "resident/entries/3333333333333333": "3"},
            "03",
            "!",
            "2 compared, 1 changed, 1 only in base, 1 only in head",
        ),
    ],
    ids=["exchanged", "exchanged-and-changed", "replaced"],
)
def test_call_of_other_entry_counts_as_changed(
    tmp_path, capsys, modules, calls, comment, counts
):
    base = write_calls(tmp_path / "base", {STEP: "0", WALLS: "1"}, "01")
    head = write_calls(tmp_path / "head", modules, calls, comment=comment)

    compare_files(base, head)
    out = capsys.readouterr().out
    assert counts in out
    assert "\n  resident/sources/flow.f90\n" in out


def test_call_of_changed_entry_with_other_hash_does_not_count(tmp_path, capsys):
    base = write_calls(tmp_path / "base", {STEP: "0", WALLS: "1"}, "01")
    head = write_calls(
        tmp_path / "head",
        {STEP: "1", WALLS: "0"},
        "10",
        comment="! Changed",
    )

    compare_files(base, head)
    out = capsys.readouterr().out
    assert "3 compared, 2 changed" in out
    assert "flow.f90" not in out


@pytest.mark.parametrize(
    "mention", ["fort_inline_111111111111", "fort_shared_111111111111"]
)
def test_new_mention_of_other_name_changes_one_file(tmp_path, capsys, mention):
    def write_mention(folder, comment):
        """Write two **Entries**, the first with `comment` in its CUDA."""
        files = {"resident/sources/flow.f90": "use fort_shared_111111111111\n"}
        for directory, digit in ((STEP, "0"), (WALLS, "1")):
            name = digit * 12
            files |= {
                f"{directory}/shared_entry.cu": f"namespace fort_shared_{name}\n",
                f"{directory}/shared_interface.f90": (
                    f"module fort_shared_{name}\n"
                ),
            }
        files[f"{STEP}/shared_entry.cu"] = (
            f"// {comment}\nnamespace fort_shared_000000000000\n"
        )
        return write_generated(folder, files, BOTH_ENTRIES)

    # The base has no name there, or another one with the same masked text.
    head = write_mention(tmp_path / "head", mention)
    for before in ("no name", mention.replace("1", "0")):
        base = write_mention(tmp_path / before.replace(" ", "-"), before)
        compare_files(base, head)
        assert capsys.readouterr().out.endswith(
            "Generated files changed (1):\n"
            f"  {STEP}/shared_entry.cu (m::step, lines 10-20)\n"
        )


def write_mention_of_copy(folder, source, *, entry):
    """
    Write a text that names the copy of `source`, one of two of that name.

    With `entry`, the CUDA of an **Entry** names the copy of the first too.
    """
    sources = ["export/one/flow.f90", "export/two/flow.f90"]
    copies = {
        name: f"{folder}/preparation/resident/configured/"
        + make_distinct_name(folder / name)
        for name in sources
    }
    files = {"resident/sources/walls.f90": f"! {copies[source]}\n"}
    if entry:
        files[f"{STEP}/shared_entry.cu"] = f"// {copies[sources[0]]}\n"
    return write_generated(folder, files, STEP_ENTRY, sources=sources)


def test_mention_of_other_copy_counts_as_changed(tmp_path, capsys):
    one = write_mention_of_copy(
        tmp_path / "one", "export/one/flow.f90", entry=False
    )
    two = write_mention_of_copy(
        tmp_path / "two", "export/two/flow.f90", entry=False
    )

    compare_files(one, two)
    assert "1 compared, 1 changed" in capsys.readouterr().out


def test_mention_of_copy_named_by_lost_entry_does_not_count(tmp_path, capsys):
    base = write_mention_of_copy(
        tmp_path / "base", "export/one/flow.f90", entry=True
    )
    head = write_mention_of_copy(
        tmp_path / "head", "export/one/flow.f90", entry=False
    )

    compare_files(base, head)
    assert "1 compared, 0 changed, 1 only in base" in capsys.readouterr().out


class Repository(GitRepository):
    """
    A repository with the compiler, the descriptions of benchmarks and the
    tiny application.
    """

    def replace(self, path: str, old: str, new: str) -> None:
        """Replace `old`, which the file at `path` holds, with `new`."""
        file = self.folder / path
        assert old in file.read_text()
        file.write_text(file.read_text().replace(old, new, 1))

    def run_check(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        # Inputs beside the repository may have a checkout above them.
        return self.run_script(
            sys.executable,
            self.folder / CHECK_SCRIPT,
            *arguments,
            env={"GIT_CEILING_DIRECTORIES": str(self.folder.parent)},
        )


def make_repository(folder: Path) -> Repository:
    """
    Make a repository whose one commit holds the compiler, the benchmarks, the
    tiny application and the command.
    """
    repository = Repository(folder)
    repository.init()
    shutil.copytree(
        ROOT / "compiler",
        folder / "compiler",
        ignore=shutil.ignore_patterns("tests", "_local", "__pycache__"),
    )
    for benchmark in ("cdu", "elmm"):
        shutil.copytree(
            ROOT / "benchmarks" / benchmark, folder / "benchmarks" / benchmark
        )
    shutil.copytree(TINY_DATA, folder / Path(TINY).parent)
    (folder / CHECK_SCRIPT).parent.mkdir()
    for path in (
        Path(".gitignore"),
        CHECK_SCRIPT,
        Path("scripts/elmm_expectations.py"),
        Path("scripts/git_tools.py"),
    ):
        shutil.copy(ROOT / path, folder / path)
    repository.commit_all("base")
    return repository


@pytest.fixture
def repository(tmp_path: Path, monkeypatch) -> Repository:
    for name in (*HEADER_PATHS, "GCC_EXEC_PREFIX", "COMPILER_PATH"):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return make_repository(tmp_path / "repository")


@needs_fortran
def test_commit_with_itself_exits_0_and_working_folder_stays(
    repository, tmp_path
):
    commit = repository.run_git("rev-parse", "HEAD")

    # Changes that are not committed do not count: one that would cost a nest
    # its parallel loop, and one to the compiler's comparison.
    repository.replace(
        "benchmarks/cdu/src/cdu.f90",
        "          arr(i,j,k) = val\n",
        "          arr(i,j,k) = val + 0 * arr(i-1,j,k)\n",
    )
    with (repository.folder / "compiler/resident/yields.py").open("a") as file:
        file.write(
            "\n\n_compare = compare\n\n\n"
            "def compare(*arguments, **keywords):\n"
            "    found = _compare(*arguments, **keywords)\n"
            "    return found._replace(worse=[*found.worse, 'uncommitted'])\n"
        )
    (repository.folder / "notes.txt").write_text("not added\n")
    status = repository.run_git("status", "--porcelain")

    report = tmp_path / "report"
    result = repository.run_check(
        "--base",
        "main",
        "--description",
        CDU,
        "--variant",
        "default",
        "--report",
        str(report),
    )

    assert result.returncode == SAME, result.stdout + result.stderr
    assert result.stdout.startswith(
        f"Base main: {commit}\nHEAD: {commit}\nReport: {report}\n"
    )
    assert "HEAD yields what base main does, with the same entries." in (
        result.stdout
    )
    assert repository.run_git("status", "--porcelain") == status
    for side in ("base", "head"):
        assert (report / side / "preparation" / "prepared.json").is_file()


@needs_fortran
def test_selected_head_with_moved_nests_exits_0_with_moves_listed(
    repository, tmp_path
):
    repository.replace(
        "benchmarks/cdu/src/cdu.f90", "\n", "\n! One line more.\n"
    )
    base = repository.run_git("rev-parse", "HEAD")
    head = repository.commit_all("Move the nests one line down")

    # Neither the later commit nor local compiler changes may participate.
    repository.replace(
        "compiler/resident/application.py",
        "def load(",
        "raise RuntimeError()\n\ndef load(",
    )
    repository.commit_all("Break input validation")
    (repository.folder / "compiler/resident/yields.py").write_text(
        "raise RuntimeError()\n"
    )

    result = repository.run_check(
        "--base",
        base,
        "--head",
        head,
        "--description",
        CDU,
        "--variant",
        "default",
        "--report",
        str(tmp_path / "report"),
    )

    assert result.returncode == SAME, result.stdout + result.stderr
    assert f"Base {base}: {base}\nHead {head}: {head}\n" in result.stdout
    assert "Entries moved (4):\n" in result.stdout
    assert "  momentumadvection::set, lines 21-27 -> 22-28\n" in result.stdout
    assert "Entries added" not in result.stdout
    assert "Entries removed" not in result.stdout


@needs_fortran
def test_changed_multiplier_in_cuda_names_file_and_exits_0(
    repository, tmp_path
):
    def edit_emitter(old: str, new: str) -> str:
        """Replace `old` with `new` in the emitter's source, and commit it."""
        repository.replace("compiler/emission/driver.py", old, new)
        return repository.commit_all("Edit the emitter")

    base = edit_emitter(
        "shared.cuda,", 'shared.cuda.replace("(2 *", "(2.000000000001 *"),'
    )
    edit_emitter("2.000000000001", "2.000000000002")

    report = tmp_path / "report"
    out = check_application(repository, report, base=base)
    [cuda] = (report / "head/preparation").resolve().rglob("shared_entry.cu")
    assert "(2.000000000002 *" in cuda.read_text()
    name = f"resident/entries/{cuda.parent.name}/shared_entry.cu"
    assert (
        f"Generated files: 9 compared, 1 changed, 0 only in base {base}, "
        "0 only in HEAD\n"
        "Generated files changed (1):\n"
        f"  {name} (tiny::scale, lines 13-15)\n"
    ) in out
    assert f"HEAD yields what base {base} does, with the same entries." in out


def add_nest(repository):
    """Add a second nest to the tiny application."""
    end = "    !$omp end parallel do\n"
    repository.replace(
        TINY_SOURCE,
        end,
        end
        + dedent("""\
            print *, n
            !$omp parallel do
            do i = 1, n
              a(i) = a(i) + 1
            end do
            !$omp end parallel do
            """),
    )


def keep_added_nest_on_host(repository):
    """Print in the second nest, which the compiler then rejects."""
    repository.replace(TINY_SOURCE, "a(i) + 1\n", "a(i) + 1\n  print *, i\n")


@needs_fortran
def test_added_and_lost_entries_report_files_of_one_side(repository, tmp_path):
    one = repository.run_git("rev-parse", "HEAD")
    add_nest(repository)
    two = repository.commit_all("Add a nest")
    out = check_application(
        repository, tmp_path / "added", base=one, status=OTHER_ENTRIES
    )
    [added] = re.findall(r"shared_entry\.cu \((tiny::scale, .*)\)", out)
    assert f"0 only in base {one}, 4 only in HEAD\n" in out
    assert f"Entries added (1):\n  {added}\n" in out

    keep_added_nest_on_host(repository)
    repository.commit_all("Print in the added nest")
    out = check_application(
        repository, tmp_path / "lost", base=two, status=WORSE
    )
    assert f"shared_entry.cu ({added})\n" in out
    assert f"4 only in base {two}, 0 only in HEAD\n" in out


@needs_fortran
def test_expanded_file_path_changes_hashes_but_no_file(
    repository, tmp_path, monkeypatch
):
    repository.replace(
        TINY_SOURCE, "integer :: i\n", "integer :: i\nprint *, __FILE__\n"
    )
    base = repository.commit_all("Print the path of the source")
    (repository.folder / "notes.txt").touch()
    repository.commit_all("Add notes")

    def compare(name: str) -> str:
        """Compare in a report `name`, and return the line on files."""
        report = tmp_path / name
        out = check_application(repository, report, base=base)
        folders = [
            next((report / side).glob("preparation/resident/entries/*/")).name
            for side in ("base", "head")
        ]
        assert folders[0] != folders[1]
        [files] = re.findall("Generated files: .*", out)
        return files

    same = (
        f"Generated files: 9 compared, 0 changed, 0 only in base {base}, "
        "0 only in HEAD"
    )
    assert compare("cached") == same
    assert compare("reused") == same

    # An external search path rules out the cache.
    monkeypatch.setenv("CPATH", str(tmp_path))
    assert compare("fresh") == same


@needs_fortran
def test_failed_preparation_exits_3_naming_revision(repository, tmp_path):
    repository.replace(
        "compiler/resident/__main__.py",
        "def main(",
        "raise SystemExit(5)\n\n\ndef main(",
    )
    base = repository.commit_all("Fail every preparation")
    repository.run_git("revert", "--no-edit", "HEAD")

    report = tmp_path / "report"
    result = repository.run_check(
        "--base",
        base,
        "--description",
        TINY,
        "--variant",
        "default",
        "--report",
        str(report),
    )

    assert result.returncode == CANNOT_COMPARE, result.stdout + result.stderr
    assert result.stderr.startswith(
        f"check_elmm: the preparation of base {base} ({base}) failed with "
        f"exit status 5; its report is in {report / 'base'}"
    )
    assert not (report / "head" / "preparation").exists()


@needs_fortran
@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("(directory / PACKAGES).unlink()", "packages.json is missing"),
        (
            'del result["yields"]["gather_accesses"]',
            "prepared.json lacks gather_accesses: prepare it again",
        ),
        (
            'item = packages[0]["entries"][0]\n'
            '    item["region"] = item.pop("entry_nests")\n'
            "    write_record(directory / PACKAGES, packages)",
            "packages.json lacks entry_nests: prepare it again",
        ),
    ],
)
def test_incomplete_base_exits_3_naming_revision_and_report(
    repository, tmp_path, change, diagnostic
):
    save = "write_record(directory / PREPARED, result)"
    repository.replace(
        "compiler/resident/application.py", save, f"{change}\n    {save}"
    )
    base = repository.commit_all("Prepare incomplete comparison records")
    repository.run_git("revert", "--no-edit", "HEAD")

    report = tmp_path / "report"
    result = repository.run_check(
        "--base",
        base,
        "--description",
        TINY,
        "--variant",
        "default",
        "--report",
        str(report),
        "--jobs",
        "1",
    )

    assert result.returncode == CANNOT_COMPARE, result.stderr
    assert (
        f"the preparation of base {base} ({base}) is incomplete"
        in result.stderr
    )
    assert diagnostic in result.stderr
    assert "Traceback" not in result.stderr
    assert f"its report is in {report / 'base'}" in result.stderr


def make_empty_folder(folder: Path) -> Path:
    """Exercise Git discovery even when pytest runs outside a checkout."""
    make_other_checkout(folder.parent)
    folder.mkdir()
    return folder


def make_other_checkout(folder: Path) -> Path:
    """Make a git checkout that no pinned revision is in."""
    repository = Repository(folder)
    repository.init()
    repository.run_git("commit", "-q", "--allow-empty", "-m", "other")
    return folder


@pytest.mark.parametrize(
    ("make_input", "message"),
    [
        (None, "Missing --input PoisFFT=PATH, the path of a checkout of "),
        (
            make_empty_folder,
            "Input PoisFFT must be a git checkout",
        ),
        (make_other_checkout, "Input PoisFFT must be based on "),
    ],
    ids=["missing", "no checkout", "other checkout"],
)
def test_wrong_input_exits_3_before_preparing(
    repository, tmp_path, make_input, message
):
    inputs = []
    if make_input is not None:
        path = make_input(tmp_path / "input")
        for name in ("elmm", "PoisFFT", "VkFFT", "solver"):
            inputs += ["--input", f"{name}={path}"]

    report = tmp_path / "report"
    result = repository.run_check(
        "--base", "main", "--report", str(report), *inputs
    )

    assert result.returncode == CANNOT_COMPARE, result.stdout + result.stderr
    assert result.stderr.startswith(f"check_elmm: {message}")
    assert not (report / "base" / "preparation").exists()


def test_wrong_command_line_exits_3(repository):
    result = repository.run_check("--variant", "dp")

    assert result.returncode == CANNOT_COMPARE
    assert "--base" in result.stderr


@pytest.mark.parametrize("option", ["--base", "--head"])
def test_unknown_revision_exits_3_before_preparing(repository, option):
    base = "no-such-branch" if option == "--base" else "main"
    head = "no-such-branch" if option == "--head" else "HEAD"
    result = repository.run_check("--base", base, "--head", head)
    assert "Preparing" not in result.stdout

    assert result.returncode == CANNOT_COMPARE
    assert "this repository has no commit `no-such-branch`" in result.stderr


def make_check_options(
    report, base="main", description=TINY, variant="default"
):
    return (
        "--base",
        base,
        "--description",
        description,
        "--variant",
        variant,
        "--jobs",
        "1",
        "--report",
        str(report),
    )


def check_application(
    repository,
    report,
    *options,
    status=SAME,
    **settings,
):
    """
    Run the gate on the application of `description`, by default the tiny
    one, and check its exit status.
    """
    result = repository.run_check(
        *make_check_options(report, **settings), *options
    )
    assert result.returncode == status, result.stdout + result.stderr
    return result.stdout


class RunningCheck(NamedTuple):
    process: subprocess.Popen
    output: Path

    def wait_for_progress(self, message):
        """Read progress while preparation or lock acquisition is blocked."""
        deadline = time.monotonic() + PROGRESS_TIMEOUT
        while time.monotonic() < deadline:
            text = self.output.read_text()
            if message in text:
                return text
            if self.process.poll() is not None or "Preparing" in text:
                break
            time.sleep(POLL_INTERVAL)
        pytest.fail(f"Expected {message!r} in {self.output.read_text()}")

    def finish(self, status=SAME):
        assert self.process.wait(timeout=90) == status, self.output.read_text()
        return self.output.read_text()


@contextmanager
def run_in_background(repository, report, *options, **settings):
    """Run a comparison with its progress visible while it waits."""
    output = report.with_suffix(".txt")
    command = [
        sys.executable,
        CHECK_SCRIPT,
        *make_check_options(report, **settings),
        *options,
    ]
    with (
        output.open("w") as log,
        subprocess.Popen(
            command,
            cwd=repository.folder,
            env=read_environment(),
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process,
    ):
        try:
            yield RunningCheck(process, output)
        finally:
            if process.poll() is None:
                process.kill()


@needs_fortran
@pytest.mark.parametrize("kill_driver", [False, True])
def test_waiter_reuses_only_published_preparation(
    repository, tmp_path, kill_driver
):
    # Hold the first comparison in preprocessing until the second waits.
    gate = tmp_path / "gate"
    wrapper = tmp_path / "fortran"
    started = tmp_path / "started"
    wrapper.write_text(
        f'#!/bin/sh\ntouch "{started}"\nexec flock -s "{gate}" gfortran "$@"\n'
    )
    wrapper.chmod(0o755)
    options = ("--fortran", str(wrapper))
    with gate.open("w") as hold:
        fcntl.flock(hold, fcntl.LOCK_EX)
        with run_in_background(
            repository, tmp_path / "first", *options
        ) as first:
            deadline = time.monotonic() + PROGRESS_TIMEOUT
            while not started.exists():
                assert time.monotonic() < deadline, first.output.read_text()
                time.sleep(POLL_INTERVAL)

            if kill_driver:
                # The compiler can outlive the comparison that started it.
                first.process.kill()
                first.process.wait(timeout=10)

            with run_in_background(
                repository, tmp_path / "second", *options
            ) as second:
                out = second.wait_for_progress("Waiting")
                assert str(tmp_path / PREPARATION_LOCK) in out
                repository.commit_file("tiny/new.inc", "", "Move main")
                fcntl.flock(hold, fcntl.LOCK_UN)
                if not kill_driver:
                    first.finish()
                result = second.finish()
                assert "Reusing HEAD" in result
                if kill_driver:
                    assert "Preparing base" in result
                else:
                    assert "Reusing base" in result
                    assert "Preparing" not in result


@needs_fortran
def test_only_uncached_sides_in_shared_cache_wait(
    repository, tmp_path, monkeypatch
):
    base = repository.run_git("rev-parse", "HEAD")
    check_application(repository, tmp_path / "initial")
    with (tmp_path / PREPARATION_LOCK).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with run_in_background(repository, tmp_path / "cached") as cached:
            assert "Waiting" not in cached.finish()

        repository.commit_file("tiny/new.inc", "", "New head")
        with run_in_background(
            repository, tmp_path / "mixed", base=base
        ) as mixed:
            assert "Reusing base" in mixed.wait_for_progress("Waiting")
            with monkeypatch.context() as env:
                env.setenv("CPATH", str(tmp_path))
                with run_in_background(
                    repository, tmp_path / "uncacheable"
                ) as other:
                    other.wait_for_progress("Waiting")

            monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "different"))
            with run_in_background(
                repository, tmp_path / "independent"
            ) as independent:
                assert "Preparing base" in independent.finish()
            fcntl.flock(lock, fcntl.LOCK_UN)
            assert "Preparing HEAD" in mixed.finish()


@needs_fortran
def test_unavailable_lock_warns_and_preserves_exit_status(repository, tmp_path):
    lock = tmp_path / PREPARATION_LOCK
    lock.mkdir(parents=True)
    with run_in_background(repository, tmp_path / "success") as check:
        out = check.finish()
        assert f"Cannot lock {lock}" in out
        assert "Is a directory" in out
        assert "Reusing HEAD" in out

    with run_in_background(
        repository, tmp_path / "failure", "--fortran", "false"
    ) as check:
        assert "failed with exit status" in check.finish(CANNOT_COMPARE)


def read_result(out, base):
    """
    Read the counts of generated files and all from the totals of `base` on.

    The files listed between them have hashes that depend on the output folder.
    """
    (counts,) = re.findall("^Generated files: .*", out, re.MULTILINE)
    return counts, out[out.index(f"base {base}:") :]


@needs_fortran
def test_next_head_reuses_only_base_in_place(repository, tmp_path, monkeypatch):
    base = repository.run_git("rev-parse", "HEAD")
    repository.replace(TINY_SOURCE, "\n", "\n! Move the nests.\n")
    repository.commit_all("Move the nests")
    first = tmp_path / "first"
    check_application(repository, first, base=base)
    original = (first / "base/preparation").resolve()
    assert (
        Path(json.loads((original / "prepared.json").read_text())["packages"])
        == original / "packages.json"
    )
    shutil.rmtree(first)
    assert Path(
        json.loads((original / "prepared.json").read_text())["program"]
    ).is_file()

    repository.replace(TINY_SOURCE, "\n", "\n! Move again.\n")
    repository.commit_all("Move again")
    second = tmp_path / "second"
    out = check_application(repository, second, base=base)
    assert "Reusing base" in out
    assert "tiny::scale, lines 13-15 -> 15-17" in out
    assert "Preparing base" not in out
    assert "Preparing HEAD" in out
    assert (second / "base/preparation").resolve() == original
    assert (second / "base/preparation.log").is_file()
    assert (second / "base/export" / TINY_SOURCE).is_file()

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty"))
    fresh = check_application(repository, tmp_path / "fresh", base=base)
    assert read_result(out, base) == read_result(fresh, base)


@needs_fortran
def test_skipped_files_keep_preparation_of_earlier_commit(
    repository, tmp_path, monkeypatch
):
    # These dots lead to no other folder.
    repository.replace(TINY_SOURCE, "\n", "\n! Loop over 1..n.\n")
    add_nest(repository)
    prepared = repository.commit_all("Add a comment and a nest")
    skipped = (
        ".github/workflows/check.yml",
        "README.md",
        "compiler/README.md",
        "compiler/tests/test_new.py",
        "containers/run.py",
        "docs/data.toml",
        "scripts/new.py",
    )
    same = repository.commit(**dict.fromkeys(skipped, "New\n"))
    first = tmp_path / "first"
    out = check_application(repository, first, base=prepared)
    assert f"Preparing base {prepared}" in out
    assert f"Reusing HEAD ({same}), prepared from commit {prepared}" in out
    assert "Preparing HEAD" not in out
    assert not (first / "base/export/docs").exists()
    for path in skipped:
        assert (first / "head/export" / path).is_file()

    keep_added_nest_on_host(repository)
    repository.commit_all("Keep the nest on the host")
    options = {"base": same, "status": WORSE}
    out = check_application(repository, tmp_path / "second", **options)
    assert (
        f"Reusing base {same} ({same}), prepared from commit {prepared}" in out
    )
    assert "Preparing HEAD" in out

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty"))
    fresh = check_application(repository, tmp_path / "fresh", **options)
    assert "Reusing" not in fresh
    assert read_result(out, same) == read_result(fresh, same)


def lead_to_skipped_file(repository, way):
    """Make a skipped file one of the sources; return its path."""
    skipped = "docs/tiny.f90"
    source = repository.folder / TINY_SOURCE
    (repository.folder / "docs").mkdir()
    if way == "include":
        repository.write(skipped, "! Included\n")
        repository.replace(TINY_SOURCE, "\n", f'\n#include "../../{skipped}"\n')
        return skipped

    source.rename(repository.folder / skipped)
    if way == "description":
        repository.replace(TINY, "src/tiny.f90", f"../{skipped}")
    else:
        source.symlink_to(f"../../{skipped}")
    return skipped


@needs_fortran
@pytest.mark.parametrize("way", ["description", "include", "link"])
def test_change_of_skipped_file_that_is_read_prepares_again(
    repository, tmp_path, way
):
    skipped = lead_to_skipped_file(repository, way)
    base = repository.commit_all("Read a skipped file")
    with (repository.folder / skipped).open("a") as file:
        file.write("! Changed\n")
    repository.commit_all("Change that file")
    out = check_application(repository, tmp_path / "report", base=base)
    assert "Preparing HEAD" in out


# Files that a preparation can read.
# Only the last one is new.
READ_FILES = {
    "compiler source": "compiler/resident/yields.py",
    "runtime header": "compiler/runtime/scoped_entry.hpp",
    "runtime template": "compiler/emission/common/templates/common_functions.cuh",
    "description": TINY,
    "source": TINY_SOURCE,
    "included file": "tiny/src/values.inc",
    "file in new folder": "new/module.py",
}


@needs_fortran
@pytest.mark.parametrize("path", READ_FILES.values(), ids=READ_FILES)
def test_change_of_file_that_can_be_read_prepares_again(
    repository, tmp_path, path
):
    repository.write("tiny/src/values.inc", "! Included\n")
    repository.replace(TINY_SOURCE, "\n", '\n#include "values.inc"\n')
    base = repository.commit_all("Include a file")
    (repository.folder / path).parent.mkdir(exist_ok=True)
    with (repository.folder / path).open("a") as file:
        file.write("\n")
    repository.commit_all("Change a file")
    out = check_application(repository, tmp_path / "report", base=base)
    assert "Preparing HEAD" in out


@needs_fortran
@pytest.mark.parametrize("prefix", ["", "docs/../"])
def test_description_in_skipped_folder_counts(repository, tmp_path, prefix):
    folder = "scripts/tests/tiny"
    description = f"{prefix}{folder}/tiny.toml"
    shutil.copytree(TINY_DATA, repository.folder / folder)
    base = repository.commit_all("Move the description")
    options = {"description": description, "base": base}

    repository.commit_file("scripts/tests/new.py", "")
    out = check_application(repository, tmp_path / "beside", **options)
    assert "Reusing HEAD" in out

    repository.replace(f"{folder}/src/tiny.f90", "\n", "\n! Changed\n")
    repository.commit_all("Change its source")
    out = check_application(repository, tmp_path / "inside", **options)
    assert "Preparing HEAD" in out


@needs_fortran
@pytest.mark.parametrize(
    "name", ["input ", "m\udcfcller"], ids=["trailing space", "not UTF-8"]
)
def test_unusual_input_path_names_right_checkout(repository, tmp_path, name):
    checkout = add_input(repository, TINY, tmp_path / name)
    repository.commit_all("Take the sources from a checkout")
    shutil.copytree(checkout.folder, tmp_path / "input")
    options = ("--input", f"input={checkout.folder}")
    check_application(repository, tmp_path / "first", *options)
    again = check_application(repository, tmp_path / "again", *options)
    assert "Reusing base" in again

    checkout.replace("src/tiny.f90", "\n", "\n! Local edit.\n")
    edited = check_application(repository, tmp_path / "edited", *options)
    assert "Preparing base" in edited


@needs_fortran
def test_file_beside_input_folder_counts(repository, tmp_path):
    checkout = add_input(repository, TINY, tmp_path / "input", use="in place")
    checkout.replace("src/tiny.f90", "\n", '\n#include "../values.inc"\n')
    checkout.commit_file("values.inc", "! Included\n")

    # The input is only one folder of its checkout.
    repository.replace(TINY, '"input:src/', '"input:')
    repository.commit_all("Take the sources from a folder of a checkout")
    options = ("--input", f"input={checkout.folder / 'src'}")
    check_application(repository, tmp_path / "first", *options)
    again = check_application(repository, tmp_path / "again", *options)
    assert "Reusing base" in again

    checkout.write("values.inc", "! Changed\n")
    out = check_application(repository, tmp_path / "changed", *options)
    assert "Preparing base" in out


@needs_fortran
@pytest.mark.parametrize(
    ("path", "text"),
    [
        # Python runs this file first.
        # It turns 3.14 into 3.914.
        (
            "sitecustomize.py",
            'import sys\nsys.version = sys.version.replace(".", ".9", 1)\n',
        ),
        ("fparser-0.dist-info/METADATA", "Name: fparser\nVersion: 0\n"),
        ("islpy-0.dist-info/METADATA", "Name: islpy\nVersion: 0\n"),
    ],
    ids=["Python", "fparser", "islpy"],
)
def test_other_version_prepares_again(
    repository, tmp_path, monkeypatch, path, text
):
    check_application(repository, tmp_path / "first")

    # Python looks here before the installed packages.
    file = tmp_path / "packages" / path
    file.parent.mkdir(parents=True)
    file.write_text(text)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "packages"))
    out = check_application(repository, tmp_path / "second")
    assert "Preparing base" in out


def add_input(repository, description, source, *, use="copied"):
    """
    Point `description` at a separate checkout, in `source`, of the `src`
    folder beside it.

    The compiler reads a copy, or the checkout itself if it is used `in place`.
    If it is `unread`, the description names it but takes no source from it.
    """
    checkout = Repository(make_other_checkout(source))
    sources = (repository.folder / description).parent / "src"
    shutil.copytree(sources, source / "src")
    pin = checkout.commit_all("Add the sources")

    if use != "unread":
        repository.replace(description, '"src/', '"input:src/')
    with (repository.folder / description).open("a") as file:
        file.write(f'\n[inputs.input]\nrevision = "{pin}"\n')
        if use == "copied":
            file.write('copy = ["src"]\n')
    return checkout


@needs_fortran
def test_reuse_checks_input_revision_and_local_sources(repository, tmp_path):
    source = tmp_path / "input"
    checkout = add_input(repository, TINY, source)
    pin = checkout.run_git("rev-parse", "HEAD")
    repository.commit_all("Take the sources from a checkout")
    options = ("--input", f"input={source}")

    check_application(repository, tmp_path / "first", *options)
    again = check_application(repository, tmp_path / "again", *options)
    assert "Reusing base" in again
    assert "Reusing HEAD" in again

    checkout.run_git("commit", "--allow-empty", "-m", "Descendant")
    same = check_application(repository, tmp_path / "descendant", *options)
    assert "Reusing base" in same

    checkout.replace("src/tiny.f90", "\n", "\n! Local edit.\n")
    edited = check_application(repository, tmp_path / "edited", *options)
    assert "Preparing base" in edited
    snapshot = tmp_path / "edited/base/preparation/application/input/src"
    assert "! Local edit." in (snapshot / "tiny.f90").read_text()

    checkout.run_git("checkout", "-f", f"{pin}~1")
    invalid = repository.run_check(
        "--base",
        "main",
        "--description",
        TINY,
        "--variant",
        "default",
        *options,
    )
    assert invalid.returncode == CANNOT_COMPARE
    assert "must be based on" in invalid.stderr
    assert "Reusing" not in invalid.stdout


@needs_fortran
@pytest.mark.parametrize(
    ("use", "outcome"),
    [
        ("copied", "Reusing base"),
        ("in place", "Preparing base"),
        ("unread", "Reusing base"),
    ],
)
def test_checkouts_share_preparation_unless_used_in_place(
    repository, tmp_path, use, outcome
):
    checkout = add_input(repository, TINY, tmp_path / "input", use=use)
    repository.commit_all("Take the sources from a checkout")
    first = ("--input", f"input={checkout.folder}")
    check_application(repository, tmp_path / "first", *first)

    other = Repository(tmp_path / "other")
    shutil.copytree(checkout.folder, other.folder)
    other.run_git("commit", "--allow-empty", "-m", "Descendant")
    options = ("--input", f"input={other.folder}")
    out = check_application(repository, tmp_path / "other-report", *options)
    assert outcome in out

    # Checkouts used in place each keep their own preparation.
    for name, given in (("one", first), ("two", options)):
        again = check_application(repository, tmp_path / name, *given)
        assert "Reusing base" in again

    other.replace("src/tiny.f90", "\n", "\n! Local edit.\n")
    edited = check_application(repository, tmp_path / "edited", *options)
    assert "Preparing base" in edited


@needs_fortran
def test_changed_preprocessor_at_same_path_prevents_reuse(repository, tmp_path):
    wrapper = tmp_path / "fortran"
    wrapper.write_text('#!/bin/sh\nexec gfortran "$@"\n')
    wrapper.chmod(0o755)
    options = ("--fortran", str(wrapper))
    check_application(repository, tmp_path / "first", *options)

    wrapper.write_text("#!/bin/sh\nexit 1\n")
    out = check_application(
        repository, tmp_path / "again", *options, status=CANNOT_COMPARE
    )
    assert "Preparing base" in out
    assert "Reusing" not in out


def remove_source(preparation):
    """Leave all four comparison records readable."""
    (source,) = (preparation / "resident/configured").glob("*_tiny.f90")
    source.unlink()


def damage_marker(preparation):
    """Leave valid JSON that is no completion record."""
    (preparation.parent / "complete").write_text("null")


@needs_fortran
@pytest.mark.parametrize("damage", [remove_source, damage_marker])
def test_incomplete_cached_output_is_prepared_again(
    repository, tmp_path, damage
):
    first = tmp_path / "first"
    check_application(repository, first)
    original = (first / "base/preparation").resolve()
    damage(original)

    second = tmp_path / "second"
    out = check_application(repository, second)
    assert "Preparing base" in out
    assert (second / "base/preparation").resolve() != original
    assert list(
        (second / "base/preparation/resident/configured").glob("*_tiny.f90")
    )


@needs_fortran
def test_description_and_variant_each_select_new_preparation(
    repository, tmp_path
):
    with (repository.folder / TINY).open("a") as file:
        file.write("\n[variants.other]\ndefines = []\n")
    other = "tiny/other.toml"
    shutil.copyfile(repository.folder / TINY, repository.folder / other)
    repository.commit_all("Offer two descriptions and variants")

    check_application(repository, tmp_path / "first")
    changed = check_application(
        repository, tmp_path / "description", description=other
    )
    assert "Preparing base" in changed
    variant = check_application(
        repository, tmp_path / "variant", variant="other"
    )
    assert "Preparing base" in variant


@needs_fortran
def test_interrupted_preparation_with_records_is_never_reused(
    repository, tmp_path
):
    repository.replace(
        "compiler/resident/__main__.py",
        "    main()\n",
        "    main()\n    raise KeyboardInterrupt\n",
    )
    repository.commit_all("Interrupt after writing all the records")
    for name in ("first", "retry"):
        report = tmp_path / name
        out = check_application(repository, report, status=CANNOT_COMPARE)
        assert "Preparing base" in out
        assert (report / "base/preparation/prepared.json").exists()
        assert (
            "KeyboardInterrupt" in (report / "base/preparation.log").read_text()
        )


@needs_fortran
def test_unavailable_cache_keeps_output_in_report(repository, tmp_path):
    (tmp_path / "cache").write_text("Not a directory")
    report = tmp_path / "report"
    out = check_application(repository, report)
    assert "Reusing" not in out
    assert (report / "base/preparation/prepared.json").is_file()


@needs_fortran
@pytest.mark.parametrize("variable", HEADER_PATHS)
def test_changed_external_header_prevents_reuse(
    repository, tmp_path, monkeypatch, variable
):
    header = tmp_path / "options.h"
    header.touch()
    monkeypatch.setenv(variable, str(tmp_path))
    repository.replace(TINY_SOURCE, "\n", "\n#include <options.h>\n")
    repository.commit_all("Include an external header")
    check_application(repository, tmp_path / "first")
    header.write_text("#error invalid options\n")
    check_application(repository, tmp_path / "second", status=CANNOT_COMPARE)


def stage_edit(checkout):
    """Keep the commit and the files, but leave the index dirty."""
    checkout.replace("src/tiny.f90", "\n", "\n! Staged edit\n")
    checkout.run_git("add", "src/tiny.f90")
    checkout.run_git("restore", "--source=HEAD", "src/tiny.f90")


def commit_nothing(checkout):
    """Leave the pinned commit, but keep the files."""
    checkout.run_git("commit", "--allow-empty", "-m", "Descendant")


@needs_fortran
@pytest.mark.parametrize("change", [stage_edit, commit_nothing])
def test_cached_base_still_requires_clean_input(repository, tmp_path, change):
    source = tmp_path / "input"
    checkout = add_input(repository, TINY, source)
    with (repository.folder / TINY).open("a") as file:
        file.write("clean = true\n")
    base = repository.commit_all("Require a clean checkout")
    repository.replace(TINY, "clean = true", "clean = false")
    repository.commit_all("Allow local edits")
    options = ("--input", f"input={source}")
    check_application(repository, tmp_path / "first", *options, base=base)

    change(checkout)
    check_application(
        repository,
        tmp_path / "second",
        *options,
        base=base,
        status=CANNOT_COMPARE,
    )


@needs_fortran
def test_head_before_move_reporting_compares_by_span(repository, tmp_path):
    with (repository.folder / "compiler/resident/yields.py").open("a") as file:
        file.write("\ndel Comparison.entries_changed\n")
    head = repository.commit_all("Return comparison without move reporting")
    repository.run_git("revert", "--no-edit", "HEAD")

    check_application(
        repository, tmp_path / "report", "--head", head, base=head
    )


@needs_fortran
def test_head_before_shared_reader_uses_its_own_yield_comparison(
    repository, tmp_path
):
    repository.run_git("rm", "compiler/resident/comparison.py")
    repository.replace(
        "compiler/resident/yields.py",
        "better: list[str] = []",
        'better: list[str] = ["comparison from pinned head"]',
    )
    # The earlier compiler exports only the public yield collectors.
    repository.run_git(
        "mv", "compiler/resident/yields.py", "compiler/resident/counts.py"
    )
    (repository.folder / "compiler/resident/yields.py").write_text(
        "from compiler.resident.counts import *\n"
    )
    head = repository.commit_all("Compare without the shared reporting module")
    repository.run_git("revert", "--no-edit", "HEAD")

    out = check_application(
        repository, tmp_path / "report", "--head", head, base=head
    )
    assert "comparison from pinned head" in out


@needs_fortran
def test_head_without_comparison_helpers_exits_3(repository, tmp_path):
    with (repository.folder / "compiler/resident/comparison.py").open(
        "a"
    ) as file:
        file.write("\ndel read_preparation\n")
    head = repository.commit_all("Omit a comparison helper")
    repository.run_git("revert", "--no-edit", "HEAD")
    result = repository.run_check(
        "--base",
        "main",
        "--head",
        head,
        "--description",
        TINY,
        "--variant",
        "default",
        "--jobs",
        "1",
        "--report",
        str(tmp_path / "report"),
    )
    assert result.returncode == CANNOT_COMPARE
    assert head in result.stderr
    assert "read_preparation" in result.stderr


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ('["tiny::scale"]\nsource="tiny.f90"\nnests=[{}]\n', "line"),
        ('["m::outer::inner::more"]', "Routine key"),
        ('["tiny::scale"]\nsource="tiny.f90"\nnests=[]\n', "nonempty"),
    ],
)
def test_invalid_expectations_exit_3_before_preparing(
    repository, contents, error
):
    repository.write("bad.toml", contents)
    result = repository.run_check(
        "--base", "HEAD", "--expectations", "bad.toml"
    )
    assert result.returncode == CANNOT_COMPARE
    assert "bad.toml" in result.stderr
    assert error in result.stderr
    assert "Preparing" not in result.stdout


@needs_fortran
@pytest.mark.parametrize(("iterator", "status"), [("i", SAME), ("j", UNMET)])
def test_check_expected_loop_in_head(repository, tmp_path, iterator, status):
    repository.write(
        "check.toml",
        dedent(f"""\
            ["tiny::scale"]
            source = "tiny.f90"
            nests = [{{ line = 11, update = 12, mapped = ["{iterator}"] }}]
            """),
    )
    out = check_application(
        repository,
        tmp_path / "report",
        "--expectations",
        "check.toml",
        status=status,
    )
    assert "HEAD yields what base main does" in out
    assert "tiny::scale (tiny.f90:11)" in out
    assert f"expected whole, mapped [{iterator}]" in out
    assert "observed whole, mapped [i]" in out


@needs_fortran
def test_mapped_sweeps_keep_yield_visible(repository, tmp_path):
    from compiler.tests.test_diffusion_sweeps import write_components

    base = repository.run_git("rev-parse", "HEAD")
    repository.replace(TINY, '["Tiny::*"]', '["Tiny::*", "m::sweep"]')
    repository.replace(
        TINY, '["src/tiny.f90",', '["src/tiny.f90", "src/m.f90",'
    )
    repository.write("tiny/src/m.f90", write_components())
    repository.commit_all("Add both colours of component sweeps")
    repository.write(
        "check.toml",
        dedent("""\
        ["m::sweep"]
        source = "m.f90"
        nests = [
            { line=27, update=32, mapped=["i","j","k"], reduction="su" },
            { line=44, update=47, mapped=["i","j","k"] },
            { line=123, update=128, mapped=["i","j","k"], reduction="su" },
        ]
        """),
    )

    def check(name, status):
        return check_application(
            repository,
            tmp_path / name,
            "--expectations",
            "check.toml",
            base=base,
            status=status,
        )

    added = check("added", OTHER_ENTRIES)
    assert added.count("PASS m::sweep") == 3
    assert added.count("internal loops 3") == 2

    repository.replace(
        TINY_SOURCE,
        "a(i) = 2 * a(i)",
        dedent("""\
        a(i) = 2 * a(i)
        print *, i"""),
    )
    repository.commit_all("Keep scale on host")
    worse = check("worse", WORSE)
    assert "HEAD yields less" in worse
    assert worse.count("PASS m::sweep") == 3
    assert "Added refusal: tiny::scale" in worse

    repository.replace("check.toml", 'reduction="su"', 'reduction="other"')
    failed = check("unmet", UNMET)
    assert "HEAD yields less" in failed
    assert "FAIL m::sweep (m.f90:27)" in failed
    assert "PASS m::sweep (m.f90:123)" in failed


def test_changed_refusals_at_equal_totals(tmp_path, capsys):
    nest = {
        "routine": "m::step",
        "first_line": 5,
        "last_line": 8,
        "reason": "dependence",
    }
    base = write_preparation(tmp_path / "base", [], rejected=[nest, nest])
    head = write_preparation(
        tmp_path / "head", [], rejected=[nest, dict(nest, reason="call")]
    )
    print_refusals(read_preparation(base), read_preparation(head))
    assert capsys.readouterr().out.splitlines() == [
        "Removed refusal: m::step lines 5-8: dependence",
        "Added refusal: m::step lines 5-8: call",
    ]
