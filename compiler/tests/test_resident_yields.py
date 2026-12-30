"""What a preparation yields, and how two preparations compare."""

import json
import shutil
from pathlib import Path
from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.resident.__main__ import main
from compiler.resident.application import load, prepare
from compiler.resident.yields import (
    AddedEntry,
    Comparison,
    EntryChanges,
    EntryKey,
    EntryRecords,
    HostExit,
    HostNest,
    Yield,
    collect_entry_sequential,
    collect_gather_statements,
    collect_reasons,
    collect_statements,
    compare,
    compare_entries,
    compute_yield,
)
from compiler.tests.resident_application_support import (
    require_fortran,
)

ROOT = Path(__file__).resolve().parents[2]


def make_package(*entries):
    """
    Make a package of compiled entries.

    Each of `entries` is a routine and the number of nests of its entry,
    such as `("m::step", 2)`.
    """
    # An entry of the walls runs one sequential loop, in each of two regions.
    return {
        "entries": [
            {
                "entry_nests": {
                    "routine": routine,
                    "source_loop_spans": [[1, 2]] * nests,
                },
                "entry": {
                    "region_execution": [
                        {"sequential_loops": int(routine.endswith("walls"))}
                    ]
                    * 2
                },
            }
            for routine, nests in entries
        ]
    }


def make_rejection(routine, reason, **flags):
    return {"routine": routine, "reason": reason, **flags}


def make_exit(
    routine, text, first=None, last=None, *, source=None, unless=None
) -> HostExit:
    """Make host code of a yield, at lines `first` to `last` where given."""
    return {
        "routine": routine,
        "source": source,
        "first_line": first,
        "last_line": last,
        "text": text,
        "unless": unless,
    }


def make_nest(routine, reason, first=None, last=None) -> HostNest:
    """Make a **Nest** of a yield that stays on the host."""
    return {
        "routine": routine,
        "first_line": first,
        "last_line": last,
        "reason": reason,
    }


def test_yield_counts_nests_by_routine_and_names_statements_leaving_device():
    summary = {
        "rejected": [
            make_rejection(
                "m::step", "/tmp/build/fort_inline_1.f90:12: Cannot parallelize"
            ),
            make_rejection(
                "m::step",
                "unsupported inline numerical statement: Exit_Stmt",
                leave=True,
            ),
        ]
    }
    audit = [
        {"routine": "m::step", "text": "CALL  finish(a)", "access": "leave"},
        {"routine": "m::step", "text": "CALL show(a)", "access": "arrays"},
        {"routine": "m::walls", "text": "CALL peek", "access": "publish"},
    ]
    found = compute_yield(
        collect_entry_sequential(
            [make_package(("m::step", 2), ("m::step", 1), ("m::walls", 1))]
        ),
        summary,
        audit,
    )
    assert found == {
        "compiled": {"step": 3, "walls": 1},
        "host": {"step": 2},
        "sequential": {"walls": 2},
        "accesses": {"step": 1},
        "gather_accesses": {},
        "leaves": [
            make_exit("m::step", "(a loop nest)"),
            make_exit("m::step", "CALL finish(a)"),
        ],
        "publishes": [make_exit("m::walls", "CALL peek")],
        "rejected": [
            make_nest("m::step", "Cannot parallelize"),
            make_nest(
                "m::step", "unsupported inline numerical statement: Exit_Stmt"
            ),
        ],
    }

    # A routine goes by its name within its module, which it may leave for
    # another.
    assert (
        compute_yield(
            collect_entry_sequential(
                [make_package(("other::step", 3), ("m::walls", 1))]
            ),
            {"rejected": []},
            [],
        )["compiled"]
        == found["compiled"]
    )
    assert collect_statements(audit) == {"step": ["CALL show(a)"]}

    # The reasons go without the files they were found in.
    assert collect_reasons(summary) == {
        "step": [
            "Cannot parallelize",
            "unsupported inline numerical statement: Exit_Stmt",
        ]
    }


def test_more_on_host_or_new_way_off_device_is_worse_and_reverse_is_better():
    before: Yield = {
        "compiled": {"m::step": 3, "m::walls": 1, "m::moved": 2},
        "host": {"m::step": 1, "m::walls": 1},
        "sequential": {"m::walls": 2},
        "gather_accesses": {},
        "accesses": {"m::step": 1, "m::walls": 2},
        "leaves": [make_exit("m::step", "CALL finish(a)")],
        "publishes": [],
        "rejected": [],
    }
    found: Yield = {
        "compiled": {"m::step": 2, "m::walls": 2},
        "host": {"m::step": 2},
        "sequential": {"m::step": 2, "m::walls": 1},
        "gather_accesses": {},
        "accesses": {"m::step": 4, "m::walls": 1},
        "leaves": [make_exit("m::walls", "IF (masked) CALL correct(a)")],
        "publishes": [make_exit("m::step", "CALL peek")],
        "rejected": [],
    }
    comparison = compare(
        before,
        found,
        {"m::step": ["unsupported inline numerical statement: Exit_Stmt"]},
        {"m::step": ["CALL show(a)", "IF (kinds(1) == 3) THEN"]},
    )

    # The nests of a routine that entries no longer cover are no loss by
    # themselves: they may have moved to another routine.
    # Where they ended up on the host, or behind a host statement, that shows.
    assert comparison.worse == [
        "m::step: 2 loop nests stay on the host, 1 before (unsupported inline numerical statement: Exit_Stmt)",
        "m::step: entries run 2 loops one iteration after another, 0 before",
        "m::step: 4 host statements take arrays from the device, 1 before"
        "\n      CALL show(a)\n      IF (kinds(1) == 3) THEN",
        "walls: 1 host statements end the stay on the device, 0 before\n      IF (masked) CALL correct(a)",
        "step: 1 host statements bring every value back, 0 before\n      CALL peek",
    ]
    assert comparison.better == [
        "m::walls: 0 loop nests stay on the host, 1 before",
        "m::walls: entries run 1 loops one iteration after another, 2 before",
        "m::walls: 1 host statements take arrays from the device, 2 before",
        "step: 0 host statements end the stay on the device, 1 before",
    ]
    totals = [
        "1 end the stay on the device, 1 of them unconditionally; "
        "1 before, 1 unconditionally"
    ]
    assert compare(before, before, {}) == Comparison([], [], [], [], totals, [])

    # A statement that ends the stay as it did, with another text, costs what
    # it did.
    # It shows, though not as the statement it was.
    reworded: Yield = {
        **before,
        "leaves": [make_exit("m::step", "CALL finish(a, rows)")],
    }
    assert compare(before, reworded, {}) == Comparison(
        [],
        [],
        [],
        [],
        [
            *totals,
            "m::step, ending the stay on the device:"
            "\n    added, unconditional: CALL finish(a, rows)"
            "\n    removed, unconditional: CALL finish(a)",
        ],
        [],
    )


def test_gather_accesses_filed_under_owner_and_other_gather_names_stay_regular():
    audit = [
        {
            "routine": "immersed::scalar_ib::fort_gath1",
            "text": "fort_gath1_1_coef(n)  =  points(e)%ip(k)%coef",
            "access": "arrays",
        },
        {
            "routine": "immersed::scalar_ib::fort_gath1_count",
            "text": "t = t + size(points(e)%ip)",
            "access": "read",
        },
        {
            "routine": "immersed::scalar_ib::fort_gath2",
            "text": "CALL  bad_gather(a)",
            "access": "leave",
        },
        {
            "routine": "immersed::scalar_ib::fort_gath2_count",
            "text": "CALL  flush_gather",
            "access": "publish",
        },
        {
            "routine": "walls::fort_gath1",
            "text": "s = s + b",
            "access": "arrays",
        },
        {
            "routine": "walls::interp_fort_gath1",
            "text": "s = s + c",
            "access": "arrays",
        },
        {
            "routine": "walls::fort_gath1_helper1",
            "text": "s = s + d",
            "access": "arrays",
        },
    ]

    found = compute_yield({}, {"rejected": []}, audit)

    assert found["accesses"] == {
        "fort_gath1": 1,
        "fort_gath1_helper1": 1,
        "interp_fort_gath1": 1,
    }
    assert found.get("gather_accesses") == {"scalar_ib": 2}
    assert found["leaves"] == [
        make_exit("immersed::scalar_ib::fort_gath2", "CALL bad_gather(a)")
    ]
    assert found["publishes"] == [
        make_exit("immersed::scalar_ib::fort_gath2_count", "CALL flush_gather")
    ]
    assert collect_statements(audit) == {
        "fort_gath1": ["s = s + b"],
        "interp_fort_gath1": ["s = s + c"],
        "fort_gath1_helper1": ["s = s + d"],
    }
    assert collect_gather_statements(audit) == {
        "immersed::scalar_ib": [
            "fort_gath1_1_coef(n) = points(e)%ip(k)%coef",
            "t = t + size(points(e)%ip)",
        ]
    }


def test_gather_accesses_compare_without_entries():
    older: Yield = {
        "compiled": {"m::ib": 1},
        "host": {},
        "sequential": {},
        "accesses": {"ib": 2},
        "gather_accesses": {"ib": 2},
        "leaves": [],
        "publishes": [],
        "rejected": [],
    }

    grown: Yield = {**older, "gather_accesses": {"ib": 3}}
    comparison = compare(
        older,
        grown,
        {},
        gather_statements={"ib": ["a(n) = p(e)%c", "t = size(p(e)%ip)"]},
    )
    assert comparison.worse == [
        "ib: gather runs 3 host statements taking arrays from the device, "
        "2 before\n      a(n) = p(e)%c\n      t = size(p(e)%ip)"
    ]
    assert comparison.better == []
    assert comparison.gather_costs == []

    shrunk: Yield = {**grown, "gather_accesses": {"ib": 1}}
    assert compare(older, shrunk, {}).better == [
        "ib: gather runs 1 host statements taking arrays from the device, "
        "2 before"
    ]
    assert compare(older, shrunk, {}).worse == []


def test_leave_or_publish_in_gather_routine_is_worse_even_with_added_entry():
    before: Yield = {
        "compiled": {},
        "host": {},
        "sequential": {},
        "accesses": {},
        "gather_accesses": {},
        "leaves": [],
        "publishes": [],
        "rejected": [],
    }
    found: Yield = {
        "compiled": {"ib": 1},
        "host": {},
        "sequential": {},
        "accesses": {},
        "gather_accesses": {"ib": 2},
        "leaves": [make_exit("m::ib::fort_gath1", "CALL bad(a)")],
        "publishes": [make_exit("m::ib::fort_gath1_count", "CALL flush")],
        "rejected": [],
    }

    comparison = compare(
        before,
        found,
        {},
        entries=compare_entries(
            EntryRecords({}),
            EntryRecords({EntryKey("m::ib", ((10, 12),)): [0]}),
        ),
    )

    assert comparison.worse == [
        "ib::fort_gath1: 1 host statements end the stay on the device, "
        "0 before\n      CALL bad(a)",
        "ib::fort_gath1_count: 1 host statements bring every value back, "
        "0 before\n      CALL flush",
    ]
    assert comparison.gather_costs == [
        "ib: gather runs 2 host statements taking arrays from the device, "
        "0 before"
    ]


def make_entry(routine, *spans, directory="/out"):
    """
    Make an entry of `packages.json` whose **Entry nests** have `spans`.

    Its paths and generated names lie in `directory`.
    """
    return {
        "entry_nests": {
            "routine": routine,
            "source": f"{directory}/configured/a1_step.f90",
            "input_path": f"{directory}/extracted/fort_inline_a1.f90",
            "entry": "fort_inline_a1::region",
            "source_loop_spans": [list(span) for span in spans],
        },
        "directory": f"{directory}/entries/a1",
        "entry": {"region_execution": []},
    }


def read_entries(packages):
    return EntryRecords(collect_entry_sequential(packages))


def test_entries_compare_by_routine_key_and_spans_without_paths():
    before = [
        {
            "entries": [
                make_entry("m::step", (10, 20)),
                make_entry("m::walls", (5, 8), (9, 12)),
            ]
        }
    ]
    elsewhere = [
        {
            "entries": [
                make_entry("m::walls", (5, 8), (9, 12), directory="/other"),
            ]
        },
        {"entries": [make_entry("m::step", (10, 20), directory="/other")]},
    ]
    assert compare_entries(
        read_entries(before),
        read_entries(elsewhere),
    ) == EntryChanges(added=[], removed=[], moved=[])

    # As many nests in the routine as before, in other entries.
    split = [
        {
            "entries": [
                make_entry("m::step", (10, 20)),
                make_entry("m::walls", (5, 8)),
                make_entry("m::walls", (9, 12)),
            ]
        }
    ]
    assert compare_entries(
        read_entries(before),
        read_entries(split),
    ) == EntryChanges(
        added=[
            AddedEntry(EntryKey("m::walls", ((5, 8),)), 0),
            AddedEntry(EntryKey("m::walls", ((9, 12),)), 0),
        ],
        removed=[EntryKey("m::walls", ((5, 8), (9, 12)))],
        moved=[],
    )
    assert (
        EntryKey("m::walls", ((5, 8), (9, 12))).format()
        == "m::walls, lines 5-8, 9-12"
    )


def test_entry_that_appears_more_often_is_added():
    once = [{"entries": [make_entry("m::step", (10, 20))]}]
    twice = [{"entries": [make_entry("m::step", (10, 20))] * 2}]

    assert compare_entries(
        read_entries(once),
        read_entries(twice),
    ) == EntryChanges(
        added=[AddedEntry(EntryKey("m::step", ((10, 20),)), 0)],
        removed=[],
        moved=[],
    )
    assert compare_entries(
        read_entries(twice),
        read_entries(once),
    ) == EntryChanges(
        added=[],
        removed=[EntryKey("m::step", ((10, 20),))],
        moved=[],
    )


def make_sequential_entry(routine, *spans, sequential=0):
    """Make a package entry with the given total sequential loop count."""
    return {
        "entry_nests": {
            "routine": routine,
            "source_loop_spans": [list(span) for span in spans],
        },
        "entry": {"region_execution": [{"sequential_loops": sequential}]},
    }


class CountedYield(NamedTuple):
    """What one side yields and the counts it compares per **Entry**."""

    yields: Yield
    entries: EntryRecords


def read_yield(packages, audit=()):
    """Count sequential loops once for both the totals and the comparison."""
    entries = collect_entry_sequential(packages)
    return CountedYield(
        compute_yield(entries, {"rejected": []}, audit), EntryRecords(entries)
    )


def test_added_entry_with_sequential_loops_and_gather_is_not_worse():
    before_packages = [{"entries": [make_sequential_entry("m::ib", (1, 4))]}]
    found_packages = [
        {
            "entries": [
                make_sequential_entry("m::ib", (1, 4)),
                make_sequential_entry("m::ib", (10, 14), sequential=1),
                make_sequential_entry("m::ib", (20, 24), sequential=2),
            ]
        }
    ]
    found_audit = [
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
    ]

    before = read_yield(before_packages)
    found = read_yield(found_packages, found_audit)

    changes = compare_entries(before.entries, found.entries)
    assert changes.added == [
        AddedEntry(EntryKey("m::ib", ((10, 14),)), 1),
        AddedEntry(EntryKey("m::ib", ((20, 24),)), 2),
    ]

    comparison = compare(
        before.yields,
        found.yields,
        {},
        gather_statements=collect_gather_statements(found_audit),
        entries=changes,
    )
    assert comparison.worse == []
    assert comparison.better == []
    assert comparison.gather_costs == [
        "ib: gather runs 2 host statements taking arrays from the device, "
        "0 before"
    ]
    assert comparison.added_sequential == [
        "m::ib, lines 10-14 (1 sequential loop)",
        "m::ib, lines 20-24 (2 sequential loops)",
    ]


def test_matched_entry_sequential_increase_is_worse_beside_added_entry():
    before_packages = [
        {"entries": [make_sequential_entry("m::ib", (1, 4), sequential=0)]}
    ]
    found_packages = [
        {
            "entries": [
                make_sequential_entry("m::ib", (1, 4), sequential=2),
                make_sequential_entry("m::ib", (10, 14), sequential=1),
            ]
        }
    ]
    before = read_yield(before_packages)
    found = read_yield(found_packages)

    comparison = compare(
        before.yields,
        found.yields,
        {},
        entries=compare_entries(before.entries, found.entries),
    )
    assert comparison.worse == [
        "ib: entries run 2 loops one iteration after another, 0 before"
    ]
    assert comparison.added_sequential == [
        "m::ib, lines 10-14 (1 sequential loop)"
    ]


def test_routine_with_removed_and_added_entries_falls_back_to_routine_total():
    # Simulates a line shift (1-4 -> 2-5) with a sequential loop regression.
    before_packages = [
        {"entries": [make_sequential_entry("m::ib", (1, 4), sequential=0)]}
    ]
    found_packages = [
        {"entries": [make_sequential_entry("m::ib", (2, 5), sequential=1)]}
    ]
    before = read_yield(before_packages)
    found = read_yield(found_packages)

    comparison = compare(
        before.yields,
        found.yields,
        {},
        entries=compare_entries(before.entries, found.entries),
    )
    assert comparison.worse == [
        "ib: entries run 1 loops one iteration after another, 0 before"
    ]
    assert comparison.added_sequential == []


def test_duplicate_entry_key_matches_base_multiplicity_and_treats_surplus_as_added():
    before_packages = [
        {"entries": [make_sequential_entry("m::ib", (1, 4), sequential=0)]}
    ]
    found_packages = [
        {
            "entries": [
                make_sequential_entry("m::ib", (1, 4), sequential=3),
                make_sequential_entry("m::ib", (1, 4), sequential=0),
            ]
        }
    ]
    before = read_yield(before_packages)
    found = read_yield(found_packages)

    assert found.yields["compiled"] == {"ib": 2}
    assert found.yields["sequential"] == {"ib": 3}
    changes = compare_entries(before.entries, found.entries)
    assert changes.added == [AddedEntry(EntryKey("m::ib", ((1, 4),)), 3)]

    comparison = compare(
        before.yields,
        found.yields,
        {},
        entries=changes,
    )
    assert comparison.worse == []
    assert comparison.added_sequential == [
        "m::ib, lines 1-4 (3 sequential loops)"
    ]


def test_gather_increase_without_added_entry_in_same_routine_is_worse():
    before_packages = [{"entries": [make_sequential_entry("m::other", (1, 4))]}]
    found_packages = [
        {
            "entries": [
                make_sequential_entry("m::other", (1, 4)),
                make_sequential_entry("m::other", (10, 14)),
            ]
        }
    ]
    found_audit = [
        {
            "routine": "m::ib::fort_gath1",
            "text": "c(n) = p(e)%c",
            "access": "arrays",
        }
    ]
    before = read_yield(before_packages)
    found = read_yield(found_packages, found_audit)

    comparison = compare(
        before.yields,
        found.yields,
        {},
        gather_statements=collect_gather_statements(found_audit),
        entries=compare_entries(before.entries, found.entries),
    )
    assert comparison.worse == [
        "ib: gather runs 1 host statements taking arrays from the device, "
        "0 before\n      c(n) = p(e)%c"
    ]
    assert comparison.gather_costs == []


@pytest.mark.parametrize(
    ("record", "missing"),
    [("prepared.json", "gather_accesses"), ("packages.json", "entry_nests")],
)
def test_compare_rejects_unsupported_records_before_preparing(
    tmp_path, capsys, record, missing
):
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    packages = [make_package(("m::step", 1))]
    yielded = dict(
        compute_yield(collect_entry_sequential(packages), {"rejected": []}, [])
    )
    if missing == "gather_accesses":
        del yielded[missing]
    else:
        entry = packages[0]["entries"][0]
        entry["region"] = entry.pop(missing)
    (earlier / "prepared.json").write_text(json.dumps({"yields": yielded}))
    (earlier / "packages.json").write_text(json.dumps(packages))
    output = tmp_path / "new"

    with pytest.raises(SystemExit) as failure:
        main(
            [
                str(ROOT / "benchmarks/cdu/cdu.toml"),
                "--compare",
                str(earlier),
                "--output",
                str(output),
                "--fortran",
                "gfortran",
                "--prepare-only",
            ]
        )

    assert failure.value.code == 1
    message = capsys.readouterr().err
    assert str(earlier / record) in message
    assert missing in message
    assert "prepare it again" in message
    assert "Traceback" not in message
    assert not output.exists()


@pytest.fixture(scope="module")
def prepare_cdu(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cdu") / "baseline"
    application = load(ROOT / "benchmarks/cdu/cdu.toml")
    first = prepare(
        application,
        {},
        directory,
        variant="default",
        fortran=require_fortran(),
    )
    return directory, first


def test_preparation_says_what_it_yields_and_is_compared_with_earlier_one_on_request(
    tmp_path, capsys, prepare_cdu
):
    application = load(ROOT / "benchmarks/cdu/cdu.toml")
    baseline, first = prepare_cdu
    found = first["yields"]
    assert sum(found["compiled"].values()) >= 4
    assert found["host"] == {}
    assert (
        json.loads((baseline / "prepared.json").read_text())["yields"] == found
    )

    # The same preparation yields what the earlier one did.
    capsys.readouterr()
    prepare(
        application,
        {},
        tmp_path / "same",
        variant="default",
        fortran=require_fortran(),
        earlier=baseline,
    )
    assert f"yields what the one in {baseline} does" in capsys.readouterr().out

    # The sources change under the description: one loop of a nest now needs
    # what its last iteration left, so it runs its iterations one after another.
    # Every nest is still in an entry, and the results are right.
    shutil.copytree(ROOT / "benchmarks/cdu", tmp_path / "cdu")
    source = tmp_path / "cdu/src/cdu.f90"
    assert "          arr(i,j,k) = val\n" in source.read_text()
    source.write_text(
        source.read_text().replace(
            "          arr(i,j,k) = val\n",
            "          arr(i,j,k) = val + 0 * arr(i-1,j,k)\n",
        )
    )
    changed = load(tmp_path / "cdu/cdu.toml")
    with pytest.raises(
        ValueError, match="yields less than the one in"
    ) as failure:
        prepare(
            changed,
            {},
            tmp_path / "less",
            variant="default",
            fortran=require_fortran(),
            earlier=baseline,
        )
    assert (
        "set: entries run 1 loops one iteration after another, 0 before"
        in str(failure.value)
    )

    # What was prepared is there to look at, and the other way round it is the
    # better one.
    assert json.loads((tmp_path / "less/prepared.json").read_text())["yields"][
        "sequential"
    ] == {"set": 1}
    capsys.readouterr()
    prepare(
        application,
        {},
        tmp_path / "more",
        variant="default",
        fortran=require_fortran(),
        earlier=tmp_path / "less",
    )
    assert (
        f"Better than the one in {tmp_path / 'less'}:\n  set: entries run 0 loops one iteration after another, 1 before"
        in capsys.readouterr().out
    )

    # A directory without a preparation, or with one that does not say what it
    # yields, is none to compare with.
    with pytest.raises(ValueError, match="No preparation to compare with"):
        prepare(
            application,
            {},
            tmp_path / "none",
            variant="default",
            fortran=require_fortran(),
            earlier=tmp_path / "missing",
        )

    # Said before anything is prepared.
    assert not (tmp_path / "none").exists()

    old = shutil.copytree(baseline, tmp_path / "legacy")
    (old / "prepared.json").write_text(
        json.dumps(
            {key: value for key, value in first.items() if key != "yields"}
        )
    )
    with pytest.raises(
        ValueError, match="does not say what its preparation yields"
    ):
        prepare(
            application,
            {},
            tmp_path / "old",
            variant="default",
            fortran=require_fortran(),
            earlier=old,
        )


def test_compare_allows_added_entry_sequential_loops_and_falls_back_without_packages(
    tmp_path, capsys, prepare_cdu
):
    shutil.copytree(ROOT / "benchmarks/cdu", tmp_path / "cdu")
    source = tmp_path / "cdu/src/cdu.f90"
    baseline, _ = prepare_cdu

    anchor = indent(
        dedent("""\
              !$OMP END PARALLEL DO
            end subroutine set
            """),
        "  ",
    )
    assert anchor in source.read_text()
    replacement = indent(
        dedent("""\
              !$OMP END PARALLEL DO
              call start_hot()
              do k = 2, Unz + 1
                do j = 2, Uny + 1
                  do i = 2, Unx + 1
                    arr(i,j,k) = val + 0 * arr(i-1,j,k)
                  end do
                end do
              end do
            end subroutine set
            """),
        "  ",
    )
    source.write_text("! Move the nests.\n" + source.read_text())

    def run_compare(earlier, output):
        main(
            [
                str(tmp_path / "cdu/cdu.toml"),
                "--compare",
                str(earlier),
                "--output",
                str(tmp_path / output),
                "--fortran",
                require_fortran(),
                "--prepare-only",
                "--jobs",
                "1",
            ]
        )

    capsys.readouterr()
    run_compare(baseline, "moved")
    moved = capsys.readouterr().out
    assert "Entries moved (4):" in moved
    assert "  momentumadvection::set, lines 21-27 -> 22-28" in moved
    assert "Entries added" not in moved
    assert "Entries removed" not in moved
    assert f"yields what the one in {baseline} does" in moved

    source.write_text(source.read_text().replace(anchor, replacement, 1))
    run_compare(baseline, "with_packages")
    out = capsys.readouterr().out
    assert "Entries added (1):" in out
    assert "  momentumadvection::set, lines 31-37 (1 sequential loop)" in out
    assert "Entries moved (4):" in out
    assert "  momentumadvection::set, lines 21-27 -> 22-28" in out
    assert "Entries removed" not in out

    # Without packages.json in the earlier preparation, comparison falls back
    # to routine-level sequential totals and catches the increase.
    old = shutil.copytree(baseline, tmp_path / "base")
    (old / "packages.json").unlink()
    with pytest.raises(SystemExit) as failure:
        run_compare(old, "without_packages")
    assert failure.value.code == 1
    assert (
        "set: entries run 1 loops one iteration after another, 0 before"
        in capsys.readouterr().err
    )

    # Model an earlier compiler mapping the inner loop of the same nest.
    # Give both sources the dependency but keep the earlier execution record.
    def add_dependency(text):
        return text.replace(
            "arr(i,j,k) = val\n", "arr(i,j,k) = val + arr(i-1,j,k)\n", 1
        )

    source.write_text(add_dependency(source.read_text()))
    packages = json.loads((baseline / "packages.json").read_text())
    for package in packages:
        for entry in package["entries"]:
            nests = entry["entry_nests"]
            if nests["routine"] == "momentumadvection::set":
                previous = tmp_path / "previous.f90"
                previous.write_text(
                    add_dependency(Path(nests["source"]).read_text())
                )
                nests["source"] = str(previous)
    (old / "packages.json").write_text(json.dumps(packages))

    with pytest.raises(SystemExit) as failure:
        run_compare(old, "lost_parallelism")
    assert failure.value.code == 1
    result = capsys.readouterr()
    assert (
        "set: entries run 1 loops one iteration after another, 0 before"
        in result.err
    )
    assert "Entries added (1):" in result.out
    assert (
        "  momentumadvection::set, lines 31-37 (1 sequential loop)"
        in result.out
    )
    assert "  momentumadvection::set, lines 21-27 -> 22-28" in result.out


def test_conditional_exit_that_becomes_unconditional_is_worse():
    call = {"routine": "m::forward", "text": "CALL cb(x)", "access": "leave"}
    conditional = compute_yield(
        {}, {"rejected": []}, [{**call, "unless": "cb is bump"}]
    )
    unconditional = compute_yield({}, {"rejected": []}, [call])

    assert conditional != unconditional
    assert compare(conditional, unconditional, {}).worse == [
        "m::forward: CALL cb(x) now ends the stay on the device "
        "unconditionally, before only unless cb is bump"
    ]

    # The reverse is not worse, and graded neither way: it shows with both.
    reverse = compare(unconditional, conditional, {})
    assert reverse.worse == reverse.better == []
    assert reverse.host_code[1:] == [
        "m::forward, ending the stay on the device:"
        "\n    conditional: CALL cb(x) unless cb is bump, before unconditional"
    ]
    assert compare(conditional, unconditional, {}).host_code[1:] == [
        "m::forward, ending the stay on the device:"
        "\n    unconditional: CALL cb(x), before unless cb is bump"
    ]


def make_exit_yield(*leaves) -> Yield:
    """Make a yield whose host code ends the stay at `leaves` alone."""
    return {
        "compiled": {},
        "host": {},
        "sequential": {},
        "accesses": {},
        "gather_accesses": {},
        "leaves": list(leaves),
        "publishes": [],
        "rejected": [],
    }


def test_exits_of_one_text_pair_by_order_and_third_shows_as_added():
    def call(line, unless=None):
        return make_exit(
            "m::step",
            "CALL cb(x)",
            line,
            line,
            source="step.f90",
            unless=unless,
        )

    before = make_exit_yield(call(10, "cb is bump"), call(20))
    found = make_exit_yield(
        call(12, "cb is bump"), call(22), call(30, "cb is bump")
    )

    comparison = compare(before, found, {})
    assert comparison.host_code == [
        "3 end the stay on the device, 1 of them unconditionally; "
        "2 before, 1 unconditionally",
        "m::step, ending the stay on the device:"
        "\n    added, conditional: CALL cb(x) (step.f90, line 30) "
        "unless cb is bump",
    ]
    assert comparison.worse == [
        "step: 3 host statements end the stay on the device, 2 before"
        "\n      CALL cb(x) (step.f90, line 30) unless cb is bump"
    ]

    # Paired the other way, the first would have lost its condition.
    assert not any("unconditionally" in line for line in comparison.worse)


def test_changed_condition_shows_both_and_grades_nothing():
    def call(unless):
        return make_exit("m::step", "CALL cb(x)", 10, 10, unless=unless)

    comparison = compare(
        make_exit_yield(call("cb is bump")),
        make_exit_yield(call("cb is fill")),
        {},
    )
    assert comparison.worse == comparison.better == []
    assert comparison.host_code == [
        "1 end the stay on the device, 0 of them unconditionally; "
        "1 before, 0 unconditionally",
        "m::step, ending the stay on the device:"
        "\n    conditional: CALL cb(x) (line 10) unless cb is fill, before "
        "unless cb is bump",
    ]


def test_removed_exit_shows_as_removed_and_unchanged_exit_lists_only_totals():
    nest = make_exit("m::step", "(a loop nest)", 191, 316, source="step.f90")
    before = make_exit_yield(nest, make_exit("m::walls", "CALL show(a)"))
    found = make_exit_yield(make_exit("m::walls", "CALL show(a)"))

    assert compare(before, found, {}).host_code == [
        "1 end the stay on the device, 1 of them unconditionally; "
        "2 before, 2 unconditionally",
        "m::step, ending the stay on the device:"
        "\n    removed, unconditional: (a loop nest) (step.f90, lines 191-316)",
    ]
    assert compare(found, found, {}).host_code == [
        "1 end the stay on the device, 1 of them unconditionally; "
        "1 before, 1 unconditionally",
    ]
    assert compare(make_exit_yield(), make_exit_yield(), {}).host_code == []


def make_nest_yield(*nests) -> Yield:
    """
    Make the yield of a preparation whose **Nests** on the host are `nests`,
    each a routine, a reason and its lines.
    """
    rejected = [
        {
            **make_rejection(routine, reason),
            "first_line": first,
            "last_line": last,
        }
        for routine, reason, first, last in nests
    ]
    return compute_yield({}, {"rejected": rejected}, [])


def test_split_nest_inside_one_earlier_nest_is_noted_beside_spans():
    helper = "unsupported inline numerical statement: unresolved source helper"
    scalar = "inline private scalar reads require a definition"
    before = make_nest_yield(
        ("m::step", helper, 191, 316),
        ("m::walls", "Cannot parallelize", 10, 20),
    )
    found = make_nest_yield(
        ("other::step", scalar, 198, 222),
        ("other::step", scalar, 255, 277),
        ("m::walls", "Cannot parallelize", 10, 20),
    )

    comparison = compare(before, found, {"step": [scalar]})
    assert comparison.host_nests == [
        "other::step:"
        f"\n    before: lines 191-316: {helper}"
        f"\n    now: lines 198-222: {scalar} (inside lines 191-316 before)"
        f"\n    now: lines 255-277: {scalar} (inside lines 191-316 before)"
    ]

    # Still more nests on the host: still worse.
    assert comparison.worse == [
        f"step: 2 loop nests stay on the host, 1 before ({scalar})"
    ]
    assert compare(found, found, {}).host_nests == []


@pytest.mark.parametrize(
    "earlier",
    [
        # Two that it overlaps.
        [(100, 150), (151, 200)],
        # One that it overlaps without lying inside it.
        [(130, 200)],
        # None that it overlaps.
        [(10, 20), (300, 310)],
    ],
)
def test_nest_overlapping_no_single_earlier_nest_is_listed_without_note(
    earlier,
):
    before = make_nest_yield(
        *(("m::step", "earlier", first, last) for first, last in earlier)
    )
    found = make_nest_yield(("m::step", "now", 120, 180))

    (listed,) = compare(before, found, {}).host_nests
    assert listed.endswith("\n    now: lines 120-180: now")


def test_nest_reasons_compare_without_folders_and_show_first_clause():
    def conflict(folder):
        return (
            f"{folder}/inline_1.f90:3: Cannot parallelize: RAW conflict on u; "
            f"accesses at {folder}/inline_1.f90:99; relation [p1] -> {{ S1 }}"
        )

    before = make_nest_yield(("m::step", conflict("/out/a/extracted"), 10, 20))
    found = make_nest_yield(("m::step", conflict("/tmp/b/extracted"), 10, 20))
    assert compare(before, found, {}).host_nests == []

    # Divisions and array constructors keep their slashes.
    moved = make_nest_yield(("m::step", "(/1, 2/) and a/b/c(i)", 12, 20))
    assert compare(found, moved, {}).host_nests == [
        "m::step:"
        "\n    before: lines 10-20: Cannot parallelize: RAW conflict on u; ..."
        "\n    now: lines 12-20: (/1, 2/) and a/b/c(i) (inside lines 10-20 "
        "before)"
    ]
