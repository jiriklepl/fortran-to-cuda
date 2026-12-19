"""What a preparation yields, and how two preparations compare."""

import json
import shutil
from pathlib import Path

import pytest

from compiler.resident.application import load, prepare
from compiler.resident.yields import (
    EntryKey,
    Yield,
    collect_reasons,
    collect_statements,
    compare,
    compare_entries,
    compute_yield,
    count_entry_keys,
)
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    require_fortran,
)

ROOT = Path(__file__).resolve().parents[2]


def make_package(*entries):
    """
    Make a package of compiled entries.

    Each of `entries` is a procedure and the number of nests of its entry,
    such as `("m::step", 2)`.
    """
    # An entry of the walls runs one sequential loop, in each of two regions.
    return {
        "entries": [
            {
                "entry_nests": {
                    "procedure": procedure,
                    "source_loop_spans": [[1, 2]] * nests,
                },
                "entry": {
                    "region_execution": [
                        {"sequential_loops": int(procedure.endswith("walls"))}
                    ]
                    * 2
                },
            }
            for procedure, nests in entries
        ]
    }


def make_rejection(procedure, reason, **flags):
    return {"procedure": procedure, "reason": reason, **flags}


def test_a_yield_counts_nests_by_procedure_and_names_the_statements_that_leave_the_device():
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
        {"procedure": "m::step", "text": "CALL  finish(a)", "access": "leave"},
        {"procedure": "m::step", "text": "CALL show(a)", "access": "arrays"},
        {"procedure": "m::walls", "text": "CALL peek", "access": "publish"},
    ]
    found = compute_yield(
        [make_package(("m::step", 2), ("m::step", 1), ("m::walls", 1))],
        summary,
        audit,
    )
    assert found == {
        "compiled": {"step": 3, "walls": 1},
        "host": {"step": 2},
        "sequential": {"walls": 2},
        "accesses": {"step": 1},
        "leaves": ["step: (a loop nest)", "step: CALL finish(a)"],
        "publishes": ["walls: CALL peek"],
    }

    # A procedure goes by its name within its module, which it may leave for
    # another.
    assert (
        compute_yield(
            [make_package(("other::step", 3), ("m::walls", 1))],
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


def test_more_on_the_host_or_a_new_way_off_the_device_is_worse_and_the_reverse_is_better():
    before: Yield = {
        "compiled": {"m::step": 3, "m::walls": 1, "m::moved": 2},
        "host": {"m::step": 1, "m::walls": 1},
        "sequential": {"m::walls": 2},
        "accesses": {"m::step": 1, "m::walls": 2},
        "leaves": ["m::step: CALL finish(a)"],
        "publishes": [],
    }
    found: Yield = {
        "compiled": {"m::step": 2, "m::walls": 2},
        "host": {"m::step": 2},
        "sequential": {"m::step": 2, "m::walls": 1},
        "accesses": {"m::step": 4, "m::walls": 1},
        "leaves": ["m::walls: IF (masked) CALL correct(a)"],
        "publishes": ["m::step: CALL peek"],
    }
    worse, better = compare(
        before,
        found,
        {"m::step": ["unsupported inline numerical statement: Exit_Stmt"]},
        {"m::step": ["CALL show(a)", "IF (kinds(1) == 3) THEN"]},
    )

    # The nests of a procedure that entries no longer cover are no loss by
    # themselves: they may have moved to another procedure.
    # Where they ended up on the host, or behind a host statement, that shows.
    assert worse == [
        "m::step: 2 loop nests stay on the host, 1 before (unsupported inline numerical statement: Exit_Stmt)",
        "m::step: entries run 2 loops one iteration after another, 0 before",
        "m::step: 4 host statements take arrays from the device, 1 before"
        "\n      CALL show(a)\n      IF (kinds(1) == 3) THEN",
        "m::walls: 1 host statements end the stay on the device, 0 before\n      IF (masked) CALL correct(a)",
        "m::step: 1 host statements bring every value back, 0 before\n      CALL peek",
    ]
    assert better == [
        "m::walls: 0 loop nests stay on the host, 1 before",
        "m::walls: entries run 1 loops one iteration after another, 2 before",
        "m::walls: 1 host statements take arrays from the device, 2 before",
        "m::step: 0 host statements end the stay on the device, 1 before",
    ]
    assert compare(before, before, {}) == ([], [])

    # A statement that ends the stay as it did, with another text, is the
    # statement it was.
    reworded: Yield = {**before, "leaves": ["m::step: CALL finish(a, rows)"]}
    assert compare(before, reworded, {}) == ([], [])


def make_entry(procedure, *spans, directory="/out"):
    """
    Make an entry of `packages.json` whose **Entry nests** have `spans`.

    Its paths and generated names lie in `directory`.
    """
    return {
        "entry_nests": {
            "procedure": procedure,
            "source": f"{directory}/configured/a1_step.f90",
            "input_path": f"{directory}/extracted/fort_inline_a1.f90",
            "entry": "fort_inline_a1::region",
            "source_loop_spans": [list(span) for span in spans],
        },
        "directory": f"{directory}/entries/a1",
        "entry": {"region_execution": []},
    }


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
        count_entry_keys(before), count_entry_keys(elsewhere)
    ) == ([], [])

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
        count_entry_keys(before), count_entry_keys(split)
    ) == (
        [EntryKey("m::walls", ((5, 8),)), EntryKey("m::walls", ((9, 12),))],
        [EntryKey("m::walls", ((5, 8), (9, 12)))],
    )
    assert (
        EntryKey("m::walls", ((5, 8), (9, 12))).format()
        == "m::walls, lines 5-8, 9-12"
    )


def test_entry_keys_match_across_the_package_key_rename():
    earlier = {
        "region": {
            "procedure": "m::walls",
            "source_loop_spans": [[5, 8], [9, 12]],
        }
    }
    current = make_entry("m::walls", (5, 8), (9, 12))

    assert count_entry_keys([{"entries": [earlier, current]}]) == {
        EntryKey("m::walls", ((5, 8), (9, 12))): 2
    }


def test_entry_that_appears_more_often_is_added():
    once = [{"entries": [make_entry("m::step", (10, 20))]}]
    twice = [{"entries": [make_entry("m::step", (10, 20))] * 2}]

    assert compare_entries(count_entry_keys(once), count_entry_keys(twice)) == (
        [EntryKey("m::step", ((10, 20),))],
        [],
    )
    assert compare_entries(count_entry_keys(twice), count_entry_keys(once)) == (
        [],
        [EntryKey("m::step", ((10, 20),))],
    )


@pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_a_preparation_says_what_it_yields_and_is_compared_with_an_earlier_one_on_request(
    tmp_path, capsys
):
    application = load(ROOT / "benchmarks/cdu/cdu.toml")
    first = prepare(
        application,
        {},
        tmp_path / "first",
        variant="default",
        fortran=require_fortran(),
    )
    found = first["yields"]
    assert sum(found["compiled"].values()) >= 4
    assert found["host"] == {}
    assert (
        json.loads((tmp_path / "first/prepared.json").read_text())["yields"]
        == found
    )

    # The same preparation yields what the earlier one did.
    capsys.readouterr()
    prepare(
        application,
        {},
        tmp_path / "same",
        variant="default",
        fortran=require_fortran(),
        earlier=tmp_path / "first",
    )
    assert (
        f"yields what the one in {tmp_path / 'first'} does"
        in capsys.readouterr().out
    )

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
            earlier=tmp_path / "first",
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
        f"Better than in {tmp_path / 'less'}: set: entries run 0 loops one iteration after another, 1 before"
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

    (tmp_path / "first/prepared.json").write_text(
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
            earlier=tmp_path / "first",
        )
