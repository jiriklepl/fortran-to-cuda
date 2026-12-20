"""Host access for FINAL on the old destination of MOVE_ALLOC."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

WORK = RESIDENT / "move_alloc/work.f90"
MAIN = RESIDENT / "move_alloc/main.f90"
REENTRY = RESIDENT / "move_alloc/reentry.f90"
SELECTED = ("work::step", "work::increment")
KEYWORDS = "to=other, from=box"


def write_move(arguments="box, other", *, dtype="type(token)"):
    """Vary the argument order and the declarations of both allocatables."""
    return (
        WORK.read_text()
        .replace("move_alloc(box, other)", f"move_alloc({arguments})")
        .replace("type(token), allocatable", f"{dtype}, allocatable")
    )


def write_renamed_move(arguments):
    """Import the intrinsic under a local name."""
    header = dedent("""\
        module utils
          intrinsic :: move_alloc
        end module
        module work
          use utils, only: transfer_to => move_alloc
        """)
    return (
        write_move(arguments)
        .replace("module work", header)
        .replace("call move_alloc(", "call transfer_to(")
    )


@pytest.mark.parametrize(
    ("source", "name"),
    [
        pytest.param(WORK, "move_alloc", id="positional"),
        pytest.param(write_move(KEYWORDS), "move_alloc", id="keywords"),
        pytest.param(
            write_renamed_move("box, other"), "transfer_to", id="renamed"
        ),
        pytest.param(
            write_renamed_move(KEYWORDS), "transfer_to", id="renamed_keywords"
        ),
    ],
)
def test_move_alloc_hands_back_arrays_before_final(source, name, tmp_path):
    report, text = prepare_sources(
        tmp_path,
        {WORK.name: source},
        ("work::step",),
        minimum_nests=1,
    ).select_source(WORK.name)
    (finding,) = report["audit"]
    assert finding["procedure"] == "work::step"
    assert finding["text"].startswith(f"CALL {name}(")
    assert finding["access"] == "leave"
    assert (
        text.index("call resident_require(fort_device_run(")
        < text.index("call resident%end_epoch()")
        < text.index(f"call {name}(")
    )


@pytest.mark.parametrize("final", [True, False])
@pytest.mark.parametrize("dtype", ["integer", "type(plain)"])
def test_move_alloc_without_final_leaves_unrelated_arrays_on_device(
    dtype, final, tmp_path
):
    plain = dedent("""\
        type plain
          integer :: id
        end type
        type token
        """)
    source = write_move(dtype=dtype).replace("type token", plain)
    if not final:
        source = source.replace("    final :: finish", "")
    report, text = prepare_sources(
        tmp_path, {WORK.name: source}, ("work::step",), minimum_nests=1
    ).select_source(WORK.name)
    assert report["audit"] == []
    assert "resident%end_epoch()" not in text


def test_move_alloc_may_finalize_old_destination_even_with_integer_source(
    tmp_path,
):
    declarations = dedent("""\
        integer, allocatable :: box
        class(*), allocatable :: other
        """)
    source = write_move(KEYWORDS).replace(
        "type(token), allocatable :: box, other", declarations
    )
    report, _ = prepare_sources(
        tmp_path, {WORK.name: source}, ("work::step",), minimum_nests=1
    )
    (finding,) = report["audit"]
    assert finding["access"] == "leave"


@pytest.mark.parametrize("final", [True, False])
def test_move_alloc_preserves_status_write_before_destination(tmp_path, final):
    source = write_move("stat=a(1), from=box, to=other", dtype="integer")
    if not final:
        source = source.replace("    final :: finish", "")
    report, text = prepare_sources(
        tmp_path, {WORK.name: source}, ("work::step",), minimum_nests=1
    ).select_source(WORK.name)
    (finding,) = report["audit"]
    assert finding["arrays"] == ["a"]
    assert finding["access"] == "arrays"
    assert text.index(
        "resident%host_takes(", text.index("end do")
    ) < text.index("call move_alloc(")


def test_module_routine_named_move_alloc_keeps_its_own_effects(tmp_path):
    routine = dedent("""\
        subroutine move_alloc(x, y)
          type(token), allocatable :: x, y
        end subroutine
        end module
        """)
    report, _ = prepare_sources(
        tmp_path,
        {WORK.name: write_move().replace("end module", routine)},
        ("work::step",),
        minimum_nests=1,
    )
    assert report["audit"] == []


def test_reentry_during_move_alloc_ends_epoch_with_ordinary_storage(tmp_path):
    report, text = prepare_sources(
        tmp_path, (REENTRY,), SELECTED, minimum_nests=2
    ).select_source(REENTRY.name)
    control, _ = prepare_sources(
        tmp_path / "control",
        {
            REENTRY.name: REENTRY.read_text().replace(
                "call move_alloc(box, other)", ""
            )
        },
        SELECTED,
        minimum_nests=2,
    )
    assert control["temporaries"] == [
        {"procedure": "work::step", "name": "old"}
    ]
    assert report["temporaries"] == []
    assert (
        text.index("allocate(old(")
        < text.index("call resident%end_epoch()")
        < text.index("call move_alloc(")
        < text.index("deallocate(old)")
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("work", "main", "expected"),
    [
        pytest.param(WORK, MAIN, 2, id="positional"),
        pytest.param(REENTRY, MAIN, 21, id="reentry"),
        pytest.param(write_renamed_move(KEYWORDS), MAIN, 2, id="renamed"),
        pytest.param(write_move(KEYWORDS), MAIN, 2, id="keywords"),
        pytest.param(
            write_move().replace("a(1) + x%id", "10*a(1) + x%id"),
            MAIN,
            11,
            id="order",
        ),
        pytest.param(
            WORK,
            MAIN.read_text().replace(", other)", ")"),
            1,
            id="unallocated",
        ),
        pytest.param(write_move(dtype="integer"), MAIN, 1, id="integer"),
    ],
)
def test_move_alloc_preserves_final_writes(
    work, main, expected, tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {WORK.name: work},
        {"main": main},
        SELECTED if work == REENTRY else ("work::step",),
        minimum_nests=1,
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=1)
    assert int(output) == expected
