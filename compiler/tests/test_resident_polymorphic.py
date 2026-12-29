"""Host access to polymorphic arrays and copies handed to Entries."""

from textwrap import dedent, indent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "polymorphic/work.f90"

MAIN = RESIDENT / "polymorphic/main.f90"

ROUTINES = ("work::*",)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("polymorphic")
    return prepare_sources(tmp_path, {"work.f90": SOURCE}, ROUTINES).texts[
        "work.f90"
    ]


def test_select_type_publishes_values_at_host_use(prepared):
    for routine in ("look", "section", "change", "through_pointer"):
        before, after = read_routine_text(prepared, routine).split(
            "type is (real(8))"
        )
        assert "resident%publish" not in before
        assert "resident%publish" in after


def test_select_type_hands_stable_target_to_entry(prepared):
    assert "resident%" not in read_routine_text(prepared, "pass")
    before, after = read_routine_text(prepared, "fill_and_read").split(
        "call fill(a,64)"
    )
    assert "resident%" not in before
    assert "resident%publish" in after.split("total = a(1)")[0]


def test_stay_ends_before_polymorphic_copy(prepared):
    for routine, actual in (("stride", "a,32"), ("field", "poly%x,64")):
        before, _ = read_routine_text(prepared, routine).split(
            f"call pack_values({actual})"
        )
        assert "resident%end_epoch" in before


@pytest.mark.cuda
def test_polymorphic_reads_writes_and_copies(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path, resident_builder, (SOURCE,), {"poly": MAIN}, ROUTINES
    )
    output = check_queue_modes(binaries, "poly", tmp_path, launches=7)
    assert output.split() == ["3", "7", "22", "3", "3", "3", "4", "7"]


def write_guarded_copy():
    action = "call pack_values(poly%x,64)"
    return SOURCE.read_text().replace(
        action, f"if (command_argument_count() > 0) {action}"
    )


def test_leave_for_polymorphic_copy_stays_inside_branch(tmp_path):
    _, text = prepare_sources(
        tmp_path, {"work.f90": write_guarded_copy()}, ROUTINES
    ).select_source("work.f90")
    field = "".join(read_routine_text(text, "field").lower().split())
    assert field.count("command_argument_count()") == 1
    assert (
        field.index("if(command_argument_count()>0)then")
        < field.index("resident%end_epoch()")
        < field.index("callpack_values(poly%x,64)")
        < field.index("endif")
    )


@pytest.mark.cuda
def test_untaken_copy_preserves_later_launch(tmp_path, resident_builder):
    calls = dedent("""\
        call field(total)
        call fill(w,64)""")
    main = MAIN.read_text().replace("  call field(total)", indent(calls, "  "))
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": write_guarded_copy()},
        {"poly": main},
        ROUTINES,
    )
    for arguments, expected, launches in [((), "-6", 8), (("taken",), "7", 7)]:
        output = check_queue_modes(
            binaries, "poly", tmp_path, *arguments, launches=launches
        )
        assert output.split()[-1] == expected
