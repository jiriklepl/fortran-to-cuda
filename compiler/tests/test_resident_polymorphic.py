"""Host access to polymorphic arrays and copies handed to Entries."""

import pytest

from compiler.tests.resident_application_support import (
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
    project, _ = prepare_sources(
        tmp_path,
        {"work.f90": SOURCE, "main.f90": MAIN},
        ROUTINES,
        fortran=resident_builder.get_fortran(),
    )
    binaries = resident_builder(
        project,
        tmp_path / "built",
        programs={"poly": MAIN},
        name="poly",
    )
    output = check_queue_modes(binaries, "poly", tmp_path, launches=7)
    assert output.split() == ["3", "7", "22", "3", "3", "3", "4", "7"]
