"""A jump to a Nest must reach its Entry decision."""

import re

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_fortran_forms import check_prepared_fortran

WORK = RESIDENT / "entry_labels/work.f90"
MAIN = RESIDENT / "entry_labels/main.f90"
ROUTINES = ("work::*",)


def test_branch_to_nest_precedes_dispatch_and_host_access(tmp_path):
    prepared, texts = prepare_sources(tmp_path, (WORK, MAIN), ROUTINES)
    check_prepared_fortran(tmp_path, prepared)
    for name, label in (("plain", 10), ("control", 10), ("adjacent", 20)):
        body = read_routine_text(texts["work.f90"], name)
        target = f"{label} continue"
        assert re.findall(rf"^\s*({label}\b.*)", body, re.M) == [target]
        before, dispatch = body.split(target)
        assert before.count("fort_device_run(") == int(name == "adjacent")
        assert (
            dispatch.index("resident%active")
            < dispatch.index("fort_device_run(")
            < dispatch.index("resident%host_takes(")
            < dispatch.index("do i = 1, n")
        )


@pytest.mark.cuda
def test_forward_backward_and_untaken_branches_launch_reached_nests(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path, resident_builder, (WORK,), {"main": MAIN}, ROUTINES
    )
    for mode, launches, expected in (
        ("plain", 3, 12),
        ("control", 3, 12),
        ("jump", 3, 12),
        ("again", 4, 15),
        ("through", 4, 21),
    ):
        output = check_queue_modes(
            binaries, "main", tmp_path, mode, launches=launches
        )
        assert output.split() == [str(expected)] * 64, mode


def test_continued_labels_leave_no_orphan_ampersands(tmp_path):
    source = WORK.read_text().replace("10 do", "10&\n    & do")
    source = source.replace(
        "a(1) = 2", "7 & ! host write\n    ! before loop\n    & a(1) = 2", 1
    )
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": source, "main.f90": MAIN}, ROUTINES
    )
    check_prepared_fortran(tmp_path, prepared)
    body = read_routine_text(texts["work.f90"], "plain")
    assert "7 continue" in body
    assert "10 continue" in body
    assert "! host write" in body
    assert "! before loop" in body
    assert not re.search(r"^\s*&", body, re.M)
