"""Branches to host statements must run their Host access."""

import re

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_fortran_forms import check_prepared_fortran

WORK = RESIDENT / "host_labels/work.f90"
MAIN = RESIDENT / "host_labels/main.f90"
ROUTINES = ("work::fill", "work::twice", "work::read_one")


def test_branch_to_host_statement_reaches_access(tmp_path):
    prepared, texts = prepare_sources(tmp_path, (WORK, MAIN), ROUTINES)
    check_prepared_fortran(tmp_path, prepared)
    for label, statement, access in (
        (10, "total = w(1)", "observe"),
        (20, "w(1) = w(1) + 1", "host_takes"),
        (30, "if (w(1) == 3)", "observe"),
        (40, "select case (w(1))", "observe"),
        (50, "where (w == 3)", "host_takes"),
        (60, "total = w(1)", "observe"),
        (80, "do i = 1, n", "observe"),
    ):
        text = texts["work.f90" if label == 80 else "main.f90"]
        assert re.findall(rf"^\s*({label}\b.*)", text, re.M) == [
            f"{label} continue"
        ]
        body = text.split(f"{label} continue")[1]
        assert body.index(f"resident%{access}(") < body.index(statement)


@pytest.mark.cuda
def test_forward_and_backward_branches_run_host_access(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path, resident_builder, (WORK,), {"main": MAIN}, ROUTINES
    )
    taken = check_queue_modes(binaries, "main", tmp_path, "jump", launches=11)
    assert taken.split() == ["3", "6", "18", "3", "3", "14", "3", "3"]
    through = check_queue_modes(binaries, "main", tmp_path, launches=18)
    assert through.split() == ["6", "12", "30", "6", "6", "12", "6", "6"]
