"""Writes through one name of storage that a Nest uses through another."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    read_routine_text,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "storage_association" / "entry.f90"
ROUTINES = ("solver::run", "solver::fill")


def test_overlapping_writes_stay_on_host(tmp_path):
    prepared, text = prepare_sources(
        tmp_path, [SOURCE], ROUTINES
    ).select_source(SOURCE.name)
    selection = prepared["selection"]
    assert [item["reason"] for item in selection["rejected"]] == [
        "write to storage::a may overlap storage::same",
        "write to storage::a may overlap storage::same",
        "write to storage::a may overlap storage::third",
        "write to storage::a may overlap storage::partial",
        "write to storage::first may overlap views::offset",
    ]
    assert selection["entries"] == 3
    routine = read_routine_text(text, "run")
    *writes, read_only = routine.split("call fill(a)")[1:]
    assert len(writes) == 4
    for nest in [*writes, routine.split("call fill(first)")[1]]:
        assert "resident%publish()" in nest.split("do i = 1,")[0]
    assert "resident%bind_real64(same," in read_only


@pytest.mark.cuda
def test_overlapping_writes_keep_source_order(tmp_path, resident_builder):
    program = dedent("""\
        program main
          use solver
          !$fort enter
          call run()
          !$fort leave
          !$fort close
        end program
        """)
    _, binaries = build_programs(
        tmp_path, resident_builder, [SOURCE], {"example": program}, ROUTINES
    )
    native = run_program(binaries["example-native"])
    assert native.output.split() == ["5", "76", "76", "6", "6", "2", "6", "6"]
    for queue in ("0", "1"):
        device = run_program(
            binaries["example"],
            FORT_RUNTIME_TRACE="1",
            FORT_SCOPE_GRAPH_QUEUE=queue,
        )
        # Six fills, one write to an independent COMMON member and one
        # read through both EQUIVALENCE names.
        assert count_launches(device.trace) == 8, "\n".join(device.trace)
        assert device.output == native.output


def test_common_members_and_fields_only_conflict_with_other_views(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path, [SOURCE.parent / "common_members.f90"], ("solver::run",)
    )
    selection = prepared["selection"]
    assert [item["reason"] for item in selection["rejected"]] == [
        "write to storage::second may overlap storage::joined"
    ]
    assert selection["nests"] == 2
