"""Host access to arrays declared across statements."""

import subprocess
from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    list_prepared_fortran,
    prepare_sources,
    read_routine_text,
    require_fortran,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "separate_declarations/solver.f90"
ROUTINES = (
    "solver::run",
    "solver::update",
    "solver::update_implicit",
    "operations::fill",
    "operations::double_values",
)
PROGRAM = dedent("""\
    program main
      use solver
      !$fort enter
      call run()
      !$fort leave
      !$fort close
    end program
    """)


@pytest.mark.cuda
def test_host_reads_and_writes_separately_declared_arrays(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path, resident_builder, [SOURCE], {"example": PROGRAM}, ROUTINES
    )
    native = run_program(binaries["example-native"])
    assert list(map(int, native.output.split())) == [
        3,
        14,
        3,
        22,
        3,
        26,
        18,
        19,
    ]
    for queue in ("0", "1"):
        device = run_program(
            binaries["example"],
            FORT_RUNTIME_TRACE="1",
            FORT_SCOPE_GRAPH_QUEUE=queue,
        )
        assert count_launches(device.trace) == 12, "\n".join(device.trace)
        assert device.output == native.output


def test_mixed_declarations_bind_only_arrays(tmp_path):
    prepared, text = prepare_sources(
        tmp_path, [SOURCE], ROUTINES
    ).select_source(SOURCE.name)
    assert prepared["selection"]["entries"] == 2
    for name, array in (
        ("update", "z"),
        ("run", "z"),
        ("update_implicit", "x"),
    ):
        routine = read_routine_text(text, name)
        read = f"total = {array}(1)"
        assert any(
            item["routine"] == f"solver::{name}"
            and item["text"] == read
            and item["arrays"] == [array]
            for item in prepared["audit"]
        )
        before_read = routine.split(f"call fill({array}, 64)", 1)[1].split(
            read, 1
        )[0]
        assert f"resident%held({array})" in before_read
    assert "REAL(KIND = 8) :: scalar" in text
    assert "REAL(KIND = 8) :: p" in text
    run = read_routine_text(text, "run")
    shadow = run.split("real(8) :: z", 1)[1].split("end block", 1)[0]
    assert "resident%" not in shadow
    for name in ("attr", "direct", "backing", "scratch", "p"):
        assert f"resident%held({name})" in run
    assert "allocated(scratch)" in run
    assert "associated(p)" in run
    subprocess.run(
        [
            require_fortran(),
            "-cpp",
            "-ffree-line-length-none",
            "-fsyntax-only",
            *list_prepared_fortran(prepared),
        ],
        cwd=tmp_path,
        check=True,
    )
