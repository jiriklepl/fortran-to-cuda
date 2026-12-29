"""Host access through EQUIVALENCE and COMMON storage."""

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

SOURCES = RESIDENT / "storage_association"
PROGRAM = dedent("""\
    program main
      use solver
      !$fort enter
      call run()
      !$fort leave
      !$fort close
    end program
    """)


@pytest.mark.parametrize(
    ("source", "entries", "expected", "launches"),
    [
        (
            "equivalence.f90",
            ("solver::fill", "solver::double_values"),
            ["-99", "10", "22", "131", "7", "7", "7"],
            7,
        ),
        (
            "objects.f90",
            ("solver::raise_x", "solver::twice"),
            ["-1", "18", "30", "60"],
            5,
        ),
    ],
)
@pytest.mark.cuda
def test_host_access_through_storage_association(
    tmp_path, resident_builder, source, entries, expected, launches
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        [SOURCES / source],
        {"example": PROGRAM},
        ("solver::run", *entries),
    )
    native = run_program(binaries["example-native"])
    assert native.output.split() == expected
    for queue in ("0", "1"):
        device = run_program(
            binaries["example"],
            FORT_RUNTIME_TRACE="1",
            FORT_SCOPE_GRAPH_QUEUE=queue,
        )
        assert count_launches(device.trace) == launches, "\n".join(device.trace)
        assert device.output == native.output


def test_host_access_follows_namelist_but_skips_unrelated_local(tmp_path):
    prepared, text = prepare_sources(
        tmp_path,
        [SOURCES / "equivalence.f90"],
        ("solver::run", "solver::fill", "solver::double_values"),
    ).select_source("equivalence.f90")
    assert prepared["selection"]["entries"] == 2
    routine = read_routine_text(text, "run")
    assert any(
        item["text"] == "CALL read_partition(total)"
        and item["access"] == "publish"
        for item in prepared["audit"]
    )
    assert any(
        item["text"] == "CALL fill(shared, 64)" and item["access"] == "publish"
        for item in prepared["audit"]
    )
    local = routine.split("real(8) :: same(1)", 1)[1].split("end block", 1)[0]
    assert "resident%" not in local
    before_write = routine.rsplit("call fill(shared, 64)", 1)[1].split(
        "write (buffer", 1
    )[0]
    assert "resident%publish()" in before_write


def test_prepared_equivalence_objects_compile_without_target(tmp_path):
    prepared, text = prepare_sources(
        tmp_path,
        [SOURCES / "objects.f90"],
        ("solver::run", "solver::raise_x", "solver::twice"),
    ).select_source("objects.f90")
    assert prepared["selection"]["entries"] == 2
    routine = read_routine_text(text, "run")
    assert "c_loc(local" not in routine.lower()
    assert "c_loc(one_cell" not in routine.lower()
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


@pytest.mark.parametrize("array", ["same", "shared"])
def test_array_free_condition_guards_shared_write(tmp_path, array):
    source = (
        (SOURCES / "equivalence.f90").read_text().split("  subroutine run()")[0]
    )
    source += dedent(f"""\
        subroutine run(i)
          integer :: i
          call fill(shared, 64)
          if (i > 3) {array}(1) = 7
        end subroutine
        end module
        """)
    _, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("solver::run", "solver::fill")
    ).select_source("work.f90")
    run = "".join(read_routine_text(text, "run").lower().split()).split(
        "callfill(shared,64)"
    )[1]
    assert (
        run.index("if(i>3)then")
        < run.index("resident%publish()")
        < run.index(f"{array}(1)=7")
        < run.index("endif")
    )
