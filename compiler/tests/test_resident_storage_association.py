"""Host access through EQUIVALENCE and COMMON storage."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCES = RESIDENT / "storage_association"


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
        {"example": RESIDENT / "run_solver.f90"},
        ("solver::run", *entries),
    )
    output = check_queue_modes(binaries, "example", tmp_path, launches=launches)
    assert output.split() == expected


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
    check_prepared_fortran(tmp_path, prepared, preprocess=True)


def write_guarded_action(action):
    source = (
        (SOURCES / "equivalence.f90").read_text().split("  subroutine run()")[0]
    )
    return source + dedent(f"""\
        subroutine run(i)
          integer :: i
          real(8), save :: v(64)
          call fill(shared, 64)
          if (i > 3) {action}
          call fill(v, 64)
          print *, int(shared(1)), int(v(1))
        end subroutine
        end module
        """)


@pytest.mark.parametrize("array", ["same", "shared"])
@pytest.mark.parametrize("action", ["{}(1) = 7", "call fill({}, 64)"])
@pytest.mark.parametrize("block", [False, True])
def test_array_free_condition_guards_shared_action(
    tmp_path, array, action, block
):
    statement = action.format(array)
    source = write_guarded_action(
        f"then\n  {statement}\nend if" if block else statement
    )
    report, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("solver::run", "solver::fill")
    ).select_source("work.f90")
    run = "".join(read_routine_text(text, "run").lower().split()).split(
        "callfill(shared,64)", 1
    )[1]
    assert not any(item["access"] == "leave" for item in report["audit"])
    assert "resident%end_epoch" not in run
    assert (
        run.index("if(i>3)then")
        < run.index("resident%publish()")
        < run.index(statement.replace(" ", ""))
        < run.index("endif")
    )


@pytest.mark.cuda
def test_conditional_entry_keeps_stay_active(tmp_path, resident_builder):
    source = write_guarded_action("call fill(shared, 64)")
    main = (
        (RESIDENT / "run_solver.f90")
        .read_text()
        .replace("call run()", "call run(4 * command_argument_count())")
    )
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": source},
        {"example": main},
        ("solver::run", "solver::fill"),
    )
    for arguments, launches in [((), 2), (("taken",), 3)]:
        output = check_queue_modes(
            binaries, "example", tmp_path, *arguments, launches=launches
        )
        assert output.split() == ["3", "3"]
