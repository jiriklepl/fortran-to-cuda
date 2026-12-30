"""Host access to arrays that EQUIVALENCE gives several names."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
    write_if_action,
)
from compiler.tests.source_paths import RESIDENT

SOLVER = RESIDENT / "storage_association/solver.f90"
ROUTINES = ("solver::run", "solver::fill", "solver::double_values")


def test_nest_that_uses_equivalence_stays_on_host(tmp_path):
    prepared, _ = prepare_sources(tmp_path, [SOLVER], ROUTINES)

    assert prepared["selection"]["entries"] == 2
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["routine"] == "solver::run"
    assert "Equivalence_Stmt" in rejected["reason"]
    check_prepared_fortran(tmp_path, prepared)


def test_nest_whose_helper_uses_equivalence_stays_on_host(tmp_path):
    source = dedent("""\
        module m
          implicit none
        contains
          pure real(8) function next(x) result(y)
            real(8), intent(in) :: x
            real(8) :: a, b
            equivalence (a, b)
            a = x
            b = b + 1
            y = a
          end function
          subroutine step(v)
            real(8), intent(inout) :: v(:)
            integer :: i
            do i = 1, size(v)
              v(i) = next(v(i))
            end do
          end subroutine
        end module
        """)
    prepared, _ = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    assert prepared["selection"]["entries"] == 0


def test_statement_that_uses_equivalence_publishes(tmp_path):
    prepared, _ = prepare_sources(tmp_path, [SOLVER], ROUTINES)

    accesses = {item["text"]: item["access"] for item in prepared["audit"]}
    assert accesses["CALL fill(shared, 64)"] == "publish"
    assert accesses["fifth = 10"] == "publish"


def test_other_attribute_leaves_equivalence_known(tmp_path):
    source = SOLVER.read_text().replace(
        "    integer :: i\n    shared = -5\n",
        "    asynchronous :: shared, same\n    integer :: i\n    shared = -5\n",
    )
    assert "asynchronous" in source
    prepared, _ = prepare_sources(tmp_path, {"work.f90": source}, ROUTINES)

    accesses = {item["text"]: item["access"] for item in prepared["audit"]}
    assert accesses["CALL fill(shared, 64)"] == "publish"
    assert accesses["fifth = 10"] == "publish"


@pytest.mark.parametrize("action", ["same(1) = 7", "call fill(same, 64)"])
@pytest.mark.parametrize("block", [False, True])
def test_array_free_condition_guards_shared_action(tmp_path, action, block):
    source = SOLVER.read_text().replace(
        "    fifth = 10\n",
        f"    if (i > 3) {write_if_action(action, block=block)}\n",
    )
    prepared, text = prepare_sources(
        tmp_path, {"work.f90": source}, ROUTINES
    ).select_source("work.f90")

    run = "".join(read_routine_text(text, "run").lower().split())
    assert not any(item["access"] == "leave" for item in prepared["audit"])
    condition = run.index("if(i>3)then")
    assert (
        condition
        < run.index("resident%publish()", condition)
        < run.index(action.replace(" ", ""), condition)
        < run.index("endif", run.index(action.replace(" ", ""), condition))
    )


@pytest.mark.cuda
def test_entries_and_host_share_equivalence_storage(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        [SOLVER],
        {"example": RESIDENT / "run_solver.f90"},
        ROUTINES,
    )
    output = check_queue_modes(binaries, "example", tmp_path, launches=2)
    # The loop reads `same(1)` after it has changed `shared(1)`.
    assert output.split() == ["7", "7", "20", "132", "133", "134"]
