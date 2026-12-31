"""
A condition is useful only where it leaves every mapped loop two iterations in
one row, while the counters of the loops around it stay fixed.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    fit_lines,
    prepare_sources,
    read_compiler_reports,
)
from compiler.tests.resident_index_support import read_entries
from compiler.tests.source_paths import RESIDENT

MAIN = RESIDENT / "row_iterations/main.f90"

PROMISE = "!$omp parallel do private(i,j,k)"

# The points of one colour in a row, one where n is 2.
COLOUR = "1+mod(j+k,2), n, 2"


class Nest(NamedTuple):
    """The body of a loop over `i` inside `j` and `k`, and how it runs."""

    body: str

    # The counters of the **Mapped loops**.
    mapped: str

    is_conditional: bool = False
    row: str = COLOUR
    directive: str = ""


def write_mean(read):
    """Write a point that takes the mean of the one before it and `read`."""
    return f"x(i,j,k) = 0.5d0*(x(i-1,j,k) + {read})"


NESTS = {
    "other_colour": Nest(write_mean("x(i+1,j,k)"), "[i,j,k]"),
    "same_colour": Nest(write_mean("x(i+2,j,k)"), "[j,k]"),
    "wrap": Nest(write_mean("x(merge(n,i-1,i==1),j,k)"), "[j,k]"),
    "promise": Nest(
        write_mean("x(i,j,merge(n,k-1,k==1))"), "[i,j,k]", directive=PROMISE
    ),
    "shift": Nest(
        "x(i,j,k) = x(i+m,j,k)", "[i,j,k]", is_conditional=True, row="1, n"
    ),
    "halo": Nest(
        "x(i-2,j,k) = x(n+i-2,j,k)", "[i,j,k]", is_conditional=True, row="1, 2"
    ),
}

# Other ways to read the last point of a row at its first.
WRAPS = {
    "remainder": Nest(write_mean("x(mod(i-2+n,n)+1,j,k)"), "[j,k]"),
    "positive_remainder": Nest(write_mean("x(modulo(i-2,n)+1,j,k)"), "[j,k]"),
    "index_array": Nest(write_mean("x(im(i),j,k)"), "[j,k]"),
    "scalar": Nest(
        dedent(f"""\
            w = i - 1
            if (i == 1) w = n
            {write_mean("x(w,j,k)")}"""),
        "[j,k]",
    ),
    "branch": Nest(
        dedent(f"""\
            if (i > 1 .or. bt(1) > 9) then
              {write_mean("x(i+1,j,k)")}
            else
              x(i,j,k) = 0.5d0*(x(n,j,k) + x(i+1,j,k))
            end if"""),
        "[j,k]",
    ),
}


def write_module(nests):
    """Write a module with a routine for each nest."""
    routines = "\n".join(
        dedent(f"""\
            subroutine {name}(x, n, m, im, bt)
              integer, intent(in) :: n, m, im(:), bt(:)
              real(8), intent(inout), contiguous :: x(-8:,0:,0:)
              integer :: i, j, k, w
              {nest.directive}
              do k = 1, n
                do j = 1, n
                  do i = {nest.row}
                    {fit_lines(nest.body, 20)}
                  end do
                end do
              end do
            end subroutine
            """)
        for name, nest in nests.items()
    )
    return f"module nests\nimplicit none\ncontains\n{routines}end module\n"


def check_plans(directory, project, nests):
    """
    Check the **Mapped loops** of each nest's one **Entry**, and whether it
    tests a condition.
    """
    routines = [
        entry["entry_nests"]["routine"].removeprefix("nests::")
        for entry in read_entries(directory)
    ]
    assert sorted(routines) == sorted(nests)
    for routine, report in zip(
        routines, read_compiler_reports(project), strict=True
    ):
        nest = nests[routine]
        assert f"fastest-first {nest.mapped}," in report["execution_plan"]
        conditions = report["scoped"]["conditions"]
        assert bool(conditions) == nest.is_conditional, (routine, conditions)


@pytest.mark.parametrize(
    ("name", "nest"), (NESTS | WRAPS).items(), ids=(NESTS | WRAPS)
)
def test_condition_counts_iterations_within_one_row(tmp_path, name, nest):
    nests = {name: nest}
    project, _ = prepare_sources(
        tmp_path, {"nests.f90": write_module(nests)}, ("nests::*",)
    )
    check_plans(tmp_path, project, nests)


@pytest.mark.cuda
def test_nests_match_native_at_every_size(tmp_path, resident_builder):
    project, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"nests.f90": write_module(NESTS)},
        {"main": MAIN},
        ("nests::*",),
    )
    check_plans(tmp_path, project, NESTS)

    def check(name, *sizes, launches, shift=0):
        check_queue_modes(
            binaries, "main", tmp_path, name, shift, *sizes, launches=launches
        )

    for name in ("other_colour", "same_colour", "wrap"):
        check(name, 8, launches=1)
        check(name, 1, 2, 3, launches=3)

    # At odd n, points of one colour read each other across the wrap in k, which
    # breaks the promise.
    check("promise", 8, launches=1)
    check("promise", 2, launches=1)

    # Rows that the shift moves onto themselves or past their ends launch.
    for shift, launches in ((0, 1), (8, 1), (-8, 1), (3, 0)):
        check("shift", 8, launches=launches, shift=shift)

    # The two ghost points of a row of one point take each other's values.
    check("halo", 8, 2, launches=2)
    check("halo", 1, launches=0)
