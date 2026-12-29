"""
OpenMP threads that may call a selected routine, whose arrays and Entries
serve one thread.
"""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    check_prepared_fortran,
    prepare_sources,
)

FIELDS = dedent("""\
    module fields
    implicit none
    contains
    subroutine fill(q, m, n)
    integer, intent(in) :: m, n
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: i, j
    do j = 1, m
      do i = 1, n
        q(i,j) = i + 1000*j
      end do
    end do
    end subroutine
    subroutine double(q)
    real(8), contiguous, intent(inout) :: q(:)
    if (size(q) > 0) print '(a)', 'doubling'
    q = 2*q
    end subroutine
    end module
    """)


def write_epoch(statements: str) -> str:
    """Write a main program that runs the statements in an epoch."""
    return dedent("""\
        program main
        use fields
        implicit none
        real(8) :: q(4,8)
        integer :: j
        !$fort enter
        {statements}
        !$fort leave
        print *, q
        !$fort close
        end program
        """).format(statements=dedent(statements).rstrip())


LOOP = "do j = 1, 8\n  call double(q(:,j))\nend do"

FILL = "call fill(q, 8, 4)"


@pytest.mark.parametrize(
    "construct",
    [
        f"!$omp parallel sections private(j)\n!$omp section\n{LOOP}\n!$omp end parallel sections",
        "!$omp parallel workshare\nq = 2*q\n!$omp end parallel workshare",
        f"!$omp parallel master\n{LOOP}\n!$omp end parallel master",
        f"!$omp parallel loop\n{LOOP}",
        f"!$omp parallel do simd\n{LOOP}\n!$omp end parallel do simd",
        "!$omp parallel do\ndo 10 j = 1, 8\n  call double(q(:,j))\n10 continue",
        f"!$omp parallel\n!$omp parallel\n{LOOP}\n!$omp end parallel\n!$omp end parallel",
    ],
)
def test_construct_of_main_program_gets_one_host_access(tmp_path, construct):
    check_access_before_construct(tmp_path, construct, [FILL, construct])


@pytest.mark.parametrize("construct", [f"!$omp paralleldo\n{LOOP}"])
@pytest.mark.parametrize("first", [False, True])
def test_directive_needs_no_blanks(tmp_path, construct, first):
    statements = [construct, FILL] if first else [FILL, construct]
    check_access_before_construct(tmp_path, construct, statements)


def check_access_before_construct(tmp_path, construct, statements):
    """The host takes the array before the threads start."""
    prepared, text = prepare_sources(
        tmp_path,
        {
            "fields.f90": FIELDS,
            "main.f90": write_epoch("\n".join(statements)),
        },
        ("fields::fill",),
    ).select_source("main.f90")
    assert prepared["selection"]["entries"] == 1

    before, _, after = text.partition(construct)
    assert before.count("resident%held(q)") == 1
    assert after.count("resident%held(q)") == 0
    check_prepared_fortran(tmp_path, prepared)
