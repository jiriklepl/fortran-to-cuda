"""
OpenMP threads that may call a selected routine, whose arrays and Entries
serve one thread.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.storage import keep_automatic_arrays
from compiler.tests.resident_application_support import (
    check_prepared_fortran,
    prepare_sources,
    run_before_and_after,
)
from compiler.tests.source_paths import RESIDENT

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


# `column` triples its argument with an automatic array.
COLUMNS = (RESIDENT / "threads/columns.f90").read_text()

COLUMN = ("columns::column",)


def write_sweep(
    statements: str, *, declared: str = "", contains: str = ""
) -> str:
    """Write a module whose routine `sweep` runs the statements."""
    return dedent("""\
        module sweeps
        use columns
        implicit none
        contains
        subroutine sweep(q, m, n)
        integer, intent(in) :: m, n
        real(8), contiguous, intent(inout) :: q(:,:)
        integer :: j
        {declared}
        {statements}
        {contains}
        end subroutine
        end module
        """).format(declared=declared, statements=statements, contains=contains)


CALLS = "do j = 1, m\n  call column(q(:,j), n)\nend do"

# Each gives every column of `q` to `column` once.
CONSTRUCTS = {
    "serial": CALLS,
    "parallel do": f"!$omp parallel do\n{CALLS}",
    "through": f"!$omp parallel do\n{CALLS.replace('column', 'through', 1)}",
    "task": dedent("""\
        !$omp parallel
        !$omp single
        do j = 1, m
          !$omp task firstprivate(j)
          call column(q(:,j), n)
          !$omp end task
        end do
        !$omp end single
        !$omp end parallel"""),
    "sections": dedent("""\
        !$omp parallel sections private(j)
        !$omp section
        do j = 1, m/2
          call column(q(:,j), n)
        end do
        !$omp section
        do j = m/2 + 1, m
          call column(q(:,j), n)
        end do
        !$omp end parallel sections"""),
}


@pytest.mark.parametrize("construct", CONSTRUCTS)
def test_threads_get_arrays_of_their_own(tmp_path, monkeypatch, construct):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    source = COLUMNS + write_sweep(CONSTRUCTS[construct])
    text, records = keep_automatic_arrays(source, COLUMN)
    assert len(records) == (construct == "serial")
    assert (text == source) == (construct != "serial")

    # The threads of the original program give the right values, too.
    before, after = run_before_and_after(
        tmp_path, source, RESIDENT / "threads/main.f90", text, ["-fopenmp"]
    )
    assert before == after == ["0"]


ONE = "call column(q(:,1), n)"

THREADED_STATEMENTS = [
    "!$omp paralleldo\n" + CALLS,
    "!$OMP PARALLEL &\n!$OMP DO PRIVATE(j)\n"
    + CALLS
    + "\n!$omp end parallel do",
    "!$omp parallel do simd\n" + CALLS,
    "!$omp parallel loop\n" + CALLS,
    "!$omp teams distribute parallel do\n" + CALLS,
    "!$omp taskloop\n" + CALLS,
    "!$omp parallel do\ndo 10 j = 1, m\ncall column(q(:,j), n)\n10 continue",
    "!$omp parallel do\n! A comment.\n\n" + CALLS,
    f"!$omp parallel\n{ONE}\n!$omp endparallel",
    f"!$omp parallel master\n{ONE}\n!$omp end parallel master",
    f"!$omp parallel\nn2 = 1\n!$omp parallel\nn2 = 2\n!$omp end parallel\n{ONE}\n!$omp end parallel",
    f"!$omp task\n{ONE}\n!$omp end task",
    # The statement after a construct may take its end directive.
    f"!$omp task\nn2 = 1\n!$omp end task\n!$omp task\n{ONE}\n!$omp end task\nwhere (q(:,1) > 0) q(:,1) = 0",
    f"if (m > 1) then\n!$omp parallel do\n{CALLS}\nend if",
    f"block\n!$omp parallel do\n{CALLS}\nend block",
    f"select case (m)\ncase (1)\n!$omp parallel do\n{CALLS}\nend select",
    f"!$omp parallel do\n{CALLS.replace('call', '!$ call')}",
    f"!$omp parallel\nif (n > 0) {ONE}\n!$omp end parallel",
    # What stands in a construct without an end is not known.
    f"{ONE}\n!$omp parallel\nn2 = 1",
]

SERIAL_STATEMENTS = [
    "!$omp simd\n" + CALLS,
    f"!$omp parallel\nn2 = 1\n!$omp end parallel\n{ONE}",
    f"{ONE}\n!$omp parallel do\ndo j = 1, m\nq(1,j) = 0\nend do\n{ONE}",
    f"!$omp parallel do\ndo j = 1, m\nq(1,j) = 0\nend do\n!$omp end parallel do\nselect case (m)\ncase (1)\n{ONE}\nend select",
    f"!$omp task\nn2 = 1\n!$omp end task\n!$omp taskwait\n{ONE}",
    f"! !$omp parallel\n{ONE}\n! !$omp end parallel",
]


@pytest.mark.parametrize(
    ("statements", "kept"),
    [
        *((statements, False) for statements in THREADED_STATEMENTS),
        *((statements, True) for statements in SERIAL_STATEMENTS),
    ],
)
def test_construct_covers_statements_that_threads_run(statements, kept):
    source = COLUMNS + write_sweep(statements, declared="integer :: n2")
    _, records = keep_automatic_arrays(source, COLUMN)
    assert [record["array"] for record in records] == ["f"] * kept


# Routines that can be called in several ways, each with an automatic array.
FORMS = (RESIDENT / "threads/forms.f90").read_text()

FORM_ROUTINES = {
    "column",
    "plane",
    "count_large",
    "triple_field",
    "triple_wide",
    "scale_field",
}


class CallForm(NamedTuple):
    """A call that threads make, and the routines that it may run."""

    statement: str
    reached: set[str]
    declared: str = ""
    contains: str = ""
    clause: str = ""


FIELD = "type(field) :: fields(8)"

CALL_FORMS = {
    "direct": CallForm("call column(q(:,j), n)", {"column"}),
    "function": CallForm(
        "if (count_large(q(:,j), n) > 1) q(1,j) = 0", {"count_large"}
    ),
    "generic": CallForm("call scale(q(:,j), n)", {"column"}),
    "bound": CallForm("call fields(j)%triple()", {"triple_field"}, FIELD),
    "bound to any type": CallForm(
        "call one%triple()",
        {"triple_field", "triple_wide"},
        "class(field), allocatable :: one",
    ),
    "bound without object": CallForm(
        "call fields(j)%apply(q(:,j), n)", {"column"}, FIELD
    ),
    "operator": CallForm("q(1,j) = .scaled. fields(j)", {"scale_field"}, FIELD),
    "internal": CallForm(
        "call inner(j)",
        {"column"},
        contains=dedent("""\
            contains
            subroutine inner(k)
            integer, intent(in) :: k
            call column(q(:,k), n)
            end subroutine"""),
    ),
    # The routine called runs what it is handed.
    "handed on": CallForm("call run(column, q(:,j), n)", {"column"}),
    "in clause": CallForm(
        "q(1,j) = 0",
        {"count_large"},
        clause="num_threads(count_large(q(:,1), n))",
    ),
    # Threads make no call of a routine of the module.
    "intrinsic": CallForm("call random_number(q(:,j))", set()),
    "OpenMP library": CallForm(
        "q(1,j) = omp_get_thread_num()",
        set(),
        "integer, external :: omp_get_thread_num",
    ),
}


@pytest.mark.parametrize("name", CALL_FORMS)
def test_call_of_any_form_keeps_routine_from_sharing_arrays(name):
    form = CALL_FORMS[name]
    source = FORMS + write_sweep(
        f"!$omp parallel do {form.clause}\ndo j = 1, m\n{form.statement}\nend do",
        declared=form.declared,
        contains=form.contains,
    )
    _, records = keep_automatic_arrays(source, ("columns::*",))
    kept = {record["routine"].removeprefix("columns::") for record in records}
    assert kept == FORM_ROUTINES - form.reached
