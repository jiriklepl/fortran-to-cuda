"""
OpenMP threads that may call a selected routine, whose arrays and Entries
serve one thread.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.project import Assumption
from compiler.resident.storage import keep_automatic_arrays
from compiler.tests.resident_application_support import (
    check_prepared_fortran,
    prepare_sources,
    read_routine_text,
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


# `column` with the `!$omp do` of a construct in its caller.
SHARED = (RESIDENT / "threads/shared.f90").read_text()

# `column` without an array of its own, and without a directive.
PLAIN = SHARED.replace("!$omp", "!")

# One team for each column.
TEAMS = "do j = 1, m\n  !$omp parallel\n  call column(q(:,j), n)\n  !$omp end parallel\nend do"

MAIN = RESIDENT / "threads/main.f90"

# How the reason of a nest starts that threads keep on the host.
REFUSAL = "threads of an OpenMP construct in "


def prepare_sweeps(
    directory, construct, routines=COLUMN, *, columns=COLUMNS, **selection
):
    """Prepare `columns`, `sweeps` with a construct, and the main program."""
    return prepare_sources(
        directory,
        {
            "columns.f90": columns,
            "sweeps.f90": write_sweep(construct),
            "main.f90": MAIN.read_text(),
        },
        routines,
        **selection,
    )


@pytest.mark.parametrize(
    ("columns", "construct"),
    [
        *((COLUMNS, name) for name in CONSTRUCTS if name != "serial"),
        (PLAIN, "parallel do"),
        (SHARED, "teams"),
    ],
)
def test_routine_that_threads_call_stays_as_written(
    tmp_path, columns, construct
):
    statements = {**CONSTRUCTS, "teams": TEAMS}[construct]
    prepared, texts = prepare_sweeps(tmp_path, statements, columns=columns)
    assert prepared["selection"]["entries"] == 0
    assert prepared["automatic"] == []
    assert read_routine_text(
        texts["columns.f90"], "column"
    ) == read_routine_text(columns, "column")


def test_rejection_names_construct_that_keeps_nest_on_host(tmp_path):
    prepared, _ = prepare_sweeps(tmp_path, CONSTRUCTS["through"])
    rejected = prepared["selection"]["rejected"]

    # Each nest has a record, though they stand together.
    lines = COLUMNS.splitlines()
    assert [
        (
            item["routine"],
            Path(item["source"]).name,
            lines[item["first_line"] - 1],
            lines[item["last_line"] - 1],
        )
        for item in rejected
    ] == [("columns::column", "columns.f90", "do k = 1, n", "end do")] * 2
    assert rejected[0]["last_line"] < rejected[1]["first_line"]
    assert {item["reason"] for item in rejected} == {
        "threads of an OpenMP construct in sweeps::sweep may run this routine; "
        "selecting sweeps::sweep too avoids this refusal"
    }


def test_rejection_names_every_construct(tmp_path):
    main = MAIN.read_text().replace(
        "!$fort close",
        "!$fort close\n!$omp task\ncall column(q(:,1), n)\n!$omp end task",
    )
    prepared, _ = prepare_sources(
        tmp_path,
        {
            "columns.f90": COLUMNS,
            "sweeps.f90": write_sweep(CONSTRUCTS["parallel do"]),
            "main.f90": main,
        },
        COLUMN,
    )
    assert {item["reason"] for item in prepared["selection"]["rejected"]} == {
        "threads of an OpenMP construct in $program::main and sweeps::sweep may "
        "run this routine; selecting each of them too avoids this refusal"
    }


@pytest.mark.parametrize(
    ("columns", "construct", "routines"),
    [
        (COLUMNS, "serial", COLUMN),
        (COLUMNS, "parallel do", (*COLUMN, "sweeps::sweep")),
        (COLUMNS, "through", ("columns::*", "sweeps::sweep")),
        (SHARED, "teams", (*COLUMN, "sweeps::sweep")),
    ],
)
def test_routine_that_one_thread_calls_gets_entry(
    tmp_path, columns, construct, routines
):
    statements = {**CONSTRUCTS, "teams": TEAMS}[construct]
    prepared, texts = prepare_sweeps(
        tmp_path, statements, routines, columns=columns
    )
    assert prepared["selection"]["entries"] == 1
    assert REFUSAL not in str(prepared["selection"]["rejected"])
    assert "!$omp" not in "".join(texts.values())


WORK = RESIDENT / "threads/work.f90"


@pytest.mark.parametrize(
    "selection",
    [
        {"routines": ("work::driver",)},
        {"routines": ("work::driver", *COLUMN)},
        {"routines": (), "reach": ("work::driver",)},
    ],
)
def test_caller_sees_to_arrays_of_routine_that_threads_run(tmp_path, selection):
    prepared, texts = prepare_sources(
        tmp_path, {"columns.f90": COLUMNS, "work.f90": WORK}, **selection
    )
    assert prepared["selection"]["entries"] == 1
    assert prepared["followed"] == []
    assert read_routine_text(
        texts["columns.f90"], "column"
    ) == read_routine_text(COLUMNS, "column")

    # `driver` takes the array for the host before it calls the routine.
    before, after = read_routine_text(texts["work.f90"], "driver").split(
        "call column"
    )
    assert "resident%held(q)" in before
    assert "resident" not in after


# `driver` calls `column` in a nest, and so do the threads of `share`.
HELPED = dedent("""\
    module work
    implicit none
    contains
    subroutine column(q, n, j)
    integer, intent(in) :: n, j
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: k
    {directive}
    do k = 1, n
      q(k,j) = 3*q(k,j)
    end do
    end subroutine
    subroutine driver(q, m, n)
    integer, intent(in) :: m, n
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: j
    do j = 1, m
      call column(q, n, j)
    end do
    end subroutine
    subroutine share(q, m, n)
    integer, intent(in) :: m, n
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: j
    !$omp parallel do
    do j = 1, m
      call column(q, n, j)
    end do
    end subroutine
    end module
    """)


@pytest.mark.parametrize("directive", ["", "!$omp simd", "!$omp parallel do"])
def test_routine_on_host_can_be_helper(tmp_path, directive):
    source = HELPED.format(directive=directive)
    prepared, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::driver", "work::column")
    ).select_source("work.f90")
    assert read_routine_text(text, "column") == read_routine_text(
        source, "column"
    )

    # An Entry takes in no routine that starts threads of its own.
    helps = directive != "!$omp parallel do"
    assert prepared["selection"]["entries"] == helps
    reasons = {
        item["routine"]: item["reason"]
        for item in prepared["selection"]["rejected"]
    }
    assert "work::share" in reasons.pop("work::column")
    assert list(reasons.values()) == [
        "nested inline OpenMP directives require a synchronization proof"
    ] * (not helps)


# Threads of `apply_all` run the internal routines that `outer` hands it.
INTERNAL = dedent("""\
    module nested
    implicit none
    contains
    subroutine outer(q, m, n)
    integer, intent(in) :: m, n
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: i, j
    !$omp parallel do
    do j = 1, m
      do i = 1, n
        q(i,j) = q(i,j) + 1
      end do
    end do
    call apply_all(first, m)
    call apply_all(second, m)
    call last(m)
    contains
    subroutine first(j)
    integer, intent(in) :: j
    integer :: i
    !$omp simd
    do i = 1, n
      q(i,j) = 2*q(i,j)
    end do
    end subroutine
    subroutine second(j)
    integer, intent(in) :: j
    integer :: i
    !$omp simd
    do i = 1, n
      q(i,j) = 3*q(i,j)
    end do
    end subroutine
    subroutine last(m)
    integer, intent(in) :: m
    integer :: j
    !$omp parallel do
    do j = 1, m
      call third(j)
    end do
    end subroutine
    subroutine third(j)
    integer, intent(in) :: j
    integer :: i
    !$omp simd
    do i = 1, n
      q(i,j) = q(i,j) - 1
    end do
    end subroutine
    end subroutine
    subroutine apply_all(work, m)
    interface
    subroutine work(j)
    integer, intent(in) :: j
    end subroutine
    end interface
    integer, intent(in) :: m
    integer :: j
    !$omp parallel
    call run_all(work, m)
    !$omp end parallel
    end subroutine
    subroutine run_all(work, m)
    interface
    subroutine work(j)
    integer, intent(in) :: j
    end subroutine
    end interface
    integer, intent(in) :: m
    integer :: j
    !$omp do
    do j = 1, m
      call work(j)
    end do
    end subroutine
    end module
    """)


def test_internal_routine_that_threads_run_stays_as_written(tmp_path):
    prepared, text = prepare_sources(
        tmp_path,
        {"nested.f90": INTERNAL},
        ("nested::outer", "nested::outer::*"),
    ).select_source("nested.f90")
    refused = {
        item["routine"]
        for item in prepared["selection"]["rejected"]
        if REFUSAL in item["reason"]
    }
    assert refused == {"nested::outer::first", "nested::outer::second"}
    for name in ("first", "second"):
        assert read_routine_text(text, name) == read_routine_text(
            INTERNAL, name
        )
    for name in ("last", "third"):
        assert "!$omp" not in read_routine_text(text, name)
    assert (
        "!$omp" not in read_routine_text(text, "outer").partition("contains")[0]
    )


def test_assumption_leaves_routine_that_threads_run(tmp_path):
    columns = COLUMNS.replace("q(k) = q(k) + f(k)", "if (n > 3) q(k) = f(k)")
    prepared, texts = prepare_sweeps(
        tmp_path,
        CONSTRUCTS["parallel do"],
        (),
        columns=columns,
        assumptions=(Assumption(COLUMN, ("n > 3",)),),
    )
    assert len(prepared["selection"]["rejected"]) == 2
    assert read_routine_text(
        texts["columns.f90"], "column"
    ) == read_routine_text(columns, "column")


@pytest.mark.parametrize("directive", ["", "!$omp parallel do"])
def test_construct_of_edit_counts(tmp_path, directive):
    prepared, _ = prepare_sources(
        tmp_path,
        {"columns.f90": COLUMNS, "sweeps.f90": write_sweep(CALLS)},
        COLUMN,
        project_options={
            "edit": lambda texts: {
                path: text.replace("do j = 1, m", f"{directive}\ndo j = 1, m")
                for path, text in texts.items()
            }
        },
    )
    assert prepared["selection"]["entries"] == (not directive)


def test_rejection_names_construct_behind_selected_one(tmp_path):
    # Threads of `sweep` run `run`, which keeps its own construct for them.
    # One thread hands `through` to that construct.
    runs = dedent("""\
        module runs
        use columns
        implicit none
        contains
        subroutine run(work, q, n)
        procedure(column) :: work
        integer, intent(in) :: n
        real(8), contiguous, intent(inout) :: q(:)
        !$omp task
        call work(q, n)
        !$omp end task
        end subroutine
        end module
        """)
    sweep = write_sweep(
        CONSTRUCTS["parallel do"].replace("column(", "run(column, ")
        + "\ncall run(through, q(:,1), n)"
    ).replace("use columns", "use columns\nuse runs")
    columns = COLUMNS.replace(
        "call column(q, n)",
        "integer :: k\ndo k = 1, n\n  q(k) = 3*q(k)\nend do",
    )
    prepared, _ = prepare_sources(
        tmp_path,
        {"columns.f90": columns, "runs.f90": runs, "sweeps.f90": sweep},
        ("columns::*", "runs::run"),
    )
    reasons = {
        item["routine"]: item["reason"]
        for item in prepared["selection"]["rejected"]
    }
    assert reasons.keys() == {"columns::column", "columns::through"}
    assert set(reasons.values()) == {
        f"{REFUSAL}sweeps::sweep may run this routine; "
        "selecting sweeps::sweep too avoids this refusal"
    }


def test_missing_nests_name_construct_that_keeps_them(tmp_path):
    with pytest.raises(
        ValueError, match=r"columns::column: threads of .* in sweeps::sweep"
    ):
        prepare_sweeps(tmp_path, CONSTRUCTS["parallel do"], minimum_nests=2)
