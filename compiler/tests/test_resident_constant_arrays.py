"""
An array that every assignment gives one constant is read as that constant.
"""

import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.resident.constant_arrays import fold_constant_arrays
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_routine_text,
    require_fortran,
    run_before_and_after,
)
from compiler.tests.source_paths import RESIDENT

MASKS_SOURCE = RESIDENT / "constant_arrays/masks.f90"
MASKS = MASKS_SOURCE.read_text()
DRIVER = RESIDENT / "constant_arrays/check.f90"


def fold(text, routine="masks::smooth"):
    return fold_constant_arrays(text, [routine])


def test_reads_become_constant_and_what_made_array_goes():
    text, records = fold(MASKS)
    assert [
        (record["array"], record.get("constant")) for record in records
    ] == [("on", ".true."), ("use", "1")]

    # The array that takes two values stays, with all that makes it.
    for kept in (
        "INTEGER, ALLOCATABLE :: act(:, :)",
        "allocate(act(0:m, 1:n))",
        "act(0, j) = 0",
    ):
        assert kept in text
    for gone in ("use", "on(", "allocatable :: on"):
        assert gone not in text.lower()
    assert (
        "if (1 /= 0 .and. act(i - 1, j) /= 0 .and. .true.) u(i, j) = u(i, j) + t(i - 1, j)"
        in text
    )

    # The loop over j that also assigned the other array is gone with its inner
    # loop.
    assert (text.count("do j = 1, n"), text.count("do i = ")) == (3, 2)


@pytest.mark.parametrize(
    ("above", "below"),
    [
        ("!$omp parallel do", "!$omp end parallel do"),
        ("!$omp paralleldo", "!$omp endparalleldo"),
        ("!$omp parallel do", "!$omp endparalleldo"),
        ("!$omp target parallel do", ""),
        (
            "!$omp target teams distribute parallel do",
            "!$omp end target teams distribute parallel do",
        ),
        ("!$fort independent", ""),
        ("!$fort reduction(+: total) private(i)", ""),
        ("!$fort private(i)", ""),
        ("!$fort private(i)\n!$fort independent(1)", ""),
        ("!$OMP DO private(i)", "!$omp enddo nowait"),
        ("!$omp simd", "!$omp end simd"),
        ("!$omp parallel &\n!$omp& do", "!$omp end &\n!$omp& parallel do"),
    ],
)
def test_loop_directives_go_with_emptied_loop(above, below):
    source = FILLED_MASK.format(
        jump=above,
        above="! note",
        opening="do i = 1, 1",
        closing=f"end do\n{below}",
    )
    text, records = fold(source, "m::step")
    assert records == [{"routine": "m::step", "array": "use", "constant": "1"}]
    assert "do i = 1, 1" not in text
    assert "do i = 1, n" in text
    assert "!$" not in text


@pytest.mark.parametrize(
    ("clause", "calls"),
    [
        ("if(ask(n) < 0)", 1),
        ("if(.ask. n < 0)", 1),
        ("num_threads(ask(1))", 1),
        ("&\n!$omp& schedule(static, ask(1)) num_threads(1)", 1),
        ("if(.false.) schedule(static, 1)", 0),
    ],
)
def test_loop_directive_keeps_clause_calls(tmp_path, clause, calls):
    directive = f"!$omp parallel do {clause}"
    source = FILLED_MASK.format(
        jump="",
        above=directive,
        opening="do i = 1, n",
        closing="end do\n!$omp end parallel do",
    ).replace("  use = 1", "  use(i) = 1")
    text, records = fold(source, "m::step")
    assert (directive in text) == bool(calls)
    if calls:
        assert (
            records[0].get("reason") == "an OpenMP loop clause may have effects"
        )
    else:
        assert records[0].get("constant") == "1"
    assert (
        run_before_and_after(
            tmp_path, source, FILLED_MASK_MAIN, text, flags=["-fopenmp"]
        )
        == [[str(calls), "6", "4"]] * 2
    )


@pytest.mark.parametrize(
    ("above", "below"),
    [
        ("!$omp unknown", ""),
        ("!$omp parallel do", "!$omp end unknown"),
        ("!$omp parallel &\n!$unknown\n!$omp& do", ""),
        ("!$omp parallel do", "!$omp end &\n!$unknown\n!$omp& parallel do"),
    ],
)
def test_uncertain_directive_binding_keeps_loop(above, below):
    source = FILLED_MASK.format(
        jump="", above=above, opening="do i = 1, 1", closing=f"end do\n{below}"
    )
    text, records = fold(source, "m::step")
    assert text == source
    assert records[0].get("reason") == "unclear OpenMP loop directives"


@pytest.mark.parametrize(
    "directive",
    [
        "!$omp parallel do shared(use)",
        "!$omp parallel do &\n!$omp& shared(use)",
        "!$omp parallel do shared(u&\n!$omp&se)",
    ],
)
@pytest.mark.parametrize("other_work", ["", "a(i) = 0"])
def test_array_named_by_loop_directive_stays_only_with_loop(
    directive, other_work
):
    source = FILLED_MASK.format(
        jump="! shared(use)",
        above=directive,
        opening=f"do i = 1, 1\n  {other_work}",
        closing="end do\n!$omp end parallel do",
    )
    text, records = fold(source, "m::step")
    if other_work:
        assert text == source
        assert records[0].get("reason") == "a directive names it"
    else:
        assert "!$omp" not in text
        assert "! shared(use)" in text
        assert records[0].get("constant") == "1"


def test_split_name_in_directive_does_not_match_other_array():
    source = FILLED_MASK.format(
        jump="",
        above="!$omp parallel do shared(u&\n!$omp&se)",
        opening="do i = 1, 1\n  a(i) = 0",
        closing="end do",
    ).replace(
        "allocate(use(n))",
        dedent("""\
        integer, allocatable :: se(:)
        allocate(se(1))
        se = 2
        allocate(use(n))"""),
    )
    text, records = fold(source, "m::step")
    assert "!$omp parallel do shared(u&\n!$omp&se)" in text
    assert {row["array"]: row.get("constant") for row in records} == {
        "use": None,
        "se": "2",
    }


@pytest.mark.parametrize("marker", ["!$fort publish", "!$unknown"])
@pytest.mark.parametrize("before", [False, True])
def test_loop_directives_pair_across_standalone_comments(marker, before):
    source = FILLED_MASK.format(
        jump="!$omp parallel do",
        above=marker if before else "",
        opening="do i = 1, 1",
        closing=f"end do\n{'' if before else marker}\n!$omp end parallel do",
    )
    text, records = fold(source, "m::step")
    assert records == [{"routine": "m::step", "array": "use", "constant": "1"}]
    assert marker in text
    assert "do i = 1, 1" not in text
    assert "!$omp" not in text


@pytest.mark.parametrize(
    ("opening", "closing"),
    [("do i = 1, 1", "end do"), ("if (n > 0) then", "end if")],
)
@pytest.mark.parametrize(
    "inside",
    ["!$fort publish", "!$unknown", "!$fort independent", "! note"],
)
def test_directive_inside_emptied_construct_keeps_construct(
    opening, closing, inside
):
    source = FILLED_MASK.format(
        jump="",
        above="!$fort publish",
        opening=f"{opening}\n  {inside}",
        closing=closing,
    )
    text, records = fold(source, "m::step")
    assert records == [{"routine": "m::step", "array": "use", "constant": "1"}]
    if inside == "! note":
        assert opening not in text
        assert inside not in text
        assert "!$fort publish" in text
    else:
        assert f"!$fort publish\n{opening}\n  {inside}\n{closing}" in text


@pytest.mark.parametrize(
    ("opening", "closing"),
    [("do j = 1, 1", "end do"), ("if (n > 0) then", "end if")],
)
def test_directives_of_inner_loop_do_not_keep_outer_construct(opening, closing):
    source = FILLED_MASK.format(
        jump="",
        above=opening,
        opening="!$omp parallel do\ndo i = 1, 1",
        closing=f"end do\n!$omp end parallel do\n{closing}",
    ).replace("integer :: i\n", "integer :: i, j\n")
    text, _ = fold(source, "m::step")
    assert opening not in text
    assert "!$" not in text


@pytest.mark.parametrize("inside", ["!$fort publish", "!$unknown", "! note"])
def test_directive_inside_continued_assignment_stays(inside):
    source = FILLED_MASK.format(
        jump="", above="", opening="if (n > 0) then", closing="end if"
    ).replace("  use = 1", f"  use(1) = &\n  {inside}\n  1")
    text, records = fold(source, "m::step")
    if inside == "! note":
        assert "if (n > 0) then" not in text
        assert records[0].get("constant") == "1"
    else:
        assert text == source
        assert records[0].get("reason") == "a directive interrupts a statement"


@pytest.mark.parametrize(
    ("opening", "closing", "index"),
    [
        ("do i = 1, n", "end do", "i"),
        ("if (n > 0) then", "end if", "1"),
        ("", "", "1"),
    ],
)
@pytest.mark.parametrize(
    "directive",
    ["!$omp atomic write", "!$OMP ATOMIC &\n!$OMP& WRITE", "! note"],
)
def test_atomic_write_keeps_assignment(opening, closing, index, directive):
    source = mask_with_statement(
        f"{opening}\n{directive}\n! comment\nuse({index}) = 1\n{closing}",
        before="",
    ).replace("allocate(use(n))", "integer :: i\nallocate(use(n))")
    text, records = fold(source)
    if directive == "! note":
        assert records[0].get("constant") == "1"
    else:
        assert text == source
        assert (
            records[0].get("reason")
            == "an OpenMP directive governs a statement"
        )


@pytest.mark.parametrize("atomic_first", [False, True])
def test_atomic_write_of_different_constant_excludes_array(atomic_first):
    atomic = dedent("""\
        !$omp atomic write
        use(1) = 1""")
    other = "use(1) = 2"
    source = mask_with_statement(
        other if atomic_first else atomic,
        before=atomic if atomic_first else other,
    )
    assert fold(source) == (source, [])


@pytest.mark.parametrize(
    "operation",
    [
        dedent("""\
            !$omp atomic compare
            ! comment
            if (use(1) == 1) use(1) = 1"""),
        dedent("""\
            !$omp atomic compare
            ! comment
            if (use(1) == 1) then
              use(1) = 1
            end if"""),
        dedent("""\
            !$omp atomic &
            !$omp& compare
            ! comment
            if (use(1) == 1) then
              use(1) = 1
            end if
            !$omp end atomic"""),
        dedent("""\
            !$omp atomic compare capture
            ! comment
            if (use(1) == 1) then
              use(1) = 1
            else
              a = use(1)
            end if
            !$omp end atomic"""),
        dedent("""\
            !$omp atomic capture
            ! comment
            a = use(1)
            use(1) = 1
            !$omp end atomic"""),
    ],
)
def test_atomic_operation_keeps_governed_statements(operation):
    source = mask_with_statement(operation)
    text, records = fold(source)
    assert text == source
    assert records[0].get("reason") == "an OpenMP directive governs a statement"


def test_atomic_read_keeps_element(tmp_path):
    source = mask_with_statement("!$omp atomic read")
    text, records = fold(source)
    assert text == source
    assert records[0].get("reason") == "an OpenMP directive governs a statement"
    assert (
        run_before_and_after(
            tmp_path, source, MASK_MAIN, text, flags=["-fopenmp"]
        )
        == [["1"]] * 2
    )


def test_directives_go_with_only_executable_construct():
    source = dedent("""\
        module masks
        contains
        subroutine smooth()
        integer, allocatable :: use(:)
        integer :: i
        !$omp parallel do
        do i = 1, 1
          allocate(use(1))
          use(i) = 1
          deallocate(use)
        end do
        !$omp end parallel do
        end subroutine
        end module
        """)
    text, _ = fold(source)
    assert "do i" not in text
    assert "!$" not in text


def test_folded_routine_computes_same_result_as_original(tmp_path):
    fortran = require_fortran()
    text, _records = fold(MASKS)
    (tmp_path / "folded.f90").write_text(
        text.replace("module masks", "module folded")
    )

    subprocess.run(
        [
            fortran,
            "-O0",
            "-fcheck=all",
            str(MASKS_SOURCE),
            "folded.f90",
            str(DRIVER),
            "-o",
            "check",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        ["./check"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "same" in result.stdout


def change_masks(old, new):
    assert old in MASKS
    return MASKS.replace(old, new)


FILL = dedent("""\
    module m
    implicit none
    integer :: last = 0
    contains
    {header}
    integer, intent(out) :: a
    integer, allocatable :: use(:)
    allocate(use(3))
    do last = 1, 3
      use(last) = 1
    end do
    a = use(1)
    {end}
    end module
    """)


LOCAL_COUNTER = dedent("""\
    subroutine step(a)
    integer :: last""")


@pytest.mark.parametrize("second_array", [False, True])
@pytest.mark.parametrize("prefix", ["", "!$ "])
@pytest.mark.parametrize("output", ["write(*, nml=state)", "write(*, state)"])
def test_namelist_reads_final_loop_variable(output, prefix, second_array):
    source = FILL.format(
        header=dedent("""\
            subroutine step(a)
            integer :: last
            namelist /state/ last"""),
        end=f"{prefix}{output}\nend subroutine",
    )
    if second_array:
        source = add_second_array(source)
    source = source.replace("allocate(use(3))", "last = 55\nallocate(use(3))")
    text, records = fold(source, "m::step")
    assert "do last = 1, 3" in text
    assert prefix + output in text
    if second_array:
        assert_both_arrays_folded(records)
    else:
        assert text == source
        assert (
            records[0].get("reason")
            == "namelist state names loop variable last"
        )


@pytest.mark.parametrize(
    "output", ["", "write(*, state)", "!$ write(*, nml=state)"]
)
def test_namelist_keeps_only_member_array(output):
    source = FILL.format(
        header=LOCAL_COUNTER,
        end=dedent(f"""\
            {output}
            end subroutine"""),
    )
    source = add_second_array(source).replace(
        "allocate(other(3))",
        dedent("""\
            namelist /state/ use
            allocate(other(3))"""),
    )
    text, records = fold(source, "m::step")
    assert "integer, allocatable :: use(:)" in text
    assert "namelist /state/ use" in text
    assert "other" not in text
    assert records == [
        {
            "routine": "m::step",
            "array": "use",
            "reason": "namelist state names it",
        },
        {"routine": "m::step", "array": "other", "constant": "2"},
    ]


def add_second_array(source):
    return source.replace(
        "allocate(use(3))",
        dedent("""\
            integer, allocatable :: other(:)
            allocate(other(3))
            allocate(use(3))"""),
    ).replace("  use(last) = 1", "  use(last) = 1\n  other(last) = 2")


def assert_both_arrays_folded(records):
    assert {row["array"]: row.get("constant") for row in records} == {
        "use": "1",
        "other": "2",
    }


@pytest.mark.parametrize("reference", ["la&\n!$&st", "u&\n!$ &se(1)"])
def test_split_name_in_conditional_line_keeps_array(reference):
    source = FILL.format(
        header=LOCAL_COUNTER,
        end=f"!$ print *, {reference}\nend subroutine",
    )
    text, records = fold(source, "m::step")
    assert text == source
    assert (
        records[0].get("reason")
        == "an OpenMP conditional line may split a name"
    )


@pytest.mark.parametrize("second_array", [False, True])
@pytest.mark.parametrize(
    ("directive", "reads"),
    [
        ("!$ print *, last", True),
        ("!$omp parallel num_threads(last)\n!$omp end parallel", True),
        ("!$omp parallel num_threads(la&\n!$omp&st)\n!$omp end parallel", True),
        ("!$omp parallel private(last)\n!$omp end parallel", False),
        ("! print *, last", False),
    ],
)
def test_surviving_directive_reads_loop_variable(
    directive, reads, second_array
):
    source = FILL.format(
        header=LOCAL_COUNTER,
        end=f"{directive}\nend subroutine",
    )
    if second_array:
        source = add_second_array(source)
    text, records = fold(source, "m::step")
    assert ("do last = 1, 3" in text) == reads
    assert directive in text
    if reads and not second_array:
        assert (
            records[0].get("reason") == "a directive reads loop variable last"
        )
    else:
        assert all("constant" in record for record in records)


@pytest.mark.parametrize(
    ("counter", "literal"), [("i", "ı"), ("i", "İ"), ("s", "ſ")]
)
def test_ambiguous_directive_match_keeps_loop(counter, literal):
    source = FILL.format(
        header=LOCAL_COUNTER,
        end=dedent(f"""\
            !$ print *, "{literal}"
            end subroutine"""),
    ).replace("last", counter)
    text, records = fold(source, "m::step")
    assert text == source
    assert records[0].get("reason") == "a directive may read a loop variable"


@pytest.mark.parametrize("second_array", [False, True])
def test_module_loop_variable_keeps_final_value(tmp_path, second_array):
    main = dedent("""\
        program main
        use m
        integer :: a
        call step(a)
        print *, a, last
        end program
        """)
    source = FILL.format(header="subroutine step(a)", end="end subroutine")
    if second_array:
        source = add_second_array(source)
    text, records = fold(source, "m::step")
    assert "do last = 1, 3" in text
    if second_array:
        assert_both_arrays_folded(records)
    assert (
        run_before_and_after(tmp_path, source, main, text) == [["1", "4"]] * 2
    )


@pytest.mark.parametrize(
    ("header", "end", "routine"),
    [
        ("subroutine step(a)", "end subroutine", "m::step"),
        (
            dedent("""\
                subroutine host()
                integer :: last, value
                call step(value)
                print *, last
                contains
                subroutine step(a)"""),
            "end subroutine step\nend subroutine host",
            "m::host::step",
        ),
        (
            "subroutine step(a, last)\ninteger :: last",
            "end subroutine",
            "m::step",
        ),
        (
            dedent("""\
                subroutine step(a)
                integer :: last
                common /state/ last"""),
            "end subroutine",
            "m::step",
        ),
        (
            "function step(a) result(last)\ninteger :: last",
            "end function",
            "m::step",
        ),
    ],
    ids=["module", "host", "dummy", "common", "result"],
)
def test_nonlocal_loop_variable_keeps_array(header, end, routine):
    source = FILL.format(header=header, end=end)
    text, records = fold(source, routine)
    assert text == source
    assert records == [
        {
            "routine": routine,
            "array": "use",
            "reason": "loop variable last is not local to one call",
        }
    ]


@pytest.mark.parametrize(
    "local", ["", "integer :: last = 9"], ids=["host", "shadowed"]
)
def test_internal_routine_keeps_only_loop_whose_variable_it_reads(local):
    source = FILL.format(
        header="subroutine step(a)\ninteger :: last",
        end=dedent(f"""\
            call report()
            contains
            subroutine report()
            {local}
            print *, last
            end subroutine
            end subroutine"""),
    )
    text, records = fold(source, "m::step")
    if local:
        assert "do last" not in text
        assert records == [
            {"routine": "m::step", "array": "use", "constant": "1"}
        ]
    else:
        assert text == source
        assert records == [
            {
                "routine": "m::step",
                "array": "use",
                "reason": "an internal routine names loop variable last",
            }
        ]


def test_internal_function_hides_only_arrays_it_declares():
    source = change_masks(
        "end subroutine",
        dedent("""\
            contains
            logical function active()
            integer :: use(1)
            use(1) = 1
            active = on(use(1)) .and. act(1, 1) > 0
            end function
            end subroutine"""),
    )
    _, records = fold(source)
    by_name = {record["array"]: record for record in records}
    assert "act" not in by_name
    assert by_name["on"].get("reason") == "an internal routine names it"
    assert by_name["use"].get("constant") == "1"


def test_array_stays_where_something_else_could_give_it_value_or_uses_it_whole():
    for text, array, reason in (
        (
            change_masks(
                "deallocate(use)\n",
                dedent("""\
                    call other(use)
                    deallocate(use)
                    """),
            ),
            "use",
            "it is used by more than its elements",
        ),
        (
            change_masks(
                "allocate(on(n))\n",
                dedent("""\
                    allocate(on(n))
                    print *, size(on)
                    """),
            ),
            "on",
            "it is used by more than its elements",
        ),
        (
            change_masks(
                "deallocate(use)\n", "if (allocated(use)) deallocate(use)\n"
            ),
            "use",
            "it is used by more than its elements",
        ),
        (
            change_masks("and. on(j)) u", "and. all(on(j:j))) u"),
            "on",
            "it is read by sections",
        ),
        (
            change_masks("and. on(j)) u", "and. taken(on(j))) u"),
            "on",
            "it is an argument of a function",
        ),
        (
            change_masks(
                "allocate(use(0:m, 1:n))\n", "allocate(use(0:m, 1:n), stat=i)\n"
            ),
            "use",
            "a statement allocates it with other arrays, or with options",
        ),
        (
            change_masks("allocate(on(n))\n", "allocate(on(extent(n)))\n"),
            "on",
            "its bounds call a function",
        ),
        (
            change_masks("  on(j) = .true.\n", "  on(j) = .true.; i = 0\n"),
            "on",
            "a statement that names it shares its lines, or has a label",
        ),
        # The loop that only fills the array would go, and the statement after
        # it reads where it stopped.
        (
            change_masks(
                "if (.not. open) then\n",
                dedent("""\
                    u(0, 1) = i
                    if (.not. open) then
                    """),
            ),
            "use",
            "a loop that would go leaves i to a later statement",
        ),
        (
            change_masks(
                "if (.not. open) then\n",
                dedent("""\
                    u(0, 1) = sum([(1, j = 1, i)])
                    if (.not. open) then
                    """),
            ),
            "use",
            "a loop that would go leaves i to a later statement",
        ),
    ):
        result, records = fold(text)
        assert {
            record["array"]: record.get("reason") for record in records
        }.get(array) == reason, (array, records)
        assert f"allocate({array}(" in result

    # An array that is given two values, or values by sections, is none of them:
    # it has no record.
    for text in (
        change_masks(
            "    use(i, j) = merge(1, 0, .TRUE.)\n",
            """\
    use(i, j) = merge(1, 0, .TRUE.)
    use(0, j) = 2
""",
        ),
        change_masks("  on(j) = .true.\n", "  on(j:j) = .true.\n"),
    ):
        assert len(fold(text)[1]) == 1


# Only the construct of `opening` fills the mask `use`.
# Every function counts its calls.
FILLED_MASK = dedent("""\
    module m
    implicit none
    integer :: calls = 0
    type box
    contains
      procedure :: size => add
    end type
    interface operator(.ask.)
      procedure ask
    end interface
    interface operator(+)
      procedure add
    end interface
    interface abs
      procedure measure
    end interface
    contains
    integer function ask(n)
    integer, intent(in) :: n
    calls = calls + 1
    ask = n
    end function
    integer function add(b, n)
    class(box), intent(in) :: b
    integer, intent(in) :: n
    calls = calls + 1
    add = n
    end function
    integer function measure(b)
    class(box), intent(in) :: b
    calls = calls + 1
    measure = 1
    end function
    subroutine step(a, n, b)
    integer, intent(in) :: n
    integer, intent(inout) :: a(n)
    type(box), intent(in) :: b
    integer, allocatable :: use(:)
    integer :: i
    allocate(use(n))
    a(1) = 5
    {jump}
    {above}
    {opening}
      use = 1
    {closing}
    do i = 1, n
      if (use(i) /= 0) a(i) = a(i) + 1
    end do
    deallocate(use)
    end subroutine
    end module
    """)

FILLED_MASK_MAIN = dedent("""\
    program main
    use m, only: box, calls, step
    implicit none
    integer :: a(2) = 3
    call step(a, 2, box())
    print *, calls, a
    end program
    """)


@pytest.mark.parametrize(
    "above",
    ["i = 0", "! note", ""],
    ids=["statement", "comment", "blank line"],
)
# GNU Fortran still accepts a jump to the end of a construct from outside.
@pytest.mark.parametrize("label_on", ["nothing", "opening", "closing"])
@pytest.mark.parametrize(
    ("opening", "closing", "calls"),
    [
        ("if (ask(n) > 0) then", "end if", 1),
        ("if (n > 0) then", "end if", 0),
        ("do i = 1, ask(1)", "end do", 1),
        ("do i = 1, 1", "end do", 0),
    ],
)
def test_emptied_construct_stays_only_where_its_opening_calls_function(
    tmp_path, above, label_on, opening, closing, calls
):
    source = FILLED_MASK.format(
        jump="i = 0" if label_on == "nothing" else "if (n > 2) goto 10",
        above=above,
        opening="10 " + opening if label_on == "opening" else opening,
        closing="10 " + closing if label_on == "closing" else closing,
    )
    text, records = fold(source, "m::step")
    assert records == [{"routine": "m::step", "array": "use", "constant": "1"}]
    assert (opening in text) == (calls > 0)

    # The label of a construct that goes stays, for the GOTO.
    assert ("10 continue" in text) == (label_on != "nothing" and not calls)

    assert (
        run_before_and_after(tmp_path, source, FILLED_MASK_MAIN, text)
        == [[str(calls), "6", "4"]] * 2
    )


@pytest.mark.parametrize(
    ("read", "outcome"),
    [
        ("abs(use(i))", {"reason": "it is an argument of a function"}),
        (
            "count([use(i) == 1])",
            {"reason": "it is an argument of a function"},
        ),
        ("max(use(i), 0)", {"constant": "1"}),
        (".ask. use(i)", {"constant": "1"}),
        ("b + use(i)", {"constant": "1"}),
        (
            "use(ask(i))",
            {"reason": "a subscript that reads it calls a function"},
        ),
        (
            "sum([(1, i = 1, use(ask(1)))])",
            {"reason": "a subscript that reads it calls a function"},
        ),
        (
            "sum([(1, i = 1, size(use))])",
            {"reason": "it is used by more than its elements"},
        ),
        ("use(max(i, 1))", {"constant": "1"}),
    ],
)
def test_array_stays_where_read_involves_function(read, outcome):
    source = FILLED_MASK.format(
        jump="", above="", opening="if (n > 0) then", closing="end if"
    )
    assert "if (use(i) /= 0)" in source
    source = source.replace("if (use(i) /= 0)", f"if ({read} > 0)")
    _, records = fold(source, "m::step")
    assert records == [{"routine": "m::step", "array": "use", **outcome}]


@pytest.mark.parametrize(
    "bound",
    ["use(1)", "size(use)", "count(use == 1)", "size([(1, i = 1, use(1))])"],
)
def test_array_in_bounds_of_other_array_keeps_both(bound):
    source = FILLED_MASK.format(
        jump="", above="", opening="if (n > 0) then", closing="end if"
    )
    allocation = f"allocate(other({bound}))\n"
    for old, new in (
        ("integer :: i\n", "integer, allocatable :: other(:)\ninteger :: i\n"),
        (
            "deallocate(use)\n",
            f"{allocation}a(1) = size(other)\ndeallocate(use)\n",
        ),
    ):
        assert old in source
        source = source.replace(old, new)

    text, _ = fold(source, "m::step")
    assert text == source


# Every expression has the value 1.
@pytest.mark.parametrize(
    ("expression", "calls"),
    [
        (".ask. 1", 1),
        ("b + 1", 1),
        ("abs(b)", 1),
        ("b%size(1)", 1),
        ("sum([(ask(1), i = 1, 1)])", 1),
        ("size([(0, i = 1, ask(1))])", 1),
        ("0 + 1", 0),
        ("max(1, 0)", 0),
        ("count(a > 0) - 1", 0),
    ],
)
@pytest.mark.parametrize(
    ("opening", "closing"),
    [("if ({} > 0) then", "end if"), ("do i = 1, {}", "end do")],
)
def test_emptied_construct_stays_where_operator_or_intrinsic_name_calls_function(
    tmp_path, opening, closing, expression, calls
):
    opening = opening.format(expression)
    source = FILLED_MASK.format(
        jump="", above="! note", opening=opening, closing=closing
    )
    text, _ = fold(source, "m::step")
    assert (opening in text) == (calls > 0)
    assert (
        run_before_and_after(tmp_path, source, FILLED_MASK_MAIN, text)
        == [[str(calls), "6", "4"]] * 2
    )


@pytest.mark.parametrize(
    ("condition", "stays"), [("b < n", True), ("1 < n", False)]
)
def test_operator_of_module_without_source_may_call_function(condition, stays):
    source = dedent(f"""\
        module m
        contains
        subroutine step(a, n, b)
        use elsewhere
        integer, intent(in) :: n
        integer, intent(inout) :: a(n)
        type(box), intent(in) :: b
        integer, allocatable :: use(:)
        allocate(use(n + 1))
        if ({condition}) then
          use = 1
        end if
        a(1) = use(1)
        deallocate(use)
        end subroutine
        end module
        """)
    text, records = fold(source, "m::step")
    assert records == [{"routine": "m::step", "array": "use", "constant": "1"}]
    assert (condition in text) == stays


def mask_with_statement(statement, before="use = 1"):
    return dedent(f"""\
        module masks
        implicit none
        contains
        subroutine clear(value)
        integer, intent(inout) :: value
        value = 0
        end subroutine
        subroutine smooth(a, n)
        integer, intent(out) :: a
        integer, intent(in) :: n
        integer, allocatable :: use(:)
        allocate(use(n))
        {before}
        {statement}
        a = use(1)
        end subroutine
        end module
        """)


MASK_MAIN = dedent("""\
    program main
    use masks
    integer :: a
    call smooth(a, 2)
    print *, a
    end program
    """)


@pytest.mark.parametrize("target", ["use", "use(1)"])
def test_one_line_if_assigns_different_constant(target):
    source = mask_with_statement(f"if (n > 0) {target} = 0")
    assert fold(source) == (source, [])


@pytest.mark.parametrize("target", ["use", "use(1)"])
@pytest.mark.parametrize(
    ("before", "constant"), [("use = 1", "1"), ("", "1"), ("", "0")]
)
def test_one_line_if_assigns_only_constant(tmp_path, target, before, constant):
    source = mask_with_statement(f"if (n > 0) {target} = {constant}", before)
    text, records = fold(source)
    assert records == [
        {"routine": "masks::smooth", "array": "use", "constant": constant}
    ]
    assert "if (n > 0)" not in text
    assert f"a = {constant}" in text
    assert (
        run_before_and_after(tmp_path, source, MASK_MAIN, text)
        == [[constant]] * 2
    )


def test_one_line_if_allocates_and_deallocates_mask(tmp_path):
    source = (
        mask_with_statement("")
        .replace("allocate(use(n))", "if (n > 0) allocate(use(n))")
        .replace("a = use(1)", "a = use(1)\nif (n > 0) deallocate(use)")
    )
    text, records = fold(source)
    assert "if (n > 0)" not in text
    assert "a = 1" in text
    assert records == [
        {"routine": "masks::smooth", "array": "use", "constant": "1"}
    ]
    assert (
        run_before_and_after(tmp_path, source, MASK_MAIN, text) == [["1"]] * 2
    )


@pytest.mark.parametrize("action", ["allocate(use(n))", "deallocate(use)"])
def test_one_line_if_allocation_keeps_call_in_condition(action):
    source = FILLED_MASK.format(
        jump="", above="", opening="", closing=""
    ).replace(f"\n{action}", f"\nif (ask(n) > 0) {action}")
    text, records = fold(source, "m::step")
    assert text == source
    assert (
        records[0].get("reason") == "its allocation condition calls a function"
    )


def test_one_line_if_call_may_change_element(tmp_path):
    source = mask_with_statement("if (n > 0) call clear(use(1))")
    text, records = fold(source)
    assert text == source
    assert records == [
        {
            "routine": "masks::smooth",
            "array": "use",
            "reason": "a Call_Stmt names it",
        }
    ]
    assert (
        run_before_and_after(tmp_path, source, MASK_MAIN, text) == [["0"]] * 2
    )


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        ("where (use > 0) use = 1", "it is used by more than its elements"),
        ("if (n > 0) read *, use(1)", "a Read_Stmt names it"),
        (
            "10 if (n > 0) use(1) = 1",
            "a statement that names it shares its lines, or has a label",
        ),
    ],
)
def test_conditional_statement_keeps_mask(statement, reason):
    source = mask_with_statement(statement)
    text, records = fold(source)
    assert text == source
    assert records[0].get("reason") == reason


def test_one_line_if_condition_reads_element_before_call():
    source = mask_with_statement("if (use(1) > 0) call clear(a)")
    text, records = fold(source)
    assert "if (1 > 0) call clear(a)" in text
    assert records == [
        {"routine": "masks::smooth", "array": "use", "constant": "1"}
    ]


def test_one_line_if_assignment_keeps_call_in_condition(tmp_path):
    source = FILLED_MASK.format(
        jump="", above="if (ask(n) > 0) use(1) = 1", opening="", closing=""
    )
    text, records = fold(source, "m::step")
    assert text == source
    assert (
        records[0].get("reason")
        == "a statement that assigns it calls a function"
    )
    assert (
        run_before_and_after(tmp_path, source, FILLED_MASK_MAIN, text)
        == [["1", "6", "4"]] * 2
    )


def test_array_of_caller_or_of_another_kind_is_not_looked_at():
    kept = MASKS.replace(
        "integer, allocatable :: use(:, :), act(:, :)",
        "integer(8), allocatable :: use(:, :), act(:, :)",
    )
    assert [record["array"] for record in fold(kept)[1]] == ["on"]
    text = dedent("""\
        module m
        contains
        subroutine fill(a, n)
        integer, intent(in) :: n
        integer, allocatable, intent(inout) :: a(:)
        integer :: i
        do i = 1, n
          a(i) = 1
        end do
        end subroutine
        end module
        """)
    assert fold(text, "m::fill") == (text, [])


LINES = dedent("""\
    module lines
    implicit none
    contains
    subroutine smooth(u, n, m, keep)
    integer, intent(in) :: n, m
    real(8), intent(inout) :: u(0:m+1, n)
    real(8), intent(in), optional :: keep(0:m+1, n)
    real(8) :: tmp(0:ubound(u,1))
    logical :: el(0:ubound(u,1))
    integer :: i, j
    !$omp parallel do private(i, j, tmp, el)
    do j = 1, n
      tmp = u(:, j)
      el = .true.
      if (present(keep)) el = keep(:, j) > 0
      do i = 1, m
        if (el(i-1) .and. el(i+1)) u(i, j) = 0.5d0 * (tmp(i-1) + tmp(i+1))
      end do
    end do
    end subroutine
    subroutine twice(u, n, m, keep)
    integer, intent(in) :: n, m
    real(8), intent(inout) :: u(0:m+1, n)
    real(8), intent(in) :: keep(0:m+1, n)
    call smooth(u, n, m)
    call smooth(u, n, m, keep)
    end subroutine
    end module
    """)


def test_version_without_optional_argument_loses_mask_argument_would_have_set(
    tmp_path,
):
    prepared, _ = prepare_sources(
        tmp_path, {"lines.f90": LINES}, ("lines::smooth", "lines::twice")
    )
    assert prepared["selection"]["rejected"] == []
    constant = [
        (record["routine"], record["array"], record.get("constant"))
        for record in prepared["constant_arrays"]
    ]
    assert [record[1:] for record in constant] == [("el", "1")]
    name = constant[0][0].removeprefix("lines::")
    assert name.startswith("smooth_")
    text = (
        Path(next(row["resident"] for row in prepared["sources"]))
        .read_text(encoding="utf-8")
        .lower()
    )

    # The version with the argument keeps its mask; the one without names none.
    version = read_routine_text(text, name)
    before = text[: text.index(version)]
    assert "el(" in before
    assert "el(" not in version
    assert "tmp(" in version


def test_read_in_subscript_of_constant_array_becomes_outer_constant():
    source = dedent("""\
        module masks
        contains
        subroutine smooth(a, table)
        integer, intent(out) :: a(4)
        integer, intent(in) :: table(2)
        integer, allocatable :: use(:), other(:)
        allocate(use(2))
        allocate(other(2))
        use = 1
        other = 2
        a(1) = use(use(1))
        a(2) = use(other(use(1)))
        a(3) = other(use(1)) + use(other(1))
        a(4) = table(other(1))
        end subroutine smooth
        end module masks
        """)
    text, records = fold(source)
    assert [
        (record["array"], record.get("constant")) for record in records
    ] == [("other", "2"), ("use", "1")]
    expected = dedent("""\
        a(1) = 1
        a(2) = 1
        a(3) = 2 + 1
        a(4) = table(2)
        """)
    assert expected in text
    assert "use(" not in text.lower()
    assert "other" not in text.lower()


INDEXED_READ = dedent("""\
    module masks
    {imports}
    implicit none
    contains
    subroutine smooth(y)
    integer, allocatable, intent(out) :: y(:)
    integer, allocatable :: use(:)
    integer :: idx(2) = [1, 2]
    allocate(use(2))
    use = 1
    y = {value}
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    "value",
    [
        dedent("""\
            [use( &
              1)]"""),
        dedent("""\
            [use( & ! first element
              ! Both indices are in bounds.

              & 1) + use( &
              2)]"""),
        dedent("""\
            [use &
              (1)]"""),
        dedent("""\
            [use(1), u&
              &se(2)]"""),
    ],
)
def test_continued_read_keeps_array(value):
    source = INDEXED_READ.format(imports="", value=value)
    text, records = fold(source)
    assert text == source
    assert records == [
        {
            "routine": "masks::smooth",
            "array": "use",
            "reason": "a read continues over lines",
        }
    ]


@pytest.mark.parametrize("name", ["u", "se"])
@pytest.mark.parametrize("same_statement", [True, False])
def test_split_name_does_not_match_other_array(name, same_statement):
    addition = " + " if same_statement else "\n        a = a + "
    source = dedent(f"""\
        module masks
        implicit none
        contains
        subroutine smooth(a)
        integer, intent(out) :: a
        integer, allocatable :: use(:), {name}(:)
        allocate(use(2))
        allocate({name}(2))
        use = 1
        {name} = 2
        a = u&
        &se(1){addition}{name}(1)
        end subroutine
        end module
        """)
    text, records = fold(source)
    assert "a = u&\n&se(1)" in text
    assert "+ 2" in text
    assert {row["array"]: row.get("constant") for row in records} == {
        "use": None,
        name: "2",
    }


def test_single_line_reads_fold_in_continued_statement():
    value = dedent("""\
        [use(1), & ! second element follows
          use(2)]""")
    source = INDEXED_READ.format(imports="", value=value)
    text, records = fold(source)
    expected = dedent("""\
        y = [1, & ! second element follows
          1]
        """)
    assert expected in text
    assert records == [
        {"routine": "masks::smooth", "array": "use", "constant": "1"}
    ]


@pytest.mark.parametrize(
    "subscript", ["idx", "[1, 2]", "idx + 0", "idx([2, 1])"]
)
def test_vector_subscript_keeps_array(subscript):
    source = INDEXED_READ.format(imports="", value=f"use({subscript})")
    text, records = fold(source)
    assert text == source
    assert records == [
        {
            "routine": "masks::smooth",
            "array": "use",
            "reason": "it is read by sections",
        }
    ]


def test_vector_subscript_allocates_result(tmp_path):
    source = INDEXED_READ.format(imports="", value="use(idx)")
    text, _ = fold(source)
    main = dedent("""\
        program main
        use masks
        integer, allocatable :: y(:)
        call smooth(y)
        print *, size(y), y
        end program
        """)
    assert (
        run_before_and_after(
            tmp_path, source, main, text, flags=["-fcheck=all"]
        )
        == [["2", "1", "1"]] * 2
    )


def test_unknown_subscript_rank_keeps_array():
    source = INDEXED_READ.format(
        imports="use elsewhere, only: indices", value="use(indices)"
    )
    text, records = fold(source)
    assert text == source
    assert records == [
        {
            "routine": "masks::smooth",
            "array": "use",
            "reason": "the rank of a subscript is unknown",
        }
    ]


def test_scalar_element_of_index_array_allows_folding():
    source = INDEXED_READ.format(imports="", value="[use(idx(1))]")
    text, records = fold(source)
    assert "y = [1]" in text
    assert records == [
        {"routine": "masks::smooth", "array": "use", "constant": "1"}
    ]
