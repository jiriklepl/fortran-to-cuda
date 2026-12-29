"""Names keep their meaning in statements copied from an inlined routine."""

from textwrap import dedent

import pytest

from compiler.tests.inlining_support import check_inlining
from compiler.tests.resident_application_support import (
    prepare_sources,
    run_before_and_after,
)

ARRAY_MAIN = dedent("""\
    program main
      use m
      implicit none
      integer :: a(2), u(2,2)
      a = 1
      u = 10
      call step(a, u, 2)
      print *, a, u
    end program
    """)


@pytest.mark.parametrize("second", ["a", "y"])
def test_whole_array_keeps_name_of_section_dummy(tmp_path, second):
    source = dedent(f"""\
        module m
          implicit none
        contains
          subroutine add(x, {second}, n)
            integer, intent(in) :: n
            integer, contiguous, intent(inout) :: x(:)
            integer, contiguous, intent(in) :: {second}(:)
            integer :: i
            do i = 1, n
              x(i) = x(i) + {second}(i)
            end do
          end subroutine
          subroutine step(a, u, n)
            integer, intent(in) :: n
            integer, contiguous, intent(inout) :: a(:), u(:,:)
            call add(a, u(:,2), n)
          end subroutine
        end module
        """)
    prepared = check_inlining(tmp_path, source, ARRAY_MAIN, "11 11 10 10 10 10")
    assert [row.get("inlined") for row in prepared.records] == [True]


def test_unrequested_call_keeps_whole_array_and_section_distinct(tmp_path):
    source = dedent("""\
        module m
          implicit none
        contains
          subroutine step(a, u, n)
            integer, intent(in) :: n
            integer, contiguous, intent(inout) :: a(:), u(:,:)
            integer :: j
            do j = 1, n
              call add(a, u(:,j))
            end do
          contains
            subroutine add(x, a)
              integer, contiguous, intent(inout) :: x(:)
              integer, contiguous, intent(in) :: a(:)
              integer :: i
              do i = 1, n
                x(i) = x(i) + a(i)
              end do
            end subroutine
          end subroutine
        end module
        """)
    prepared = check_inlining(
        tmp_path, source, ARRAY_MAIN, "21 21 10 10 10 10", inline=()
    )
    assert [row.get("inlined") for row in prepared.records] == [True]


def test_section_dummy_leaves_callers_expressions_intact(tmp_path):
    source = dedent("""\
        module m
          implicit none
        contains
          subroutine add(x, k, n)
            integer, intent(in) :: k, n
            integer, intent(inout) :: x(:)
            x(:) = x(:) + k
            x(n) = x(n) + k
          end subroutine
          subroutine step(x, u, n)
            integer, intent(in) :: x, n
            integer, intent(inout) :: u(x+1:,:)
            call add(u(:,x+1), x + 1, n)
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          implicit none
          integer :: u(2,2)
          u = 100
          call step(1, u, 2)
          print *, u
        end program
        """)
    prepared = check_inlining(tmp_path, source, main, "100 100 102 104")
    assert [row.get("inlined") for row in prepared.records] == [True]


@pytest.mark.parametrize(
    "component",
    [
        "c%a(1)",
        "c % a(1)",
        dedent("""\
            c % &
              & a(1)
            """),
    ],
)
def test_section_dummy_leaves_components_intact(tmp_path, component):
    source = dedent(f"""\
        module m
          implicit none
          type fields
            integer :: a(1) = [3], u(1) = [8]
          end type
          type(fields) :: c
        contains
          subroutine add(a, n)
            integer, intent(in) :: n
            integer, intent(inout) :: a(:)
            a(1) = a &
                & (1) + {component}
          end subroutine
          subroutine step(a, u, n)
            integer, intent(in) :: n
            integer, intent(inout) :: a(:), u(:,:)
            call add(u(:,2), n)
          end subroutine
        end module
        """)
    prepared = check_inlining(tmp_path, source, ARRAY_MAIN, "1 1 10 10 13 10")
    assert [row.get("inlined") for row in prepared.records] == [True]


def test_sections_swap_array_names(tmp_path):
    source = dedent("""\
        module m
          implicit none
        contains
          subroutine add(x, u, n)
            integer, intent(in) :: n
            integer, intent(inout) :: x(:)
            integer, intent(in) :: u(:)
            x(n) = x(n) + u(1)
          end subroutine
          subroutine step(a, u, n)
            integer, intent(in) :: n
            integer, intent(inout) :: a(:), u(:,:)
            integer :: x(2,2)
            x(:,2) = a
            call add(u(:,1), x(:,2), n)
          end subroutine
        end module
        """)
    prepared = check_inlining(tmp_path, source, ARRAY_MAIN, "1 1 10 11 10 10")
    assert [row.get("inlined") for row in prepared.records] == [True]


@pytest.mark.parametrize("arguments", ["x=x, a=a", "x, a"])
@pytest.mark.parametrize(
    ("actual", "bounds"), [("x", "(:)"), ("x(:,2)", "(:,:)")]
)
def test_call_keeps_keywords_and_replaces_values(
    tmp_path, arguments, actual, bounds
):
    source = dedent(f"""\
        module m
          implicit none
        contains
          subroutine put(x, a)
            integer, intent(inout) :: x(:)
            integer, intent(in) :: a(:)
            x(1) = 10 * x(1) + a(1)
          end subroutine
          subroutine add(x, a)
            integer, intent(inout) :: x(:)
            integer, intent(in) :: a(:)
            call put({arguments})
          end subroutine
          subroutine step(a, x)
            integer, intent(inout) :: a(:), x{bounds}
            call add(a, {actual})
          end subroutine
        end module
        """)
    main = dedent(f"""\
        program main
          use m
          implicit none
          integer :: a(2), x(2,2)
          a = 1
          x = 5
          call step(a, {"x(:,2)" if actual == "x" else "x"})
          print *, a, x
        end program
        """)
    prepared = check_inlining(tmp_path, source, main, "15 1 5 5 5 5")
    assert [row.get("inlined") for row in prepared.records] == [True]


SCALAR_MAIN = dedent("""\
    program main
      use m
      implicit none
      call step(1, 5)
      print *, total
    end program
    """)


@pytest.mark.parametrize(
    ("arguments", "declarations", "local", "expected"),
    [
        ("k, n", "n, k", "", "15"),
        ("1, n", "n, k", "", "15"),
        (
            "n",
            "n",
            dedent("""\
                integer :: k
                k = 1
                """),
            "51",
        ),
    ],
)
def test_function_keeps_keywords_and_replaces_values(
    tmp_path, arguments, declarations, local, expected
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: total
        contains
          integer function f(n, k)
            integer, intent(in) :: n, k
            f = 10 * n + k
          end function
          subroutine add({declarations})
            integer, intent(in) :: {declarations}
            {local}
            total = f(n=n, &
                      k &
                      & = k)
          end subroutine
          subroutine step(k, n)
            integer, intent(in) :: k, n
            call add({arguments})
          end subroutine
        end module
        """)
    prepared = check_inlining(tmp_path, source, SCALAR_MAIN, expected)
    assert [row.get("inlined") for row in prepared.records] == [True]


def test_constructor_keeps_keywords_and_replaces_values(tmp_path):
    source = dedent("""\
        module m
          implicit none
          type t
            integer :: n, k
          end type
          integer :: total
        contains
          subroutine add(n, k)
            integer, intent(in) :: n, k
            type(t) :: pair
            pair = t(n=n, k=k)
            total = 10 * pair%n + pair%k
          end subroutine
          subroutine step(k, n)
            integer, intent(in) :: k, n
            call add(k, n)
          end subroutine
        end module
        """)
    prepared = check_inlining(tmp_path, source, SCALAR_MAIN, "15")
    assert [row.get("inlined") for row in prepared.records] == [True]


@pytest.mark.parametrize("name", ["rows", "do", "end"])
def test_each_inlined_call_gets_distinct_loop_name(tmp_path, name):
    source = dedent(f"""\
        module m
          implicit none
          integer :: total = 0
        contains
          subroutine add(n)
            integer, intent(in) :: n
            integer :: i
            {name}: do i = 1, n
              total = total + 5
            end do {name}
          end subroutine
          subroutine step(k, n)
            integer, intent(in) :: k, n
            call add(k)
            call add(n)
          end subroutine
        end module
        """)
    prepared = check_inlining(tmp_path, source, SCALAR_MAIN, "30")
    assert [row.get("inlined") for row in prepared.records] == [True, True]


def test_long_construct_names_stay_distinct_across_calls(tmp_path):
    prefix = "r" * 62
    source = dedent(f"""\
        module m
          implicit none
          integer :: total = 0
        contains
          subroutine add(n)
            integer, intent(in) :: n
            {prefix}a: if (n > 0) then
              total = total + n
            end if {prefix}a
            {prefix}b: if (n > 1) then
              total = total + 1
            end if {prefix}b
          end subroutine
          subroutine step(k, n)
            integer, intent(in) :: k, n
            call add(k)
            call add(n)
          end subroutine
        end module
        """)
    prepared = check_inlining(tmp_path, source, SCALAR_MAIN, "7")
    assert [row.get("inlined") for row in prepared.records] == [True, True]


def test_construct_name_avoids_caller_names_and_callee_dummy(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: total = 0
        contains
          subroutine add(fort_inl1)
            integer, intent(in) :: fort_inl1
            rows: if (fort_inl1 > 0) then
              total = total + fort_inl1
            end if rows
          end subroutine
          subroutine step(k, fort_inl2)
            integer, intent(in) :: k, fort_inl2
            FORT_INL3: if (k > 0) then
              call add(fort_inl2)
            end if fort_inl3
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(tmp_path, source, SCALAR_MAIN, "5")
    assert record.get("inlined")


@pytest.mark.parametrize(
    "name",
    [
        "fort_inl3",
        dedent("""\
            FORT_IN&
                  ! between parts
                  &L3"""),
    ],
)
def test_construct_names_avoid_imported_and_continued_names(tmp_path, name):
    data = dedent("""\
        module data
          !$ integer :: fort_in&
          !$&l1 = 0
          integer :: fort_inl2 = 0
          !$ integer :: & ! foo&
          !$&fort_in& ! continued name
          ! between parts
          !$&l4 = 0
        end module
        """)
    source = dedent("""\
        module m
          implicit none
          integer :: total = 0
        contains
          subroutine add(n)
            integer, intent(in) :: n
            rows: if (n > 0) then
              total = total + n
            end if rows
          end subroutine
          subroutine step(k, n)
            use data
            integer, intent(in) :: k, n
            integer :: & ! foo&
              ! before name
              &{name} = 7
            call add( & ! foo&
              &{name})
            call add(n)
          end subroutine
        end module
        """).format(name=name)
    project, texts = prepare_sources(
        tmp_path,
        {"data.f90": data, "m.f90": source},
        ("m::step",),
        inline=("m::add",),
    )
    assert [row.get("inlined") for row in project["inlined"]] == [True, True]
    outputs = run_before_and_after(
        tmp_path,
        data + source,
        SCALAR_MAIN,
        "".join(texts.values()),
        ["-fopenmp"],
    )
    assert outputs == [["12"], ["12"]]


@pytest.mark.parametrize("suffix", ["", " rows"])
def test_named_if_keeps_opener_when_first_condition_is_false(tmp_path, suffix):
    source = dedent(f"""\
        module m
          implicit none
          integer :: total = 0, g = 1
        contains
          subroutine add(n)
            integer, intent(in) :: n
            rows: if (n == 3) then
              total = 9
            else if (g > 0) then{suffix}
              total = total + n
            end if rows
          end subroutine
          subroutine step(k, n)
            integer, intent(in) :: k, n
            call add(1)
            call add(2)
          end subroutine
        end module
        """)
    prepared = check_inlining(tmp_path, source, SCALAR_MAIN, "3")
    assert [row.get("inlined") for row in prepared.records] == [True, True]


def test_io_implied_do_renames_local_counter_and_keeps_keyword(tmp_path):
    source = dedent("""\
        module m
          implicit none
        contains
          subroutine add(n)
            integer, intent(in) :: n
            integer :: i
            print *, (ibits(i=i, pos=0, len=2), i=1,n)
          end subroutine
          subroutine step()
            call add(2)
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          call step()
        end program
        """)
    prepared = check_inlining(tmp_path, source, main, "1 2")
    assert [row.get("inlined") for row in prepared.records] == [True]


@pytest.mark.parametrize(
    ("inquiry", "expected"),
    [("lbound(array=x, dim=1)", "0"), ("ubound(dim=1, array=x)", "1")],
)
def test_keyword_inquiry_keeps_dummy_bounds(tmp_path, inquiry, expected):
    source = dedent(f"""\
        module m
          implicit none
          integer :: total, u(2, 2) = 0
        contains
          subroutine add(x)
            integer, intent(in) :: x(0:)
            total = {inquiry}
          end subroutine
          subroutine step(k, n)
            integer, intent(in) :: k, n
            call add(u(:,2))
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(tmp_path, source, SCALAR_MAIN, expected)
    assert record.get("reason") == "the bounds of x are asked for"


@pytest.mark.parametrize(
    ("component", "callback"),
    [("value", "get"), ("n", "get"), ("value", "n")],
)
def test_named_block_keeps_type_and_component_names(
    tmp_path, component, callback
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: total
        contains
          subroutine add(n)
            integer, intent(in) :: n
            work: block
              type box
                integer :: {component}
                procedure(integer), pointer, nopass :: {callback} => null()
              end type box
              type(box) :: item
              item%{component} = n
              total = item%{component}
              if (associated(item % {callback})) total = 0
            end block work
          end subroutine
          subroutine step(k, n)
            integer, intent(in) :: k, n
            call add(k)
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(tmp_path, source, SCALAR_MAIN, "1")
    if "n" in {component, callback}:
        assert (
            record.get("reason") == "a BLOCK in the callee declares component n"
        )
    else:
        assert record.get("inlined")


@pytest.mark.parametrize(
    ("bound", "expected"),
    [("idx(1)", "1 1 10 5 10 10"), ("n", "1 1 5 10 10 10")],
)
def test_lower_bound_distinguishes_caller_and_callee_arrays(
    tmp_path, bound, expected
):
    source = dedent(f"""\
        module m
          implicit none
        contains
          subroutine add(x, idx, n)
            integer, intent(in) :: idx(:), n
            integer, intent(inout) :: x({bound}:)
            x(2) = 5
          end subroutine
          subroutine step(a, u, n)
            integer, intent(in) :: a(:), n
            integer, intent(inout) :: u(:,:)
            integer :: idx(1)
            idx = n
            call add(u(:,1), a, idx(1))
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(tmp_path, source, ARRAY_MAIN, expected)
    if bound == "n":
        assert record.get("inlined")
    else:
        assert record.get("reason") == (
            "a lower bound of x names the array dummy idx"
        )


@pytest.mark.parametrize("actual", ["a", "a(:)"])
def test_identical_bounds_can_name_different_arrays(tmp_path, actual):
    source = dedent(f"""\
        module m
          implicit none
        contains
          subroutine add(x, idx)
            integer, intent(in) :: idx(:)
            integer, intent(inout) :: x(idx(1):)
            x(2) = 5
          end subroutine
          subroutine step(a, b, idx)
            integer, intent(in) :: b(:), idx(:)
            integer, intent(inout) :: a(idx(1):)
            call add({actual}, b)
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          implicit none
          integer :: a(2) = 0
          call step(a, [2], [1])
          print *, a
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, "5 0")
    assert record.get("reason") == (
        "a lower bound of x names the array dummy idx"
    )
