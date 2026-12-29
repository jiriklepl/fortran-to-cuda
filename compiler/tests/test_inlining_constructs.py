"""Names introduced by constructs keep their meaning during inlining."""

from textwrap import dedent

import pytest

from compiler.tests.inlining_support import check_inlining


@pytest.mark.parametrize(
    ("opening", "closing", "value", "expected", "reason"),
    [
        ("associate (g => h)", "end associate", "n", "5 0", "ASSOCIATE"),
        ("associate (k => h)", "end associate", "n", "5 0", None),
        (
            dedent("""\
                select rank (g => r)
                rank (0)
                """),
            "end select",
            "n",
            "5 0",
            "SELECT RANK",
        ),
        (
            dedent("""\
                select type (g => q)
                type is (integer)
                """),
            "end select",
            "n",
            "5 0",
            "SELECT TYPE",
        ),
        (
            "associate (max => u)",
            "end associate",
            "max(1, 2)",
            "2 0",
            "ASSOCIATE",
        ),
        (
            dedent("""\
                block
                  associate (g => h)
                """),
            dedent("""\
                  end associate
                end block
                """),
            "n",
            "5 0",
            "ASSOCIATE",
        ),
        (
            dedent("""\
                associate (g => h)
                  block
                """),
            dedent("""\
                  end block
                end associate
                """),
            "n",
            "5 0",
            "ASSOCIATE",
        ),
    ],
)
def test_associate_around_call_can_hide_module_variable_or_intrinsic(
    tmp_path, opening, closing, value, expected, reason
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: g = 0, h = 0, u(1, 2) = 100
        contains
          subroutine add(n)
            integer, intent(in) :: n
            g = g + {value}
          end subroutine
          subroutine step(n, r, q)
            integer, intent(in) :: n
            integer :: r(..)
            class(*) :: q
            {opening}
              call add(n)
            {closing}
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          integer :: target = 100
          call step(5, h, target)
          print *, g, h, target
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, expected + " 100")
    if reason:
        name = "max" if value == "max(1, 2)" else "g"
        assert "reason" in record
        assert (
            f"{reason} construct around the call names {name}"
            in record["reason"]
        )
    else:
        assert record.get("inlined")


def test_do_concurrent_around_call_hides_module_variable(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: g = 50, a(2) = [1, 2]
        contains
          pure subroutine add(x, n)
            integer, intent(inout) :: x(:)
            integer, intent(in) :: n
            x(n) = x(n) + g
          end subroutine
          subroutine step()
            do concurrent (g = 1:2)
              call add(a, g)
            end do
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          call step()
          print *, a
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, "51 52")
    assert (
        record.get("reason")
        == "a DO CONCURRENT construct around the call names g"
    )


def test_associate_actual_keeps_bounds_of_selector(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: u(5), w(0:4) = 0
        contains
          subroutine add(x, n)
            integer, intent(inout) :: x(:)
            integer, intent(in) :: n
            x(1) = x(1) + n
          end subroutine
          subroutine step(n)
            integer, intent(in) :: n
            associate (u => w)
              call add(u, n)
            end associate
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          call step(5)
          print *, w(0:1)
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, "5 0")
    assert (
        record.get("reason") == "an ASSOCIATE construct around the call names u"
    )


@pytest.mark.parametrize(
    ("body", "expected", "reason"),
    [
        (
            dedent("""\
                associate (g => h)
                  x(1) = x(1) + n
                end associate
                """),
            "10 2",
            "ASSOCIATE",
        ),
        (
            dedent("""\
                associate (z => h)
                  x(1) = x(1) + n
                end associate
                """),
            "10 2",
            None,
        ),
        (
            dedent("""\
                block
                  integer, parameter :: g = 1
                  x(1) = x(1) + n
                end block
                """),
            "10 2",
            "BLOCK",
        ),
        (
            "x(1:2) = (/ (g * 100 + n, g = 1, 2) /)",
            "109 209",
            "implied DO",
        ),
        (
            "forall (g = 1:2) x(g) = x(g) + n",
            "10 11",
            "FORALL",
        ),
        (
            dedent("""\
                forall (g = 1:2)
                  x(g) = x(g) + n
                end forall
                """),
            "10 11",
            "FORALL",
        ),
        (
            dedent("""\
                do concurrent (g = 1:2)
                  x(g) = x(g) + n
                end do
                """),
            "10 11",
            "DO CONCURRENT",
        ),
    ],
)
def test_construct_inside_callee_can_hide_actual_argument(
    tmp_path, body, expected, reason
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: g = 9, h = 0, a(2) = [1, 2]
        contains
          subroutine add(x, n)
            integer, intent(inout) :: x(:)
            integer, intent(in) :: n
            {body}
          end subroutine
          subroutine step()
            call add(a, g)
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          call step()
          print *, a
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, expected)
    if reason:
        assert "reason" in record
        assert f"{reason} construct in the callee names g" in record["reason"]
    else:
        assert record.get("inlined")


def test_block_inside_callee_hides_base_of_section(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: u(5, 2) = 100
        contains
          subroutine add(x, n)
            integer, intent(inout) :: x(:)
            integer, intent(in) :: n
            block
              integer :: u(5, 2)
              u = 0
              x(1) = x(1) + n
            end block
          end subroutine
          subroutine step(n)
            integer, intent(in) :: n
            call add(u(:, 2), n)
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          call step(5)
          print *, u(1, 2)
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, "105")
    assert record.get("reason") == "a BLOCK construct in the callee names u"


def test_associate_in_callee_hides_name_in_local_value(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: g = 9, h = 0, a(1) = 1
        contains
          subroutine add(x, n)
            integer, intent(inout) :: x(:)
            integer, intent(in) :: n
            integer :: k
            k = g + 1
            associate (g => h)
              x(1) = x(1) + k
            end associate
          end subroutine
          subroutine step(n)
            integer, intent(in) :: n
            call add(a, n)
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          call step(5)
          print *, a
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, "11")
    assert (
        record.get("reason") == "an ASSOCIATE construct in the callee names g"
    )


def test_associate_around_call_hides_host_variable(tmp_path):
    source = dedent("""\
        module m
          implicit none
        contains
          subroutine step(g, h)
            integer :: g, h
            associate (g => h)
              call add(5)
            end associate
          contains
            subroutine add(n)
              integer, intent(in) :: n
              g = g + n
            end subroutine
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          integer :: g = 0, h = 0
          call step(g, h)
          print *, g, h
        end program
        """)
    _, (record,) = check_inlining(
        tmp_path, source, main, "5 0", inline=("m::step::add",)
    )
    assert (
        record.get("reason") == "an ASSOCIATE construct around the call names g"
    )


@pytest.mark.parametrize(
    ("body", "caller", "reason"),
    [
        (
            dedent("""\
                associate (lo => h)
                  x(1) = x(1) + 5
                end associate
                """),
            "call add(a)",
            "an ASSOCIATE construct in the callee names lo",
        ),
        (
            "x(1) = x(1) + 5",
            dedent("""\
                associate (lo => h)
                  call add(a)
                end associate
                """),
            "an ASSOCIATE construct around the call names lo",
        ),
        (
            "x(1) = x(1) + 5",
            dedent("""\
                block
                  integer, parameter :: lo = 1
                  call add(a)
                end block
                """),
            "a BLOCK construct around the call names lo",
        ),
    ],
)
def test_construct_hides_lower_bound_of_actual_argument(
    tmp_path, body, caller, reason
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: h = 1
          integer, parameter :: lo = 0
        contains
          subroutine add(x)
            integer, intent(inout) :: x(:)
            {body}
          end subroutine
          subroutine step(a)
            integer, intent(inout) :: a(lo:)
            {caller}
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          integer :: a(2) = 0
          call step(a)
          print *, a
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, "5 0")
    assert record.get("reason") == reason
