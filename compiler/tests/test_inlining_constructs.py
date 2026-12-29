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
            "select rank (g => r)\nrank (0)",
            "end select",
            "n",
            "5 0",
            "SELECT RANK",
        ),
        (
            "select type (g => q)\ntype is (integer)",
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
            "block\nassociate (g => h)",
            "end associate\nend block",
            "n",
            "5 0",
            "ASSOCIATE",
        ),
        (
            "associate (g => h)\nblock",
            "end block\nend associate",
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
