"""OpenMP-only statements count in the callee and around each call."""

from textwrap import dedent

import pytest

from compiler.tests.inlining_support import check_inlining

MAIN = dedent("""\
    program main
      use m
      call step(5)
      print *, g, h
    end program
    """)


@pytest.mark.parametrize(
    ("body", "expected", "keep"),
    [
        ("k = n\n!$ k = 2 * n\ng = g + k", "110 0", True),
        ("!$ integer :: j\ng = g + n", "105 0", True),
        ("!$ h = 2 * n\ng = g + n", "105 10", True),
        ("g = g + n\n!$ h = 2 * n", "105 10", True),
        ("if (n > 0) then\n!$ h = 2 * n\nend if", "100 10", True),
        ("!$ h = 2 * &\n!$& n\ng = g + n", "105 10", True),
        ("g = g + n\n!$ return", "105 0", True),
        ("k = 2 * n\ng = g + k", "110 0", False),
        ("! ordinary comment\n!$omp atomic\ng = g + n", "105 0", False),
    ],
)
def test_openmp_only_lines_anywhere_in_callee_keep_call(
    tmp_path, body, expected, keep
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: g = 0, h = 0
        contains
          subroutine add(n)
            integer, intent(in) :: n
            integer :: k
            {body}
          end subroutine
          subroutine step(n)
            integer, intent(in) :: n
            integer :: k
            k = 1
            call add(n)
            g = g + 100 * k
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(
        tmp_path, source, MAIN, expected, flags=("-fopenmp",)
    )
    if keep:
        assert "reason" in record
        assert "OpenMP-only" in record["reason"]
    else:
        assert record.get("inlined")


@pytest.mark.parametrize("inline", [("m::step::add",), ()])
def test_openmp_only_assignment_to_section_keeps_internal_call(
    tmp_path, inline
):
    source = dedent("""\
        module m
          implicit none
          integer :: u(2, 2) = 0, a(2) = 0
        contains
          subroutine step()
            integer :: j
            do j = 1, 2
              call add(u(:,j))
            end do
          contains
            subroutine add(a)
              integer, intent(inout) :: a(:)
              a(1) = 1
              !$ a(2) = 7
            end subroutine
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          call step()
          print *, u, a
        end program
        """)
    _, (record,) = check_inlining(
        tmp_path,
        source,
        main,
        "1 7 1 7 0 0",
        inline=inline,
        flags=("-fopenmp",),
    )
    assert "reason" in record
    assert "OpenMP-only" in record["reason"]
