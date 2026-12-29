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
        (
            dedent("""\
                k = n
                !$ k = 2 * n
                g = g + k
                """),
            "110 0",
            True,
        ),
        (
            dedent("""\
                !$ integer :: j
                g = g + n
                """),
            "105 0",
            True,
        ),
        (
            dedent("""\
                !$ h = 2 * n
                g = g + n
                """),
            "105 10",
            True,
        ),
        (
            dedent("""\
                g = g + n
                !$ h = 2 * n
                """),
            "105 10",
            True,
        ),
        (
            dedent("""\
                if (n > 0) then
                  !$ h = 2 * n
                end if
                """),
            "100 10",
            True,
        ),
        (
            dedent("""\
                !$ h = 2 * &
                !$& n
                g = g + n
                """),
            "105 10",
            True,
        ),
        (
            dedent("""\
                g = g + n
                !$ return
                """),
            "105 0",
            True,
        ),
        (
            dedent("""\
                k = 2 * n
                g = g + k
                """),
            "110 0",
            False,
        ),
        (
            dedent("""\
                ! ordinary comment
                !$omp atomic
                g = g + n
                """),
            "105 0",
            False,
        ),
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


@pytest.mark.parametrize(
    ("use", "before", "after", "result", "reason"),
    [
        ("", "!$ integer :: g = 0", "", "5 0", "names g"),
        ("!$ use other, only: g", "", "", "5 0", "brings g from other"),
        ("", "!$ associate (g => h)", "!$ end associate", "5 0", "ASSOCIATE"),
        (
            "",
            dedent("""\
                !$ block
                !$ integer :: g = 0
                """),
            "!$ end block",
            "5 0",
            "BLOCK",
        ),
        ("!$ use omp_lib", "", "", "5 0", "sources do not show"),
        ("!$ use omp_lib, only: omp_get_thread_num", "", "", "5 0", None),
        ("", "!$ h = 4", "", "5 4", None),
    ],
)
def test_openmp_only_lines_around_call_check_names(
    tmp_path, use, before, after, result, reason
):
    source = dedent(f"""\
        module other
          integer :: g = 0
        end module
        module m
          implicit none
          integer :: g = 0, h = 0
        contains
          subroutine add(n)
            integer, intent(in) :: n
            g = g + n
          end subroutine
          subroutine step(n)
            {use}
            integer, intent(in) :: n
            {before}
            call add(n)
            {after}
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(
        tmp_path, source, MAIN, result, flags=("-fopenmp",)
    )
    if reason:
        assert "reason" in record
        assert reason in record["reason"]
        assert "OpenMP-only" in record["reason"]
    else:
        assert record.get("inlined")


def test_openmp_only_name_in_callers_host_hides_module_variable(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: g = 0, h = 0
        contains
          subroutine add(n)
            integer, intent(in) :: n
            g = g + n
          end subroutine
          subroutine step(n)
            integer, intent(in) :: n
            !$ integer :: g = 0
            call inner()
            !$ h = g
          contains
            subroutine inner()
              call add(n)
            end subroutine
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(
        tmp_path,
        source,
        MAIN,
        "5 0",
        callers=("m::step::inner",),
        flags=("-fopenmp",),
    )
    assert "reason" in record
    assert "host names g" in record["reason"]
    assert "OpenMP-only" in record["reason"]


@pytest.mark.parametrize(
    ("opening", "closing", "keep"),
    [
        ("!$ associate (g => h)", "!$ end associate", True),
        ("", "", False),
    ],
)
def test_unrequested_call_checks_only_scopes_outside_callee(
    tmp_path, opening, closing, keep
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: g = 0, h = 0, u(1,2) = 0
        contains
          subroutine step(n)
            integer, intent(in) :: n
            integer :: j
            !$ integer :: g = 5
            do j = 1, 2
              {opening}
                call add(u(:,j))
              {closing}
            end do
            h = sum(u)
          contains
            subroutine add(x)
              integer, intent(inout) :: x(:)
              x(1) = g
            end subroutine
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(
        tmp_path, source, MAIN, "0 10", inline=(), flags=("-fopenmp",)
    )
    if keep:
        assert "reason" in record
        assert "ASSOCIATE" in record["reason"]
        assert "OpenMP-only" in record["reason"]
    else:
        assert record.get("inlined")


def test_unrelated_openmp_line_leaves_refusal_unchanged(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: g = 0, h = 0
        contains
          subroutine other()
            !$ h = 4
          end subroutine
          subroutine add(n)
            integer, intent(in) :: n
            g = g + n
          end subroutine
          subroutine step(n)
            integer, intent(in) :: n
            integer :: g = 0
            call add(n)
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(
        tmp_path, source, MAIN, "5 0", flags=("-fopenmp",)
    )
    assert record.get("reason") == "the caller names g itself"
