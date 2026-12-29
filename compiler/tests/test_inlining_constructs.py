"""Names introduced by constructs keep their meaning during inlining."""

from textwrap import dedent

from compiler.tests.inlining_support import check_inlining


def test_associate_around_call_hides_module_variable(tmp_path):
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
            associate (g => h)
              call add(n)
            end associate
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use m
          call step(5)
          print *, g, h
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, "5 0")
    assert (
        record.get("reason") == "an ASSOCIATE construct around the call names g"
    )
