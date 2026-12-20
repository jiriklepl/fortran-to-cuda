"""Entry selection and Helper discovery."""

from textwrap import dedent

import pytest

from compiler.driver.pipeline import prepare_function
from compiler.frontend import lower_file
from compiler.ir import CompilationError


def write_module(tmp_path, routines, specification=""):
    path = tmp_path / "ordinary.f90"
    path.write_text(f"""\
module ordinary
{specification}
implicit none
contains
{routines}
end module
""")
    return path


def test_unmarked_helpers_are_inlined_and_unrelated_io_is_lazy(tmp_path):
    source = write_module(
        tmp_path,
        dedent("""
            subroutine helper(a,n)
            real(8),intent(inout)::a(:)
            integer,intent(in)::n
            integer::i
            do i=1,n
            a(i)=a(i)+1.0_8
            enddo
            end subroutine
            subroutine advance(a,n)
            real(8),intent(inout)::a(:)
            integer,intent(in)::n
            call helper(a,n)
            end subroutine
            subroutine log_state
            print *, 'logging is native Fortran'
            end subroutine
            """),
    )
    function, plan = prepare_function(lower_file(source, "advance"))
    assert len(plan.regions) == 1
    assert function.body.statements[0].location.inlined_through_chain


def test_module_qualification_disambiguates_same_named_entries(tmp_path):
    path = tmp_path / "modules.f90"
    path.write_text(
        "\n".join(
            dedent(f"""\
                module {module}
                contains
                subroutine entry
                end subroutine
                end module""")
            for module in ("left", "right")
        )
    )
    with pytest.raises(CompilationError, match="ambiguous"):
        lower_file(path, "entry")
    assert lower_file(path, "RIGHT::ENTRY").module == "right"
