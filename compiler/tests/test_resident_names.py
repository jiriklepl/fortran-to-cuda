"""
What a name means in a procedure: what the innermost scope that declares it,
writes a procedure of that name or brings it by a USE statement says.
"""

from compiler.frontend.syntax import parse_fortran
from compiler.resident.names import Modules, Names
from compiler.resident.procedures import list_procedures

# A module of a function and of an array that another name may reach.
COUNTERS = """module counters
implicit none
real(8), target :: weights(10)
contains
real(8) function tick(i)
integer, intent(in) :: i
tick = i
end function
end module
"""

HOST = """module host
implicit none
real(8) :: tick(10), weights(10), level, scale
contains
subroutine s()
use counters, only: tick
use counters
real(8) :: x
x = level() + scale
contains
real(8) function level()
level = 1
end function
end subroutine
end module
"""


def test_a_name_means_what_the_innermost_scope_that_holds_it_says():
    scope = next(
        procedure
        for procedure in list_procedures(parse_fortran(HOST))
        if procedure.qualified == "host::s"
    )
    names = Names(scope, Modules(HOST, [COUNTERS]))

    # The procedure's USE statements bring the function tick and the array
    # weights of counters, which hide the host's arrays of those names.
    assert names.locate("tick") is None
    weights = names.locate("weights")
    assert weights is not None
    assert weights[0] == "counters"
    assert "target" in weights[1].attributes

    # A function written in the procedure hides the host's variable.
    assert names.locate("level") is None

    # What no scope nearer holds is the host's, and the procedure's own is its.
    assert names.locate("scale") is not None
    assert names.locate("scale")[0] is None
    assert names.locate("x") is not None
