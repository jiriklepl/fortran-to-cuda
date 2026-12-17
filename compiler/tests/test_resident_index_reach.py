"""
The index check tests each **Checked tuple** only in the iterations that reach
it, under the conditions of the IF statements and constructs around it, as the
nest tests them.
"""

from pathlib import Path

from compiler.tests.test_resident_index_reads import (
    prepare_source,
    read_entries,
)

# Only the first two iterations add, through index values of which there are
# two: the example of the issue.
FIRST_TWO = """module m
implicit none
contains
subroutine step(a, idx)
  real(8), intent(inout) :: a(:)
  integer, intent(inout) :: idx(:)
  integer :: i
  do i = 1, 4
    if (i <= 2) a(idx(i)) = a(idx(i)) + 1
  end do
end subroutine
end module
"""


def read_check(prepared):
    """Read the spliced source of the one prepared source."""
    (source,) = prepared["sources"]
    return Path(source["resident"]).read_text()


def test_tuple_is_checked_under_the_condition_that_reaches_it(tmp_path):
    prepared = prepare_source(tmp_path, FIRST_TWO, "m::step")
    (entry,) = read_entries(tmp_path)
    assert [
        (requirement["loops"], requirement["guards"], requirement["indices"])
        for requirement in entry["region"]["injective"]
    ] == [(["DO i = 1, 4"], [["i <= 2"]], ["idx(i)"])]

    # The bounds test reads idx(i) only where the condition holds.
    check = read_check(prepared)
    assert (
        check.index("DO i = 1, 4")
        < check.index("if (i <= 2) then")
        < check.index("if (any([idx(i)] < lbound(a))")
    )
