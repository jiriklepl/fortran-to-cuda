"""
Resident preparation reports what it found at lines of the user's sources, not
of the copies it prepares from them.
"""

from pathlib import Path
from textwrap import dedent

from compiler.tests.resident_application_support import prepare_sources

# A loop that accumulates a maximum and also updates the array: no pass
# rewrites the reduction, and the nest stays on the host.
MIXED_REDUCTION = dedent("""\
    module m
    implicit none
    contains
    subroutine step(x)
      real(8), contiguous, intent(inout) :: x(:)
      real(8) :: s
      integer :: i
      s = 0
      !$omp parallel do reduction(max:s)
      do i = 1, size(x)
        s = max(s, abs(x(i)))
        x(i) = x(i) + 1
      end do
      !$omp end parallel do
      print *, s
    end subroutine
    end module
    """)


def _read_span(record) -> tuple[str, int, int]:
    """Read a record's file name and its first and last line."""
    return (
        Path(record["source"]).name,
        record["first_line"],
        record["last_line"],
    )


def test_rejected_nest_and_declined_reduction_name_original_lines(
    tmp_path: Path,
) -> None:
    prepared = prepare_sources(
        tmp_path, {"m.f90": MIXED_REDUCTION}, ("m::step",)
    ).project

    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["source"] == str(tmp_path / "m.f90")
    assert _read_span(rejected) == ("m.f90", 10, 13)
    (reduction,) = prepared["reductions"]
    assert (reduction["source"], reduction["line"]) == (
        str(tmp_path / "m.f90"),
        10,
    )
