"""
A **Nest** that may read a scalar it did not set in the same iteration stays on
the host, and the reason names the scalar, the statement that reads it and the
line of that statement in the user's sources.
"""

from pathlib import Path
from textwrap import dedent

from compiler.tests.resident_application_support import prepare_sources
from compiler.tests.test_resident_original_lines import MIXED_REDUCTION

# Each iteration reads the ``s`` that the one before left, the first one that
# of the statement before the loop.
RECURRENCE = dedent("""\
    module m
    implicit none
    contains
    subroutine step(x)
      real(8), contiguous, intent(inout) :: x(:)
      real(8) :: s
      integer :: i
      s = 0
      do i = 1, size(x)
        s = 0.5d0*s + x(i)
        x(i) = x(i) + 1
      end do
      print *, s
    end subroutine
    end module
    """)

INCOMING = (
    "an iteration would read a value it did not set, an earlier "
    "iteration's or the one from before the loop: "
)


def _prepare_rejected(directory: Path, source: str) -> list[dict]:
    """Prepare ``m::step`` of ``source`` and return its rejected nests."""
    prepared = prepare_sources(
        directory, {"m.f90": source}, ("m::step",), minimum_nests=0
    )
    return prepared.project["selection"]["rejected"]


def test_reason_names_scalar_and_statement_at_original_line(
    tmp_path: Path,
) -> None:
    (rejected,) = _prepare_rejected(tmp_path, RECURRENCE)

    assert rejected["reason"] == (
        f"{tmp_path / 'm.f90'}:10: {INCOMING}s in `s = 0.5D0 * s + x(i)`"
    )


def test_reason_adds_why_reduction_pass_declined_nest(
    tmp_path: Path,
) -> None:
    (rejected,) = _prepare_rejected(tmp_path, MIXED_REDUCTION)

    assert rejected["reason"] == (
        f"{tmp_path / 'm.f90'}:11: {INCOMING}s in `s = MAX(s, ABS(x(i)))`; "
        "the scalar reduction pass declined the nest: an assignment to an "
        "array element or a field"
    )
