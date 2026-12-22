"""
A **Nest** that may read a scalar it did not set in the same iteration stays on
the host, and the reason names the scalar, the statement that reads it and the
line of that statement in the user's sources.
"""

from pathlib import Path
from textwrap import dedent

from compiler.resident.yields import collect_reasons, compare, compute_yield
from compiler.tests.resident_application_support import prepare_sources
from compiler.tests.test_resident_original_lines import MIXED_REDUCTION

# Each iteration reads the ``s`` that the one before left; the first reads
# that of the statement before the loop.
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


def test_reason_names_renamed_scalar(tmp_path: Path) -> None:
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x)
          real(8), contiguous, intent(inout) :: x(:)
          real(8) :: err
          integer :: i
          err = 0
          do i = 1, size(x)
            err = 0.5d0*err + x(i)
            x(i) = x(i) + 1
          end do
          print *, err
        end subroutine
        end module
        """)

    (rejected,) = _prepare_rejected(tmp_path, source)

    assert rejected["reason"] == (
        f"{tmp_path / 'm.f90'}:10: {INCOMING}err in `err = 0.5D0 * err + x(i)`"
    )


# Two recurrences: ``t`` read first, on line 11, and ``s`` on line 12.
TWO_RECURRENCES = dedent("""\
    module m
    implicit none
    contains
    subroutine step(x)
      real(8), contiguous, intent(inout) :: x(:)
      real(8) :: s, t
      integer :: i
      s = 0
      t = 0
      do i = 1, size(x)
        t = 0.25d0*t + x(i)
        s = 0.5d0*s + x(i)
        x(i) = x(i) + 1
      end do
      print *, s, t
    end subroutine
    end module
    """)


def test_reason_names_every_scalar_in_name_order(tmp_path: Path) -> None:
    # Two runs name them alike.
    (first,) = _prepare_rejected(tmp_path / "first", TWO_RECURRENCES)
    (second,) = _prepare_rejected(tmp_path / "second", TWO_RECURRENCES)

    # The location is that of the first scalar named.
    expected = (
        f"{INCOMING}s in `s = 0.5D0 * s + x(i)`, t in `t = 0.25D0 * t + x(i)`"
    )
    assert first["reason"] == f"{tmp_path / 'first' / 'm.f90'}:12: {expected}"
    assert second["reason"] == f"{tmp_path / 'second' / 'm.f90'}:12: {expected}"


# Each iteration sets ``s`` before it reads it.
SET_BEFORE_READ = dedent("""\
    module m
    implicit none
    contains
    subroutine step(x)
      real(8), contiguous, intent(inout) :: x(:)
      real(8) :: s
      integer :: i
      s = 0
      do i = 1, size(x)
        s = x(i)
        x(i) = 0.5d0*s
      end do
    end subroutine
    end module
    """)


def test_scalar_set_before_read_compiles(tmp_path: Path) -> None:
    prepared = prepare_sources(
        tmp_path, {"m.f90": SET_BEFORE_READ}, ("m::step",), minimum_nests=0
    )

    selection = prepared.project["selection"]
    assert (selection["entries"], selection["rejected"]) == (1, [])


def test_scalar_set_before_read_and_read_after_loop_stays(
    tmp_path: Path,
) -> None:
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x)
          real(8), contiguous, intent(inout) :: x(:)
          real(8) :: s
          integer :: i
          s = 0
          do i = 1, size(x)
            s = x(i)
            x(i) = 0.5d0*s
          end do
          print *, s
        end subroutine
        end module
        """)

    (rejected,) = _prepare_rejected(tmp_path, source)

    assert rejected["reason"] == (
        "inline loop-written scalar is live after the entry nests"
    )


# The **Helper** ``add`` reads the ``s`` that the loop hands it.
HELPER_READS = dedent("""\
    module m
    implicit none
    contains
    subroutine add(total, value)
      real(8), intent(inout) :: total
      real(8), intent(in) :: value
      total = 0.5d0*total + value
    end subroutine
    subroutine step(x)
      real(8), contiguous, intent(inout) :: x(:)
      real(8) :: s
      integer :: i
      s = 0
      do i = 1, size(x)
        call add(s, x(i))
        x(i) = x(i) + 1
      end do
      print *, s
    end subroutine
    end module
    """)


def test_reason_names_call_of_helper_that_reads_scalar(tmp_path: Path) -> None:
    (rejected,) = _prepare_rejected(tmp_path, HELPER_READS)

    assert rejected["reason"] == (
        f"{tmp_path / 'm.f90'}:15: {INCOMING}s in `CALL add(s, x(i))`"
    )


def test_yields_comparison_lists_reason_without_file(tmp_path: Path) -> None:
    prepared = prepare_sources(
        tmp_path, {"m.f90": RECURRENCE}, ("m::step",), minimum_nests=0
    ).project
    summary = prepared["selection"]
    before = compute_yield({}, {"rejected": []}, [])
    found = compute_yield({}, summary, prepared["audit"])

    comparison = compare(before, found, collect_reasons(summary))

    reason = f"{INCOMING}s in `s = 0.5D0 * s + x(i)`"
    assert comparison.worse == [
        f"step: 1 loop nests stay on the host, 0 before ({reason})"
    ]
    assert comparison.host_nests == [f"m::step:\n    now: lines 9-12: {reason}"]
