"""
Resident preparation reports what it found at lines of the user's sources, not
of the copies it prepares from them.
"""

import re
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.resident.project import Assumption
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


def _list_named_files(value) -> list[str]:
    """
    List what a report, or a part of it, names as a file: each ``source`` of a
    record, and each reason, which may begin with a file and line.
    """
    if isinstance(value, list):
        return [name for item in value for name in _list_named_files(item)]
    if not isinstance(value, dict):
        return []
    named = [
        str(found)
        for key, found in value.items()
        if key in {"source", "reason"}
    ]
    named += [str(reason) for reason in value.get("inside", ())]
    return named + [
        name
        for key, found in value.items()
        if key not in {"sources", "entries"}
        for name in _list_named_files(found)
    ]


def _assert_names_no_prepared_file(prepared, directory: Path) -> None:
    """No record or reason names a file the preparation wrote."""
    copies = str(directory / "prepared")
    assert [
        name for name in _list_named_files(prepared) if copies in name
    ] == []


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
    _assert_names_no_prepared_file(prepared, tmp_path)


def test_reduction_alone_names_its_loop_line(tmp_path: Path) -> None:
    source = MIXED_REDUCTION.replace("    x(i) = x(i) + 1\n", "")
    assert source != MIXED_REDUCTION
    prepared = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))

    (reduction,) = prepared.project["reductions"]
    assert (Path(reduction["source"]).name, reduction["line"]) == ("m.f90", 10)
    _assert_names_no_prepared_file(prepared.project, tmp_path)


def test_nests_stand_at_lines_of_their_files_around_includes(tmp_path: Path):
    # Each nest reads what the iteration before wrote: it stays on the host.
    (tmp_path / "sizes.h").write_text(
        dedent("""\
            integer, parameter :: a = 1
            integer, parameter :: b = 2
            integer, parameter :: c = 3
            """)
    )
    (tmp_path / "shift.h").write_text(
        dedent("""\
            subroutine shift(y)
              real(8), intent(inout) :: y(:)
              integer :: i
              do i = 2, size(y)
                y(i) = y(i - 1) * b
              end do
            end subroutine
            """)
    )
    source = dedent("""\
        module m
        implicit none
        #include "sizes.h"
        contains
        subroutine step(x)
          real(8), intent(inout) :: x(:)
          integer :: i
          do i = 2, size(x)
            x(i) = x(i - 1) + a
          end do
        end subroutine
        #include "shift.h"
        end module
        """)
    prepared = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::step", "m::shift")
    ).project

    assert sorted(
        _read_span(item) for item in prepared["selection"]["rejected"]
    ) == [("m.f90", 8, 10), ("shift.h", 4, 6)]
    _assert_names_no_prepared_file(prepared, tmp_path)


def test_lines_that_preprocessor_removes_leave_nest_at_its_line(
    tmp_path: Path,
):
    source = dedent("""\
        module m
        implicit none
        #define SCALE 2
        contains
        subroutine step(x)
          real(8), intent(inout) :: x(:)
          integer :: i
        #ifdef UNUSED
          x = 0
          x = 1
        #endif
          do i = 2, size(x)
            x(i) = x(i - 1) * SCALE
          end do
        end subroutine
        end module
        """)
    prepared = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    (rejected,) = prepared.project["selection"]["rejected"]
    assert _read_span(rejected) == ("m.f90", 12, 14)
    _assert_names_no_prepared_file(prepared.project, tmp_path)


def test_statements_of_shared_line_keep_it_and_lines_after_it(
    tmp_path: Path,
):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x, y)
          real(8), intent(inout) :: x(:), y(:)
          integer :: i
          real(8) :: a, b
          a = 1; b = 2; y = a
          do i = 2, size(x)
            x(i) = x(i - 1) + a + b
          end do
        end subroutine
        end module
        """)
    prepared = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    project = prepared.project

    (rejected,) = project["selection"]["rejected"]
    assert _read_span(rejected) == ("m.f90", 9, 11)
    assert [
        (Path(item["source"]).name, item["line"])
        for item in project["array_statements"]
    ] == [("m.f90", 8)]
    _assert_names_no_prepared_file(project, tmp_path)


def test_nest_after_compiled_reduction_keeps_its_lines(tmp_path: Path):
    source = dedent("""\
        module r
        implicit none
        contains
        subroutine step(x, y)
          real(8), intent(inout) :: x(:), y(:)
          real(8) :: s
          integer :: i
          s = 0
          !$omp parallel do reduction(+:s)
          do i = 1, size(x)
            s = s + x(i)
          end do
          !$omp end parallel do
          do i = 2, size(y)
            y(i) = y(i - 1) + s
          end do
          print *, s
        end subroutine
        end module
        """)
    project = prepare_sources(tmp_path, {"r.f90": source}, ("r::step",)).project

    (reduction,) = project["reductions"]
    assert (Path(reduction["source"]).name, reduction["line"]) == ("r.f90", 10)
    assert reduction["compiled"] is True
    (rejected,) = project["selection"]["rejected"]
    assert _read_span(rejected) == ("r.f90", 14, 16)
    _assert_names_no_prepared_file(project, tmp_path)


@pytest.mark.parametrize("folder", ["plain", "with blank"])
def test_error_in_inlined_helper_names_its_line_and_call(
    tmp_path: Path, folder: str
):
    tmp_path = tmp_path / folder
    source = dedent("""\
        module h
        implicit none
        contains
        subroutine bump(v)
          real(8), intent(inout) :: v
          integer :: k
          v = v + 1; k = 2
          v = v * missing
        end subroutine
        subroutine step(x)
          real(8), intent(inout) :: x(:)
          integer :: i
          do i = 1, size(x)
            call bump(x(i))
          end do
        end subroutine
        end module
        """)
    project = prepare_sources(tmp_path, {"h.f90": source}, ("h::step",)).project

    (rejected,) = project["selection"]["rejected"]
    path = tmp_path / "h.f90"
    assert _read_span(rejected) == ("h.f90", 13, 15)
    assert rejected["reason"] == (
        f"{path}:8 (inlined through step at {path}:14 -> bump): "
        "unknown or undeclared variable missing"
    )


def test_nest_written_for_array_assignment_names_assignment_line(
    tmp_path: Path,
):
    # A 64-bit integer is not a type the entries take: the nest written for
    # the second assignment stays on the host, and the audit finds it.
    source = dedent("""\
        module sums
        integer :: n
        integer(8) :: wide
        contains
        subroutine step(a, b)
        real(8), contiguous, intent(inout) :: a(:), b(:)
        integer :: i
        do i = 1, n
        a(i) = a(i) + 1
        enddo
        b = a
        a = a * wide
        end subroutine
        end module
        """)
    project = prepare_sources(
        tmp_path, {"sums.f90": source}, ("sums::step",)
    ).project

    copy, scaled = project["array_statements"]
    assert (copy["line"], scaled["line"], scaled["lowered"]) == (11, 12, False)
    (finding,) = project["audit"]
    assert _read_span(finding) == ("sums.f90", 12, 12)
    _assert_names_no_prepared_file(project, tmp_path)


def test_nest_written_for_assignment_before_another_keeps_its_line(
    tmp_path: Path,
):
    source = dedent("""\
        module sums
        integer(8) :: wide
        contains
        subroutine step(a, b)
        real(8), contiguous, intent(inout) :: a(:), b(:)
        a = a * wide
        b = a
        end subroutine
        end module
        """)
    project = prepare_sources(
        tmp_path, {"sums.f90": source}, ("sums::step",)
    ).project

    assert [
        (item["line"], item.get("lowered"))
        for item in project["array_statements"]
    ] == [(6, False), (7, True)]
    (finding,) = project["audit"]
    assert _read_span(finding) == ("sums.f90", 6, 6)


def test_reduction_whose_parts_do_not_compile_stays_at_its_lines(
    tmp_path: Path,
):
    # A 64-bit integer is not a type the entries take: the sums in parts do not
    # compile, and the original nest is rejected.
    source = dedent("""\
        module m
        implicit none
        integer(8) :: wide
        contains
        subroutine step(x, y)
          real(8), contiguous, intent(inout) :: x(:), y(:)
          real(8) :: s
          integer :: i
          s = 0
          !$omp parallel do reduction(+:s)
          do i = 1, size(x)
            s = s + x(i) * wide
          end do
          !$omp end parallel do
          y = y + s
          print *, s
        end subroutine
        end module
        """)
    project = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",)).project

    (reduction,) = project["reductions"]
    assert (reduction["line"], reduction["compiled"]) == (11, False)
    assert [_read_span(item) for item in project["selection"]["rejected"]] == [
        ("m.f90", 11, 13)
    ]
    _assert_names_no_prepared_file(project, tmp_path)


# A nest that reads the lists of points through a routine of another source:
# gathering it changes that source before the nest there is gathered.
GATHERING = dedent("""\
    module user
    use walls
    implicit none
    contains
    subroutine interpolate()
      integer :: i
      do i = 1, size(points)
        w(i) = interp(i)
      end do
    end subroutine
    end module
    """)
# The routine that the nest above calls, and a nest of its own beside it.
WALLS = dedent("""\
    module walls
    implicit none
    type stencil_point
      integer :: xi
      real(8) :: coef
    end type
    type point
      integer :: n
      type(stencil_point), allocatable :: ip(:)
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: u(:), w(:)
    contains
    pure real(8) function interp(p) result(s)
      integer, intent(in) :: p
      integer :: j
      s = 0
      do j = 1, points(p)%n
        s = s + points(p)%ip(j)%coef * u(points(p)%ip(j)%xi)
      end do
    end function
    subroutine local()
      integer :: i, j
      real(8) :: s
      do i = 1, size(points)
        s = 0
        do j = 1, points(i)%n
          s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
        end do
        w(i) = s
      end do
    end subroutine
    end module
    """)


def test_gathers_name_lines_of_sources_another_gather_changed(
    tmp_path: Path,
):
    project = prepare_sources(
        tmp_path,
        {"user.f90": GATHERING, "walls.f90": WALLS},
        ("user::interpolate", "walls::local"),
    ).project

    assert sorted(
        (Path(item["source"]).name, item["line"])
        for item in project["gathered_lists"]
    ) == [("user.f90", 7), ("walls.f90", 25)]
    _assert_names_no_prepared_file(project, tmp_path)


def test_malformed_directive_names_original_line(tmp_path: Path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x)
          real(8), intent(inout) :: x(:)
          integer :: i
          do i = 1, size(x)
            x(i) = x(i) + 1
          end do
          !$fort sync
        end subroutine
        end module
        """)
    place = f"line 10 of {tmp_path / 'm.f90'}"
    with pytest.raises(
        ValueError,
        match=re.escape(f"Unknown residency directive on {place}: sync"),
    ):
        prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))


def test_nest_of_specialization_names_lines_it_copies(tmp_path: Path):
    source = dedent("""\
        module m
        implicit none
        integer, parameter :: periodic = 1
        contains
        subroutine step(u, n, bc)
          real(8), intent(inout) :: u(0:)
          integer, intent(in) :: n, bc
          integer :: i
          if (bc == periodic) then
            u(0) = u(n)
          else
            u(0) = 0
          end if
          do i = 2, n
            u(i) = u(i - 1) + 1
          end do
        end subroutine
        end module
        """)
    assumption = Assumption(("m::step",), ("bc == periodic",))
    project = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::step",), assumptions=(assumption,)
    ).project

    # The nest stands in the body and in its specialization.
    assert [_read_span(item) for item in project["selection"]["rejected"]] == [
        ("m.f90", 14, 16)
    ] * 2
    _assert_names_no_prepared_file(project, tmp_path)


def test_nest_of_pruned_copy_names_lines_it_copies(tmp_path: Path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine scale(x, f)
          real(8), intent(inout) :: x(:)
          real(8), optional, intent(in) :: f
          integer :: i
          do i = 2, size(x)
            x(i) = x(i - 1) + 1
          end do
          if (present(f)) x = x * f
        end subroutine
        subroutine run(x)
          real(8), intent(inout) :: x(:)
          call scale(x)
        end subroutine
        end module
        """)
    project = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::run", "m::scale")
    ).project

    assert [
        (item["routine"], *_read_span(item))
        for item in project["selection"]["rejected"]
    ] == [
        ("m::scale", "m.f90", 8, 10),
        ("m::scale_fort_1", "m.f90", 8, 10),
    ]


def test_nest_of_included_file_is_alternative_of_lines_around_include(
    tmp_path: Path,
):
    (tmp_path / "nest.h").write_text(
        dedent("""\
            do i = 2, size(x)
              x(i) = x(i - 1) + 1
            end do
            """)
    )
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x, y)
          real(8), intent(inout) :: x(:), y(:)
          integer :: i
          y = 0
        #include "nest.h"
          do i = 2, size(y)
            y(i) = y(i - 1) + 1
          end do
        end subroutine
        end module
        """)
    project = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",)).project

    # The nests were one entry first, from ``y = 0`` to the last END DO; each
    # rejection is an alternative of it, in the file that holds it.
    rejected = project["selection"]["rejected"]
    assert [
        (
            *_read_span(item),
            [
                (
                    Path(span["source"]).name,
                    span["first_line"],
                    span["last_line"],
                )
                for span in item.get("alternative_of", ())
            ],
        )
        for item in rejected
    ] == [
        ("nest.h", 1, 3, [("m.f90", 7, 11)]),
        ("m.f90", 9, 11, [("m.f90", 7, 11)]),
    ]
