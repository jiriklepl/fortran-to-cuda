"""Host access to inherited arrays through parent components."""

from textwrap import dedent, indent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)

SOURCE = dedent("""\
    module m
      implicit none
      type frame
        real(8), allocatable :: s(:,:)
      end type
      type, extends(frame) :: sframe
        integer :: q = 0
      end type
    contains
      subroutine step(a, d, n, total, action)
        integer, intent(in) :: n
        real(8), contiguous, intent(inout) :: a(:,:)
        class(sframe), intent(inout) :: d
        real(8), intent(out) :: total
        character(*), intent(in) :: action
        type(frame) :: o
        integer :: i, j
        do j = 1, n
          do i = 1, n
            d%s(i,j) = a(i,j) + 1
          end do
        end do
        select case (action)
        case ('parent')
          total = d%frame%s(1,1) + d%frame%s(n,n)
        case ('direct')
          total = d%s(1,1) + d%s(n,n)
        case ('associate')
          associate (f => d%frame)
            total = f%s(1,1)
          end associate
        case ('write', 'replace')
          if (action == 'write') then
            d%frame%s(1,1) = 7
          else
            o%s = a + 6
            d%frame = o
          end if
          do j = 1, n
            do i = 1, n
              d%s(i,j) = d%s(i,j) * 2
            end do
          end do
          total = d%s(1,1)
        end select
      end subroutine
    end module
    """)

MAIN = dedent("""\
    program main
      use m
      implicit none
      integer, parameter :: n = 64
      real(8) :: a(n,n), total
      type(sframe) :: d
      character(16) :: action
      call get_command_argument(1, action)
      a = 1
      allocate(d%s(n,n), source=-5d0)
      !$fort stay
      call step(a, d, n, total, action)
      !$fort end stay
      !$fort close
      print *, int(total)
    end program
    """)


@pytest.mark.cuda
def test_parent_component_reads_and_writes(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": SOURCE},
        {"main": MAIN},
        ("m::step",),
    )
    for action, expected, launches in [
        ("parent", 4, 1),
        ("direct", 4, 1),
        ("associate", 2, 1),
        ("write", 14, 2),
        ("replace", 14, 2),
    ]:
        output = check_queue_modes(
            binaries, "main", tmp_path, action, launches=launches
        )
        assert int(output) == expected, action


def prepare_parent(tmp_path, statement, *, outside=()):
    source = dedent(f"""\
        module m
          use iso_c_binding, only: c_loc
          implicit none
          type base
            real(8), allocatable :: b(:,:)
          end type
          type, extends(base) :: frame
            real(8), allocatable :: s(:,:)
          end type
          type, extends(frame) :: sframe
            real(8), allocatable :: extra(:,:)
          end type
          type link
            type(sframe), pointer :: p
          end type
        contains
          subroutine step(d, o, h, total)
            type(sframe), target :: d
            type(frame) :: o
            type(link) :: h
            real(8) :: total
            integer :: i
            allocate(d%b(64,1), d%s(64,1), d%extra(64,1))
            allocate(o%b(64,2), o%s(64,2), source=0d0)
            do i = 1, 64
              d%b(i,1) = 2
              d%s(i,1) = 3
              d%extra(i,1) = 4
              o%b(i,1) = 5
              o%s(i,1) = 6
            end do
{indent(statement, " " * 12)}
          end subroutine
          subroutine add(f, total)
            type(frame) :: f
            real(8) :: total
            total = f%s(1,1)
          end subroutine
        end module
        """)
    report, text = prepare_sources(
        tmp_path,
        {"m.f90": source},
        ("m::step",),
        outside_code=outside,
    ).select_source("m.f90")
    assert report["selection"]["entries"] == 1
    step = read_routine_text(text, "step")
    return step.rsplit("end do", 1)[-1], text


@pytest.mark.parametrize(
    "statement",
    [
        "call ext(d%frame)",
        "call ext(c_loc(d%frame))",
        dedent("""\
            associate (f => d%frame)
              call ext(c_loc(f))
            end associate"""),
    ],
)
def test_outside_code_can_write_parent_arrays(tmp_path, statement):
    host, _ = prepare_parent(tmp_path, statement, outside=("ext",))
    before = host.split("call ext")[0]
    assert before.count("resident%host_takes") == 2
    for name in ("s", "b"):
        assert f"resident%held(d%frame%{name})" in before
    assert "extra" not in host
    assert "resident%publish" not in host
    assert "resident%end_epoch" not in host


@pytest.mark.parametrize(
    "statement",
    ["call ext(d%frame)", "total = h%p%frame%s(1,1)"],
)
def test_unknown_parent_access_publishes(tmp_path, statement):
    host, _ = prepare_parent(tmp_path, statement)
    assert "resident%publish" in host.split(statement)[0]


def test_followed_routine_observes_parent(tmp_path):
    host, text = prepare_parent(tmp_path, "call add(d%frame, total)")
    assert "resident%publish" not in host
    assert "resident%end_epoch" not in host
    assert "resident%held(f%s)" in read_routine_text(text, "add")


@pytest.mark.parametrize(
    ("statement", "field"),
    [
        ("total = sum(d%frame%s(:,1))", "d%frame%s"),
        ("total = d%frame%s(1,1) + d%s(2,1)", "d%s"),
        ("total = d%frame%base%b(1,1)", "d%frame%base%b"),
    ],
)
def test_parent_read_uses_one_array(tmp_path, statement, field):
    host, _ = prepare_parent(tmp_path, statement)
    before = host.split(statement)[0]
    assert "resident%observe" in before
    assert before.count("resident%held(") == 1
    assert f"resident%held({field})" in before


@pytest.mark.parametrize(
    ("destination", "source"), [("d%frame", "o"), ("o", "d%frame")]
)
def test_parent_assignment_changes_shape(tmp_path, destination, source):
    statement = f"{destination} = {source}"
    host, _ = prepare_parent(tmp_path, statement)
    before, _ = host.split(statement)
    assert before.count("resident%observe") == 2
    for name in ("b", "s"):
        assert f"resident%held({source}%{name})" in before
        assert f"resident%release({destination}%{name})" in before
    assert "extra" not in host
    assert "resident%publish" not in host
    assert "resident%end_epoch" not in host
