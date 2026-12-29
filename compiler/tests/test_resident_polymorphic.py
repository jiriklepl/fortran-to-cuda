"""Host access to polymorphic arrays and copies handed to Entries."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)

SOURCE = dedent("""\
    module work
      implicit none
      type cell
        real(8) :: x
      end type
    contains
      subroutine fill(x,n)
        integer :: n,i
        real(8) :: x(:)
        do i=1,n
          x(i) = 2+i
        end do
      end subroutine
      subroutine pack_values(x,n)
        integer :: n,i
        real(8), contiguous :: x(:)
        do i=1,n
          x(i) = 2+i
        end do
      end subroutine
      subroutine double(x,n)
        integer :: n,i
        real(8) :: x(:)
        do i=1,n
          x(i) = 2*x(i)
        end do
      end subroutine
      subroutine look(x,total)
        class(*) :: x(:)
        real(8) :: total
        select type (a => x)
        type is (real(8))
          total = a(1)
        end select
      end subroutine
      subroutine section(x,total)
        class(*) :: x(:)
        real(8) :: total
        select type (x)
        type is (real(8))
          total = sum(x(1:2))
        end select
      end subroutine
      subroutine change(x)
        class(*) :: x(:)
        select type (a => x)
        type is (real(8))
          a(1) = 7
        end select
      end subroutine
      subroutine through_pointer(w,total)
        real(8), target :: w(:)
        class(*), pointer :: p(:)
        real(8) :: total
        p => w
        call fill(w,64)
        select type (a => p)
        type is (real(8))
          total = a(1)
        end select
      end subroutine
      subroutine pass(x)
        class(*) :: x(:)
        select type (a => x)
        type is (real(8))
          call fill(a,64)
        end select
      end subroutine
      subroutine fill_and_read(x,total)
        class(*) :: x(:)
        real(8) :: total
        select type (a => x)
        type is (real(8))
          call fill(a,64)
          total = a(1)
        end select
      end subroutine
      subroutine stride(x)
        real(8) :: a(32)
        class(*) :: x(:)
        select type (a => x)
        type is (real(8))
          call pack_values(a,32)
        end select
      end subroutine
      subroutine field(total)
        class(cell), allocatable :: poly(:)
        real(8) :: total
        allocate(cell :: poly(64))
        poly%x = -3
        call pack_values(poly%x,64)
        total = poly(1)%x+poly(2)%x
      end subroutine
      subroutine run(w)
        real(8) :: w(64), total
        call fill(w,64)
        call look(w,total)
        print *, int(total)
        w(1) = -5
        call fill(w,64)
        call section(w,total)
        print *, int(total)
        w(1) = -5
        call fill(w,64)
        call change(w)
        call double(w,64)
        print *, int(w(1)+w(2))
        w(1) = -5
        call through_pointer(w,total)
        print *, int(total)
        w(1) = -5
        call fill_and_read(w,total)
        print *, int(total)
        w(1) = -5
        call pass(w)
        print *, int(w(1))
        w(3) = -5
        call stride(w(1:64:2))
        print *, int(w(3))
      end subroutine
    end module
    """)

MAIN = dedent("""\
    program main
      use work
      implicit none
      real(8) :: w(64), total
      w = -5
      !$fort enter
      call run(w)
      !$fort leave
      !$fort enter
      call field(total)
      !$fort leave
      print *, int(total)
      !$fort close
    end program
    """)

ROUTINES = ("work::*",)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("polymorphic")
    return prepare_sources(tmp_path, {"work.f90": SOURCE}, ROUTINES).texts[
        "work.f90"
    ]


def test_select_type_publishes_values_at_host_use(prepared):
    for routine in ("look", "section", "change", "through_pointer"):
        before, after = read_routine_text(prepared, routine).split(
            "type is (real(8))"
        )
        assert "resident%publish" not in before
        assert "resident%publish" in after


def test_select_type_hands_stable_target_to_entry(prepared):
    assert "resident%" not in read_routine_text(prepared, "pass")
    before, after = read_routine_text(prepared, "fill_and_read").split(
        "call fill(a,64)"
    )
    assert "resident%" not in before
    assert "resident%publish" in after.split("total = a(1)")[0]


def test_stay_ends_before_polymorphic_copy(prepared):
    for routine, actual in (("stride", "a,32"), ("field", "poly%x,64")):
        before, _ = read_routine_text(prepared, routine).split(
            f"call pack_values({actual})"
        )
        assert "resident%end_epoch" in before


@pytest.mark.cuda
def test_polymorphic_reads_writes_and_copies(tmp_path, resident_builder):
    project, _ = prepare_sources(
        tmp_path,
        {"work.f90": SOURCE, "main.f90": MAIN},
        ROUTINES,
        fortran=resident_builder.get_fortran(),
    )
    binaries = resident_builder(
        project,
        tmp_path / "built",
        programs={"poly": tmp_path / "main.f90"},
        name="poly",
    )
    output = check_queue_modes(binaries, "poly", tmp_path, launches=7)
    assert output.split() == ["3", "7", "22", "3", "3", "3", "4", "7"]
