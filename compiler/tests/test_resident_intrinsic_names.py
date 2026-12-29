"""Host access to arrays named like intrinsic functions."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)

ROUTINES = ("operations::fill", "operations::double_values")
SOURCE = dedent("""\
    module data
      implicit none
      real(8) :: all(64), range(64), size(64), maxval(64), w(64)
    end module

    module operations
      implicit none
    contains
      subroutine fill(x, n)
        integer, intent(in) :: n
        real(8), intent(out) :: x(n)
        integer :: i
        do i = 1, n
          x(i) = 2 + i
        end do
      end subroutine

      subroutine increment(x)
        real(8), intent(inout) :: x
        x = x + 1
      end subroutine

      subroutine double_values(x, n)
        integer, intent(in) :: n
        real(8), intent(inout) :: x(n)
        integer :: i
        do i = 1, n
          x(i) = x(i) * 2
        end do
      end subroutine
    end module
    """)


def _write_program(name="all", imported="use data", local=""):
    return dedent(f"""\
        program main
          use operations
          {imported}
          implicit none
          real(8) :: total
          {local}
          {name} = 1
          !$fort enter
          call fill({name}, 64)
          total = {name}(1)
          {name}(1) = 7
          call increment({name}(2))
          call double_values({name}, 64)
          !$fort leave
          print *, int(total), int({name}(1)), int({name}(2))
          !$fort close
        end program
        """)


@pytest.mark.cuda
def test_host_reads_and_writes_imported_array_named_all(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": SOURCE},
        {"main": _write_program()},
        ROUTINES,
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=2)
    assert output.split() == ["3", "14", "10"]


@pytest.mark.parametrize(
    ("name", "imported", "local"),
    [
        ("w", "use data", ""),
        ("all", "use data", ""),
        ("range", "use data", ""),
        ("size", "use data", ""),
        ("maxval", "use data", ""),
        ("all", "use data, only: all", ""),
        ("all", "use data, only: all => w", ""),
        ("w", "use data, only: w => all", ""),
        ("all", "", "real(8) :: all(64)"),
    ],
)
def test_host_access_follows_visible_array(tmp_path, name, imported, local):
    prepared, texts = prepare_sources(
        tmp_path,
        {"work.f90": SOURCE, "main.f90": _write_program(name, imported, local)},
        ROUTINES,
    )
    assert prepared["selection"]["entries"] == 2
    main = texts["main.f90"].lower()
    assert main.count(f"resident%held({name})") == 3
    assert main.count("resident%observe(") == 1
    assert main.count("resident%host_takes(") == 2


def test_imported_size_reads_subscript_array(tmp_path):
    program = dedent("""\
        program main
          use operations
          use data
          implicit none
          integer :: indices(2)
          integer :: total
          !$fort enter
          call fill(indices, 2)
          call fill(size, 64)
          total = sum(size(indices))
          !$fort leave
          print *, total
          !$fort close
        end program
        """)
    prepared, _ = prepare_sources(
        tmp_path,
        {"work.f90": SOURCE.replace("real(8)", "integer"), "main.f90": program},
        ROUTINES,
    )
    assert any(
        set(item["arrays"]) == {"indices", "size"} for item in prepared["audit"]
    )


def test_genuine_intrinsic_calls_respect_local_scope(tmp_path):
    program = dedent("""\
        program main
          use operations
          use data
          implicit none
          real(8) :: total
          !$fort enter
          call fill(w, 64)
          call fill(all, 64)
          call fill(size, 64)
          call fill(maxval, 64)
          block
            intrinsic size, maxval
            real(8) :: all
            total = size(w)
            total = maxval(w)
            all = 7
            total = all
          end block
          !$fort leave
          print *, total
          !$fort close
        end program
        """)
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": SOURCE, "main.f90": program}, ROUTINES
    )
    assert [(item["text"], item["arrays"]) for item in prepared["audit"]] == [
        ("total = MAXVAL(w)", ["w"])
    ]


def test_associate_name_hides_imported_array(tmp_path):
    program = dedent("""\
        program main
          use operations
          use data
          implicit none
          real(8) :: total
          !$fort enter
          call fill(all, 64)
          call fill(w, 64)
          associate (all => w(1:3))
            total = all(1)
          end associate
          !$fort leave
          print *, total
          !$fort close
        end program
        """)
    _, texts = prepare_sources(
        tmp_path, {"work.f90": SOURCE, "main.f90": program}, ROUTINES
    )
    body = texts["main.f90"].split("associate (all => w(1:3))")[1]
    assert "resident%held(w)" in body.split("total = all(1)")[0]
