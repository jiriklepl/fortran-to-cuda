"""
A host statement that changes data that entries keep on the device, between
two calls of an entry: the values are the native program's.
"""

from textwrap import dedent

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    count_build_jobs,
    require_cuda_toolchain,
)
from compiler.tests.test_resident_components import ASSOCIATING
from compiler.tests.test_resident_host_writes import (
    BUOYANT,
    BUOYANT_ENTRIES,
    CHANGES,
    ENTRIES,
    GASES,
    HANDED,
    HANDED_ENTRIES,
    HANDING,
    POINTED,
    SHIFTING,
    SHIFTING_ENTRIES,
    WALLS,
    write_host_writes,
    write_single,
)
from compiler.tests.test_resident_index_reads_cuda import (
    build_and_run,
    list_launches,
    run_program,
)

pytestmark = pytest.mark.cuda


# The host statements that change what ``read_f`` reads, and those that change
# the index array of ``add_a``.
FIELD_CHANGES, INDEX_CHANGES = (
    {name: host for name, host in CHANGES.items() if host.entry == entry}
    for entry in ("read_f", "add_a")
)


@pytest.mark.parametrize(
    "host", FIELD_CHANGES.values(), ids=list(FIELD_CHANGES)
)
def test_change_of_field_reaches_entry(tmp_path, host, build_cache):
    device, native = build_and_run(
        tmp_path, build_cache, host.module, write_host_writes(host), *ENTRIES
    )
    assert "w(4), w(5):      9.0     8.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "host", INDEX_CHANGES.values(), ids=list(INDEX_CHANGES)
)
def test_change_of_index_array_reaches_check(tmp_path, host, build_cache):
    device, native = build_and_run(
        tmp_path, build_cache, host.module, write_host_writes(host), *ENTRIES
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output

    # The second check finds that points 4 and 5 add to one cell: that call
    # runs on the host.
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


def test_call_setting_index_array_keeps_its_access(tmp_path, build_cache):
    device, native = build_and_run(
        tmp_path,
        build_cache,
        WALLS,
        write_host_writes(write_single("call set_xis()", "add_a")),
        *ENTRIES,
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


def test_write_through_pointer_reaches_entry(tmp_path, build_cache):
    device, native = build_and_run(
        tmp_path, build_cache, POINTED, SHIFTING, *SHIFTING_ENTRIES
    )
    assert native.output == "sum: 2000013000000\n"
    assert device.output == native.output


def test_field_written_through_dummy_reaches_host_loop(tmp_path, build_cache):
    device, native = build_and_run(
        tmp_path, build_cache, HANDED, HANDING, *HANDED_ENTRIES
    )
    assert native.output == "sum: 2000041000136\n"
    assert device.output == native.output


def test_field_read_by_host_loop_comes_from_entry(tmp_path, build_cache):
    device, native = build_and_run(
        tmp_path, build_cache, GASES, BUOYANT, *BUOYANT_ENTRIES
    )
    assert native.output.split() == ["9.00"] * 4
    assert device.output == native.output


# Allocatable arrays, which an associate name of each stands for.
ALLOCATED_ASSOCIATING = dedent("""\
    program associating
    use m
    implicit none
    integer :: i
    allocate(a(10), b(10))
    a = [(real(i), i = 1, 10)]
    b = [(real(10 * i), i = 1, 10)]
    !$fort enter
    call s(10)
    call s(10)
    !$fort leave
    print '(10f8.1)', a
    print '(10f8.1)', b
    !$fort close
    end program
    """)


def test_associate_names_of_allocatable_arrays_keep_native_values(
    tmp_path, build_cache
):
    module = ASSOCIATING.replace(
        "real :: a(10), b(10)", "real, allocatable :: a(:), b(:)"
    )
    device, native = build_and_run(
        tmp_path, build_cache, module, ALLOCATED_ASSOCIATING, "m::s"
    )
    assert device.output == native.output


# A function of another module than the nest that calls it reads the element
# field ``points%dist``, which the entry ``scale`` writes: an element version
# of it is called with the element's index in place of ``points(i)``.
# The STOP keeps the nest of ``sample`` on the host.
VERSIONED = {
    "data.f90": dedent("""\
        module data
        implicit none
        type point
          integer :: xi
          real(8) :: dist
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:), w(:)
        end module
        """),
    "shapes.f90": dedent("""\
        module shapes
        use data
        implicit none
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:)
          real(8) :: r
          r = p%dist * f(p%xi)
        end function
        end module
        """),
    "user.f90": dedent("""\
        module user
        use data
        use shapes, only: weighted
        implicit none
        contains
        subroutine scale()
          integer :: i
          do i = 1, size(points)
            points(i)%dist = points(i)%dist * 2
          end do
        end subroutine
        subroutine sample()
          integer :: i
          do i = 1, size(points)
            w(i) = weighted(points(i), u)
            if (w(i) < 0) stop 'neg'
          end do
        end subroutine
        end module
        """),
    "main.f90": dedent("""\
        program main
        use data
        use user
        implicit none
        integer :: n
        allocate(points(50), u(50), w(50))
        do n = 1, 50
          points(n) = point(51 - n, 0.5d0 * n)
          u(n) = n
        end do
        !$fort enter
        do n = 1, 3
          call scale()
          call sample()
        end do
        !$fort leave
        print '(es25.17)', sum(w)
        !$fort close
        end program
        """),
}


def test_field_read_through_element_version_of_other_module_is_current(
    tmp_path,
    build_cache,
):
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    sources = []
    for name, text in VERSIONED.items():
        sources.append(tmp_path / name)
        sources[-1].write_text(text)
    prepared = prepare(
        ResidentProject(
            tuple(sources), Selection(("user::scale", "user::sample"))
        ),
        tmp_path / "prepared",
        fortran=fortran,
    )
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": sources[-1]},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=count_build_jobs(),
        cache=build_cache,
    )

    # Before the nest of ``sample`` the host reads the field the entry wrote.
    device = run_program(binaries["main"], FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["main-native"])
    assert float(native.output) == pytest.approx(8.84e4, rel=1e-3)
    assert device.output == native.output
