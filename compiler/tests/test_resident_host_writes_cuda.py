"""
A host statement that changes data that entries keep on the device, between
two calls of an entry: the values are the native program's.
"""

import pytest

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
def test_change_of_field_reaches_entry(tmp_path, host):
    device, native = build_and_run(
        tmp_path, host.module, write_host_writes(host), *ENTRIES
    )
    assert "w(4), w(5):      9.0     8.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "host", INDEX_CHANGES.values(), ids=list(INDEX_CHANGES)
)
def test_change_of_index_array_reaches_check(tmp_path, host):
    device, native = build_and_run(
        tmp_path, host.module, write_host_writes(host), *ENTRIES
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output

    # The second check finds that points 4 and 5 add to one cell: that call
    # runs on the host.
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


def test_call_setting_index_array_keeps_its_access(tmp_path):
    device, native = build_and_run(
        tmp_path,
        WALLS,
        write_host_writes(write_single("call set_xis()", "add_a")),
        *ENTRIES,
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


def test_write_through_pointer_reaches_entry(tmp_path):
    device, native = build_and_run(
        tmp_path, POINTED, SHIFTING, *SHIFTING_ENTRIES
    )
    assert native.output == "sum: 2000013000000\n"
    assert device.output == native.output


def test_field_written_through_dummy_reaches_host_loop(tmp_path):
    device, native = build_and_run(tmp_path, HANDED, HANDING, *HANDED_ENTRIES)
    assert native.output == "sum: 2000041000136\n"
    assert device.output == native.output


def test_field_read_by_host_loop_comes_from_entry(tmp_path):
    device, native = build_and_run(tmp_path, GASES, BUOYANT, *BUOYANT_ENTRIES)
    assert native.output.split() == ["9.00"] * 4
    assert device.output == native.output


# Allocatable arrays, which an associate name of each stands for.
ALLOCATED_ASSOCIATING = """program associating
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
"""


def test_associate_names_of_allocatable_arrays_keep_native_values(tmp_path):
    module = ASSOCIATING.replace(
        "real :: a(10), b(10)", "real, allocatable :: a(:), b(:)"
    )
    device, native = build_and_run(
        tmp_path, module, ALLOCATED_ASSOCIATING, "m::s"
    )
    assert device.output == native.output
