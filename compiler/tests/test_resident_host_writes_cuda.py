"""
A host statement that changes data that entries keep on the device, between
two calls of an entry: the values are the native program's.
"""

import pytest

from compiler.tests.test_resident_components import ASSOCIATING
from compiler.tests.test_resident_host_writes import (
    ASSIGNING,
    ASSIGNMENTS,
    ASSOCIATED_FIELDS,
    ASSOCIATED_INDICES,
    BUOYANT,
    BUOYANT_ENTRIES,
    ENTRIES,
    FIELD_WRITES,
    GASES,
    HANDED,
    HANDING,
    POINTED,
    REACHING,
    SCALAR_POINTERS,
    SHIFTING,
    SHIFTING_ENTRIES,
    TARGETS,
    UNNAMED_CALLS,
    WALLS,
    write_host_statement,
    write_host_writes,
)
from compiler.tests.test_resident_index_reads_cuda import (
    build_and_run,
    list_launches,
)

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("statement", REACHING.values(), ids=list(REACHING))
def test_field_set_by_called_routine_reaches_entry(tmp_path, statement):
    device, native = build_and_run(
        tmp_path, WALLS, write_host_writes(statement), *ENTRIES
    )
    assert "w(4), w(5):      9.0     8.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "statement", FIELD_WRITES.values(), ids=list(FIELD_WRITES)
)
def test_whole_field_set_by_host_statement_reaches_entry(tmp_path, statement):
    device, native = build_and_run(
        tmp_path, WALLS, write_host_writes(statement), *ENTRIES
    )
    assert "w(4), w(5):      9.0     8.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "statement", ASSOCIATED_FIELDS.values(), ids=list(ASSOCIATED_FIELDS)
)
def test_field_set_through_associate_name_reaches_entry(tmp_path, statement):
    device, native = build_and_run(
        tmp_path, WALLS, write_host_writes(statement), *ENTRIES
    )
    assert "w(4), w(5):      9.0     8.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "statement", ASSOCIATED_INDICES.values(), ids=list(ASSOCIATED_INDICES)
)
def test_index_array_set_through_associate_name_reaches_check(
    tmp_path, statement
):
    device, native = build_and_run(
        tmp_path, WALLS, write_host_writes(statement, "add_a"), *ENTRIES
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output

    # As for the call that sets the array: the second check finds that points
    # 4 and 5 add to one cell.
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


@pytest.mark.parametrize(
    "call", UNNAMED_CALLS.values(), ids=list(UNNAMED_CALLS)
)
def test_index_array_set_by_unnamed_call_reaches_check(tmp_path, call):
    device, native = build_and_run(
        tmp_path, WALLS, write_host_statement(call), *ENTRIES
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "assignment", ASSIGNMENTS.values(), ids=list(ASSIGNMENTS)
)
def test_index_array_set_by_defined_assignment_reaches_check(
    tmp_path, assignment
):
    device, native = build_and_run(
        tmp_path, ASSIGNING, write_host_statement(assignment), *ENTRIES
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "pointed", SCALAR_POINTERS.values(), ids=list(SCALAR_POINTERS)
)
def test_write_through_scalar_pointer_reaches_entry(tmp_path, pointed):
    device, native = build_and_run(
        tmp_path, TARGETS, write_host_statement(pointed), *ENTRIES
    )
    assert (
        "va(8), va(10):      3.0     1.0"
        if pointed.entry == "add_a"
        else "w(4), w(5):      9.0     8.0"
    ) in native.output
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


def test_write_through_pointer_reaches_entry(tmp_path):
    device, native = build_and_run(
        tmp_path, POINTED, SHIFTING, *SHIFTING_ENTRIES
    )
    assert native.output == "sum: 2000013000000\n"
    assert device.output == native.output


def test_field_written_through_dummy_reaches_host_loop(tmp_path):
    device, native = build_and_run(tmp_path, HANDED, HANDING, *SHIFTING_ENTRIES)
    assert native.output == "sum: 2000041000136\n"
    assert device.output == native.output


def test_field_read_by_host_loop_comes_from_entry(tmp_path):
    device, native = build_and_run(tmp_path, GASES, BUOYANT, *BUOYANT_ENTRIES)
    assert native.output.split() == ["9.00"] * 4
    assert device.output == native.output


def test_call_setting_index_array_keeps_its_access(tmp_path):
    device, native = build_and_run(
        tmp_path, WALLS, write_host_writes("call set_xis()", "add_a"), *ENTRIES
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output

    # The second check finds that points 4 and 5 add to one cell: that call
    # runs on the host.
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])
