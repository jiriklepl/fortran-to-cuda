"""
A host statement that changes data that entries keep on the device, between
two calls of an entry: the values are the native program's.
"""

import pytest

from compiler.tests.test_resident_host_writes import (
    BUOYANT,
    BUOYANT_ENTRIES,
    ENTRIES,
    FIELD_WRITES,
    GASES,
    REACHING,
    WALLS,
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
