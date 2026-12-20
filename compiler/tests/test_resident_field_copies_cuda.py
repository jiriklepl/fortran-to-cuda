"""
A field copy must not land in host memory that a stale registration still
covers.
"""

import pytest

from compiler.tests.scoped_runtime_support import run_client
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.cuda


# The program binds an array, frees it without telling the domain, and then
# binds fields of a list.
# The allocator hands the freed memory to the field copies, where the runtime
# still has the array registered.
def test_field_copies_step_around_memory_freed_array_left_registered(
    tmp_path,
    scoped_cuda,
):
    binary = scoped_cuda.build_fortran_client(
        tmp_path,
        RESIDENT / "available.cu",
        RESIDENT / "field_copies.f90",
        "-fcheck=all",
    )

    result = run_client(binary, timeout=60)
    assert "PASS field copies avoid stale registrations" in result.stdout

    # Each round reports the first block it had to leave alone, with the array
    # that still holds it.
    reports = [
        line
        for line in result.stderr.splitlines()
        if line.startswith("Resident storage overlap:")
    ]
    assert len(reports) == 2, result.stderr
    assert all("origin=test::points%cell" in line for line in reports)
    assert result.stderr.count("  registered: origin=test::gone") == 2
    assert result.stderr.count("The field copy takes other memory") == 2
