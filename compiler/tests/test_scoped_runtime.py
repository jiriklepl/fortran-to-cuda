"""
Public ABI acceptance: independent callers, partial mirrors, and lifetimes.
"""

from __future__ import annotations

import ctypes as c
import subprocess
from pathlib import Path

import pytest

from compiler.tests.resident_application_support import find_fortran_compiler
from compiler.tests.scoped_runtime_support import (
    RECTANGLE_LIMIT,
    RUNTIME,
    SIZE,
    TOKEN,
    Scope,
    Stats,
    Status,
    make_access,
)
from compiler.tests.source_paths import SCOPED


@pytest.mark.native
def test_read_mirror_retains_device_and_shares_identity(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8], lower=[-2])
    duplicate = scope.register(host, [8], lower=[-2])
    assert duplicate.value == buffer.value
    gpu = scope.gpu_begin(buffer, make_access(flags=3))
    for i in range(8):
        gpu[i] += 10
    scope.gpu_end(buffer)
    scope.cpu_begin(buffer, make_access(flags=1))
    assert list(host) == [i + 10 for i in range(8)]
    scope.cpu_end(buffer)
    gpu = scope.gpu_begin(duplicate, make_access(flags=1))
    assert gpu[7] == 17
    scope.gpu_end(duplicate)
    stats = scope.read_stats()
    assert (stats.uploads, stats.downloads, stats.allocations) == (1, 1, 1)
    scope.close()
    assert runtime.fort_scope_wait(scope.handle) == 2


@pytest.mark.native
def test_gpu_interior_cpu_opposite_faces_preserve_both(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 64)(*range(64))
    buffer = scope.register(host, [4, 4, 4], lower=[-2, -2, -2])
    interior = [([1, 1, 1], [3, 3, 3])]
    gpu = scope.gpu_begin(
        buffer, make_access(write=interior, overwrite=interior)
    )
    for k in (1, 2):
        for j in (1, 2):
            for i in (1, 2):
                gpu[i + 4 * j + 16 * k] = 1000 + i + 4 * j + 16 * k
    scope.gpu_end(buffer)
    faces = [([0, 0, 0], [4, 4, 1]), ([0, 0, 3], [4, 4, 4])]
    scope.cpu_begin(buffer, make_access(write=faces, overwrite=faces))
    for i in list(range(16)) + list(range(48, 64)):
        host[i] = -i - 1
    scope.cpu_end(buffer)
    gpu = scope.gpu_begin(buffer, make_access(flags=1))
    expected = list(range(64))
    for i in list(range(16)) + list(range(48, 64)):
        expected[i] = -i - 1
    for k in (1, 2):
        for j in (1, 2):
            for i in (1, 2):
                expected[i + 4 * j + 16 * k] += 1000
    assert [gpu[i] for i in range(64)] == expected
    scope.gpu_end(buffer)
    scope.close()
    assert list(host) == expected


@pytest.mark.native
def test_coalesced_stencil_transfers_preserve_undefined_corners_and_negative_bounds(
    runtime,
):
    scope = Scope(runtime)
    shape = (8, 7, 6)
    host = (c.c_double * (8 * 7 * 6))(*range(8 * 7 * 6))
    shifts = [
        (0, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (-1, 1, 0),
        (0, -1, 0),
        (-1, -1, 0),
        (0, 0, 1),
        (-1, 0, 1),
        (0, 0, -1),
        (-1, 0, -1),
    ]
    interior = (5, 4, 3)
    boxes = [
        (
            tuple(1 + value for value in shift),
            tuple(
                n + 1 + value for n, value in zip(interior, shift, strict=True)
            ),
        )
        for shift in shifts
    ]
    offsets = {
        i + shape[0] * (j + shape[1] * k)
        for lo, hi in boxes
        for k in range(lo[2], hi[2])
        for j in range(lo[1], hi[1])
        for i in range(lo[0], hi[0])
    }
    handle = scope.register(host, shape, lower=[-2, -5, -9], defined=boxes)
    effect = make_access(read=boxes, write=boxes)
    device = scope.gpu_begin(handle, effect)
    assert scope.read_stats().uploads == 3
    assert scope.read_stats().upload_bytes == len(offsets) * 8
    for offset in offsets:
        assert device[offset] == offset
        device[offset] += 1000
    scope.gpu_end(handle)

    # The surrounding allocation still contains undefined cells, even though
    # the three rectangles cover every required stencil value.
    before = bytes(scope.read_stats())
    assert (
        scope.begin_host_access(handle, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    assert bytes(scope.read_stats()) == before
    scope.cpu_begin(handle, make_access(read=boxes))
    scope.cpu_end(handle)
    assert scope.read_stats().downloads == 3
    assert scope.read_stats().download_bytes == len(offsets) * 8
    scope.close()
    assert list(host) == [
        i + 1000 if i in offsets else i for i in range(len(host))
    ]


@pytest.mark.native
def test_conditional_holes_and_overwrite_skip_input(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    gpu = scope.gpu_begin(buffer, make_access(write=[([2], [6])]))
    gpu[2], gpu[4] = 102, 104
    scope.gpu_end(buffer)
    scope.cpu_begin(buffer, make_access(read=[([1], [7])]))
    assert list(host) == [0, 1, 102, 3, 104, 5, 6, 7]
    scope.cpu_end(buffer)
    stats = scope.read_stats()
    assert stats.upload_bytes == stats.download_bytes == 4 * 8
    scope.close()

    scope = Scope(runtime)
    output = (c.c_double * 8)()
    buffer = scope.register(output, [8], initialized=False)
    assert (
        scope.begin_device_access(buffer, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    gpu = scope.gpu_begin(buffer, make_access(flags=6))
    for i in range(8):
        gpu[i] = i * 2
    scope.gpu_end(buffer)
    assert scope.read_stats().upload_bytes == 0
    scope.close()
    assert list(output) == [i * 2 for i in range(8)]


@pytest.mark.native
def test_fragmentation_reconciles_current_values(runtime):
    scope = Scope(runtime)
    size = 4 * RECTANGLE_LIMIT
    host = (c.c_double * size)(*range(size))
    buffer = scope.register(host, [size])

    # Alternate writers beyond the current bound so enclosing stale-source
    # copies would corrupt data during reconciliation.
    expected = list(range(size))
    for i in range(2 * RECTANGLE_LIMIT + 16):
        box = [([i], [i + 1])]
        if i % 2:
            scope.cpu_begin(buffer, make_access(write=box, overwrite=box))
            host[i] = -100 - i
            scope.cpu_end(buffer)
            expected[i] = -100 - i
        else:
            gpu = scope.gpu_begin(buffer, make_access(write=box, overwrite=box))
            gpu[i] = 1000 + i
            scope.gpu_end(buffer)
            expected[i] = 1000 + i
    assert scope.read_stats().reconciliations > 0
    scope.close()
    assert list(host) == expected


@pytest.mark.native
def test_generation_alias_empty_and_overflow(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    first = scope.register(host, [8])
    assert scope.try_register(host, [8], identity=2).status == Status.ALIAS
    assert scope.try_register(host, [8], generation=2).status == Status.STALE
    scope.check(runtime.fort_scope_unregister(scope.handle, first))
    second = scope.register(host, [8], generation=2)
    assert first.value != second.value
    assert scope.begin_host_access(first, make_access(flags=1)) == Status.STALE
    huge = (1 << (8 * c.sizeof(SIZE))) - 1
    assert (
        scope.try_register(host, [huge], identity=3).status == Status.ARGUMENT
    )
    empty = scope.register(None, [huge, 0], identity=3)
    gpu = scope.gpu_begin(empty, make_access(flags=1))
    assert not gpu
    scope.gpu_end(empty)
    assert scope.read_stats().allocations == 0
    scope.close()


@pytest.mark.native
def test_partial_initialization_limit_is_preexecution_boundary(runtime):
    scope = Scope(runtime)
    size = 2 * RECTANGLE_LIMIT + 16
    host = (c.c_double * size)()
    buffer = scope.register(host, [size], initialized=False)
    for i in range(RECTANGLE_LIMIT):
        box = [([2 * i], [2 * i + 1])]
        scope.cpu_begin(buffer, make_access(write=box, overwrite=box))
        host[2 * i] = i + 10
        scope.cpu_end(buffer)
    box = [([2 * RECTANGLE_LIMIT], [2 * RECTANGLE_LIMIT + 1])]
    assert (
        scope.begin_host_access(buffer, make_access(write=box, overwrite=box))
        == Status.BOUNDARY
    )

    # Failed preparation did not commit an unexecuted write or leave an access
    # open.
    scope.close()
    assert [host[2 * i] for i in range(RECTANGLE_LIMIT)] == [
        i + 10 for i in range(RECTANGLE_LIMIT)
    ]


@pytest.mark.native
def test_resource_failure_exports_existing_work_without_replay(
    runtime, monkeypatch
):
    scope = Scope(runtime)
    host, other = (c.c_double * 8)(*range(8)), (c.c_double * 8)()
    buffer = scope.register(host, [8])
    gpu = scope.gpu_begin(buffer, make_access(flags=3))
    for i in range(8):
        gpu[i] += 10
    scope.gpu_end(buffer)
    unused = scope.register(other, [8], identity=2, initialized=False)
    monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_ALLOC", "1")
    assert (
        scope.begin_device_access(unused, make_access(flags=6))
        == Status.RESOURCE
    )

    # Materialize the previous result and continue at the failed operation.
    scope.cpu_begin(buffer, make_access(flags=1))
    assert list(host) == [i + 10 for i in range(8)]
    scope.cpu_end(buffer)
    scope.cpu_begin(unused, make_access(flags=6))
    for i in range(8):
        other[i] = host[i] * 2
    scope.cpu_end(unused)
    scope.close()
    assert list(other) == [2 * (i + 10) for i in range(8)]


@pytest.mark.native
def test_completion_failure_poisoned_scope_cannot_continue(
    runtime, monkeypatch
):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    gpu = scope.gpu_begin(buffer, make_access(flags=3))
    gpu[0] = 100
    scope.gpu_end(buffer)
    monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_WAIT", "1")
    assert (
        scope.begin_host_access(buffer, make_access(flags=1))
        == Status.EXECUTION
    )
    assert runtime.fort_scope_close(scope.handle) == 6
    assert (
        scope.begin_device_access(buffer, make_access(flags=1))
        == Status.EXECUTION
    )
    assert runtime.fort_scope_wait(scope.handle) == 6


@pytest.mark.native
def test_failed_contexts_disposed_of_leave_nothing_allocated(runtime):
    before = runtime.fort_scope_test_reference_bytes()

    # Failed again and again, each with a device copy that the device wrote.
    for _ in range(100):
        scope = Scope(runtime)
        host = (c.c_double * 512)(*range(512))
        buffer = scope.register(host, [512])
        gpu = scope.gpu_begin(buffer, make_access(flags=3))
        gpu[0] = 100
        scope.gpu_end(buffer)
        assert runtime.fort_scope_test_reference_bytes() - before == 4096

        assert (
            runtime.fort_scope_execution_error(scope.handle, b"failed")
            == Status.EXECUTION
        )
        assert runtime.fort_scope_close(scope.handle) == Status.EXECUTION
        assert runtime.fort_scope_test_reference_bytes() - before == 4096

        # The copy goes, and nothing of it reaches the host.
        assert runtime.fort_scope_dispose_v1(scope.handle) == Status.OK
        assert runtime.fort_scope_test_reference_bytes() == before
        assert list(host) == list(range(512))


@pytest.mark.native
def test_disposed_handle_is_stale(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    assert (
        runtime.fort_scope_execution_error(scope.handle, b"failed")
        == Status.EXECUTION
    )
    scope.check(runtime.fort_scope_dispose_v1(scope.handle))

    handle = scope.handle
    statuses = [
        runtime.fort_scope_dispose_v1(handle),
        runtime.fort_scope_close(handle),
        runtime.fort_scope_wait(handle),
        runtime.fort_scope_stats_get_v2(handle, c.byref(Stats())),
        runtime.fort_scope_execution_error(handle, b"failed"),
        scope.begin_host_access(buffer, make_access(flags=1)),
        runtime.fort_scope_unregister(handle, buffer),
        scope.try_register(host, [8], identity=2).status,
    ]
    assert statuses == [Status.STALE] * len(statuses)


@pytest.mark.native
def test_context_without_failure_is_disposed_of_without_publishing(runtime):
    before = runtime.fort_scope_test_reference_bytes()
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    gpu = scope.gpu_begin(buffer, make_access(flags=3))
    gpu[0] = 100
    scope.gpu_end(buffer)

    scope.check(runtime.fort_scope_dispose_v1(scope.handle))
    assert runtime.fort_scope_test_reference_bytes() == before
    assert list(host) == list(range(8))
    assert runtime.fort_scope_close(scope.handle) == Status.STALE


@pytest.mark.native
def test_disposal_takes_unfinished_accesses_and_outstanding_leases(runtime):
    before = runtime.fort_scope_test_reference_bytes()
    scope = Scope(runtime)
    on_device = (c.c_double * 8)(*range(8))
    device_buffer = scope.register(on_device, [8], identity=1)
    on_host = (c.c_double * 8)(*range(8))
    host_buffer = scope.register(on_host, [8], identity=2)
    lease = TOKEN()
    scope.check(
        runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 64, c.byref(lease)
        )
    )

    # Both accesses begin and never end.
    gpu = scope.gpu_begin(device_buffer, make_access(flags=3))
    gpu[0] = 100
    scope.cpu_begin(host_buffer, make_access(flags=3))
    assert (
        runtime.fort_scope_execution_error(scope.handle, b"failed")
        == Status.EXECUTION
    )

    assert runtime.fort_scope_dispose_v1(scope.handle) == Status.OK
    assert runtime.fort_scope_test_reference_bytes() == before
    assert list(on_device) == list(range(8))

    # Their claims went with the context.
    release = runtime.fort_scope_domain_workspace_release_v1
    assert release(scope.handle, lease) == Status.STALE
    assert (
        runtime.fort_scope_device_end(scope.handle, device_buffer)
        == Status.STALE
    )
    assert (
        runtime.fort_scope_host_end(scope.handle, host_buffer) == Status.STALE
    )


@pytest.mark.native
def test_disposal_unable_to_settle_host_memory_says_so(runtime, monkeypatch):
    before = runtime.fort_scope_test_reference_bytes()
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    gpu = scope.gpu_begin(buffer, make_access(flags=3))
    gpu[0] = 100
    scope.gpu_end(buffer)
    assert (
        runtime.fort_scope_execution_error(scope.handle, b"failed")
        == Status.EXECUTION
    )

    # The wait for the device's use of host memory fails.
    monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_WAIT", "1")
    assert runtime.fort_scope_dispose_v1(scope.handle) == Status.EXECUTION
    assert b"host memory" in runtime.fort_scope_error()
    monkeypatch.delenv("FORT_SCOPE_TEST_FAIL_WAIT")

    # What could be freed is gone, and so is the handle.
    assert runtime.fort_scope_test_reference_bytes() == before
    assert list(host) == list(range(8))
    assert runtime.fort_scope_dispose_v1(scope.handle) == Status.STALE


@pytest.mark.native
def test_independent_concurrent_contexts(runtime):
    from concurrent.futures import ThreadPoolExecutor

    def run(seed):
        scope = Scope(runtime)
        host = (c.c_double * 32)(*[seed + i for i in range(32)])
        buffer = scope.register(host, [32])
        gpu = scope.gpu_begin(buffer, make_access(flags=3))
        for i in range(32):
            gpu[i] *= 2
        scope.gpu_end(buffer)
        scope.close()
        return list(host)

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run, range(12)))
    assert results == [
        [2 * (seed + i) for i in range(32)] for seed in range(12)
    ]


@pytest.mark.native
def test_fortran_public_interface_and_negative_bounds(runtime, tmp_path):
    fortran = find_fortran_compiler()
    if not fortran:
        pytest.skip("gfortran unavailable")

    source = SCOPED / "negative_bounds.f90"
    command = [
        fortran,
        "-std=f2018",
        "-fcheck=all",
        str(RUNTIME / "scoped_memory.f90"),
        str(SCOPED / "client.f90"),
        str(source),
        runtime._name,
        "-Wl,-rpath," + str(Path(runtime._name).parent),
        "-o",
        "caller",
    ]
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run(
        [str(tmp_path / "caller")], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.native
def test_partial_initialization_never_copies_or_reads_undefined_halos(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(101, 102, 103, 104, 105, 106, 107, 108)
    defined = [([2], [6])]
    buffer = scope.register(host, [8], defined=defined, lower=[-2])
    pointer = scope.gpu_begin(buffer, make_access(read=defined, write=defined))
    for i in range(2, 6):
        pointer[i] += 10
    scope.gpu_end(buffer)
    assert scope.read_stats().upload_bytes == 4 * 8
    unknown = make_access(read=[([0], [1])])
    assert scope.begin_host_access(buffer, unknown) == Status.UNINITIALIZED

    # Re-registering cannot turn undefined sections into current host data.
    duplicate = scope.register(host, [8], lower=[-2], initialized=True)
    assert duplicate.value == buffer.value
    assert scope.begin_host_access(buffer, unknown) == Status.UNINITIALIZED
    scope.close()
    assert list(host) == [101, 102, 113, 114, 115, 116, 107, 108]


@pytest.mark.native
def test_definition_change_retains_physical_values_and_reuses_allocation(
    runtime,
):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    device = scope.gpu_begin(buffer, make_access(flags=6))
    for i in range(8):
        device[i] = 1000 + i
    scope.gpu_end(buffer)
    scope.check(runtime.fort_scope_forget_definition(scope.handle, buffer))
    assert scope.read_stats().downloads == 0
    assert (
        scope.begin_host_access(buffer, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    middle = [([2], [6])]
    device = scope.gpu_begin(
        buffer, make_access(write=middle, overwrite=middle)
    )
    for i in range(2, 6):
        device[i] = 2000 + i
    scope.gpu_end(buffer)
    assert scope.read_stats().allocations == 1
    scope.close()
    assert list(host) == [1000, 1001, 2002, 2003, 2004, 2005, 1006, 1007]


@pytest.mark.native
def test_definition_kill_cannot_lose_executed_gpu_prefix_on_native_boundary(
    runtime,
):
    """
    Check that undefined reads are rejected while physical state is preserved
    for source fallback.

    Ordinary intrinsic INTENT(OUT) has no physical entry operation. A later
    source boundary must therefore publish earlier device writes even when a
    semantic definition event prevents another generated worker from reading
    them. Discarding dead values is a separate, explicit lifetime operation.
    """
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    written = [([1], [7])]
    device = scope.gpu_begin(
        buffer, make_access(write=written, overwrite=written)
    )
    for i in range(1, 7):
        device[i] = 3000 + i
    scope.gpu_end(buffer)
    before = scope.read_stats()
    scope.check(runtime.fort_scope_forget_definition(scope.handle, buffer))
    assert scope.read_stats().download_bytes == before.download_bytes
    assert scope.read_stats().waits == before.waits
    forbidden = make_access(read=[([3], [4])])
    assert scope.begin_host_access(buffer, forbidden) == Status.UNINITIALIZED

    # The preflight did not execute its native task.
    # Closing before resuming original source must materialize the already
    # executed prefix exactly.
    scope.close()
    assert list(host) == [0, 3001, 3002, 3003, 3004, 3005, 3006, 7]


@pytest.mark.native
@pytest.mark.parametrize("device_source", [False, True])
def test_read_only_fragmentation_reconciliation_retains_original_current_copy(
    runtime, device_source
):
    scope = Scope(runtime)
    size = 2 * RECTANGLE_LIMIT + 16
    host = (c.c_double * size)(*range(size))
    buffer = scope.register(host, [size])
    if device_source:
        device = scope.gpu_begin(buffer, make_access(flags=6))
        for i in range(size):
            device[i] = i + 100
        scope.gpu_end(buffer)
    else:
        # First allocate without acquiring the payload on the device.
        device = scope.gpu_begin(buffer, make_access())
        scope.gpu_end(buffer)
    for i in range(RECTANGLE_LIMIT + 1):
        effects = make_access(read=[([2 * i], [2 * i + 1])])
        if device_source:
            scope.cpu_begin(buffer, effects)
            assert host[2 * i] == 2 * i + 100
            scope.cpu_end(buffer)
        else:
            device = scope.gpu_begin(buffer, effects)
            assert device[2 * i] == 2 * i
            scope.gpu_end(buffer)
    assert scope.read_stats().reconciliations
    before = scope.read_stats()
    if device_source:
        device = scope.gpu_begin(buffer, make_access(flags=1))
        assert list(device[:size]) == [i + 100 for i in range(size)]
        scope.gpu_end(buffer)
        assert scope.read_stats().upload_bytes == before.upload_bytes
    else:
        scope.cpu_begin(buffer, make_access(flags=1))
        scope.cpu_end(buffer)
        assert scope.read_stats().download_bytes == before.download_bytes
    scope.close()
    assert runtime.fort_scope_wait(scope.handle) == 2


@pytest.mark.native
def test_definition_change_cannot_cancel_prepared_operation(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    scope.cpu_begin(buffer, make_access(flags=3))
    assert runtime.fort_scope_forget_definition(scope.handle, buffer) == 8
    scope.cpu_end(buffer)
    scope.close()


@pytest.mark.native
def test_invalid_partial_initialization_is_rejected(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    registration = scope.try_register(host, [8], defined=[([0], [9])])
    assert registration.status == Status.ARGUMENT
    buffer = scope.register(host, [8], defined=[])
    assert (
        scope.begin_host_access(buffer, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    scope.close()


@pytest.mark.native
def test_declared_device_budget_evicts_dirty_cache_and_keeps_native_continuation(
    runtime,
):
    scope = Scope(runtime)
    host, other = (c.c_double * 8)(*range(8)), (c.c_double * 8)()
    first = scope.register(host, [8])
    second = scope.register(other, [8], identity=2, initialized=False)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 64))
    device = scope.gpu_begin(first, make_access(flags=3))
    for i in range(8):
        device[i] += 100
    scope.gpu_end(first)
    assert runtime.fort_scope_set_device_budget(scope.handle, 128) == 8
    scope.gpu_begin(second, make_access(flags=6))
    assert (
        scope.read_stats().allocated_bytes
        == scope.read_stats().peak_device_bytes
        == 64
    )
    assert list(host) == [i + 100 for i in range(8)]
    scope.check(runtime.fort_scope_cancel_access(scope.handle, second))
    scope.cpu_begin(first, make_access(flags=1))
    scope.cpu_end(first)
    scope.cpu_begin(second, make_access(flags=6))
    for i in range(8):
        other[i] = host[i] * 2
    scope.cpu_end(second)
    scope.close()
    assert list(other) == [2 * (i + 100) for i in range(8)]


@pytest.mark.native
def test_zero_device_budget_never_initializes_cuda(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    buffer = scope.register(host, [8])
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 0))
    assert (
        scope.begin_device_access(buffer, make_access(flags=1))
        == Status.RESOURCE
    )
    assert scope.read_stats().allocations == 0
    scope.cpu_begin(buffer, make_access(flags=1))
    scope.cpu_end(buffer)
    scope.close()


def test_runtime_rejects_legacy_statistics_buffer(runtime):
    assert runtime.fort_scope_abi_version() == 2
    # A client linked against the old symbol must fail to resolve it before
    # the runtime can write a larger record into its ten-counter allocation.
    with pytest.raises(AttributeError):
        _ = runtime.fort_scope_stats_get
