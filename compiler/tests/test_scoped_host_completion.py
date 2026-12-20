"""
Host tasks wait for conflicting DMA uses rather than unrelated device work.
"""

from __future__ import annotations

import ctypes as c

import pytest

from compiler.tests.scoped_runtime_support import (
    RECTANGLE_LIMIT,
    Scope,
    begin,
    make_access,
    pack,
    register,
)


@pytest.mark.native
def test_host_task_on_disjoint_resource_does_not_wait(runtime):
    scope = Scope(runtime)
    _, gpu_buffer = register(scope, 1, range(8))
    host, cpu_buffer = register(scope, 2, range(8))
    device = scope.gpu_begin(gpu_buffer, make_access(flags=6))
    device[0] = 100
    scope.gpu_end(gpu_buffer)
    before = scope.read_stats().waits
    scope.cpu_begin(cpu_buffer, make_access(flags=3))
    host[0] = 999
    scope.cpu_end(cpu_buffer)
    stats = scope.read_stats()
    assert stats.waits == before
    assert stats.independent_host_tasks == 1
    scope.close()


@pytest.mark.native
def test_pending_upload_allows_host_reads_and_disjoint_writes_but_fences_overlap(
    runtime,
):
    scope = Scope(runtime)
    host, handle = register(scope, 1, range(8))
    middle = [([2], [6])]
    scope.gpu_begin(handle, make_access(read=middle))
    scope.gpu_end(handle)
    before = scope.read_stats().waits
    scope.cpu_begin(handle, make_access(flags=1))
    assert list(host) == list(range(8))
    scope.cpu_end(handle)
    first = [([0], [2])]
    scope.cpu_begin(handle, make_access(write=first, overwrite=first))
    host[0], host[1] = -1, -2
    scope.cpu_end(handle)
    assert scope.read_stats().waits == before
    scope.cpu_begin(handle, make_access(write=middle, overwrite=middle))
    assert scope.read_stats().waits == before + 1
    scope.check(runtime.fort_scope_cancel_access(scope.handle, handle))

    # Cancellation neither commits a numerical write nor discards a resident
    # mirror; the next identical device read needs no second upload.
    before_uploads = scope.read_stats().uploads
    device = scope.gpu_begin(handle, make_access(read=middle))
    assert [device[i] for i in range(2, 6)] == [2, 3, 4, 5]
    scope.gpu_end(handle)
    stats = scope.read_stats()
    assert stats.uploads == before_uploads
    assert stats.event_waits == 1
    scope.close()


@pytest.mark.native
def test_one_upload_batch_shares_completion_for_all_resources(runtime):
    scope = Scope(runtime)
    arrays = [register(scope, identity, range(8)) for identity in range(1, 6)]
    bindings = pack(*[(handle, make_access(flags=1)) for _, handle in arrays])
    pointers = (c.c_void_p * len(arrays))()
    scope.check(begin(scope, bindings, device=True, outputs=pointers))
    for _, handle in arrays:
        scope.gpu_end(handle)
    before = scope.read_stats()
    assert before.event_records == 1
    writes = pack(*[(handle, make_access(flags=6)) for _, handle in arrays])
    scope.check(begin(scope, writes))
    after = scope.read_stats()
    assert after.waits == before.waits + 1
    assert after.event_waits == 1
    for _, handle in arrays:
        scope.check(runtime.fort_scope_cancel_access(scope.handle, handle))
    scope.close()


@pytest.mark.native
def test_host_only_tasks_need_no_completion_tokens(runtime):
    scope = Scope(runtime)
    host, handle = register(scope, 1, range(8))
    for _ in range(5):
        scope.cpu_begin(handle, make_access(flags=3))
        host[0] += 1
        scope.cpu_end(handle)
    result = scope.read_stats()
    assert (
        result.event_records
        == result.created_events
        == result.event_waits
        == result.stream_waits
        == 0
    )
    assert result.independent_host_tasks == 5
    scope.close()


@pytest.mark.native
@pytest.mark.parametrize("destination", ["host", "device"])
def test_readonly_fragmentation_reconciliation_preserves_original_mirror(
    runtime, destination
):
    scope = Scope(runtime)
    size = 4 * RECTANGLE_LIMIT
    host = (c.c_double * size)(*range(size))
    handle = scope.register(host, [size])
    points = [([2 * i], [2 * i + 1]) for i in range(RECTANGLE_LIMIT)]
    if destination == "host":
        for lo, hi in points:
            device = scope.gpu_begin(
                handle, make_access(write=[(lo, hi)], overwrite=[(lo, hi)])
            )
            device[lo[0]] = 1000 + lo[0]
            scope.gpu_end(handle)
        scope.cpu_begin(handle, make_access(flags=1))
        scope.cpu_end(handle)
        before = scope.read_stats().upload_bytes
        device = scope.gpu_begin(handle, make_access(read=points))
        assert [device[lo[0]] for lo, _ in points] == [
            1000 + lo[0] for lo, _ in points
        ]
        scope.gpu_end(handle)
        after = scope.read_stats()
        assert after.upload_bytes == before
    else:
        device = scope.gpu_begin(handle, make_access(flags=6))
        for i in range(size):
            device[i] = 1000 + i
        scope.gpu_end(handle)
        for lo, hi in points:
            scope.cpu_begin(
                handle, make_access(write=[(lo, hi)], overwrite=[(lo, hi)])
            )
            host[lo[0]] = 2000 + lo[0]
            scope.cpu_end(handle)
        scope.gpu_begin(handle, make_access(flags=1))
        scope.gpu_end(handle)
        before = scope.read_stats().download_bytes
        scope.cpu_begin(handle, make_access(read=points))
        assert [host[lo[0]] for lo, _ in points] == [
            2000 + lo[0] for lo, _ in points
        ]
        scope.cpu_end(handle)
        after = scope.read_stats()
        assert after.download_bytes == before
    assert after.reconciliations >= 1
    scope.close()


@pytest.mark.native
def test_event_exhaustion_waits_for_upload_and_download(runtime, monkeypatch):
    monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_EVENT", "1")
    scope = Scope(runtime)
    host, handle = register(scope, 1, [1.0])

    device = scope.gpu_begin(handle, make_access(flags=3))
    assert scope.read_stats().stream_waits == 1
    device[0] += 1
    scope.gpu_end(handle)

    scope.cpu_begin(handle, make_access(flags=1))
    scope.cpu_end(handle)
    assert host[0] == 2

    stats = scope.read_stats()
    assert stats.stream_waits == 2
    assert stats.event_records == 0
    scope.close()
