"""Whole-task reservations retain mirrors and evict only safe, cold storage."""

from __future__ import annotations

import ctypes as c

import pytest

from compiler.tests.scoped_runtime_support import (
    TOKEN,
    Residency,
    Scope,
    Status,
    make_access,
    register,
)


def reserve(scope, *handles, outputs=None):
    """
    Reserve device storage for all `handles` in one batch.

    Return the status and the device addresses, written to `outputs` when it
    is given.
    """
    packed = (TOKEN * len(handles))(*(handle.value for handle in handles))
    outputs = outputs if outputs is not None else (c.c_void_p * len(handles))()
    status = scope.lib.fort_scope_device_reserve_many_v1(
        scope.handle, packed, len(handles), outputs
    )
    return status, outputs


@pytest.mark.native
def test_lru_dirty_eviction_preserves_values_and_reloads_exactly(runtime):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 128))
    host_a, a = register(scope, 1, range(100, 108))
    _, b = register(scope, 2, range(200, 208))
    _, other = register(scope, 3, range(300, 308))
    device = scope.gpu_begin(a, make_access(flags=3))
    for i in range(8):
        device[i] += 1000
    scope.gpu_end(a)
    scope.gpu_begin(b, make_access(flags=1))
    scope.gpu_end(b)
    before = scope.read_stats()

    # Pin the clean mirror; dirty publication is necessary.
    scope.check(reserve(scope, other, b)[0])
    assert list(host_a) == [1100 + i for i in range(8)]
    assert scope.read_stats().download_bytes - before.download_bytes == 64
    observed = scope.read_stats(Residency)
    assert (
        observed.evictions,
        observed.evicted_bytes,
        observed.dirty_evictions,
        observed.dirty_download_bytes,
    ) == (
        1,
        64,
        1,
        64,
    )

    device = scope.gpu_begin(a, make_access(flags=1))
    assert list(device[:8]) == list(host_a)
    scope.gpu_end(a)
    assert (
        scope.read_stats().allocated_bytes
        == scope.read_stats().peak_device_bytes
        == 128
    )
    scope.close()


@pytest.mark.native
def test_clean_replica_is_evicted_before_older_dirty_storage(runtime):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 128))
    host_a, a = register(scope, 1, range(100, 108))
    _, b = register(scope, 2, range(200, 208))
    _, other = register(scope, 3, range(300, 308))
    device = scope.gpu_begin(a, make_access(flags=3))
    for i in range(8):
        device[i] += 1000
    scope.gpu_end(a)
    scope.gpu_begin(b, make_access(flags=1))
    scope.gpu_end(b)
    before = scope.read_stats()
    scope.check(reserve(scope, other)[0])
    assert list(host_a) == [100 + i for i in range(8)]
    assert scope.read_stats().download_bytes == before.download_bytes == 0
    assert (
        scope.read_stats(Residency).evictions,
        scope.read_stats(Residency).dirty_evictions,
    ) == (
        1,
        0,
    )
    allocations, uploads = (
        scope.read_stats().allocations,
        scope.read_stats().upload_bytes,
    )
    device = scope.gpu_begin(a, make_access(flags=1))
    assert list(device[:8]) == [1100 + i for i in range(8)]
    scope.gpu_end(a)
    assert (
        scope.read_stats().allocations,
        scope.read_stats().upload_bytes,
    ) == (
        allocations,
        uploads,
    )

    # When all eligible alternatives are pinned, the dirty replica must still
    # publish exactly once before eviction; clean-first must not lose values.
    scope.check(reserve(scope, b, other)[0])
    assert list(host_a) == [1100 + i for i in range(8)]
    assert scope.read_stats().download_bytes == 64
    assert (
        scope.read_stats(Residency).evictions,
        scope.read_stats(Residency).dirty_evictions,
    ) == (
        2,
        1,
    )

    scope.close()


@pytest.mark.native
def test_read_mirror_eviction_preserves_host_without_download(runtime):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 64))
    host, a = register(scope, 1, range(100, 108))
    _, b = register(scope, 2, range(200, 208))
    scope.gpu_begin(a, make_access(flags=1))
    scope.gpu_end(a)
    before = scope.read_stats()
    scope.check(reserve(scope, b)[0])
    scope.cpu_begin(a, make_access(flags=1))
    assert list(host) == [100 + i for i in range(8)]
    scope.cpu_end(a)
    assert scope.read_stats().download_bytes == before.download_bytes == 0
    assert (
        scope.read_stats(Residency).evictions,
        scope.read_stats(Residency).dirty_evictions,
    ) == (
        1,
        0,
    )
    scope.close()


@pytest.mark.native
def test_impossible_task_is_rejected_before_dirty_eviction_or_output_mutation(
    runtime,
):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 64))
    host, a = register(scope, 1, range(100, 108))
    _, b = register(scope, 2, range(200, 208))
    device = scope.gpu_begin(a, make_access(flags=6))
    for i in range(8):
        device[i] = 999 + i
    scope.gpu_end(a)
    before, metrics = scope.read_stats(), scope.read_stats(Residency)
    outputs = (c.c_void_p * 2)(0x1234, 0x5678)
    assert reserve(scope, a, b, outputs=outputs)[0] == 4
    assert list(outputs) == [0x1234, 0x5678]
    assert bytes(scope.read_stats()) == bytes(before)
    assert bytes(scope.read_stats(Residency)) == bytes(metrics)
    assert host[0] == 100
    device = scope.gpu_begin(a, make_access(flags=1))
    assert device[0] == 999
    scope.gpu_end(a)
    scope.close()
    assert host[0] == 999


@pytest.mark.native
def test_whole_task_pins_duplicates_and_updates_lru_on_reuse(runtime):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 128))
    arrays = [
        register(scope, identity, range(100 * identity, 100 * identity + 8))
        for identity in range(1, 4)
    ]
    a, b, other = [handle for _, handle in arrays]
    scope.check(reserve(scope, a, b)[0])
    status, duplicate = reserve(scope, a, a)
    scope.check(status)
    assert duplicate[0] == duplicate[1]
    scope.check(reserve(scope, a, other)[0])
    allocations = scope.read_stats().allocations

    # Touched A survived.
    scope.check(reserve(scope, a)[0])
    assert scope.read_stats().allocations == allocations

    # Cold B was evicted.
    scope.check(reserve(scope, b)[0])
    assert scope.read_stats().allocations == allocations + 1

    scope.close()


@pytest.mark.native
def test_eviction_publishes_exact_defined_partial_values_and_preserves_holes(
    runtime,
):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 64))
    host, a = register(scope, 1, range(100, 108), defined=[([2], [6])])
    _, b = register(scope, 2, range(200, 208))
    effect = make_access(
        read=[([2], [6])], write=[([2], [6])], overwrite=[([3], [4])]
    )
    device = scope.gpu_begin(a, effect)
    for i in range(2, 6):
        device[i] = 1000 + i
    scope.gpu_end(a)
    scope.check(reserve(scope, b)[0])
    assert list(host) == [100, 101, 1002, 1003, 1004, 1005, 106, 107]
    assert (
        scope.read_stats().upload_bytes
        == scope.read_stats().download_bytes
        == 32
    )
    assert (
        scope.begin_host_access(a, make_access(flags=1)) == Status.UNINITIALIZED
    )
    scope.cpu_begin(a, make_access(read=[([2], [6])]))
    scope.cpu_end(a)
    scope.close()


@pytest.mark.native
def test_prepared_access_cannot_be_evicted_or_reserved(runtime):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 64))
    host, a = register(scope, 1, range(100, 108))
    _, b = register(scope, 2, range(200, 208))
    device = scope.gpu_begin(a, make_access(flags=3))
    assert reserve(scope, a)[0] == 8
    assert reserve(scope, b)[0] == 4
    assert not scope.read_stats(Residency).evictions
    device[0] = 987
    scope.gpu_end(a)
    scope.check(reserve(scope, b)[0])
    scope.cpu_begin(a, make_access(flags=1))
    assert host[0] == 987
    scope.cpu_end(a)
    scope.close()


@pytest.mark.native
def test_eviction_preserves_physically_dirty_values_after_semantic_definition_kill(
    runtime,
):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 64))
    host, a = register(scope, 1, range(100, 108))
    _, b = register(scope, 2, range(200, 208))
    device = scope.gpu_begin(a, make_access(flags=6))
    for i in range(8):
        device[i] = 5000 + i
    scope.gpu_end(a)
    scope.check(runtime.fort_scope_forget_definition(scope.handle, a))
    assert not scope.read_stats().download_bytes
    scope.check(reserve(scope, b)[0])
    assert list(host) == [5000 + i for i in range(8)]
    assert scope.read_stats().download_bytes == 64
    assert (
        scope.begin_host_access(a, make_access(flags=1)) == Status.UNINITIALIZED
    )
    assert scope.read_stats().download_bytes == 64
    scope.close()
