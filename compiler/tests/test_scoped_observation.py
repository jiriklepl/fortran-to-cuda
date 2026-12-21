"""
Observation, retirement and launch validation on the CPU reference backend.
"""

from __future__ import annotations

import ctypes as c

import pytest

from compiler.tests.scoped_runtime_support import (
    TOKEN,
    Scope,
    Status,
    Task,
    make_access,
    make_kernel,
)


@pytest.mark.native
@pytest.mark.parametrize(
    "invalid",
    ["key", "version", "reserved", "function", "grid", "block", "arguments"],
)
def test_invalid_groups_fail_before_cuda(runtime, invalid):
    scope = Scope(runtime)
    descriptor = make_kernel()
    key = 0 if invalid == "key" else 1
    if invalid in {"version", "reserved", "function"}:
        setattr(descriptor, invalid, 0 if invalid != "reserved" else 1)
    elif invalid in {"grid", "block"}:
        getattr(descriptor, invalid)[0] = 0
    elif invalid == "arguments":
        descriptor.argument_count = 1
    task = Task(descriptor, None, 0)
    assert (
        runtime.fort_scope_graph_enqueue_v1(
            scope.handle, key, c.byref(task), None
        )
        == 1
    )
    stats = scope.read_stats()
    assert stats.creations == stats.launches == 0
    scope.close()


@pytest.mark.native
def test_observation_batches_partial_defined_resources(runtime):
    scope = Scope(runtime)
    arrays = []
    middle = [([2], [6])]
    for identity in range(1, 4):
        host = (c.c_double * 8)(*range(8))
        handle = scope.register(host, [8], identity=identity, initialized=False)
        device = scope.gpu_begin(
            handle, make_access(write=middle, overwrite=middle)
        )
        for i in range(2, 6):
            device[i] = identity * 100 + i
        scope.gpu_end(handle)
        arrays.append((host, handle))
    handles = (TOKEN * 3)(*(handle.value for _, handle in arrays))
    before = scope.read_stats()
    scope.check(runtime.fort_scope_observe_v1(scope.handle, handles, 3))
    after = scope.read_stats()
    assert after.waits == before.waits + 1
    assert after.downloads == before.downloads + 3
    for identity, (host, handle) in enumerate(arrays, 1):
        assert list(host) == [
            0,
            1,
            *[identity * 100 + i for i in range(2, 6)],
            6,
            7,
        ]
        assert (
            scope.begin_host_access(handle, make_access(flags=1))
            == Status.UNINITIALIZED
        )
    scope.close()


@pytest.mark.native
def test_invalid_observation_does_not_publish_earlier_resource(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    handle = scope.register(host, [8])
    device = scope.gpu_begin(handle, make_access(flags=3))
    device[0] = 1000
    scope.gpu_end(handle)
    before = bytes(scope.read_stats())
    for other, expected in [(2**63, 2), (handle.value, 3)]:
        assert (
            runtime.fort_scope_observe_v1(
                scope.handle, (TOKEN * 2)(handle.value, other), 2
            )
            == expected
        )
        assert bytes(scope.read_stats()) == before
        assert host[0] == 0
    scope.check(
        runtime.fort_scope_observe_v1(
            scope.handle, (TOKEN * 1)(handle.value), 1
        )
    )
    assert host[0] == 1000
    scope.close()


@pytest.mark.native
def test_discard_and_retire_avoid_dead_value_publication(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    handle = scope.register(host, [8])
    device = scope.gpu_begin(handle, make_access(flags=3))
    device[0] = 1000
    scope.gpu_end(handle)
    before = scope.read_stats()
    scope.check(runtime.fort_scope_discard_v1(scope.handle, handle))
    discarded = scope.read_stats()
    assert discarded.downloads == before.downloads
    assert discarded.waits == before.waits
    assert (
        scope.begin_host_access(handle, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    device = scope.gpu_begin(handle, make_access(flags=6))
    for i in range(8):
        device[i] = 2000 + i
    scope.gpu_end(handle)
    assert scope.read_stats().allocations == 1
    scope.check(runtime.fort_scope_retire_v1(scope.handle, handle))
    retired = scope.read_stats()
    assert retired.downloads == 0
    assert retired.allocated_bytes == 0
    assert list(host) == list(range(8))
    assert scope.begin_host_access(handle, make_access(flags=1)) == Status.STALE
    scope.close()


@pytest.mark.native
def test_retirement_and_discard_reject_active_access_and_empty_observation_is_independent(
    runtime,
):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    handle = scope.register(host, [8])
    scope.gpu_begin(handle, make_access(flags=1))
    assert runtime.fort_scope_discard_v1(scope.handle, handle) == 8
    assert runtime.fort_scope_retire_v1(scope.handle, handle) == 8
    scope.gpu_end(handle)
    before = scope.read_stats().waits
    scope.check(runtime.fort_scope_observe_v1(scope.handle, None, 0))
    assert scope.read_stats().waits == before
    scope.check(runtime.fort_scope_retire_v1(scope.handle, handle))
    assert scope.read_stats().waits == before + 1
    scope.close()


@pytest.mark.native
def test_reservation_changes_only_storage(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)()
    handle = scope.register(host, [8], initialized=False)
    pointer, again = c.c_void_p(), c.c_void_p()
    scope.check(
        runtime.fort_scope_device_reserve_many_v1(
            scope.handle, c.byref(handle), 1, c.byref(pointer)
        )
    )
    scope.check(
        runtime.fort_scope_device_reserve_many_v1(
            scope.handle, c.byref(handle), 1, c.byref(again)
        )
    )
    assert pointer.value == again.value
    stats = scope.read_stats()
    assert stats.allocations == 1
    assert stats.uploads == stats.downloads == 0
    assert (
        scope.begin_host_access(handle, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    scope.close()
