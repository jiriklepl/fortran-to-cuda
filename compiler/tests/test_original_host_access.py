"""Original CPU may-accesses preserve tracked values without defining holes."""

import ctypes as c

import pytest

from compiler.tests.scoped_runtime_support import (
    Binding,
    Scope,
    Status,
    make_access,
)


def begin_original_host_access(scope, buffer, effects):
    scope.check(
        scope.lib.fort_scope_original_host_begin_v1(
            scope.handle, c.byref(Binding(buffer, effects)), 1
        )
    )


@pytest.mark.native
def test_unknown_original_host_reads_do_not_authorize_numerical_uploads(
    runtime,
):
    scope = Scope(runtime)
    values = (c.c_double * 8)(*range(8))
    buffer = scope.register(values, [8], initialized=False)
    begin_original_host_access(scope, buffer, make_access(flags=1))
    assert values[3] == 3
    scope.cpu_end(buffer)
    assert (
        scope.begin_device_access(buffer, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    stats = scope.read_stats()
    assert stats.uploads == stats.downloads == stats.allocations == 0
    scope.close()


@pytest.mark.native
@pytest.mark.parametrize("forget", [False, True])
def test_original_host_reads_publish_only_tracked_cells_and_keep_device_replica(
    runtime, forget
):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*([-99] * 8))
    buffer = scope.register(host, [8], initialized=False)
    cells = [([2], [5])]
    device = scope.gpu_begin(buffer, make_access(write=cells, overwrite=cells))
    for i in range(2, 5):
        device[i] = i * 7
    scope.gpu_end(buffer)
    if forget:
        scope.check(runtime.fort_scope_forget_definition(scope.handle, buffer))
    begin_original_host_access(scope, buffer, make_access(flags=1))
    assert list(host) == [-99, -99, 14, 21, 28, -99, -99, -99]
    scope.cpu_end(buffer)
    assert (
        scope.begin_device_access(buffer, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    if forget:
        assert (
            scope.begin_device_access(buffer, make_access(read=cells))
            == Status.UNINITIALIZED
        )
    else:
        again = scope.gpu_begin(buffer, make_access(read=cells))
        assert [again[i] for i in range(2, 5)] == [14, 21, 28]
        scope.gpu_end(buffer)
    stats = scope.read_stats()
    assert stats.upload_bytes == 0
    assert stats.download_bytes == 24
    scope.close()


@pytest.mark.native
def test_possible_writes_preserve_unknown_holes_and_invalidate_device_values(
    runtime,
):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*([-99] * 8))
    buffer = scope.register(host, [8], initialized=False)
    known = [([2], [5])]
    device = scope.gpu_begin(buffer, make_access(write=known, overwrite=known))
    for i in range(2, 5):
        device[i] = i
    scope.gpu_end(buffer)
    begin_original_host_access(scope, buffer, make_access(flags=2))
    host[3] += 10
    host[0] = 17
    scope.cpu_end(buffer)
    assert list(host) == [17, -99, 2, 13, 4, -99, -99, -99]
    assert (
        scope.begin_device_access(buffer, make_access(read=[([0], [1])]))
        == Status.UNINITIALIZED
    )
    again = scope.gpu_begin(buffer, make_access(read=known))
    assert [again[i] for i in range(2, 5)] == [2, 13, 4]
    scope.gpu_end(buffer)
    stats = scope.read_stats()
    assert stats.upload_bytes == stats.download_bytes == 24
    scope.close()


@pytest.mark.native
def test_only_proved_overwrites_define_previously_unknown_values(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*([-99] * 8))
    buffer = scope.register(host, [8], initialized=False)
    cells = [([1], [3])]
    begin_original_host_access(
        scope, buffer, make_access(flags=2, overwrite=cells)
    )
    host[1], host[2] = 7, 9
    scope.cpu_end(buffer)
    assert (
        scope.begin_device_access(buffer, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    device = scope.gpu_begin(buffer, make_access(read=cells))
    assert [device[1], device[2]] == [7, 9]
    scope.gpu_end(buffer)
    stats = scope.read_stats()
    assert stats.upload_bytes == 16
    assert stats.download_bytes == 0
    scope.close()


@pytest.mark.native
def test_later_invalid_binding_cannot_publish_or_prepare_earlier_resource(
    runtime,
):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*([-99] * 8))
    buffer = scope.register(host, [8], initialized=False)
    cells = [([2], [4])]
    device = scope.gpu_begin(buffer, make_access(write=cells, overwrite=cells))
    device[2], device[3] = 7, 9
    scope.gpu_end(buffer)
    bindings = (Binding * 2)(
        Binding(buffer, make_access(flags=1)),
        Binding(999999, make_access(flags=1)),
    )
    assert (
        runtime.fort_scope_original_host_begin_v1(scope.handle, bindings, 2)
        != 0
    )
    assert list(host) == [-99] * 8
    assert scope.read_stats().download_bytes == 0
    begin_original_host_access(scope, buffer, make_access(flags=1))
    scope.cpu_end(buffer)
    assert list(host) == [-99, -99, 7, 9, -99, -99, -99, -99]
    scope.close()


@pytest.mark.native
def test_cancelled_original_host_write_cannot_publish_definition(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*([-99] * 8))
    buffer = scope.register(host, [8], initialized=False)
    cells = [([2], [5])]
    begin_original_host_access(
        scope, buffer, make_access(flags=2, overwrite=cells)
    )
    scope.check(runtime.fort_scope_cancel_access(scope.handle, buffer))
    assert (
        scope.begin_device_access(buffer, make_access(read=cells))
        == Status.UNINITIALIZED
    )
    begin_original_host_access(scope, buffer, make_access(flags=1))
    scope.cpu_end(buffer)
    assert list(host) == [-99] * 8
    assert scope.read_stats().uploads == scope.read_stats().downloads == 0
    scope.close()
