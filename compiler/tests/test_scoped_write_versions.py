"""
The write version of a buffer moves where the runtime accepts a write to it,
before the write runs, and nowhere else.
"""

# ruff: noqa: F811 - imported pytest fixture.
from __future__ import annotations

import ctypes as c

import pytest

from compiler.tests.test_scoped_access_batch import pack
from compiler.tests.test_scoped_graph_queue import (  # noqa: F401
    enqueue,
    queue,
    read_queue_stats,
    reserve,
)
from compiler.tests.test_scoped_graph_replay import graphs  # noqa: F401
from compiler.tests.test_scoped_runtime import (  # noqa: F401
    SIZE,
    TOKEN,
    Scope,
    Status,
    make_access,
    runtime,
)

pytestmark = pytest.mark.native


@pytest.fixture
def write_versions(queue):
    queue.fort_scope_write_version_v1.argtypes = [
        TOKEN,
        c.POINTER(TOKEN),
        SIZE,
        c.POINTER(TOKEN),
    ]
    queue.fort_scope_observe_v1.argtypes = [TOKEN, c.POINTER(TOKEN), SIZE]
    queue.fort_scope_discard_v1.argtypes = [TOKEN, TOKEN]
    return queue


def read_write_version(scope, *handles):
    """Read the latest write version of the buffers ``handles``."""
    status, version = ask_write_version(scope, *handles)
    scope.check(status)
    return version


def ask_write_version(scope, *handles):
    """Ask for the latest write version of ``handles``, with the status."""
    packed = (TOKEN * len(handles))(*handles)
    version = TOKEN()
    status = scope.lib.fort_scope_write_version_v1(
        scope.handle, packed, len(handles), c.byref(version)
    )
    return status, version.value


def test_queued_write_moves_write_version_before_it_runs(write_versions):
    scope = Scope(write_versions)
    _, a = reserve(scope, 1, initialized=True)
    _, b = reserve(scope, 2, initialized=True)
    before = read_write_version(scope, a)

    # Work that only reads the buffer leaves its write version as it is.
    scope.check(enqueue(scope, 1, pack((a, make_access(flags=1)))))
    assert read_write_version(scope, a) == before

    # Work that writes it moves the write version as the queue takes the work.
    scope.check(
        enqueue(
            scope, 2, pack((a, make_access(flags=3)), (b, make_access(flags=1)))
        )
    )
    assert read_queue_stats(scope).pending_tasks == 2
    written = read_write_version(scope, a)
    assert written != before

    # The write version of the pair moves with that of either.
    pair = read_write_version(scope, a, b)
    scope.check(enqueue(scope, 3, pack((b, make_access(flags=6)))))
    assert read_write_version(scope, a) == written
    assert read_write_version(scope, a, b) != pair

    scope.check(write_versions.fort_scope_graph_queue_cancel_v1(scope.handle))
    scope.close()


def test_accesses_that_write_move_write_version(write_versions):
    scope = Scope(write_versions)
    _, a = reserve(scope, 1, initialized=True)
    before = read_write_version(scope, a)

    # Reading on the device or on the host, and observing, write nothing.
    scope.gpu_begin(a, make_access(flags=1))
    scope.gpu_end(a)
    scope.cpu_begin(a, make_access(flags=1))
    scope.cpu_end(a)
    scope.check(
        write_versions.fort_scope_observe_v1(scope.handle, c.byref(a), 1)
    )
    assert read_write_version(scope, a) == before

    # A device access that writes moves the write version as it begins.
    scope.gpu_begin(a, make_access(write=[([2], [3])]))
    on_device = read_write_version(scope, a)
    assert on_device != before
    scope.gpu_end(a)
    assert read_write_version(scope, a) == on_device

    # So does a host access that writes.
    scope.cpu_begin(a, make_access(flags=3))
    assert read_write_version(scope, a) != on_device
    scope.cpu_end(a)
    scope.close()


def test_forgotten_values_move_write_version(write_versions):
    scope = Scope(write_versions)
    _, a = reserve(scope, 1, initialized=True)
    before = read_write_version(scope, a)
    scope.check(write_versions.fort_scope_forget_definition(scope.handle, a))
    forgotten = read_write_version(scope, a)
    assert forgotten != before
    scope.check(write_versions.fort_scope_discard_v1(scope.handle, a))
    assert read_write_version(scope, a) != forgotten
    scope.close()


def test_write_version_of_unknown_buffer_is_refused(write_versions):
    scope = Scope(write_versions)
    _, a = reserve(scope, 1, initialized=True)
    unknown, _ = ask_write_version(scope, a.value + 1000)
    assert unknown == Status.STALE
    empty, _ = ask_write_version(scope)
    assert empty == Status.ARGUMENT
    scope.close()
