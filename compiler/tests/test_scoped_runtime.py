"""
Public ABI acceptance: independent callers, partial mirrors, and lifetimes.
"""

from __future__ import annotations

import ctypes as c
import shutil
import subprocess
from enum import IntEnum
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.emission.common.resources import read_scoped_runtime

RECTANGLE_LIMIT = read_scoped_runtime()[1]["rectangle_limit"]
RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
SIZE = c.c_size_t
TOKEN = c.c_uint64


class Status(IntEnum):
    """What a call of the runtime returns, as `scoped_runtime.h` numbers it."""

    OK = 0
    ARGUMENT = 1
    STALE = 2
    ALIAS = 3
    RESOURCE = 4
    BOUNDARY = 5
    EXECUTION = 6
    UNINITIALIZED = 7
    STATE = 8
    DECLINED = 9


class Section(c.Structure):
    _fields_ = [("lower", c.POINTER(SIZE)), ("upper", c.POINTER(SIZE))]


class Access(c.Structure):
    _fields_ = [
        ("flags", c.c_uint32),
        ("read_count", SIZE),
        ("reads", c.POINTER(Section)),
        ("write_count", SIZE),
        ("writes", c.POINTER(Section)),
        ("overwrite_count", SIZE),
        ("overwrites", c.POINTER(Section)),
    ]


class Layout(c.Structure):
    _fields_ = [
        ("rank", c.c_uint32),
        ("type", c.c_uint32),
        ("element_bytes", SIZE),
        ("host", c.c_void_p),
        ("extents", c.POINTER(SIZE)),
        ("lower", c.POINTER(c.c_int64)),
        ("generation", TOKEN),
    ]


class Stats(c.Structure):
    _fields_ = [
        (name, TOKEN)
        for name in (
            "uploads",
            "downloads",
            "upload_bytes",
            "download_bytes",
            "allocations",
            "allocated_bytes",
            "peak_device_bytes",
            "launches",
            "waits",
            "reconciliations",
        )
    ]


class Binding(c.Structure):
    _fields_ = [("buffer", TOKEN), ("access", Access)]


class Costs(c.Structure):
    """The base rates a physical-copy calibration is stated against."""

    _fields_ = [
        ("version", c.c_uint32),
        ("valid", c.c_uint32),
        ("max_allocation_bytes", c.c_size_t),
    ] + [
        (name, c.c_double)
        for name in (
            "cpu_flops",
            "cpu_bandwidth",
            "gpu_flops",
            "gpu_bandwidth",
            "h2d_latency",
            "h2d_bandwidth",
            "d2h_latency",
            "d2h_bandwidth",
            "create_seconds",
            "register_seconds",
            "host_access_seconds",
            "device_access_seconds",
            "gpu_setup_seconds",
            "cold_driver_startup_seconds",
            "allocation_seconds",
            "release_seconds",
            "wait_seconds",
            "launch_enqueue_seconds",
            "planning_operation_seconds",
            "h2d_fit_relative_error",
            "d2h_fit_relative_error",
        )
    ]


def make_costs():
    result = Costs(2, 1, 1 << 26)
    for name, *_ in Costs._fields_[3:]:
        setattr(result, name, 1e-9)
    result.h2d_fit_relative_error = result.d2h_fit_relative_error = 0
    result.cpu_flops = result.cpu_bandwidth = 1e8
    result.gpu_flops = result.gpu_bandwidth = result.h2d_bandwidth = (
        result.d2h_bandwidth
    ) = 1e12
    return result


def make_access(*, read=(), write=(), overwrite=(), flags=0):
    """
    Make the `Access` that says which sections of a buffer an access reads,
    writes and overwrites.

    Each of `read`, `write` and `overwrite` is a list of boxes
    `(lower, upper)` of offsets from the first element, `upper` excluded:
    `([2], [6])` covers the elements at offsets 2 to 5 of a one-dimensional
    array, whatever its lower bound.
    `flags` adds effects on the whole buffer: 1 reads it, 2 writes it and 4
    overwrites it (`FORT_SCOPE_READ_ALL` and the others in
    `scoped_runtime.h`).
    """
    result = Access(flags=flags)

    # Keep coordinate storage alive for the entire foreign call.
    result.references = []
    for label, boxes in (
        ("read", read),
        ("write", write),
        ("overwrite", overwrite),
    ):
        sections = []
        for lo, hi in boxes:
            lower, upper = (SIZE * len(lo))(*lo), (SIZE * len(hi))(*hi)
            result.references.extend([lower, upper])
            sections.append(Section(lower, upper))
        packed = (Section * len(sections))(*sections)
        result.references.append(packed)
        setattr(result, label + "s", packed)
        setattr(result, label + "_count", len(sections))
    return result


class Scope:
    def __init__(self, library):
        self.lib, self.handle = library, TOKEN()
        self.check(library.fort_scope_create(0, c.byref(self.handle)))
        self.references = []

    def check(self, status):
        assert status == 0, self.lib.fort_scope_error().decode()

    def register(
        self,
        values,
        shape,
        *,
        identity=1,
        generation=1,
        initialized=True,
        lower=None,
        defined=None,
    ):
        """
        Register `values`, a REAL64 array of extents `shape`, and return the
        status and the buffer.

        `lower` holds the lower bounds, zero by default.
        With `defined`, a list of boxes as `make_access` takes them, only
        those sections hold values; otherwise `initialized` says whether all
        do.
        """
        shape_values = (SIZE * len(shape))(*shape)
        bounds = (c.c_int64 * len(shape))(*(lower or [0] * len(shape)))
        layout = Layout(
            len(shape),
            2,
            8,
            c.cast(values, c.c_void_p) if values is not None else None,
            shape_values,
            bounds,
            generation,
        )
        buffer = TOKEN()
        self.references.extend([values, shape_values, bounds, layout])
        status = self.lib.fort_scope_register(
            self.handle,
            identity,
            generation,
            c.byref(layout),
            initialized and defined is None,
            c.byref(buffer),
        )
        if defined and not status:
            # Only the defined sections hold values: the host defines them.
            effects = make_access(write=defined, overwrite=defined)
            self.references.append(effects)
            status = self.lib.fort_scope_host_begin(
                self.handle, buffer, c.byref(effects)
            )
            if not status:
                status = self.lib.fort_scope_host_end(self.handle, buffer)
        return status, buffer

    def gpu_begin(self, buffer, effects):
        """
        Begin a device access to `buffer`, and return a pointer to the doubles
        of its device copy.
        """
        pointer = c.c_void_p()
        self.check(
            self.lib.fort_scope_device_begin(
                self.handle, buffer, c.byref(effects), c.byref(pointer)
            )
        )
        return c.cast(pointer, c.POINTER(c.c_double))

    def gpu_end(self, buffer):
        self.check(self.lib.fort_scope_device_end(self.handle, buffer))

    def cpu_begin(self, buffer, effects):
        self.check(
            self.lib.fort_scope_host_begin(
                self.handle, buffer, c.byref(effects)
            )
        )

    def cpu_end(self, buffer):
        self.check(self.lib.fort_scope_host_end(self.handle, buffer))

    def stats(self):
        out = Stats()
        self.check(self.lib.fort_scope_stats_get(self.handle, c.byref(out)))
        return out

    def close(self):
        self.check(self.lib.fort_scope_close(self.handle))


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    directory = tmp_path_factory.mktemp("shared_runtime")
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")

    target = directory / "runtime.so"
    command = [
        compiler,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-shared",
        "-pthread",
        "-DFORT_SCOPE_CPU_TEST",
        "-x",
        "c++",
        str(RUNTIME / "scoped_runtime.cu"),
        "-o",
        str(target),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    lib = c.CDLL(str(target))
    lib.fort_scope_error.restype = c.c_char_p
    signatures = {
        "create": [c.c_int, c.POINTER(TOKEN)],
        "register": [
            TOKEN,
            TOKEN,
            TOKEN,
            c.POINTER(Layout),
            c.c_int,
            c.POINTER(TOKEN),
        ],
        "forget_definition": [TOKEN, TOKEN],
        "set_device_budget": [TOKEN, SIZE],
        "layout_get": [TOKEN, TOKEN, c.POINTER(Layout)],
        "device_begin": [
            TOKEN,
            TOKEN,
            c.POINTER(Access),
            c.POINTER(c.c_void_p),
        ],
        "host_begin": [TOKEN, TOKEN, c.POINTER(Access)],
        "device_end": [TOKEN, TOKEN],
        "host_end": [TOKEN, TOKEN],
        "cancel_access": [TOKEN, TOKEN],
        "unregister": [TOKEN, TOKEN],
        "close": [TOKEN],
        "dispose_v1": [TOKEN],
        "wait": [TOKEN],
        "note_launch": [TOKEN],
        "stats_get": [TOKEN, c.POINTER(Stats)],
        "execution_error": [TOKEN, c.c_char_p],
        "domain_workspace_reserve_v1": [TOKEN, SIZE, c.POINTER(TOKEN)],
        "domain_workspace_release_v1": [TOKEN, TOKEN],
        "test_reference_bytes": [],
    }
    for name, signature in signatures.items():
        getattr(lib, "fort_scope_" + name).argtypes = signature
    lib.fort_scope_test_reference_bytes.restype = SIZE
    return lib


@pytest.mark.native
def test_read_mirror_retains_device_and_shares_identity(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    status, buffer = scope.register(host, [8], lower=[-2])
    scope.check(status)
    status, duplicate = scope.register(host, [8], lower=[-2])
    scope.check(status)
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
    stats = scope.stats()
    assert (stats.uploads, stats.downloads, stats.allocations) == (1, 1, 1)
    scope.close()
    assert runtime.fort_scope_wait(scope.handle) == 2


@pytest.mark.native
def test_gpu_interior_cpu_opposite_faces_preserve_both(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 64)(*range(64))
    status, buffer = scope.register(host, [4, 4, 4], lower=[-2, -2, -2])
    scope.check(status)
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
    status, handle = scope.register(
        host, shape, lower=[-2, -5, -9], defined=boxes
    )
    scope.check(status)
    effect = make_access(read=boxes, write=boxes)
    device = scope.gpu_begin(handle, effect)
    assert scope.stats().uploads == 3
    assert scope.stats().upload_bytes == len(offsets) * 8
    for offset in offsets:
        assert device[offset] == offset
        device[offset] += 1000
    scope.gpu_end(handle)

    # The surrounding allocation still contains undefined cells, even though
    # the three rectangles cover every required stencil value.
    before = bytes(scope.stats())
    assert (
        runtime.fort_scope_host_begin(
            scope.handle, handle, c.byref(make_access(flags=1))
        )
        == 7
    )
    assert bytes(scope.stats()) == before
    scope.cpu_begin(handle, make_access(read=boxes))
    scope.cpu_end(handle)
    assert scope.stats().downloads == 3
    assert scope.stats().download_bytes == len(offsets) * 8
    scope.close()
    assert list(host) == [
        i + 1000 if i in offsets else i for i in range(len(host))
    ]


@pytest.mark.native
def test_conditional_holes_and_overwrite_skip_input(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    status, buffer = scope.register(host, [8])
    scope.check(status)
    gpu = scope.gpu_begin(buffer, make_access(write=[([2], [6])]))
    gpu[2], gpu[4] = 102, 104
    scope.gpu_end(buffer)
    scope.cpu_begin(buffer, make_access(read=[([1], [7])]))
    assert list(host) == [0, 1, 102, 3, 104, 5, 6, 7]
    scope.cpu_end(buffer)
    stats = scope.stats()
    assert stats.upload_bytes == stats.download_bytes == 4 * 8
    scope.close()

    scope = Scope(runtime)
    output = (c.c_double * 8)()
    status, buffer = scope.register(output, [8], initialized=False)
    scope.check(status)
    pointer = c.c_void_p()
    assert (
        runtime.fort_scope_device_begin(
            scope.handle,
            buffer,
            c.byref(make_access(flags=1)),
            c.byref(pointer),
        )
        == 7
    )
    gpu = scope.gpu_begin(buffer, make_access(flags=6))
    for i in range(8):
        gpu[i] = i * 2
    scope.gpu_end(buffer)
    assert scope.stats().upload_bytes == 0
    scope.close()
    assert list(output) == [i * 2 for i in range(8)]


@pytest.mark.native
def test_fragmentation_reconciles_current_values(runtime):
    scope = Scope(runtime)
    size = 4 * RECTANGLE_LIMIT
    host = (c.c_double * size)(*range(size))
    status, buffer = scope.register(host, [size])
    scope.check(status)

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
    assert scope.stats().reconciliations > 0
    scope.close()
    assert list(host) == expected


@pytest.mark.native
def test_generation_alias_empty_and_overflow(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    status, first = scope.register(host, [8])
    scope.check(status)
    assert scope.register(host, [8], identity=2)[0] == 3
    assert scope.register(host, [8], generation=2)[0] == 2
    scope.check(runtime.fort_scope_unregister(scope.handle, first))
    status, second = scope.register(host, [8], generation=2)
    scope.check(status)
    assert first.value != second.value
    assert (
        runtime.fort_scope_host_begin(
            scope.handle, first, c.byref(make_access(flags=1))
        )
        == 2
    )
    huge = (1 << (8 * c.sizeof(SIZE))) - 1
    assert scope.register(host, [huge], identity=3)[0] == 1
    status, empty = scope.register(None, [huge, 0], identity=3)
    scope.check(status)
    gpu = scope.gpu_begin(empty, make_access(flags=1))
    assert not gpu
    scope.gpu_end(empty)
    assert scope.stats().allocations == 0
    scope.close()


@pytest.mark.native
def test_partial_initialization_limit_is_preexecution_boundary(runtime):
    scope = Scope(runtime)
    size = 2 * RECTANGLE_LIMIT + 16
    host = (c.c_double * size)()
    status, buffer = scope.register(host, [size], initialized=False)
    scope.check(status)
    for i in range(RECTANGLE_LIMIT):
        box = [([2 * i], [2 * i + 1])]
        scope.cpu_begin(buffer, make_access(write=box, overwrite=box))
        host[2 * i] = i + 10
        scope.cpu_end(buffer)
    box = [([2 * RECTANGLE_LIMIT], [2 * RECTANGLE_LIMIT + 1])]
    assert (
        runtime.fort_scope_host_begin(
            scope.handle, buffer, c.byref(make_access(write=box, overwrite=box))
        )
        == 5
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
    status, buffer = scope.register(host, [8])
    scope.check(status)
    gpu = scope.gpu_begin(buffer, make_access(flags=3))
    for i in range(8):
        gpu[i] += 10
    scope.gpu_end(buffer)
    status, unused = scope.register(other, [8], identity=2, initialized=False)
    scope.check(status)
    monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_ALLOC", "1")
    pointer = c.c_void_p()
    assert (
        runtime.fort_scope_device_begin(
            scope.handle,
            unused,
            c.byref(make_access(flags=6)),
            c.byref(pointer),
        )
        == 4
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
    status, buffer = scope.register(host, [8])
    scope.check(status)
    gpu = scope.gpu_begin(buffer, make_access(flags=3))
    gpu[0] = 100
    scope.gpu_end(buffer)
    monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_WAIT", "1")
    assert (
        runtime.fort_scope_host_begin(
            scope.handle, buffer, c.byref(make_access(flags=1))
        )
        == 6
    )
    assert runtime.fort_scope_close(scope.handle) == 6
    assert (
        runtime.fort_scope_device_begin(
            scope.handle,
            buffer,
            c.byref(make_access(flags=1)),
            c.byref(c.c_void_p()),
        )
        == 6
    )
    assert runtime.fort_scope_wait(scope.handle) == 6


@pytest.mark.native
def test_failed_contexts_disposed_of_leave_nothing_allocated(runtime):
    before = runtime.fort_scope_test_reference_bytes()

    # Failed again and again, each with a device copy that the device wrote.
    for _ in range(100):
        scope = Scope(runtime)
        host = (c.c_double * 512)(*range(512))
        status, buffer = scope.register(host, [512])
        scope.check(status)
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
    status, buffer = scope.register(host, [8])
    scope.check(status)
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
        runtime.fort_scope_stats_get(handle, c.byref(Stats())),
        runtime.fort_scope_execution_error(handle, b"failed"),
        runtime.fort_scope_host_begin(
            handle, buffer, c.byref(make_access(flags=1))
        ),
        runtime.fort_scope_unregister(handle, buffer),
        scope.register(host, [8], identity=2)[0],
    ]
    assert statuses == [Status.STALE] * len(statuses)


@pytest.mark.native
def test_context_without_failure_is_disposed_of_without_publishing(runtime):
    before = runtime.fort_scope_test_reference_bytes()
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    status, buffer = scope.register(host, [8])
    scope.check(status)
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
    status, device_buffer = scope.register(on_device, [8], identity=1)
    scope.check(status)
    on_host = (c.c_double * 8)(*range(8))
    status, host_buffer = scope.register(on_host, [8], identity=2)
    scope.check(status)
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
    status, buffer = scope.register(host, [8])
    scope.check(status)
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
        status, buffer = scope.register(host, [32])
        scope.check(status)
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
    fortran = shutil.which("gfortran-15") or shutil.which("gfortran")
    if not fortran:
        pytest.skip("gfortran unavailable")

    source = tmp_path / "caller.f90"
    source.write_text(
        dedent("""\
            program caller
              use iso_c_binding
              use fort_scoped_memory
              implicit none
              real(c_double), target :: host(-2:5)
              real(c_double), pointer :: device(:)
              integer(c_size_t), target :: extents(1)=[8_c_size_t]
              integer(c_int64_t), target :: lower(1)=[-2_c_int64_t]
              integer(c_int64_t) :: context, buffer
              type(fort_scope_layout) :: layout
              type(fort_scope_access) :: effects
              type(fort_scope_stats) :: stats
              type(c_ptr) :: pointer
              integer :: i
              do i=-2,5
                host(i)=real(i,c_double)
              end do
              call check(fort_scope_create(0_c_int,context))
              layout=fort_scope_layout(1, FORT_SCOPE_REAL64, 8_c_size_t, c_loc(host), &
                                      c_loc(extents), c_loc(lower), 1_c_int64_t)
              call check(fort_scope_register(context,1_c_int64_t,1_c_int64_t,layout,1_c_int,buffer))
              effects%flags=ior(FORT_SCOPE_READ_ALL,FORT_SCOPE_WRITE_ALL)
              call check(fort_scope_device_begin(context,buffer,effects,pointer))
              call c_f_pointer(pointer,device,[8])
              device=device+10
              call check(fort_scope_device_end(context,buffer))
              effects%flags=FORT_SCOPE_READ_ALL
              call check(fort_scope_host_begin(context,buffer,effects))
              do i=-2,5
                if (host(i)/=real(i+10,c_double)) error stop 'incorrect mirror'
              end do
              call check(fort_scope_host_end(context,buffer))
              call check(fort_scope_device_begin(context,buffer,effects,pointer))
              call check(fort_scope_device_end(context,buffer))
              call check(fort_scope_stats_get(context,stats))
              if (stats%uploads/=1 .or. stats%downloads/=1) error stop 'redundant copies'
              call check(fort_scope_close(context))
            contains
              subroutine check(status)
                integer(c_int), intent(in) :: status
                if (status/=FORT_SCOPE_OK) error stop 'runtime status'
              end subroutine
            end program
            """)
    )
    command = [
        fortran,
        "-std=f2018",
        "-fcheck=all",
        str(RUNTIME / "scoped_memory.f90"),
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
    status, buffer = scope.register(host, [8], defined=defined, lower=[-2])
    scope.check(status)
    pointer = scope.gpu_begin(buffer, make_access(read=defined, write=defined))
    for i in range(2, 6):
        pointer[i] += 10
    scope.gpu_end(buffer)
    assert scope.stats().upload_bytes == 4 * 8
    unknown = make_access(read=[([0], [1])])
    assert (
        runtime.fort_scope_host_begin(scope.handle, buffer, c.byref(unknown))
        == 7
    )

    # Re-registering cannot turn undefined sections into current host data.
    status, duplicate = scope.register(host, [8], lower=[-2], initialized=True)
    scope.check(status)
    assert duplicate.value == buffer.value
    assert (
        runtime.fort_scope_host_begin(scope.handle, buffer, c.byref(unknown))
        == 7
    )
    scope.close()
    assert list(host) == [101, 102, 113, 114, 115, 116, 107, 108]


@pytest.mark.native
def test_definition_change_retains_physical_values_and_reuses_allocation(
    runtime,
):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    status, buffer = scope.register(host, [8])
    scope.check(status)
    device = scope.gpu_begin(buffer, make_access(flags=6))
    for i in range(8):
        device[i] = 1000 + i
    scope.gpu_end(buffer)
    scope.check(runtime.fort_scope_forget_definition(scope.handle, buffer))
    assert scope.stats().downloads == 0
    assert (
        runtime.fort_scope_host_begin(
            scope.handle, buffer, c.byref(make_access(flags=1))
        )
        == 7
    )
    middle = [([2], [6])]
    device = scope.gpu_begin(
        buffer, make_access(write=middle, overwrite=middle)
    )
    for i in range(2, 6):
        device[i] = 2000 + i
    scope.gpu_end(buffer)
    assert scope.stats().allocations == 1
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
    status, buffer = scope.register(host, [8])
    scope.check(status)
    written = [([1], [7])]
    device = scope.gpu_begin(
        buffer, make_access(write=written, overwrite=written)
    )
    for i in range(1, 7):
        device[i] = 3000 + i
    scope.gpu_end(buffer)
    before = scope.stats()
    scope.check(runtime.fort_scope_forget_definition(scope.handle, buffer))
    assert scope.stats().download_bytes == before.download_bytes
    assert scope.stats().waits == before.waits
    forbidden = make_access(read=[([3], [4])])
    assert (
        runtime.fort_scope_host_begin(scope.handle, buffer, c.byref(forbidden))
        == 7
    )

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
    status, buffer = scope.register(host, [size])
    scope.check(status)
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
    assert scope.stats().reconciliations
    before = scope.stats()
    if device_source:
        device = scope.gpu_begin(buffer, make_access(flags=1))
        assert list(device[:size]) == [i + 100 for i in range(size)]
        scope.gpu_end(buffer)
        assert scope.stats().upload_bytes == before.upload_bytes
    else:
        scope.cpu_begin(buffer, make_access(flags=1))
        scope.cpu_end(buffer)
        assert scope.stats().download_bytes == before.download_bytes
    scope.close()
    assert runtime.fort_scope_wait(scope.handle) == 2


@pytest.mark.native
def test_definition_change_cannot_cancel_a_prepared_operation(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    status, buffer = scope.register(host, [8])
    scope.check(status)
    scope.cpu_begin(buffer, make_access(flags=3))
    assert runtime.fort_scope_forget_definition(scope.handle, buffer) == 8
    scope.cpu_end(buffer)
    scope.close()


@pytest.mark.native
def test_invalid_partial_initialization_is_rejected(runtime):
    scope = Scope(runtime)
    host = (c.c_double * 8)(*range(8))
    status, _ = scope.register(host, [8], defined=[([0], [9])])
    assert status == 1
    status, buffer = scope.register(host, [8], defined=[])
    scope.check(status)
    assert (
        runtime.fort_scope_host_begin(
            scope.handle, buffer, c.byref(make_access(flags=1))
        )
        == 7
    )
    scope.close()


@pytest.mark.native
def test_declared_device_budget_evicts_dirty_cache_and_keeps_native_continuation(
    runtime,
):
    scope = Scope(runtime)
    host, other = (c.c_double * 8)(*range(8)), (c.c_double * 8)()
    status, first = scope.register(host, [8])
    scope.check(status)
    status, second = scope.register(other, [8], identity=2, initialized=False)
    scope.check(status)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 64))
    device = scope.gpu_begin(first, make_access(flags=3))
    for i in range(8):
        device[i] += 100
    scope.gpu_end(first)
    assert runtime.fort_scope_set_device_budget(scope.handle, 128) == 8
    pointer = c.c_void_p()
    scope.check(
        runtime.fort_scope_device_begin(
            scope.handle,
            second,
            c.byref(make_access(flags=6)),
            c.byref(pointer),
        )
    )
    assert (
        scope.stats().allocated_bytes == scope.stats().peak_device_bytes == 64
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
    status, buffer = scope.register(host, [8])
    scope.check(status)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 0))
    assert (
        runtime.fort_scope_device_begin(
            scope.handle,
            buffer,
            c.byref(make_access(flags=1)),
            c.byref(c.c_void_p()),
        )
        == 4
    )
    assert scope.stats().allocations == 0
    scope.cpu_begin(buffer, make_access(flags=1))
    scope.cpu_end(buffer)
    scope.close()
