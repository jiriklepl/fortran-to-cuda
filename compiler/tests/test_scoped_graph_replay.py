"""
Observation and retirement of the CPU reference backend, and the graph cache on
a simulated CUDA backend.
"""

# ruff: noqa: F811 - imported pytest fixture.
from __future__ import annotations

import ctypes as c
import os
import shutil
import subprocess

import pytest

from compiler.tests.source_paths import SCOPED
from compiler.tests.test_scoped_access_batch import Binding
from compiler.tests.test_scoped_runtime import (  # noqa: F401
    RUNTIME,
    SIZE,
    TOKEN,
    Scope,
    make_access,
    runtime,
)


class Kernel(c.Structure):
    _fields_ = [
        ("version", c.c_uint32),
        ("reserved", c.c_uint32),
        ("function", c.c_void_p),
        ("grid", c.c_uint32 * 3),
        ("block", c.c_uint32 * 3),
        ("shared_bytes", SIZE),
        ("arguments", c.POINTER(c.c_void_p)),
        ("argument_count", SIZE),
    ]


class GraphStats(c.Structure):
    _fields_ = [("version", c.c_uint32), ("reserved", c.c_uint32)] + [
        (name, TOKEN)
        for name in (
            "creations",
            "instantiations",
            "rebuilds",
            "submissions",
            "replays",
            "parameter_updates",
            "logical_kernels",
            "live_graphs",
            "destructions",
        )
    ]


class Task(c.Structure):
    _fields_ = [
        ("kernel", Kernel),
        ("bindings", c.POINTER(Binding)),
        ("binding_count", SIZE),
    ]


@pytest.fixture
def graphs(runtime):
    runtime.fort_scope_graph_stats_get_v1.argtypes = [
        TOKEN,
        c.POINTER(GraphStats),
    ]
    runtime.fort_scope_graph_enqueue_v1.argtypes = [
        TOKEN,
        TOKEN,
        c.POINTER(Task),
        c.POINTER(SIZE),
    ]
    runtime.fort_scope_device_reserve_many_v1.argtypes = [
        TOKEN,
        c.POINTER(TOKEN),
        SIZE,
        c.POINTER(c.c_void_p),
    ]
    runtime.fort_scope_observe_v1.argtypes = [TOKEN, c.POINTER(TOKEN), SIZE]
    runtime.fort_scope_discard_v1.argtypes = (
        runtime.fort_scope_retire_v1.argtypes
    ) = [TOKEN, TOKEN]
    return runtime


def read_graph_stats(scope):
    result = GraphStats()
    scope.check(
        scope.lib.fort_scope_graph_stats_get_v1(scope.handle, c.byref(result))
    )
    assert result.version == 1
    return result


def make_kernel():
    """
    Make a valid launch descriptor: one block of 32 threads, no arguments, and
    the stand-in address 1 for the device function.
    """
    return Kernel(
        1,
        0,
        1,
        (c.c_uint32 * 3)(1, 1, 1),
        (c.c_uint32 * 3)(32, 1, 1),
        0,
        None,
        0,
    )


@pytest.mark.native
@pytest.mark.parametrize(
    "invalid",
    ["key", "version", "reserved", "function", "grid", "block", "arguments"],
)
def test_invalid_groups_fail_before_cuda(graphs, invalid):
    scope = Scope(graphs)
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
        graphs.fort_scope_graph_enqueue_v1(
            scope.handle, key, c.byref(task), None
        )
        == 1
    )
    assert read_graph_stats(scope).creations == scope.stats().launches == 0
    scope.close()


@pytest.mark.native
def test_observation_batches_partial_defined_resources(graphs):
    scope = Scope(graphs)
    arrays = []
    middle = [([2], [6])]
    for identity in range(1, 4):
        host = (c.c_double * 8)(*range(8))
        status, handle = scope.register(
            host, [8], identity=identity, initialized=False
        )
        scope.check(status)
        device = scope.gpu_begin(
            handle, make_access(write=middle, overwrite=middle)
        )
        for i in range(2, 6):
            device[i] = identity * 100 + i
        scope.gpu_end(handle)
        arrays.append((host, handle))
    handles = (TOKEN * 3)(*(handle.value for _, handle in arrays))
    before = scope.stats()
    scope.check(graphs.fort_scope_observe_v1(scope.handle, handles, 3))
    assert scope.stats().waits == before.waits + 1
    assert scope.stats().downloads == before.downloads + 3
    for identity, (host, handle) in enumerate(arrays, 1):
        assert list(host) == [
            0,
            1,
            *[identity * 100 + i for i in range(2, 6)],
            6,
            7,
        ]
        assert (
            graphs.fort_scope_host_begin(
                scope.handle, handle, c.byref(make_access(flags=1))
            )
            == 7
        )
    scope.close()


@pytest.mark.native
def test_invalid_observation_does_not_publish_earlier_resource(graphs):
    scope = Scope(graphs)
    host = (c.c_double * 8)(*range(8))
    status, handle = scope.register(host, [8])
    scope.check(status)
    device = scope.gpu_begin(handle, make_access(flags=3))
    device[0] = 1000
    scope.gpu_end(handle)
    before = bytes(scope.stats())
    for other, expected in [(2**63, 2), (handle.value, 3)]:
        assert (
            graphs.fort_scope_observe_v1(
                scope.handle, (TOKEN * 2)(handle.value, other), 2
            )
            == expected
        )
        assert bytes(scope.stats()) == before
        assert host[0] == 0
    scope.check(
        graphs.fort_scope_observe_v1(scope.handle, (TOKEN * 1)(handle.value), 1)
    )
    assert host[0] == 1000
    scope.close()


@pytest.mark.native
def test_discard_and_retire_avoid_dead_value_publication(graphs):
    scope = Scope(graphs)
    host = (c.c_double * 8)(*range(8))
    status, handle = scope.register(host, [8])
    scope.check(status)
    device = scope.gpu_begin(handle, make_access(flags=3))
    device[0] = 1000
    scope.gpu_end(handle)
    before = scope.stats()
    scope.check(graphs.fort_scope_discard_v1(scope.handle, handle))
    assert scope.stats().downloads == before.downloads
    assert scope.stats().waits == before.waits
    assert (
        graphs.fort_scope_host_begin(
            scope.handle, handle, c.byref(make_access(flags=1))
        )
        == 7
    )
    device = scope.gpu_begin(handle, make_access(flags=6))
    for i in range(8):
        device[i] = 2000 + i
    scope.gpu_end(handle)
    assert scope.stats().allocations == 1
    scope.check(graphs.fort_scope_retire_v1(scope.handle, handle))
    assert scope.stats().downloads == 0
    assert scope.stats().allocated_bytes == 0
    assert list(host) == list(range(8))
    assert (
        graphs.fort_scope_host_begin(
            scope.handle, handle, c.byref(make_access(flags=1))
        )
        == 2
    )
    scope.close()


@pytest.mark.native
def test_retirement_and_discard_reject_active_access_and_empty_observation_is_independent(
    graphs,
):
    scope = Scope(graphs)
    host = (c.c_double * 8)(*range(8))
    status, handle = scope.register(host, [8])
    scope.check(status)
    scope.gpu_begin(handle, make_access(flags=1))
    assert graphs.fort_scope_discard_v1(scope.handle, handle) == 8
    assert graphs.fort_scope_retire_v1(scope.handle, handle) == 8
    scope.gpu_end(handle)
    before = scope.stats().waits
    scope.check(graphs.fort_scope_observe_v1(scope.handle, None, 0))
    assert scope.stats().waits == before
    scope.check(graphs.fort_scope_retire_v1(scope.handle, handle))
    assert scope.stats().waits == before + 1
    scope.close()


@pytest.mark.native
def test_reservation_changes_only_storage(graphs):
    scope = Scope(graphs)
    host = (c.c_double * 8)()
    status, handle = scope.register(host, [8], initialized=False)
    scope.check(status)
    pointer, again = c.c_void_p(), c.c_void_p()
    scope.check(
        graphs.fort_scope_device_reserve_many_v1(
            scope.handle, c.byref(handle), 1, c.byref(pointer)
        )
    )
    scope.check(
        graphs.fort_scope_device_reserve_many_v1(
            scope.handle, c.byref(handle), 1, c.byref(again)
        )
    )
    assert pointer.value == again.value
    assert scope.stats().allocations == 1
    assert scope.stats().uploads == scope.stats().downloads == 0
    assert (
        graphs.fort_scope_host_begin(
            scope.handle, handle, c.byref(make_access(flags=1))
        )
        == 7
    )
    scope.close()


@pytest.fixture(scope="module")
def simulated_cuda(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")

    directory = tmp_path_factory.mktemp("simulated_graph_cuda")
    sources = SCOPED / "simulated_graphs"
    target = directory / "run"
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(sources),
            "-I",
            str(RUNTIME),
            str(sources / "client.cpp"),
            "-o",
            str(target),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return target


@pytest.mark.native
@pytest.mark.parametrize(
    "mode",
    [
        "replay",
        "topology",
        "observe",
        "keys",
        "create",
        "node",
        "instantiate",
        "update",
        "launch",
        "parameter_cache",
        "parameter_cache_failure",
    ],
)
def test_simulated_cuda_graph_cache(simulated_cuda, mode):
    result = subprocess.run(
        [str(simulated_cuda), mode], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.native
@pytest.mark.parametrize(
    ("mode", "capacity"),
    [
        ("bounded", "32"),
        ("default", None),
        ("eviction_failure", "1"),
        ("replacement_failure", None),
    ],
)
def test_graph_cache_keeps_sequences_reached_last(
    simulated_cuda, mode, capacity
):
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != "FORT_SCOPE_GRAPH_CACHE"
    }
    if capacity is not None:
        environment["FORT_SCOPE_GRAPH_CACHE"] = capacity
    result = subprocess.run(
        [str(simulated_cuda), mode],
        capture_output=True,
        text=True,
        env=environment,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.native
@pytest.mark.parametrize("capacity", ["-5", "0", "eight", "32 sequences"])
def test_graph_cache_keeps_default_count_for_invalid_count(
    simulated_cuda, capacity
):
    result = subprocess.run(
        [str(simulated_cuda), "default"],
        capture_output=True,
        text=True,
        env={**os.environ, "FORT_SCOPE_GRAPH_CACHE": capacity},
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
