"""Build and call the scoped runtime through its public ABI."""

from __future__ import annotations

import ctypes as c
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from compiler.emission.common.resources import read_scoped_runtime
from compiler.resident.build import fill_cache_entry
from compiler.tests.resident_application_support import find_fortran_compiler
from compiler.tests.source_paths import SCOPED

_, manifest = read_scoped_runtime()
RECTANGLE_LIMIT = manifest["rectangle_limit"]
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


class ExternalBinding(c.Structure):
    _fields_ = [
        ("buffer", TOKEN),
        ("type", c.c_uint32),
        ("rank", c.c_uint32),
        ("element_bytes", SIZE),
        ("access", Access),
    ]


class View(c.Structure):
    _fields_ = [
        ("buffer", TOKEN),
        ("generation", TOKEN),
        ("type", c.c_uint32),
        ("rank", c.c_uint32),
        ("element_bytes", SIZE),
        ("bytes", SIZE),
        ("extents", c.POINTER(SIZE)),
        ("strides", c.POINTER(SIZE)),
        ("lower_bounds", c.POINTER(c.c_int64)),
        ("device", c.c_void_p),
    ]


class Call(c.Structure):
    _fields_ = [
        ("version", c.c_uint32),
        ("reserved", c.c_uint32),
        ("bindings", c.POINTER(ExternalBinding)),
        ("binding_count", SIZE),
        ("workspace_lease", TOKEN),
        ("workspace_bytes", SIZE),
    ]


class Report(c.Structure):
    _fields_ = [
        ("version", c.c_uint32),
        ("status", c.c_int32),
        ("started", c.c_uint32),
        ("committed", c.c_uint32),
    ]


Worker = c.CFUNCTYPE(
    c.c_int, c.c_void_p, c.POINTER(View), SIZE, c.c_void_p, c.POINTER(c.c_int)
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


class QueueStats(c.Structure):
    _fields_ = [
        (name, c.c_uint32)
        for name in ("version", "queue_enabled", "graphs_enabled", "reserved")
    ] + [
        (name, TOKEN)
        for name in (
            "accepted_tasks",
            "submissions",
            "conflict_flushes",
            "explicit_flushes",
            "pending_tasks",
            "peak_pending_tasks",
            "copied_argument_bytes",
            "direct_submissions",
            "direct_kernels",
            "graph_resource_fallbacks",
        )
    ]


class Member(c.Structure):
    _fields_ = [("bindings", c.POINTER(Binding)), ("binding_count", SIZE)]


class CompletionStats(c.Structure):
    _fields_ = [("version", c.c_uint32), ("reserved", c.c_uint32)] + [
        (name, TOKEN)
        for name in (
            "event_records",
            "event_queries",
            "event_waits",
            "stream_waits",
            "created_events",
            "reused_events",
            "independent_host_tasks",
        )
    ]


class Residency(c.Structure):
    _fields_ = [(name, c.c_uint32) for name in ("version", "reserved")] + [
        (name, TOKEN)
        for name in (
            "reserve_batches",
            "requested_resources",
            "reuse_hits",
            "evictions",
            "evicted_bytes",
            "dirty_evictions",
            "dirty_download_bytes",
            "pressure_flushes",
        )
    ]


_STATS = {
    Stats: "fort_scope_stats_get",
    Residency: "fort_scope_residency_stats_get_v1",
    GraphStats: "fort_scope_graph_stats_get_v1",
    QueueStats: "fort_scope_graph_queue_stats_get_v1",
    CompletionStats: "fort_scope_completion_stats_get_v1",
}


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


class Registration(NamedTuple):
    """The status and buffer returned by a registration attempt."""

    status: Status
    buffer: TOKEN


class Scope:
    def __init__(self, library):
        self.lib, self.handle = library, TOKEN()
        self.check(library.fort_scope_create(0, c.byref(self.handle)))
        self.references = []

    def check(self, status):
        assert status == 0, self.lib.fort_scope_error().decode()

    def register(self, values, shape, **options):
        """Register a REAL64 array and return its buffer."""
        registration = self.try_register(values, shape, **options)
        self.check(registration.status)
        return registration.buffer

    def try_register(
        self,
        values,
        shape,
        *,
        identity=1,
        generation=1,
        initialized=True,
        lower=None,
        defined=None,
    ) -> Registration:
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
            status = self.begin_host_access(buffer, effects)
            if not status:
                status = self.lib.fort_scope_host_end(self.handle, buffer)
        return Registration(Status(status), buffer)

    def begin_device_access(self, buffer, effects) -> Status:
        """Begin a device access and return its status unchecked."""
        return Status(
            self.lib.fort_scope_device_begin(
                self.handle, buffer, c.byref(effects), c.byref(c.c_void_p())
            )
        )

    def begin_host_access(self, buffer, effects) -> Status:
        """Begin a host access and return its status unchecked."""
        return Status(
            self.lib.fort_scope_host_begin(
                self.handle, buffer, c.byref(effects)
            )
        )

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
        self.check(self.begin_host_access(buffer, effects))

    def cpu_end(self, buffer):
        self.check(self.lib.fort_scope_host_end(self.handle, buffer))

    def read_stats(
        self,
        kind: type[
            Stats | Residency | GraphStats | QueueStats | CompletionStats
        ] = Stats,
    ):
        """Read counters and check the version of each extension."""
        out = kind()
        get_stats = getattr(self.lib, _STATS[kind])
        self.check(get_stats(self.handle, c.byref(out)))
        if kind is not Stats:
            assert out.version == 1
        return out

    def close(self):
        self.check(self.lib.fort_scope_close(self.handle))


def pack(*bindings):
    return (Binding * len(bindings))(
        *(Binding(handle, effects) for handle, effects in bindings)
    )


def begin(scope, bindings, *, device=False, outputs=None):
    return scope.lib.fort_scope_access_begin_v1(
        scope.handle, bindings, len(bindings), device, outputs
    )


class RegisteredVector(NamedTuple):
    """A REAL64 vector in host storage and its registered buffer."""

    host: c.Array[c.c_double]
    buffer: TOKEN


def register(scope, identity, values, **options) -> RegisteredVector:
    """Register a REAL64 vector and return its host storage and buffer."""
    host = (c.c_double * len(values))(*values)
    buffer = scope.register(host, [len(values)], identity=identity, **options)
    return RegisteredVector(host, buffer)


class ExternalResult(NamedTuple):
    """The status and report of an external call."""

    status: int
    report: Report


def execute(scope, bindings, worker, *, lease=0, workspace=0) -> ExternalResult:
    """
    Run `worker` as an external call on the arrays of `bindings`.

    The call uses `workspace` bytes of the workspace claim `lease`.
    Return the status of `fort_scope_external_execute_v1` and its report.
    """
    packed = (ExternalBinding * len(bindings))(*bindings)
    descriptor = Call(1, 0, packed, len(bindings), lease, workspace)
    callback, report = Worker(worker), Report()
    status = scope.lib.fort_scope_external_execute_v1(
        scope.handle, c.byref(descriptor), callback, None, c.byref(report)
    )
    return ExternalResult(status, report)


def make_binding(handle, effects):
    """
    Make the binding of `handle`, a one-dimensional REAL64 array, to an
    external call that accesses it as `effects` say.
    """
    return ExternalBinding(handle, 2, 1, 8, effects)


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


def reserve(scope, identity, *, initialized=False, size=8) -> RegisteredVector:
    """
    Register an array of the `size` values 0 to `size` - 1 under the identity
    `identity`, and reserve its device storage.

    Return the host values and the handle.
    """
    vector = register(scope, identity, range(size), initialized=initialized)
    pointer = c.c_void_p()
    scope.check(
        scope.lib.fort_scope_device_reserve_many_v1(
            scope.handle, c.byref(vector.buffer), 1, c.byref(pointer)
        )
    )
    return vector


def enqueue(scope, key, bindings, *, scalar=7):
    """
    Queue a launch under the key `key` that accesses the arrays of `bindings`
    and takes the one argument `scalar`; return the status.
    """
    value = c.c_int(scalar)
    arguments = (c.c_void_p * 1)(c.addressof(value))
    descriptor = make_kernel()
    descriptor.arguments, descriptor.argument_count = arguments, 1
    task = Task(descriptor, bindings, len(bindings))
    sizes = (SIZE * 1)(c.sizeof(value))
    return scope.lib.fort_scope_graph_enqueue_v1(
        scope.handle, key, c.byref(task), sizes
    )


def read_evidence(stderr: str) -> list[dict[str, Any]]:
    """Read the evidence records that a run traced to its error output."""
    return [
        json.loads(line.removeprefix("FORT_SCOPED evidence "))
        for line in stderr.splitlines()
        if line.startswith("FORT_SCOPED evidence ")
    ]


def load_scoped_library(path: Path | str, *, reference: bool = False) -> c.CDLL:
    """Load a runtime client library with the signatures of scoped_runtime.h."""
    lib = c.CDLL(str(path))
    lib.fort_scope_error.restype = c.c_char_p
    lib.fort_scope_error.argtypes = []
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
        "execution_error": [TOKEN, c.c_char_p],
        "domain_workspace_reserve_v1": [TOKEN, SIZE, c.POINTER(TOKEN)],
        "domain_workspace_release_v1": [TOKEN, TOKEN],
        "access_begin_v1": [
            TOKEN,
            c.POINTER(Binding),
            SIZE,
            c.c_int,
            c.POINTER(c.c_void_p),
        ],
        "domain_device_get_v1": [TOKEN, c.POINTER(c.c_int)],
        "domain_workspace_resize_v1": [TOKEN, TOKEN, SIZE],
        "retire_v1": [TOKEN, TOKEN],
        "external_execute_v1": [
            TOKEN,
            c.POINTER(Call),
            Worker,
            c.c_void_p,
            c.POINTER(Report),
        ],
        "trace_set_v1": [TOKEN, c.c_uint32, c.c_char_p, c.c_char_p, c.c_void_p],
        "graph_enqueue_v1": [TOKEN, TOKEN, c.POINTER(Task), c.POINTER(SIZE)],
        "device_reserve_many_v1": [
            TOKEN,
            c.POINTER(TOKEN),
            SIZE,
            c.POINTER(c.c_void_p),
        ],
        "observe_v1": [TOKEN, c.POINTER(TOKEN), SIZE],
        "discard_v1": [TOKEN, TOKEN],
        "graph_enqueue_members_v1": [
            TOKEN,
            TOKEN,
            c.POINTER(Kernel),
            c.POINTER(SIZE),
            c.POINTER(Member),
            SIZE,
        ],
        "graph_flush_v1": [TOKEN],
        "graph_queue_cancel_v1": [TOKEN],
        "recycle_v1": [TOKEN, TOKEN],
        "write_version_v1": [TOKEN, c.POINTER(TOKEN), SIZE, c.POINTER(TOKEN)],
        "original_host_begin_v1": [TOKEN, c.POINTER(Binding), SIZE],
    }
    for name, signature in signatures.items():
        getattr(lib, "fort_scope_" + name).argtypes = signature
    lib.fort_scope_trace_set_v1.restype = None
    for kind, getter in _STATS.items():
        getattr(lib, getter).argtypes = [TOKEN, c.POINTER(kind)]
    if reference:
        lib.fort_scope_test_reference_bytes.argtypes = []
        lib.fort_scope_test_reference_bytes.restype = SIZE
        lib.fort_scope_test_parsed_access_lists.argtypes = [
            TOKEN,
            c.POINTER(SIZE),
            c.POINTER(SIZE),
        ]
        lib.entry_read.argtypes = [TOKEN, c.POINTER(TOKEN), SIZE]
        lib.entry_rebegin.argtypes = lib.entry_cancel.argtypes = [TOKEN, TOKEN]
        lib.entry_export.argtypes = [
            TOKEN,
            TOKEN,
            c.POINTER(Binding),
            SIZE,
            c.POINTER(SIZE),
        ]
    return lib


def run_build(command, *, directory: Path):
    """Run one build step and show its output on failure."""
    result = subprocess.run(
        command, cwd=directory, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


def build_reference_runtime(cache: Path) -> Path:
    """Share one reference object and library across all workers of this run."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")

    def fill(directory: Path):
        flags = [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-pthread",
            "-fopenmp",
            "-DFORT_SCOPE_CPU_TEST",
            "-DFORT_SCOPE_TEST_FAULTS",
            "-I",
            RUNTIME,
        ]
        run_build(
            [
                *flags,
                "-x",
                "c++",
                "-c",
                RUNTIME / "scoped_runtime.cu",
                "-o",
                "runtime.o",
            ],
            directory=directory,
        )
        run_build(
            [
                *flags,
                "-shared",
                "runtime.o",
                SCOPED / "access_batch.cpp",
                "-o",
                "runtime.so",
            ],
            directory=directory,
        )

    return fill_cache_entry(cache, "scoped-reference", fill)


@dataclass(frozen=True)
class ScopedCudaRuntime:
    """The shared CUDA object and the nvcc command that built it."""

    nvcc: tuple[str, ...]
    runtime_object: Path

    def build_scoped_client(
        self, directory: Path, *sources: Path, options: tuple[str, ...] = ()
    ) -> Path:
        """Compile sources separately, then link the shared object."""
        objects = []
        for source in sources:
            target = directory / (source.stem + ".o")
            run_build(
                [
                    *self.nvcc,
                    *options,
                    "-I",
                    RUNTIME,
                    "-I",
                    SCOPED,
                    "-DFORT_SCOPE_TEST_FAULTS",
                    "-c",
                    source,
                    "-o",
                    target,
                ],
                directory=directory,
            )
            objects.append(target)
        executable = directory / "run"
        run_build(
            [*self.nvcc, *objects, self.runtime_object, "-o", executable],
            directory=directory,
        )
        return executable

    def build_fortran_client(
        self, directory: Path, helper: Path, program: Path, *options: str
    ) -> Path:
        """Build both domain modules with this client's Fortran checks."""
        fortran = find_fortran_compiler()
        if not fortran:
            pytest.skip("CUDA/Fortran toolchain unavailable")
        openmp = "-fopenmp" in options
        flags = ["-Xcompiler=-fopenmp"] if openmp else []
        run_build(
            [*self.nvcc, *flags, "-I", RUNTIME, "-c", helper, "-o", "helper.o"],
            directory=directory,
        )
        objects = []
        for source in (
            RUNTIME / "scoped_memory.f90",
            RUNTIME / "resident_domain.f90",
            program,
        ):
            target = source.stem + ".o"
            run_build(
                [
                    fortran,
                    "-ffree-line-length-none",
                    *options,
                    "-c",
                    source,
                    "-o",
                    target,
                ],
                directory=directory,
            )
            objects.append(target)
        executable = directory / "run"
        libraries = ["-lgfortran", "-lgomp"] if openmp else ["-lgfortran"]
        run_build(
            [
                *self.nvcc,
                "helper.o",
                self.runtime_object,
                *objects,
                *libraries,
                "-o",
                executable,
            ],
            directory=directory,
        )
        return executable


def build_cuda_runtime(cache: Path) -> ScopedCudaRuntime:
    """Build without probing for a device so host-only clients can run."""
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit unavailable")
    arch = os.environ.get("FORT_TEST_CUDA_ARCH", "sm_86")
    command = (nvcc, "-std=c++17", "-ccbin", host, f"-arch={arch}")

    def fill(directory: Path):
        run_build(
            [
                *command,
                "-Xcompiler=-fPIC,-fopenmp",
                "-DFORT_SCOPE_TEST_FAULTS",
                "-c",
                RUNTIME / "scoped_runtime.cu",
                "-o",
                "runtime.o",
            ],
            directory=directory,
        )

    entry = fill_cache_entry(cache, "scoped-cuda", fill)
    return ScopedCudaRuntime(command, entry / "runtime.o")


def run_client(
    executable: Path,
    mode: str | None = None,
    environment: dict[str, str] | None = None,
    *,
    skip_unavailable: bool = True,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    """Require success, allowing a no-device exit only for GPU clients."""
    command = [str(executable)]
    if mode is not None:
        command.append(mode)
    result = subprocess.run(
        command,
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if skip_unavailable and result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
    return result
