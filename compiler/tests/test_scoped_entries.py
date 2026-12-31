"""
Generated modules share the public runtime, retaining original coordinates.
"""

from __future__ import annotations

import ctypes as c
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.build import fill_cache_entry
from compiler.tests.cli_support import (
    ROOT,
    assert_standalone_outputs,
    run_compiler,
)
from compiler.tests.native_support import compile_cuda
from compiler.tests.resident_application_support import find_fortran_compiler
from compiler.tests.scoped_runtime_support import (
    SIZE,
    TOKEN,
    Layout,
    Scope,
    Status,
    load_scoped_library,
    make_access,
    read_evidence,
)
from compiler.tests.source_paths import NATIVE, SCOPED

ENTRIES = SCOPED / "entries"
HOST_COHERENCE = NATIVE / "native_host_coherence.f90"
DEVICE_BOUNDS = NATIVE / "device_bounds/native_device_bounds.f90"
SOURCES = (
    ENTRIES / "producer.f90",
    ENTRIES / "integer_host_setup.f90",
    ENTRIES / "consumer.f90",
    ENTRIES / "guarded.f90",
    ENTRIES / "two_stage.f90",
    ENTRIES / "guarded_value.f90",
    ENTRIES / "guarded_index.f90",
    ENTRIES / "guarded_host.f90",
    ENTRIES / "guarded_condition.f90",
    ENTRIES / "inner_loop_scalar.f90",
    HOST_COHERENCE,
    DEVICE_BOUNDS,
)


def _run(command, *, directory, env=None):
    result = subprocess.run(
        command,
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


class GeneratedEntries(NamedTuple):
    """What the `generated` fixture builds."""

    # The directory that holds generated sources, outputs and libraries.
    directory: Path

    # One library of every generated entry, the runtime and `gpu_count`.
    library: c.CDLL

    # The compiler's JSON report for each Fortran subroutine, by its name.
    reports: dict

    # The original `native_host_coherence` and `native_device_bounds`,
    # compiled natively and called through `reference_host` and
    # `reference_bounds`.
    native: c.CDLL


def _build_entries(directory, scoped_cuda, fortran):
    checkout = directory / "independent-compiler"
    shutil.copytree(
        ROOT / "compiler",
        checkout / "compiler",
        ignore=shutil.ignore_patterns("__pycache__", ".*cache", "_local"),
    )
    env = {**os.environ, "PYTHONPATH": str(checkout)}
    objects, reports = [], {}
    for source in SOURCES:
        name = source.stem
        output = directory / name

        # This fixture must retain a protected native pass followed by a GPU
        # pass.
        # Fusion can legally merge guarded_value's two loops into one
        # native worker, which would stop exercising the mixed continuation.
        optimization = ["--opt-level", "0"] if name == "guarded_value" else []

        result = run_compiler(
            "--input",
            source,
            "--kernel",
            name,
            "--json",
            "--output-dir",
            output,
            *optimization,
            cwd=directory,
            env=env,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        reports[name] = json.loads(result.stdout)
        assert_standalone_outputs(output, reports[name]["outputs"])
        target = output / "shared.o"
        compile_cuda(
            scoped_cuda.nvcc,
            output / "shared_entry.cu",
            target,
            "-O2",
            "-Xcompiler=-fPIC,-fopenmp",
            base=output,
        )
        if name == "producer":
            _run(
                [
                    fortran,
                    "-c",
                    "-std=f2018",
                    str(output / "fort_scoped_memory.f90"),
                    "-o",
                    "memory-interface.o",
                ],
                directory=directory,
            )
        _run(
            [
                fortran,
                "-c",
                "-std=f2018",
                str(output / "shared_interface.f90"),
                "-o",
                str(output / "interface.o"),
            ],
            directory=directory,
        )
        objects.append(str(target))
    objects.append(str(scoped_cuda.runtime_object))
    probe = directory / "probe.cu"
    probe.write_text(
        '#include <cuda_runtime.h>\nextern "C" int gpu_count() { int n=0; return cudaGetDeviceCount(&n)==cudaSuccess?n:0; }\n'
    )
    objects.append(str(directory / "probe.o"))
    compile_cuda(
        scoped_cuda.nvcc,
        probe,
        directory / "probe.o",
        "-Xcompiler=-fPIC",
        base=directory,
    )
    library = directory / "generated.so"
    _run(
        [
            *scoped_cuda.nvcc,
            "-Xcompiler=-fopenmp",
            "-shared",
            *objects,
            "-o",
            str(library),
        ],
        directory=directory,
    )
    # Native references are compiled from the original source, not generated IR.
    reference = ENTRIES / "reference.f90"
    native = directory / "reference.so"
    _run(
        [
            fortran,
            "-shared",
            "-fPIC",
            str(HOST_COHERENCE),
            str(DEVICE_BOUNDS),
            str(reference),
            "-o",
            str(native),
        ],
        directory=directory,
    )

    (directory / "reports.json").write_text(json.dumps(reports))


@pytest.fixture(scope="module", name="generated")
def build_generated_entries(build_cache, scoped_cuda):
    fortran = find_fortran_compiler()
    if not fortran:
        pytest.skip("CUDA/Fortran toolchain unavailable")

    directory = fill_cache_entry(
        build_cache,
        "scoped-entries",
        lambda entry: _build_entries(entry, scoped_cuda, fortran),
    )
    reports = json.loads((directory / "reports.json").read_text())
    lib = load_scoped_library(directory / "generated.so")
    for source in SOURCES:
        report = reports[source.stem]
        assert report["artifact_schema_version"] == 2
        assert "offload" not in report
        assert all(
            item["role"] in {"common_runtime", "shared_entry"}
            for item in report["build_sources"]
        )
        assert report["scoped"]["abi_version"] == 2
        assert report["scoped"]["entry_abi_version"] == 3
        assert report["scoped"]["runtime"]["link_once"] is True
        assert (
            report["scoped"]["runtime"]["runtime_id"]
            == reports["producer"]["scoped"]["runtime"]["runtime_id"]
        )
        shared = report["scoped"]
        function = getattr(lib, shared["entry"])
        dtype = {
            "integer": c.c_int,
            "real": c.c_double,
            "real32": c.c_float,
            "logical": c.c_bool,
        }
        function.argtypes = [
            TOKEN,
            c.c_int,
            *[TOKEN for _ in shared["array_parameters"]],
            *[
                c.POINTER(dtype[s["dtype"]])
                for s in shared["scalar_parameters"]
            ],
        ]

    native = directory / "reference.so"
    return GeneratedEntries(directory, lib, reports, c.CDLL(str(native)))


def invoke(scope, reports, entry, buffers, scalars, mode):
    """
    Call the shared entry generated for the Fortran subroutine `entry`, and
    check that it succeeds.

    `mode` is 0 to run it on the host and 1 to run it on the GPU.
    """
    function = getattr(scope.lib, reports[entry]["scoped"]["entry"])
    scope.check(
        function(scope.handle, mode, *buffers, *[c.byref(s) for s in scalars])
    )


def require_gpu(lib):
    if not lib.gpu_count():
        pytest.skip("CUDA device unavailable")


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize(
    ("count", "limit"), [(16, 16), (16, 4), (16, 1), (0, 0)]
)
def test_local_integer_setup_preserves_device_values_and_zero_trip_paths(
    generated, mode, count, limit
):
    _, lib, reports, _ = generated
    if mode:
        require_gpu(lib)

    scope = Scope(lib)
    a, b = (c.c_double * 16)(*([-9] * 16)), (c.c_double * 16)(*([-7] * 16))
    handles = []
    for identity, values in enumerate((a, b), 1):
        handle = scope.register(
            values, [16], identity=identity, initialized=True
        )
        handles.append(handle)
    invoke(
        scope,
        reports,
        "integer_host_setup",
        handles,
        [c.c_int(count), c.c_int(limit)],
        mode,
    )
    scope.check(lib.fort_scope_wait(scope.handle))
    stats = scope.read_stats()
    assert stats.downloads == 0
    assert stats.launches == (int(count > 0) + int(limit > 1)) * mode
    scope.close()
    assert list(a) == [i + 1 if i < count else -9 for i in range(16)]
    assert list(b) == [i + 3 if 1 <= i < limit else -7 for i in range(16)]


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [-1, 2])
def test_entry_rejects_mode_other_than_host_or_device(generated, mode):
    _, lib, reports, _ = generated
    assert reports["producer"]["scoped"]["modes"] == {"native": 0, "gpu": 1}
    scope = Scope(lib)
    n = c.c_int(16)
    a = (c.c_double * 16)(*range(16))
    b = (c.c_double * 16)(*([-99] * 16))
    handles = []
    for identity, values in enumerate((a, b), 1):
        handle = scope.register(
            values,
            [16],
            identity=identity,
            initialized=identity == 1,
            lower=[-2],
        )
        handles.append(handle)
    function = getattr(lib, reports["producer"]["scoped"]["entry"])
    assert function(scope.handle, mode, *handles, c.byref(n)) == 1
    assert lib.fort_scope_error() == b"unknown shared execution mode"
    assert scope.read_stats().launches == scope.read_stats().allocations == 0
    scope.close()
    assert list(b) == [-99] * 16


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [0, 1])
def test_independent_generated_entries_and_cpu_mirrors(generated, mode):
    _, lib, reports, _ = generated
    if mode == 1:
        require_gpu(lib)

    scope = Scope(lib)
    n = c.c_int(16)
    a = (c.c_double * 16)(*[i * 0.25 + 1 for i in range(16)])
    b, out = (c.c_double * 16)(), (c.c_double * 16)()
    handles = []
    for i, values in enumerate([a, b, out]):
        handle = scope.register(
            values, [16], identity=i + 1, initialized=i == 0, lower=[-2]
        )
        handles.append(handle)
    invoke(scope, reports, "producer", handles[:2], [n], mode)
    invoke(scope, reports, "consumer", handles, [n], mode)
    scope.check(lib.fort_scope_wait(scope.handle))
    before = scope.read_stats()
    assert before.uploads == int(mode == 1)
    assert before.downloads == 0
    scope.cpu_begin(handles[1], make_access(flags=1))
    expected_b = [2 * a[i] + i - 2 for i in range(16)]
    assert list(b) == expected_b
    scope.cpu_end(handles[1])
    invoke(scope, reports, "consumer", handles, [n], mode)
    assert scope.read_stats().uploads == before.uploads
    scope.cpu_begin(handles[1], make_access(flags=3))
    for i in range(16):
        b[i] *= 10
    scope.cpu_end(handles[1])
    invoke(scope, reports, "consumer", handles, [n], mode)
    scope.check(lib.fort_scope_wait(scope.handle))
    stats = scope.read_stats()
    assert (stats.uploads, stats.downloads, stats.allocations) == (
        (2, 1, 3) if mode == 1 else (0, 0, 0)
    )
    scope.close()
    assert list(out) == [a[i] + 10 * expected_b[i] for i in range(16)]


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [0, 1])
def test_host_preparation_and_gpu_produced_bounds(generated, mode):
    _, lib, reports, native = generated
    if mode == 1:
        require_gpu(lib)

    scope = Scope(lib)
    shape = (6, 4, 5)
    host = (c.c_double * 120)(*[i * 0.125 for i in range(120)])
    expected = (c.c_double * 120)(*host)
    value, nx, ny, nz = c.c_double(0.75), *[c.c_int(k) for k in shape]
    native.reference_host(
        expected, c.byref(value), c.byref(nx), c.byref(ny), c.byref(nz)
    )
    buffer = scope.register(host, shape)
    invoke(
        scope,
        reports,
        "native_host_coherence",
        [buffer],
        [value, nx, ny, nz],
        mode,
    )
    scope.close()
    assert list(host) == list(expected)

    scope = Scope(lib)
    bounds, expected_bounds = (c.c_int * 4)(), (c.c_int * 4)()
    host, expected = (c.c_double * 8)(*range(8)), (c.c_double * 8)(*range(8))
    n = c.c_int(4)
    native.reference_bounds(expected_bounds, expected, c.byref(n))
    extents, lower = (SIZE * 1)(4), (c.c_int64 * 1)(1)
    layout = Layout(1, 3, 4, c.cast(bounds, c.c_void_p), extents, lower, 1)
    bound_handle = TOKEN()
    scope.check(
        lib.fort_scope_register(
            scope.handle, 2, 1, c.byref(layout), 0, c.byref(bound_handle)
        )
    )
    buffer = scope.register(host, [8])
    invoke(
        scope,
        reports,
        "native_device_bounds",
        [bound_handle, buffer],
        [n],
        mode,
    )
    scope.close()
    assert list(bounds) == list(expected_bounds)
    assert list(host) == list(expected)


@pytest.mark.cuda
def test_native_continuation_after_gpu_work_without_replay(
    generated, monkeypatch
):
    _, lib, reports, _ = generated
    require_gpu(lib)

    scope = Scope(lib)
    n = c.c_int(16)
    a = (c.c_double * 16)(*range(16))
    b, out = (c.c_double * 16)(), (c.c_double * 16)(*[99] * 16)
    handles = []
    for i, values in enumerate([a, b, out]):
        handle = scope.register(
            values, [16], identity=i + 1, initialized=i != 1, lower=[-2]
        )
        handles.append(handle)
    assert reports["two_stage"]["scoped"]["parallel_regions"] == 2
    monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_ALLOC_AFTER", "2")
    invoke(scope, reports, "two_stage", handles, [n], 1)
    stats = scope.read_stats()
    assert stats.launches == 1
    assert stats.allocations == 2
    scope.close()
    assert list(b) == [i + 1 for i in range(16)]
    assert list(out) == [99, *[2 * i for i in range(1, 16)]]


@pytest.mark.cuda
def test_unavailable_cuda_continues_natively_without_replay(
    tmp_path, generated
):
    directory, _, reports, _ = generated
    script = tmp_path / "no_device.py"
    producer = reports["producer"]["scoped"]["entry"]
    consumer = reports["consumer"]["scoped"]["entry"]
    script.write_text(f"""import ctypes as c
from compiler.tests.scoped_runtime_support import Scope, TOKEN, load_scoped_library
lib=load_scoped_library({str(directory / "generated.so")!r})
produce=getattr(lib,{producer!r})
consume=getattr(lib,{consumer!r})
produce.argtypes=[TOKEN,c.c_int,TOKEN,TOKEN,c.POINTER(c.c_int)]
consume.argtypes=[TOKEN,c.c_int,TOKEN,TOKEN,TOKEN,c.POINTER(c.c_int)]
scope=Scope(lib)
n=c.c_int(16)
a=(c.c_double*16)(*range(16))
b=(c.c_double*16)()
out=(c.c_double*16)()
handles=[]
for identity,values in enumerate([a,b,out],1):
    handle=scope.register(values,[16],identity=identity,initialized=identity==1,lower=[-2])
    handles.append(handle)
scope.check(produce(scope.handle,1,*handles[:2],c.byref(n)))
scope.check(consume(scope.handle,1,*handles,c.byref(n)))
stats=scope.read_stats()
assert stats.uploads==stats.downloads==stats.allocations==stats.launches==0
scope.close()
assert list(b)==[3*i-2 for i in range(16)]
assert list(out)==[4*i-2 for i in range(16)]
""")

    # A fresh process prevents a CUDA device initialized by other tests from
    # surviving the visibility change.
    _run(
        [sys.executable, str(script)],
        directory=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)},
    )


@pytest.mark.cuda
def test_guarded_reference_abi_never_reads_protected_bound(tmp_path, generated):
    directory, _, reports, _ = generated
    entry = reports["guarded"]["scoped"]["entry"]

    # A child contains any SIGSEGV to this test process.
    # The inaccessible bound proves non-evaluation, rather than relying on a
    # convenient sentinel value.
    script = tmp_path / "protected.py"
    script.write_text(f"""import ctypes as c
from compiler.tests.scoped_runtime_support import Scope, TOKEN, load_scoped_library
lib=load_scoped_library({str(directory / "generated.so")!r})
function=getattr(lib,{entry!r})
function.argtypes=[TOKEN,c.c_int,TOKEN,c.POINTER(c.c_int),c.POINTER(c.c_int)]
libc=c.CDLL(None)
libc.mmap.restype=c.c_void_p
libc.mmap.argtypes=[c.c_void_p,c.c_size_t,c.c_int,c.c_int,c.c_int,c.c_long]
pointer=libc.mmap(None,4096,0,0x22,-1,0)
assert pointer and pointer!=c.c_void_p(-1).value
for mode in [0,1]:
    scope=Scope(lib)
    array=(c.c_double*16)()
    buffer=scope.register(array,[4,4],initialized=False)
    n=c.c_int(0)
    scope.check(function(scope.handle,mode,buffer,c.byref(n),c.cast(pointer,c.POINTER(c.c_int))))
    stats=scope.read_stats()
    assert stats.uploads==stats.downloads==stats.allocations==stats.launches==0
    scope.close()
""")
    _run(
        [sys.executable, str(script)],
        directory=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)},
    )


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize(
    "entry", ["guarded_value", "guarded_index", "guarded_host"]
)
def test_active_worker_keeps_conditional_scalar_protected(
    tmp_path, generated, mode, entry
):
    directory, lib, reports, _ = generated
    if mode == 1:
        require_gpu(lib)

    public = reports[entry]["scoped"]
    assert [r["gpu_available"] for r in public["region_execution"]] == [
        entry == "guarded_host",
        True,
    ]
    assert public["region_execution"][0]["reason"] == (
        None
        if entry == "guarded_host"
        else "CUDA value capture would evaluate a protected scalar"
    )
    assert public["region_execution"][0]["protected_scalars"] == (
        [] if entry == "guarded_host" else ["protected"]
    )
    assert public["region_execution"][0]["native_footprints"] == (
        "whole-resource" if entry == "guarded_index" else "physical-sections"
    )

    # The first mapped domain is active, unlike the zero-trip bound test above.
    # A value ABI would fault even though its original IF is false.
    # The second worker proves that protecting this input does not disable the
    # whole entry.
    scalar_type = "c_double" if entry == "guarded_value" else "c_int"
    script = tmp_path / f"protected-{entry}-{mode}.py"
    script.write_text(f"""import ctypes as c
from compiler.tests.scoped_runtime_support import Scope, TOKEN, load_scoped_library
lib=load_scoped_library({str(directory / "generated.so")!r})
function=getattr(lib,{public["entry"]!r})
function.argtypes=[TOKEN,c.c_int,TOKEN,c.POINTER(c.c_int),c.POINTER(c.c_bool),c.POINTER(c.{scalar_type})]
libc=c.CDLL(None)
libc.mmap.restype=c.c_void_p
libc.mmap.argtypes=[c.c_void_p,c.c_size_t,c.c_int,c.c_int,c.c_int,c.c_long]
libc.munmap.argtypes=[c.c_void_p,c.c_size_t]
pointer=libc.mmap(None,4096,0,0x22,-1,0)
assert pointer and pointer!=c.c_void_p(-1).value
scope=Scope(lib)
array=(c.c_double*16)(*[7]*16)
buffer=scope.register(array,[16])
n,flag=c.c_int(16),c.c_bool(False)
scope.check(function(scope.handle,{mode},buffer,c.byref(n),c.byref(flag),c.cast(pointer,c.POINTER(c.{scalar_type}))))
scope.check(lib.fort_scope_wait(scope.handle))
assert scope.read_stats().launches=={int(mode == 1)}
scope.close()
assert list(array)==[8]*16
assert libc.munmap(pointer,4096)==0
""")
    _run(
        [sys.executable, str(script)],
        directory=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize(
    ("run", "n", "status", "values"),
    [
        (0, 1, Status.OK, [1, 2, 3, 4, 5, 6, 7, 8]),
        (1, 1, Status.DECLINED, [1, 2, 3, 4, 5, 6, 7, 8]),
        (1, 3, Status.OK, [1, 2, 3, 1, 2, 3, 7, 8]),
    ],
)
def test_entry_tests_condition_only_where_if_around_nest_holds(
    generated, mode, run, n, status, values
):
    _, lib, reports, _ = generated
    if mode:
        require_gpu(lib)

    scope = Scope(lib)
    a = (c.c_double * 8)(*range(1, 9))
    handle = scope.register(a, [8])
    function = getattr(lib, reports["guarded_condition"]["scoped"]["entry"])
    assert (
        function(
            scope.handle,
            mode,
            handle,
            c.byref(c.c_int(run)),
            c.byref(c.c_int(n)),
        )
        == status
    )
    scope.check(lib.fort_scope_wait(scope.handle))
    assert scope.read_stats().launches == int(
        mode == 1 and run > 0 and not status
    )
    scope.close()
    assert list(a) == values


@pytest.mark.cuda
def test_entry_reads_no_scalar_of_condition_behind_if_that_fails(
    tmp_path, generated
):
    directory, _, reports, _ = generated
    entry = reports["guarded_condition"]["scoped"]["entry"]

    # As in the test of the protected bound above, n is on a page that cannot
    # be read, and a child contains any SIGSEGV.
    script = tmp_path / "unread_condition.py"
    script.write_text(f"""import ctypes as c
from compiler.tests.scoped_runtime_support import Scope, TOKEN, load_scoped_library
lib=load_scoped_library({str(directory / "generated.so")!r})
function=getattr(lib,{entry!r})
function.argtypes=[TOKEN,c.c_int,TOKEN,c.POINTER(c.c_int),c.POINTER(c.c_int)]
libc=c.CDLL(None)
libc.mmap.restype=c.c_void_p
libc.mmap.argtypes=[c.c_void_p,c.c_size_t,c.c_int,c.c_int,c.c_int,c.c_long]
pointer=libc.mmap(None,4096,0,0x22,-1,0)
assert pointer and pointer!=c.c_void_p(-1).value
for mode in [0,1]:
    scope=Scope(lib)
    array=(c.c_double*8)(*range(1,9))
    buffer=scope.register(array,[8])
    run=c.c_int(0)
    scope.check(function(scope.handle,mode,buffer,c.byref(run),c.cast(pointer,c.POINTER(c.c_int))))
    scope.check(lib.fort_scope_wait(scope.handle))
    stats=scope.read_stats()
    assert stats.uploads==stats.downloads==stats.allocations==stats.launches==0
    scope.close()
    assert list(array)==list(range(1,9))
""")
    _run(
        [sys.executable, str(script)],
        directory=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [0, 1])
def test_entry_reads_scalar_that_nonempty_inner_loop_sets(generated, mode):
    _, lib, reports, _ = generated
    if mode:
        require_gpu(lib)

    # `Scope.register` registers REAL64 arrays only: `a` is an INTEGER array
    # with the lower bound 1.
    scope = Scope(lib)
    a = (c.c_int * 4)()
    extents, lower = (SIZE * 1)(4), (c.c_int64 * 1)(1)
    layout = Layout(1, 3, 4, c.cast(a, c.c_void_p), extents, lower, 1)
    handle = TOKEN()
    scope.check(
        lib.fort_scope_register(
            scope.handle, 1, 1, c.byref(layout), 1, c.byref(handle)
        )
    )
    invoke(scope, reports, "inner_loop_scalar", [handle], [], mode)
    scope.check(lib.fort_scope_wait(scope.handle))
    assert scope.read_stats().launches == mode
    scope.close()
    assert list(a) == [3, 4, 5, 6]


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [0, 1])
def test_fortran_generated_modules_with_changing_shapes(
    tmp_path, generated, mode
):
    directory, lib, reports, _ = generated
    if mode:
        require_gpu(lib)

    source = tmp_path / "fortran_caller.f90"
    source.write_text(
        dedent(f"""\
            program caller
              use iso_c_binding
              use fort_scoped_memory
              use scoped_client
              use {reports["producer"]["scoped"]["fortran_module"]}, only: produce=>run
              use {reports["consumer"]["scoped"]["fortran_module"]}, only: consume=>run
              implicit none
              real(c_double), allocatable, target :: a(:),b(:),output(:)
              integer(c_size_t),target :: extents(1)
              integer(c_int64_t),target :: bounds(1)=[-2_c_int64_t]
              integer(c_int64_t) :: context,ha,hb,ho
              integer(c_int) :: n,execution_mode
              integer :: iteration,i
              type(fort_scope_layout) :: layout
              type(fort_scope_stats_v2) :: stats
              character(4) :: argument
              call get_command_argument(1,argument)
              read(argument,*) execution_mode
              do iteration=1,2
                n=8+8*iteration
                allocate(a(-2:n-3),b(-2:n-3),output(-2:n-3))
                do i=-2,n-3
                  a(i)=real(i+3,c_double)*0.25_c_double
                enddo
                extents=n
                call check(fort_scope_create(0_c_int,context))
                layout=fort_scope_layout(1,FORT_SCOPE_REAL64,8_c_size_t,c_loc(a), &
                                        c_loc(extents),c_loc(bounds),int(iteration,c_int64_t))
                call check(fort_scope_register(context,1_c_int64_t,int(iteration,c_int64_t),layout,1_c_int,ha))
                layout%host=c_loc(b)
                call check(fort_scope_register(context,2_c_int64_t,int(iteration,c_int64_t),layout,0_c_int,hb))
                layout%host=c_loc(output)
                call check(fort_scope_register(context,3_c_int64_t,int(iteration,c_int64_t),layout,0_c_int,ho))
                call check(produce(context,execution_mode,ha,hb,n))
                call check(consume(context,execution_mode,ha,hb,ho,n))
                call check(fort_scope_wait(context))
                call check(fort_scope_stats_get_v2(context,stats))
                if (execution_mode==FORT_SCOPE_GPU) then
                  if (stats%uploads/=1 .or. stats%downloads/=0 .or. stats%launches/=2) error stop 'transfer count'
                else
                  if (stats%allocations/=0 .or. stats%launches/=0) error stop 'native CUDA activity'
                endif
                call check(fort_scope_close(context))
                do i=-2,n-3
                  if (b(i)/=2*a(i)+real(i,c_double)) error stop 'producer field'
                  if (output(i)/=3*a(i)+real(i,c_double)) error stop 'consumer field'
                enddo
                deallocate(a,b,output)
              enddo
            contains
              subroutine check(status)
                integer(c_int),intent(in)::status
                if(status/=FORT_SCOPE_OK) then
                  print *,status
                  error stop 'runtime status'
                endif
              end subroutine
            end program
            """)
    )
    fortran = find_fortran_compiler()
    target = tmp_path / "fortran-caller"
    _run(
        [
            fortran,
            "-std=f2018",
            "-fcheck=all",
            "-I",
            str(directory),
            str(SCOPED / "client.f90"),
            str(source),
            str(directory / "generated.so"),
            "-Wl,-rpath," + str(directory),
            "-o",
            str(target),
        ],
        directory=tmp_path,
    )
    _run([str(target), str(mode)], directory=tmp_path)


@pytest.mark.cuda
def test_entry_built_for_runtime_1_refuses_runtime_2(
    generated, scoped_cuda, tmp_path
):
    """The ABI mismatch takes precedence even over invalid handles."""
    client = tmp_path / "producer"
    shutil.copytree(generated.directory / "producer", client)
    header = client / "scoped_runtime.h"
    header.write_text(
        header.read_text().replace(
            "#define FORT_SCOPE_ABI_VERSION 2",
            "#define FORT_SCOPE_ABI_VERSION 1",
        )
    )

    library = tmp_path / "legacy.so"
    compile_cuda(
        scoped_cuda.nvcc,
        client / "shared_entry.cu",
        client / "shared_entry.o",
        "-Xcompiler=-fPIC,-fopenmp",
        base=client,
    )
    _run(
        [
            *scoped_cuda.nvcc,
            "-shared",
            "-Xcompiler=-fopenmp",
            client / "shared_entry.o",
            scoped_cuda.runtime_object,
            "-o",
            library,
        ],
        directory=tmp_path,
    )

    legacy = load_scoped_library(library)
    name = generated.reports["producer"]["scoped"]["entry"]
    produce = getattr(legacy, name)
    produce.argtypes = getattr(generated.library, name).argtypes

    assert produce(0, 0, 0, 0, None) == Status.ARGUMENT
    assert b"incompatible shared runtime ABI" in legacy.fort_scope_error()


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("runtime", marks=pytest.mark.native),
        pytest.param("generated", marks=pytest.mark.cuda),
    ],
)
def test_failed_context_preserves_statistics_and_allows_cleanup(
    backend, request, capfd, monkeypatch
):
    client = request.getfixturevalue(backend)
    if backend == "generated":
        client = client.library
        require_gpu(client)

    monkeypatch.setenv("FORT_RUNTIME_TRACE", "1")
    scope = Scope(client)
    handle = scope.handle
    lease, previous, stream = TOKEN(), c.c_int(), c.c_void_p()
    scope.check(
        client.fort_scope_domain_workspace_reserve_v1(handle, 8, c.byref(lease))
    )
    scope.check(
        client.fort_scope_gpu_enter(handle, c.byref(previous), c.byref(stream))
    )

    host = (c.c_double * 2)(1, 2)
    buffer = scope.register(host, [2])
    scope.gpu_begin(buffer, make_access(flags=1))
    scope.gpu_end(buffer)

    before = scope.read_stats()
    assert before.upload_bytes == 16
    assert before.event_records > 0

    assert (
        client.fort_scope_execution_error(handle, b"failed") == Status.EXECUTION
    )
    assert bytes(scope.read_stats()) == bytes(before)
    assert client.fort_scope_wait(handle) == Status.EXECUTION
    assert client.fort_scope_close(handle) == Status.EXECUTION

    device, budget, free = c.c_int(-1), SIZE(), SIZE()
    scope.check(client.fort_scope_domain_device_get_v1(handle, c.byref(device)))
    assert device.value == 0
    scope.check(
        client.fort_scope_domain_budget_get_v1(
            handle, c.byref(budget), c.byref(free)
        )
    )
    assert budget.value - free.value == 24

    scope.check(client.fort_scope_domain_workspace_release_v1(handle, lease))
    scope.check(client.fort_scope_gpu_leave(handle, previous))
    scope.check(client.fort_scope_dispose_v1(handle))

    (row,) = read_evidence(capfd.readouterr().err)
    assert row["stats_version"] == 2
    assert row["event"] == "statistics"
    assert row["allocated_bytes"] == 0
    for name, *_ in before._fields_:
        if name not in ("version", "reserved", "allocated_bytes"):
            assert row[name] == getattr(before, name)
