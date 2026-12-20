"""
Device workspace claimed in a context's budget and checked foreign GPU
transactions.
"""

from __future__ import annotations

import ctypes as c
import shutil

import pytest

from compiler.tests.scoped_runtime_support import (
    RUNTIME,
    TOKEN,
    Scope,
    Stats,
    Status,
    execute,
    make_access,
    make_binding,
    read_evidence,
    run_build,
    run_client,
)
from compiler.tests.source_paths import SCOPED

pytestmark = pytest.mark.native


def test_ordinal_query_is_metadata_only_and_stale_after_close(runtime):
    scope = Scope.__new__(Scope)
    scope.lib, scope.handle, scope.references = runtime, TOKEN(), []
    scope.check(runtime.fort_scope_create(3, c.byref(scope.handle)))
    ordinal = c.c_int(-1)
    scope.check(
        runtime.fort_scope_domain_device_get_v1(scope.handle, c.byref(ordinal))
    )
    assert ordinal.value == 3
    assert bytes(scope.read_stats()) == bytes(Stats(version=2))
    scope.close()
    assert (
        runtime.fort_scope_domain_device_get_v1(scope.handle, c.byref(ordinal))
        == 2
    )


def test_storage_retirement_and_aba_never_reuse_handles_or_definitions(
    runtime,
):
    host = (c.c_double * 4)(1, 2, 3, 4)
    scope = Scope(runtime)
    old = scope.register(host, [4])
    scope.check(runtime.fort_scope_retire_v1(scope.handle, old))
    new = scope.register(host, [4], generation=2, initialized=False)
    assert new.value != old.value
    assert scope.begin_device_access(old, make_access(flags=1)) == Status.STALE
    assert (
        scope.begin_device_access(new, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    assert scope.try_register(host, [4], generation=1).status == Status.STALE
    scope.close()


def test_workspace_claims_share_exact_payload_budget_and_hold_close(
    runtime,
):
    scope = Scope(runtime)
    scope.check(runtime.fort_scope_set_device_budget(scope.handle, 96))
    lease = TOKEN()
    scope.check(
        runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 64, c.byref(lease)
        )
    )
    host = (c.c_double * 8)(*range(8))
    handle = scope.register(host, [8])
    assert (
        scope.begin_device_access(handle, make_access(flags=1))
        == Status.RESOURCE
    )
    assert scope.read_stats().allocations == 0
    scope.check(
        runtime.fort_scope_domain_workspace_resize_v1(scope.handle, lease, 32)
    )
    scope.gpu_begin(handle, make_access(flags=1))
    scope.gpu_end(handle)
    assert (
        runtime.fort_scope_domain_workspace_resize_v1(scope.handle, lease, 33)
        == 4
    )
    assert runtime.fort_scope_close(scope.handle) == 8
    other = Scope(runtime)
    assert (
        runtime.fort_scope_domain_workspace_release_v1(other.handle, lease) == 2
    )
    other.close()
    scope.check(
        runtime.fort_scope_domain_workspace_release_v1(scope.handle, lease)
    )
    assert (
        runtime.fort_scope_domain_workspace_release_v1(scope.handle, lease) == 2
    )
    scope.close()


def test_contexts_never_adopt_foreign_buffer_handles(runtime):
    owner, foreign = Scope(runtime), Scope(runtime)
    host = (c.c_double * 2)(7, 9)
    owned = owner.register(host, [2])

    # Equal host address/identity/generation does not grant access across
    # contexts.
    # There is deliberately no global pointer-to-replica cache.
    handle = foreign.register(host, [2])
    assert handle.value != owned.value
    assert (
        foreign.begin_host_access(owned, make_access(flags=1)) == Status.STALE
    )
    assert owner.begin_host_access(handle, make_access(flags=1)) == Status.STALE

    owner.close()
    foreign.close()


def test_external_typed_partial_effects_and_workspace_are_checked(
    runtime,
):
    scope = Scope(runtime)
    source, output = (c.c_double * 6)(*range(6)), (c.c_double * 6)(*([-99] * 6))
    a = scope.register(source, [6], lower=[-3], generation=11)
    b = scope.register(output, [6], identity=2, initialized=False)
    box = [([1], [5])]
    bindings = [
        make_binding(a, make_access(read=box)),
        make_binding(b, make_access(write=box, overwrite=box)),
    ]
    observations = []

    def record_and_triple(_user, views, count, stream, started):
        observations.append(
            (
                count,
                stream,
                views[0].generation,
                views[0].extents[0],
                views[0].strides[0],
                views[0].lower_bounds[0],
                views[1].bytes,
            )
        )
        started[0] = 1
        av, bv = [
            c.cast(views[i].device, c.POINTER(c.c_double)) for i in range(2)
        ]
        for i in range(1, 5):
            bv[i] = 3 * av[i]
        return 0

    lease = TOKEN()
    scope.check(
        runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 24, c.byref(lease)
        )
    )
    status, report = execute(
        scope, bindings, record_and_triple, lease=lease.value, workspace=25
    )
    assert status == 4
    assert observations == []
    status, report = execute(
        scope, bindings, record_and_triple, lease=lease.value, workspace=24
    )
    scope.check(status)
    assert (
        report.version,
        report.status,
        report.started,
        report.committed,
    ) == (1, 0, 1, 1)
    assert observations == [(2, None, 11, 6, 8, -3, 48)]
    assert list(output) == [-99] * 6
    scope.cpu_begin(b, make_access(read=box))
    scope.cpu_end(b)
    assert list(output) == [-99, 3, 6, 9, 12, -99]
    assert (
        scope.read_stats().upload_bytes,
        scope.read_stats().download_bytes,
    ) == (
        32,
        32,
    )
    assert scope.read_stats().launches == 0, (
        "opaque provider kernel counts must not be fabricated"
    )
    scope.check(
        runtime.fort_scope_domain_workspace_release_v1(scope.handle, lease)
    )
    scope.close()


@pytest.mark.parametrize("invalid", ["type", "rank", "duplicate", "undefined"])
def test_external_preflight_rejects_before_callback_and_preserves_prepared_access(
    runtime, invalid
):
    scope = Scope(runtime)
    host = (c.c_double * 4)(1, 2, 3, 4)
    handle = scope.register(host, [4], initialized=invalid != "undefined")
    effects = make_access(flags=1)
    item = make_binding(handle, effects)
    bindings, calls = [item], []
    expected = 1
    if invalid == "type":
        item.type = 1
    elif invalid == "rank":
        item.rank = 2
    elif invalid == "duplicate":
        bindings.append(item)
        expected = 3
    else:
        expected = 7

    def record_call(_user, _views, _count, _stream, started):
        calls.append(True)
        started[0] = 1
        return 0

    status, report = execute(scope, bindings, record_call)
    assert status == expected
    assert (report.started, report.committed) == (0, 0)
    assert calls == []
    assert scope.read_stats().allocations == 0
    if invalid != "undefined":
        scope.gpu_begin(handle, effects)
        status, report = execute(
            scope, [make_binding(handle, effects)], record_call
        )
        assert status == 8
        assert runtime.fort_scope_close(scope.handle) == 8
        scope.gpu_end(handle)
    scope.close()


def test_external_checked_rejection_grants_no_output_definitions_and_allows_host_recovery(
    runtime,
):
    scope = Scope(runtime)
    host = (c.c_double * 4)(*([-8] * 4))
    handle = scope.register(host, [4], initialized=False)

    def reject(_user, _views, _count, _stream, started):
        started[0] = 0
        return 4

    status, report = execute(
        scope, [make_binding(handle, make_access(flags=6))], reject
    )
    assert status == report.status == 4
    assert (report.started, report.committed) == (0, 0)
    assert (
        scope.begin_host_access(handle, make_access(flags=1))
        == Status.UNINITIALIZED
    )
    scope.cpu_begin(handle, make_access(flags=6))
    for i in range(4):
        host[i] = 2 * i
    scope.cpu_end(handle)
    scope.close()
    assert list(host) == [0, 2, 4, 6]


@pytest.mark.parametrize(
    "mode",
    [
        "submitted_failure",
        "missing_marker",
        "success_without_submission",
        "execution_failure",
        "commit_failure",
    ],
)
def test_external_uncertain_or_started_failure_poison_context_without_publication_or_replay(
    runtime, monkeypatch, mode
):
    scope = Scope(runtime)
    host = (c.c_double * 4)(1, 2, 3, 4)
    handle = scope.register(host, [4])
    calls = []

    def fail(_user, views, _count, _stream, started):
        calls.append(True)
        if mode in {"submitted_failure", "commit_failure"}:
            started[0] = 1
            c.cast(views[0].device, c.POINTER(c.c_double))[0] = 1000
            return 4 if mode == "submitted_failure" else 0
        if mode == "missing_marker":
            return 0
        started[0] = 0
        return 0 if mode == "success_without_submission" else 6

    if mode == "commit_failure":
        monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_EXTERNAL_COMMIT", "1")
    status, report = execute(
        scope, [make_binding(handle, make_access(flags=3))], fail
    )
    assert status == report.status == 6
    assert report.committed == 0
    assert len(calls) == 1
    assert runtime.fort_scope_wait(scope.handle) == 6
    assert runtime.fort_scope_close(scope.handle) == 6
    status, _report = execute(
        scope, [make_binding(handle, make_access(flags=3))], fail
    )
    assert status == 6
    assert len(calls) == 1
    assert list(host) == [1, 2, 3, 4]


def test_failed_context_still_takes_back_provider_workspace(runtime):
    scope = Scope(runtime)
    lease = TOKEN()
    scope.check(
        runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 16, c.byref(lease)
        )
    )
    host = (c.c_double * 2)(1, 2)
    handle = scope.register(host, [2])

    def fail(_user, _views, _count, _stream, started):
        started[0] = 1
        return 6

    status, _report = execute(
        scope,
        [make_binding(handle, make_access(flags=3))],
        fail,
        lease=lease.value,
        workspace=16,
    )
    assert status == 6
    other = TOKEN()
    assert (
        runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 16, c.byref(other)
        )
        == 6
    )

    # Release is permitted after failure, once the provider has completed its
    # own destruction.
    # Runtime cleanup cannot pretend it owns provider bytes.
    scope.check(
        runtime.fort_scope_domain_workspace_release_v1(scope.handle, lease)
    )
    assert runtime.fort_scope_close(scope.handle) == 6
    assert list(host) == [1, 2]


def test_empty_external_request_never_touches_storage(runtime):
    scope = Scope(runtime)
    calls = []

    def record_call(_user, _views, _count, _stream, _started):
        calls.append(True)
        return 0

    status, report = execute(scope, [], record_call)
    scope.check(status)
    assert (report.status, report.started, report.committed) == (0, 0, 0)
    assert calls == []
    assert bytes(scope.read_stats()) == bytes(Stats(version=2))
    scope.close()


def test_close_publishes_and_keeps_explicit_source_attribution(
    runtime, monkeypatch, capfd
):
    monkeypatch.setenv("FORT_RUNTIME_TRACE", "1")
    scope = Scope(runtime)
    identity = b"a" * 64
    runtime.fort_scope_trace_set_v1(scope.handle, 3, identity, identity, None)
    host = (c.c_double * 2)(1, 2)
    handle = scope.register(host, [2])
    device = scope.gpu_begin(handle, make_access(flags=3))
    device[1] += 10
    scope.gpu_end(handle)
    assert list(host) == [1, 2]
    scope.close()
    assert list(host) == [1, 12]
    stderr = capfd.readouterr().err
    lines = stderr.splitlines()
    (row,) = read_evidence(stderr)
    assert row["event"] == "statistics"
    assert row["context"] == scope.handle.value
    assert row["stats_version"] == 2
    assert row["uploads"] == row["downloads"] == 1
    closes = [line for line in lines if line.startswith("FORT_SCOPED close ")]
    assert len(closes) == 1
    assert f"context={scope.handle.value} " in closes[0]
    assert "procedure=" + identity.decode() in closes[0]


def run_cpp_client(runtime, tmp_path, name):
    source = SCOPED / f"{name}.cpp"
    target = tmp_path / name
    compiler = shutil.which("g++-14") or shutil.which("g++")

    # The already-built runtime is passed as an absolute DT_NEEDED path, so
    # this client does not compile another implementation or select by PATH.
    command = [
        compiler,
        "-std=c++17",
        "-I",
        str(RUNTIME),
        str(source),
        runtime._name,
        "-o",
        str(target),
    ]
    run_build(command, directory=tmp_path)
    return run_client(target, skip_unavailable=False)


def test_cpp_callback_exception_is_contained_and_cannot_publish_or_replay(
    runtime, tmp_path
):
    run_cpp_client(runtime, tmp_path, "throws")


def test_statistics_ignore_and_preserve_client_formatting(
    runtime, tmp_path, monkeypatch
):
    monkeypatch.setenv("FORT_RUNTIME_TRACE", "1")
    run = run_cpp_client(runtime, tmp_path, "statistics")

    (row,) = read_evidence(run.stderr)
    assert row["device_budget"] == 12349
    assert run.stderr.splitlines()[-1] == "ff"
