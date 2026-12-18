"""
Compile exported entries for the device, and settle which of them are used.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import islpy as isl

from compiler.ir import CompilationError
from compiler.scopes.resident_records import (
    CompiledEntry,
    EntryRegion,
    HostCode,
    HostStatement,
    Rejection,
    is_described,
)
from compiler.scopes.resident_syntax import ID_LENGTH

if TYPE_CHECKING:
    from concurrent.futures import Future, ProcessPoolExecutor

    from compiler.driver.options import IndependentLoop

# The threads of the host that an entry is compiled for unless the caller says
# how many.
HOST_THREADS = 4

# The level at which the entries are optimized.
_OPT_LEVEL = 1

# The header that the sources of an entry share.
_COMMON_HEADER = "runtime.hpp"

# The report that the directory of an entry is given besides its sources.
REPORT_FILE = "compiler-report.json"

# The record that the directory of the compiled entries is given.
DEVICE_ENTRIES_FILE = "device-entries.json"


def compile_resident_entry(
    source: str,
    entry: str,
    directory: Path,
    *,
    host_threads: int = HOST_THREADS,
    injective: tuple[str, ...] = (),
    checked_reads: tuple[str, ...] = (),
    independent: tuple[IndependentLoop, ...] = (),
) -> dict[str, Any]:
    """
    Compile one entry for forced device placement and write its sources.

    The directory receives the entry's sources, the common header they
    include and ``compiler-report.json``; the scoped runtime they include as
    well is the one the application builds once (``compiler.runtime``).
    Returns the report; its ``scoped`` member is what a caller needs to bind
    arguments and call the entry. ``injective`` and ``checked_reads`` are the
    arrays whose subscript tuples the caller checks, as ``CompilerOptions``
    says. ``independent`` are the loops whose OpenMP directive promised their
    iterations independent.

    Raises ``CompilationError`` where the entry does not compile.
    """
    from compiler.driver.kernel_entry import emit_entry
    from compiler.driver.options import CompilerOptions
    from compiler.offload.config import OffloadConfig

    try:
        config = OffloadConfig(host_threads)
    except ValueError as error:
        raise CompilationError(str(error)) from error

    options = CompilerOptions(
        opt_level=_OPT_LEVEL,
        injective_arrays=injective,
        checked_reads=checked_reads,
        independent_loops=independent,
    )

    report = emit_entry(
        Path(source).resolve(),
        entry,
        directory,
        options=options,
        offload_config=config,
        common_header=_COMMON_HEADER,
        runtime=False,
    )
    (directory / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n")
    return report


class _Job(NamedTuple):
    """What compiling one entry takes."""

    source: str
    entry: str
    directory: Path
    host_threads: int

    # The entry's dummy arguments for the arrays that the caller checks to be
    # written at distinct elements, by name.
    injective: tuple[str, ...]

    # Those of them whose reads the caller checks too, as ``CompilerOptions``
    # says.
    checked_reads: tuple[str, ...]

    # The loops whose OpenMP directive promised their iterations independent.
    independent: tuple[IndependentLoop, ...] = ()


# What came of compiling an entry: the report and None, or None and why the
# entry does not compile.
_Outcome = tuple[dict[str, Any] | None, str | None]


def _attempt(job: _Job) -> _Outcome:
    """
    Compile one entry, and catch the error of one that does not compile.

    Returns its report and None, or None and why it does not compile.
    """
    try:
        return compile_resident_entry(
            job.source,
            job.entry,
            job.directory,
            host_threads=job.host_threads,
            injective=job.injective,
            checked_reads=job.checked_reads,
            independent=job.independent,
        ), None
    except (CompilationError, isl.Error) as error:
        return None, str(error)


def make_compiling_pool(jobs: int) -> ProcessPoolExecutor | None:
    """
    Make a pool of ``jobs`` processes that compile entries.

    It is for ``compile_resident_entries``. Returns None for one job.
    """
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if jobs <= 1:
        return None

    context = get_context("forkserver")
    context.set_forkserver_preload([__name__])
    return ProcessPoolExecutor(jobs, mp_context=context)


class _Attempts:
    """
    Entries compiled ahead of the loop that decides which of them are used, by
    the processes of ``pool``.

    Without a pool an entry is compiled when its result is asked for. With one,
    each entry that may be asked for is compiled as soon as it is known; the
    directories of those that are not asked for in the end are removed, so the
    output is the same either way.
    """

    # The attempts that the pool was given, by job.
    started: dict[_Job, Future[_Outcome]]

    # The directories of the entries whose results were asked for.
    used: set[Path]

    def __init__(self, pool: ProcessPoolExecutor | None) -> None:
        self.pool = pool
        self.started, self.used = {}, set()

    def start(self, job: _Job) -> None:
        # Two attempts that would write one directory are not made at once.
        if self.pool is not None and not any(
            job.directory == other.directory for other in self.started
        ):
            self.started[job] = self.pool.submit(_attempt, job)

    def wait_for_result(self, job: _Job) -> _Outcome:
        """
        Wait for the outcome of a job, compiling it here unless the pool does.

        An attempt of the pool that writes the same directory ends first.
        """
        self.used.add(job.directory)
        future = self.started.get(job)
        if future is not None:
            return future.result()

        for other, running in self.started.items():
            if other.directory == job.directory:
                running.result()
        return _attempt(job)

    def close(self) -> None:
        """
        End the attempts whose results were not asked for, and remove their
        directories.
        """
        for job, future in self.started.items():
            if job.directory not in self.used:
                if not future.cancel():
                    future.exception()

                shutil.rmtree(job.directory, ignore_errors=True)


class _Span(NamedTuple):
    """The lines of a routine that an entry stands for."""

    procedure: str
    first_line: int
    last_line: int


class _Tried(NamedTuple):
    """
    A span that did not compile as an entry but holds others: its rejection, and
    how it touches arrays.
    """

    rejection: Rejection
    host_code: HostCode | dict[str, Any]


@dataclass
class _Compiled:
    """What became of the exported entries, each compiled where it counts."""

    entries: list[CompiledEntry] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)
    tried: dict[_Span, _Tried] = field(default_factory=dict)

    # What the exports of nests one by one added to the export's rejections and
    # host statements.
    expanded_rejected: list[Rejection] = field(default_factory=list)
    expanded_host_statements: list[HostStatement] = field(default_factory=list)


def _counts(item: Mapping[str, Any], opened: Collection[_Span]) -> bool:
    """
    Tell whether a record counts: it is no alternative, or one of spans that
    all turned out not to be entries (``opened``).
    """
    return all(
        _Span(item["procedure"], *span) in opened
        for span in item.get("alternative_of", ())
    )


def _make_job(
    region: Mapping[str, Any], directory: Path, host_threads: int
) -> _Job:
    """
    Make the job that compiles a region's entry.

    The sources of the entry go to a directory of their own in ``directory``.
    """
    from compiler.driver.options import IndependentLoop

    requirements = region.get("injective", ())
    injective = {requirement["resource"] for requirement in requirements}
    checked_reads = {
        requirement["resource"]
        for requirement in requirements
        if requirement.get("read_only")
    }

    def name_dummies(resources: Collection[str]) -> tuple[str, ...]:
        """Name the entry's dummy arguments for the arrays of ``resources``."""
        return tuple(
            dummy["name"]
            for dummy in region["parameters"]
            if dummy["rank"] and dummy["resource"] in resources
        )

    return _Job(
        region["input_path"],
        region["entry"],
        directory / region["source_identity"][:ID_LENGTH],
        host_threads,
        injective=name_dummies(injective),
        checked_reads=name_dummies(checked_reads),
        independent=tuple(
            IndependentLoop(
                item["first_line"],
                item["last_line"],
                item["loops"],
                tuple(item["private"]),
            )
            for item in region.get("independent", ())
        ),
    )


def _judge(
    report: dict[str, Any] | None, reason: str | None
) -> Rejection | None:
    """
    Judge whether an entry is kept, from what came of compiling it.

    Returns why it is not kept: it does not compile, or would leave a region
    on the host. Returns None where it is kept.
    """
    if report is None:
        # An entry that does not compile comes with why.
        assert reason is not None
        return {"reason": reason}

    unavailable = [
        item
        for item in report["scoped"]["region_execution"]
        if not item["gpu_available"]
    ]
    if not unavailable:
        return None
    return {
        "reason": "Resident GPU entry contains native-only regions",
        "regions": unavailable,
    }


def _compile_pending(
    extracted: Mapping[str, Any],
    directory: Path,
    host_threads: int,
    expand: Callable[[EntryRegion], Mapping[str, Any]] | None,
    attempts: _Attempts,
) -> _Compiled:
    """
    Compile the exported entries in their order, each unless a span it is an
    alternative of compiled.

    An entry that fails and holds others goes to ``tried`` for what was
    exported in its place, which is exported at that point (``expand``) for
    nests that share an entry; any other entry that fails is rejected.
    """
    compiled = _Compiled()
    pending: list[EntryRegion] = list(extracted["entries"])
    for region in pending:
        attempts.start(_make_job(region, directory, host_threads))

    while pending:
        region = pending.pop(0)
        if not _counts(region, compiled.tried):
            continue

        job = _make_job(region, directory, host_threads)
        span: Rejection = {
            "procedure": region["procedure"],
            "source": region["source"],
            "first_line": region["first_line"],
            "last_line": region["last_line"],
        }
        if "alternative_of" in region:
            span["alternative_of"] = region["alternative_of"]
        key = _Span(
            region["procedure"], region["first_line"], region["last_line"]
        )

        report, reason = attempts.wait_for_result(job)
        failure = _judge(report, reason)
        if failure is None:
            # A kept entry compiled, and so has its report.
            assert report is not None
            compiled.entries.append(
                {
                    "region": region,
                    "directory": str(job.directory),
                    "entry": report["scoped"],
                }
            )
        elif region.get("descends"):
            # The host may run this loop; what its body holds was exported for
            # this case.
            compiled.tried[key] = _Tried(
                {**span, **failure}, region.get("host_code", {})
            )
        elif expand is not None and len(region["source_loop_spans"]) > 1:
            # One nest may be all that stands in the way of the others: each is
            # exported on its own.
            more = expand(region)
            compiled.tried[key] = _Tried(
                {**span, **failure}, region.get("host_code", {})
            )
            pending[:0] = more["entries"]
            for item in more["entries"]:
                attempts.start(_make_job(item, directory, host_threads))

            compiled.expanded_rejected += more["rejected"]
            compiled.expanded_host_statements += more["host_statements"]
        else:
            rejection: Rejection = {**span, **failure}
            host_code = region.get("host_code", {})
            if is_described(host_code):
                rejection = {**rejection, **host_code}
            compiled.rejected.append(rejection)
    return compiled


def _list_reasons_inside(
    key: _Span, records: Iterable[Mapping[str, Any]]
) -> list[str]:
    """List why what a span holds did not compile either, for the report."""
    return sorted(
        {
            ": ".join(
                [
                    item["reason"],
                    *(
                        region["reason"]
                        for region in item.get("regions", ())
                        if region.get("reason")
                    ),
                ]
            )
            for item in records
            if item["procedure"] == key.procedure
            and [key.first_line, key.last_line]
            in item.get("alternative_of", ())
        }
    )


def _settle(
    extracted: Mapping[str, Any], compiled: _Compiled
) -> dict[str, Any]:
    """
    Build the record of the compiled entries.

    It says which spans the host runs around entries, and what is rejected.
    A span is worth opening when an entry compiled somewhere inside it; one
    that is not is rejected as a whole, with why what it holds did not
    compile.
    """
    tried = compiled.tried
    fruitful = {
        _Span(item["region"]["procedure"], *span)
        for item in compiled.entries
        for span in item["region"].get("alternative_of", ())
    }
    opened = {key for key in tried if key in fruitful}

    failed = [
        *extracted["rejected"],
        *compiled.expanded_rejected,
        *compiled.rejected,
    ]
    unexplained = (*failed, *(item.rejection for item in tried.values()))
    rejected = [item for item in failed if _counts(item, opened)]
    rejected += [
        {
            **item.rejection,
            **item.host_code,
            "inside": _list_reasons_inside(key, unexplained),
        }
        for key, item in tried.items()
        if key not in opened and _counts(item.rejection, opened)
    ]
    rejected.sort(
        key=lambda item: (item["source"], item["first_line"], item["last_line"])
    )

    descended = [
        {
            name: value
            for name, value in item.rejection.items()
            if name != "alternative_of"
        }
        for key, item in tried.items()
        if key in opened
    ]

    return {
        "version": 1,
        "kind": "resident_device_entries",
        "source_inputs": extracted["source_inputs"],
        "entries": compiled.entries,
        "rejected": rejected,
        "descended": descended,
        "host_statements": [
            item
            for item in (
                *extracted.get("host_statements", ()),
                *compiled.expanded_host_statements,
            )
            if item.get("alternative_of") and _counts(item, opened)
        ],
    }


def compile_resident_entries(
    extracted: Mapping[str, Any],
    directory: Path,
    *,
    host_threads: int = HOST_THREADS,
    expand: Callable[[EntryRegion], Mapping[str, Any]] | None = None,
    pool: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """
    Compile every exported entry and keep those whose regions all run on the
    device.

    An entry that the compiler rejects, or that would leave a region on the
    host, joins the export's rejections with its source span, so the caller
    keeps that span native.

    For a span marked ``descends`` (a loop the host may run around nests, or
    nests that share an entry with one) the entries exported for what it
    holds are compiled in its place, and they are kept when at least one of
    them compiles: the span is then listed under ``descended``, and the host
    statements of a loop's body under ``host_statements``. When none compiles
    the span is rejected as a whole, which hands its arrays to the host once
    instead of once per iteration; its record says under ``inside`` why what
    it holds did not compile either.

    Nests that share an entry which does not compile are tried one by one in
    the same way: ``expand(region)`` exports them when that happens (see the
    ``retry`` of an export), and returns their entries, rejections and host
    statements.

    Writes and returns ``device-entries.json``. With a ``pool`` (see
    ``make_compiling_pool``), its processes compile entries at the same time.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)

    attempts = _Attempts(pool)
    try:
        compiled = _compile_pending(
            extracted, directory, host_threads, expand, attempts
        )
    finally:
        attempts.close()

    record = _settle(extracted, compiled)
    (directory / DEVICE_ENTRIES_FILE).write_text(
        json.dumps(record, indent=2) + "\n"
    )
    return record
