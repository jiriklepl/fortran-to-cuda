"""
Run prepared programs without a GPU: GNU Fortran compiles each **Entry** from
the source that the preparation extracted, and the reference runtime keeps the
device copies in host memory.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

from compiler.resident.build import fill_cache_entry
from compiler.resident.project import PreparedProject
from compiler.tests.resident_application_support import (
    list_resident_modules,
    prepare_sources,
    read_compiler_report,
    read_entry_source,
    require_fortran,
    run_fortran_program,
)
from compiler.tests.source_paths import SCOPED


def build_host_runtime(cache: Path, reference_runtime: Path) -> tuple[str, ...]:
    """
    Compile the runtime's Fortran modules once for all workers of a run.

    Returns the options of GNU Fortran for programs that use them.
    """

    def fill(directory: Path) -> None:
        subprocess.run(
            [
                require_fortran(),
                "-c",
                *list_resident_modules([]),
                SCOPED / "client.f90",
                SCOPED / "host_entries.f90",
            ],
            cwd=directory,
            check=True,
        )

    modules = fill_cache_entry(cache, "host-entries", fill)
    return (
        "-ffree-line-length-none",
        f"-I{modules}",
        *map(str, sorted(modules.glob("*.o"))),
        str(reference_runtime / "runtime.o"),
        # The sources that need these libraries come later.
        "-Wl,--no-as-needed",
        "-lstdc++",
        "-lpthread",
    )


def _write_host_entry(directory: str) -> str:
    """
    Write what stands in for the CUDA code of an **Entry** on the host.

    `directory` is one that the preparation's result lists under `entries`. The
    iterations run one after another, so the conditions under which they are
    independent do not matter.

    For an Entry with the array `x` and the scalar `n`, the extracted source and

    function run_fort_inline_ab(context, mode, x, n) &
        bind(C, name='cpp_fort_shared_cd') result(status)
      use iso_c_binding
      use fort_inline_ab, only: region
      use host_entries
      implicit none
      integer(c_int64_t), value :: context, x
      integer(c_int), value :: mode, n
      integer(c_int) :: status
      integer(c_int), pointer :: values_x(:)
      call c_f_pointer(open_array(context, x), values_x, &
          read_shape(context, x, 1))
      call region(x=values_x, n=n)
      call close_array(context, x)
      launches = launches + 1
      status = 0
    end function
    """
    entry = read_compiler_report(directory)["scoped"]
    arrays, scalars = entry["array_parameters"], entry["scalar_parameters"]
    assert {item["dtype"] for item in (*arrays, *scalars)} == {"integer"}
    assert {item["passing"] for item in scalars} <= {"value"}

    ranks = {item["name"]: item["rank"] for item in arrays}
    values = [item["name"] for item in scalars]
    declarations = [
        f"integer(c_int), pointer :: values_{name}({','.join(':' * rank)})"
        for name, rank in ranks.items()
    ]
    opened = [
        f"call c_f_pointer(open_array(context, {name}), values_{name}, "
        f"read_shape(context, {name}, {rank}))"
        for name, rank in ranks.items()
    ]
    given = [
        *(f"{name}=values_{name}" for name in ranks),
        *(f"{name}={name}" for name in values),
    ]
    closed = [f"call close_array(context, {name})" for name in ranks]
    return read_entry_source(directory) + dedent("""\
        function run_{module}({arguments}) &
            bind(C, name='{symbol}') result(status)
          use iso_c_binding
          use {module}, only: region
          use host_entries
          implicit none
          integer(c_int64_t), value :: {handles}
          integer(c_int), value :: {values}
          integer(c_int) :: status
        {declarations}
        {opened}
          call region({given})
        {closed}
          launches = launches + 1
          status = 0
        end function
        """).format(
        module=Path(entry["source"]).stem,
        arguments=", ".join(entry["argument_order"]),
        symbol=entry["entry"],
        handles=", ".join(["context", *ranks]),
        values=", ".join(["mode", *values]),
        declarations="\n".join(declarations),
        opened="\n".join(opened),
        given=", ".join(given),
        closed="\n".join(closed),
    )


def write_host_sources(prepared: PreparedProject) -> str:
    """Write the sources of a prepared project with its **Entries**."""
    entries = prepared["entries"]
    paths = [
        *(Path(entry) / "shared_interface.f90" for entry in entries),
        *(Path(source["resident"]) for source in prepared["sources"]),
    ]
    return "\n".join(
        [
            *(path.read_text() for path in paths),
            *map(_write_host_entry, entries),
        ]
    )


# The last iteration of each **Nest** leaves 5 in ``{p}``, and in ``i`` the
# value 6.
_NESTS = {
    "PLAIN": """\
        do i = 1, size(x)
          {p} = abs(x(i))
          x(i) = {p} + 1
        end do
        """,
    "MAXIMUM": """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          s = max(s, {p})
        end do
        """,
    "HISTOGRAM": """\
        !$fort reduction(+: hist) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          hist({p}) = hist({p}) + 1
        end do
        """,
    # Both halves of a split need ``{p}``.
    "MAXIMUM_AND_UPDATE": """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          s = max(s, {p})
          x(i) = x(i) + 1
        end do
        """,
}


def write_nest(kind: str, variable: str = "p") -> str:
    """Write a **Nest** of ``_NESTS`` that computes ``variable``."""
    return dedent(_NESTS[kind]).format(p=variable)


_ROUTINE = dedent("""\
    subroutine {name}(x, y, s, hist, k)
      {declarations}
      integer, intent(inout) :: x(:), y(:), s, hist(:)
      integer, intent(in) :: k
      integer :: i, n, trip
      n = 0
    {statements}
    end subroutine
    """)


def write_routine(
    name: str, statements: str, declarations: str = "integer :: p"
) -> str:
    """Write a routine that ``run_routines`` can call."""
    return _ROUTINE.format(
        name=name,
        declarations=dedent(declarations),
        statements=dedent(statements),
    )


def write_module(routines: str, declarations: str = "") -> str:
    """Write the module ``m`` that holds ``declarations`` and ``routines``."""
    return dedent("""\
        module m
        implicit none
        {}
        contains
        {}
        end module
        """).format(declarations, routines)


class Run(NamedTuple):
    """What a call of a routine leaves."""

    # How many Entries ran.
    launches: int

    # Those of ``y``, ``x``, ``s`` and ``hist``.
    values: list[int]


class Runs(NamedTuple):
    """What the calls of a program leave, by the routines that they call."""

    # As written.
    original: dict[str, Run]

    # As prepared.
    prepared: dict[str, Run]

    project: PreparedProject


_MAIN = dedent("""\
    program main
      use, intrinsic :: iso_c_binding, only: c_int, c_size_t
      use fort_resident_application, only: resident
      use host_entries, only: launches
      use m
      implicit none
      integer :: x(5), y(2), s, hist(5)
    {calls}
      call resident%close()
    end program
    """)

_CALL = dedent("""\
    x = [-4, 1, 2, -3, 5]
    y = 0
    s = 0
    hist = 0
    launches = 0
    call resident%begin_epoch(0_c_int, 1048576_c_size_t)
    call {name}(x, y, s, hist, 1)
    call resident%end_epoch()
    print '(*(i0, 1x))', launches, y, x, s, hist
    """)


def run_routines(
    directory: Path,
    module: str,
    names: Sequence[str],
    host_runtime: Sequence[str],
) -> Runs:
    """
    Run the routines ``names`` of the module ``m`` as written and as prepared.

    ``write_routine`` writes such a routine. Each call hands it
    ``x = [-4, 1, 2, -3, 5]``, zeros and ``k = 1``.
    """
    calls = "".join(_CALL.format(name=name) for name in names)
    main = _MAIN.format(calls=calls)

    def run(place: str, source: str) -> dict[str, Run]:
        printed = run_fortran_program(
            directory / place, [source, main], host_runtime
        )
        rows = [map(int, line.split()) for line in printed.splitlines()]
        return {
            name: Run(launches, values)
            for name, (launches, *values) in zip(names, rows, strict=True)
        }

    project, _ = prepare_sources(
        directory,
        {"m.f90": module},
        tuple(f"m::{name}" for name in names),
        minimum_nests=0,
    )
    return Runs(
        run("original", module),
        run("prepared-run", write_host_sources(project)),
        project,
    )
