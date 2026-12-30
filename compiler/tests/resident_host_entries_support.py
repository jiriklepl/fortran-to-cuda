"""
Run prepared programs without a GPU: GNU Fortran compiles each **Entry** from
the source that the preparation extracted, and the reference runtime keeps the
device copies in host memory.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from textwrap import dedent

from compiler.resident.build import fill_cache_entry
from compiler.resident.project import PreparedProject
from compiler.tests.resident_application_support import (
    list_resident_modules,
    read_compiler_report,
    read_entry_source,
    require_fortran,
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
