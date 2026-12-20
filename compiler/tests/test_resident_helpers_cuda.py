"""
A point loop that calls rewritten routines runs on the device and writes what
its native build writes.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT, resolve_source
from compiler.tests.test_resident_helpers import COUNTED, VECTORS, WALLS_SOURCE
from compiler.tests.test_resident_index_reads_cuda import (
    build_and_run,
    list_launches,
)

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "helpers/law.f90"


@pytest.mark.parametrize(
    "walls",
    [WALLS_SOURCE, COUNTED, VECTORS],
    ids=["capped", "counted", "vectors"],
)
def test_wall_law_runs_on_device_with_host_results(
    tmp_path, walls, resident_builder
):
    module = resolve_source(walls, tmp_path / "walls.f90")
    source = MAIN

    # Where the points keep a mean velocity, what the three steps left of it is
    # printed too.
    if walls is VECTORS:
        source = tmp_path / MAIN.name
        source.write_text(
            MAIN.read_text().replace(
                "  !$fort close\n",
                """\
  print '(3es25.17)', points(7)%mean, points(64)%mean
  print *, count(points%seen)
  !$fort close
""",
            )
        )

    project = ResidentProject(
        (module, source), Selection(("walls::viscs",), minimum_nests=1)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="law",
        programs={"law": source},
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("law", FORT_RUNTIME_TRACE="1")

    # NORM2, the iteration to convergence, however it is left, and the copies of
    # the friction velocities give the host's bits.
    assert output == run("law-native")[0]

    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 3
    )


# Functions that a loop references with keywords, which fparser reads as
# structure constructors, one of them in another order than its dummy
# arguments.
KEYWORDS = RESIDENT / "helpers/keywords/keywords.f90"

KEYWORDS_PROGRAM = RESIDENT / "helpers/keywords/main.f90"


def test_functions_referenced_with_keywords_run_on_device_with_host_results(
    tmp_path,
    resident_builder,
):
    device, native = build_and_run(
        tmp_path, resident_builder, KEYWORDS, KEYWORDS_PROGRAM, "k::entry"
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1
