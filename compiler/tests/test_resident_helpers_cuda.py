"""
A point loop that calls rewritten routines runs on the device and writes what
its native build writes.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_and_run,
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_helpers import COUNTED, VECTORS, WALLS_SOURCE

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
    source = MAIN

    # Where the points keep a mean velocity, what the three steps left of it is
    # printed too.
    if walls is VECTORS:
        source = MAIN.read_text().replace(
            "  !$fort close\n",
            """\
  print '(3es25.17)', points(7)%mean, points(64)%mean
  print *, count(points%seen)
  !$fort close
""",
        )

    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"walls.f90": walls},
        {"law": source},
        ("walls::viscs",),
        minimum_nests=1,
    )

    output, trace = run_program(
        binaries["law"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )

    # NORM2, the iteration to convergence, however it is left, and the copies of
    # the friction velocities give the host's bits.
    assert output == run_program(binaries["law-native"], cwd=tmp_path).output

    assert count_launches(trace) == 3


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
    assert count_launches(device.trace) == 1
