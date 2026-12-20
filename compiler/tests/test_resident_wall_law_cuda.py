"""
The wall law compiled from its own source runs on the device and gives the
host's bits.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_wall_law import LAW

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "wall_law/run_law.f90"


def test_wall_law_runs_on_device_with_host_bits(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (LAW,),
        {"law": MAIN},
        ("law::fluxes",),
        minimum_nests=1,
    )

    output, trace = run_program(
        binaries["law"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert output == run_program(binaries["law-native"], cwd=tmp_path).output
    assert count_launches(trace) == 2
