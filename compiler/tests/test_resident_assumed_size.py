"""Host access to assumed-size arrays between Entries."""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT


@pytest.mark.cuda
def test_assumed_size_host_read_and_write_between_entries(
    tmp_path, resident_builder
):
    sources = RESIDENT / "assumed_size"
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (sources / "changing.f90",),
        {"main": sources / "main.f90"},
        ("changing::*",),
    )
    native = run_program(binaries["main-native"])
    assert native.output.split() == ["4", "210"]
    for queue in ("0", "1"):
        device = run_program(
            binaries["main"],
            FORT_RUNTIME_TRACE="1",
            FORT_SCOPE_GRAPH_QUEUE=queue,
        )
        assert count_launches(device.trace) == 2, "\n".join(device.trace)
        assert device.output == native.output, f"FORT_SCOPE_GRAPH_QUEUE={queue}"
