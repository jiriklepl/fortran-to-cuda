"""Host access to assumed-size arrays between Entries."""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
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
    output = check_queue_modes(binaries, "main", tmp_path, launches=2)
    assert output.split() == ["4", "210"]
