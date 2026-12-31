"""Native and device output where calls hand over objects by address."""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
)
from compiler.tests.source_paths import RESIDENT

ADDRESSES = RESIDENT / "addresses"


@pytest.mark.cuda
def test_saved_object_has_latest_values_on_both_sides(
    tmp_path, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (ADDRESSES / "m.f90",),
        {"main": ADDRESSES / "main.f90"},
        ("m::step", "m::fill"),
    )
    # The loop around the calls of `flush` stays on the host.
    assert prepared["selection"]["entries"] == 4
    assert any(
        record["reason"].startswith("a thread may still use")
        for record in prepared["selection"]["rejected"]
    )

    # Each of three steps fills two arrays, saves the frame and reads both.
    # Beside the thread another Nest runs.
    for action, launches, saves in [
        ("direct", 9, 3),
        ("guarded", 9, 3),
        ("other name", 9, 3),
        ("wrapped", 9, 6),
        ("thread", 12, 3),
    ]:
        output = check_queue_modes(
            binaries, "main", tmp_path, action, launches=launches
        )
        assert len(output.splitlines()) == saves + 1, action
