"""
A filter with a private line buffer at run time: the device's fields are those
of the native build.
"""

from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.resident.project import Selection
from compiler.tests.resident_application_support import (
    build_programs,
    count_events,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_private_arrays import EXCHANGE, FILTER

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "private_arrays/filtering.f90"


class Filter(NamedTuple):
    """A module that filters a field, and what its preparation and run show."""

    module_text: Path

    # The name of the module, which names its file and which the main program
    # uses.
    name: str

    selection: Selection

    # The buffers that the domain lends to the entries of `smooth`.
    buffers: list[str]

    # The launches that one call of `smooth` makes.
    launches: int


@pytest.mark.parametrize(
    ("module_text", "name", "selection", "buffers", "launches"),
    [
        Filter(
            FILTER,
            "filters",
            Selection(("filters::smooth",), minimum_nests=4),
            ["tmp"],
            2,
        ),
        Filter(
            EXCHANGE,
            "exchange",
            Selection(
                ("exchange::smooth",),
                minimum_nests=10,
                inline=("*::smooth::line",),
            ),
            ["act", "tmp"],
            3,
        ),
    ],
)
def test_filtered_field_is_native_one(
    tmp_path, module_text, name, selection, buffers, launches, resident_builder
):
    source = MAIN
    if name != "filters":
        source = MAIN.read_text().replace("use filters", f"use {name}")
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (module_text,),
        {"filtering": source},
        selection,
    )
    assert prepared["temporaries"] == [
        {"procedure": f"{name}::smooth", "name": buffer} for buffer in buffers
    ]

    values, trace = run_program(
        binaries["filtering"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert (
        values == run_program(binaries["filtering-native"], cwd=tmp_path).output
    )

    # The buffers are made once for the lines of each direction, and nothing
    # waits to give them back.
    made = count_launches(trace)
    assert made == 3 * 2 * launches
    assert count_events(trace, "retire") == 0
