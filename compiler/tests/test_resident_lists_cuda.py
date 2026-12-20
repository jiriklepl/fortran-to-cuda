"""
The lists of a table's elements at run time: values as the native program has
them, under every name.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.resident_lists_support import LISTS, MAIN

pytestmark = pytest.mark.cuda


def test_fields_of_lists_are_kept_as_arrays_they_are(
    tmp_path, resident_builder
):
    selected = (
        "lists::step",
        "lists::relax",
        "lists::shift",
        "lists::mean",
        "lists::gather",
    )
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (LISTS,),
        {"listing": MAIN},
        selected,
        minimum_nests=0,
    )
    assert not prepared["selection"]["rejected"]

    values, trace = run_program(
        binaries["listing"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )

    # Every value is a sum of few small multiples of a half: the order of a sum
    # does not show.
    assert (
        values == run_program(binaries["listing-native"], cwd=tmp_path).output
    )
    assert count_launches(trace) > 0

    # upper is kept under its name and a part of it as a list: each binding that
    # follows the other says so once.
    for place in (
        "lists::shift::table(i, 2)%points%ustar",
        "lists::mean::table(i, j)%points%ustar",
        "lists::mean::table(i, j)%points%zk",
    ):
        assert (
            "\n".join(trace).count(
                "Resident field is kept on the device anew as it is bound at "
                + place
                + ";"
            )
            == 1
        )
    assert "cannot be kept" not in "\n".join(trace)
