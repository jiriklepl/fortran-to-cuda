"""Entries over arrays that end with their routine give native results."""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
)
from compiler.tests.test_resident_local_arrays import (
    ENDINGS,
    HIDINGS,
    ROUTINES,
    SOURCES,
    Ending,
)

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def binaries(tmp_path_factory, resident_builder):
    return build_programs(
        tmp_path_factory.mktemp("arrays"),
        resident_builder,
        (SOURCES / "arrays.f90",),
        {"main": SOURCES / "main.f90"},
        ROUTINES,
    ).binaries


@pytest.mark.parametrize(
    "row", [*ENDINGS, Ending("hand_on", None)], ids=lambda row: row.routine
)
def test_array_that_ends_leaves_no_values(tmp_path, binaries, row):
    # Each of three rounds divides by one more array, which stands where the
    # last one ended.
    check_queue_modes(
        binaries,
        "main",
        tmp_path,
        row.routine,
        # The epoch ends before the first call of `hand_on`.
        launches=0 if row.routine == "hand_on" else 3 * (row.launches + 1),
    )


@pytest.mark.parametrize("row", HIDINGS, ids=lambda row: row.routine)
def test_hidden_array_that_ends_leaves_other_values_alone(
    tmp_path, binaries, row
):
    # The epoch ends in the first of three rounds.
    check_queue_modes(
        binaries, "main", tmp_path, row.routine, launches=row.launches
    )
