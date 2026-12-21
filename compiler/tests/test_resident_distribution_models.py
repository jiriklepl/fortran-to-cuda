"""
A nest that planning tries to distribute gives ISL a model it can read, also
where a loop bound or a subscript is not affine: a nest that cannot run in
parallel is rejected, and the other selected routines still become entries.
"""

from pathlib import Path

import pytest

from compiler.tests.resident_distribution_support import (
    OPENINGS,
    list_entry_routines,
    prepare_walls,
)

# Why the nest of `fill` is rejected.
DEPENDENCE_REASON = (
    "Cannot parallelize: RAW possible loop-carried conflict involving lefts, "
    "v; conservative dependence model"
)


@pytest.mark.parametrize("opening", OPENINGS.values(), ids=OPENINGS.keys())
def test_nest_rejected_for_dependence(tmp_path: Path, opening: str) -> None:
    prepared = prepare_walls(tmp_path, opening, ("walls::fill",))
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["procedure"] == "walls::fill"
    assert DEPENDENCE_REASON in rejected["reason"]
    assert prepared["selection"]["entries"] == 0


def test_other_selected_routine_becomes_entry(tmp_path: Path) -> None:
    prepared = prepare_walls(
        tmp_path, OPENINGS["real_bound"], ("walls::fill", "walls::other")
    )
    assert [
        rejected["procedure"] for rejected in prepared["selection"]["rejected"]
    ] == ["walls::fill"]
    assert list_entry_routines(tmp_path) == ["walls::other"]
