"""
An isl error raised while modelling, proving, distributing or compiling one
nest rejects that nest with the isl error as its reason, and preparation goes
on for other selected routines.
"""

from collections.abc import Iterable
from pathlib import Path

import islpy as isl
import pytest

from compiler.analysis.dependence import _Space
from compiler.tests.resident_application_support import find_fortran_compiler
from compiler.tests.test_resident_distribution_models import (
    OPENINGS,
    list_entry_routines,
    prepare_walls,
)

pytestmark = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)


def patch_unreadable_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Make `_Space.build_union_map` write `bq1_upper` with a minus sign so isl
    cannot read the model text.
    """

    def build_broken_union_map(
        self: _Space, parts: Iterable[str]
    ) -> isl.UnionMap:
        text = self.prefix + "{ " + "; ".join(parts) + " }"
        return isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, text.replace("bq1_upper", "b-1_q1_upper")
        )

    monkeypatch.setattr(_Space, "build_union_map", build_broken_union_map)


def test_isl_error_rejects_nest_and_prepares_other_routine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_unreadable_model(monkeypatch)
    prepared = prepare_walls(
        tmp_path, OPENINGS["real_bound"], ("walls::fill", "walls::other")
    )
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["procedure"] == "walls::fill"
    assert "isl_union_map_read_from_str" in rejected["reason"]
    assert "syntax error" in rejected["reason"]
    assert list_entry_routines(tmp_path) == ["walls::other"]


def test_isl_error_rejects_sole_selected_routine_with_no_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_unreadable_model(monkeypatch)
    prepared = prepare_walls(tmp_path, OPENINGS["real_bound"], ("walls::fill",))
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["procedure"] == "walls::fill"
    assert "isl_union_map_read_from_str" in rejected["reason"]
    assert "syntax error" in rejected["reason"]
    assert prepared["selection"]["entries"] == 0
    assert list_entry_routines(tmp_path) == []


def test_non_isl_error_still_ends_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raise_unexpected(self: _Space, parts: Iterable[str]) -> isl.UnionMap:
        raise RuntimeError("unexpected compiler bug")

    monkeypatch.setattr(_Space, "build_union_map", raise_unexpected)
    with pytest.raises(RuntimeError, match="unexpected compiler bug"):
        prepare_walls(
            tmp_path, OPENINGS["real_bound"], ("walls::fill", "walls::other")
        )
