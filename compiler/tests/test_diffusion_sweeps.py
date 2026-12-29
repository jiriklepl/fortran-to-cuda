"""Both colours of a tiled sweep reduce the change before updating."""

from pathlib import Path

from compiler.tests.resident_application_support import (
    prepare_sources,
    read_execution_plans,
)
from compiler.tests.test_resident_parity_strips import ROUTINES, SWEEP, VALUE


def write_sweep(value):
    return (
        SWEEP.replace("x, u, t)", "x, u, t, s)")
        .replace("integer :: t(", "real(8) :: s\n  integer :: t(")
        .replace("collapse(3)", "collapse(3) reduction(max:s)")
        .replace(VALUE, value)
        .replace(
            "x(i,j,k) = p",
            "s = max(s, abs(p-x(i,j,k)))\n                x(i,j,k) = p",
        )
    )


def test_change_and_update_both_distribute_points(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path, {"m.f90": write_sweep(VALUE)}, ROUTINES, minimum_nests=0
    )
    split, reduction = prepared["reductions"]
    assert split["split"] == ["s"]
    assert reduction["variables"] == ["s"]
    assert reduction["compiled"]
    assert "fastest-first [i,j,k]" in read_execution_plans(prepared)[-1]
    work = (
        next((Path(tmp_path) / "prepared" / "rewritten").glob("*m.f90"))
        .read_text()
        .lower()
    )
    assert "fort_red1_n3" in work
    assert "do fort_red1_v_i" not in work
