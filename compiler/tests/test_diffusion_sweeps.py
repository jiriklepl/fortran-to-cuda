"""Both colours of a tiled sweep reduce the change before updating."""

from pathlib import Path

import pytest

from compiler.resident.cache_forms import join_strips
from compiler.resident.reductions import lower_reductions
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    read_execution_plans,
    run_fortran_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_cache_forms import serialize
from compiler.tests.test_resident_parity_strips import (
    IN_PLACE,
    ROUTINES,
    SWEEP,
    VALUE,
)

MAIN = RESIDENT / "diffusion/main.f90"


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


@pytest.mark.parametrize("value", [VALUE, IN_PLACE])
def test_change_and_update_both_distribute_points(tmp_path, value):
    prepared, _ = prepare_sources(
        tmp_path, {"m.f90": write_sweep(value)}, ROUTINES, minimum_nests=0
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


@pytest.mark.parametrize("extra", ["x(i+2,j,k)", "x(i,j-2,k)", "x(i,j+1,k-1)"])
def test_same_colour_read_keeps_sweep_together(tmp_path, extra):
    source = write_sweep(IN_PLACE + "+" + extra)
    report, _ = prepare_sources(
        tmp_path, {"m.f90": source}, ROUTINES, minimum_nests=0
    )
    assert not any("split" in r for r in report["reductions"])
    assert not report["entries"]


def write_colours():
    source = write_sweep(f"({IN_PLACE})/8d0")
    prefix, construct = source.split("!$omp parallel do")
    first = construct[
        construct.index("  do bk") : construct.index("  !$omp end parallel do")
    ]
    second = first.replace("j+k-1", "j+k")
    return (
        prefix
        + """!$omp parallel private(i,j,k,p,bi,bj,bk) reduction(max:s)
  !$omp do collapse(3)
"""
        + first
        + """  !$omp end do
  !$omp do collapse(3)
"""
        + second
        + """  !$omp end do
  !$omp end parallel
end subroutine
end module
"""
    )


def test_host_split_keeps_first_maximum_and_updated_neighbours(tmp_path):
    source = write_colours()
    joined, strips = join_strips(serialize(source), ROUTINES)
    assert len(strips) == 2
    split, records = lower_reductions(joined, ROUTINES)
    assert [r["split"] for r in records if "split" in r] == [["s"], ["s"]]
    results = [
        run_fortran_program(
            tmp_path / name,
            [program],
            ["-O0", "-ffree-line-length-none", "-fcheck=bounds"],
            main=MAIN,
        )
        for name, program in [("native", source), ("split", split)]
    ]
    assert results[0] == results[1]
    assert list(map(float, results[0].split()[:2])) == [100.25, 9]


@pytest.mark.cuda
def test_two_colours_match_openmp(tmp_path, resident_builder):
    project, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": write_colours()},
        {"main": MAIN},
        ROUTINES,
    )
    assert [
        r.get("compiled") for r in project["reductions"] if "variables" in r
    ] == [True, True]
    assert (
        sum(
            "fastest-first [i,j,k]" in plan
            for plan in read_execution_plans(project)
        )
        == 2
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=8)
    assert list(map(float, output.split()[:2])) == [100.25, 9]


def test_sweep_uses_grid_size_from_module(tmp_path):
    source = write_sweep(IN_PLACE).replace("sweep(n, tn", "sweep(tn")
    source = source.replace(
        "integer :: n, tn", "use grid, only: n\n  integer :: tn"
    )
    report, _ = prepare_sources(
        tmp_path,
        {"grid.f90": "module grid\ninteger n\nend module\n", "m.f90": source},
        ROUTINES,
        minimum_nests=0,
    )
    assert [r["split"] for r in report["reductions"] if "split" in r] == [["s"]]


def test_neighbours_overlap_sweep_of_every_point(tmp_path):
    source = write_sweep(IN_PLACE).replace(
        "bi+mod(bi+j+k-1,2), min(bi+tn-1,n), 2", "bi, min(bi+tn-1,n)"
    )
    report, _ = prepare_sources(
        tmp_path, {"m.f90": source}, ROUTINES, minimum_nests=0
    )
    assert not any("split" in r for r in report["reductions"])
