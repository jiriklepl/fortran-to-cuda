"""Both colours of a tiled sweep reduce the change before updating."""

from textwrap import dedent, indent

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

# The implicit diffusion of ELMM, and a program that iterates it.
ELMM_NESTS = RESIDENT / "diffusion/iterations.f90"
ELMM_PROGRAM = RESIDENT / "diffusion/iterate.f90"
ELMM_ROUTINES = ("iterations::momentum", "iterations::scalar")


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
    (rewritten,) = (tmp_path / "prepared" / "rewritten").glob("*m.f90")
    work = rewritten.read_text().lower()
    assert "* fort_red1_n2 * fort_red1_n3" in work
    assert "mod(fort_red1_o, fort_red1_n3)" in work
    assert "do fort_red1_v_i" not in work


@pytest.mark.parametrize("extra", ["x(i+2,j,k)", "x(i,j-2,k)", "x(i,j+1,k-1)"])
def test_same_colour_read_keeps_sweep_together(tmp_path, extra):
    source = write_sweep(IN_PLACE + "+" + extra)
    report, _ = prepare_sources(
        tmp_path, {"m.f90": source}, ROUTINES, minimum_nests=0
    )
    assert not any("split" in r for r in report["reductions"])
    assert not report["entries"]


def write_tile(colour, body):
    statements = indent(body, " " * 22)
    return dedent(f"""\
          !$omp do collapse(3)
          do bk = 1, n, tn
            do bj = 1, n, tn
              do bi = 1, n, tn
                do k = bk, min(bk+tn-1,n)
                  do j = bj, min(bj+tn-1,n)
                    do i = bi+mod(bi+j+k-{colour},2), min(bi+tn-1,n), 2
{statements}
                    end do
                  end do
                end do
              end do
            end do
          end do
          !$omp end do
        """)


def write_colours():
    body = dedent(f"""\
        if (t(i,j,k) <= 0) then
          p = ({IN_PLACE})/8d0
          s = max(s, abs(p-x(i,j,k)))
          x(i,j,k) = p
        end if""")
    return dedent(f"""\
        module m
        implicit none
        contains
        subroutine sweep(n, tn, x, u, t, s)
          integer :: n, tn, i, j, k, bi, bj, bk
          real(8) :: x(0:n+1,0:n+1,0:n+1), u(0:n+1,0:n+1,0:n+1), p, s
          integer :: t(n,n,n)
          !$omp parallel private(i,j,k,p,bi,bj,bk) reduction(max:s)
{indent(write_tile(1, body), " " * 10)}
{indent(write_tile(0, body), " " * 10)}
          !$omp end parallel
        end subroutine
        end module
        """)


def write_components():
    tiles = []
    for colour in (1, 0):
        for component in ("u", "v", "w"):
            point = f"{component}(i,j,k)"
            change = "s" + component
            tiles.append(write_tile(colour, f"work(i,j,k) = 2 * {point}"))
            body = dedent(f"""\
                p = work(i,j,k)
                {change} = max({change}, abs(p-{point}))
                {point} = p""")
            tiles.append(write_tile(colour, body))
    return dedent(f"""\
        module m
        implicit none
        contains
        subroutine sweep(n,tn,u,v,w,work,su,sv,sw,s)
          integer :: n, tn, i, j, k, bi, bj, bk
          real(8) :: u(n,n,n), v(n,n,n), w(n,n,n), work(n,n,n), p, su, sv, sw, s
          !$omp parallel private(i,j,k,p,bi,bj,bk) reduction(max:su,sv,sw)
{indent("".join(tiles), " " * 10)}
          !$omp end parallel
          s = max(su,sv,sw)
        end subroutine
        end module
        """)


@pytest.mark.cuda
@pytest.mark.parametrize("real", ["real(8)", "real(4)"])
def test_component_maxima_stay_distinct(tmp_path, resident_builder, real):
    main = (RESIDENT / "diffusion/components.f90").read_text()
    project, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": write_components().replace("real(8)", real)},
        {"main": main.replace("real(8)", real)},
        ROUTINES,
    )
    records = project["reductions"]
    components = [["su"], ["sv"], ["sw"]] * 2
    assert [r["split"] for r in records if "split" in r] == components
    assert [r["variables"] for r in records if r.get("compiled")] == components
    assert (
        "".join(read_execution_plans(project)).count("fastest-first [i,j,k]")
        == 12
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=18)
    assert list(map(float, output.split()[:4])) == [2, 11, 4, 11]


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
        {
            "grid.f90": """\
module grid
  integer n
end module
""",
            "m.f90": source,
        },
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


@pytest.mark.parametrize(("divisor", "splits"), [("(2)", True), ("tn", False)])
def test_split_requires_literal_divisor(divisor, splits):
    source = write_sweep(IN_PLACE).replace("j+k-1,2)", f"j+k-1,{divisor})")
    joined, _ = join_strips(serialize(source), ROUTINES)
    _, records = lower_reductions(joined, ROUTINES)
    assert any("split" in r for r in records) == splits


@pytest.mark.parametrize("guard", [False, True])
def test_sweep_inside_grid_selection(tmp_path, guard):
    source = write_sweep(IN_PLACE).replace("integer :: n,", "integer :: l, n,")
    outer = "if (l == 1) then" if guard else ""
    close = "end if" if guard else ""
    opening = dedent(f"""\
        do l = 1, 2
          {outer}
          if (n > 1) then
            !$omp parallel do""")
    closing = dedent(f"""\
            end if
          {close}
        end do
        end subroutine""")
    source = source.replace("  !$omp parallel do", opening).replace(
        "end subroutine", closing
    )
    report, _ = prepare_sources(
        tmp_path, {"m.f90": source}, ROUTINES, minimum_nests=0
    )
    assert [r["split"] for r in report["reductions"] if "split" in r] == [["s"]]
    assert [
        r["variables"] for r in report["reductions"] if r.get("compiled")
    ] == [["s"]]


def test_iteration_with_boundary_call_keeps_both_colours(tmp_path):
    opening = dedent("""\
        do l = 1, 2
          if (n > 1) then
            call boundary(x(0,1,1))
            !$omp parallel private""")
    closing = dedent("""\
            end if
          end do
        end subroutine
        subroutine boundary(point)
          real(8) :: point
          point = 0
        end subroutine""")
    source = (
        write_colours()
        .replace("integer :: n,", "integer :: l, n,")
        .replace("!$omp parallel private", opening)
        .replace("end subroutine", closing)
    )
    report, _ = prepare_sources(
        tmp_path, {"m.f90": source}, ROUTINES, minimum_nests=0
    )
    assert [
        r["variables"] for r in report["reductions"] if r.get("compiled")
    ] == [["s"], ["s"]]
    assert (
        "".join(read_execution_plans(report)).count("fastest-first [i,j,k]")
        == 2
    )


def write_kinds(kind):
    return dedent(f"""\
        module kinds
          implicit none
          integer, parameter :: knd = {kind}
        end module
        """)


def check_elmm_nests(directory, project):
    """
    Check that the points of every sweep run at the same time.

    Each colour has one sweep that computes `work`, and three that update an
    array and reduce the change: of `u`, and of `c` on either grid.
    """
    assert not project["selection"]["rejected"]
    maxima = [["su"], ["su"], ["s"], ["s"], ["s"], ["s"]]
    records = project["reductions"]
    assert [r["split"] for r in records if "split" in r] == maxima
    assert [r["variables"] for r in records if r.get("compiled")] == maxima

    # Two sweeps of `work`, and the six updates.
    plans = "".join(read_execution_plans(project))
    assert plans.count("fastest-first [i,j,k]") == 8

    # Each reduction deals the points of all three loops to its threads.
    (rewritten,) = (directory / "prepared/rewritten").glob("*iterations.f90")
    text = rewritten.read_text()
    for number in range(1, len(maxima) + 1):
        assert f"* fort_red{number}_n2 * fort_red{number}_n3" in text
        assert f"do fort_red{number}_v_i" not in text


@pytest.mark.parametrize("kind", [4, 8])
def test_sweeps_of_elmm_map_every_loop(tmp_path, kind):
    project, _ = prepare_sources(
        tmp_path,
        {"kinds.f90": write_kinds(kind), "iterations.f90": ELMM_NESTS},
        ELMM_ROUTINES,
    )
    check_elmm_nests(tmp_path, project)


@pytest.mark.cuda
@pytest.mark.parametrize("kind", [4, 8])
def test_sweeps_of_elmm_match_native(tmp_path, resident_builder, kind):
    project, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"kinds.f90": write_kinds(kind), "iterations.f90": ELMM_NESTS},
        {"main": ELMM_PROGRAM},
        ELMM_ROUTINES,
    )
    check_elmm_nests(tmp_path, project)

    # In each of three steps, a colour takes three launches for `u` and two for
    # `c` on either grid.
    check_queue_modes(binaries, "main", tmp_path, launches=3 * 2 * (3 + 2 + 2))
