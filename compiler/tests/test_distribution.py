"""
A nest that is no region as it stands is split into loops that are, where
that keeps what every element sees: the parts of its body run one after another,
each over all iterations.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.analysis import ParallelizationError
from compiler.driver.options import CompilerOptions
from compiler.frontend import lower_file
from compiler.ir import ExecutionPlan, Loop
from compiler.transforms import optimize_function

HEAD = """module distribution
  implicit none
contains
  subroutine entry(a, b, c, x, y, n, m)
    real(8), intent(inout) :: a(:, :), b(:), c(:), x(:), y(:)
    integer, intent(in) :: n, m
    integer :: i, j
    real(8) :: t
"""
TAIL = """\
  end subroutine
end module
"""

# atax: b(i) is made over j, then every y(j) sums over i.
# Split, the sums run with j in parallel, i inside.
ATAX = """\
    do i = 1, n
      b(i) = 0
      do j = 1, m
        b(i) = b(i) + a(j, i) * x(j)
      end do
      do j = 1, m
        y(j) = y(j) + a(j, i) * b(i)
      end do
    end do
"""


def optimize_body(tmp_path: Path, body: str, *, opt_level: int = 1):
    """
    Lower an entry whose statements are `body`, and optimize it at the level
    `opt_level`.

    Its source is `distribution.f90` in `tmp_path`, with `body` from line 9.
    Returns the optimized function and its plan.
    """
    source = tmp_path / "distribution.f90"
    source.write_text(HEAD + body + TAIL)
    return optimize_function(
        lower_file(source, "entry"),
        options=CompilerOptions(opt_level=opt_level),
    )


class RegionLoops(NamedTuple):
    """The loops of a region, each named by its iterator."""

    # The loops that it runs in parallel.
    parallel: list[str]

    # Its `source_loops`: for a region that runs `i` in parallel and `j` inside
    # each of its iterations, of `do j` around `do i`, `["j", "i"]`.
    source: list[str]


def name_region_loops(plan: ExecutionPlan) -> list[RegionLoops]:
    """Name the loops of each region of the plan by their iterators."""
    return [
        RegionLoops(
            [loop.iterator.name for loop in region.loops],
            [loop.iterator.name for loop in region.source_loops],
        )
        for region in plan.regions
    ]


def test_a_vector_made_in_one_part_and_summed_over_in_the_next_is_two_loops(
    tmp_path: Path,
) -> None:
    function, plan = optimize_body(tmp_path, ATAX)
    assert any(
        "distribution" in report and "applied; 3 loops" in report
        for report in plan.reports
    )

    # The setting of b(i) joins its sum again.
    assert len(plan.regions) == 2
    made, summed = plan.regions
    assert [loop.iterator.name for loop in made.loops] == ["i"]
    assert [loop.iterator.name for loop in summed.loops] == ["j"]
    assert all(
        isinstance(statement, Loop) for statement in function.body.statements
    )


@pytest.mark.parametrize(
    ("opt_level", "region_loops", "fusion_reports"),
    [
        (
            0,
            [
                RegionLoops(["i"], []),
                RegionLoops(["i"], []),
                RegionLoops(["j"], ["i", "j"]),
            ],
            ("fusion: disabled (optimization level 0)",),
        ),
        # The setting of b(i) joins its sum again.
        (
            1,
            [RegionLoops(["i"], []), RegionLoops(["j"], ["i", "j"])],
            (
                "fusion at {source}:9 and {source}:9: applied; moved 0 scalar "
                "setup assignment(s)",
                "fusion at {source}:9 and {source}:9: skipped (different "
                "domains, runtime strides, or iterator/array-valued bounds)",
            ),
        ),
    ],
    ids=["opt0", "opt1"],
)
def test_the_report_names_a_distribution_before_the_interchange_of_its_loops(
    tmp_path: Path,
    opt_level: int,
    region_loops: list[RegionLoops],
    fusion_reports: tuple[str, ...],
) -> None:
    _function, plan = optimize_body(tmp_path, ATAX, opt_level=opt_level)
    assert name_region_loops(plan) == region_loops

    source = tmp_path / "distribution.f90"
    assert plan.reports == (
        f"distribution at {source}:9: applied; 3 loops",
        f"interchange at {source}:15: applied; j outside i",
        *(report.format(source=source) for report in fusion_reports),
    )


@pytest.mark.parametrize(
    ("opt_level", "fusion_reports"),
    [
        (0, ("fusion: disabled (optimization level 0)",)),
        (
            1,
            (
                "fusion at {source}:9 and {source}:9: skipped (first-region "
                "bounds reached only inside its sequential loops)",
            ),
        ),
    ],
    ids=["opt0", "opt1"],
)
def test_the_report_names_the_interchange_of_each_part_of_a_distribution(
    tmp_path: Path, opt_level: int, fusion_reports: tuple[str, ...]
) -> None:
    # Each part runs i in parallel, and j inside each of its iterations.
    _function, plan = optimize_body(
        tmp_path,
        """\
    do j = 2, m
      do i = 2, n
        a(i, j) = a(i, j - 1) + 1
        y(i) = y(i) + a(i - 1, j)
      end do
    end do
""",
        opt_level=opt_level,
    )
    assert name_region_loops(plan) == [RegionLoops(["i"], ["j", "i"])] * 2

    source = tmp_path / "distribution.f90"
    assert plan.reports == (
        f"distribution at {source}:9: applied; 2 loops",
        f"interchange at {source}:11: applied; i outside j",
        f"interchange at {source}:12: applied; i outside j",
        *(report.format(source=source) for report in fusion_reports),
    )


def test_the_statements_of_an_inner_loop_are_split_first(
    tmp_path: Path,
) -> None:
    # bicg: one loop over j sums into c(j) over i, and into b(i) over j.
    _function, plan = optimize_body(
        tmp_path,
        """\
    do i = 1, n
      b(i) = 0
      do j = 1, m
        c(j) = c(j) + x(i) * a(i, j)
        b(i) = b(i) + a(i, j) * y(j)
      end do
    end do
""",
    )
    assert [
        [loop.iterator.name for loop in region.loops] for region in plan.regions
    ] == [["i"], ["j"], ["i"]]


@pytest.mark.parametrize(
    ("opt_level", "fusion_start"),
    [
        (0, "fusion: disabled (optimization level 0)"),
        (
            1,
            "fusion at {source}:9 and {source}:9: skipped (Cannot "
            "parallelize: RAW loop-carried conflict",
        ),
    ],
    ids=["opt0", "opt1"],
)
def test_a_part_that_reads_what_an_earlier_part_wrote_in_an_earlier_iteration_may_follow_it(
    tmp_path: Path, opt_level: int, fusion_start: str
) -> None:
    # As one loop, each iteration reads what the one before wrote.
    function, plan = optimize_body(
        tmp_path,
        """\
    do i = 2, n
      b(i) = x(i) * 2
      c(i) = b(i - 1) + 1
    end do
""",
        opt_level=opt_level,
    )
    assert len(function.body.statements) == 2
    assert len(plan.regions) == 2

    source = tmp_path / "distribution.f90"
    distribution, fusion = plan.reports
    assert distribution == f"distribution at {source}:9: applied; 2 loops"
    assert fusion.startswith(fusion_start.format(source=source))


@pytest.mark.parametrize(
    "body",
    [
        # The second part writes in one iteration what the first reads in the
        # next.
        """\
    do i = 2, n
      c(i) = b(i - 1) + 1
      b(i) = c(i) * 2
    end do
""",
        # A scalar hands a value from one part to the other, and the second part
        # sums over i.
        """\
    do i = 1, n
      t = x(i) * 2
      do j = 1, m
        y(j) = y(j) + t * a(j, i)
      end do
    end do
""",
    ],
)
def test_parts_that_depend_on_each_other_stay_one_loop(
    tmp_path: Path, body: str
) -> None:
    with pytest.raises(
        ParallelizationError,
        match="Cannot parallelize|per-iteration definition",
    ):
        optimize_body(tmp_path, body)


def test_a_loop_whose_header_reads_what_its_body_writes_is_not_split(
    tmp_path: Path,
) -> None:
    with pytest.raises(ParallelizationError):
        optimize_body(
            tmp_path,
            """\
    do i = 1, n
      do j = 1, nint(b(i))
        b(i) = b(i) + 1
        y(j) = y(j) + x(i)
      end do
    end do
""",
        )


PRODUCTS = dedent("""\
    module products
    implicit none
    real(8), allocatable :: a(:, :), x(:), y(:), tmp(:), r(:), s(:), q(:)
    contains
    subroutine atax()
    integer :: i, j
    do i = 1, size(y)
      y(i) = 0
    end do
    do i = 1, size(tmp)
      tmp(i) = 0
      do j = 1, size(y)
        tmp(i) = tmp(i) + a(j, i) * x(j)
      end do
      do j = 1, size(y)
        y(j) = y(j) + a(j, i) * tmp(i)
      end do
    end do
    end subroutine
    subroutine bicg()
    integer :: i, j
    do i = 1, size(s)
      s(i) = 0
    end do
    do i = 1, size(q)
      q(i) = 0
      do j = 1, size(s)
        s(j) = s(j) + r(i) * a(j, i)
        q(i) = q(i) + a(j, i) * x(j)
      end do
    end do
    end subroutine
    end module
    """)

PRODUCTS_MAIN = dedent("""\
    program main
    use products
    implicit none
    integer :: i, j
    allocate(a(37, 53), x(37), y(37), tmp(53), r(53), s(37), q(53))
    do i = 1, 53
      do j = 1, 37
        a(j, i) = sin(0.1d0 * j + 0.37d0 * i)
      end do
      r(i) = cos(0.2d0 * i)
    end do
    do j = 1, 37
      x(j) = 1d0 / j
    end do
    !$fort enter
    call atax()
    call bicg()
    !$fort leave
    print '(es25.17)', sum(y), sum(tmp), sum(s), sum(q)
    !$fort close
    end program
    """)


@pytest.mark.cuda
def test_split_loops_run_on_the_device_as_the_source_runs(
    tmp_path: Path,
    build_cache,
) -> None:
    import os
    import subprocess

    from compiler.resident.build import build
    from compiler.resident.project import ResidentProject, Selection, prepare
    from compiler.tests.resident_application_support import (
        count_build_jobs,
        require_cuda_toolchain,
    )

    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, source = tmp_path / "products.f90", tmp_path / "main.f90"
    module.write_text(PRODUCTS)
    source.write_text(PRODUCTS_MAIN)
    project = ResidentProject(
        (module, source),
        Selection(("products::atax", "products::bicg"), minimum_nests=2),
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)

    # Each procedure is one entry: no loop of it is left on the host.
    assert (
        prepared["selection"]["entries"],
        prepared["selection"]["rejected"],
    ) == (2, [])
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=count_build_jobs(),
        cache=build_cache,
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    outputs = [
        subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env={**environment, **extra},
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        for name, extra in (
            ("main", {"FORT_RUNTIME_TRACE": "1"}),
            ("main-native", {}),
        )
    ]

    # No sum is reordered: the device gives what the source gives, to the last
    # bit.
    assert outputs[0].stdout == outputs[1].stdout

    # Two launches a procedure: the loops over the rows run in one, those over
    # the columns in the other.
    launches = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in outputs[0].stderr.splitlines()
    )
    assert launches == 4
