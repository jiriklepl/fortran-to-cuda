"""
In a nest, an array operation of run-time extent becomes the loops it stands
for.
"""

import os
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.frontend.syntax import parse_fortran
from compiler.resident.array_statements import (
    _has_constant_extent,
    _read_affine_form,
    _Section,
    lower_section_operations,
)
from compiler.resident.names import Modules, Names
from compiler.resident.procedures import list_procedures
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    require_fortran,
    run_before_and_after,
)
from compiler.tests.source_paths import RESIDENT

FLOWS = (RESIDENT / "section_operations/flows.f90").read_text()


def find_rate_body(text: str) -> str:
    return text[text.index("subroutine rate") : text.index("end subroutine")]


def test_reduction_of_run_time_extent_is_loop_that_adds_elements_in_order():
    text, records = lower_section_operations(FLOWS, ["flows::rate"])
    assert records == [
        {"procedure": "flows::rate", "line": line, "loops": loops}
        for line, loops in (
            (15, ["sum"]),
            (19, ["sum"]),
            (23, ["assignment"]),
            (24, ["count"]),
            (28, ["sum"]),
        )
    ]
    rate = find_rate_body(text)

    # Each value is a scalar of the type of the elements, and each loop variable
    # an integer.
    assert (
        """\
  REAL(KIND = knd) :: fort_aop1
  REAL(KIND = knd) :: fort_aop2
  integer :: fort_aop4
"""
        in rate
    )
    assert (
        "  integer :: fort_aop1_1, fort_aop2_1, fort_aop2_2, fort_aop3_1, fort_aop4_1, fort_aop5_1, fort_aop5_2\n"
        in rate
    )
    assert (
        dedent("""\
            do k = 1, size(a, 2)
              fort_aop1 = 0
              do fort_aop1_1 = lbound(a,1), ubound(a,1)
                fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))
              end do
              r = r + fort_aop1 * dz(k)
            end do
            """)
    ) in rate

    # A SPREAD of a section is its element at the position without the dimension
    # it repeats along.
    assert (
        """\
  do fort_aop2_2 = 1, ny
    do fort_aop2_1 = 1, nx
      fort_aop2 = fort_aop2 + (rhs(fort_aop2_1, fort_aop2_2, k) * dx(fort_aop2_1) * dy(fort_aop2_2))
"""
    ) in rate

    # An assignment becomes the loop it stands for, under its condition.
    assert (
        """\
    if (kinds(nx, j, k) <= 0) then
      do fort_aop3_1 = nx, nx + ny
        u(fort_aop3_1, j, k) = u(fort_aop3_1, j, k) + 1
      end do
    end if
"""
    ) in rate
    assert (
        """\
    fort_aop4 = 0
    do fort_aop4_1 = 1, nx
      if (kinds(fort_aop4_1, j, k) > 0) fort_aop4 = fort_aop4 + 1
    end do
    n = fort_aop4
"""
    ) in rate

    # The front end takes a section of three elements.
    assert "    w(1) = sum(w(1:3))\n" in rate

    # Outside loops the sum is a nest of its own, which accumulates the scalar
    # in the order of the source.
    assert (
        dedent("""\
            fort_aop5 = 0
            do fort_aop5_2 = lbound(a,2), ubound(a,2)
              do fort_aop5_1 = lbound(a,1), ubound(a,1)
                fort_aop5 = fort_aop5 + (a(fort_aop5_1, fort_aop5_2))
              end do
            end do
            r = r + mean + n + fort_aop5
            """)
    ) in rate


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            "sum(a(:,k))",
            "sum(a(:,k), mask=a(:,k) > 0)",
            "    if (a(fort_aop1_1, k) > 0) fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))\n",
        ),
        (
            "sum(a(:,k))",
            "dot_product(a(:,k), a(:,1))",
            "    fort_aop1 = fort_aop1 + (a(fort_aop1_1, k)) * (a(fort_aop1_1, 1))\n",
        ),
        (
            "sum(a(:,k))",
            "merge(1, 0, any(a(:,k) > 0))",
            "    if (a(fort_aop1_1, k) > 0) fort_aop1 = .true.\n",
        ),
        (
            "sum(a(:,k))",
            "merge(1, 0, all(a(:,k) > 0))",
            "    if (.not. (a(fort_aop1_1, k) > 0)) fort_aop1 = .false.\n",
        ),
    ],
)
def test_masked_sums_products_and_logical_reductions_are_loops_too(
    old, new, expected
):
    text, records = lower_section_operations(
        FLOWS.replace(old, new), ["flows::rate"]
    )
    assert records[0]["line"] == 15
    assert expected in find_rate_body(text)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # A sum along a dimension is not taken, nor a sum of sums.
        (
            "sum(a(:,k))",
            "sum(a(:,k), dim=1)",
            "sum with DIM or KIND gives no scalar of its own type",
        ),
        (
            "sum(a(:,k))",
            "sum(sum(a, dim=1))",
            "the intrinsic sum is not applied element by element",
        ),
        # The elements combine reals of two kinds.
        (
            "sum(a(:,k))",
            "sum(a(:,k) * real(k, 4))",
            "the type of what the intrinsic real gives is not followed",
        ),
        # A function of the elements that is not one element by element.
        (
            "sum(a(:,k))",
            "sum(a(:,k) * norm2(a(:,k)))",
            "the intrinsic norm2 is not applied element by element",
        ),
    ],
)
def test_what_loops_could_not_compute_as_statement_does_stays_with_its_reason(
    old, new, reason
):
    changed = FLOWS.replace(old, new)
    text, records = lower_section_operations(changed, ["flows::rate"])
    assert records[0] == {
        "procedure": "flows::rate",
        "line": 15,
        "reason": reason,
    }
    assert "  r = r + " + new + " * dz(k)\n" in find_rate_body(text)


def test_loop_calling_routine_keeps_its_statements_on_host():
    called = FLOWS.replace(
        "  r = r + sum(a(:,k)) * dz(k)\n",
        """\
  r = r + sum(a(:,k)) * dz(k)
  call note(r)
""",
    )
    text, records = lower_section_operations(called, ["flows::rate"])
    assert [record["line"] for record in records] == [20, 24, 25, 29]
    assert (
        """\
  r = r + sum(a(:,k)) * dz(k)
  call note(r)
"""
    ) in find_rate_body(text)


NORMS_SOURCE = RESIDENT / "section_operations/norms.f90"
NORMS = NORMS_SOURCE.read_text()


def test_maxval_and_minval_are_loops_that_start_from_what_no_element_gives():
    text, records = lower_section_operations(NORMS, ["norms::*"])
    assert records == [
        {"procedure": procedure, "line": line, "loops": loops}
        for procedure, line, loops in (
            ("norms::maxabs", 9, ["maxval"]),
            ("norms::solve", 20, ["maxval", "minval"]),
            ("norms::solve", 21, ["sum"]),
            ("norms::solve", 22, ["sum"]),
        )
    ]

    # Outside every nest the loops are a nest of their own; no order of the
    # elements changes their maximum.
    assert "res = maxval(abs(a))" not in text
    assert (
        dedent("""\
            fort_aop1 = -huge(fort_aop1)
            !$fort reduction(max: fort_aop1)
            do fort_aop1_3 = lbound(a,3), ubound(a,3)
            """)
    ) in text

    # A NaN element is passed over, as MAXVAL passes it over.
    # Where the loops end on their first value, every element may have been a
    # NaN or minus infinity, and MAXVAL gives a NaN or minus infinity: it is
    # asked.
    assert (
        dedent("""\
                  if ((ABS(a(fort_aop1_1, fort_aop1_2, fort_aop1_3))) == (ABS(a(fort_aop1_1, fort_aop1_2, &
                    fort_aop1_3)))) fort_aop1 = max(fort_aop1, (ABS(a(fort_aop1_1, fort_aop1_2, fort_aop1_3))))
                end do
              end do
            end do
            if (fort_aop1 == -huge(fort_aop1)) fort_aop1 = MAXVAL(ABS(a))
            res = fort_aop1
            """)
    ) in text

    # In a loop around nests, likewise.
    # A LOGICAL second argument is the mask; a section runs over its bounds.
    assert (
        """\
  fort_aop2 = -huge(fort_aop2)
  !$fort reduction(max: fort_aop2)
  do fort_aop2_3 = 1, n
"""
    ) in text
    assert (
        """\
  fort_aop3 = huge(fort_aop3)
  !$fort reduction(min: fort_aop3)
  do fort_aop3_3 = lbound(weight,3), ubound(weight,3)
"""
    ) in text
    assert (
        """\
        if ((weight(fort_aop3_1, fort_aop3_2, fort_aop3_3) > 0) .and. (1 - weight(fort_aop3_1, fort_aop3_2, &
          fort_aop3_3)) == (1 - weight(fort_aop3_1, fort_aop3_2, fort_aop3_3))) fort_aop3 = min(fort_aop3, &
          (1 - weight(fort_aop3_1, fort_aop3_2, fort_aop3_3)))
"""
    ) in text
    assert (
        """\
  if (fort_aop3 == huge(fort_aop3)) fort_aop3 = MINVAL(1 - weight, weight > 0)
  rnorm = MAX(fort_aop2, fort_aop3)
"""
    ) in text

    # A sum of reals adds in the order of the source, which only the source can
    # leave free; one of integers gives the same in any order.
    assert "  fort_aop4 = 0\n  do fort_aop4_3" in text
    assert (
        """\
    fort_aop5 = 0
    !$fort reduction(+: fort_aop5)
    do fort_aop5_1"""
        in text
    )
    assert "  if (rnorm < 1) then\n" in text

    # The maximum of no INTEGER element is one less than -huge; integers have no
    # NaN and no infinity.
    integers = NORMS.replace(
        "real(knd), allocatable :: r(:,:,:), weight",
        "integer, allocatable :: r(:,:,:), weight",
    )
    text = lower_section_operations(integers, ["norms::solve"])[0]
    assert (
        """\
  fort_aop1 = -huge(fort_aop1) - 1
  !$fort reduction(max: fort_aop1)
  do fort_aop1_3 = 1, n
    do fort_aop1_2 = 1, n
      do fort_aop1_1 = 1, n
        fort_aop1 = max(fort_aop1, (ABS(r(fort_aop1_1, fort_aop1_2, fort_aop1_3))))
      end do
    end do
  end do
  fort_aop2 = huge(fort_aop2)
"""
    ) in text
    assert "MAXVAL(" not in text


def test_maxval_of_reals_in_nest_stays_and_one_of_integers_is_its_loops():
    nested = NORMS.replace(
        "    r(i,1,1) = 2 * r(i,1,1)\n",
        "    r(i,1,1) = maxval(abs(r(1:n,i,1:n)))\n",
    )
    assert nested != NORMS

    # In a nest, the loops could not ask MAXVAL where they end on their first
    # value.
    text, records = lower_section_operations(nested, ["norms::solve"])
    assert records[0] == {
        "procedure": "norms::solve",
        "line": 18,
        "reason": (
            "maxval of reals in a nest: its loops cannot give the NaN or the infinity it gives where it takes no other "
            "element"
        ),
    }
    assert "    r(i,1,1) = maxval(abs(r(1:n,i,1:n)))\n" in text

    integers = nested.replace(
        "real(knd), allocatable :: r(:,:,:), weight",
        "integer, allocatable :: r(:,:,:), weight",
    )
    text, records = lower_section_operations(integers, ["norms::solve"])
    assert records[0] == {
        "procedure": "norms::solve",
        "line": 18,
        "loops": ["maxval"],
    }
    assert (
        """\
  do i = 1, n
    fort_aop1 = -huge(fort_aop1) - 1
    do fort_aop1_2 = 1, n
      do fort_aop1_1 = 1, n
        fort_aop1 = max(fort_aop1, (ABS(r(fort_aop1_1, i, fort_aop1_2))))
      end do
    end do
    r(i, 1, 1) = fort_aop1
  end do
"""
    ) in text


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # Along a dimension, the reduction is an array.
        (
            "maxval(abs(a))",
            "maxval(abs(a), dim=1)",
            "maxval with DIM or KIND gives no scalar of its own type",
        ),
        (
            "maxval(abs(a))",
            "maxval(abs(a), 1)",
            "maxval with DIM or KIND gives no scalar of its own type",
        ),
        # A function of the elements that is not one element by element.
        (
            "maxval(abs(a))",
            "maxval(abs(a) * norm2(a))",
            "the intrinsic norm2 is not applied element by element",
        ),
    ],
)
def test_maxval_loops_could_not_compute_stays_with_its_reason(old, new, reason):
    changed = NORMS.replace(old, new)
    text, records = lower_section_operations(changed, ["norms::maxabs"])
    assert records == [
        {"procedure": "norms::maxabs", "line": 9, "reason": reason}
    ]
    assert "res = " + new + "\n" in text


def test_maximum_of_dummy_called_with_section_is_reduction_on_device(
    tmp_path,
):
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")

    source = NORMS_SOURCE
    project = ResidentProject(
        sources=(source,), selection=Selection(("norms::maxabs",))
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)

    # The nest of the maximum is rewritten as a reduction whose nests compile.
    # Left on the host is the statement that asks MAXVAL where the loops end on
    # their first value: it takes the array only where it runs.
    assert [record["loops"] for record in prepared["section_operations"]] == [
        ["maxval"]
    ]
    assert [
        (record["variables"], record.get("compiled"))
        for record in prepared["reductions"]
    ] == [(["fort_aop1"], True)]
    assert prepared["selection"]["rejected"] == []
    assert [(item["text"], item["arrays"]) for item in prepared["audit"]] == [
        (
            "IF (fort_aop1 == - HUGE(fort_aop1)) fort_aop1 = MAXVAL(ABS(a))",
            ["a"],
        )
    ]


PLANE = RESIDENT / "section_operations/plane.f90"

MAIN = RESIDENT / "section_operations/main.f90"


@pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_flow_rate_through_planes_is_entry(tmp_path):
    module = PLANE
    prepared = prepare(
        ResidentProject(
            (module,), Selection(("plane::flow",), reorder_sums=("*",))
        ),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert prepared["selection"]["rejected"] == []

    # The line is that of the text the preparation had made of the source by
    # then.
    assert prepared["section_operations"] == [
        {
            "procedure": "plane::flow",
            "line": 12,
            "loops": ["sum"],
            "source": str(module),
        }
    ]
    assert [record.get("compiled") for record in prepared["reductions"]] == [
        True
    ]


@pytest.mark.cuda
def test_device_gives_flow_rate_host_gives(tmp_path, resident_builder):
    module, source = PLANE, MAIN
    project = ResidentProject(
        (module, source), Selection(("plane::flow",), reorder_sums=("*",))
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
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

    # Every term is a multiple of an eighth, so that the order of the sum over
    # the planes does not show.
    assert outputs[0].stdout == outputs[1].stdout
    assert any(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in outputs[0].stderr.splitlines()
    )


def test_bound_of_kind_and_one_that_names_constant_are_read_as_front_end_reads_them():
    text = dedent("""\
        module m
        integer, parameter :: n = 8
        contains
        subroutine s(k)
        integer, intent(in) :: k
        end subroutine
        end module
        """)
    scope = next(list_procedures(parse_fortran(text)))
    names = Names(scope, Modules.read(text, []))

    # The constant of a kind is its value: 1_8 is one, of kind 8.
    one = _read_affine_form("1_8", names)
    assert one is not None
    assert (one.terms, one.constant) == ({}, 1)

    # A named constant is a constant whose value is not known here.
    shifted = _read_affine_form("k + 2*n - 1_8", names)
    assert shifted is not None
    assert (shifted.terms, shifted.constant) == ({"k": 1}, -1)
    assert _read_affine_form("k / 2", names) is None
    assert _has_constant_extent(_Section("k", "k + n - 1_8", None), names)
    assert not _has_constant_extent(_Section("1", "k", None), names)


@pytest.mark.parametrize("local", [False, True], ids=["module", "routine"])
def test_sum_keeps_double_precision_when_wp_is_shadowed(tmp_path, local):
    wp = "integer, parameter :: wp = kind(1.0)"
    source = tmp_path / "fields.f90"
    source.write_text(
        dedent(f"""\
        module kinds
          implicit none
          integer, parameter :: wp = kind(1.0d0)
        end module kinds

        module fields
          use kinds, only: wp
          implicit none
          real(wp), allocatable :: x(:)
        end module fields

        module m
          use fields, only: x
          implicit none
          {"" if local else wp}
        contains
          subroutine total(t)
            {wp if local else ""}
            real(kind(1.0d0)), intent(out) :: t
            t = sum(x)
          end subroutine total
        end module m
        """)
    )
    prepared = prepare(
        ResidentProject((source,), Selection(("m::*",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    rewritten = Path(prepared["sources"][0]["resident"]).read_text()
    before, after = run_before_and_after(
        tmp_path,
        source.read_text(),
        (RESIDENT / "section_operations/total.f90").read_text(),
        rewritten,
    )
    assert after == before == ["1.0000000030000000E+00"]
    assert "t = sum(x)" in rewritten
    (record,) = prepared["section_operations"]
    assert record["procedure"] == "m::total"
    assert "wp" in record["reason"]


@pytest.mark.parametrize(
    ("wp", "matches"),
    [
        ("use fields, only: wp", True),
        ("use iso_fortran_env, only: wp => real64", True),
        ("use iso_fortran_env, only: wp => real32", False),
        ("", False),
    ],
)
def test_section_reductions_require_matching_intrinsic_kinds(wp, matches):
    source = dedent(f"""\
        module fields
          use iso_fortran_env, only: wp => real64
          real(wp), allocatable :: x(:)
        end module
        module m
          use fields, only: x
          {wp}
        contains
          subroutine reduce(t)
            double precision :: t
            t = sum(x)
            t = maxval(x)
            t = minval(x)
            t = dot_product(x,x)
          end subroutine
        end module
        """)
    text, records = lower_section_operations(source, ["m::reduce"])
    if matches:
        assert [record.get("loops") for record in records] == [
            ["sum"],
            ["maxval"],
            ["minval"],
            ["dot_product"],
        ]
    else:
        assert text == source
        assert len(records) == 4
        assert all("wp" in record.get("reason", "") for record in records)


def test_reductions_check_both_declarations_with_same_type_spec():
    source = dedent("""\
        module fields
          integer, parameter :: wp = 8
          real(wp), allocatable :: x(:)
        end module
        module m
          use fields, only: x
          integer, parameter :: wp = 4
        contains
          subroutine reduce(y,t)
            real(wp) :: y(:)
            double precision :: t
            t = sum(x*y)
            t = dot_product(y,x)
            t = sum(y)
          end subroutine
        end module
        """)
    text, (summed, product, local) = lower_section_operations(
        source, ["m::reduce"]
    )
    assert "t = sum(x*y)" in text
    assert "t = dot_product(y,x)" in text
    assert "wp of x" in summed.get("reason", "")
    assert "wp of x" in product.get("reason", "")
    assert local.get("loops") == ["sum"]
