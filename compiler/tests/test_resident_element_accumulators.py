"""
A nest that accumulates into one element of an array, which none of its loops
chooses, accumulates in a scalar.
"""

from textwrap import dedent

import pytest

from compiler.resident.reductions import (
    lower_element_accumulators,
    lower_reductions,
)
from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

# The flow through two faces of a box, each summed into its element of a small
# array.
FACES_SOURCE = RESIDENT / "element_accumulators/faces.f90"
FACES = FACES_SOURCE.read_text()


def test_element_becomes_scalar_that_nest_accumulates_in():
    text, records = lower_element_accumulators(FACES, ["faces::through"])
    assert records == [
        {"procedure": "faces::through", "line": 14, "elements": ["flux(We)"]},
        {"procedure": "faces::through", "line": 21, "elements": ["flux(ea)"]},
    ]
    assert "REAL(KIND = 8) :: fort_elt1\n" in text
    assert (
        dedent("""\
              fort_elt1 = flux(We)
              do k = 1, size(u, 3)
                do j = 1, size(u, 2)
                  if (kinds(0,j,k) <= 0) fort_elt1 = fort_elt1 + u(0,j,k)
                end do
              end do
              flux(We) = fort_elt1
            end if
            """)
        in text
    )

    # The directive stands right before its nest, and says of the scalar what it
    # says of the array.
    assert (
        dedent("""\
            fort_elt2 = flux(ea)
            !$fort reduction(+: flux) reduction(+: fort_elt2)
            do k = 1, size(u, 3)
              do j = 1, size(u, 2)
                fort_elt2 = fort_elt2 - u(nx,j,k)
            """)
        in text
    )

    assert (
        dedent("""\
            end do
            flux(ea) = fort_elt2
            flows = flux(1:2)
            """)
        in text
    )

    # The nests then only accumulate scalars: the one the directive names is
    # rewritten, the other where the description leaves the order of sums free.
    assert [
        record.get("variables")
        for record in lower_reductions(text, ["faces::through"])[1]
    ] == [
        None,
        ["fort_elt2"],
    ]
    assert [
        record.get("variables")
        for record in lower_reductions(
            text, ["faces::through"], unordered=["*"]
        )[1]
    ] == [
        ["fort_elt1"],
        ["fort_elt2"],
    ]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A loop chooses the element.
        ("flux(We) = flux(We) + u(0,j,k)", "flux(k) = flux(k) + u(0,j,k)"),
        # The nest reads another element, or the array whole.
        (
            "flux(We) = flux(We) + u(0,j,k)",
            "flux(We) = flux(We) + u(0,j,k) * flux(ea)",
        ),
        (
            "flux(We) = flux(We) + u(0,j,k)",
            "flux(We) = flux(We) + u(0,j,k) * sum(flux)",
        ),
        # It writes two elements.
        (
            "flux(We) = flux(We) + u(0,j,k)",
            "flux(We) = flux(We) + u(0,j,k)\n      flux(ea) = 0",
        ),
        # It writes an array element of another kind.
        (
            "flux(We) = flux(We) + u(0,j,k)",
            "flux(We) = flux(We) + u(0,j,k)\n      u(0,j,k) = 0",
        ),
        # The array may have other names.
        ("real(8) :: flux(6)", "real(8), target :: flux(6)"),
    ],
)
def test_nest_that_does_more_with_array_stays_as_it_is(old, new):
    first = FACES.split("!$fort")[0] + dedent("""\
        flows = flux(1:2)
        end subroutine
        end module
        """)
    assert first.count(old) == 1
    changed = first.replace(old, new)
    assert lower_element_accumulators(changed, ["faces::through"]) == (
        changed,
        [],
    )


def test_nest_in_loop_takes_directive_and_array_of_module_stays():
    # The loop around the first nest does more than accumulate.
    looped = FACES.replace(
        "if (nx > 1) then", "do nx = 1, 2\n  flows(nx) = 0"
    ).replace("end if\n!$fort", "end do\n!$fort")
    assert [
        record["line"]
        for record in lower_element_accumulators(looped, ["faces::through"])[1]
    ] == [22]

    held = FACES.replace("real(8) :: flux(6)\n", "").replace(
        "real(8), allocatable :: u",
        "real(8) :: flux(6)\nreal(8), allocatable :: u",
    )
    assert lower_element_accumulators(held, ["faces::through"]) == (held, [])


MAIN = RESIDENT / "element_accumulators/main.f90"


def test_both_nests_become_entries_where_order_of_sums_is_free(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path, (FACES_SOURCE,), ("faces::through",), reorder_sums=("*",)
    )
    assert prepared["selection"]["rejected"] == []
    assert [
        record["elements"] for record in prepared["element_accumulators"]
    ] == [["flux(We)"], ["flux(ea)"]]
    assert all(record.get("compiled") for record in prepared["reductions"])


@pytest.mark.cuda
def test_device_sums_faces_as_host_does(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FACES_SOURCE,),
        {"main": MAIN},
        ("faces::through",),
        reorder_sums=("*",),
    )
    device = run_program(binaries["main"], cwd=tmp_path, FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["main-native"], cwd=tmp_path)

    # Every term is a multiple of a quarter, so that every order of the sums
    # gives the same values.
    assert device.output == native.output

    assert count_launches(device.trace)


# The mean of a field over the cells a mask marks, summed as an OpenMP reduction
# over a small array.
MEAN_SOURCE = RESIDENT / "element_accumulators/mean.f90"
MEAN = MEAN_SOURCE.read_text()

DIRECTIVE = "!$omp parallel do private(i,j,k) reduction(+:s)"


def test_small_array_that_nest_sums_into_whole_gets_scalar_for_each_element():
    text = MEAN.replace(DIRECTIVE, "!$fort reduction(+: s) private(i, j, k)")
    text, records = lower_element_accumulators(text, ["masked::remove_mean"])
    assert records == [
        {
            "procedure": "masked::remove_mean",
            "line": 19,
            "elements": ["s(1)", "s(2)"],
        }
    ]
    assert (
        dedent("""\
            fort_elt1 = s(1)
            fort_elt2 = s(2)
            !$fort reduction(+: s) private(i, j, k) reduction(+: fort_elt1) reduction(+: fort_elt2)
            """)
        in text
    )
    assert (
        """\
      if (active(i,j,k)) then
        fort_elt1 = fort_elt1 + (a(i, j, k) * dz(k))
        fort_elt2 = fort_elt2 + (dz(k))
      end if
"""
        in text
    )
    assert (
        dedent("""\
            end do
            s(1) = fort_elt1
            s(2) = fort_elt2
            """)
        in text
    )

    # The nest then only accumulates scalars, in the order the directive leaves
    # free.
    (rewritten,) = (
        record
        for record in lower_reductions(text, ["masked::remove_mean"])[1]
        if "tag" in record
    )
    assert rewritten["variables"] == ["fort_elt1", "fort_elt2"]


def test_small_array_that_nest_sums_into_element_by_element_gets_scalar_for_each_element():
    text = MEAN.replace(DIRECTIVE, "!$fort reduction(+: s)").replace(
        "if (active(i,j,k)) s = s + [a(i,j,k) * dz(k), dz(k)]",
        "s(2) = s(2) + dz(k)\n      s(1) = s(1) + a(i,j,k) * dz(k)",
    )
    text, records = lower_element_accumulators(text, ["masked::remove_mean"])
    assert [record["elements"] for record in records] == [["s(1)", "s(2)"]]
    assert (
        """\
      fort_elt2 = fort_elt2 + dz(k)
      fort_elt1 = fort_elt1 + a(i,j,k) * dz(k)
"""
        in text
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # More elements than a small array has, and bounds that are no
        # constants.
        ("real(knd) :: s(2)", "real(knd) :: s(17)"),
        ("real(knd) :: s(2)", "real(knd) :: s(nx)"),
        # A value that is not one value, or not one for each element.
        ("[a(i,j,k) * dz(k), dz(k)]", "[a(i,j:j,k) * dz(k), dz(k)]"),
        ("[a(i,j,k) * dz(k), dz(k)]", "[a(i,j,k) * dz(k), dz(k), 1._knd]"),
        ("[a(i,j,k) * dz(k), dz(k)]", "[a(i,j,k) * dz(k), dz]"),
        # The nest reads the array, or assigns it without accumulating it.
        ("if (active(i,j,k)) s = s", "if (active(i,j,k) .and. s(1) > 0) s = s"),
        (
            "s = s + [a(i,j,k) * dz(k), dz(k)]",
            "s = [a(i,j,k) * dz(k), dz(k)] * s(1)",
        ),
        ("s = s + [a(i,j,k) * dz(k), dz(k)]", "s = [a(i,j,k) * dz(k), dz(k)]"),
        # Two elements that a variable chooses.
        (
            "if (active(i,j,k)) s = s + [a(i,j,k) * dz(k), dz(k)]",
            "s(nx) = s(nx) + dz(k)\n      s(ny) = s(ny) + dz(k)",
        ),
        # The array may have other names.
        ("real(knd) :: s(2)", "real(knd), target :: s(2)"),
    ],
)
def test_nest_that_does_more_with_small_array_stays_as_it_is(old, new):
    text = MEAN.replace(DIRECTIVE, "!$fort reduction(+: s)")
    assert text.count(old) == 1
    changed = text.replace(old, new)
    assert lower_element_accumulators(changed, ["masked::remove_mean"]) == (
        changed,
        [],
    )


def test_openmp_reduction_over_small_array_becomes_entry(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path, (MEAN_SOURCE,), ("masked::remove_mean",)
    )
    assert prepared["selection"]["rejected"] == []
    assert [
        record["elements"] for record in prepared["element_accumulators"]
    ] == [["s(1)", "s(2)"]]
    (reduction,) = prepared["reductions"]
    assert reduction["variables"] == ["fort_elt1", "fort_elt2"]
    assert reduction["compiled"]

    # Without the clause the order of the sum is not free: the nest stays on the
    # host.
    unordered = MEAN.replace(DIRECTIVE, "!$omp parallel do private(i,j,k)")
    prepared, _ = prepare_sources(
        tmp_path,
        {MEAN_SOURCE.name: unordered},
        ("masked::remove_mean",),
        output="unordered",
    )
    assert [record["reason"] for record in prepared["reductions"]] == [
        "the sum fort_elt1 depends on the order of its terms; a reduction(+: fort_elt1) directive, an OpenMP "
        "clause or the description's reorder_sums says the order is free"
    ]
