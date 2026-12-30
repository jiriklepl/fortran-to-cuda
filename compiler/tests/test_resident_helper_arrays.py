"""
A routine that a nest takes in addresses the arrays it is handed by the bounds
it declares for them.
"""

from textwrap import dedent

from compiler.tests.resident_application_support import (
    prepare_sources,
    read_entry_source,
)
from compiler.tests.resident_helper_arrays_support import GRADS, POINTS


def test_helper_shifts_its_dummy_by_its_own_bounds_and_hands_it_on_as_it_came(
    tmp_path,
):
    prepared, _ = prepare_sources(tmp_path, (GRADS,), ("grads::sums",))
    assert prepared["selection"]["rejected"] == []
    entry_source = read_entry_source(prepared["entries"][0])

    # The nest reads its own array by the bounds it has there, and hands the
    # helpers another.
    assert (
        "u((i + 3) - fort_region_lb_u_1 + 1, (j + 3) - fort_region_lb_u_2 + 1)"
        in entry_source
    )

    # The function names its dummy argument like the nest names an array of its
    # own: the element it reads is the one its declaration says, and the array
    # goes on to the routine it calls as it came.
    function = entry_source[
        entry_source.index("PURE FUNCTION fort_helper_0") : entry_source.index(
            "PURE SUBROUTINE fort_helper_1"
        )
    ]
    assert "CALL fort_helper_1(i, j, u, g)" in function
    assert "u((i) - (- 1) + 1, (j) - (- 1) + 1)" in function
    assert (
        "fort_region_lb_u"
        not in entry_source[entry_source.index("PURE FUNCTION fort_helper_0") :]
    )


def test_helper_takes_lower_bounds_from_argument(tmp_path):
    for bound in ("-1", "lb"):
        text = dedent(f"""\
                module ib
                implicit none
                integer, allocatable :: xs(:), ys(:), zs(:)
                real(8), allocatable :: Viscosity(:,:,:), Visc2(:,:,:)
                contains
                pure recursive function interp(xi, yj, zk, U, lb) result(Uint)
                  real(8) :: Uint
                  integer, intent(in) :: xi, yj, zk, lb
                  real(8), dimension({bound}:,{bound}:,{bound}:), intent(in) :: U
                  Uint = U(xi, yj, zk)
                end function
                pure recursive function visc(xi, yj, zk, V) result(src)
                  real(8) :: src
                  integer, intent(in) :: xi, yj, zk
                  real(8), intent(in) :: V(-1:,-1:,-1:)
                  src = interp(xi, yj, zk, V, -1)
                end function
                subroutine stresses()
                  integer :: i
                  do i = 1, size(xs)
                    Visc2(xs(i), ys(i), zs(i)) = visc(xs(i), ys(i), zs(i), Viscosity)
                  end do
                end subroutine
                end module
                """)
        prepared, _ = prepare_sources(
            tmp_path, {"ib.f90": text}, ("ib::stresses",), output=bound
        )
        assert prepared["selection"]["entries"] == 1, prepared["selection"]


def test_two_callers_share_interpolation_helper_with_different_bounds(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path, (POINTS,), ("grads::subgridstresses",)
    )
    assert prepared["selection"]["rejected"] == []
    assert prepared["selection"]["entries"] == 1


def test_embedded_helper_keeps_contiguous_statement(tmp_path):
    source = dedent("""\
        module m
        implicit none
        contains
        pure real function get_value(x, i)
          implicit none (external)
          real, intent(in) :: x(:)
          contiguous :: x
          integer, intent(in) :: i
          get_value = x(i)
        end function
        subroutine fill(a, b)
          real, contiguous, intent(in) :: a(:)
          real, intent(out) :: b(:)
          integer :: i
          do i = 1, 10
            b(i) = get_value(a, i)
          end do
        end subroutine
        end module
        """)
    prepared, _ = prepare_sources(tmp_path, {"m.f90": source}, ("m::fill",))
    (entry,) = prepared["entries"]
    written = read_entry_source(entry)
    assert "CONTIGUOUS :: x" in written
    assert "implicit none (external)" in written.lower()
