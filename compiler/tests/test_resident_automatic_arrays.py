"""
An automatic array that a loop of a selected procedure uses lives from one call
to the next.
"""

import re
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.resident.named_constants import collect_integer_constants
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.storage import keep_automatic_arrays
from compiler.tests.resident_application_support import require_fortran

COLUMNS = dedent("""\
    module columns
    implicit none
    integer, parameter :: levels = 8
    contains
    {prefix}subroutine diffuse(u, dz, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: u(0:n+1)
    real(8), intent(in) :: dz(0:n+1)
    {declared}
    integer :: k
    az = 1 / dz
    do k = 1, n  {marker}
      u(k) = u(k) + az(k) * (u(k+1) - 2 * u(k) + u(k-1))
    end do
    end subroutine
    end module
    """)


def write_columns(declared="real(8) :: az(0:n+1)", *, prefix="", marker=""):
    return COLUMNS.format(declared=declared, prefix=prefix, marker=marker)


def test_the_array_is_allocated_with_the_bounds_of_the_call_and_kept():
    text, records = keep_automatic_arrays(write_columns(), ["columns::diffuse"])
    assert records == [
        {"procedure": "columns::diffuse", "array": "az", "line": 9}
    ]

    # It is allocated before the first statement, and anew where a call comes
    # with other bounds; what an entry keeps of the old one is released first.
    assert (
        """REAL(KIND = 8), allocatable, save :: az(:)
integer :: k
if (allocated(az)) then
  if (any(lbound(az) /= [0]) .or. any(ubound(az) /= [n + 1])) then
    !$fort release(az)
    deallocate(az)
  end if
end if
if (.not. allocated(az)) allocate(az(0:n + 1))
az = 1 / dz
"""
        in text
    )


def test_each_array_of_a_declaration_is_judged_for_itself():
    declared = (
        "real(8) :: az(0:n+1), weights(levels), plane(n, 2:n), idle(n), s"
    )
    body = write_columns(declared).replace(
        "az(k) *", "az(k) * weights(1) * plane(1, 2) *"
    )
    text, records = keep_automatic_arrays(
        body, ["columns::diffuse"], collect_integer_constants([body])
    )
    assert [record["array"] for record in records] == ["az", "plane"]

    # What the loop does not name, and what has the bounds of constants, stays
    # on the stack.
    assert "REAL(KIND = 8) :: weights(levels), idle(n), s\n" in text
    assert "REAL(KIND = 8), allocatable, save :: az(:)\n" in text
    assert "REAL(KIND = 8), allocatable, save :: plane(:, :)\n" in text
    assert (
        "if (any(lbound(plane) /= [1, 2]) .or. any(ubound(plane) /= [n, n])) then\n"
        in text
    )
    assert "if (.not. allocated(plane)) allocate(plane(1:n, 2:n))\n" in text


@pytest.mark.parametrize(
    "changes",
    [
        # The bounds are constants.
        {"declared": "real(8) :: az(0:levels+1)"},
        # No automatic array.
        {"declared": "real(8), allocatable :: az(:)"},
        # No REAL array.
        {"declared": "integer :: az(0:n+1)"},
        # Each iteration has its own.
        {"marker": "!$fort private(k, az)"},
        # Each call needs its own.
        {"prefix": "recursive "},
        {"prefix": "pure "},
    ],
)
def test_an_array_that_is_not_one_calls_own_storage_of_real_values_stays(
    changes,
):
    source = write_columns(**changes)
    constants = collect_integer_constants([source])
    assert keep_automatic_arrays(source, ["columns::diffuse"], constants) == (
        source,
        [],
    )


# Another module's `n` is a constant; that of `diffuse` is its dummy argument.
SIZES = dedent("""\
    module sizes
    integer, parameter :: n = 8
    end module
    """)


def test_a_bound_names_a_constant_only_where_the_routine_sees_one():
    source = SIZES + write_columns()
    text, records = keep_automatic_arrays(
        source, ["columns::diffuse"], collect_integer_constants([source])
    )
    assert [record["array"] for record in records] == ["az"]


def test_a_procedure_that_is_not_selected_keeps_its_arrays():
    assert keep_automatic_arrays(write_columns(), ["columns::other"]) == (
        write_columns(),
        [],
    )
    assert keep_automatic_arrays(write_columns(), ["*::diffuse"])[1] != []


# A limited advection step: an automatic array, a function that is left an
# optional argument out of, a minimum of three values and a default LOGICAL
# mask.
TRANSPORT = dedent("""\
    module transport
    implicit none
    logical, allocatable :: open_face(:,:)
    real(8), allocatable :: slope(:,:)
    contains
    subroutine advect(s2, s, u, dz)
    real(8), contiguous, intent(inout) :: s2(-1:,-1:)
    real(8), contiguous, intent(in) :: s(-1:,-1:), u(-1:,-1:), dz(0:)
    real(8) :: az(0:ubound(dz, 1))
    real(8) :: sl, sr, flux
    integer :: i, k, n, m
    n = ubound(s, 1) - 2
    m = ubound(s, 2) - 2
    az = 1 / dz
    if (.not. allocated(slope)) allocate(slope(0:n, m))
    do k = 1, m
    do i = 0, n
    if (u(i,k) > 0) then
    sr = s(i+1,k) - s(i,k)
    sl = s(i,k) - s(i-1,k)
    else
    sr = s(i,k) - s(i+1,k)
    sl = s(i+1,k) - s(i+2,k)
    end if
    slope(i,k) = limited(sl, sr)
    end do
    end do
    do k = 1, m
    do i = 0, n
    if (open_face(i,k)) then
    if (u(i,k) > 0) then
    flux = u(i,k) * (s(i,k) + slope(i,k) / 2)
    else
    flux = u(i,k) * (s(i+1,k) + slope(i,k) / 2)
    end if
    s2(i,k) = s2(i,k) - az(k) * flux
    s2(i+1,k) = s2(i+1,k) + az(k) * flux
    end if
    end do
    end do
    end subroutine
    subroutine take(s, s2)
    real(8), contiguous, intent(inout) :: s(-1:,-1:)
    real(8), contiguous, intent(in) :: s2(-1:,-1:)
    integer :: i, k
    do k = lbound(s, 2), ubound(s, 2)
    do i = lbound(s, 1), ubound(s, 1)
    s(i,k) = s(i,k) + 0.1d0 * s2(i,k)
    end do
    end do
    end subroutine
    pure real(8) function limited(sl, sr, delta) result(res)
    real(8), intent(in) :: sl, sr
    real(8), intent(in), optional :: delta
    real(8) :: d
    d = 2
    if (present(delta)) d = delta
    if (sl * sr > 0) then
    res = sign(min(2 * abs(sr), d * abs(sl), (abs(sl) + 2 * abs(sr)) / 3), sl)
    else
    res = 0
    end if
    end function
    end module
    """)


def prepare_transport(directory, fortran):
    module = directory / "transport.f90"
    module.write_text(TRANSPORT)
    selection = Selection(
        ("transport::advect", "transport::take"), minimum_nests=3
    )
    return module, prepare(
        ResidentProject((module,), selection),
        directory / "prepared",
        fortran=fortran,
    )


def test_a_step_with_an_automatic_array_a_shorter_reference_and_a_mask_becomes_entries(
    tmp_path,
):
    _module, prepared = prepare_transport(tmp_path, require_fortran())
    summary = prepared["selection"]
    assert summary["rejected"] == []
    assert [
        (record["procedure"], record["array"])
        for record in prepared["automatic"]
    ] == [("transport::advect", "az")]
    assert [
        record["version"]
        for record in prepared["helpers"]
        if "version" in record
    ] == ["limited_fort_1"]

    # The statement that fills the kept array is a nest too: the array has the
    # shape of its declaration.
    assert [
        record.get("lowered") for record in prepared["array_statements"]
    ] == [True]
    text = (tmp_path / "prepared/sources/transport.f90").read_text()

    # The kept array is released where the bounds of a call differ, as a
    # statement of the domain.
    assert re.search(
        r"if \(any\(lbound\(az\) /= \[0\]\)[^\n]*\n\s*block\n(?:[^\n]*\n){2}\s*call resident%release\(az\)",
        text,
    )

    # The mask is bound as the words a default LOGICAL is stored in, and an
    # entry reads a word for what it says.
    assert re.search(r"resident%bind_logical32\(open_face\b", text)
    entries = [
        (Path(entry) / "shared_entry.cu").read_text()
        for entry in prepared["entries"]
    ]
    masked = [entry for entry in entries if "open_face" in entry]
    (masked,) = (entry for entry in entries if "open_face" in entry)
    assert re.search(r"if \(\(\w*open_face\[.*\] != 0\)\) \{", masked)

    # The smallest of three values is taken two at a time, in the order they are
    # written in.
    assert (
        "numeric::minimum(::generated_kernels::numeric::minimum((2 * ::fabs("
        in masked
    )


def test_a_function_result_stays_and_a_product_in_a_bound_is_no_assumed_size():
    source = dedent("""\
        module m
        contains
        function f(a, n) result(r)
        integer :: n, i
        real :: a(n), r(n)
        do i = 1, n
          r(i) = a(i)
        end do
        end function
        subroutine s(a, n)
        integer :: n, i
        real :: a(n), w(2*n), v(1:2*n)
        do i = 1, n
          w(i) = a(i)
          v(i) = a(i)
        end do
        end subroutine
        end module
        """)
    text, records = keep_automatic_arrays(source, ["m::f", "m::s"])

    # The result is the caller's; w(2*n) is as automatic as v(1:2*n).
    assert [(record["procedure"], record["array"]) for record in records] == [
        ("m::s", "w"),
        ("m::s", "v"),
    ]
    assert "real :: a(n), r(n)" in text


# A profile that the procedure fills and only a loop of its internal procedure
# reads.
STAGES = dedent("""\
    module stages
    implicit none
    contains
    subroutine stage(u, v, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: u(n), v(n)
    real(8) :: g(n), w(n)
    g = 1
    call advance(u)
    g = 2
    call advance(v)
    contains
    subroutine advance(x)
    real(8), intent(inout) :: x(:)
    real(8) :: w(3)
    integer :: k
    do k = 1, size(x)
      x(k) = x(k) - g(k) + w(1)
    end do
    end subroutine
    end subroutine
    end module
    """)


def test_an_array_that_only_a_loop_of_an_internal_procedure_uses_is_kept_too():
    # The loop's entry binds the array where it stands, and may read it after
    # the call that owns it has returned.
    text, records = keep_automatic_arrays(
        STAGES, ["stages::stage", "stages::stage::advance"]
    )
    assert records == [{"procedure": "stages::stage", "array": "g", "line": 7}]
    assert "REAL(KIND = 8), allocatable, save :: g(:)\n" in text

    # A name that the internal procedure declares for itself is not the host's
    # array.
    assert "REAL(KIND = 8) :: w(n)\n" in text
