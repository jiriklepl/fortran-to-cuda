"""
The resident domain over the reference backend of the runtime, which keeps the
device copies in host memory: lifetimes that need no GPU.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_absent_support import HEAT, PROCEDURES
from compiler.tests.resident_application_support import require_fortran

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"

pytestmark = pytest.mark.native


@pytest.fixture(scope="module")
def reference_domain(tmp_path_factory):
    """Compile the domain and the reference backend once; return both."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")
    fortran = require_fortran()
    directory = tmp_path_factory.mktemp("reference_domain")
    for command in (
        [
            compiler,
            "-std=c++17",
            "-DFORT_SCOPE_CPU_TEST",
            "-x",
            "c++",
            "-c",
            str(RUNTIME / "scoped_runtime.cu"),
            "-o",
            str(directory / "runtime.o"),
        ],
        *(
            [
                fortran,
                "-c",
                str(RUNTIME / source),
                "-J",
                str(directory),
                "-o",
                str(directory / f"{Path(source).stem}.o"),
            ]
            for source in ("scoped_memory.f90", "resident_domain.f90")
        ),
    ):
        subprocess.run(command, check=True, capture_output=True, timeout=300)
    return fortran, directory


def run(
    reference_domain, directory: Path, program: str, **environment: str
) -> list[str]:
    """
    Compile a program with the domain, run it with these variables in its
    environment, and return what it prints.
    """
    result = run_to_end(reference_domain, directory, program, **environment)
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


def run_to_end(
    reference_domain, directory: Path, program: str, **environment: str
) -> subprocess.CompletedProcess[str]:
    """
    Compile a program with the domain and run it with these variables in its
    environment, however it ends.
    """
    fortran, built = reference_domain
    source = directory / "program.f90"
    source.write_text(program)
    executable = directory / "program"
    subprocess.run(
        [
            fortran,
            "-I",
            str(built),
            str(source),
            *(
                str(built / name)
                for name in (
                    "scoped_memory.o",
                    "resident_domain.o",
                    "runtime.o",
                )
            ),
            "-lstdc++",
            "-lpthread",
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        timeout=300,
    )
    return subprocess.run(
        [str(executable)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, **environment},
    )


# A REAL32 array of a shape that it takes from a pointer over one element.
# Only its address and its shape are used: nothing of it is read or written.
LARGE = """\
program large
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), target :: one(1)
  real(c_float), pointer :: b(:,:,:)
  integer(c_int64_t) :: handle
  call c_f_pointer(c_loc(one), b, [{shape}])
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  handle = owner%bind_real32(b, lbound(b), .true.)
  print '(l1)', handle /= 0
  print '(i0)', size(owner%held(b))
  call owner%release(b)
  print '(l1)', owner%kept([handle])
  call owner%close()
end program
"""


# A default INTEGER counts 2**31 elements as -2**31, and 2**32 as none.
@pytest.mark.parametrize("shape", ["2048, 1024, 1024", "2048, 2048, 1024"])
def test_array_past_default_integer_count_is_kept_and_released(
    reference_domain, tmp_path, shape
):
    # Bound, asked for by host statements, and retired by its release.
    program = LARGE.format(shape=shape)
    assert run(reference_domain, tmp_path, program) == ["T", "1", "F"]


# Three sites of lent storage: one whose bounds shift on each call, one of
# which two calls are under way at once, as in a recursive routine, and one
# that comes back to one shape and then takes another once.
LENT = """\
program lent
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), pointer, contiguous :: values(:,:,:), inner(:,:,:)
  integer :: k
  call owner%begin_epoch(0_c_int, 268435456_c_size_t)
  do k = 1, 64
    call owner%work(77_c_int64_t, [k, 1, 1], [k + 63, 64, 64], values)
    values = 1
    call owner%work_done(values)
  enddo
  call owner%work(78_c_int64_t, [1, 1, 1], [8, 8, 8], values)
  call owner%work(78_c_int64_t, [1, 1, 1], [8, 8, 8], inner)
  call owner%work_done(inner)
  call owner%work_done(values)
  do k = 1, 3
    call owner%work(79_c_int64_t, [1, 1, 1], [16, 16, 16], values)
    call owner%work_done(values)
  enddo
  call owner%work(79_c_int64_t, [1, 1, 1], [4, 4, 4], values)
  call owner%work_done(values)
  print '(i0)', owner%lent_bytes()
  call owner%end_epoch()
  print '(i0)', owner%lent_bytes()
  call owner%begin_epoch(0_c_int)
  call owner%end_epoch()
  print '(i0)', owner%lent_bytes()
  call owner%close()
end program
"""


def test_a_site_keeps_a_few_shapes_of_lent_storage_that_no_call_has(
    reference_domain, tmp_path
):
    mib, small = 64 * 64 * 64 * 4, 8 * 8 * 8 * 4
    third = 16 * 16 * 16 * 4 + 4 * 4 * 4 * 4
    during, after, next_epoch = map(int, run(reference_domain, tmp_path, LENT))

    # Of the 64 shapes of the first site, the 8 lent last; both of the second,
    # which two calls had at once; and both of the third.
    assert during == 8 * mib + 2 * small + third

    # The end of an epoch takes nothing: the next one may ask for all of them.
    assert after == next_epoch == during

    # FORT_RESIDENT_WORK_SHAPES sets another count.
    two = run(reference_domain, tmp_path, LENT, FORT_RESIDENT_WORK_SHAPES="2")
    assert int(two[0]) == 2 * mib + 2 * small + third


# An array without an element whose address is that of a kept one, and storage
# lent without an element.
EMPTY = """\
program empty
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), target :: a(8)
  real(c_float), pointer :: e(:,:,:)
  real(c_float), pointer, contiguous :: values(:,:,:)
  integer(c_int64_t) :: handle
  a = 0
  call c_f_pointer(c_loc(a), e, [2048, 0, 1024])
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  handle = owner%bind_real32(a, lbound(a), .true.)
  print '(l1)', owner%bind_real32(e, lbound(e), .true., tolerant=.true.) == 0
  print '(i0)', size(owner%held(e))
  call owner%release(e)
  print '(l1)', owner%kept([handle])
  call owner%work(77_c_int64_t, [1, 1, 1], [2048, 0, 1024], values)
  print '(i0)', owner%lent_bytes()
  call owner%work_done(values)
  call owner%close()
end program
"""


def test_array_without_element_holds_nothing(reference_domain, tmp_path):
    # A tolerant binding keeps none of it, host statements that ask for it get
    # no handle, and its release retires nothing.
    # Storage without an element is no loan, and its return frees it.
    assert run(reference_domain, tmp_path, EMPTY) == ["T", "0", "T", "0"]


# Storage lent for 2**31 REAL32 elements, which a default INTEGER counts as
# -2**31: 8 GiB of address space that nothing touches.
# Without that much, the program says so and stops.
LOAN = """\
program loan
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), pointer, contiguous :: values(:,:,:)
  integer(c_int64_t), pointer :: reserved(:)
  integer :: status
  allocate(reserved(1073741824_c_int64_t), stat=status)
  if (status /= 0) then
    print '(a)', 'unreserved'
    stop
  endif
  deallocate(reserved)
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  call owner%work(77_c_int64_t, [1, 1, 1], [2048, 1024, 1024], values)
  print '(i0)', owner%lent_bytes()
  call owner%work_done(values)
  print '(l1)', associated(values)
  call owner%close()
end program
"""


def test_storage_lent_past_default_integer_count_is_returned(
    reference_domain, tmp_path
):
    printed = run(reference_domain, tmp_path, LOAN)
    if printed == ["unreserved"]:
        pytest.skip("8 GiB of address space cannot be reserved here")

    # The slot takes the storage back, and the domain closes with none lent.
    assert printed == [str(2**33), "F"]


# Storage lent for 2**63 REAL32 elements, whose bytes wrap to none in 64 bits.
OVERFLOW = """\
program overflow
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), pointer, contiguous :: values(:,:,:)
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  call owner%work(77_c_int64_t, [1, 1, 1], [2097152, 2097152, 2097152], values)
  print '(i0)', owner%lent_bytes()
  call owner%work_done(values)
  call owner%close()
end program
"""


def test_storage_past_byte_count_is_refused(reference_domain, tmp_path):
    # The domain stops with a message instead of lending less.
    result = run_to_end(reference_domain, tmp_path, OVERFLOW)
    assert result.returncode != 0
    assert result.stdout == ""
    assert "workspace size overflows" in result.stderr


# A field of four elements of derived type that the device is taken to have
# written, which host statements then ask for through 2**31 elements: the four
# and others after them.
# The host's values change behind the domain's back first: the copy's come back
# over them only where the field is asked for.
FIELD = """\
program field
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type :: point
    real(c_double) :: x
    integer(c_int) :: tag
  end type
  type(resident_domain) :: owner
  type(point), target :: few(4)
  type(point), pointer :: many(:)
  integer(c_int64_t) :: handle
  few%x = [1, 2, 3, 4]
  call c_f_pointer(c_loc(few), many, [2147483648_c_int64_t])
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  handle = owner%bind_field(c_loc(few(1)%x), int(storage_size(few)/8, c_size_t), &
    4_c_size_t, FORT_SCOPE_REAL64, .true.)
  few%x = 0
  call owner%observe_field(c_loc(many(1)%x), size(many, kind=c_size_t))
  print '(4f4.1)', few%x
  call owner%close()
end program
"""


def test_field_asked_for_through_elements_past_default_integer_count_comes_back(
    reference_domain, tmp_path
):
    printed = run(reference_domain, tmp_path, FIELD)
    assert printed == ["1.0", "2.0", "3.0", "4.0"]


# The registration that a preparation of HEAT writes for ``t`` in ``step``,
# where ``t`` has 2**32 REAL64 elements over one: of none, it would bind the
# stand-in.
# The element is on the heap, above the stand-in, so that neither stands in
# the memory of the other.
REGISTRATION = """\
program registration
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: resident
  real(c_double), save, target :: fort_none_t(1,1) = 0
  integer :: fort_low_t(2)
  integer(c_int64_t) :: fort_handle_t
  real(c_double), pointer :: one(:)
  real(c_double), pointer, contiguous :: t(:,:)
  allocate(one(1))
  call c_f_pointer(c_loc(one), t, [65536, 65536])
  call resident%begin_epoch(0_c_int, 1048576_c_size_t)
{registration}
  print '(l1)', fort_handle_t /= 0
  print '(i0)', size(resident%held(t))
  print '(i0)', size(resident%held(fort_none_t))
  call resident%close()
end program
"""


def test_stand_in_registration_binds_array_past_default_integer_count(
    reference_domain, tmp_path
):
    module = tmp_path / "heat.f90"
    module.write_text(HEAT)
    prepare(
        ResidentProject((module,), Selection(PROCEDURES)),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    text = (tmp_path / "prepared/sources/heat.f90").read_text()
    step = text[text.index("subroutine step") :].split("end subroutine", 1)[0]
    lines = step.splitlines()

    # From the test of whether t has an element to the end of the stand-in's
    # branch.
    first = lines.index("          fort_low_t = lbound(t)") - 1
    last = next(
        number
        for number in range(first, len(lines))
        if lines[number].strip() == "endif"
    )
    registration = "\n".join(lines[first : last + 1])

    program = REGISTRATION.format(registration=registration)
    assert run(reference_domain, tmp_path, program) == ["T", "1", "0"]
