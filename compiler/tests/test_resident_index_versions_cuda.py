"""
The answer of an Index check that a call keeps, at run time: it holds until
the runtime accepts a write to an array that the check reads, by another
entry, by host code or through the runtime's device access.
"""

from textwrap import dedent

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    count_build_jobs,
    require_cuda_toolchain,
)
from compiler.tests.test_resident_index_reads_cuda import (
    Run,
    build_and_run,
    list_launches,
    run_program,
)

pytestmark = pytest.mark.cuda

# Each call of ``step`` adds 1 to the elements that ``idx`` names, and
# ``change`` names the first element four times.
STEPPING = dedent("""\
    module m
    implicit none
    contains
    subroutine step(a, idx)
      real(8), intent(inout) :: a(:)
      integer, intent(inout) :: idx(:)
      integer :: i
      do i = 1, 4
        a(idx(i)) = a(idx(i)) + 1
      end do
    end subroutine
    subroutine change(idx)
      integer, intent(inout) :: idx(:)
      integer :: i
      do i = 1, size(idx)
        idx(i) = 1
      end do
    end subroutine
    end module
    """)

# Two calls of ``step`` with what lies between them in one epoch.
CALLING = """program {name}
use iso_c_binding
use m
implicit none
real(8), allocatable :: a(:)
integer(c_int), allocatable, target :: idx(:)
allocate(a(4), idx(4))
a = 0
idx = [1, 2, 3, 4]
!$fort enter
call step(a, idx)
{between}
call step(a, idx)
!$fort leave
print '(4f8.1)', a
print '(4i4)', idx
!$fort close
end program
"""

# What changes ``idx`` between the calls.
BETWEEN = {
    "by_entry": "call change(idx)",
    "by_host": "idx = 1",
}


def build_calling(tmp_path, build_cache, programs, *, native=True):
    """
    Build the programs of ``CALLING`` named in ``programs``, each with what
    stands between its calls, with ``m::step`` and ``m::change`` selected.

    Returns the paths of the executables by name.
    """
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module = tmp_path / "module.f90"
    module.write_text(STEPPING)
    sources = {}
    for name, between in programs.items():
        source = tmp_path / f"{name}.f90"
        source.write_text(CALLING.format(name=name, between=between))
        sources[name] = source
    prepared = prepare(
        ResidentProject((module, *sources.values()), Selection(("m::*",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    return build(
        prepared,
        tmp_path / "built",
        name="calling",
        programs=sources,
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=count_build_jobs(),
        cache=build_cache,
        native=native,
    )


def list_operations(run: Run) -> list[str]:
    """List the runtime's operations in a run's trace, in their order."""
    return [
        line.split()[1] for line in run.trace if line.startswith("FORT_SCOPED ")
    ]


def split_at_launches(operations: list[str]) -> list[list[str]]:
    """
    Split the operations at each launch that the queue takes: the operations
    before the first, between the first and the second, and so on.
    """
    parts: list[list[str]] = [[]]
    for operation in operations:
        if operation == "queue_enqueue":
            parts.append([])
        else:
            parts[-1].append(operation)
    return parts


@pytest.fixture(scope="module")
def calling(tmp_path_factory, build_cache):
    tmp_path = tmp_path_factory.mktemp("calling")
    return build_calling(tmp_path, build_cache, {**BETWEEN, "nothing": ""})


# The native values: the second call adds 4 to the first element.
NATIVE = "     5.0     1.0     1.0     1.0\n   1   1   1   1\n"


@pytest.mark.parametrize("queue", ["1", "0"], ids=["queued", "run at once"])
@pytest.mark.parametrize("between", list(BETWEEN))
def test_write_to_index_array_between_calls_is_noticed(calling, between, queue):
    native = run_program(calling[f"{between}-native"])
    device = run_program(
        calling[between], FORT_RUNTIME_TRACE="1", FORT_SCOPE_GRAPH_QUEUE=queue
    )
    assert native.output == NATIVE
    assert device.output == native.output, "\n".join(device.trace[-40:])

    # After the first call and what changes idx, the second call observes idx
    # before it checks again, finds the first element named four times, and
    # runs on the host.
    parts = split_at_launches(list_operations(device))
    launches = 2 if between == "by_entry" else 1
    assert len(parts) == launches + 1, "\n".join(device.trace)
    assert "observe" in parts[-1], "\n".join(device.trace)


def test_calls_without_write_between_observe_and_check_once(calling):
    device = run_program(calling["nothing"], FORT_RUNTIME_TRACE="1")
    assert device.output == run_program(calling["nothing-native"]).output

    # The first call observes idx for its check.
    # The second keeps the answer, observes nothing, and runs on the device
    # too.
    first, between, _ = split_at_launches(list_operations(device))
    assert "observe" in first, "\n".join(device.trace)
    assert "observe" not in between, "\n".join(device.trace)


# The program writes ``idx`` between the calls through the runtime's device
# access, by a copy into the device copy that it gets.
# The copy goes on the context stream, as the device access requires: on
# another stream, the runtime could read ``idx`` back before the copy lands.
# A copy is not a launch, so the program does not note one.
# The block keeps the modules of the runtime out of the program's scope, whose
# calls the preparation would take for host code that may change any array: it
# would publish them all.
THROUGH_DEVICE = dedent("""\
    block
      use fort_scoped_memory
      use fort_resident_application, only: resident, resident_require
      interface
        integer(c_int) function copy(destination, source, bytes, kind, stream) &
            bind(C, name='cudaMemcpyAsync')
          import :: c_int, c_ptr, c_size_t
          type(c_ptr), value :: destination, source, stream
          integer(c_size_t), value :: bytes
          integer(c_int), value :: kind
        end function
      end interface
      integer(c_int), target :: ones(4)
      integer(c_int64_t), allocatable :: handles(:)
      type(fort_scope_access) :: access
      type(c_ptr) :: device, stream
      integer(c_int) :: previous
      ones = 1
      handles = resident%held(idx)
      access%flags = ior(FORT_SCOPE_WRITE_ALL, FORT_SCOPE_OVERWRITE_ALL)
      call resident_require(fort_scope_wait(resident%context))
      call resident_require(fort_scope_gpu_enter(resident%context, previous, stream))
      call resident_require(fort_scope_device_begin(resident%context, &
        handles(1), access, device))
      if (copy(device, c_loc(ones), 16_c_size_t, 1_c_int, stream) /= 0) error stop 'copy'
      call resident_require(fort_scope_device_end(resident%context, handles(1)))
      call resident_require(fort_scope_gpu_leave(resident%context, previous))
    end block""")


def test_write_through_device_access_between_calls_is_noticed(
    tmp_path, build_cache
):
    built = build_calling(
        tmp_path, build_cache, {"accessing": THROUGH_DEVICE}, native=False
    )
    device = run_program(built["accessing"], FORT_RUNTIME_TRACE="1")

    # As if host code had named the first element four times: the second call
    # checks again and runs on the host.
    assert device.output == NATIVE, "\n".join(device.trace[-40:])
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace)


# Module arrays: each call of ``step`` sets the elements that ``idx`` names
# from those that ``jdx`` names, and ``change`` points every read at the
# first element, which the first iteration writes.
READING = dedent("""\
    module m
    implicit none
    real(8), allocatable :: a(:)
    integer, allocatable :: idx(:), jdx(:)
    contains
    subroutine step()
      integer :: i
      do i = 1, 4
        a(idx(i)) = a(jdx(i)) + 1
      end do
    end subroutine
    subroutine change()
      integer :: i
      do i = 1, size(jdx)
        jdx(i) = 1
      end do
    end subroutine
    end module
    """)

READ_CALLING = """program reading
use m
implicit none
allocate(a(4), idx(4), jdx(4))
a = 0
idx = [1, 2, 3, 4]
jdx = [1, 2, 3, 4]
!$fort enter
call step()
{between}
call step()
!$fort leave
print '(4f8.1)', a
!$fort close
end program
"""


# What changes ``jdx`` between the calls.
READ_BETWEEN = {
    "by_entry": "call change()",
    "by_host": "jdx = 1",
}


@pytest.mark.parametrize("between", list(READ_BETWEEN))
def test_write_to_read_index_array_between_calls_is_noticed(
    tmp_path, between, build_cache
):
    device, native = build_and_run(
        tmp_path,
        build_cache,
        READING,
        READ_CALLING.format(between=READ_BETWEEN[between]),
        "m::step",
        "m::change",
    )
    assert device.output == native.output, "\n".join(device.trace[-40:])

    # The first call runs on the device; the second checks again, and its
    # reads race the write of the first iteration: it runs on the host.
    step_launches = len(list_launches(device.trace)) - (
        1 if between == "by_entry" else 0
    )
    assert step_launches == 1, "\n".join(device.trace[-40:])
