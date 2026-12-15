"""
The resident domain over the reference backend of the runtime, which keeps the
device copies in host memory: lifetimes that need no GPU.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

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


def run(reference_domain, directory: Path, program: str) -> list[str]:
    """Compile a program with the domain, run it, and return what it prints."""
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
    result = subprocess.run(
        [str(executable)], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


# An array of 2**32 REAL32 elements, whose count in default integers is 0.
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
  call c_f_pointer(c_loc(one), b, [2048, 2048, 1024])
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  handle = owner%bind_real32(b, lbound(b), .true.)
  print '(l1)', handle /= 0
  print '(i0)', size(owner%held(b))
  call owner%release(b)
  print '(l1)', owner%kept([handle])
  call owner%close()
end program
"""


def test_an_array_of_more_elements_than_a_default_integer_counts_is_kept_and_released(
    reference_domain, tmp_path
):
    # Bound, asked for by host statements, and retired by its release.
    assert run(reference_domain, tmp_path, LARGE) == ["T", "1", "F"]
