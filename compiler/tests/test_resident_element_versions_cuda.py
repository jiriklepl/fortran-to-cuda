"""
A nest that hands elements of an array of derived type to a routine, at run
time: the values are the native program's.
"""

import os
import subprocess
from textwrap import dedent

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    count_build_jobs,
    require_cuda_toolchain,
)
from compiler.tests.test_resident_element_versions import SHAPES, USER

pytestmark = pytest.mark.cuda

# Points that read a field in an order of their own, and the samples they take.
MAIN = dedent("""\
    program sampling
    use shapes, only: point, points
    use user, only: sample, u, w
    implicit none
    integer :: i
    allocate(points(7), u(3, 4, 2), w(7))
    do i = 1, 7
      points(i) = point(1 + mod(2 * i, 3), 1 + mod(i, 4), 1 + mod(i, 2), 0.25d0 * i)
    end do
    u = reshape([(1d0 * i, i = 1, 24)], [3, 4, 2])
    w = 0
    !$fort enter
    call sample()
    !$fort leave
    print '(7f10.4)', w
    !$fort close
    end program
    """)


def test_samples_that_a_routine_takes_of_each_element_are_the_native_ones(
    tmp_path,
    build_cache,
):
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    sources = []
    for name, text in (
        ("shapes.f90", SHAPES),
        ("user.f90", USER),
        ("sampling.f90", MAIN),
    ):
        sources.append(tmp_path / name)
        sources[-1].write_text(text)
    prepared = prepare(
        ResidentProject(tuple(sources), Selection(("user::sample",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="sampling",
        programs={"sampling": sources[-1]},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=count_build_jobs(),
        cache=build_cache,
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr.splitlines()

    values, trace = run("sampling", FORT_RUNTIME_TRACE="1")
    assert values == run("sampling-native")[0]
    assert len(values.split()) == 7

    # The nest runs on the device.
    assert any(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace
    )
