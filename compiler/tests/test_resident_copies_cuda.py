"""
Arrays that calls would hand through copies, at run time: the resident build
gives the native build's results.

Each step doubles an allocatable array through a routine that hands its
dummy on to a CONTIGUOUS one (gfortran 11 copies it there even though it is
contiguous: the call finds it contiguous and hands it over through a
CONTIGUOUS pointer), doubles the columns of a section with a stride the same
way (a copy is made with any compiler: the call manages a temporary of its
own instead), and adds a section with a stride that an entry only reads (the
copy stands where the last one stood, and the domain must not take it for
that one).
"""

import os
import shutil
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.cuda

WORK = RESIDENT / "copies/work.f90"

MAIN = RESIDENT / "copies/main.f90"


@pytest.mark.parametrize(
    "compiler_name", [None, "gfortran-11"], ids=["default", "gfortran-11"]
)
def test_arrays_handed_through_copies_get_native_results(
    tmp_path, compiler_name, resident_builder
):
    if compiler_name is not None:
        fortran = shutil.which(compiler_name)
        if fortran is None:
            pytest.skip(f"{compiler_name} unavailable")
        resident_builder = resident_builder.replace_fortran(fortran)

    module, source = WORK, MAIN
    project = ResidentProject(
        (module, source), Selection(("work::*",), minimum_nests=2)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    assert [
        (row["procedure"], row["text"], row.get("tested"))
        for row in prepared["copies"]
    ] == [
        ("work::middle", "CALL scale(y)", "is_contiguous(y)"),
        ("work::step", "CALL spread(a(- 1 : 10 : 2, :), c)", None),
        ("work::strided", "CALL scale(y)", "is_contiguous(y)"),
    ]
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
    results = [
        subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env={**environment, **variables},
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        for name, variables in (
            ("main", {"FORT_RUNTIME_TRACE": "1"}),
            ("main-native", {}),
        )
    ]
    assert [result.returncode for result in results] == [0, 0], results[
        0
    ].stderr[-4000:]
    assert results[0].stdout == results[1].stdout

    def count_events(name):
        return sum(
            line.startswith(f"FORT_SCOPED {name} ")
            for line in results[0].stderr.splitlines()
        )

    # The entries ran.
    # Of the four steps' temporaries, the domain forgets those of the strided
    # columns and of the section, which entries bound; middle's call takes its
    # pointer, which needs none.
    assert count_events("launch") + count_events("graph_kernel") > 0
    assert count_events("retire") == 2 * 4
