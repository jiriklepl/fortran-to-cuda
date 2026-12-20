"""
Lent storage at run time: the same results as the native build, and no device
allocation per call.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_temporaries import SOURCE

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "temporaries/smoother.f90"


def test_temporary_keeps_its_device_storage_from_call_to_call(
    tmp_path, resident_builder
):
    module, source = SOURCE, MAIN
    project = ResidentProject(
        (module, source), Selection(("smooth::twice",), minimum_nests=2)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    assert prepared["temporaries"] == [
        {"procedure": "smooth::twice", "name": "old"}
    ]
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="smoother",
        programs={"smoother": source},
    )

    def run(name, calls, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name]), str(calls)],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    def count_events(trace, name):
        return sum(
            line.startswith(f"FORT_SCOPED {name} ")
            for line in trace.splitlines()
        )

    few, short = run("smoother", 3, FORT_RUNTIME_TRACE="1")
    many, long = run("smoother", 12, FORT_RUNTIME_TRACE="1")
    assert few == run("smoother-native", 3)[0]
    assert many == run("smoother-native", 12)[0]

    # The device storage is made once, and no call waits for the queue to give
    # it back.
    assert count_events(short, "allocate") == count_events(long, "allocate") > 0
    assert count_events(long, "retire") == 0
    assert (
        count_events(long, "launch") + count_events(long, "graph_kernel")
        == 2 * 12
    )


def test_host_code_may_write_lent_temporary_before_any_entry_does(
    tmp_path, resident_builder
):
    # Host code that may read and change the array anywhere reads nothing of
    # storage no value of which was defined yet: it runs, and the results are
    # the native build's.
    module, source = tmp_path / "smooth.f90", MAIN
    module.write_text(
        SOURCE.read_text().replace(
            "allocate(old(0:n+1, n, n))\n",
            "allocate(old(0:n+1, n, n))\nold(0,1,1) = 0\n",
        )
    )
    project = ResidentProject(
        (module, source), Selection(("smooth::twice",), minimum_nests=2)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    assert prepared["temporaries"] == [
        {"procedure": "smooth::twice", "name": "old"}
    ]
    assert [
        (finding["text"], finding["access"]) for finding in prepared["audit"]
    ] == [("old(0, 1, 1) = 0", "arrays")]
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="smoother",
        programs={"smoother": source},
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    results = [
        subprocess.run(
            [str(binaries[name]), "3"],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        for name in ("smoother", "smoother-native")
    ]
    assert [result.returncode for result in results] == [0, 0], results[
        0
    ].stderr[-4000:]
    assert results[0].stdout == results[1].stdout
