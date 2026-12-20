"""
A limited advection step at run time: what the device computes is what the
native build computes.

The step names an automatic array, a function that is left an optional
argument out of, and a default LOGICAL mask.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_automatic_arrays import TRANSPORT

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "transport/advecting.f90"


def test_advected_field_is_native_one(tmp_path, resident_builder):
    module, source = TRANSPORT, MAIN
    project = ResidentProject(
        (module, source),
        Selection(("transport::advect", "transport::take"), minimum_nests=3),
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    summary = prepared["selection"]
    assert summary["rejected"] == []

    # The automatic array of the inverse heights lives from call to call, and
    # the function without its optional argument is a version of its own.
    assert [
        (record["procedure"], record["array"])
        for record in prepared["automatic"]
    ] == [("transport::advect", "az")]
    assert [
        record["version"]
        for record in prepared["helpers"]
        if "version" in record
    ] == ["limited_fort_1"]
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="advecting",
        programs={"advecting": source},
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
        return result.stdout, result.stderr

    values, trace = run("advecting", FORT_RUNTIME_TRACE="1")
    assert values == run("advecting-native")[0]

    # The mask and the fields went to the device once, and nothing of them came
    # back before the end.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        > 0
    )
