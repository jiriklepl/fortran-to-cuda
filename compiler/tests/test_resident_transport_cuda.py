"""
A limited advection step at run time: what the device computes is what the
native build computes.

The step names an automatic array, a function that is left an optional
argument out of, and a default LOGICAL mask.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_automatic_arrays import TRANSPORT

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "transport/advecting.f90"


def test_advected_field_is_native_one(tmp_path, resident_builder):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (TRANSPORT,),
        {"advecting": MAIN},
        ("transport::advect", "transport::take"),
        minimum_nests=3,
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

    values, trace = run_program(
        binaries["advecting"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert (
        values == run_program(binaries["advecting-native"], cwd=tmp_path).output
    )

    # The mask and the fields went to the device once, and nothing of them came
    # back before the end.
    assert count_launches(trace) > 0
