"""
Parts of an array bound as the arrays they are handed on as, at run time: the
values are the native program's.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.resident_parts_support import (
    MAIN,
    PROCEDURES,
    TRACERS_SOURCE,
)

pytestmark = pytest.mark.cuda


def test_tracers_kept_by_their_parts_are_native_ones(
    tmp_path, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (TRACERS_SOURCE,),
        {"tracing": MAIN},
        PROCEDURES,
    )
    assert not prepared["selection"]["rejected"]

    values, trace = run_program(
        binaries["tracing"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert len(values.splitlines()) == 5
    assert (
        values == run_program(binaries["tracing-native"], cwd=tmp_path).output
    )
    assert count_launches(trace) > 0

    # The internal routine binds the parts the step's routines keep, and so
    # does what the step records, which goes from tracer to tracer on the host:
    # only the mean, taken of the whole array once a step, has the domain keep
    # the tracers anew, and the next step their parts.
    anew = [
        line.split(" as it is bound at ")[1].split(";")[0]
        for line in trace
        if "is kept on the device anew" in line
    ]
    assert sorted(anew) == ["tracers::average::tracer", "tracers::tendency::t"]
