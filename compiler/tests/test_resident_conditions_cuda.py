"""
An entry runs on the device where what it was compiled for holds when it is
called, and the host runs the rest.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.cuda

MODULE = RESIDENT / "conditions/levels.f90"

MAIN = RESIDENT / "conditions/march.f90"


def test_entry_runs_for_values_it_was_compiled_for_and_host_for_others(
    tmp_path,
    resident_builder,
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (MODULE,),
        {"march": MAIN},
        ("levels::*",),
        minimum_nests=2,
    )

    output, trace = run_program(
        binaries["march"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert output == run_program(binaries["march-native"], cwd=tmp_path).output
    launches = count_launches(trace)

    # Seven calls with two different levels run on the device; the one with
    # equal levels runs on the host.
    # So does the doubling of a strided section, which the entry could only take
    # for adjacent elements, and every value comes back for it; of an empty
    # section there is nothing to do.
    # The array is doubled on the device as a whole, then a part of it, then as
    # a whole again.
    assert launches == 7 + 3

    # The whole array was bound while the domain kept the part: the part came
    # back, which is said once.
    assert (
        "\n".join(trace).count(
            "Resident array is kept on the device anew as it is bound at levels::double::v"
        )
        == 1
    )
    assert "cannot be kept" not in "\n".join(trace)
