"""
A kind that an intrinsic module gives a nest (``real32`` of ``iso_fortran_env``)
reaches its entry as a value.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

FILLS = RESIDENT / "intrinsic_kinds/fills.f90"

MAIN = RESIDENT / "intrinsic_kinds/main.f90"


def test_nest_that_converts_to_kind_of_intrinsic_module_is_entry(
    tmp_path,
):
    result, _ = prepare_sources(tmp_path, (FILLS,), ("fills::fill",))
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


@pytest.mark.cuda
def test_conversion_to_kind_of_intrinsic_module_runs_on_device(
    tmp_path,
    resident_builder,
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FILLS,),
        {"main": MAIN},
        ("fills::fill",),
        minimum_nests=1,
    )

    output, trace = run_program(
        binaries["main"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert output == run_program(binaries["main-native"], cwd=tmp_path).output
    assert count_launches(trace) == 1
