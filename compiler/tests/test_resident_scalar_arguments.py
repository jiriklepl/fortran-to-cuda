"""Host access for calls taking array values as scalars."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

WORK = RESIDENT / "scalar_arguments/work.f90"
MAIN = RESIDENT / "scalar_arguments/main.f90"
ROUTINES = ("work::fill", "work::double_values")


@pytest.mark.parametrize(
    "expression",
    ["sum(twice(w))", "twice(w(3))", "sum(twice(w(1:3)))", "sum(twice(w + 1))"],
)
def test_caller_reads_array_for_elemental_function(tmp_path, expression):
    source = MAIN.read_text().replace("sum(twice(w))", expression)
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": WORK, "main.f90": source}, ROUTINES
    )
    main = texts["main.f90"]
    assert (
        main.index("call fill(w)")
        < main.index("resident%observe(")
        < main.index(f"total = {expression}")
    )
    assert all(item["text"] != "CALL fill(w)" for item in prepared["audit"])


def test_array_overload_keeps_scalar_callers_access(tmp_path):
    work = WORK.read_text().replace(
        "contains",
        dedent("""\
            interface generic_twice
              module procedure twice, other
            end interface
            contains
            integer function other(x)
              integer, intent(in) :: x(:)
              other = size(x)
            end function"""),
    )
    main = MAIN.read_text().replace("sum(twice(w))", "sum(generic_twice(w))")
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": work, "main.f90": main}, ROUTINES
    )
    assert any(
        item["text"] == "total = SUM(generic_twice(w))"
        and item["arrays"] == ["w"]
        for item in prepared["audit"]
    )


def test_defined_operation_reads_scalar_pointer_target(tmp_path):
    source = MAIN.read_text().replace("look_at(sc)", ".twice. sc")
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": WORK, "main.f90": source}, ROUTINES
    )
    assert any(
        item["text"] == "total = .TWICE. sc" and item["access"] == "publish"
        for item in prepared["audit"]
    )


@pytest.mark.cuda
def test_scalar_calls_see_device_writes_and_update_array(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path, resident_builder, (WORK,), {"main": MAIN}, ROUTINES
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=11)
    assert output.split() == [
        "4416",
        "132",
        "18",
        "5",
        "4416",
        "12",
        "4416",
        "18",
    ]
