"""Host access for declaration reads at Routine entry."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

WORK = RESIDENT / "specifications/work.f90"
MAIN = RESIDENT / "specifications/main.f90"
ROUTINES = (
    "work::fill",
    "work::by_dummy",
    "work::by_component",
    "work::with_entry",
)


def test_bounds_read_module_array_before_call(tmp_path):
    prepared, texts = prepare_sources(tmp_path, (WORK, MAIN), ROUTINES)
    assert all(
        item["text"] != "CALL extent(total)" for item in prepared["audit"]
    )
    main = texts["main.f90"]
    assert (
        main.index("call extent(total)")
        < main.index("resident%observe(")
        < main.index("call measure(total)")
    )


@pytest.mark.cuda
def test_declaration_reads_see_device_writes(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path, resident_builder, (WORK,), {"main": MAIN}, ROUTINES
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=8)
    assert output.split() == ["64", "3", "3", "3", "3", "3", "192", "3"]


def test_nested_launch_ends_stay_before_declaration_read(tmp_path):
    work = WORK.read_text().replace(
        "end module",
        dedent("""\
            integer function launch()
              call fill(w)
              launch = n
            end function
            end module"""),
    )
    main = MAIN.read_text().replace("make(n)", "make(launch())")
    prepared, _ = prepare_sources(
        tmp_path,
        {"work.f90": work, "main.f90": main},
        (*ROUTINES, "work::launch"),
    )
    assert any(
        item["access"] == "leave" and "launch(" in item["text"]
        for item in prepared["audit"]
    )


def test_host_wrapper_forwards_declaration_read(tmp_path):
    work = WORK.read_text().replace(
        "end module",
        dedent("""\
            subroutine wrapper(total)
              integer, intent(out) :: total
              call measure(total)
            end subroutine
            end module"""),
    )
    main = MAIN.read_text().replace(
        "call measure(total)", "call wrapper(total)"
    )
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": work, "main.f90": main}, ROUTINES
    )
    assert any(
        item["text"] == "CALL wrapper(total)" and item["access"] == "arrays"
        for item in prepared["audit"]
    )


def test_component_bound_through_array_element(tmp_path):
    main = MAIN.read_text().replace(
        "by_function(total)", "by_component(g(2), total)"
    )
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": WORK, "main.f90": main}, ROUTINES
    )
    assert any(
        item["text"] == "CALL by_component(g(2), total)"
        and item["access"] == "publish"
        for item in prepared["audit"]
    )
