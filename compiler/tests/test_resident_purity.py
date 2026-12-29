"""Callers handle Host access for selected PURE Routines."""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

MODULE = RESIDENT / "purity/m.f90"
MAIN = RESIDENT / "purity/main.f90"
CONTROL = ("m::fill", "m::step")
SELECTIONS = [CONTROL, (*CONTROL, "m::peek"), ("m::*",)]


@pytest.mark.parametrize("selection", SELECTIONS)
def test_caller_protects_array_before_pure_function(tmp_path, selection):
    prepared, text = prepare_sources(
        tmp_path, (MODULE, MAIN), selection
    ).select_source("m.f90")
    assert prepared["selection"]["entries"] == 1
    step = read_routine_text(text, "step")
    assert (
        step.index("call fill(w, 9)")
        < step.index("resident%held(w)")
        < step.index("total = peek(w)")
    )
    assert read_routine_text(text, "peek") == read_routine_text(
        MODULE.read_text(), "peek"
    )


@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.cuda
def test_pure_function_reads_device_value(
    tmp_path, resident_builder, selection
):
    _, binaries = build_programs(
        tmp_path, resident_builder, (MODULE,), {"main": MAIN}, selection
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=1)
    assert output.split() == ["4"]


CHAIN = RESIDENT / "purity/chain.f90"
CHAIN_MAIN = MAIN.read_text().replace("use m", "use chain")
CHAIN_SELECTION = ("m::fill", "chain::*")


def test_pure_nest_stays_on_host_with_access_at_impure_caller(tmp_path):
    prepared, text = prepare_sources(
        tmp_path, (MODULE, CHAIN), CHAIN_SELECTION
    ).select_source("chain.f90")
    assert prepared["selection"]["entries"] == 1
    (rejection,) = prepared["selection"]["rejected"]
    assert rejection["routine"] == "chain::copy_values"
    assert "PURE" in rejection["reason"]
    assert "assumed-rank" not in rejection["reason"]
    for routine in ("twice", "get_value", "copy_values"):
        assert read_routine_text(text, routine) == read_routine_text(
            CHAIN.read_text(), routine
        )
    step = read_routine_text(text, "step")
    before, after = step.split("total = twice(")
    assert "resident%" not in before
    assert "resident%held(w)" in after.split("total = total + get_value(")[0]


@pytest.mark.cuda
def test_elemental_chain_reads_device_value(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (MODULE, CHAIN),
        {"main": CHAIN_MAIN},
        CHAIN_SELECTION,
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=1)
    assert output.split() == ["8"]


@pytest.mark.parametrize(
    "selection", [("m::fill", "chain::step"), CHAIN_SELECTION]
)
def test_impure_elemental_can_handle_own_host_access(tmp_path, selection):
    prepared, text = prepare_sources(
        tmp_path, (MODULE, CHAIN), selection
    ).select_source("chain.f90")
    assert prepared["selection"]["entries"] == 1
    assert "resident%held(w)" in read_routine_text(text, "read_value")
    assert read_routine_text(text, "step").count("resident%held(w)") == 1
