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

import shutil

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_events,
    count_launches,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_copies import write_ambiguous_binding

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

    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (WORK,),
        {"main": MAIN},
        ("work::*",),
        minimum_nests=2,
    )
    assert [
        (row["procedure"], row["text"], row.get("tested"))
        for row in prepared["copies"]
    ] == [
        ("work::middle", "CALL scale(y)", "is_contiguous(y)"),
        ("work::step", "CALL spread(a(- 1 : 10 : 2, :), c)", None),
        ("work::strided", "CALL scale(y)", "is_contiguous(y)"),
    ]
    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output

    # The entries ran.
    # Of the four steps' temporaries, the domain forgets those of the strided
    # columns and of the section, which entries bound; middle's call takes its
    # pointer, which needs none.
    assert count_launches(device.trace) > 0
    assert count_events(device.trace, "retire") == 2 * 4


@pytest.mark.parametrize("blocks", [False, True], ids=["bindings", "blocks"])
def test_host_replay_preserves_strided_write(
    tmp_path, resident_builder, blocks
):
    main = RESIDENT / "copies/strided.f90"
    if blocks:
        source = RESIDENT / "copies/block_calls.f90"
        selected = ("readers::scale", "work::middle")
    else:
        source = write_ambiguous_binding("in", "shared(i,j) = 2 * x(i,j)")
        selected = ("work::scale", "work::middle")

    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": source},
        {"strided": main},
        selected,
    )
    replay, native = run_twins(binaries, "strided", tmp_path)
    assert int(native.output) == 3
    assert replay.output == native.output
