"""Callbacks must see device writes in immediate and queued execution."""

import pytest

from compiler.tests.resident_application_support import (
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.test_resident_callbacks import (
    CALLBACKS,
    OUTSIDE,
    write_pointer_expression,
    write_work,
)

pytestmark = pytest.mark.cuda


def check_runs(
    tmp_path,
    builder,
    source,
    library,
    expected,
    launches,
    routines=("work::step",),
):
    main = CALLBACKS / "main.f90"
    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source, main.name: main},
        routines,
        outside_code=OUTSIDE,
        fortran=builder.get_fortran(),
    )
    # Compile the implementation of Outside code only after preparation.
    report["sources"].append(
        {"original": str(library), "resident": str(library), "changed": False}
    )
    binaries = builder(
        report, tmp_path / "build", programs={"main": main}, name="callbacks"
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=launches)
    assert output == expected


@pytest.mark.parametrize("form", ["component", "funloc"])
@pytest.mark.parametrize(
    ("repeat", "update", "expected"),
    [
        (False, "a(1) + 1", "3\n"),
        (True, "a(1) + 1", "4\n"),
        (False, "10*a(1) + 1", "111\n"),
    ],
)
def test_callbacks_observe_device_updates(
    tmp_path, resident_builder, form, repeat, update, expected
):
    source = CALLBACKS / f"{form}.f90"
    if repeat or update != "a(1) + 1":
        source = write_work(form, repeat=repeat).replace(
            "a(1) = a(1) + 1", f"a(1) = {update}"
        )
    library = CALLBACKS / ("library.c" if form == "funloc" else "library.f90")
    check_runs(
        tmp_path,
        resident_builder,
        source,
        library,
        expected,
        2 if repeat else 1,
    )


@pytest.mark.parametrize("source", ["reentry.f90", "replaced.f90"])
def test_callback_reenters_before_host_read(tmp_path, resident_builder, source):
    check_runs(
        tmp_path,
        resident_builder,
        CALLBACKS / source,
        CALLBACKS / "library.f90",
        "2\n3\n3\n3\n",
        2,
        ("work::step", "work::advance"),
    )


def test_imported_pointer_expression_preserves_updates(
    tmp_path, resident_builder
):
    check_runs(
        tmp_path,
        resident_builder,
        write_pointer_expression("import :: fp"),
        CALLBACKS / "library.c",
        "4\n",
        1,
    )
