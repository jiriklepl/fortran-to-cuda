"""
A host statement that changes data that entries keep on the device, between
two calls of an entry: the values are the native program's.
"""

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_components import ASSOCIATING
from compiler.tests.test_resident_host_writes import (
    BUOYANT,
    BUOYANT_ENTRIES,
    CALLBACK,
    CALLBACK_DECLARATIONS,
    CHANGES,
    ENTRIES,
    GASES,
    HANDED,
    HANDED_ENTRIES,
    HANDING,
    POINTED,
    SHIFTING,
    SHIFTING_ENTRIES,
    WALLS_SOURCE,
    prepare_callback,
    write_host_writes,
    write_single,
)
from compiler.tests.test_resident_index_reads_cuda import (
    build_and_run,
    list_launches,
    run_program,
)

pytestmark = pytest.mark.cuda


# The host statements that change what ``read_f`` reads, and those that change
# the index array of ``add_a``.
FIELD_CHANGES, INDEX_CHANGES = (
    {name: host for name, host in CHANGES.items() if host.entry == entry}
    for entry in ("read_f", "add_a")
)


@pytest.mark.parametrize(
    "host", FIELD_CHANGES.values(), ids=list(FIELD_CHANGES)
)
def test_change_of_field_reaches_entry(tmp_path, host, resident_builder):
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        host.module,
        write_host_writes(host),
        *ENTRIES,
    )
    assert "w(4), w(5):      9.0     8.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "host", INDEX_CHANGES.values(), ids=list(INDEX_CHANGES)
)
def test_change_of_index_array_reaches_check(tmp_path, host, resident_builder):
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        host.module,
        write_host_writes(host),
        *ENTRIES,
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output

    # The second check finds that points 4 and 5 add to one cell: that call
    # runs on the host.
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


def test_call_setting_index_array_keeps_its_access(tmp_path, resident_builder):
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        WALLS_SOURCE,
        write_host_writes(write_single("call set_xis()", "add_a")),
        *ENTRIES,
    )
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


def test_write_through_pointer_reaches_entry(tmp_path, resident_builder):
    device, native = build_and_run(
        tmp_path, resident_builder, POINTED, SHIFTING, *SHIFTING_ENTRIES
    )
    assert native.output == "sum: 2000013000000\n"
    assert device.output == native.output


def test_field_written_through_dummy_reaches_host_loop(
    tmp_path, resident_builder
):
    device, native = build_and_run(
        tmp_path, resident_builder, HANDED, HANDING, *HANDED_ENTRIES
    )
    assert native.output == "sum: 2000041000136\n"
    assert device.output == native.output


def test_field_read_by_host_loop_comes_from_entry(tmp_path, resident_builder):
    device, native = build_and_run(
        tmp_path, resident_builder, GASES, BUOYANT, *BUOYANT_ENTRIES
    )
    assert native.output.split() == ["9.00"] * 4
    assert device.output == native.output


# Allocatable arrays, which an associate name of each stands for.
ALLOCATED_ASSOCIATING = RESIDENT / "host_writes/allocated_associating.f90"


def test_associate_names_of_allocatable_arrays_keep_native_values(
    tmp_path, resident_builder
):
    module = ASSOCIATING.replace(
        "real :: a(10), b(10)", "real, allocatable :: a(:), b(:)"
    )
    device, native = build_and_run(
        tmp_path, resident_builder, module, ALLOCATED_ASSOCIATING, "m::s"
    )
    assert device.output == native.output


# A function of another module than the nest that calls it reads the element
# field ``points%dist``, which the entry ``scale`` writes: an element version
# of it is called with the element's index in place of ``points(i)``.
# The STOP keeps the nest of ``sample`` on the host.
VERSIONED = RESIDENT / "host_writes/versioned"


def test_field_read_through_element_version_of_other_module_is_current(
    tmp_path,
    resident_builder,
):
    main = VERSIONED / "main.f90"
    sources = (
        VERSIONED / "data.f90",
        VERSIONED / "shapes.f90",
        VERSIONED / "user.f90",
        main,
    )
    prepared = prepare(
        ResidentProject(sources, Selection(("user::scale", "user::sample"))),
        tmp_path / "prepared",
        fortran=resident_builder.get_fortran(),
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": main},
    )

    # Before the nest of ``sample`` the host reads the field the entry wrote.
    device = run_program(binaries["main"], FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["main-native"])
    assert float(native.output) == pytest.approx(8.84e4, rel=1e-3)
    assert device.output == native.output


@pytest.fixture(
    scope="module",
    params=CALLBACK_DECLARATIONS.values(),
    ids=list(CALLBACK_DECLARATIONS),
)
def build_callback_binaries(request, tmp_path_factory, resident_builder):
    tmp_path = tmp_path_factory.mktemp("callback")
    prepared = prepare_callback(
        tmp_path, request.param, resident_builder.get_fortran()
    )
    return resident_builder(
        prepared,
        tmp_path / "built",
        name="callback",
        programs={"callback": CALLBACK},
    )


@pytest.mark.parametrize("queue", ["1", "0"], ids=["queued", "run at once"])
def test_write_through_dummy_argument_reaches_index_check(
    build_callback_binaries, queue
):
    native = run_program(build_callback_binaries["callback-native"])
    device = run_program(
        build_callback_binaries["callback"],
        FORT_RUNTIME_TRACE="1",
        FORT_SCOPE_GRAPH_QUEUE=queue,
    )
    assert native.output == "va(8), va(10):      3.0     1.0\n"
    assert device.output == native.output, "\n".join(device.trace[-40:])

    # The first step launches.
    # After touch, the second check finds that points 4 and 5 both add to
    # cell 8 and the loop runs on the host.
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])
