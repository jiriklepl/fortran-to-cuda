"""
The box application runs resident on the device and writes what its native build
writes.
"""

import re

import pytest

from compiler.tests.resident_application_support import (
    BOX_MAIN,
    BOX_MODULES,
    BOX_OPTIONS,
    BOX_SELECTION,
    build_programs,
    count_events,
    count_launches,
    run_field,
)

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def binaries(tmp_path_factory, resident_builder):
    root = tmp_path_factory.mktemp("box")
    _, built = build_programs(
        root,
        resident_builder,
        BOX_MODULES,
        {"box": BOX_MAIN},
        BOX_SELECTION,
        project_options=BOX_OPTIONS,
    )
    return built


def test_resident_run_matches_native_run_byte_for_byte(binaries, tmp_path):
    arguments = (48, 40, 32, 30, 10)
    native_output, _, native_field = run_field(
        binaries["box-native"], tmp_path / "native", *arguments
    )
    output, trace, field = run_field(
        binaries["box"],
        tmp_path / "resident",
        *arguments,
        FORT_RUNTIME_TRACE="1",
    )
    assert field == native_field

    # The file holds the field with its halos and what each of the five sources
    # saw.
    assert len(field) == (52 * 44 * 36 + 5) * 8

    # The host diagnostic saw the device's values at each report, digit for
    # digit.
    assert output == native_output
    assert output.count("energy") == 3
    assert output.count("peak") == 3

    # Each of the thirty steps queues seven device tasks: the three ordered halo
    # copies, the update, the store, the injection at the sources and their
    # sensing.
    # Each of the three reports adds three: the partial results of the loops of
    # summary, peak and range, which are short enough to need no fold.
    assert count_events(trace, "queue_enqueue") == 210 + 9
    assert count_launches(trace) == 210 + 9

    # Of what the reports accumulate, only the folded values come back: one per
    # source for the two scalars of range, and 256 for each of the four scalars
    # of summary and peak.
    sizes = [
        int(size)
        for size in re.findall(
            r"^FORT_SCOPED download .*? bytes=(\d+)",
            "\n".join(trace),
            re.MULTILINE,
        )
    ]
    assert (
        sorted(size for size in sizes if size in (1024, 2048))
        == [1024] * 6 + [2048] * 6
    )

    assert "implementation=" in "\n".join(trace)
    assert "generated_cpu" not in "\n".join(trace)

    # The native build has no residency code at all.
    plain = run_field(
        binaries["box-native"],
        tmp_path / "plain",
        *arguments,
        FORT_RUNTIME_TRACE="1",
    )
    assert not any(line.startswith("FORT_SCOPED ") for line in plain.trace)


def test_long_accumulating_loop_folds_its_partial_results_on_device(
    binaries, tmp_path
):
    # More cells than one direct pass takes: 65536 slots store partial results
    # and a second nest folds them.
    arguments = (64, 48, 40, 6, 3)
    native_output, _, native_field = run_field(
        binaries["box-native"], tmp_path / "native", *arguments
    )
    output, trace, field = run_field(
        binaries["box"],
        tmp_path / "resident",
        *arguments,
        FORT_RUNTIME_TRACE="1",
    )
    assert (field, output) == (native_field, native_output)

    # Per report: two tasks each for summary and peak, one for the five sources
    # of range.
    assert count_events(trace, "queue_enqueue") == 6 * 7 + 2 * 5


def test_host_reads_do_not_send_field_back_to_device(binaries, tmp_path):
    quiet = run_field(
        binaries["box"],
        tmp_path / "quiet",
        32,
        32,
        32,
        20,
        1000,
        FORT_RUNTIME_TRACE="1",
    ).trace
    chatty = run_field(
        binaries["box"],
        tmp_path / "chatty",
        32,
        32,
        32,
        20,
        2,
        FORT_RUNTIME_TRACE="1",
    ).trace

    # Observing a field downloads it and keeps the device copy valid, so ten
    # reports cost no further upload of the field.
    # What the reports upload once is the arrays that hold their partial
    # results.
    more = count_events(chatty, "upload") - count_events(quiet, "upload")
    assert 0 < more <= 12
    assert count_events(chatty, "download") > count_events(quiet, "download")


def test_below_guarded_extent_same_binary_runs_its_original_loops(
    binaries, tmp_path
):
    arguments = (1, 6, 6, 5, 1)
    _, trace, field = run_field(
        binaries["box"],
        tmp_path / "resident",
        *arguments,
        FORT_RUNTIME_TRACE="1",
    )
    native_output, _, native_field = run_field(
        binaries["box-native"], tmp_path / "native", *arguments
    )
    assert field == native_field
    assert count_events(trace, "queue_enqueue") == 0
    assert count_events(trace, "launch") == 0


def test_sources_that_share_cell_are_injected_on_host_with_same_result(
    binaries, tmp_path
):
    arguments = (24, 20, 16, 12, 4, -6)
    native_output, _, native_field = run_field(
        binaries["box-native"], tmp_path / "native", *arguments
    )
    output, trace, field = run_field(
        binaries["box"],
        tmp_path / "resident",
        *arguments,
        FORT_RUNTIME_TRACE="1",
    )
    assert field == native_field
    assert output == native_output

    # Two sources per cell: the uniqueness check fails, so six of the seven
    # tasks per step stay on the device.
    # The three reports queue three tasks each.
    assert count_events(trace, "queue_enqueue") == 12 * 6 + 9

    distinct = run_field(
        binaries["box"],
        tmp_path / "distinct",
        24,
        20,
        16,
        12,
        4,
        6,
        FORT_RUNTIME_TRACE="1",
    ).trace
    assert count_events(distinct, "queue_enqueue") == 12 * 7 + 9

    # With distinct sources nothing is published during the run, so far fewer
    # transfers happen.
    assert count_events(distinct, "upload") < count_events(trace, "upload")


def test_empty_source_list_leaves_its_entries_out(binaries, tmp_path):
    arguments = (24, 20, 16, 12, 4, 0)
    native_output, _, native_field = run_field(
        binaries["box-native"], tmp_path / "native", *arguments
    )
    output, trace, field = run_field(
        binaries["box"],
        tmp_path / "resident",
        *arguments,
        FORT_RUNTIME_TRACE="1",
    )
    assert field == native_field
    assert output == native_output
    assert count_events(trace, "queue_enqueue") == 12 * 5 + 6


@pytest.mark.parametrize(
    ("budget", "consequence", "launches"),
    [
        # Both fields and nothing else: the source lists and a field take turns
        # on the device.
        (
            "1317988",
            "the least recently used ones now move back to the host",
            219,
        ),
        # One field: the two nests that need both fields at once run on the
        # host.
        (
            "700K",
            "loop nests whose arrays do not fit together run on the host",
            159,
        ),
        (
            "600K",
            "loop nests whose arrays do not fit together run on the host",
            3,
        ),
    ],
)
def test_budget_that_is_too_small_costs_time_and_says_so_once(
    binaries, tmp_path, budget, consequence, launches
):
    arguments = (48, 40, 32, 30, 10)
    output, _, field = run_field(
        binaries["box"], tmp_path / "roomy", *arguments
    )
    tight_output, trace, tight_field = run_field(
        binaries["box"],
        tmp_path / "tight",
        *arguments,
        FORT_RUNTIME_TRACE="1",
        FORT_RESIDENT_DEVICE_BUDGET=budget,
    )
    assert (tight_field, tight_output) == (field, output)
    assert count_events(trace, "queue_enqueue") == launches
    assert (
        "\n".join(trace).count(
            "Resident domain: the arrays in use exceed the device budget"
        )
        == 1
    )
    assert consequence in "\n".join(trace)
