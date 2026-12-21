"""Exact bounded rectangle normalization preserves holes and physical cells."""

from __future__ import annotations

import ctypes
import itertools
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import SCOPED

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


@pytest.fixture(scope="module")
def regions(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")

    directory = tmp_path_factory.mktemp("scoped_regions")
    source = SCOPED / "regions.cpp"
    executable = directory / "driver"
    completed = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(RUNTIME),
            str(source),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr

    def run(first, second=(), *, difference=False, checks=0):
        """
        Unite the boxes `first` and `second`, or subtract `second` from
        `first`, in the runtime's region code.

        `checks` is the count of intersection checks the budget starts from.
        Return what the driver prints: `fragmented`, `checks` and, unless the
        result is fragmented, `boxes` as `(lo, hi)` pairs.
        """
        rank = len((first or second)[0][0])
        values = [int(difference), rank, checks]
        for boxes in (first, second):
            values.append(len(boxes))
            for lo, hi in boxes:
                values.extend([*lo, *hi])
        completed = subprocess.run(
            [str(executable)],
            input=" ".join(map(str, values)),
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert completed.returncode == 0, completed.stderr
        result = json.loads(completed.stdout)
        if not result["fragmented"]:
            result["boxes"] = [
                (tuple(box[:rank]), tuple(box[rank:]))
                for box in result["boxes"]
            ]
        return result

    return run


def collect_cells(boxes):
    """
    Collect the cells that `boxes` cover.

    A box `(lo, hi)` covers `lo` up to, but not including, `hi` on each axis.
    """
    return {
        point
        for lo, hi in boxes
        for point in itertools.product(
            *(range(start, stop) for start, stop in zip(lo, hi, strict=True))
        )
    }


def assert_exact_disjoint(result, expected):
    assert not result["fragmented"]
    assert collect_cells(result["boxes"]) == expected
    assert sum(len(collect_cells([box])) for box in result["boxes"]) == len(
        expected
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_touching_faces_merge_on_each_axis(regions, axis):
    lower, middle, upper = [1, 1, 1], [4, 4, 4], [4, 4, 4]
    middle[axis], upper[axis] = 2, 5
    next_lower = lower.copy()
    next_lower[axis] = middle[axis]
    boxes = [(tuple(lower), tuple(middle)), (tuple(next_lower), tuple(upper))]
    result = regions([], boxes)
    assert_exact_disjoint(result, collect_cells(boxes))
    assert result["boxes"] == [(tuple(lower), tuple(upper))]


@pytest.mark.parametrize(
    "boxes",
    [
        # A one-cell gap.
        [((0, 0), (2, 2)), ((3, 0), (5, 2))],
        # A corner touches.
        [((0, 0), (2, 2)), ((2, 2), (4, 4))],
        # Only part of a face touches.
        [((0, 0), (2, 2)), ((2, 0), (4, 1))],
    ],
)
def test_nonrectangular_neighbours_do_not_fill_missing_cells(regions, boxes):
    result = regions([], boxes)
    assert_exact_disjoint(result, collect_cells(boxes))
    assert len(result["boxes"]) == 2


def test_overlapping_union_preserves_its_holes(regions):
    boxes = [((0, 0), (3, 2)), ((2, 1), (4, 3))]
    result = regions([], boxes)
    assert_exact_disjoint(result, collect_cells(boxes))
    assert (3, 0) not in collect_cells(result["boxes"])
    assert (0, 2) not in collect_cells(result["boxes"])
    assert regions([], boxes) == result


def test_difference_preserves_interior_hole_and_coalesces_touching_pieces(
    regions,
):
    full, cut = [((0, 0), (4, 4))], [((1, 1), (3, 3))]
    result = regions(full, cut, difference=True)
    assert_exact_disjoint(result, collect_cells(full) - collect_cells(cut))
    assert len(result["boxes"]) == 4
    pieces = [((0, 0), (2, 2)), ((2, 0), (4, 2))]
    result = regions(pieces, difference=True)
    assert result["boxes"] == [((0, 0), (4, 2))]


def test_stencil_union_coalesces_ten_shifted_footprints_to_three(regions):
    shape = (5, 4, 3)
    shifts = [
        (0, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (-1, 1, 0),
        (0, -1, 0),
        (-1, -1, 0),
        (0, 0, 1),
        (-1, 0, 1),
        (0, 0, -1),
        (-1, 0, -1),
    ]
    boxes = [
        (
            tuple(1 + offset for offset in shift),
            tuple(
                extent + 1 + offset
                for extent, offset in zip(shape, shift, strict=True)
            ),
        )
        for shift in shifts
    ]
    result = regions([], boxes)
    assert_exact_disjoint(result, collect_cells(boxes))
    assert len(result["boxes"]) == 3


def test_adjacent_extreme_endpoints_require_no_overflowing_arithmetic(regions):
    maximum = (1 << (8 * ctypes.sizeof(ctypes.c_size_t))) - 1
    boxes = [((maximum - 4,), (maximum - 2,)), ((maximum - 2,), (maximum,))]
    assert regions([], boxes)["boxes"] == [((maximum - 4,), (maximum,))]


def test_rectangle_and_intersection_budgets_are_not_extended(regions):
    # Existing 129-box input fails before an otherwise possible normalization.
    boxes = [((index,), (index + 1,)) for index in range(128)]
    result = regions(boxes, [((128,), (129,))])
    assert result["fragmented"]

    result = regions(
        [((0,), (2,))], [((1,), (2,))], difference=True, checks=8192
    )
    assert result == {"fragmented": True, "checks": 8193}
