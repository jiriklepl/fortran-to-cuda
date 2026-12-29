"""
In a nest, an assignment of a section of an array component becomes the loops
it stands for.
"""

import sys
from textwrap import dedent, indent

import pytest

from compiler.resident.array_statements import lower_section_operations
from compiler.resident.helpers import prepare_helpers
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    run_before_and_after,
    run_fortran_program,
)
from compiler.tests.source_paths import RESIDENT

FRAMES = RESIDENT / "section_operations/frames.f90"

FRAMES_MAIN = RESIDENT / "section_operations/frames_main.f90"

# The routines whose assignment becomes loops, with its line.
LOOPS = {
    "fill_whole": 18,
    "fill_part": 29,
    "fill_fixed": 40,
    "double": 51,
    "copy_in": 63,
    "copy_out": 75,
    "fill_nested": 86,
    "fill_associate": 98,
    "fill_type": 110,
    "fill_surface": 121,
    "fill_plain_part": 154,
}

# The routines whose assignment the front end takes as it stands.
KEPT = ("fill_constant", "fill_plain")

RECORDS = [
    *(
        {
            "routine": f"frames::{name}",
            "line": line,
            "loops": ["assignment"],
        }
        for name, line in LOOPS.items()
    ),
    {
        "routine": "frames::shift",
        "line": 165,
        "reason": "it reads other elements of d % u than it assigns",
    },
]


def test_component_sections_become_one_entry_each(tmp_path):
    prepared, _ = prepare_sources(tmp_path, (FRAMES,), ("frames::*",))
    assert prepared["section_operations"] == [
        {**record, "source": str(FRAMES)} for record in RECORDS
    ]

    # Only the overlapping copy stays on the host.
    assert prepared["selection"]["entries"] == len(LOOPS) + len(KEPT)
    assert [
        record["routine"] for record in prepared["selection"]["rejected"]
    ] == ["frames::shift"]


# The array that each routine changes, and what then stands in it at
# `(:, 2, 2)`.
# Every other element keeps the number that the program gave it.
CHANGED = {
    "fill_whole": ("d%u", [0, 0, 0, 0, 0, 0]),
    "fill_part": ("d%u", [25, 26, 0, 0, 0, 30]),
    "fill_fixed": ("d%v", [0, 0, 0]),
    "double": ("d%u", [50, 52, 54, 56, 58, 60]),
    "copy_in": ("d%u", [125, 126, 127, 128, 129, 130]),
    "copy_out": ("u", [25, 26, 27, 28, 29, 30]),
    "fill_nested": ("d%in%u", [0, 0, 0, 0]),
    "fill_associate": ("d%u", [0, 0, 0, 0, 0, 0]),
    "fill_type": ("d%u", [0, 0, 0, 0, 0, 0]),
    "fill_surface": ("d%surface(1)", [-sys.float_info.max] * 4),
    "fill_constant": ("d%u", [25, 26, 0, 0, 0, 30]),
    "fill_plain": ("u", [0, 0, 0, 0, 0, 0]),
    "fill_plain_part": ("u", [0, 0, 0, 128, 129, 130]),
    "shift": ("d%u", [25, 26, 27, 27, 28, 30]),
}


def check_changed_columns(output):
    """Check what each routine wrote at `(:, 2, 2)`."""
    columns = {}
    for line in output.splitlines():
        routine, array, i, j, *values = line.split()
        columns[routine, array, int(i), int(j)] = list(map(float, values))
    assert {
        routine: (array, columns[routine, array, 2, 2])
        for routine, (array, _) in CHANGED.items()
    } == CHANGED


def test_component_loops_give_native_values(tmp_path):
    source = FRAMES.read_text()

    # This writes out the ASSOCIATE around a nest.
    expanded, _ = prepare_helpers(source, ["frames::*"])
    lowered, records = lower_section_operations(expanded, ["frames::*"])
    assert [(record["routine"], record.get("loops")) for record in records] == [
        (record["routine"], record.get("loops")) for record in RECORDS
    ]
    before, after = (
        run_fortran_program(tmp_path / name, [text], main=FRAMES_MAIN)
        for name, text in (("before", source), ("after", lowered))
    )

    # The output has every element of every array after each call.
    assert after == before
    check_changed_columns(after)


@pytest.mark.cuda
def test_device_gives_component_values_host_gives(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FRAMES,),
        {"main": FRAMES_MAIN},
        ("frames::*",),
    )
    output = check_queue_modes(
        binaries, "main", tmp_path, launches=len(LOOPS) + len(KEPT)
    )
    check_changed_columns(output)


def write_frame_source(statements):
    """Write a module whose nest runs `statements`, the first at line 25."""
    return dedent("""\
        module frames
          implicit none
          type cell
            real(8), allocatable :: u(:,:,:)
          end type cell
          type, extends(cell) :: frame
            real(8), allocatable :: v(:,:,:)
            integer, allocatable :: k(:,:,:)
            real(8), pointer :: p(:,:,:)
            type(cell) :: in
            type(cell), pointer :: far
            type(cell) :: parts(3,8,8)
            real(8) :: scale
          end type frame
        contains
          subroutine step(d, e, cells, u, n)
            class(frame), intent(inout), target :: d, e
            type(cell), intent(inout) :: cells(:)
            real(8), intent(inout) :: u(:,:,:)
            integer, intent(in) :: n
            real(8) :: w(3)
            integer :: i, j
            do j = 2, n
              do i = 2, n
        {body}
              end do
            end do
          end subroutine step
        end module frames
        """).format(body=indent(dedent(statements), "        "))


def check_kept_section(statements, place, reason):
    """
    Check that the assignment at the line `place` of `statements` stays with
    its reason.
    """
    source = write_frame_source(statements)
    text, records = lower_section_operations(source, ["frames::step"])
    assert records == [
        {"routine": "frames::step", "line": 24 + place, "reason": reason}
    ]
    assert text == source


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        (
            "d%u(2:n,i,j) = d%cell%u(1:n-1,i,j)",
            "it reads other elements of d % u than it assigns",
        ),
        (
            "d%u(:,i,j) = d%u(:,i,j) / d%u(1,i,j)",
            "it reads scalar elements of d % u while assigning to it",
        ),
        (
            "d%k(:,d%k(1,1,1),j) = 0",
            "it reads d % k in a subscript while assigning to it",
        ),
        (
            "d%u(:,i,j) = e%u(:,i,j)",
            "e may share storage with d: d % u",
        ),
        (
            "d%p(:,i,j) = 0",
            "d % p is a pointer and may share storage with another array",
        ),
        (
            "u(:,i,j) = d%far%u(:,i,j)",
            "d % far % u belongs to the target of a pointer and may share storage with another array",
        ),
        (
            "cells(i)%u(:,i,j) = 0",
            "cells(i) % u belongs to an array of objects",
        ),
        (
            "d%parts(:,i,j) = d%in",
            "d % parts is of a derived type",
        ),
        (
            "w = d%u(:,i,j)",
            "it assigns no array of this file: d % u",
        ),
        (
            "d%u(:,i,j) = matmul(d%v(:,:,j), u(:,i,j))",
            "the intrinsic matmul is not applied element by element: d % u",
        ),
        (
            "10 d%u(:,i,j) = 0",
            "it is labelled or shares its line with another statement: d % u",
        ),
    ],
)
def test_unsafe_component_section_stays_and_is_named(statement, reason):
    check_kept_section(statement, 1, reason)


@pytest.mark.parametrize(
    ("statements", "reason"),
    [
        (
            """\
            where (u(:,i,j) > 0)
              d%u(:,i,j) = 0
            end where""",
            "it stands in a WHERE construct, which allows no loop: d % u",
        ),
        (
            """\
            associate (u => e%v)
              d%u(:,i,j) = u(:,i,j)
            end associate""",
            "u has another meaning in a construct around it: d % u",
        ),
        (
            """\
            block; real(8), pointer :: u(:,:,:)
              d%u(:,i,j) = u(:,i,j)
            end block""",
            "u has another meaning in a construct around it: d % u",
        ),
    ],
)
def test_construct_keeps_component_section(statements, reason):
    check_kept_section(statements, 2, reason)


@pytest.mark.parametrize(
    "statement",
    [
        "d%u(1:3,i,j) = 0",
        "d%u(i:i+2,1,j) = d%scale * d%v(1:3,i,j)",
        "u(1:3,i,j) = d%v(1:3,i,j)",
        "w = d%u(1:3,i,j)",
        "d%u(1:3,i,j) = w(:)",
        "d%u(1:3,i,j) = (/ 1, 2, 3 /)",
        "u(:,i,d%k(1,1,1)) = 0",
    ],
)
def test_front_end_keeps_assignment_it_takes(statement):
    source = write_frame_source(statement)
    assert lower_section_operations(source, ["frames::step"]) == (source, [])


@pytest.mark.parametrize(
    ("statement", "loops"),
    [
        ("d%u(n:1:-1,i,j) = u(1:n,i,j)", ["assignment"]),
        ("d%u(1:n:2,i,j) = d%scale * d%v(2:n+1:2,i,j)", ["assignment"]),
        ("d%cell%u(:,i,j) = 2 * d%u(:,i,j)", ["assignment"]),
        ("d%in%u(:,i,j) = d%u(:,i,d%k(i,j,1))", ["assignment"]),
        ("d%u(-1:4,i,j) = u(:,i,j)", ["assignment"]),
        ("d%v(:,:,j) = u(:,:,j) + d%u(:,:,i)", ["assignment"]),
        (
            "d%u(1:3,i,j) = u(1:n,i,j) * sum(u(:,i,j))",
            ["sum", "assignment"],
        ),
        (
            "if (i > 2) d%u(:,i,j) = d%v(:,i,j) * sum(u(:,i,j))",
            ["sum", "assignment"],
        ),
    ],
)
def test_component_operands_keep_their_places(tmp_path, statement, loops):
    source = write_frame_source(statement)
    text, records = lower_section_operations(source, ["frames::step"])
    assert records == [{"routine": "frames::step", "line": 25, "loops": loops}]

    before, after = run_before_and_after(
        tmp_path,
        source,
        RESIDENT / "section_operations/frame_step_main.f90",
        text,
    )
    assert after == before
