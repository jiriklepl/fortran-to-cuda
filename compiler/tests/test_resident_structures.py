"""
Fields of arrays of derived type as entry resources, and writes through index
values.
"""

import resource
import subprocess
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.driver.options import CheckedTuples
from compiler.ir import CompilationError
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    compile_resident_entry,
    export_resident_entries,
)
from compiler.scopes.resident_splice import (
    _write_index_check_block,
    write_entry_call_block,
)
from compiler.tests.resident_application_support import require_fortran

SOURCE = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, yj
      real(8) :: flux
      real(8) :: history(3)
      logical :: active
    end type
    type(point), allocatable :: points(:), others(:)
    type(point), allocatable :: grid(:,:)
    integer, allocatable :: cell(:), cells(:,:)
    integer :: n
    contains
    subroutine correct(u)
    real(8), contiguous, intent(inout) :: u(0:,0:)
    integer :: i
    do i = 1, size(points)
      u(points(i)%xi, points(i)%yj) = u(points(i)%xi, points(i)%yj) + points(i)%flux
    end do
    end subroutine
    subroutine relax(u)
    real(8), contiguous, intent(in) :: u(0:,0:)
    integer :: i
    do i = 1, size(points)
      points(i)%flux = 0.5d0*points(i)%flux + u(points(i)%xi, points(i)%yj)
    end do
    end subroutine
    subroutine two_lists(u)
    real(8), contiguous, intent(inout) :: u(0:,0:)
    integer :: i
    do i = 1, size(points)
      points(i)%flux = u(points(i)%xi, points(i)%yj)
    end do
    do i = 1, size(others)
      others(i)%flux = u(others(i)%xi, others(i)%yj)
    end do
    do i = 1, n
      others(i)%flux = 2*others(i)%flux
    end do
    end subroutine
    subroutine by_index(a, v)
    real(8), contiguous, intent(inout) :: a(:)
    real(8), contiguous, intent(in) :: v(:)
    integer :: i
    do i = 1, n
      a(cell(i)) = a(cell(i)) + v(i)
    end do
    end subroutine
    subroutine shifted(a)
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i
    do i = 1, n
      a(cell(i)) = a(cell(i) + 1)
    end do
    end subroutine
    subroutine pair(a, v)
    real(8), contiguous, intent(inout) :: a(:)
    real(8), contiguous, intent(in) :: v(:)
    integer :: i
    do i = 1, n
      a(cell(i)) = a(cell(i)) + v(i)
    end do
    do i = 1, n
      a(cell(i) + 1) = a(cell(i) + 1) - v(i)
    end do
    end subroutine
    subroutine mixed(a)
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i
    do i = 1, n
      a(cell(i)) = a(i)
    end do
    end subroutine
    subroutine computed(a)
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i, k
    do i = 1, n
      k = cell(i)
      a(k) = a(k) + 1
    end do
    end subroutine
    subroutine coloured(a)
    real(8), contiguous, intent(inout) :: a(:)
    integer :: c, l, k
    do c = 1, 2
      do l = 1, n
        k = cells(l, c)
        a(k) = a(k) + 1
      end do
    end do
    end subroutine
    subroutine accumulated(a)
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i, k
    k = 0
    do i = 1, n
      k = k + cell(i)
      a(k) = a(k) + 1
    end do
    end subroutine
    subroutine unsupported(u)
    real(8), contiguous, intent(inout) :: u(0:,0:)
    integer :: i
    do i = 1, n
      u(i, 0) = sum(points(1:2)%flux)
    end do
    do i = 1, n
      u(i, 0) = points(i)%history(2)
    end do
    do i = 1, n
      if (points(i)%active) u(i, 0) = 0
    end do
    end subroutine
    subroutine rank_two_field(u)
    real(8), contiguous, intent(inout) :: u(0:,0:)
    integer :: i, k
    do k = 1, size(grid, 2)
      do i = 1, size(grid, 1)
        u(i, k) = grid(i, k)%flux
      end do
    end do
    end subroutine
    end module
    """)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    directory = tmp_path_factory.mktemp("structures")
    source = directory / "walls.f90"
    source.write_text(SOURCE)
    return directory, export_resident_entries(
        [source], None, directory / "exported"
    )


def list_entries(exported, procedure):
    """List the exported entries of the procedure `walls::procedure`."""
    return [
        entry
        for entry in exported[1]["entries"]
        if entry["procedure"] == "walls::" + procedure
    ]


def test_each_field_is_one_array_resource_with_the_shape_of_its_array(exported):
    (entry,) = list_entries(exported, "relax")
    resources = {item["name"]: item for item in entry["resources"]}
    assert set(resources) == {"u", "points%flux", "points%xi", "points%yj"}
    assert (
        resources["points%flux"]["type"],
        resources["points%flux"]["kind"],
        resources["points%flux"]["rank"],
    ) == (
        "real",
        8,
        1,
    )
    assert (resources["points%xi"]["type"], resources["points%xi"]["kind"]) == (
        "integer",
        4,
    )
    assert all(
        "element_field" in resources[name]["attributes"]
        for name in resources
        if name != "u"
    )
    assert entry["written_resources"] == ["walls::points%flux"]
    assert entry["structures"] == [
        {"name": "points", "resource": "walls::points", "exists": "allocated"}
    ]

    # With an empty list the nest has no iteration, and the entry nothing to
    # bind or to launch.
    assert entry["runs"] == "(SIZE(points)) >= (1)"

    # In the entry the fields are plain arrays, and SIZE of the list is the
    # extent of one of them.
    text = Path(entry["input_path"]).read_text()
    assert "intent(inout) :: fort_region_field_1(:)" in text
    assert "DO i = 1, SIZE(fort_region_field_1)" in text
    assert "points" not in text

    # Reading through index values is independent across iterations; the write
    # is by the loop variable.
    assert entry["checked_tuples"] == []


def test_nests_over_different_lists_get_entries_of_their_own(exported):
    first, second = list_entries(exported, "two_lists")
    assert [item["structures"][0]["name"] for item in (first, second)] == [
        "points",
        "others",
    ]
    assert (
        len(first["source_loop_spans"]),
        len(second["source_loop_spans"]),
    ) == (1, 2)

    # An entry has nothing to do where none of its nests has an iteration.
    assert first["runs"] == "(SIZE(points)) >= (1)"
    assert second["runs"] == "(SIZE(others)) >= (1) .or. (n) >= (1)"


def test_fields_the_entry_cannot_represent_are_rejected_with_their_reason(
    exported,
):
    (reason,) = (
        item["reason"]
        for item in exported[1]["rejected"]
        if item["procedure"] == "walls::unsupported"
    )
    assert "one element of an array of derived type" in reason

    # A default LOGICAL field is read as the words it is stored in; a vector
    # field is an array of two axes, its own first, of which a reference may
    # select one element.
    (kept,) = list_entries(exported, "unsupported")
    assert [
        (item["name"], item["rank"])
        for item in kept["resources"]
        if "%" in item["name"]
    ] == [
        ("points%active", 1),
        ("points%history", 2),
    ]


def test_rank_two_element_field_exports_and_splices(exported, tmp_path):
    (entry,) = list_entries(exported, "rank_two_field")
    resources = {item["name"]: item for item in entry["resources"]}
    assert resources["grid%flux"]["rank"] == 2
    assert "element_field" in resources["grid%flux"]["attributes"]
    assert "vector_field" not in resources["grid%flux"]["attributes"]
    package = compile_resident_entries(
        {**exported[1], "entries": [entry], "rejected": []},
        tmp_path / "entries",
    )
    (item,) = package["entries"]
    block = write_entry_call_block(item["entry_nests"], item["entry"])
    assert "c_loc(grid(lbound(grid,1),lbound(grid,2))%flux)" in block
    assert "extents=shape(grid,kind=c_size_t)" in block


def test_a_write_through_indices_names_what_the_caller_must_check(exported):
    (scatter,) = list_entries(exported, "correct")
    assert scatter["checked_tuples"] == [
        {
            "resource": "argument::u",
            "array": "u",
            "loops": ["DO i = 1, SIZE(points)"],
            "indices": ["points(i) % xi", "points(i) % yj"],
            "index_resources": ["walls::points%xi", "walls::points%yj"],
            "values": [],
        }
    ]
    (plain,) = list_entries(exported, "by_index")

    # The answer holds while the scalars the check reads keep their values: n
    # here.
    assert plain["checked_tuples"] == [
        {
            "resource": "argument::a",
            "array": "a",
            "loops": ["DO i = 1, n"],
            "indices": ["cell(i)"],
            "index_resources": ["walls::cell"],
            "values": ["n"],
        }
    ]

    # Every subscript tuple the array is written through is named, across the
    # nests of an entry.
    (both,) = list_entries(exported, "pair")
    assert [
        (item["loops"], item["indices"]) for item in both["checked_tuples"]
    ] == [
        (["DO i = 1, n"], ["cell(i)"]),
        (["DO i = 1, n"], ["cell(i) + 1"]),
    ]

    # A scalar the iteration sets once from index values, before it uses it,
    # stands for those values, as its assignment converts them.
    assert [
        (item["indices"], item["index_resources"])
        for item in list_entries(exported, "computed")[0]["checked_tuples"]
    ] == [(["int(cell(i), kind(k))"], ["walls::cell"])]

    # So does one that an inner loop sets at the top of its own iteration; the
    # check covers the loops around it.
    assert [
        (item["loops"], item["indices"], item["values"])
        for item in list_entries(exported, "coloured")[0]["checked_tuples"]
    ] == [
        (["DO c = 1, 2", "DO l = 1, n"], ["int(cells(l, c), kind(k))"], ["n"])
    ]

    # A tuple that the nest only reads through index values is a checked tuple
    # too, marked so; one that does not go through index values cannot be
    # checked.
    # Nor can a subscript the nest computes from what an earlier iteration left
    # (see the rejection below).
    assert [
        (item["indices"], item.get("read_only", False))
        for item in list_entries(exported, "shifted")[0]["checked_tuples"]
    ] == [(["cell(i)"], False), (["cell(i) + 1"], True)]
    assert list_entries(exported, "mixed")[0]["checked_tuples"] == []


def test_the_check_is_what_lets_the_scatter_run_on_the_device(
    exported, tmp_path
):
    directory, export = exported
    by_procedure = {
        entry["procedure"].split("::")[1]: entry
        for entry in export["entries"]
        if entry["procedure"] != "walls::two_lists"
    }
    plain = by_procedure["by_index"]
    with pytest.raises(CompilationError, match="Cannot parallelize"):
        compile_resident_entry(
            plain["input_path"], plain["entry"], tmp_path / "unchecked"
        )
    report = compile_resident_entry(
        plain["input_path"],
        plain["entry"],
        tmp_path / "checked",
        checked_tuples=CheckedTuples(("a",)),
    )
    assert all(
        region["gpu_available"]
        for region in report["scoped"]["region_execution"]
    )

    # It covers a tuple that the array is only read through where the caller
    # checks the reads too: none names an element another iteration writes.
    shifted = by_procedure["shifted"]
    for name, checked in (
        ("shifted-unchecked", CheckedTuples()),
        ("shifted-writes", CheckedTuples(("a",))),
    ):
        with pytest.raises(CompilationError, match="Cannot parallelize"):
            compile_resident_entry(
                shifted["input_path"],
                shifted["entry"],
                tmp_path / name,
                checked_tuples=checked,
            )
    report = compile_resident_entry(
        shifted["input_path"],
        shifted["entry"],
        tmp_path / "shifted",
        checked_tuples=CheckedTuples(("a",), ("a",)),
    )
    assert all(
        region["gpu_available"]
        for region in report["scoped"]["region_execution"]
    )

    # It makes two nests over the same iterations independent of each other:
    # they become one region.
    pair = by_procedure["pair"]
    report = compile_resident_entry(
        pair["input_path"],
        pair["entry"],
        tmp_path / "pair",
        checked_tuples=CheckedTuples(("a",)),
    )
    assert len(report["scoped"]["region_execution"]) == 1

    # It says nothing about a subscript that is not an index value.
    mixed = by_procedure["mixed"]
    with pytest.raises(CompilationError, match="Cannot parallelize"):
        compile_resident_entry(
            mixed["input_path"],
            mixed["entry"],
            tmp_path / "mixed",
            checked_tuples=CheckedTuples(("a",)),
        )

    # Compiling a whole export passes the assumption exactly where a checked
    # tuple was recorded, so a nest whose subscripts the caller cannot check
    # stays rejected.
    package = compile_resident_entries(export, tmp_path / "entries")
    compiled = {item["entry_nests"]["procedure"] for item in package["entries"]}
    assert {
        "walls::correct",
        "walls::relax",
        "walls::by_index",
        "walls::pair",
        "walls::computed",
        "walls::coloured",
        "walls::shifted",
    } <= compiled
    rejected = {item["procedure"] for item in package["rejected"]}
    assert {"walls::mixed", "walls::accumulated"} <= rejected


def test_the_call_block_binds_fields_and_checks_before_it_runs(
    exported, tmp_path
):
    (entry,) = list_entries(exported, "correct")
    package = compile_resident_entries(
        {**exported[1], "entries": [entry], "rejected": []},
        tmp_path / "entries",
    )
    (item,) = package["entries"]
    block = write_entry_call_block(item["entry_nests"], item["entry"])
    assert (
        "use fort_scoped_memory, only: FORT_SCOPE_GPU, FORT_SCOPE_INTEGER32, FORT_SCOPE_REAL64"
        in block
    )
    assert (
        """\
resident%bind_field(c_loc(points(lbound(points,1))%flux), &
          int(storage_size(points)/8,c_size_t),size(points,kind=c_size_t),FORT_SCOPE_REAL64, &
          .false.,origin='walls::correct::points%flux')"""
    ) in block

    # The fields' lower bounds are those of the list.
    assert (
        block.count("lbound(points,1), &") + block.count("lbound(points,1)))")
        == 3
    )
    order = [
        block.index(text)
        for text in (
            "      fort_resident = resident%active .and. ((SIZE(points)) >= (1))\n",
            "      if (fort_resident) fort_resident = allocated(points)\n",
            "      if (fort_resident) fort_resident = size(points,kind=c_size_t) > 0\n",
            "resident%bind_field(",
            "if (any(fort_checked /= [resident%generation, resident%written([",
            "DO i = 1, SIZE(points)",
            "fort_resident = fort_distinct",
            "call resident_require(fort_device_run(",
            "if (resident%active .and. ((SIZE(points)) >= (1))) call resident%publish()",
            "@ORIGINAL@",
        )
    ]
    assert order == sorted(order)
    assert block.rstrip().endswith("""\
@ORIGINAL@
      endif
    end block""")


def test_the_answer_of_the_check_is_kept_while_what_it_read_stays(
    exported, tmp_path
):
    # A later call with another n, or with the array written reallocated, visits
    # other tuples: it checks again.
    (entry,) = list_entries(exported, "by_index")
    package = compile_resident_entries(
        {**exported[1], "entries": [entry], "rejected": []},
        tmp_path / "entries",
    )
    (item,) = package["entries"]
    block = write_entry_call_block(item["entry_nests"], item["entry"])
    key = "int(n, c_int64_t), int(lbound(a, 1), c_int64_t), int(ubound(a, 1), c_int64_t)]"
    assert block.count(key) == 2
    assert "integer(c_int64_t), save :: fort_checked(6) = -1_c_int64_t" in block


def test_all_tuples_of_an_array_are_checked_in_one_mask(exported, tmp_path):
    (entry,) = list_entries(exported, "pair")
    package = compile_resident_entries(
        {**exported[1], "entries": [entry], "rejected": []},
        tmp_path / "entries",
    )
    (item,) = package["entries"]
    block = write_entry_call_block(item["entry_nests"], item["entry"])

    # An element that the two nests both name must be found, so their tuples
    # share the mask.
    assert block.count(" allocate(fort_seen_") == 1
    assert block.count("deallocate(fort_seen_1)") == 1
    first = block.index("else if (fort_seen_1(cell(i))) then")
    second = block.index("else if (fort_seen_1(cell(i) + 1)) then")
    assert (
        block.index("allocate(fort_seen_1(")
        < first
        < second
        < block.index("deallocate(fort_seen_1)")
    )


# A list of a type that extends another: its elements have the components of
# both.
EXTENDED = dedent("""\
    module sources
    implicit none
    type :: grid_volume
      integer :: xi, yj
    end type
    type, extends(grid_volume) :: flux_volume
      real(8) :: flux
    end type
    type, extends(flux_volume) :: heat_volume
    end type
    type(heat_volume), allocatable :: heat(:)
    contains
    subroutine add_sources(t)
    real(8), contiguous, intent(inout) :: t(:,:)
    integer :: i
    associate (x => t, src => heat)
    do i = 1, size(src)
    associate (xi => src(i)%xi, yj => src(i)%yj)
    x(xi, yj) = x(xi, yj) + src(i)%flux
    end associate
    end do
    end associate
    end subroutine
    end module
    """)


def test_a_component_of_a_type_that_another_extends_is_a_field_of_the_extending_type_too(
    tmp_path,
):
    source = tmp_path / "sources.f90"
    source.write_text(EXTENDED)
    result = prepare(
        ResidentProject((source,), Selection(("sources::add_sources",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (1, [])
    text = (tmp_path / "prepared/sources/sources.f90").read_text()

    # The names the constructs gave the list and its components are written out,
    # and each component is bound where it stands in an element, whichever type
    # of the line declares it.
    for member, kind in (
        ("flux", "REAL64"),
        ("xi", "INTEGER32"),
        ("yj", "INTEGER32"),
    ):
        assert (
            f"resident%bind_field(c_loc(heat(lbound(heat,1))%{member}), &\n"
            f"          int(storage_size(heat)/8,c_size_t),size(heat,kind=c_size_t),FORT_SCOPE_{kind}, &\n"
        ) in text
    assert (
        "t(heat(i)%xi, heat(i)%yj) = t(heat(i)%xi, heat(i)%yj) + heat(i)%flux\n"
        in text
    )


LEVELS = dedent("""\
    module grids
    implicit none
    type level_t
      integer :: nx
      real(8) :: weight
    end type
    type(level_t), allocatable :: levels(:)
    contains
    subroutine smooth(level, a)
    integer, intent(in) :: level
    real(8), intent(inout) :: a(:)
    integer :: i
    do i = 1, levels(level)%nx
      a(i) = a(i) * levels(level)%weight
    end do
    end subroutine
    end module
    """)


def test_a_nest_may_read_the_fields_of_one_element_that_its_loops_do_not_choose(
    tmp_path,
):
    # The element's subscript stays the same while the nest runs, as that of a
    # plain array's element may; an array of objects is none whose element is
    # one value, and its fields are bound.
    source = tmp_path / "grids.f90"
    source.write_text(LEVELS)
    exported = export_resident_entries(
        [source], ["grids::smooth"], tmp_path / "exported"
    )
    assert exported["rejected"] == []
    (entry,) = exported["entries"]
    assert {resource["name"] for resource in entry["resources"]} >= {"a"}


HANDED = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi
      real(8) :: flux
    end type
    type(point), allocatable :: points(:)
    integer :: n
    contains
    subroutine kept(u)
    real(8), contiguous, intent(inout) :: u(:)
    integer :: i
    do i = 1, n
      u(points(i)%xi) = points(i)%flux
    end do
    end subroutine
    subroutine handed(objects, u)
    type(point), intent(inout) :: objects(:)
    real(8), contiguous, intent(in) :: u(:)
    integer :: i
    do i = 1, n
      objects(i)%flux = u(objects(i)%xi)
    end do
    end subroutine
    end module
    """)


def test_an_array_of_derived_type_is_asked_whether_it_is_there_and_stands_in_one_piece(
    tmp_path,
):
    # The nests run for n elements, which says nothing of whether the array is
    # allocated or which elements a dummy of assumed shape was handed: a field
    # is bound as every so many bytes from the first element.
    source = tmp_path / "walls.f90"
    source.write_text(HANDED)
    exported = export_resident_entries([source], None, tmp_path / "exported")
    package = compile_resident_entries(
        {**exported, "rejected": []}, tmp_path / "entries"
    )
    blocks = {
        item["entry_nests"]["procedure"]: write_entry_call_block(
            item["entry_nests"], item["entry"]
        )
        for item in package["entries"]
    }
    kept, handed = blocks["walls::kept"], blocks["walls::handed"]

    # Neither the size nor a field of an array that is not allocated may be
    # asked for.
    order = [
        kept.index(text)
        for text in (
            "      fort_resident = resident%active .and. ((n) >= (1))\n",
            "      if (fort_resident) fort_resident = allocated(points)\n",
            "      if (fort_resident) fort_resident = size(points,kind=c_size_t) > 0\n",
            "resident%bind_field(",
        )
    ]
    assert order == sorted(order)
    assert "is_contiguous" not in kept
    order = [
        handed.index(text)
        for text in (
            "      fort_resident = resident%active .and. ((n) >= (1)) .and. size(objects,kind=c_size_t) > 0\n",
            "      if (fort_resident) fort_resident = is_contiguous(objects)\n",
            "resident%bind_field(",
        )
    ]
    assert order == sorted(order)


# Points of two kinds in one list, each of which changes the field of its own
# kind: two points of different kinds may stand at one place.
KINDS = dedent("""\
    module stresses
    implicit none
    type point
      integer :: component, i
      real(8) :: force
    end type
    type(point), allocatable :: points(:)
    real(8) :: limit
    contains
    subroutine add(u, v)
    real(8), contiguous, intent(inout) :: u(:), v(:)
    integer :: m
    do m = 1, size(points)
      if (points(m)%component == 1) then
        if (points(m)%force > limit) u(points(m)%i) = u(points(m)%i) + points(m)%force
      else
        v(points(m)%i) = v(points(m)%i) + points(m)%force
      end if
    end do
    end subroutine
    subroutine any_kind(u)
    real(8), contiguous, intent(inout) :: u(:)
    integer :: m
    do m = 1, size(points)
      if (points(m)%force > limit) u(points(m)%i) = 0
    end do
    end subroutine
    end module
    """)


def test_only_the_iterations_that_reach_an_array_have_to_name_different_elements(
    tmp_path,
):
    source = tmp_path / "stresses.f90"
    source.write_text(KINDS)
    exported = export_resident_entries([source], None, tmp_path / "exported")
    (entry,) = (
        item
        for item in exported["entries"]
        if item["procedure"] == "stresses::add"
    )

    # Every condition is kept, each inside the one before, and what it reads is
    # keyed like the index.
    assert [
        (
            item["array"],
            item["guards"],
            item["index_resources"],
            item["values"],
        )
        for item in entry["checked_tuples"]
    ] == [
        (
            "u",
            [["points(m) % component == 1", "points(m) % force > limit"]],
            [
                "stresses::points%component",
                "stresses::points%force",
                "stresses::points%i",
            ],
            ["transfer(limit, 0_c_int64_t)"],
        ),
        (
            "v",
            [[".not. (points(m) % component == 1)"]],
            ["stresses::points%component", "stresses::points%i"],
            [],
        ),
    ]
    package = compile_resident_entries(
        {**exported, "entries": [entry], "rejected": []}, tmp_path / "entries"
    )
    (item,) = package["entries"]
    block = write_entry_call_block(item["entry_nests"], item["entry"])
    check = block[
        block.index("allocate(fort_seen_1(") : block.index(
            "deallocate(fort_seen_1)"
        )
    ]
    assert (
        check.index("DO m = 1, SIZE(points)")
        < check.index("if (points(m) % component == 1) then")
        < check.index("if (points(m) % force > limit) then")
        < check.index("else if (fort_seen_1(points(m) % i)) then")
        < check.index("endif\n            endif\n            endif")
        < check.index("END DO")
    )

    # Under a condition on another field alone, only that is tested.
    (plain,) = (
        item
        for item in exported["entries"]
        if item["procedure"] == "stresses::any_kind"
    )
    assert [item["guards"] for item in plain["checked_tuples"]] == [
        [["points(m) % force > limit"]]
    ]


# A host program around the check of the array ``q`` that a nest writes through
# index values, with stand-ins for the domain's stamps.
# Its arguments: the shape of ``q``; whether the nest's two tuples are
# ``distinct`` or ``repeated``; then one per call, the count ``n`` of the
# iterations, followed by ``h`` where the call holds all the memory that the
# process may still take.
# Each call reports where it ran, and the program ends with the values of the
# two elements of ``q`` that the nest writes.
MASKED = dedent("""\
    program masked
    use iso_c_binding
    implicit none
    type :: stand_in
      integer(c_int64_t) :: generation = 1, stamp = 1
    end type
    type :: chunk
      character, allocatable :: bytes(:)
    end type
    type(stand_in) :: resident
    type(chunk) :: held(4096)
    real(c_double), allocatable, target :: storage(:)
    real(c_double), pointer :: q(:,:,:)
    integer :: cx(2), cy(2) = 1, cz(2) = 1
    integer :: i, n, call_number
    character(16) :: argument
    character(8) :: ran
    logical :: fort_resident
    {declarations}
    call get_command_argument(1, argument)
    ! Only the elements that the nest writes are there where q is huge or overflowing: the check reads only its bounds.
    select case (argument)
    case ('huge')
      allocate(storage(2))
      call c_f_pointer(c_loc(storage), q, [2**20, 2**20, 2**10])
    case ('overflowing')
      allocate(storage(2))
      call c_f_pointer(c_loc(storage), q, [2**30, 2**30, 2**30])
    case default
      allocate(storage(8388608))
      call c_f_pointer(c_loc(storage), q, [size(storage), 1, 1])
    end select
    storage = 1
    call get_command_argument(2, argument)
    cx = merge([1, 1], [1, 2], argument == 'repeated')
    do call_number = 3, command_argument_count()
      call get_command_argument(call_number, argument)
      read(argument(1:1), *) n
      if (argument(2:2) == 'h') call hold()
    {call}
      call release()
    {report}
    end do
    print '(2f12.1)', storage(1:2)
    contains
    subroutine hold()
      integer :: k, status
      do k = 1, size(held)
        allocate(held(k)%bytes(1048576), stat=status)
        if (status /= 0) exit
      end do
    end subroutine
    subroutine release()
      integer :: k
      do k = 1, size(held)
        if (allocated(held(k)%bytes)) deallocate(held(k)%bytes)
      end do
    end subroutine
    end program
    """)

# A call with the check: an **Entry**'s stand-in runs the iterations backwards,
# so that on repeated indices its values are not the native ones.
# The call reports where it ran and the ``n`` of the answer that is kept.
CHECKED_CALL = """\
fort_resident = .true.
{code}
if (fort_resident) then
  ran = 'entry'
  do i = n, 1, -1
    {statement}
  end do
else
  ran = 'host'
  do i = 1, n
    {statement}
  end do
endif"""

CHECKED_REPORT = "print '(a,1x,i0)', trim(ran), fort_checked(3)"

NATIVE_CALL = """\
do i = 1, n
  {statement}
end do"""

# The nest's statement, by the mask that its check gets.
# A nest that also reads ``q`` through index values gets a mask of numbers.
STATEMENTS = {
    "logical": "q(cx(i), cy(i), cz(i)) = i",
    "numbered": "q(cx(i), cy(i), cz(i)) = 2 * q(cx(i), cy(i), cz(i)) + i",
}


class _Masked(NamedTuple):
    """A program of ``MASKED`` with the check, and its native twin."""

    checked: Path
    native: Path


@pytest.fixture(scope="module", params=list(STATEMENTS))
def masked(request, tmp_path_factory) -> _Masked:
    fortran = require_fortran()
    directory = tmp_path_factory.mktemp(f"masked-{request.param}")
    write = {
        "resource": "m::q",
        "array": "q",
        "indices": ["cx(i)", "cy(i)", "cz(i)"],
        "loops": ["DO i = 1, n"],
        "index_resources": [],
        "values": ["n"],
    }
    numbered = request.param == "numbered"
    block = _write_index_check_block(
        [write, *([{**write, "read_only": True}] if numbered else [])], {}
    )
    mask = f"{'integer' if numbered else 'logical'}, allocatable :: fort_seen_1"
    assert any(mask in line for line in block.declarations)

    statement = STATEMENTS[request.param]
    sources = {
        "checked": MASKED.format(
            declarations="\n".join(block.declarations),
            call=CHECKED_CALL.format(
                code="\n".join(block.code), statement=statement
            ),
            report=CHECKED_REPORT,
        ),
        "native": MASKED.format(
            declarations="",
            call=NATIVE_CALL.format(statement=statement),
            report="",
        ),
    }
    for name, text in sources.items():
        source = directory / f"{name}.f90"
        source.write_text(text)
        subprocess.run(
            [
                fortran,
                "-ffree-line-length-none",
                str(source),
                "-o",
                str(directory / name),
            ],
            check=True,
        )
    return _Masked(directory / "checked", directory / "native")


def run_masked(
    program: Path, *arguments: str, limit: int | None = None
) -> list[str]:
    """
    Run a program of ``MASKED`` with ``arguments``, and with at most ``limit``
    KiB of address space where given, as ``ulimit -v`` sets it.

    Returns the lines that it prints.
    """

    def set_limit():
        if limit is not None:
            resource.setrlimit(resource.RLIMIT_AS, (limit * 1024, limit * 1024))

    result = subprocess.run(
        [str(program), *arguments],
        preexec_fn=set_limit,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


# The mask of the 8,388,608 elements of a large q takes 33,554,432 bytes, which
# a limit of 80 MiB on the address space leaves out.
# A huge q has 2**50 elements, 4 PiB in a mask, and an overflowing one has
# 2**90, more bytes than an integer(c_size_t) counts.
@pytest.mark.parametrize(
    ("shape", "limit"),
    [("large", 81920), ("huge", None), ("overflowing", None)],
)
def test_call_without_mask_runs_host_loop(masked, shape, limit):
    calls = run_masked(masked.checked, shape, "distinct", "2", limit=limit)
    assert calls[:-1] == ["host -1"]
    assert calls[-1] == run_masked(masked.native, shape, "distinct", "2")[-1]


# Where the mask can be had, the answer is kept for the next call: distinct
# indices run on the device, and repeated ones on the host.
@pytest.mark.parametrize(
    ("indices", "ran"), [("distinct", "entry"), ("repeated", "host")]
)
def test_call_with_mask_keeps_answer(masked, indices, ran):
    calls = run_masked(masked.checked, "large", indices, "2", "2")
    assert calls[:-1] == [f"{ran} 2", f"{ran} 2"]
    assert (
        calls[-1] == run_masked(masked.native, "large", indices, "2", "2")[-1]
    )


# A call that cannot have the mask keeps no answer: a later call with the same
# n checks again, and one with the n of the kept answer takes that answer.
def test_call_after_missing_mask_checks_again(masked):
    arguments = ("large", "distinct", "2h", "2", "1h", "2h")
    calls = run_masked(masked.checked, *arguments, limit=262144)
    assert calls[:-1] == ["host -1", "entry 2", "host 2", "entry 2"]
    assert calls[-1] == run_masked(masked.native, *arguments, limit=262144)[-1]
