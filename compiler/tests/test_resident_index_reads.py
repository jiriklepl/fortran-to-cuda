"""
A nest that writes an array through index values and reads it through others
is an entry whose call checks that no read meets the write of another
iteration.
"""

import json
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import require_fortran

# Each point writes its cell from the cells of its neighbours.
FILL = """module walls
implicit none
type point
  integer :: xi, left, right
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = 0.5d0 * (v(points(i)%left) + v(points(i)%right))
  end do
end subroutine
end module
"""


def prepare_source(tmp_path, source, *routines):
    """Prepare a source with ``routines`` selected, in ``tmp_path``."""
    path = tmp_path / "work.f90"
    path.write_text(source)
    return prepare(
        ResidentProject((path,), Selection(routines)),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )


def read_entries(tmp_path):
    """Read the records of the entries that ``prepare_source`` made."""
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    return package[0]["entries"]


def read_reports(prepared):
    """Read the compiler's reports of the prepared entries."""
    return [
        json.loads((Path(entry) / "compiler-report.json").read_text())
        for entry in prepared["entries"]
    ]


def test_a_nest_that_reads_beside_its_index_writes_checks_the_reads_too(
    tmp_path,
):
    prepared = prepare_source(tmp_path, FILL, "walls::fill")
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)

    # The tuples that the nest only reads are requirements marked so.
    (entry,) = read_entries(tmp_path)
    assert [
        (requirement["indices"], requirement.get("read_only", False))
        for requirement in entry["region"]["injective"]
    ] == [
        (["points(i) % xi"], False),
        (["points(i) % left"], True),
        (["points(i) % right"], True),
    ]

    # The check numbers the iterations: a read may name only the element of a
    # write of its own iteration.
    text = (tmp_path / "prepared/sources/work.f90").read_text()
    assert (
        "else if (fort_seen_1(points(i) % left) /= 0 .and. "
        "fort_seen_1(points(i) % left) /= fort_count) then"
    ) in text
    assert "fort_seen_1(points(i) % xi) = fort_count" in text


def test_a_tuple_read_in_a_helper_stays_unchecked(tmp_path):
    # The check covers the nest's own statements: a read in a helper keeps the
    # nest on the host.
    with_helper = FILL.replace(
        "(v(points(i)%left) + ", "(near(v, points(i)%left) + "
    ).replace(
        "end module",
        dedent("""\
            pure real(8) function near(f, k)
              real(8), intent(in) :: f(:)
              integer, intent(in) :: k
              near = f(k)
            end function
            end module"""),
    )
    prepared = prepare_source(tmp_path, with_helper, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "RAW possible loop-carried conflict" in rejected["reason"]


# One nest writes the array through index values; the other only reads it,
# through others.
WRITE_PASS = """\
  do i = 1, size(cell)
    a(cell(i)) = v(i)
  end do
"""
READ_PASS = """\
  do i = 1, size(cell)
    b(i) = a(cell(i) + 1)
  end do
"""

# The module around the two nests, in either order.
PASSES = """module passes
implicit none
integer, allocatable :: cell(:)
real(8), allocatable :: a(:), b(:), v(:)
contains
subroutine twopass()
  integer :: i
{nests}end subroutine
end module
"""


@pytest.mark.parametrize(
    "nests",
    [WRITE_PASS + READ_PASS, READ_PASS + WRITE_PASS],
    ids=["read after", "read before"],
)
def test_a_nest_that_only_reads_the_array_is_not_joined_to_one_that_writes_it(
    tmp_path, nests
):
    prepared = prepare_source(
        tmp_path, PASSES.format(nests=nests), "passes::twopass"
    )
    assert prepared["selection"]["entries"] == 1

    # A nest that does not write the array has no requirement: the check covers
    # only the tuple that writes.
    (entry,) = read_entries(tmp_path)
    assert [
        requirement["indices"] for requirement in entry["region"]["injective"]
    ] == [["cell(i)"]]

    # Joined, the read would meet the writes of other iterations, which nothing
    # checked: the nests stay two regions.
    (report,) = read_reports(prepared)
    assert len(report["scoped"]["region_execution"]) == 2


# The first nest reads beside its writes; the second only reads, through other
# index values.
FILL_AND_READ = """module walls
implicit none
type point
  integer :: xi, left, right
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = v(points(i)%left)
  end do
  do i = 1, size(points)
    w(i) = v(points(i)%right)
  end do
end subroutine
end module
"""


def test_nests_whose_reads_are_not_all_checked_are_entries_of_their_own(
    tmp_path,
):
    # A check of the first nest's reads would leave out the second's: each nest
    # is an entry, and only the first one's reads are checked.
    prepared = prepare_source(tmp_path, FILL_AND_READ, "walls::fill")
    assert [
        (
            len(entry["region"]["source_loop_spans"]),
            [
                (requirement["indices"], requirement.get("read_only", False))
                for requirement in entry["region"]["injective"]
            ],
        )
        for entry in read_entries(tmp_path)
    ] == [
        (1, [(["points(i) % xi"], False), (["points(i) % left"], True)]),
        (1, []),
    ]
    assert all(
        len(report["scoped"]["region_execution"]) == 1
        for report in read_reports(prepared)
    )


# Each point writes its cell, and a helper writes another cell by Copy-back.
PUT = """module walls
implicit none
type point
  integer :: xi, yi
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
pure subroutine put(x, value)
  real(8), intent(out) :: x
  real(8), intent(in) :: value
  x = value
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = 1.0d0
    call put(v(points(i)%yi), dble(i))
  end do
end subroutine
end module
"""


# The same, in a nest of its own.
PUT_AFTER = PUT.replace(
    "    v(points(i)%xi) = 1.0d0\n",
    """\
    v(points(i)%xi) = 1.0d0
  end do
  do i = 1, size(points)
""",
)


@pytest.mark.parametrize(
    ("source", "checked"),
    [(PUT, []), (PUT_AFTER, [[["points(i) % xi"]]])],
    ids=["beside the write", "in a nest of its own"],
)
def test_an_element_passed_to_a_helper_is_no_read(tmp_path, source, checked):
    # No check would find two points that pass one cell: the nest that passes
    # it stays on the host.
    prepared = prepare_source(tmp_path, source, "walls::fill")
    assert [
        [requirement["indices"] for requirement in entry["region"]["injective"]]
        for entry in read_entries(tmp_path)
    ] == checked
    (rejected,) = prepared["selection"]["rejected"]
    assert "WAW possible loop-carried conflict" in rejected["reason"]


# Each point writes its cell, and a helper that takes the whole array writes
# another cell.
SCATTER = """module walls
implicit none
type point
  integer :: xi, yi
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
pure subroutine scatter(f, k, value)
  real(8), intent(inout) :: f(:)
  integer, intent(in) :: k
  real(8), intent(in) :: value
  f(k) = value
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = 1.0d0
    call scatter(v, points(i)%yi, dble(i))
  end do
end subroutine
end module
"""


def test_a_tuple_that_only_a_helper_writes_through_stays_unchecked(tmp_path):
    # The check covers the tuples of the nest's own statements: the nest stays
    # on the host.
    prepared = prepare_source(tmp_path, SCATTER, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "WAW possible loop-carried conflict" in rejected["reason"]


# A point without a neighbour on the left, which has 0 there, reads no cell.
GUARDED = """module walls
implicit none
type point
  integer :: xi, left
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    if (points(i)%left > 0) then
      v(points(i)%xi) = v(points(i)%left)
    else
      v(points(i)%xi) = 0
    end if
  end do
end subroutine
end module
"""


def test_a_read_is_checked_in_the_iterations_that_reach_it(tmp_path):
    # A point that reads no cell may name none.
    prepare_source(tmp_path, GUARDED, "walls::fill")
    (entry,) = read_entries(tmp_path)
    (read,) = [
        requirement
        for requirement in entry["region"]["injective"]
        if requirement.get("read_only")
    ]
    assert read["where"] == "((points(i) % left > 0))"


# Each point writes its cell and reads another, through a value that the nest
# changes before the read.
CHANGING = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
contains
pure subroutine shift(k)
  integer, intent(inout) :: k
  k = k + 3
end subroutine
pure integer function flag_of(i)
  integer, intent(in) :: i
  flag_of = points(i)%flag
end function
subroutine fill()
  integer :: i, j, k
  do i = 1, size(points)
{body}  end do
end subroutine
end module
"""

# What the nest changes before the read, and how: then it reads 3 cells on from
# left, where a check before the nest would not look.
CHANGES = {
    "the index field": """\
    points(i)%left = points(i)%left + 3
    v(points(i)%xi) = v(points(i)%left) + 1.0d0
""",
    "the index field by a CALL": """\
    call shift(points(i)%left)
    v(points(i)%xi) = v(points(i)%left) + 1.0d0
""",
    "the field of the read's condition": """\
    points(i)%flag = 1
    if (points(i)%flag > 0) then
      w(i) = v(points(i)%left + 3)
    end if
    v(points(i)%xi) = 1.0d0
""",
    "the field of the read's loop": """\
    points(i)%flag = points(i)%flag + 1
    do j = 1, points(i)%flag
      v(points(i)%xi) = v(points(i)%left + 3 * j) + 1.0d0
    end do
""",
    "the field that a function of the read reads": """\
    points(i)%flag = points(i)%flag + 3
    v(points(i)%xi) = v(points(i)%left + flag_of(i)) + 1.0d0
""",
}

# What else the nest may change before it reads, checked at preparation only.
OTHER_CHANGES = {
    "the index field of the write": """\
    points(i)%xi = points(i)%left
    v(points(i)%xi) = v(points(i)%left) + 1.0d0
""",
    "a forwarded scalar by a CALL": """\
    k = points(i)%left
    call shift(k)
    v(points(i)%xi) = v(k) + 1.0d0
""",
    "the variable of an inner loop": """\
    do j = 1, 3
      w(i) = j
    end do
    v(points(i)%xi) = v(points(i)%left + j) + 1.0d0
""",
}


@pytest.mark.parametrize(
    "body",
    [*CHANGES.values(), *OTHER_CHANGES.values()],
    ids=[*CHANGES, *OTHER_CHANGES],
)
def test_a_nest_that_changes_what_its_check_reads_stays_on_the_host(
    tmp_path, body
):
    # The check before the nest would see the values from before it.
    prepared = prepare_source(
        tmp_path, CHANGING.format(body=body), "walls::fill"
    )
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


# Each point reads 3 cells on from its left, through a private array that it
# sets.
PRIVATE_INDEX = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
contains
subroutine fill()
  integer :: i
  integer :: idx(1)
  idx = 1
  do i = 1, size(points)
    idx(1) = points(i)%left + 3
    v(points(i)%xi) = v(idx(1)) + 1.0d0
  end do
end subroutine
end module
"""


def test_a_read_through_a_private_array_stays_on_the_host(tmp_path):
    # The check would read the host's copy of the array, which the nest does
    # not set.
    prepared = prepare_source(tmp_path, PRIVATE_INDEX, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


# Each point reads its left moved by an offset.
OFFSET = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type config
  integer :: off
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
integer, allocatable :: offs(:)
{declaration}
contains
pure integer function offset_of(i)
  integer, intent(in) :: i
  offset_of = offs(i)
end function
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = v(points(i)%left + {value}) + 1.0d0
  end do
end subroutine
end module
"""

# Each point writes as many cells after its own as a bound says, and reads as
# many after its left.
REACH = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
integer, allocatable :: steps(:), reaches(:)
{declaration}
contains
pure integer function reach_of(i)
  integer, intent(in) :: i
  reach_of = reaches(i)
end function
subroutine fill()
  integer :: i, j
  do i = 1, size(points)
    do j = 1, {value}
      v(points(i)%xi + j) = v(points(i)%left + j) + 1.0d0
    end do
  end do
end subroutine
end module
"""


class Unkeyed(NamedTuple):
    """
    A value that a check reads but whose change it does not notice, and how a
    program changes it between two calls.
    """

    # The declaration of what the value reads, where the module has none.
    declaration: str

    # As the nest writes it.
    value: str

    # The statements that set what it reads before the first call and between
    # the calls.
    before: str
    between: str


# Offsets that the program makes 0, then 1.
UNKEYED_OFFSETS = {
    "an element passed as a value": Unkeyed(
        "integer :: offsets(2)", "offsets(1)", "offsets = 0", "offsets(1) = 1"
    ),
    "a real scalar": Unkeyed(
        "real(8) :: moved", "nint(moved)", "moved = 0", "moved = 1"
    ),
    "a logical scalar": Unkeyed(
        "logical :: moved",
        "merge(1, 0, moved)",
        "moved = .false.",
        "moved = .true.",
    ),
    "a component of a structure": Unkeyed(
        "type(config) :: cfg", "cfg%off", "cfg%off = 0", "cfg%off = 1"
    ),
    "a function in the subscript": Unkeyed(
        "", "offset_of(i)", "offs = 0", "offs = 1"
    ),
}

# Bounds that the program makes 1, then 4.
UNKEYED_REACHES = {
    "the size of another array": Unkeyed(
        "", "size(steps)", "steps = [1]", "steps = [1, 2, 3, 4]"
    ),
    "a real bound": Unkeyed(
        "real(8) :: reach", "nint(reach)", "reach = 1", "reach = 4"
    ),
    "a function in the bound": Unkeyed(
        "", "reach_of(i)", "reaches = 1", "reaches = 4"
    ),
}


@pytest.mark.parametrize(
    "source",
    [
        *(
            OFFSET.format(declaration=item.declaration, value=item.value)
            for item in UNKEYED_OFFSETS.values()
        ),
        *(
            REACH.format(declaration=item.declaration, value=item.value)
            for item in UNKEYED_REACHES.values()
        ),
    ],
    ids=[*UNKEYED_OFFSETS, *UNKEYED_REACHES],
)
def test_a_read_through_what_the_check_does_not_key_stays_on_the_host(
    tmp_path, source
):
    # The check reads the value on the host and keeps its answer while the
    # value changes.
    prepared = prepare_source(tmp_path, source, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


@pytest.mark.parametrize(
    ("declaration", "value"),
    [
        ("integer :: off", "off"),
        ("real(8), parameter :: half = 0.5d0", "nint(half) - 1"),
        ("", "abs(points(i)%flag)"),
    ],
    ids=["an integer scalar", "a real constant", "an intrinsic of a field"],
)
def test_a_read_through_what_the_check_keys_is_checked(
    tmp_path, declaration, value
):
    prepare_source(
        tmp_path,
        OFFSET.format(declaration=declaration, value=value),
        "walls::fill",
    )
    (entry,) = read_entries(tmp_path)
    assert any(
        requirement.get("read_only")
        for requirement in entry["region"]["injective"]
    )


# Each point reads its left where the flag that a value chooses is set.
FLAGGED = """module walls
implicit none
type point
  integer :: xi, left
  integer :: flags(2)
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
{declaration}
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    if (points(i)%flags({value}) == 1) then
      v(points(i)%xi) = v(points(i)%left) + 1.0d0
    end if
  end do
end subroutine
end module
"""

# Choices of the flag that the program makes 1, then 2, and that no check keys.
UNKEYED_FLAGS = {
    "a real scalar in a condition": Unkeyed(
        declaration="real(8) :: pick",
        value="nint(pick)",
        before="pick = 1",
        between="pick = 2",
    ),
    "an element passed as a value in a condition": Unkeyed(
        declaration="integer :: which(1)",
        value="which(1)",
        before="which = 1",
        between="which = 2",
    ),
}

# The same for choices that the check keys.
KEYED_FLAGS = {
    "an integer scalar in a condition": Unkeyed(
        declaration="integer :: chosen",
        value="chosen",
        before="chosen = 1",
        between="chosen = 2",
    ),
    "an element of an array in a condition": Unkeyed(
        declaration="integer, allocatable :: which(:)",
        value="which(i)",
        before="allocate(which(n))\nwhich = 1",
        between="which = 2",
    ),
}


@pytest.mark.parametrize(
    "unkeyed", UNKEYED_FLAGS.values(), ids=list(UNKEYED_FLAGS)
)
def test_a_read_under_a_condition_that_the_check_does_not_key_stays_on_the_host(
    tmp_path, unkeyed
):
    prepared = prepare_source(
        tmp_path,
        FLAGGED.format(declaration=unkeyed.declaration, value=unkeyed.value),
        "walls::fill",
    )
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


@pytest.mark.parametrize(
    ("keyed", "values", "resource"),
    [
        (KEYED_FLAGS["an integer scalar in a condition"], ["chosen"], None),
        (
            KEYED_FLAGS["an element of an array in a condition"],
            [],
            "walls::which",
        ),
    ],
    ids=list(KEYED_FLAGS),
)
def test_what_a_condition_of_a_read_reads_is_keyed_like_its_subscripts(
    tmp_path, keyed, values, resource
):
    prepare_source(
        tmp_path,
        FLAGGED.format(declaration=keyed.declaration, value=keyed.value),
        "walls::fill",
    )
    (entry,) = read_entries(tmp_path)
    requirements = entry["region"]["injective"]
    assert [requirement["values"] for requirement in requirements] == [
        values,
        values,
    ]
    assert all(
        resource is None or resource in requirement["index_resources"]
        for requirement in requirements
    )


# Each point reads its left moved by an offset, a REAL that a BLOCK construct
# declares under the name of an integer outside it.
SHADOWED = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
integer, allocatable :: offs(:)
real(8) :: moved
{in_module}contains
subroutine fill()
  integer :: i
{in_routine}  block
    real(8) :: k
    k = moved
    do i = 1, size(points)
      v(points(i)%xi) = v(points(i)%left + nint(k)) + 1.0d0
    end do
  end block
end subroutine
end module
"""

# Where the integer of the same name is declared.
SHADOWS = {
    "an integer of the routine": SHADOWED.format(
        in_module="", in_routine="  integer :: k\n"
    ),
    "an integer of the module": SHADOWED.format(
        in_module="integer :: k\n", in_routine=""
    ),
}


@pytest.mark.parametrize("source", SHADOWS.values(), ids=list(SHADOWS))
def test_a_read_through_a_name_that_a_construct_declares_stays_on_the_host(
    tmp_path, source
):
    # In the routine's scope the name is an integer, which the check would key
    # by a value that is not the one it reads.
    prepared = prepare_source(tmp_path, source, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


# The first nest moves each read 3 cells on, and the second reads.
CHANGED_BEFORE = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    points(i)%left = points(i)%left + 3
  end do
  do i = 1, size(points)
    v(points(i)%xi) = v(points(i)%left) + 1.0d0
  end do
end subroutine
end module
"""

# The same with the first nest in a routine of its own.
CHANGED_ELSEWHERE = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
contains
subroutine shift()
  integer :: i
  do i = 1, size(points)
    points(i)%left = points(i)%left + 3
  end do
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = v(points(i)%left) + 1.0d0
  end do
end subroutine
end module
"""


# The first routine moves each read 3 cells on and the second reads, one of them
# through a dummy argument.
MOVED = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable :: points(:)
integer, allocatable :: xis(:), lefts(:)
real(8), allocatable :: v(:)
contains
{routines}end module
"""


class Moved(NamedTuple):
    """The two routines, and the statements that call each of them once."""

    routines: str
    calls: str


# The shape of which host code misses what the mover's entry wrote (see
# ``MOVED_AT_RUN_TIME`` of the run-time tests).
FIELD_OF_MOVED = "through a field of the mover's dummy argument"

# By what the mover's dummy argument stands for, where the reader names the
# module's arrays.
MOVED_BY_DUMMY = {
    "through the mover's dummy argument": Moved(
        dedent("""\
            subroutine shift(moved)
              integer, intent(inout) :: moved(:)
              integer :: i
              do i = 1, size(moved)
                moved(i) = moved(i) + 3
              end do
            end subroutine
            subroutine fill()
              integer :: i
              do i = 1, size(xis)
                v(xis(i)) = v(lefts(i)) + 1.0d0
              end do
            end subroutine
            """),
        dedent("""\
            call shift(lefts)
            call fill()"""),
    ),
    FIELD_OF_MOVED: Moved(
        dedent("""\
            subroutine shift(moved)
              type(point), intent(inout) :: moved(:)
              integer :: i
              do i = 1, size(moved)
                moved(i)%left = moved(i)%left + 3
              end do
            end subroutine
            subroutine fill()
              integer :: i
              do i = 1, size(points)
                v(points(i)%xi) = v(points(i)%left) + 1.0d0
              end do
            end subroutine
            """),
        dedent("""\
            call shift(points)
            call fill()"""),
    ),
}

# The same where the reader reads its index values from dummy arguments.
READ_BY_DUMMY = {
    "through the reader's dummy arguments": Moved(
        dedent("""\
            subroutine shift()
              integer :: i
              do i = 1, size(lefts)
                lefts(i) = lefts(i) + 3
              end do
            end subroutine
            subroutine fill(cells, sources)
              integer, intent(in) :: cells(:), sources(:)
              integer :: i
              do i = 1, size(cells)
                v(cells(i)) = v(sources(i)) + 1.0d0
              end do
            end subroutine
            """),
        dedent("""\
            call shift()
            call fill(xis, lefts)"""),
    ),
    "through fields of both routines' dummy arguments": Moved(
        dedent("""\
            subroutine shift(moved)
              type(point), intent(inout) :: moved(:)
              integer :: i
              do i = 1, size(moved)
                moved(i)%left = moved(i)%left + 3
              end do
            end subroutine
            subroutine fill(ends)
              type(point), intent(in) :: ends(:)
              integer :: i
              do i = 1, size(ends)
                v(ends(i)%xi) = v(ends(i)%left) + 1.0d0
              end do
            end subroutine
            """),
        dedent("""\
            call shift(points)
            call fill(points)"""),
    ),
}

MOVED_THROUGH = {**MOVED_BY_DUMMY, **READ_BY_DUMMY}


@pytest.mark.parametrize(
    ("source", "routines"),
    [
        (CHANGED_BEFORE, ("walls::fill",)),
        (CHANGED_ELSEWHERE, ("walls::shift", "walls::fill")),
        *(
            (
                MOVED.format(routines=item.routines),
                ("walls::shift", "walls::fill"),
            )
            for item in MOVED_THROUGH.values()
        ),
    ],
    ids=["in the routine", "in another routine", *MOVED_THROUGH],
)
def test_a_nest_that_moves_the_reads_of_another_keeps_it_on_the_host(
    tmp_path, source, routines
):
    # The check keeps its answer while host code leaves the index values alone,
    # so it would miss a nest that moves them on the device.
    prepared = prepare_source(tmp_path, source, *routines)
    assert [
        entry["region"]["injective"] for entry in read_entries(tmp_path)
    ] == [[]]
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


@pytest.mark.parametrize(
    "moved", MOVED_BY_DUMMY.values(), ids=list(MOVED_BY_DUMMY)
)
def test_a_nest_whose_reads_no_entry_moves_keeps_them(tmp_path, moved):
    # The routine that moves the reads is host code, whose change the check
    # notices.
    prepare_source(
        tmp_path, MOVED.format(routines=moved.routines), "walls::fill"
    )
    (entry,) = read_entries(tmp_path)
    assert any(
        requirement.get("read_only")
        for requirement in entry["region"]["injective"]
    )


# The first routine moves each read 3 cells on through a pointer, and the
# second reads.
POINTED = """module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable, target :: points(:)
type(point), pointer :: ends(:) => null()
integer, allocatable :: xis(:)
integer, allocatable, target :: lefts(:)
integer, pointer :: moved(:) => null()
real(8), allocatable :: v(:)
contains
{routines}end module
"""

# The shape whose reader runs on the host whatever its check keeps (see
# ``POINTED_AT_RUN_TIME`` of the run-time tests).
FIELD_OF_TARGET = "a field of an array with the TARGET attribute"

# By what the reader reads its index values from.
POINTED_AT = {
    "an array with the TARGET attribute": Moved(
        dedent("""\
            subroutine shift()
              integer :: i
              do i = 1, size(moved)
                moved(i) = moved(i) + 3
              end do
            end subroutine
            subroutine fill()
              integer :: i
              do i = 1, size(xis)
                v(xis(i)) = v(lefts(i)) + 1.0d0
              end do
            end subroutine
            """),
        dedent("""\
            moved => lefts
            call shift()
            call fill()"""),
    ),
    FIELD_OF_TARGET: Moved(
        dedent("""\
            subroutine shift()
              integer :: i
              do i = 1, size(ends)
                ends(i)%left = ends(i)%left + 3
              end do
            end subroutine
            subroutine fill()
              integer :: i
              do i = 1, size(points)
                v(points(i)%xi) = v(points(i)%left) + 1.0d0
              end do
            end subroutine
            """),
        dedent("""\
            ends => points
            call shift()
            call fill()"""),
    ),
    "a dummy argument": Moved(
        dedent("""\
            subroutine shift()
              integer :: i
              do i = 1, size(moved)
                moved(i) = moved(i) + 3
              end do
            end subroutine
            subroutine fill(cells, sources)
              integer, intent(in) :: cells(:), sources(:)
              integer :: i
              do i = 1, size(cells)
                v(cells(i)) = v(sources(i)) + 1.0d0
              end do
            end subroutine
            """),
        dedent("""\
            moved => lefts
            call shift()
            call fill(xis, lefts)"""),
    ),
}


@pytest.mark.parametrize("pointed", POINTED_AT.values(), ids=list(POINTED_AT))
def test_a_read_through_what_a_pointer_may_change_stays_on_the_host(
    tmp_path, pointed
):
    # No host access announces a change through a pointer, so the check would
    # keep its answer and the device its copy of the index values.
    prepared = prepare_source(
        tmp_path, POINTED.format(routines=pointed.routines), "walls::fill"
    )
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


# Each point loops over cells from its own, as many as its flag says.
INNER_BOUND = CHANGING.format(
    body="""\
    k = points(i)%flag + 1
    do j = 1, k
      v(points(i)%xi + j) = v(points(i)%left + j) + 1.0d0
    end do
"""
)


# Each point reads and writes the cells of the point that its count names, and
# clears its count.
PICKED = """module walls
implicit none
integer, allocatable :: cells(:), lefts(:), counts(:)
real(8), allocatable :: v(:)
contains
subroutine fill()
  integer :: i, j, k
  do i = 1, size(counts)
    k = counts(i)
    counts(i) = 0
    do j = 1, 2
      v(cells(k) + j) = v(lefts(k) + j) + 1.0d0
    end do
  end do
end subroutine
end module
"""


# The same, with the scalar set by a routine that the outer loop calls.
PICKED_BY_CALL = """module walls
implicit none
integer, allocatable :: cells(:), lefts(:), counts(:)
real(8), allocatable :: v(:)
integer :: k
contains
subroutine pick(i)
  integer, intent(in) :: i
  k = counts(i)
end subroutine
subroutine fill()
  integer :: i, j
  do i = 1, size(counts)
    call pick(i)
    do j = 1, 2
      v(cells(k) + j) = v(lefts(k) + j) + 1.0d0
    end do
  end do
end subroutine
end module
"""

# The host runs the steps: each notes its number and fills the cells.
STEPPED = """module walls
implicit none
type point
  integer :: xi, left
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
integer :: count, last
contains
subroutine note(step)
  integer, intent(in) :: step
  last = step
end subroutine
subroutine fill(steps)
  integer, intent(in) :: steps
  integer :: i, step
  do step = 1, steps
    call note(step)
    do i = 1, {bound}
      v(points(i)%xi) = v(points(i)%left) + 1.0d0
    end do
  end do
end subroutine
end module
"""


@pytest.mark.parametrize(
    "source",
    [INNER_BOUND, PICKED, PICKED_BY_CALL, STEPPED.format(bound="count")],
    ids=[
        "a bound that the nest sets",
        "a scalar that the outer loop sets",
        "a scalar that a routine the outer loop calls sets",
        "a scalar that a routine the outer loop calls may set",
    ],
)
def test_a_check_that_would_run_at_every_point_stays_on_the_host(
    tmp_path, source
):
    # The nest that the points loop over cannot be checked before it runs.
    # Its inner loop alone would be an entry whose check runs again at every
    # point.
    prepared = prepare_source(tmp_path, source, "walls::fill")
    assert prepared["selection"]["entries"] == 0


def test_a_nest_in_a_loop_whose_check_reads_no_scalar_is_checked(tmp_path):
    # Nothing that the steps set makes the check run again.
    prepare_source(
        tmp_path, STEPPED.format(bound="size(points)"), "walls::fill"
    )
    (entry,) = read_entries(tmp_path)
    assert any(
        requirement.get("read_only")
        for requirement in entry["region"]["injective"]
    )
