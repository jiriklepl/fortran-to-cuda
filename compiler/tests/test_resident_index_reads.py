"""
A nest that writes an array through index values and reads it through others
is an entry whose call checks that no read meets the write of another
iteration.
"""

import json
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    read_compiler_reports,
    require_fortran,
)

# Each point writes its cell from the cells of its neighbours.
FILL = dedent("""\
    module walls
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
    """)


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


def list_read_checked_tuples(tmp_path):
    """
    List the checked tuples that the nests of the one entry only read.
    """
    (entry,) = read_entries(tmp_path)
    return [
        item
        for item in entry["entry_nests"]["checked_tuples"]
        if item.get("read_only")
    ]


def test_a_nest_that_reads_beside_its_index_writes_checks_the_reads_too(
    tmp_path,
):
    prepared = prepare_source(tmp_path, FILL, "walls::fill")
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)

    # The tuples that the nest only reads are checked tuples marked so.
    (entry,) = read_entries(tmp_path)
    assert [
        (item["indices"], item.get("read_only", False))
        for item in entry["entry_nests"]["checked_tuples"]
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


def test_a_tuple_read_in_a_helper_is_checked(tmp_path):
    # The check follows the helper's read into the caller's terms.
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
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)
    reads = list_read_checked_tuples(tmp_path)
    assert len(reads) == 2
    assert any("points(i) % left" in item["indices"][0] for item in reads)
    assert any(item["indices"] == ["points(i) % right"] for item in reads)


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
PASSES = dedent("""\
    module passes
    implicit none
    integer, allocatable :: cell(:)
    real(8), allocatable :: a(:), b(:), v(:)
    contains
    subroutine twopass()
      integer :: i
    {nests}end subroutine
    end module
    """)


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

    # A nest that does not write the array has no checked tuple: the check
    # covers only the tuple that writes.
    (entry,) = read_entries(tmp_path)
    assert [
        item["indices"] for item in entry["entry_nests"]["checked_tuples"]
    ] == [["cell(i)"]]

    # Joined, the read would meet the writes of other iterations, which nothing
    # checked: the nests stay two regions.
    (report,) = read_compiler_reports(prepared)
    assert len(report["scoped"]["region_execution"]) == 2


# The first nest reads beside its writes; the second only reads, through other
# index values.
FILL_AND_READ = dedent("""\
    module walls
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
    """)


def test_nests_whose_reads_are_not_all_checked_are_entries_of_their_own(
    tmp_path,
):
    # A check of the first nest's reads would leave out the second's: each nest
    # is an entry, and only the first one's reads are checked.
    prepared = prepare_source(tmp_path, FILL_AND_READ, "walls::fill")
    assert [
        (
            len(entry["entry_nests"]["source_loop_spans"]),
            [
                (item["indices"], item.get("read_only", False))
                for item in entry["entry_nests"]["checked_tuples"]
            ],
        )
        for entry in read_entries(tmp_path)
    ] == [
        (1, [(["points(i) % xi"], False), (["points(i) % left"], True)]),
        (1, []),
    ]
    assert all(
        len(report["scoped"]["region_execution"]) == 1
        for report in read_compiler_reports(prepared)
    )


# Each point writes its cell, and a helper writes another cell by Copy-back.
PUT = dedent("""\
    module walls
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
    """)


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
        [item["indices"] for item in entry["entry_nests"]["checked_tuples"]]
        for entry in read_entries(tmp_path)
    ] == checked
    (rejected,) = prepared["selection"]["rejected"]
    assert "WAW possible loop-carried conflict" in rejected["reason"]


# Each point writes its cell, and a helper that takes the whole array writes
# another cell.
SCATTER = dedent("""\
    module walls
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
    """)


def test_a_tuple_that_only_a_helper_writes_through_stays_unchecked(tmp_path):
    # The check covers the tuples of the nest's own statements: the nest stays
    # on the host.
    prepared = prepare_source(tmp_path, SCATTER, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "WAW possible loop-carried conflict" in rejected["reason"]


# A point without a neighbour on the left, which has 0 there, reads no cell.
GUARDED = dedent("""\
    module walls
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
    """)


def test_a_read_is_checked_in_the_iterations_that_reach_it(tmp_path):
    # A point that reads no cell may name none.
    prepare_source(tmp_path, GUARDED, "walls::fill")
    (read,) = list_read_checked_tuples(tmp_path)
    assert read["guards"] == [["points(i) % left > 0"]]


# Each point writes its cell and reads another, through a value that the nest
# changes before the read.
CHANGING = dedent("""\
    module walls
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
    """)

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


# Each point sets a scalar that has the name of a field, and names a cell by
# it.
NAMESAKE = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, left
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:), w(:)
    contains
    subroutine fill()
      integer :: i, left, xi
      do i = 1, size(points)
    {body}  end do
    end subroutine
    end module
    """)

# The statements of the point, and a tuple of their check that names the field.
NAMESAKES = {
    "in a read": (
        """\
    left = points(i)%left
    v(points(i)%xi) = v(left) + v(points(i)%left + 1)
""",
        ("v", ["points(i) % left + 1"]),
    ),
    "in a write": (
        """\
    xi = points(i)%xi
    w(xi) = 1.0d0
    v(points(i)%xi) = 2.0d0
""",
        ("v", ["points(i) % xi"]),
    ),
}


@pytest.mark.parametrize(
    ("body", "named"), NAMESAKES.values(), ids=list(NAMESAKES)
)
def test_a_field_of_the_name_of_a_forwarded_scalar_stays_in_the_check(
    tmp_path, body, named
):
    # The scalar stands for its value in the check, and the field for itself.
    prepare_source(tmp_path, NAMESAKE.format(body=body), "walls::fill")
    (entry,) = read_entries(tmp_path)
    assert named in [
        (item["array"], item["indices"])
        for item in entry["entry_nests"]["checked_tuples"]
    ]


# Each point halves its left into a scalar, and reads the cell that twice the
# scalar names.
HALVED = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, left
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:)
    real(8), parameter :: half = 0.5d0
    contains
    subroutine fill()
      integer :: i, k
      do i = 1, size(points)
        k = points(i)%left * half
        v(points(i)%xi) = v(2 * k) + 1.0d0
      end do
    end subroutine
    end module
    """)


def test_a_forwarded_scalar_is_checked_as_its_assignment_converts_it(tmp_path):
    # The value is a REAL, of which the integer scalar keeps the whole part.
    prepare_source(tmp_path, HALVED, "walls::fill")
    (read,) = list_read_checked_tuples(tmp_path)
    assert read["indices"] == ["2 * int(points(i) % left * half, kind(k))"]


# Each point reads 3 cells on from its left, through a private array that it
# sets.
PRIVATE_INDEX = dedent("""\
    module walls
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
    """)


def test_a_read_through_a_private_array_stays_on_the_host(tmp_path):
    # The check would read the host's copy of the array, which the nest does
    # not set.
    prepared = prepare_source(tmp_path, PRIVATE_INDEX, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


# Each point reads its left moved by an offset.
OFFSET = dedent("""\
    module walls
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
    """)

# Each point writes as many cells after its own as a bound says, and reads as
# many after its left.
REACH = dedent("""\
    module walls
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
    """)


class Varied(NamedTuple):
    """
    A value that a check reads, and how a program changes what it reads between
    two calls.
    """

    # The declaration of what the value reads, where the module has none.
    declaration: str

    # As the nest writes it.
    value: str

    # The statements that set what it reads before the first call and between
    # the calls.
    before: str
    between: str

    def write_into(self, module: str) -> str:
        """Write the module with the value and its declaration."""
        return module.format(declaration=self.declaration, value=self.value)


# Offsets that the program makes 0, then 1, and that no check keys.
UNKEYED_OFFSETS = {
    "a real scalar": Varied(
        declaration="real(8) :: moved",
        value="nint(moved)",
        before="moved = 0",
        between="moved = 1",
    ),
    "a logical scalar": Varied(
        declaration="logical :: moved",
        value="merge(1, 0, moved)",
        before="moved = .false.",
        between="moved = .true.",
    ),
    "a component of a structure": Varied(
        declaration="type(config) :: cfg",
        value="cfg%off",
        before="cfg%off = 0",
        between="cfg%off = 1",
    ),
    "a function in the subscript": Varied(
        declaration="",
        value="offset_of(i)",
        before="offs = 0",
        between="offs = 1",
    ),
}

# Bounds that the program makes 1, then 4, and that no check keys.
UNKEYED_REACHES = {
    "the size of another array": Varied(
        declaration="",
        value="size(steps)",
        before="steps = [1]",
        between="steps = [1, 2, 3, 4]",
    ),
    "a real bound": Varied(
        declaration="real(8) :: reach",
        value="nint(reach)",
        before="reach = 1",
        between="reach = 4",
    ),
    "a function in the bound": Varied(
        declaration="",
        value="reach_of(i)",
        before="reaches = 1",
        between="reaches = 4",
    ),
}

# Each point reads its left where the flag that a value chooses is set.
FLAGGED = dedent("""\
    module walls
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
    """)

# Choices of the flag that the program makes 1, then 2, and that no check keys.
UNKEYED_FLAGS = {
    "a real component of a structure in a condition": Varied(
        declaration=dedent("""\
            type choice
              real(8) :: pick
            end type
            type(choice) :: chosen"""),
        value="nint(chosen%pick)",
        before="chosen%pick = 1",
        between="chosen%pick = 2",
    ),
}

# The same for choices that the check keys.
KEYED_FLAGS = {
    "an integer scalar in a condition": Varied(
        declaration="integer :: chosen",
        value="chosen",
        before="chosen = 1",
        between="chosen = 2",
    ),
    "an element of an array in a condition": Varied(
        declaration="integer, allocatable :: which(:)",
        value="which(i)",
        before="allocate(which(n))\nwhich = 1",
        between="which = 2",
    ),
    "an element passed as a value in a condition": Varied(
        declaration="integer :: which(1)",
        value="which(1)",
        before="which = 1",
        between="which = 2",
    ),
    "a real scalar in a condition": Varied(
        declaration="real(8) :: pick",
        value="nint(pick)",
        before="pick = 1",
        between="pick = 2",
    ),
    "a component of a structure in a condition": Varied(
        declaration=dedent("""\
            type choice
              integer :: pick
            end type
            type(choice) :: chosen"""),
        value="chosen%pick",
        before="chosen%pick = 1",
        between="chosen%pick = 2",
    ),
    "the size of an allocatable array in a condition": Varied(
        declaration="integer, allocatable :: picks(:)",
        value="size(picks)",
        before="allocate(picks(1))",
        between=dedent("""\
            deallocate(picks)
            allocate(picks(2))"""),
    ),
}

# The values that no check keys, by the module that reads them.
UNKEYED = {
    OFFSET: UNKEYED_OFFSETS,
    REACH: UNKEYED_REACHES,
    FLAGGED: UNKEYED_FLAGS,
}


@pytest.mark.parametrize(
    ("module", "unkeyed"),
    [
        (module, unkeyed)
        for module, table in UNKEYED.items()
        for unkeyed in table.values()
    ],
    ids=[name for table in UNKEYED.values() for name in table],
)
def test_a_read_through_what_the_check_does_not_key_stays_on_the_host(
    tmp_path, module, unkeyed
):
    # The check reads the value on the host and keeps its answer while the
    # value changes.
    prepared = prepare_source(
        tmp_path, unkeyed.write_into(module), "walls::fill"
    )
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


@pytest.mark.parametrize(
    ("declaration", "value"),
    [
        ("integer :: off", "off"),
        ("real(8), parameter :: half = 0.5d0", "nint(half) - 1"),
        ("", "abs(points(i)%flag)"),
        ("integer :: offsets(2)", "offsets(1)"),
    ],
    ids=[
        "an integer scalar",
        "a real constant",
        "an intrinsic of a field",
        "an element passed as a value",
    ],
)
def test_a_read_through_what_the_check_keys_is_checked(
    tmp_path, declaration, value
):
    prepare_source(
        tmp_path,
        OFFSET.format(declaration=declaration, value=value),
        "walls::fill",
    )
    assert list_read_checked_tuples(tmp_path)


# What the check of the read keys for each of those choices: the scalars, and
# the arrays and fields.
KEYS_OF_FLAGS = {
    "an integer scalar in a condition": (
        ["chosen"],
        ["walls::points%flags", "walls::points%left"],
    ),
    "an element of an array in a condition": (
        [],
        ["walls::points%flags", "walls::points%left", "walls::which"],
    ),
    "an element passed as a value in a condition": (
        ["which(1)"],
        ["walls::points%flags", "walls::points%left", "walls::which"],
    ),
    "a real scalar in a condition": (
        ["transfer(pick, 0_c_int64_t)"],
        ["walls::points%flags", "walls::points%left"],
    ),
    "a component of a structure in a condition": (
        ["chosen % pick"],
        ["walls::points%flags", "walls::points%left"],
    ),
    "the size of an allocatable array in a condition": (
        ["SIZE(picks)"],
        ["walls::points%flags", "walls::points%left"],
    ),
}


@pytest.mark.parametrize("name", KEYED_FLAGS)
def test_what_a_condition_of_a_read_reads_is_keyed_like_its_subscripts(
    tmp_path, name
):
    prepare_source(
        tmp_path, KEYED_FLAGS[name].write_into(FLAGGED), "walls::fill"
    )
    (read,) = list_read_checked_tuples(tmp_path)
    assert (read["values"], read["index_resources"]) == KEYS_OF_FLAGS[name]


# Each point reads its left, and adds to its cell of another array where the
# flag that a value chooses is set.
BESIDE = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, left, wi
      integer :: flags(2)
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:), w(:)
    {declaration}
    contains
    subroutine fill()
      integer :: i
      do i = 1, size(points)
        if (points(i)%flags({value}) == 1) then
          w(points(i)%wi) = w(points(i)%wi) + 1.0d0
        end if
        v(points(i)%xi) = v(points(i)%left) + 1.0d0
      end do
    end subroutine
    end module
    """)

# What the check of the other array keys for each choice of ``KEYED_FLAGS``.
KEYS_BESIDE = {
    "an integer scalar in a condition": (
        ["chosen"],
        ["walls::points%flags", "walls::points%wi"],
    ),
    "an element of an array in a condition": (
        [],
        ["walls::points%flags", "walls::points%wi", "walls::which"],
    ),
    "an element passed as a value in a condition": (
        ["which(1)"],
        ["walls::points%flags", "walls::points%wi", "walls::which"],
    ),
    "a real scalar in a condition": (
        ["transfer(pick, 0_c_int64_t)"],
        ["walls::points%flags", "walls::points%wi"],
    ),
    "a component of a structure in a condition": (
        ["chosen % pick"],
        ["walls::points%flags", "walls::points%wi"],
    ),
    "the size of an allocatable array in a condition": (
        ["SIZE(picks)"],
        ["walls::points%flags", "walls::points%wi"],
    ),
}


@pytest.mark.parametrize("name", KEYED_FLAGS)
def test_what_the_check_of_an_array_beside_a_read_reads_is_keyed_too(
    tmp_path, name
):
    # Only the check of the read lets the nest run, so the array beside it
    # keeps to the rules for reads.
    prepare_source(
        tmp_path, KEYED_FLAGS[name].write_into(BESIDE), "walls::fill"
    )
    (entry,) = read_entries(tmp_path)
    (beside,) = [
        item
        for item in entry["entry_nests"]["checked_tuples"]
        if item["array"] == "w"
    ]
    assert (beside["values"], beside["index_resources"]) == KEYS_BESIDE[name]
    assert list_read_checked_tuples(tmp_path)


@pytest.mark.parametrize(
    "unkeyed", UNKEYED_FLAGS.values(), ids=list(UNKEYED_FLAGS)
)
def test_a_write_beside_a_read_through_what_no_check_keys_stays_on_the_host(
    tmp_path, unkeyed
):
    prepared = prepare_source(
        tmp_path, unkeyed.write_into(BESIDE), "walls::fill"
    )
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


# Each point reads its left moved by an offset, a REAL that a BLOCK construct
# declares under the name of an integer outside it.
SHADOWED = dedent("""\
    module walls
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
    """)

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
CHANGED_BEFORE = dedent("""\
    module walls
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
    """)

# The same with the first nest in a routine of its own.
CHANGED_ELSEWHERE = dedent("""\
    module walls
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
    """)


# The first routine moves each read 3 cells on and the second reads, one or both
# of them through dummy arguments.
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
    "through a field of the mover's dummy argument": Moved(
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
            for item in MOVED_BY_DUMMY.values()
        ),
    ],
    ids=["in the routine", "in another routine", *MOVED_BY_DUMMY],
)
def test_a_nest_whose_reads_another_entry_moves_keeps_them(
    tmp_path, source, routines
):
    # The check runs again after the runtime accepts the other entry's write
    # to the index values, whatever name it writes them by.
    prepared = prepare_source(tmp_path, source, *routines)
    assert prepared["selection"]["entries"] == 2
    assert [
        item["array"]
        for entry in read_entries(tmp_path)
        for item in entry["entry_nests"]["checked_tuples"]
        if item.get("read_only")
    ] == ["v"]


@pytest.mark.parametrize(
    "moved", MOVED_BY_DUMMY.values(), ids=list(MOVED_BY_DUMMY)
)
def test_a_nest_whose_reads_no_entry_moves_keeps_them(tmp_path, moved):
    # The routine that moves the reads is host code, whose change the check
    # notices.
    prepare_source(
        tmp_path, MOVED.format(routines=moved.routines), "walls::fill"
    )
    assert list_read_checked_tuples(tmp_path)


# The first routine gives each two points one cell of another array, and the
# second adds to those cells beside its reads.
PAIRED = dedent("""\
    module walls
    implicit none
    integer, allocatable :: xis(:), lefts(:), cells(:)
    real(8), allocatable :: v(:), w(:)
    contains
    subroutine pair()
      integer :: i
      do i = 1, size(cells)
        cells(i) = (i + 1) / 2 + 2
      end do
    end subroutine
    subroutine fill()
      integer :: i
      do i = 1, size(xis)
        w(cells(i)) = w(cells(i)) + 1.0d0
        v(xis(i)) = v(lefts(i)) + 1.0d0
      end do
    end subroutine
    end module
    """)


def test_a_nest_whose_writes_beside_reads_another_entry_moves_keeps_them(
    tmp_path,
):
    # The check of the array beside the reads runs again with theirs.
    prepared = prepare_source(tmp_path, PAIRED, "walls::pair", "walls::fill")
    assert prepared["selection"]["entries"] == 2
    assert sorted(
        (item["array"], bool(item.get("read_only")))
        for entry in read_entries(tmp_path)
        for item in entry["entry_nests"]["checked_tuples"]
    ) == [("v", False), ("v", True), ("w", False)]


def test_a_nest_whose_writes_beside_its_reads_no_entry_moves_keeps_them(
    tmp_path,
):
    # The routine that pairs the points is host code, whose change the check
    # notices.
    prepare_source(tmp_path, PAIRED, "walls::fill")
    assert list_read_checked_tuples(tmp_path)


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
    # No host access announces a change through a pointer, so no write version
    # moves: the check would keep its answer and the device its copy of the
    # index values.
    prepared = prepare_source(
        tmp_path, POINTED.format(routines=pointed.routines), "walls::fill"
    )
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "possible loop-carried conflict" in rejected["reason"]


@pytest.mark.parametrize(
    "moved", READ_BY_DUMMY.values(), ids=list(READ_BY_DUMMY)
)
def test_read_through_dummy_argument_stays_on_host(tmp_path, moved):
    # The actual argument may be what a pointer is associated with.
    prepared = prepare_source(
        tmp_path,
        MOVED.format(routines=moved.routines),
        "walls::shift",
        "walls::fill",
    )
    assert [
        entry["entry_nests"]["checked_tuples"]
        for entry in read_entries(tmp_path)
    ] == [[]]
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
PICKED = dedent("""\
    module walls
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
    """)


# The same, with the scalar set by a routine that the outer loop calls.
PICKED_BY_CALL = dedent("""\
    module walls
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
    """)

# The host runs the steps: each notes its number and fills the cells.
STEPPED = dedent("""\
    module walls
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
    """)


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
    assert list_read_checked_tuples(tmp_path)


# A caller's loop sets the module scalar before every call to `inner`.
CALLER_LOOP = dedent("""\
    module walls
    implicit none
    integer, allocatable :: cells(:), lefts(:), cnt(:)
    real(8), allocatable :: v(:)
    integer :: k
    contains
    subroutine inner()
      integer :: j
      do j = 1, 2
        v(cells(k) + j) = v(lefts(k) + j) + 1.0d0
      end do
    end subroutine
    subroutine fill()
      integer :: i
      do i = 1, size(cnt)
        k = cnt(i)
        call inner()
      end do
    end subroutine
    end module
    """)

# A selected outer routine calls a followed routine that calls `inner` in a
# loop.
FOLLOWED_CALLER_LOOP = dedent("""\
    module walls
    implicit none
    integer, allocatable :: cells(:), lefts(:), cnt(:)
    real(8), allocatable :: v(:)
    integer :: k
    contains
    subroutine inner()
      integer :: j
      do j = 1, 2
        v(cells(k) + j) = v(lefts(k) + j) + 1.0d0
      end do
    end subroutine
    subroutine mid()
      integer :: i
      do i = 1, size(cnt)
        k = cnt(i)
        call inner()
      end do
    end subroutine
    subroutine outer()
      call mid()
    end subroutine
    end module
    """)

# A caller's loop calls `inner` through another routine.
TRANSITIVE_CALLER_LOOP = dedent("""\
    module walls
    implicit none
    integer, allocatable :: cells(:), lefts(:), cnt(:)
    real(8), allocatable :: v(:)
    integer :: k
    contains
    subroutine inner()
      integer :: j
      do j = 1, 2
        v(cells(k) + j) = v(lefts(k) + j) + 1.0d0
      end do
    end subroutine
    subroutine bridge()
      call inner()
    end subroutine
    subroutine fill()
      integer :: i
      do i = 1, size(cnt)
        k = cnt(i)
        call bridge()
      end do
    end subroutine
    end module
    """)

# A caller's loop calls `inner`, whose check reads no scalar variable.
CALLER_LOOP_NO_SCALAR = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, left
    end type
    type(point), allocatable :: points(:)
    integer, allocatable :: cnt(:)
    real(8), allocatable :: v(:)
    integer :: k
    contains
    subroutine inner()
      integer :: i
      do i = 1, size(points)
        v(points(i)%xi) = v(points(i)%left) + 1.0d0
      end do
    end subroutine
    subroutine fill()
      integer :: i
      do i = 1, size(cnt)
        k = cnt(i)
        call inner()
      end do
    end subroutine
    end module
    """)

# A caller's loop sets the scalar read by a write-only check in `inner`.
CALLER_LOOP_WRITE_ONLY = dedent("""\
    module walls
    implicit none
    integer, allocatable :: cells(:), cnt(:)
    real(8), allocatable :: v(:)
    integer :: k
    contains
    subroutine inner()
      integer :: j
      do j = 1, 2
        v(cells(k) + j) = v(cells(k) + j) + 1.0d0
      end do
    end subroutine
    subroutine fill()
      integer :: i
      do i = 1, size(cnt)
        k = cnt(i)
        call inner()
      end do
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("source", "routines"),
    [
        (CALLER_LOOP, ("walls::inner", "walls::fill")),
        (FOLLOWED_CALLER_LOOP, ("walls::outer", "walls::inner")),
        (TRANSITIVE_CALLER_LOOP, ("walls::inner", "walls::fill")),
    ],
    ids=[
        "selected caller loop",
        "followed caller loop",
        "transitive caller loop",
    ],
)
def test_check_reading_scalar_in_caller_loop_stays_on_host(
    tmp_path, source, routines
):
    prepared = prepare_source(tmp_path, source, *routines)
    assert prepared["selection"]["entries"] == 0
    (rejected,) = [
        item
        for item in prepared["selection"]["rejected"]
        if item["procedure"] == "walls::inner"
    ]
    assert "possible loop-carried conflict" in rejected["reason"]


def test_write_only_check_in_caller_loop_is_kept(tmp_path):
    prepared = prepare_source(
        tmp_path, CALLER_LOOP_WRITE_ONLY, "walls::inner", "walls::fill"
    )
    assert prepared["selection"]["entries"] == 1
    (entry,) = read_entries(tmp_path)
    assert entry["entry_nests"]["procedure"] == "walls::inner"
    assert [
        (item["indices"], item.get("read_only", False))
        for item in entry["entry_nests"]["checked_tuples"]
    ] == [(["cells(k) + j"], False)]


def test_nest_in_caller_loop_reading_no_scalar_is_checked(tmp_path):
    prepare_source(
        tmp_path, CALLER_LOOP_NO_SCALAR, "walls::inner", "walls::fill"
    )
    assert list_read_checked_tuples(tmp_path)


# Each point reads its neighbours in an inner loop, one loop deeper than its
# write.
DEEPER_READ = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi
    end type
    type(point), allocatable :: points(:)
    integer, allocatable :: nb(:,:)
    real(8), allocatable :: v(:)
    contains
    subroutine fill()
      integer :: i, j
      real(8) :: s
      do i = 1, size(points)
        s = 0
        do j = 1, 2
          s = s + v(nb(j, i))
        end do
        v(points(i)%xi) = 0.5d0 * s
      end do
    end subroutine
    end module
    """)

# The deeper read stands inside an IF guard inside the writing loop.
DEEPER_READ_GUARDED = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, flag
    end type
    type(point), allocatable :: points(:)
    integer, allocatable :: nb(:,:)
    real(8), allocatable :: v(:)
    contains
    subroutine fill()
      integer :: i, j
      real(8) :: s
      do i = 1, size(points)
        s = 0
        if (points(i)%flag > 0) then
          do j = 1, 2
            s = s + v(nb(j, i))
          end do
        end if
        v(points(i)%xi) = 0.5d0 * s
      end do
    end subroutine
    end module
    """)

# The read stands two loops deeper than the write.
TWO_LOOPS_DEEPER_READ = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi
    end type
    type(point), allocatable :: points(:)
    integer, allocatable :: nb(:,:,:)
    real(8), allocatable :: v(:)
    contains
    subroutine fill()
      integer :: i, j, k
      real(8) :: s
      do i = 1, size(points)
        s = 0
        do j = 1, 2
          do k = 1, 2
            s = s + v(nb(k, j, i))
          end do
        end do
        v(points(i)%xi) = 0.25d0 * s
      end do
    end subroutine
    end module
    """)


def test_read_one_loop_deeper_than_write_is_checked_and_numbered(tmp_path):
    prepared = prepare_source(tmp_path, DEEPER_READ, "walls::fill")
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)

    (entry,) = read_entries(tmp_path)
    assert [
        (item["indices"], len(item["loops"]), item.get("read_only", False))
        for item in entry["entry_nests"]["checked_tuples"]
    ] == [
        (["nb(j, i)"], 2, True),
        (["points(i) % xi"], 1, False),
    ]

    # Iteration count increments in the outer write loop before the inner loop.
    text = (tmp_path / "prepared/sources/work.f90").read_text()
    read_block = text[text.index("fort_seen_1(nb(j, i))") - 240 :]
    assert "fort_count = fort_count + 1" in read_block
    assert read_block.index("fort_count = fort_count + 1") < read_block.index(
        "DO j = 1, 2"
    )
    assert (
        "else if (fort_seen_1(nb(j, i)) /= 0 .and. "
        "fort_seen_1(nb(j, i)) /= fort_count) then"
    ) in text


def test_deeper_read_under_outer_guard_counts_before_guard(tmp_path):
    prepared = prepare_source(tmp_path, DEEPER_READ_GUARDED, "walls::fill")
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)

    text = (tmp_path / "prepared/sources/work.f90").read_text()
    read_start = text.index("fort_seen_1(nb(j, i))")
    window = text[read_start - 300 : read_start]
    assert window.index("fort_count = fort_count + 1") < window.index(
        "if (points(i) % flag > 0) then"
    )


def test_read_two_loops_deeper_than_write_is_checked(tmp_path):
    prepared = prepare_source(tmp_path, TWO_LOOPS_DEEPER_READ, "walls::fill")
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)

    (entry,) = read_entries(tmp_path)
    assert [
        (item["indices"], len(item["loops"]), item.get("read_only", False))
        for item in entry["entry_nests"]["checked_tuples"]
    ] == [
        (["nb(k, j, i)"], 3, True),
        (["points(i) % xi"], 1, False),
    ]


# A helper reads `v` through an index array inside its own loop.
HELPER_LOOP = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi
    end type
    type(point), allocatable :: points(:)
    integer, allocatable :: nb(:,:)
    real(8), allocatable :: v(:)
    contains
    pure real(8) function interp(f, nbr, idx)
      real(8), intent(in) :: f(:)
      integer, intent(in) :: nbr(:,:), idx
      integer :: j
      interp = 0.0d0
      do j = 1, 2
        interp = interp + f(nbr(j, idx))
      end do
    end function
    subroutine fill()
      integer :: i
      do i = 1, size(points)
        v(points(i)%xi) = 0.5d0 * interp(v, nb, i)
      end do
    end subroutine
    end module
    """)

# Nested helpers where the inner helper declares a non-1 lower bound.
HELPER_NESTED_LOWER = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, left
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:)
    contains
    pure real(8) function read_at(u, k, lb) result(val)
      integer, intent(in) :: k, lb
      real(8), intent(in) :: u(lb:)
      val = u(k)
    end function
    pure real(8) function near(f, k) result(val)
      real(8), intent(in) :: f(-1:)
      integer, intent(in) :: k
      val = read_at(f, k, -1)
    end function
    subroutine fill()
      integer :: i
      do i = 1, size(points)
        v(points(i)%xi) = near(v, points(i)%left) + 1.0d0
      end do
    end subroutine
    end module
    """)

# Helper read under both a caller IF guard and a helper IF guard.
HELPER_GUARDED = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, left, flag
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:)
    contains
    pure real(8) function maybe_read(f, k)
      real(8), intent(in) :: f(:)
      integer, intent(in) :: k
      maybe_read = 0.0d0
      if (k > 0) then
        maybe_read = f(k)
      end if
    end function
    subroutine fill()
      integer :: i
      do i = 1, size(points)
        if (points(i)%flag > 0) then
          v(points(i)%xi) = maybe_read(v, points(i)%left)
        else
          v(points(i)%xi) = 0.0d0
        end if
      end do
    end subroutine
    end module
    """)

# Uncheckable helper reads: each must keep the nest on the host even when a
# direct read is also present.
HELPER_UNCHECKABLE = {
    "computed local scalar": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function bad(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          integer :: m
          m = k
          m = m + 1
          bad = f(m)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = bad(v, points(i)%left) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "non-indexed read": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function near(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          near = f(k)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = near(v, i) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "early return": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function bad(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          bad = 0.0d0
          if (k <= 0) return
          bad = f(k)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = bad(v, points(i)%left) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "unkeyed scalar": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        real(8) :: shift
        contains
        pure real(8) function bad(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          bad = f(k + nint(shift))
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = bad(v, points(i)%left) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "array section actual": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function near(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          near = f(k)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = near(v(2:), points(i)%left) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "forwarded real scalar": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function bad(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          real(8) :: scale
          scale = 0.5d0
          bad = 0.0d0
          if (scale > 0.0d0) bad = f(k)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = bad(v, points(i)%left) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "forwarded logical scalar": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function bad(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          logical :: ok
          ok = k > 0
          bad = 0.0d0
          if (ok) bad = f(k)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = bad(v, points(i)%left) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "modified value scalar dummy": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function bad(f, k)
          real(8), intent(in) :: f(:)
          integer, value :: k
          k = k + 1
          bad = f(k)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = bad(v, points(i)%left) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "derived component in helper": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function bad(f, p)
          real(8), intent(in) :: f(:)
          type(point), intent(in) :: p
          bad = f(p%left)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = bad(v, points(i)) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "outer return before nested helper": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        contains
        pure real(8) function inner_read(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          inner_read = f(k)
        end function
        pure real(8) function outer_guard(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          outer_guard = 0.0d0
          if (k <= 0) return
          outer_guard = inner_read(f, k)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            v(points(i)%xi) = outer_guard(v, points(i)%left) &
                + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
    "module scalar modified by caller": dedent("""\
        module walls
        implicit none
        type point
          integer :: xi, left, right
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: v(:)
        integer :: offset
        contains
        pure real(8) function bad(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          bad = f(k + offset)
        end function
        subroutine fill()
          integer :: i
          do i = 1, size(points)
            offset = 1
            v(points(i)%xi) = bad(v, points(i)%left) + v(points(i)%right)
          end do
        end subroutine
        end module
        """),
}


def test_helper_with_inner_loop_is_checked_with_iterator(tmp_path):
    prepared = prepare_source(tmp_path, HELPER_LOOP, "walls::fill")
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)

    (read,) = list_read_checked_tuples(tmp_path)
    assert len(read["loops"]) == 2
    assert read.get("iterators")
    iterator = read["iterators"][0]["name"]

    text = (tmp_path / "prepared/sources/work.f90").read_text()
    assert f"integer :: {iterator}" in text
    assert f"DO {iterator} = 1, 2" in text
    read_start = text.index(f"DO {iterator} = 1, 2")
    window = text[read_start - 160 : read_start + 40]
    assert window.index("fort_count = fort_count + 1") < window.index(
        f"DO {iterator} = 1, 2"
    )


def test_nested_helper_with_lower_bound_is_checked(tmp_path):
    prepared = prepare_source(tmp_path, HELPER_NESTED_LOWER, "walls::fill")
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)

    (read,) = list_read_checked_tuples(tmp_path)
    assert "points(i) % left" in read["indices"][0]
    assert "- (- 1)" in read["indices"][0]
    assert "lbound(v, 1)" in read["indices"][0]


def test_helper_read_keeps_caller_and_helper_guards(tmp_path):
    prepared = prepare_source(tmp_path, HELPER_GUARDED, "walls::fill")
    selection = prepared["selection"]
    assert (selection["entries"], selection["nests"]) == (1, 1)

    (read,) = list_read_checked_tuples(tmp_path)
    assert read["guards"] == [["points(i) % flag > 0", "points(i) % left > 0"]]


@pytest.mark.parametrize(
    "source", HELPER_UNCHECKABLE.values(), ids=list(HELPER_UNCHECKABLE)
)
def test_uncheckable_helper_read_keeps_nest_on_host(tmp_path, source):
    prepared = prepare_source(tmp_path, source, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["reason"]
