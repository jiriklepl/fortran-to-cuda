"""
Array assignments outside loops are written as the nests they stand for.
"""

import subprocess
from textwrap import dedent

import pytest

from compiler.resident.array_statements import lower_array_statements
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import find_fortran_compiler

HEAD = """module work
  implicit none
  integer :: n
  real(8), allocatable :: total(:,:), other(:,:)
  real(8), pointer :: view(:,:)
contains
  subroutine step(a, b, w, list)
    real(8), intent(inout) :: a(:,:)
    real(8), dimension(0:,0:), intent(in) :: b
    real(8), intent(in) :: w
    integer, intent(in) :: list(:)
    integer :: j
"""
TAIL = """  end subroutine
end module
"""


def lower_statement(statement):
    text, records = lower_array_statements(
        HEAD + "    " + statement + "\n" + TAIL, ["work::step"]
    )
    body = text.split("    integer :: j\n", 1)[1].split("  end subroutine", 1)[
        0
    ]
    return body, records


def test_whole_array_statement_becomes_nest_over_assigned_array():
    body, records = lower_statement("a = a + b * w")
    assert records == [
        {
            "procedure": "work::step",
            "line": 13,
            "lowered": True,
            "tag": "fort_arr1_",
            "arrays": ["a", "b"],
            "text": "a = a + b * w",
        }
    ]

    # One loop per dimension, the last outermost; the other array is read at the
    # same position of its own bounds.
    assert body == (
        """\
    integer :: fort_arr1_1, fort_arr1_2
    do fort_arr1_2 = lbound(a,2), ubound(a,2)
      do fort_arr1_1 = lbound(a,1), ubound(a,1)
        a(fort_arr1_1, fort_arr1_2) = a(fort_arr1_1, fort_arr1_2) + b(fort_arr1_1 - (lbound(a,1)) + &
          (lbound(b,1)), fort_arr1_2 - (lbound(a,2)) + (lbound(b,2))) * w
      end do
    end do
"""
    )


def prepare_assignment(tmp_path, bounds):
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")

    source = tmp_path / "work.f90"
    source.write_text(
        dedent(f"""\
        module work
          implicit none
        contains
          subroutine run(a, n, m)
            integer, intent(in) :: n, m
            real(8), intent(inout) :: a({bounds})
            a = 2 * a + 1
          end subroutine
        end module
        """)
    )
    project = ResidentProject((source,), Selection(("work::run",)))
    return prepare(project, tmp_path / "prepared", fortran=fortran)


@pytest.mark.parametrize("bounds", ["2*n", "0:2*n", "max(2*n,m)", "m"])
def test_assignment_with_explicit_bounds_becomes_entry(tmp_path, bounds):
    prepared = prepare_assignment(tmp_path, bounds)
    row = prepared["selection"]
    assert (row["entries"], row["nests"]) == (1, 1)
    text = (tmp_path / "prepared" / "sources" / "work.f90").read_text()
    assert "do fort_arr1_1 = lbound(a,1), ubound(a,1)" in text
    assert "a(fort_arr1_1) = 2 * a(fort_arr1_1) + 1" in text


@pytest.mark.parametrize("bounds", ["n,*", "n,0:*"])
def test_assignment_to_assumed_size_array_stays_on_host(tmp_path, bounds):
    prepared = prepare_assignment(tmp_path, bounds)
    assert prepared["selection"]["nests"] == 0
    assert (
        prepared["array_statements"][0]["reason"] == "a has no declared extent"
    )


def test_sections_run_over_their_own_bounds_and_scalar_subscripts_stay():
    body, _records = lower_statement(
        "a(2:n, j) = sqrt(b(1:n-1, j)) + a(2:n, j) - max(b(0, 0), w)"
    )
    assert body == (
        """\
    integer :: fort_arr1_1
    do fort_arr1_1 = 2, n
      a(fort_arr1_1, j) = SQRT(b(fort_arr1_1 - (2) + (1), j)) + a(fort_arr1_1, j) - MAX(b(0, 0), w)
    end do
"""
    )

    # A step is the loop's step; a section with another step is read at the
    # matching element.
    body, _records = lower_statement("a(n:1:-1, 1) = b(1:2*n:2, 1)")
    assert "do fort_arr1_1 = n, 1, - 1\n" in body
    assert (
        "a(fort_arr1_1, 1) = b((1) + ((fort_arr1_1 - (n)) / (- 1)) * (2), 1)\n"
        in body
    )

    # A scalar on the right is assigned to every element.
    body, _records = lower_statement("total = 0")
    assert "do fort_arr1_2 = lbound(total,2), ubound(total,2)" in body
    assert "total(fort_arr1_1, fort_arr1_2) = 0\n" in body


def test_one_line_if_keeps_its_condition_around_nest():
    body, _records = lower_statement("if (w > 0) a(:, 1) = b(:, 1)")
    assert body == (
        """\
    integer :: fort_arr1_1
    if (w > 0) then
      do fort_arr1_1 = lbound(a,1), ubound(a,1)
        a(fort_arr1_1, 1) = b(fort_arr1_1 - (lbound(a,1)) + (lbound(b,1)), 1)
      end do
    end if
"""
    )


def test_where_statement_asks_its_mask_of_each_element():
    body, records = lower_statement(
        "where (b(1:2, :) > w) a(3:4, :) = 2 * a(3:4, :)"
    )
    assert "arrays" in records[0]
    assert records[0]["arrays"] == ["a", "b"]
    assert body == (
        """\
    integer :: fort_arr1_1, fort_arr1_2
    do fort_arr1_2 = lbound(a,2), ubound(a,2)
      do fort_arr1_1 = 3, 4
        if (b(fort_arr1_1 - (3) + (1), fort_arr1_2 - (lbound(a,2)) + (lbound(b,2))) > w) a(fort_arr1_1, &
          fort_arr1_2) = 2 * a(fort_arr1_1, fort_arr1_2)
      end do
    end do
"""
    )

    # An allocatable array keeps its shape under a mask: none is given anew.
    assert lower_statement("where (total > 0) total = other")[1][0].get(
        "lowered"
    )


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        # The statement evaluates its right-hand side first; a nest would read
        # what it has just assigned.
        (
            "a(2:n:2, 1) = a(1:n-1:2, 1)",
            "it reads other elements of a than it assigns",
        ),
        (
            "a = view",
            "view is a pointer and may share storage with another array",
        ),
        (
            "view = 0",
            "view is a pointer and may share storage with another array",
        ),
        (
            "total = total(n:1:-1, :)",
            "it reads other elements of total than it assigns",
        ),
        (
            "a = scale * b",
            "scale is not declared in the project's sources with all its attributes",
        ),
        ("a(:, 1) = a(list, 1)", "an array is used as a subscript: list"),
        (
            "a = spread(w, 1, n)",
            "the intrinsic spread is not applied element by element",
        ),
        (
            "a(:, 1) = b(:, 1); j = 1",
            "it is labelled or shares its line with another statement",
        ),
        # The mask is evaluated before any element is assigned.
        (
            "where (a(1:n-1, 1) > 0) a(2:n, 1) = 0",
            "it reads other elements of a than it assigns",
        ),
    ],
)
def test_statement_that_nest_would_not_repeat_exactly_stays(statement, reason):
    body, records = lower_statement(statement)
    assert body == "    " + statement + "\n"
    assert records == [
        {"procedure": "work::step", "line": 13, "reason": reason}
    ]


def test_copy_between_sections_of_one_array_is_nest_where_they_share_no_element():
    # The layers at one side of a field, copied to the ghost layers at the
    # other: the statement reads all of them first, and a nest reads what it has
    # not assigned as long as the two sections are apart.
    body, records = lower_statement("a(1:2, j:n) = a(n-1:n, j:n) * w")
    assert records == [
        {
            "procedure": "work::step",
            "line": 13,
            "lowered": True,
            "tag": "fort_arr1_",
            "arrays": ["a"],
            "text": "a(1 : 2, j : n) = a(n - 1 : n, j : n) * w",
        }
    ]
    assert body == (
        """\
    integer :: fort_arr1_1, fort_arr1_2, fort_arr1_apart
    fort_arr1_apart = 0
    if (((2) < (n - 1) .or. (n) < (1))) fort_arr1_apart = 1
    if (fort_arr1_apart == 1) then
      do fort_arr1_2 = j, n
        do fort_arr1_1 = 1, 2
          a(fort_arr1_1, fort_arr1_2) = a(fort_arr1_1 - (1) + (n - 1), fort_arr1_2) * w
        end do
      end do
    else
      a(1:2, j:n) = a(n-1:n, j:n) * w
    end if
"""
    )

    # Each section that is read has to be apart; one at another place of a
    # dimension is, where the places differ.
    body, _records = lower_statement("a(:, 1) = a(:, n) + a(:, j)")
    assert "    if ((1 /= n) .and. (1 /= j)) fort_arr1_apart = 1\n" in body

    # Without a bound the section runs to the array's.
    body, _records = lower_statement("a(:2, 1) = a(n:, 1)")
    assert (
        "    if (((2) < (n) .or. ubound(a,1) < lbound(a,1))) fort_arr1_apart = 1\n"
        in body
    )


def test_such_copy_gives_what_statement_gives_where_sections_overlap_too(
    tmp_path,
):
    fortran = find_fortran_compiler()
    assert fortran is not None, "the test needs GNU Fortran"
    main = dedent("""\
        program main
          use work
          implicit none
          real(8) :: a(6,3), b(0:5,0:2)
          integer :: list(1), k, j
          do k = 2, 5
            n = k
            a = reshape([(real(j, 8), j = 1, 18)], [6, 3])
            call step(a, b, 2d0, list)
            print '(18f6.1)', a
          end do
        end program
        """)
    printed = []
    source = (
        HEAD
        + """\
    a(1:2, :) = a(n-1:n, :) * w
    a(2:n, 1) = a(1:n-1, 1)
"""
        + TAIL
    )
    for name, text in (
        ("before", source),
        ("after", lower_array_statements(source, ["work::step"])[0]),
    ):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "all.f90").write_text(text + main)
        subprocess.run(
            [fortran, "all.f90", "-o", "run"], cwd=directory, check=True
        )
        printed.append(
            subprocess.run(
                ["./run"],
                cwd=directory,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    assert "fort_arr2_apart" in text
    assert printed[0] == printed[1]
    assert len(set(printed[0].splitlines())) == 4


def test_allocatable_array_that_source_declares_with_its_bounds_keeps_its_shape():
    # Such an array was an automatic one: what a statement assigns to it as a
    # whole has its shape.
    source = HEAD + "    total = other * w\n" + TAIL
    assert "fort_arr1_fit" in lower_array_statements(source, ["work::step"])[0]
    assert (
        "fort_arr1_fit"
        in lower_array_statements(
            source, ["work::step"], shaped={("work::other", "total")}
        )[0]
    )
    text, records = lower_array_statements(
        source, ["work::step"], shaped={("work::step", "total")}
    )
    assert "arrays" in records[0]
    assert records[0]["arrays"] == ["other", "total"]
    assert "fort_arr1_fit" not in text
    assert (
        "        total(fort_arr1_1, fort_arr1_2) = other(fort_arr1_1 - (lbound(total,1)) + (lbound(other,1)), &\n"
        "          fort_arr1_2 - (lbound(total,2)) + (lbound(other,2))) * w\n"
    ) in text


def test_allocatable_array_assigned_as_whole_is_nest_where_it_has_shape_it_gets():
    # Assigned as a whole, an allocatable array gets the shape of the right-hand
    # side, allocated anew where it has another or none.
    # The nest runs where it is allocated with that shape; the statement as it
    # stands elsewhere.
    body, records = lower_statement("total = other * w")
    assert records == [
        {
            "procedure": "work::step",
            "line": 13,
            "lowered": True,
            "tag": "fort_arr1_",
            "arrays": ["other", "total"],
            "text": "total = other * w",
        }
    ]
    assert body == (
        """\
    integer :: fort_arr1_1, fort_arr1_2, fort_arr1_fit
    fort_arr1_fit = 0
    if (allocated(total)) then
      if (size(total,1) == size(other,1) .and. size(total,2) == size(other,2)) fort_arr1_fit = 1
    end if
    if (fort_arr1_fit == 1) then
      do fort_arr1_2 = lbound(total,2), ubound(total,2)
        do fort_arr1_1 = lbound(total,1), ubound(total,1)
          total(fort_arr1_1, fort_arr1_2) = other(fort_arr1_1 - (lbound(total,1)) + (lbound(other,1)), &
            fort_arr1_2 - (lbound(total,2)) + (lbound(other,2))) * w
        end do
      end do
    else
      total = other * w
    end if
"""
    )

    # A section has the extents its bounds give, and a one-line IF holds the
    # whole of it.
    body, records = lower_statement("if (w > 0) total = b(1:n, :)")
    assert (
        "      if (size(total,1) == max(0, (n) - (1) + 1) .and. size(total,2) == size(b,2)) fort_arr1_fit = 1\n"
        in body
    )
    assert body.startswith("""\
    integer :: fort_arr1_1, fort_arr1_2, fort_arr1_fit
    if (w > 0) then
""")
    assert body.endswith("""\
    else
        total = b(1 : n, :)
      end if
    end if
""")

    # Under a mask, or with itself on the right as a whole, the array keeps its
    # shape: no question is asked.
    assert (
        "fort_arr1_fit"
        not in lower_statement("where (total > 0) total = other")[0]
    )
    assert "fort_arr1_fit" not in lower_statement("total = total + other")[0]
    assert "fort_arr1_fit" not in lower_statement("total = 0")[0]

    # Where the statement runs only while the array is not allocated, it
    # allocates it every time: it stays.
    # lower_statement indents the first line of a statement, and only that one.
    for statement in (
        "if (.not. allocated(total)) total = other",
        """\
if (.not. (allocated(total) .or. w > 0)) then
      total = b(1:n, :)
    end if""",
        """\
if (w > 0) then
    else if (.not. allocated(total)) then
      total = other
    end if""",
    ):
        body, records = lower_statement(statement)
        assert body == "    " + statement + "\n"
        assert [record.get("reason") for record in records] == [
            "it may give total a new shape"
        ]


def test_routine_working_storage_is_ignored():
    # A small array that the routine declares for itself belongs to the host
    # statements around it.
    source = (
        HEAD.replace(
            "    integer :: j\n",
            """\
    integer :: j
    real(8) :: flux(6)
""",
        )
        + "    flux = 0\n"
        + TAIL
    )
    assert lower_array_statements(source, ["work::step"]) == (source, [])

    # One that outlives the call is storage like any other.
    saved = source.replace("real(8) :: flux(6)", "real(8), save :: flux(6)")
    text, records = lower_array_statements(saved, ["work::step"])
    assert "flux(fort_arr1_1) = 0" in text
    assert "lowered" in records[0]
    assert records[0]["lowered"]


def test_name_from_another_module_is_looked_up_where_it_is_declared():
    data = dedent("""\
        module store
          use sizes, only: count => n
          real(8), allocatable :: mean(:,:)
          real(8) :: weight
        end module
        """)
    sizes = dedent("""\
        module sizes
          integer :: n
          real(8) :: other(4)
        end module
        """)
    source = dedent("""\
        module work
          use store
        contains
          subroutine add(a)
            real(8), intent(in) :: a(:,:)
            mean = mean + a * weight
            mean(1:count, 1) = 0
            mean(:, 1) = other
          end subroutine
        end module
        """)
    text, records = lower_array_statements(
        data + source, ["work::add"], [sizes]
    )

    # mean and weight come from the module in the same file; count is n of a
    # module in another source.
    assert [record.get("lowered") for record in records[:2]] == [True, True]
    assert (
        "mean(fort_arr1_1, fort_arr1_2) = mean(fort_arr1_1, fort_arr1_2) + a("
        in text
    )
    assert "do fort_arr2_1 = 1, count\n" in text

    # The ONLY list of store does not pass other on, and nothing else declares
    # it here.
    assert "reason" in records[2]
    assert (
        records[2]["reason"]
        == "other is not declared in the project's sources with all its attributes"
    )

    # Without the other source the module that declares mean is still found, in
    # the same text.
    assert lower_array_statements(data + source, ["work::add"])[1][0].get(
        "lowered"
    )


def test_module_declarations_after_type_bindings_are_found():
    fields = dedent("""\
        module fields
          integer, parameter :: m = 4
          real(8) :: grid(m, m)
          type frame
            integer :: count = 0
          contains
            procedure :: next
          end type
          real(8) :: late(m, m)
        contains
          subroutine next(self)
            class(frame), intent(inout) :: self
            self%count = self%count + 1
          end subroutine
        end module
        """)
    source = dedent("""\
        module work
          use fields, only: grid, late
        contains
          subroutine step(a)
            real(8), intent(inout) :: a(:,:)
            a = grid
            a = late
          end subroutine
        end module
        """)

    # The CONTAINS of the type does not end the module's declarations: late is
    # declared after it.
    _text, records = lower_array_statements(source, ["work::step"], [fields])
    assert [record.get("lowered") for record in records] == [True, True]


def test_other_statements_and_routines_stay_unchanged():
    # A scalar assignment, an element, an assignment inside a loop (the front
    # end's), a field of a type.
    source = (
        HEAD
        + """\
    j = 1
    a(1, 1) = w
    do j = 1, n
      a(:, j) = b(:, j)
    end do
"""
        + TAIL
    )
    assert lower_array_statements(source, ["work::step"]) == (source, [])
    source = HEAD + "    a = 0\n" + TAIL
    assert lower_array_statements(source, ["work::other", "elsewhere::*"]) == (
        source,
        [],
    )


MASKED = dedent("""\
    module masked
      implicit none
      integer, parameter :: knd = kind(1.0d0)
      real(knd), allocatable :: p(:,:,:), z(:,:,:), phi(:,:,:), stages(:,:,:,:)
      logical :: saved(3) = .false.
    contains
      subroutine solve(stage)
        integer, intent(in) :: stage
        integer :: i, j, k
        p = z
        if (saved(stage)) phi = stages(:,:,:,stage)
        do k = 1, size(p, 3)
          do j = 1, size(p, 2)
            do i = 1, size(p, 1)
              p(i,j,k) = 2 * p(i,j,k)
            end do
          end do
        end do
      end subroutine
    end module
    """)


def test_assignment_that_may_allocate_its_array_anew_is_entry_where_shape_holds(
    tmp_path,
):
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")

    source = tmp_path / "masked.f90"
    source.write_text(MASKED)
    project = ResidentProject(
        sources=(source,), selection=Selection(("masked::solve",))
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    row = prepared["selection"]

    # Both statements are nests that compile, beside the routine's own.
    assert (row["entries"], row["nests"], row["rejected"]) == (3, 3, [])
    assert [
        record.get("lowered") for record in prepared["array_statements"]
    ] == [True, True]

    # Where the array gets a new shape, the statement runs as it stands: host
    # code there, and only there.
    assert [
        (finding["text"], finding["arrays"]) for finding in prepared["audit"]
    ] == [
        ("p = z", ["p", "z"]),
        ("phi = stages(:, :, :, stage)", ["phi", "stages"]),
    ]
