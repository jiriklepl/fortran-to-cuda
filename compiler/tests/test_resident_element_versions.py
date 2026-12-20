"""
A call that hands an element of an array of derived type to a routine calls a
version of the routine that takes the element's index.
"""

import json
import subprocess
from textwrap import dedent, indent

import pytest

from compiler.resident.helpers import prepare_helpers_across
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.ir_support import narrow
from compiler.tests.resident_application_support import require_fortran
from compiler.tests.source_paths import RESIDENT, resolve_source

# A helper reads fields of a point.
# The nest hands it each point in turn.
WALLS = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, yj, zk
      real(8) :: dist
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: u(:,:,:), w(:)
    contains
    pure function weighted(p, f) result(r)
      type(point), intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = p%dist * f(p%xi, p%yj, p%zk)
    end function

    subroutine sample()
      integer :: i
      do i = 1, size(points)
        w(i) = weighted(points(i), u)
      end do
    end subroutine
    end module
    """)

# The routines of the points in a module of their own, the first handing the
# point on to the second.
SHAPES_SOURCE = RESIDENT / "element_versions/shapes.f90"
SHAPES = SHAPES_SOURCE.read_text()

# The nest that calls them, in another source.
USER_SOURCE = RESIDENT / "element_versions/user.f90"
USER = USER_SOURCE.read_text()


def _prepare(tmp_path, texts, *selected):
    """
    Prepare the sources ``texts`` with the selection ``selected``, and list
    the records of the calls that hand elements.

    The records leave out the source, and the line, which is that of the
    source as the pass reads it.
    """
    sources = [
        resolve_source(source, tmp_path / name)
        for name, source in texts.items()
    ]
    prepared = prepare(
        ResidentProject(tuple(sources), Selection(selected)),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    records = [
        {
            key: value
            for key, value in record.items()
            if key not in {"source", "line"}
        }
        for record in prepared["helpers"]
        if "handed" in record
    ]
    return prepared, records


def test_call_that_hands_element_calls_version_that_takes_its_index(
    tmp_path,
):
    prepared, records = _prepare(
        tmp_path, {"walls.f90": WALLS}, "walls::sample"
    )
    assert (
        prepared["selection"]["entries"],
        prepared["selection"]["nests"],
    ) == (
        1,
        1,
    )
    assert records == [
        {
            "caller": "walls::sample",
            "callee": "walls::weighted",
            "handed": {"p": "points"},
            "version": "weighted_fort_1",
        }
    ]

    # The version reads the element where the routine reads the dummy.
    # Its fields are the element fields that the entry binds.
    text = (tmp_path / "prepared/sources/walls.f90").read_text()
    version = text[
        text.index("function weighted_fort_1") : text.index(
            "end function", text.index("function weighted_fort_1")
        )
    ]
    assert "  integer, value, intent(in) :: p\n" in version
    assert (
        "  r = points(p)%dist * f(points(p)%xi, points(p)%yj, points(p)%zk)\n"
        in version
    )
    assert "    w(i) = weighted_fort_1(i, u)\n" in text
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    assert {
        resource["name"]
        for resource in package[0]["entries"][0]["entry_nests"]["resources"]
    } >= {"points%dist", "points%xi", "points%yj", "points%zk"}


@pytest.mark.parametrize(
    "index",
    ["k", "k + 0_8", "low + int(k - low)", "max(k,1_8)", "int(k, kind=8)"],
)
def test_large_index_survives_both_rewrites(tmp_path, index):
    walls = dedent(f"""\
        module walls
        implicit none
        type point
          real(8) :: dist
        end type
        integer(8), parameter :: low = 3000000000_8
        type(point) :: points(low + 1:low + 3)
        real(8) :: w(3), u(1)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:)
          real(8) :: r
          r = p%dist * f(1)
        end function
        subroutine sample()
          integer(8) :: k
          do k = low + 1, low + 3
            w(k - low) = weighted(points({index}), u)
          end do
        end subroutine
        end module
        """)
    main = dedent("""\
        program check
        use walls
        implicit none
        integer :: n
        u = 1
        do n = 1, 3
          points(low + n) = point(real(n, 8))
        end do
        call sample()
        print '(3f8.1)', w
        end program
        """)
    rewritten, records = prepare_helpers_across(
        {"walls": walls}, ["walls::sample"]
    )
    _prepare(tmp_path, {"walls.f90": walls}, "walls::sample")
    prepared = (tmp_path / "prepared/sources/walls.f90").read_text()
    for stage, source in [("helpers", rewritten["walls"]), ("gpu", prepared)]:
        assert _run(
            tmp_path / stage, [source, main], ["-fcheck=bounds"]
        ).split() == ["1.0", "2.0", "3.0"]
    assert _list_reasons(records) == [
        "the index of points may not fit the default INTEGER kind"
    ]


def test_overloaded_size_is_not_proof_of_default_integer():
    modules = dedent("""\
        module extra
        interface size
          module procedure big
        end interface
        contains
        integer(8) function big(i)
          integer :: i
          big = 3000000000_8 + i
        end function
        end module
        module second
        interface size
          module procedure small
        end interface
        contains
        integer function small(x)
          real :: x
          small = int(x)
        end function
        end module
        """)
    walls = WALLS.replace(
        "implicit none", "use extra\nuse second\nimplicit none"
    ).replace("weighted(points(i),", "weighted(points(size(i)),")
    original = {"walls": modules + walls}
    rewritten, records = prepare_helpers_across(original, ["walls::sample"])
    assert rewritten == original
    assert _list_reasons(records) == [
        "the index of points may not fit the default INTEGER kind"
    ]


@pytest.mark.parametrize(
    "index",
    [
        "size(points) + 1 - i",
        "size(points, 1) + 1 - i",
        "abs(i)",
        "max(i,1)",
        "int(i)",
    ],
)
def test_default_integer_expression_keeps_version(tmp_path, index):
    shifted = WALLS.replace(
        "    w(i) = weighted(points(i), u)",
        f"    w(i) = weighted(points({index}), u)",
    )
    prepared, records = _prepare(
        tmp_path, {"walls.f90": shifted}, "walls::sample"
    )
    assert records[0]["version"] == "weighted_fort_1"
    assert (
        f"    w(i) = weighted_fort_1(int({index}), u)\n"
        in (tmp_path / "prepared/sources/walls.f90").read_text()
    )
    assert prepared["selection"]["entries"] == 1


# A routine that moves the index on while it reads the element it was handed.
STEPPED = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, yj, zk
      real(8) :: dist
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: w(:)
    integer, allocatable :: idx(:)
    contains
    pure subroutine step(p, n, r)
      type(point), intent(in) :: p
      integer, intent(inout) :: n
      real(8), intent(out) :: r
      n = n + 1
      r = p%dist
    end subroutine

    subroutine sample()
      integer :: i, k
      do i = 1, size(w)
        k = idx(i)
        call step(points(k), k, w(i))
      end do
    end subroutine
    end module
    """)

# The distances of the points are 1, 10, 100 and 1000.
STEPPED_MAIN = dedent("""\
    program check
    use walls
    implicit none
    integer :: n
    allocate(points(4), w(3), idx(3))
    do n = 1, 4
      points(n) = point(n, n, n, 10.0d0 ** (n - 1))
    end do
    idx = [1, 2, 3]
    call sample()
    print '(3f8.1)', w
    end program
    """)


def _run(directory, texts, flags=()):
    """
    Build the texts as one program, with the compiler's ``flags``, run it, and
    return what it prints.
    """
    directory.mkdir()
    (directory / "all.f90").write_text("".join(texts))
    built = subprocess.run(
        [require_fortran(), *flags, "all.f90", "-o", "run"],
        cwd=directory,
        check=False,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    return subprocess.run(
        ["./run"], cwd=directory, check=True, capture_output=True, text=True
    ).stdout


def _run_before_and_after(directory, original, rewritten, main, flags=()):
    """
    Build the sources before and after the pass, each with ``main`` as one
    program, run them, and return the words that each prints.

    ``flags`` go to the compiler.
    """
    return [
        _run(directory / "before", [*original, main], flags).split(),
        _run(directory / "after", [*rewritten, main], flags).split(),
    ]


def _list_reasons(records):
    """
    List why each call that hands elements stays, among the records that
    ``prepare_helpers_across`` returns.

    None stands for a call that calls a version.
    """
    return [
        record.get("reason")
        for _source, record in records
        if "handed" in record
    ]


def test_version_reads_element_of_call_where_routine_moves_index(
    tmp_path,
):
    texts, records = prepare_helpers_across(
        {"walls": STEPPED}, ["walls::sample"]
    )
    assert [record.get("version") for _source, record in records] == [
        "step_fort_1"
    ]

    # Each call reads the point that idx names, before the routine moves k on.
    printed = _run_before_and_after(
        tmp_path, [STEPPED], [texts["walls"]], STEPPED_MAIN
    )
    assert printed == [["1.0", "10.0", "100.0"]] * 2


@pytest.mark.parametrize(
    ("statement", "written"),
    [
        # The arguments go on over lines.
        (
            """\
    w(i) = weighted(points(i), &
                    u)
""",
            """\
    w(i) = weighted_fort_1(i, &
                    u)
""",
        ),
        # The element goes on over lines, the next one marked as continuing.
        (
            """\
    w(i) = weighted(points( &
      & i), u)
""",
            """\
    w(i) = weighted_fort_1(&
      & i, u)
""",
        ),
    ],
)
def test_call_that_goes_on_over_lines_calls_version(
    tmp_path, statement, written
):
    continued = WALLS.replace("    w(i) = weighted(points(i), u)\n", statement)
    prepared, records = _prepare(
        tmp_path, {"walls.f90": continued}, "walls::sample"
    )
    assert [record.get("version") for record in records] == ["weighted_fort_1"]
    assert written in (tmp_path / "prepared/sources/walls.f90").read_text()
    assert prepared["selection"]["entries"] == 1


# A routine that one statement calls inside another call of it.
NESTED = dedent("""\
    module walls
    implicit none
    type point
      real(8) :: dist
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: w(:)
    contains
    pure function scaled(p, x) result(r)
      type(point), intent(in) :: p
      real(8), intent(in) :: x
      real(8) :: r
      r = p%dist * x
    end function

    subroutine sample()
      integer :: i
      do i = 1, size(points)
        w(i) = scaled(points(i), scaled(points(i), 1d0))
      end do
    end subroutine
    end module
    """)

# The distances of the points are 1, 2 and 3.
NESTED_MAIN = dedent("""\
    program check
    use walls
    implicit none
    integer :: n
    allocate(points(3), w(3))
    do n = 1, 3
      points(n) = point(real(n, 8))
    end do
    call sample()
    print '(3f8.1)', w
    end program
    """)


def test_two_calls_handing_elements_in_one_statement_share_version():
    source = NESTED.replace(
        "scaled(points(i), scaled(points(i), 1d0))",
        "scaled(points(i), 1d0) + scaled(points(i), 2d0)",
    )
    texts, records = prepare_helpers_across(
        {"walls": source}, ["walls::sample"]
    )
    assert "scaled_fort_1(i, 1d0) + scaled_fort_1(i, 2d0)" in texts["walls"]
    assert [item.get("version") for _, item in records] == [
        "scaled_fort_1",
        "scaled_fort_1",
    ]


def test_nested_calls_handing_different_arrays_each_get_refusal():
    source = NESTED.replace("points(:)", "points(:), others(:)").replace(
        "scaled(points(i), 1d0)", "scaled(others(i), 1d0)"
    )
    texts, records = prepare_helpers_across(
        {"walls": source}, ["walls::sample"]
    )
    assert texts["walls"] == source
    assert [item.get("handed") for _, item in records] == [
        {"p": "points"},
        {"p": "others"},
    ]
    assert (
        _list_reasons(records)
        == ["one statement hands it different elements"] * 2
    )


def test_call_inside_another_call_of_its_routine_calls_version_too(
    tmp_path,
):
    texts, records = prepare_helpers_across(
        {"walls": NESTED}, ["walls::sample"]
    )
    assert [record.get("version") for _source, record in records] == [
        "scaled_fort_1",
        "scaled_fort_1",
    ]
    assert (
        "    w(i) = scaled_fort_1(i, scaled_fort_1(i, 1d0))\n" in texts["walls"]
    )

    printed = _run_before_and_after(
        tmp_path, [NESTED], [texts["walls"]], NESTED_MAIN
    )
    assert printed == [["1.0", "4.0", "9.0"]] * 2


def test_version_in_another_source_hands_element_on_to_version_of_its_own(
    tmp_path,
):
    prepared, records = _prepare(
        tmp_path,
        {"shapes.f90": SHAPES_SOURCE, "user.f90": USER_SOURCE},
        "user::sample",
    )
    assert (
        prepared["selection"]["entries"],
        prepared["selection"]["nests"],
    ) == (
        1,
        1,
    )
    assert sorted(
        (record["caller"], record["callee"], record["version"])
        for record in records
    ) == [
        ("shapes::weighted_fort_1", "shapes::sampled", "sampled_fort_1"),
        ("user::sample", "shapes::weighted", "weighted_fort_1"),
    ]

    # The module of the routine declares the version PUBLIC, and the caller
    # names it in a USE statement of its own.
    shapes = (tmp_path / "prepared/sources/shapes.f90").read_text()
    assert "public :: weighted_fort_1\n" in shapes
    assert "  r = points(p)%dist * sampled_fort_1(p, f)\n" in shapes
    assert (
        "  sampled_fort_1 = f(points(q)%xi, points(q)%yj, points(q)%zk)\n"
        in shapes
    )
    user = (tmp_path / "prepared/sources/user.f90").read_text()
    assert "use shapes, only: weighted_fort_1\n" in user
    assert "    w(i) = weighted_fort_1(i, u)\n" in user


def test_version_names_array_by_name_routine_sees_it_by(
    tmp_path,
):
    # The caller names the array, and the routine, by names of its own.
    user = dedent("""\
        module user
        implicit none
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        subroutine sample()
          use shapes, only: pts => points, interp => weighted
          integer :: i
          do i = 1, size(pts)
            w(i) = interp(pts(i), u)
          end do
        end subroutine
        end module
        """)
    prepared, records = _prepare(
        tmp_path,
        {"shapes.f90": SHAPES_SOURCE, "user.f90": user},
        "user::sample",
    )
    assert prepared["selection"]["entries"] == 1
    assert {
        "caller": "user::sample",
        "callee": "shapes::weighted",
        "handed": {"p": "pts"},
        "version": "weighted_fort_1",
    } in records
    shapes = (tmp_path / "prepared/sources/shapes.f90").read_text()
    assert "  r = points(p)%dist * sampled_fort_1(p, f)\n" in shapes
    assert (
        "    w(i) = weighted_fort_1(i, u)\n"
        in (tmp_path / "prepared/sources/user.f90").read_text()
    )


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # The routine may change the element.
        (
            "  type(point), intent(in) :: p\n",
            "  type(point), intent(inout) :: p\n",
            "p of walls::weighted is not only read",
        ),
        # The routine cannot name an array of the caller's own.
        (
            """\
  integer :: i
  do i = 1, size(points)
    w(i) = weighted(points(i), u)
""",
            """\
  integer :: i
  type(point) :: near(2)
  do i = 1, size(points)
    w(i) = weighted(near(1 + mod(i, 2)), u)
""",
            "near is no variable of a module",
        ),
        # The routine has a variable of that name of its own.
        (
            "  real(8) :: r\n",
            """\
  real(8) :: r
  real(8) :: points
""",
            "walls::weighted does not see walls::points",
        ),
        # A routine written inside it might name the dummy as its own.
        (
            """\
  r = p%dist * f(p%xi, p%yj, p%zk)
end function
""",
            dedent("""\
                  r = half(p%dist) * f(p%xi, p%yj, p%zk)
                contains
                  pure real(8) function half(x)
                    real(8), intent(in) :: x
                    half = x / 2
                  end function
                end function
                """),
            "walls::weighted has routines written inside it",
        ),
        # The name of the dummy is also the keyword of another routine's.
        (
            """\
  r = p%dist * f(p%xi, p%yj, p%zk)
end function
""",
            dedent("""\
                  r = twice(p=p) * f(p%xi, p%yj, p%zk)
                end function
                pure real(8) function twice(p)
                  type(point), intent(in) :: p
                  twice = 2 * p%dist
                end function
                """),
            "walls::weighted names the dummy as a keyword",
        ),
        # The statement hands it an object that is no element as well.
        (
            """\
  integer :: i
  do i = 1, size(points)
    w(i) = weighted(points(i), u)
""",
            """\
  integer :: i
  type(point) :: q
  q = points(1)
  do i = 1, size(points)
    w(i) = weighted(points(i), u) + weighted(q, u)
""",
            "a call of weighted hands p another argument",
        ),
        # A construct gives the array's name another meaning.
        (
            "  r = p%dist * f(p%xi, p%yj, p%zk)\n",
            """\
  associate (points => f)
    r = p%dist * points(p%xi, p%yj, p%zk)
  end associate
""",
            "walls::weighted rebinds points",
        ),
        (
            "  r = p%dist * f(p%xi, p%yj, p%zk)\n",
            """\
  associate (points &
             => f)
    r = p%dist * points(p%xi, p%yj, p%zk)
  end associate
""",
            "walls::weighted rebinds points",
        ),
        (
            "  r = p%dist * f(p%xi, p%yj, p%zk)\n",
            """\
  r = 0
  points: if (p%dist > 0) then
    r = p%dist * f(p%xi, p%yj, p%zk)
  end if points
""",
            "walls::weighted rebinds points",
        ),
        (
            "  r = p%dist * f(p%xi, p%yj, p%zk)\n",
            """\
  block
    real(8) :: points
    points = p%dist
    r = points * f(p%xi, p%yj, p%zk)
  end block
""",
            "a BLOCK of walls::weighted names points in its specification part",
        ),
        # And so the dummy's.
        (
            "  r = p%dist * f(p%xi, p%yj, p%zk)\n",
            """\
  r = p%dist * f(p%xi, p%yj, p%zk)
  block
    real(8) :: p(1)
    p(1) = r
    r = 2 * p(1)
  end block
""",
            "a BLOCK of walls::weighted names p in its specification part",
        ),
        # The name of the routine goes on over lines.
        (
            "    w(i) = weighted(points(i), u)\n",
            """\
    w(i) = weigh&
      &ted(points(i), u)
""",
            "the statement may split a name, a component, an operator or a "
            "character constant over lines",
        ),
    ],
)
def test_call_whose_element_no_version_can_take_stays(
    tmp_path, old, new, reason
):
    assert WALLS.count(old) == 1
    prepared, records = _prepare(
        tmp_path, {"walls.f90": WALLS.replace(old, new)}, "walls::sample"
    )
    (record,) = (
        item for item in records if item["callee"] == "walls::weighted"
    )
    assert record["reason"].startswith(reason)
    assert "version" not in record
    assert (
        "weighted_fort_"
        not in (tmp_path / "prepared/sources/walls.f90").read_text()
    )
    assert prepared["selection"]["entries"] == 0


BOUND = dedent("""\
    module walls
    use iso_c_binding, only: c_double, c_int
    implicit none
    type, bind(c) :: point
      integer(c_int) :: xi, yj, zk
      real(c_double) :: dist
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: u(:,:,:), w(:)
    contains
    function weighted(p, f) result(r) bind(c, name='weighted_c')
      type(point), intent(in) :: p
      real(c_double), intent(in) :: f
      real(c_double) :: r
      r = p%dist * f
    end function

    subroutine sample()
      integer :: i
      do i = 1, size(points)
        w(i) = weighted(points(i), u(1, 1, 1))
      end do
    end subroutine
    end module
    """)


def test_routine_with_c_name_gets_no_version(tmp_path):
    # A version would have the same C name.
    _prepared, records = _prepare(
        tmp_path, {"walls.f90": BOUND}, "walls::sample"
    )
    assert [record["reason"] for record in records] == [
        "the header of walls::weighted gives it a C name that a version "
        "would share"
    ]
    text = (tmp_path / "prepared/sources/walls.f90").read_text()
    assert (
        "function weighted(p, f) result(r) bind(c, name='weighted_c')" in text
    )
    assert "weighted_fort_" not in text


def test_element_version_keeps_unnamed_binding_and_stays_on_host(tmp_path):
    source = BOUND.replace("bind(c, name='weighted_c')", "bind(c)")
    prepared, records = _prepare(
        tmp_path, {"walls.f90": source}, "walls::sample"
    )
    text = (tmp_path / "prepared/sources/walls.f90").read_text()
    assert "function weighted(p, f) result(r) bind(c)" in text
    assert "function weighted_fort_1(p, f) result(r) bind(c)" in text
    assert [record["version"] for record in records] == ["weighted_fort_1"]
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "BIND function suffixes are unsupported" in rejected["reason"]


# Points of another module.
SPARE = dedent("""\
    module spare
    implicit none
    type point
      integer :: xi, yj, zk
      real(8) :: dist
    end type
    type(point), allocatable :: points(:)
    end module
    """)

# The distances of the points are 1, 2 and 3, those of the spare points 1000,
# 2000 and 3000.
SPARE_MAIN = dedent("""\
    program check
    use spare, only: point, spare_points => points
    use walls, only: points, u, w, sample
    implicit none
    integer :: n
    allocate(points(3), u(1, 1, 1), w(3))
    allocate(spare_points(3))
    u = 1
    do n = 1, 3
      points(n) = point(1, 1, 1, real(n, 8))
      spare_points(n) = point(1, 1, 1, real(1000 * n, 8))
    end do
    call sample()
    print '(3f8.1)', w
    end program
    """)


@pytest.mark.parametrize(
    ("use", "reason"),
    [
        (
            "use spare, only: points",
            "a BLOCK of walls::weighted names points in its specification part",
        ),
        ("use spare", "a BLOCK of walls::weighted uses a module without ONLY"),
    ],
)
def test_routine_whose_block_may_bring_another_array_of_name_gets_no_version(
    tmp_path, use, reason
):
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          block
            {use}
            r = p%dist * f(p%xi, p%yj, p%zk) + 0 * size(points)
          end block
        end function

        subroutine sample()
          integer :: i
          do i = 1, size(points)
            w(i) = weighted(points(i), u)
          end do
        end subroutine
        end module
        """).format(use=use)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [reason]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


# A routine of another module with the name of the points' routine.
NEGATED = dedent("""\
    module negated
    use spare, only: point
    implicit none
    contains
    pure function weighted(p, f) result(r)
      type(point), intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = -p%dist * f(p%xi, p%yj, p%zk)
    end function
    end module
    """)


@pytest.mark.parametrize(
    ("around", "reasons", "expected"),
    [
        (
            """\
  associate (points => spare_points)
    do i = 1, 3
      w(i) = weighted(points(i), u)
    end do
  end associate""",
            ["an ASSOCIATE around the call rebinds points"],
            ["1000.0", "2000.0", "3000.0"],
        ),
        (
            """\
  associate (spare_points => points(3:1:-1))
    do i = 1, 3
      w(i) = weighted(spare_points(i), u)
    end do
  end associate""",
            ["an ASSOCIATE around the call rebinds spare_points"],
            ["3.0", "2.0", "1.0"],
        ),
        (
            """\
  block
    use spare, only: points
    do i = 1, 3
      w(i) = weighted(points(i), u)
    end do
  end block""",
            ["a BLOCK around the call names points in its specification part"],
            ["1000.0", "2000.0", "3000.0"],
        ),
        (
            """\
  block
    type(point) :: points(3)
    points = spare_points
    do i = 1, 3
      w(i) = weighted(points(i), u)
    end do
  end block""",
            ["a BLOCK around the call names points in its specification part"],
            ["1000.0", "2000.0", "3000.0"],
        ),
        (
            """\
  block
    use negated, only: weighted
    do i = 1, 3
      w(i) = weighted(points(i), u)
    end do
  end block""",
            [
                "a BLOCK around the call names weighted in its specification part",
                "negated::weighted does not see walls::points",
            ],
            ["-1.0", "-2.0", "-3.0"],
        ),
        (
            """\
  block
    integer(8) :: i
    do i = 1, 3
      w(i) = weighted(points(i), u)
    end do
  end block""",
            ["a BLOCK around the call names i in its specification part"],
            ["1.0", "2.0", "3.0"],
        ),
    ],
)
def test_call_in_construct_that_may_rebind_its_names_stays(
    tmp_path, around, reasons, expected
):
    # The construct gives a name of the call another meaning: that of the
    # points, of their routine, or of the index.
    walls = dedent("""\
        module walls
        use spare, only: point, spare_points => points
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function

        subroutine sample()
          integer :: i
        {around}
        end subroutine
        end module
        """).format(around=around)
    texts = {"spare": SPARE, "negated": NEGATED, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == reasons

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [expected] * 2


def test_routine_that_names_dummy_as_keyword_over_lines_gets_no_version(
    tmp_path,
):
    # A version would write the element in place of the keyword.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = twice(p &
                    = p) * f(p%xi, p%yj, p%zk)
        end function

        pure real(8) function twice(p)
          type(point), intent(in) :: p
          twice = 2 * p%dist
        end function

        subroutine sample()
          integer :: i
          do i = 1, size(points)
            w(i) = weighted(points(i), u)
          end do
        end subroutine
        end module
        """)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "walls::weighted names the dummy as a keyword, or assigns it"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["2.0", "4.0", "6.0"]] * 2


# A function whose result goes by its own name, with a statement for what
# else names it.
SELF_NAMED = dedent("""\
    module walls
    use spare, only: point
    implicit none
    type(point), allocatable :: points(:)
    real(8), allocatable :: u(:,:,:), w(:)
    contains
    function linear(p, mode)
      type(point), intent(in) :: p
      character(*), intent(in) :: mode
      real(8) :: linear
      linear = -p%dist
    {statement}
    end function

    pure function keep(linear) result(r)
      real(8), intent(in) :: linear
      real(8) :: r
      r = linear
    end function

    subroutine sample()
      integer :: i
      do i = 1, 3
        w(i) = linear(points(i), 'linear')
      end do
    end subroutine
    end module
    """)


def test_version_keeps_its_routine_s_name_in_character_constant(tmp_path):
    walls = SELF_NAMED.format(
        statement="  if (mode == 'linear') linear = p%dist"
    )
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [None]
    assert (
        "  if (mode == 'linear') linear_fort_1 = points(p)%dist\n"
        in rewritten["walls"]
    )

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


def test_function_that_names_itself_as_keyword_gets_no_version(tmp_path):
    # A version would write its own name in place of the keyword.
    walls = SELF_NAMED.format(statement="  linear = keep(linear=linear)")
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == ["walls::linear names itself as a keyword"]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["-1.0", "-2.0", "-3.0"]] * 2


@pytest.mark.parametrize(
    ("dummy", "statements", "reason"),
    [
        # The letter of a constant of bits.
        (
            "b",
            "  r = b%dist * f(b%xi, b%yj, b%zk) * int(b'0001')",
            "walls::weighted has b right before a quote, where it is no name",
        ),
        # A word of a statement.
        (
            "then",
            """\
  r = 0
  if (then%dist > 0) then
    r = then%dist * f(then%xi, then%yj, then%zk)
  end if""",
            "a version of walls::weighted would not parse",
        ),
    ],
)
def test_routine_whose_code_has_dummy_s_name_as_no_name_gets_no_version(
    tmp_path, dummy, statements, reason
):
    # A version would write the element there.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted({dummy}, f) result(r)
          type(point), intent(in) :: {dummy}
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
        {statements}
        end function

        subroutine sample()
          integer :: i
          do i = 1, size(points)
            w(i) = weighted(points(i), u)
          end do
        end subroutine
        end module
        """).format(dummy=dummy, statements=statements)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [reason]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


@pytest.mark.parametrize(
    "body",
    [
        # An associate name in two parts.
        """\
  associate (poi&
            &nts => spare_points)
    r = p%dist * f(p%xi, p%yj, p%zk) + 0 * size(points)
  end associate""",
        # The arrow of an association in two parts.
        """\
  associate (points =&
            &> spare_points)
    r = p%dist * f(p%xi, p%yj, p%zk) + 0 * size(points)
  end associate""",
        # The name that a BLOCK declares in two parts.
        """\
  block
    type(point) :: poi&
      &nts(1)
    points(1) = spare_points(1)
    r = p%dist * f(p%xi, p%yj, p%zk) + 0 * points(1)%dist
  end block""",
        # A character constant in two parts, with the dummy after it.
        """\
  r = len('x&
    &') * p%dist * f(p%xi, p%yj, p%zk)""",
        # A component named like the dummy, on the line after its %.
        """\
  r = p%dist * f(p%xi, p%yj, p%zk) + kept% &
    p""",
    ],
)
def test_routine_that_splits_token_over_lines_gets_no_version(tmp_path, body):
    walls = dedent("""\
        module walls
        use spare, only: point, spare_points => points
        implicit none
        type holder
          real(8) :: p = 0
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        type(holder) :: kept
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
        {body}
        end function

        subroutine sample()
          integer :: i
          do i = 1, size(points)
            w(i) = weighted(points(i), u)
          end do
        end subroutine
        end module
        """).format(body=body)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "walls::weighted may split a name, a component, an operator or a "
        "character constant over lines"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


def test_call_whose_statement_splits_token_over_lines_stays(tmp_path):
    # The keyword of the element in two parts.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function scaled(pt, x) result(r)
          type(point), intent(in) :: pt
          real(8), intent(in) :: x
          real(8) :: r
          r = pt%dist * x
        end function

        subroutine sample()
          integer :: i
          do i = 1, size(points)
            w(i) = scaled(x=2d0, p&
                          &t=points(i))
          end do
        end subroutine
        end module
        """)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "the statement may split a name, a component, an operator or a "
        "character constant over lines"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["2.0", "4.0", "6.0"]] * 2


@pytest.mark.parametrize(
    ("routine", "statement", "reason", "expected"),
    [
        # A type-bound function of the name, after a blank.
        (
            "weighted(p, a)",
            "w(i) = weighted(points(i), x) + 10 * s % weighted(points(i), x)",
            "a call of weighted is not found in the text of its statement",
            ["-9.0", "-18.0", "-27.0"],
        ),
        # A routine named like the word that opens the statement.
        (
            "if(a, p)",
            "if (i > 0) w(i) = if(x, points(i))",
            "the text of the statement shows more calls of if than it has",
            ["1.0", "2.0", "3.0"],
        ),
    ],
)
def test_call_whose_statement_has_its_routine_s_name_otherwise_stays(
    tmp_path, routine, statement, reason, expected
):
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type tool
          real(8) :: factor = -1
        contains
          procedure :: weighted => weigh
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        type(tool) :: s
        contains
        pure function {routine} result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: a
          real(8) :: r
          r = a * p%dist
        end function

        pure function weigh(self, p, a) result(r)
          class(tool), intent(in) :: self
          type(point), intent(in) :: p
          real(8), intent(in) :: a
          real(8) :: r
          r = self%factor * a * p%dist
        end function

        subroutine sample()
          integer :: i
          real(8) :: x
          x = 1
          do i = 1, 3
            {statement}
          end do
        end subroutine
        end module
        """).format(routine=routine, statement=statement)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [reason]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [expected] * 2


def test_call_whose_statement_shares_line_with_another_stays(tmp_path):
    # The line holds a call that hands a spare point too, in the BLOCK.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function

        subroutine sample()
          integer :: i
          real(8) :: t
          do i = 1, 3
            block
              use spare, only: points
              t = weighted(points(i), u); end block; w(i) = t + weighted(points(i), u)
          end do
        end subroutine
        end module
        """)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "a BLOCK around the call names points in its specification part",
        "the statement shares a line with another statement",
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["1001.0", "2002.0", "3003.0"]] * 2


# Points that a pointer points at: the first ones, or the second ones.
POINTED = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, yj, zk
      real(8) :: dist
    end type
    type(point), pointer :: points(:) => null()
    type(point), allocatable, target :: first(:), second(:)
    real(8), allocatable :: w(:)
    end module
    """)

# The distances of the first points are 1, 2 and 3, those of the second ones
# 1000, 2000 and 3000.
POINTED_MAIN = dedent("""\
    program check
    use walls
    use geometry, only: sample
    implicit none
    integer :: n
    allocate(first(3), second(3), w(3))
    do n = 1, 3
      first(n) = point(1, 1, 1, real(n, 8))
      second(n) = point(1, 1, 1, real(1000 * n, 8))
    end do
    call sample()
    print '(3f8.1)', w
    end program
    """)


@pytest.mark.parametrize(
    "statement",
    [
        # The routine points the pointer elsewhere by another name.
        "  pts => second",
        # A routine that it calls does.
        "  call swap()",
    ],
)
def test_call_that_hands_element_of_pointer_stays(tmp_path, statement):
    geometry = dedent("""\
        module geometry
        use walls, only: point, points, pts => points, first, second, w
        implicit none
        contains
        subroutine swap()
          points => second
        end subroutine

        subroutine show(p, r)
          type(point), intent(in) :: p
          real(8), intent(out) :: r
        {statement}
          r = p%dist
        end subroutine

        subroutine sample()
          integer :: i
          do i = 1, 3
            points => first
            call show(points(i), w(i))
          end do
        end subroutine
        end module
        """).format(statement=statement)
    texts = {"walls": POINTED, "geometry": geometry}
    rewritten, records = prepare_helpers_across(texts, ["geometry::sample"])
    assert _list_reasons(records) == [
        "points is a pointer, which may point elsewhere while the routine runs"
    ]

    # The routine reads the element it was handed.
    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), POINTED_MAIN
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


@pytest.mark.parametrize(
    ("routines", "reasons"),
    [
        # A USE statement of the caller brings another routine of the name,
        # whose version could not see the points either.
        (
            dedent("""\
                subroutine sample()
                  use negated, only: weighted
                  integer :: i
                  do i = 1, 3
                    w(i) = weighted(points(i), u)
                  end do
                end subroutine"""),
            [
                "negated::weighted does not see walls::points",
                "walls::sample gives weighted a meaning of its own",
            ],
        ),
        # A dummy argument of the caller has the name.
        (
            dedent("""\
                subroutine sample()
                  use negated, only: negative => weighted
                  call apply(negative)
                end subroutine

                subroutine apply(weighted)
                  interface
                    pure function weighted(p, f) result(r)
                      import :: point
                      type(point), intent(in) :: p
                      real(8), intent(in) :: f(:,:,:)
                      real(8) :: r
                    end function
                  end interface
                  integer :: i
                  do i = 1, 3
                    w(i) = weighted(points(i), u)
                  end do
                end subroutine"""),
            ["walls::apply gives weighted a meaning of its own"],
        ),
    ],
)
def test_call_whose_caller_names_another_routine_so_stays(
    tmp_path, routines, reasons
):
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function

        {routines}
        end module
        """).format(routines=routines)
    texts = {"spare": SPARE, "negated": NEGATED, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert (
        sorted(narrow(reason, str) for reason in _list_reasons(records))
        == reasons
    )

    # The calls call the routine of the other module.
    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["-1.0", "-2.0", "-3.0"]] * 2


# The points in a module of their own, which the modules of their routines use.
FIELDS = dedent("""\
    module fields
    use spare, only: point
    implicit none
    type(point), allocatable :: points(:)
    real(8), allocatable :: u(:,:,:), w(:)
    end module
    """)

# Two routines of the points, one of which takes the point alone.
BOTH = dedent("""\
    pure function weighted(p, f) result(r)
      type(point), intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = p%dist * f(p%xi, p%yj, p%zk)
    end function

    pure function weighted_alone(p) result(r)
      type(point), intent(in) :: p
      real(8) :: r
      r = -p%dist
    end function""")


@pytest.mark.parametrize(
    ("sources", "reasons"),
    [
        # A generic name of the caller's module, which is one routine's too.
        (
            {
                "walls": dedent("""\
                    module walls
                    use spare, only: point
                    use fields, only: points, u, w
                    implicit none
                    interface weighted
                      module procedure weighted, weighted_alone
                    end interface
                    contains
                    {BOTH}

                    subroutine sample()
                      integer :: i
                      do i = 1, 3
                        w(i) = weighted(points(i))
                      end do
                    end subroutine
                    end module
                    """).format(BOTH=BOTH)
            },
            [
                "weighted is a generic name of walls, which may mean another "
                "routine"
            ],
        ),
        # The same of another module, brought by another name.
        (
            {
                "shapes": f"""\
module shapes
use spare, only: point
use fields, only: points
implicit none
interface weighted
  module procedure weighted, weighted_alone
end interface
contains
{BOTH}
end module
""",
                "walls": dedent("""\
                    module walls
                    use fields, only: points, u, w
                    use shapes, only: taken => weighted
                    implicit none
                    contains
                    subroutine sample()
                      integer :: i
                      do i = 1, 3
                        w(i) = taken(points(i))
                      end do
                    end subroutine
                    end module
                    """),
            },
            [
                "weighted is a generic name of shapes, which may mean another "
                "routine"
            ],
        ),
        # A routine of a third module, which a module that the caller's
        # routine uses passes on.
        (
            {
                "shapes": f"""\
module shapes
use spare, only: point
use fields, only: points
implicit none
contains
{BOTH}
end module
""",
                "negated": NEGATED,
                "relay": """\
module relay
use negated
end module
""",
                "walls": dedent("""\
                    module walls
                    use fields, only: points, u, w
                    use shapes, only: weighted
                    implicit none
                    contains
                    subroutine sample()
                      use relay
                      integer :: i
                      do i = 1, 3
                        w(i) = weighted(points(i), u)
                      end do
                    end subroutine
                    end module
                    """),
            },
            # The routine's USE statement brings the routine of the third
            # module, which does not see the points.
            ["negated::weighted does not see fields::points"],
        ),
        # A generic name of a third module, which a second USE statement
        # brings beside the routine.
        (
            {
                "shapes": f"""\
module shapes
use spare, only: point
use fields, only: points
implicit none
contains
{BOTH}
end module
""",
                "third": dedent("""\
                    module third
                    use spare, only: point
                    use shapes, only: weighted
                    implicit none
                    interface weighted
                      procedure weighted
                      module procedure scaled
                    end interface
                    contains
                    pure function scaled(p, x) result(r)
                      type(point), intent(in) :: p
                      real(8), intent(in) :: x
                      real(8) :: r
                      r = -p%dist * x
                    end function
                    end module
                    """),
                "walls": dedent("""\
                    module walls
                    use fields, only: points, u, w
                    implicit none
                    contains
                    subroutine sample()
                      use shapes, only: weighted
                      use third
                      integer :: i
                      do i = 1, 3
                        w(i) = weighted(points(i), 1d0)
                      end do
                    end subroutine
                    end module
                    """),
            },
            # The name means two routines: none is looked for.
            [],
        ),
        # A routine that its module keeps to itself: the call is of a routine
        # that no module holds, whose type is implicit.
        (
            {
                "shapes": dedent("""\
                    module shapes
                    use spare, only: point
                    use fields, only: points
                    implicit none
                    private
                    public :: weighted_alone
                    contains
                    {BOTH}
                    end module
                    """).format(BOTH=BOTH),
                "outside": dedent("""\
                    function weighted(p, f)
                      use spare, only: point
                      type(point), intent(in) :: p
                      real(8), intent(in) :: f(1, 1, 1)
                      weighted = -real(p%dist * f(1, 1, 1))
                    end function
                    """),
                "walls": dedent("""\
                    module walls
                    use fields, only: points, u, w
                    use shapes
                    contains
                    subroutine sample()
                      integer :: i
                      do i = 1, 3
                        w(i) = weighted(points(i), u)
                      end do
                    end subroutine
                    end module
                    """),
            },
            # The routine that the module keeps to itself is not looked for.
            [],
        ),
        # A statement function of the caller, whose type is implicit.
        (
            {
                "walls": dedent("""\
                    module walls
                    use spare, only: point
                    use fields, only: points, u, w
                    implicit real(8) (s)
                    contains
                    pure function scaled(p, x) result(r)
                      type(point), intent(in) :: p
                      real(8), intent(in) :: x
                      real(8) :: r
                      r = p%dist * x
                    end function

                    subroutine sample()
                      integer :: i
                      type(point) :: q
                      real(8) :: x
                      scaled(q, x) = -q%dist * x
                      do i = 1, 3
                        w(i) = scaled(points(i), 1d0)
                      end do
                    end subroutine
                    end module
                    """)
            },
            ["walls::sample gives scaled a meaning of its own"],
        ),
    ],
)
def test_call_by_name_that_may_mean_another_routine_stays(
    tmp_path, sources, reasons
):
    texts = {"spare": SPARE, "fields": FIELDS, **sources}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == reasons

    # The calls are of the routine that takes the point alone, of the third
    # module's routine, of the routine that no module holds, and of the
    # statement function.
    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["-1.0", "-2.0", "-3.0"]] * 2


# A routine of the name that takes the point without INTENT, written inside
# another routine: it gets no version.
INSIDE = indent(
    dedent("""\
        function weighted(p, f) result(r)
          type(point) :: p
          real(8) :: f(:,:,:)
          real(8) :: r
          r = -p%dist * f(p%xi, p%yj, p%zk)
        end function"""),
    "  ",
)


@pytest.mark.parametrize(
    ("routines", "caller"),
    [
        # The routine is written inside the caller.
        (
            dedent("""\
                subroutine sample()
                  integer :: i
                  do i = 1, 3
                    w(i) = weighted(points(i), u)
                  end do
                contains
                {INSIDE}
                end subroutine""").format(INSIDE=INSIDE),
            "walls::sample",
        ),
        # It is written inside the routine that holds the caller.
        (
            dedent("""\
                subroutine sample()
                  call fill()
                contains
                  subroutine fill()
                    integer :: i
                    do i = 1, 3
                      w(i) = weighted(points(i), u)
                    end do
                  end subroutine

                {INSIDE}
                end subroutine""").format(INSIDE=INSIDE),
            "walls::sample::fill",
        ),
    ],
)
def test_call_of_routine_written_inside_caller_or_its_host_stays(
    tmp_path, routines, caller
):
    # The module brings a routine of the name from another module, which
    # would get a version.
    texts = {
        "spare": SPARE,
        "fields": FIELDS,
        "shapes": f"""\
module shapes
use spare, only: point
use fields, only: points
implicit none
contains
{BOTH}
end module
""",
        "walls": f"""\
module walls
use spare, only: point
use fields, only: points, u, w
use shapes, only: weighted
implicit none
contains
{routines}
end module
""",
    }
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert sorted(narrow(reason, str) for reason in _list_reasons(records)) == [
        "p of walls::sample::weighted is not only read: its type declaration "
        "does not say INTENT(IN), or says another attribute",
    ]

    # The calls call the routine written inside.
    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["-1.0", "-2.0", "-3.0"]] * 2


# What gives a module the points, with their fields beside them: its own
# declarations, the same with the points a TARGET, and another module by two
# names.
OWN_POINTS = """\
implicit none
type(point), allocatable :: points(:)
real(8), allocatable :: u(:,:,:), w(:)"""
TARGET_POINTS = OWN_POINTS.replace("allocatable ::", "allocatable, target ::")
RENAMED_POINTS = """\
use fields, only: points, pts => points, u, w
implicit none"""


@pytest.mark.parametrize(
    ("declarations", "prefix", "statements", "reason", "expected"),
    [
        # A FORALL statement.
        (
            OWN_POINTS,
            "pure",
            "  forall (i = 1:3) points(i)%dist = half(points(4 - i))",
            "a FORALL or WHERE with the call assigns to points",
            ["1.5", "1.0", "0.5"],
        ),
        # A FORALL construct, which assigns to the points by another name.
        (
            RENAMED_POINTS,
            "pure",
            """\
  forall (i = 1:3)
    pts(i)%dist = half(points(4 - i))
  end forall""",
            "a FORALL or WHERE with the call assigns to pts",
            ["1.5", "1.0", "0.5"],
        ),
        # A WHERE statement.
        (
            OWN_POINTS,
            "elemental",
            "  where (points%xi > 0) points%dist = half(points([3, 1, 2]))",
            "a FORALL or WHERE with the call assigns to points",
            ["1.5", "0.5", "1.0"],
        ),
        # A WHERE construct, whose second assignment reads what the first one
        # assigned.
        (
            OWN_POINTS,
            "elemental",
            """\
  where (points%dist > 1)
    points%dist = half(points([3, 1, 2]))
  elsewhere
    points%dist = -half(points([3, 3, 3]))
  end where""",
            "a FORALL or WHERE with the call assigns to points",
            ["-0.5", "0.5", "1.0"],
        ),
        # A pointer at the points.
        (
            TARGET_POINTS,
            "pure",
            """\
  q => points
  forall (i = 1:3) q(i)%dist = half(points(4 - i))""",
            "a FORALL or WHERE with the call assigns, and points is a TARGET "
            "that a pointer may name",
            ["1.5", "1.0", "0.5"],
        ),
    ],
)
def test_call_in_forall_or_where_that_assigns_to_its_array_stays(
    tmp_path, declarations, prefix, statements, reason, expected
):
    # The compiler computes every value before it assigns one where it sees
    # that the values read the points; a version's call would not show it.
    walls = dedent("""\
        module walls
        use spare, only: point
        {declarations}
        contains
        {prefix} function half(p) result(r)
          type(point), intent(in) :: p
          real(8) :: r
          r = p%dist / 2
        end function

        subroutine sample()
          integer :: i
          type(point), pointer :: q(:)
        {statements}
          w = points%dist
        end subroutine
        end module
        """).format(
        declarations=declarations, prefix=prefix, statements=statements
    )
    texts = {"spare": SPARE, "fields": FIELDS, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [reason] * statements.count("half(")

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [expected] * 2


def test_call_in_forall_that_assigns_to_associate_name_stays(tmp_path):
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function half(p) result(r)
          type(point), intent(in) :: p
          real(8) :: r
          r = p%dist / 2
        end function

        subroutine sample()
          integer :: i
          associate (mine => points)
            forall (i = 1:3) mine(i)%dist = half(points(4 - i))
          end associate
          w = points%dist
        end subroutine
        end module
        """)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "a FORALL or WHERE with the call assigns to mine"
    ]

    # The pass that replaces the ASSOCIATE writes the points' name, and the
    # values are those of the standard.
    # gfortran gives the statement as written 1.5, 1.0 and 0.8: it does not
    # see that the name is the points.
    assert (
        "forall (i = 1:3) points(i)%dist = half(points(4 - i))"
        in (rewritten["walls"])
    )
    printed = _run(tmp_path / "after", [*rewritten.values(), SPARE_MAIN])
    assert printed.split() == ["1.5", "1.0", "0.5"]


# Points that are assigned by a routine of their module.
COPIED = dedent("""\
    module spare
    implicit none
    type point
      integer :: xi, yj, zk
      real(8) :: dist
    end type
    type(point), allocatable :: points(:)
    interface assignment(=)
      module procedure copy
    end interface
    contains
    elemental subroutine copy(new, old)
      type(point), intent(out) :: new
      type(point), intent(in) :: old
      new%xi = old%xi
      new%yj = old%yj
      new%zk = old%zk
      new%dist = old%dist
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("function", "statement", "expected"),
    [
        # An elemental function, whose values the points' own assignment
        # assigns one by one.
        (
            dedent("""\
                elemental function moved(p) result(r)
                  type(point), intent(in) :: p
                  type(point) :: r
                  r = point(p%xi, p%yj, p%zk, p%dist / 2)
                end function"""),
            "points = moved(points([3, 1, 2]))",
            ["1.5", "0.5", "1.0"],
        ),
        # A function that gives an array, which the compiler may let it
        # write into the points.
        (
            dedent("""\
                pure function moved(p) result(r)
                  type(point), intent(in) :: p
                  type(point) :: r(3)
                  integer :: k
                  do k = 1, 3
                    r(k) = point(p%xi, p%yj, p%zk, p%dist + k)
                  end do
                end function"""),
            "points = moved(points(1))",
            ["2.0", "3.0", "4.0"],
        ),
    ],
)
def test_call_that_may_give_many_values_to_its_array_stays(
    tmp_path, function, statement, expected
):
    walls = dedent("""\
        module walls
        use spare, only: point, assignment(=)
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        {function}

        subroutine sample()
          {statement}
          w = points%dist
        end subroutine
        end module
        """).format(function=function, statement=statement)
    texts = {"spare": COPIED, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "the statement of the call, which may give many values, assigns to "
        "points"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [expected] * 2


def test_call_in_forall_or_where_that_assigns_to_another_array_calls_version(
    tmp_path,
):
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        elemental function half(p) result(r)
          type(point), intent(in) :: p
          real(8) :: r
          r = p%dist / 2
        end function

        pure function twice(p) result(r)
          type(point), intent(in) :: p
          real(8) :: r
          r = 2 * p%dist
        end function

        subroutine sample()
          integer :: i
          forall (i = 1:3) w(i) = half(points(4 - i))
          where (w > 1) w = w + half(points([1, 1, 1]))
          i = 2
          points(i)%dist = twice(points(i))
          w(3) = points(i)%dist
        end subroutine
        end module
        """)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [None, None, None]
    assert rewritten["walls"].count("half_fort_1(") == 3

    # A function that gives one value has given it before its statement
    # assigns to the points.
    assert "  points(i)%dist = twice_fort_1(i)\n" in rewritten["walls"]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["2.0", "1.0", "4.0"]] * 2


def test_call_whose_caller_gives_array_s_name_another_meaning_stays(
    tmp_path,
):
    # The name is a dummy argument of the caller, a function whose type is
    # implicit.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function

        function negated(k) result(r)
          integer, intent(in) :: k
          type(point) :: r
          r = point(1, 1, 1, -real(k, 8))
        end function

        subroutine sample()
          call apply(negated)
        end subroutine

        subroutine apply(points)
          implicit type(point) (p)
          integer :: i
          do i = 1, 3
            w(i) = weighted(points(i), u)
          end do
        end subroutine
        end module
        """)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])

    # The call hands an element of the dummy, of no module's array.
    assert _list_reasons(records) == []
    assert rewritten == texts

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["-1.0", "-2.0", "-3.0"]] * 2


# A function with a second way in, which another module may call by ``int``.
FLIPPED = dedent("""\
    module flipped
    implicit none
    contains
    integer function flip(k)
      integer, intent(in) :: k
      integer :: int
      flip = 4 - k
      return
    entry int(k)
      int = 4 - k
    end function
    end module
    """)


@pytest.mark.parametrize(
    "routines",
    [
        # A function of the caller's module.
        dedent("""\
            pure integer function int(k)
              integer, intent(in) :: k
              int = 4 - k
            end function

            subroutine sample()
              integer :: i
              do i = 1, 3
                w(i) = weighted(points(4 - i), u)
              end do
            end subroutine"""),
        # An array of a BLOCK around the call.
        dedent("""\
            subroutine sample()
              integer :: i
              block
                integer :: int(3)
                int = [3, 2, 1]
                do i = 1, 3
                  w(i) = weighted(points(4 - i), u)
                end do
              end block
            end subroutine"""),
        # A function that a USE statement without ONLY brings.
        dedent("""\
            subroutine sample()
              use flipped
              integer :: i
              do i = 1, 3
                w(i) = weighted(points(4 - i), u)
              end do
            end subroutine"""),
    ],
)
def test_call_whose_index_would_go_through_another_int_stays(
    tmp_path, routines
):
    # A version's call would hand ``int(4 - i)``, which is ``i`` there.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function

        {routines}
        end module
        """).format(routines=routines)
    texts = {"spare": SPARE, "flipped": FLIPPED, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "an index would go through int, which may not be the intrinsic "
        "function in walls::sample"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["3.0", "2.0", "1.0"]] * 2


def test_trailing_openmp_comment_cannot_make_array_private():
    source = WALLS.replace(
        "  do i = 1, size(points)",
        dedent("""\
            !$omp parallel do ! points
            do i = 1, size(points)"""),
    ).replace(
        "  end do",
        dedent("""\
            end do
            !$omp end parallel do"""),
    )
    _, records = prepare_helpers_across({"walls": source}, ["walls::sample"])
    ((_, record),) = records
    assert record.get("version") == "weighted_fort_1"


@pytest.mark.parametrize(
    ("directive", "reason"),
    [
        (
            "  !$omp parallel do firstprivate(points)",
            "a directive of walls::sample names points",
        ),
        # The name of the points in two parts.
        (
            """\
  !$omp parallel do firstprivate(poi&
  !$omp&nts)""",
            "a directive of walls::sample names points",
        ),
        # The clause in two parts, after a comment.
        (
            """\
  !$omp parallel do default(first& ! Each thread has its own.
  !$omp private) shared(w, u)""",
            "a directive of walls::sample makes variables private by default",
        ),
    ],
)
def test_call_whose_array_directive_may_copy_stays(tmp_path, directive, reason):
    # Each thread doubles the distances of a copy of the points of its own,
    # whose elements the calls hand on: a version would read the points.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function

        subroutine sample()
          integer :: i
        {directive}
          do i = 1, 3
            points(i)%dist = 2 * points(i)%dist
            w(i) = weighted(points(i), u)
          end do
          !$omp end parallel do
        end subroutine
        end module
        """).format(directive=directive)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [reason]

    printed = _run_before_and_after(
        tmp_path,
        texts.values(),
        rewritten.values(),
        SPARE_MAIN,
        flags=["-fopenmp"],
    )
    assert printed == [["2.0", "4.0", "6.0"]] * 2


def test_call_whose_array_directive_names_otherwise_stays(tmp_path):
    # The routine sees the points by two names, and each thread's copy too.
    walls = dedent("""\
        module walls
        use spare, only: point
        use fields, only: points, pts => points, u, w
        implicit none
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function

        subroutine sample()
          integer :: i
          !$omp parallel do firstprivate(points)
          do i = 1, 3
            points(i)%dist = 2 * points(i)%dist
            w(i) = weighted(pts(i), u)
          end do
          !$omp end parallel do
        end subroutine
        end module
        """)
    texts = {"spare": SPARE, "fields": FIELDS, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "a directive of walls::sample names points"
    ]

    printed = _run_before_and_after(
        tmp_path,
        texts.values(),
        rewritten.values(),
        SPARE_MAIN,
        flags=["-fopenmp"],
    )
    assert printed == [["2.0", "4.0", "6.0"]] * 2


@pytest.mark.parametrize(
    ("opening", "closing", "flag", "reason"),
    [
        (
            "  !$ associate (points => spare_points)",
            "  !$ end associate",
            "-fopenmp",
            "walls::sample has a line that only OpenMP compiles",
        ),
        (
            "#define points spare_points",
            "#undef points",
            "-cpp",
            "walls::sample has an INCLUDE line or a line of the preprocessor",
        ),
    ],
)
def test_call_in_routine_with_line_that_no_check_reads_stays(
    tmp_path, opening, closing, flag, reason
):
    # With the compiler's flag, the points of the call are the spare ones.
    walls = dedent("""\
        module walls
        use spare, only: point, spare_points => points
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        pure function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function

        subroutine sample()
          integer :: i
        {opening}
          do i = 1, 3
            w(i) = weighted(points(i), u)
          end do
        {closing}
        end subroutine
        end module
        """).format(opening=opening, closing=closing)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [reason]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN, flags=[flag]
    )
    assert printed == [["1000.0", "2000.0", "3000.0"]] * 2


@pytest.mark.parametrize(
    ("body", "reason", "expected"),
    [
        # Another way into the routine, whose dummy is the same.
        (
            """\
  real(8) :: negative
  r = p%dist * f(p%xi, p%yj, p%zk)
  return
entry negative(p, f)
  negative = -p%dist""",
            "walls::weighted has an ENTRY statement",
            ["2.0", "3.0", "4.0"],
        ),
        # A count of the calls, which a version would keep apart.
        (
            """\
  integer, save :: calls = 0
  calls = calls + 1
  r = p%dist * f(p%xi, p%yj, p%zk) * calls""",
            "walls::weighted keeps values between calls",
            ["3.0", "10.0", "21.0"],
        ),
        # The count in a BLOCK, where a value in a declaration keeps it.
        (
            """\
  block
    integer :: calls = 0
    calls = calls + 1
    r = p%dist * f(p%xi, p%yj, p%zk) * calls
  end block""",
            "walls::weighted keeps values between calls",
            ["3.0", "10.0", "21.0"],
        ),
        # A pointer at a routine that tells the first call from the others.
        (
            """\
  procedure(weighted), pointer :: called => null()
  r = p%dist * f(p%xi, p%yj, p%zk)
  if (.not. associated(called)) r = 100 * r
  called => weighted""",
            "walls::weighted keeps values between calls",
            ["101.0", "3.0", "4.0"],
        ),
        # A directive that gives each thread points of its own.
        (
            """\
  integer :: k
  real(8) :: total
  total = 0
  !$omp parallel do private(points) reduction(+:total)
  do k = 1, 2
    total = total + p%dist * f(p%xi, p%yj, p%zk)
  end do
  !$omp end parallel do
  r = total""",
            "walls::weighted has a directive, or a line that only OpenMP "
            "compiles",
            ["4.0", "6.0", "8.0"],
        ),
        # A line that only OpenMP compiles, which a version would not name
        # the element in.
        (
            """\
  r = p%dist * f(p%xi, p%yj, p%zk)
  !$ r = 2 * p%dist""",
            "walls::weighted has a directive, or a line that only OpenMP "
            "compiles",
            ["4.0", "6.0", "8.0"],
        ),
        # A declaration on one line with a statement, which a version would
        # hold twice.
        (
            """\
  real(8) :: twice; twice = 2
  r = twice * p%dist * f(p%xi, p%yj, p%zk)""",
            "walls::weighted has a header, a declaration or an END statement "
            "that shares a line with another statement",
            ["4.0", "6.0", "8.0"],
        ),
        # The header of the next routine on the line of the END statement,
        # after which a version would stand.
        (
            """\
  r = p%dist * f(p%xi, p%yj, p%zk)
end function; function unused() result(r)
  real(8) :: r
  r = 0""",
            "walls::weighted has a header, a declaration or an END statement "
            "that shares a line with another statement",
            ["2.0", "3.0", "4.0"],
        ),
        # A line of the preprocessor, after which the points are a local
        # point.
        (
            """\
  type(point) :: mine
  mine = point(1, 1, 1, -7d0)
#define points(k) mine
  r = p%dist * f(p%xi, p%yj, p%zk) + 0 * mine%dist
#undef points""",
            "walls::weighted has an INCLUDE line or a line of the preprocessor",
            ["2.0", "3.0", "4.0"],
        ),
        # A statement function whose dummy argument has the dummy's name.
        (
            """\
  real(8) :: doubled
  doubled(p) = 2 * p%dist
  r = doubled(p) * f(p%xi, p%yj, p%zk)""",
            "walls::weighted names p or points as an argument of a statement "
            "function",
            ["4.0", "6.0", "8.0"],
        ),
        # A FORMAT statement, whose scale factor is no name.
        (
            """\
  character(12) :: text
  r = p%dist * f(p%xi, p%yj, p%zk)
  write (text, 10) r
10 format (1p, e12.4)
  if (text == ' ') r = 0""",
            "walls::weighted has a FORMAT statement",
            ["2.0", "3.0", "4.0"],
        ),
    ],
)
def test_routine_that_version_could_not_copy_whole_gets_no_version(
    tmp_path, body, reason, expected
):
    # The routine is called with an element, and with an object that is no
    # element.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        function weighted(p, f) result(r)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
        {body}
        end function

        subroutine sample()
          integer :: i
          type(point) :: q
          q = points(1)
          do i = 1, 3
            w(i) = weighted(points(i), u)
            w(i) = w(i) + weighted(q, u)
          end do
        end subroutine
        end module
        """).format(body=body)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [reason]

    printed = _run_before_and_after(
        tmp_path,
        texts.values(),
        rewritten.values(),
        SPARE_MAIN,
        flags=["-fopenmp", "-cpp"],
    )
    assert printed == [expected] * 2


@pytest.mark.parametrize(
    "declarations",
    [
        # In its own declaration, as the size of another dummy.
        "  type(point), intent(in) :: p, others(p%xi)",
        # In another declaration.
        """\
  type(point), intent(in) :: p
  type(point), intent(in) :: others(p%xi)""",
    ],
)
def test_routine_whose_declarations_name_dummy_otherwise_gets_no_version(
    tmp_path, declarations
):
    # A version declares the dummy as an index.
    walls = dedent("""\
        module walls
        use spare, only: point
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        function weighted(p, f, others) result(r)
        {declarations}
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk) * size(others)
        end function

        subroutine sample()
          integer :: i
          do i = 1, 3
            w(i) = weighted(points(i), u, points)
          end do
        end subroutine
        end module
        """).format(declarations=declarations)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [
        "walls::weighted names the dummy in its specification part"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


def test_routine_that_no_module_or_routine_holds_gets_no_version(tmp_path):
    # Its caller does not see how it takes its arguments: a version takes the
    # index by value, which the caller would have to see.
    outside = dedent("""\
        function weighted(p)
          use spare, only: point
          use fields, only: points
          type(point), intent(in) :: p
          weighted = real(p%dist)
        end function

        subroutine sample()
          use fields, only: points, w
          do i = 1, 3
            w(i) = weighted(points(i))
          end do
        end subroutine
        """)
    main = dedent("""\
        program check
        use spare, only: point
        use fields, only: points, w
        implicit none
        integer :: n
        allocate(points(3), w(3))
        do n = 1, 3
          points(n) = point(1, 1, 1, real(n, 8))
        end do
        call sample()
        print '(3f8.1)', w
        end program
        """)
    texts = {"spare": SPARE, "fields": FIELDS, "outside": outside}
    rewritten, records = prepare_helpers_across(texts, ["$external::sample"])
    assert _list_reasons(records) == [
        "$external::weighted is written in no module or routine, where its "
        "caller would not see that a version takes an index by value"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), main
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


@pytest.mark.parametrize(
    ("implicit", "routines", "reason", "expected"),
    [
        # A namelist group of the routine.
        (
            "implicit none",
            dedent("""\
                function shifted(p) result(r)
                  type(point), intent(in) :: p
                  real(8) :: r
                  real(8) :: shift
                  namelist /points/ shift
                  shift = 5
                  r = p%dist + shift
                end function

                subroutine sample()
                  integer :: i
                  do i = 1, 3
                    w(i) = shifted(points(i))
                  end do
                end subroutine"""),
            "walls::shifted does not see walls::points",
            ["6.0", "7.0", "8.0"],
        ),
        # A dummy argument that no declaration names.
        (
            "implicit real(8) (p)",
            dedent("""\
                function shifted(p, points) result(r)
                  type(point), intent(in) :: p
                  real(8) :: r
                  r = p%dist + points
                end function

                subroutine sample()
                  integer :: i
                  do i = 1, 3
                    w(i) = shifted(points(i), 5d0)
                  end do
                end subroutine"""),
            "walls::shifted does not see walls::points",
            ["6.0", "7.0", "8.0"],
        ),
        # A constant that only a PARAMETER statement names.
        (
            "implicit real(8) (p)",
            dedent("""\
                function shifted(p) result(r)
                  type(point), intent(in) :: p
                  real(8) :: r
                  parameter (points = 5)
                  r = p%dist + points
                end function

                subroutine sample()
                  integer :: i
                  do i = 1, 3
                    w(i) = shifted(points(i))
                  end do
                end subroutine"""),
            "walls::shifted does not see walls::points",
            ["6.0", "7.0", "8.0"],
        ),
    ],
)
def test_routine_to_which_array_s_name_means_another_gets_no_version(
    tmp_path, implicit, routines, reason, expected
):
    # A version would name the points where the routine names the dummy.
    walls = dedent("""\
        module walls
        use spare, only: point
        {implicit}
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        {routines}
        end module
        """).format(implicit=implicit, routines=routines)
    texts = {"spare": SPARE, "walls": walls}
    rewritten, records = prepare_helpers_across(texts, ["walls::sample"])
    assert _list_reasons(records) == [reason]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), SPARE_MAIN
    )
    assert printed == [expected] * 2


# A caller of the points' routine that has a routine of the same name.
OWN_WEIGHTED = dedent("""\
    module user
    use shapes, only: points, sw => weighted
    implicit none
    type item
      real(8) :: v
    end type
    type(item), allocatable :: items(:)
    real(8), allocatable :: u(:,:,:), w(:)
    contains
    pure function weighted(q, f) result(r)
      type(item), intent(in) :: q
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = q%v + 0 * f(1, 1, 1)
    end function

    subroutine sample()
      integer :: i
      do i = 1, size(points)
        w(i) = sw(points(i), u) + weighted(items(i), u)
      end do
    end subroutine
    end module
    """)

# A caller that sees all of the points' module from inside its routine, where a
# version of that module would hide one of the caller's module.
SEEING_ALL = dedent("""\
    module user
    implicit none
    type item
      real(8) :: v
    end type
    type(item), allocatable :: items(:)
    real(8), allocatable :: u(:,:,:), w(:)
    contains
    pure function weighted(q, f) result(r)
      type(item), intent(in) :: q
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = q%v + 0 * f(1, 1, 1)
    end function

    subroutine sample()
      use shapes, sw => weighted
      integer :: i
      do i = 1, size(points)
        w(i) = sw(points(i), u) + weighted(items(i), u)
      end do
    end subroutine
    end module
    """)

# Another module with a routine of the same name.
OTHERS = dedent("""\
    module others
    implicit none
    type item
      real(8) :: v
    end type
    type(item), allocatable :: items(:)
    contains
    pure function weighted(q) result(r)
      type(item), intent(in) :: q
      real(8) :: r
      r = q%v
    end function
    end module
    """)

# A caller of the routines of both modules.
OTHER_WEIGHTED = dedent("""\
    module user
    use shapes, only: points, sw => weighted
    use others, only: item, items, ow => weighted
    implicit none
    real(8), allocatable :: u(:,:,:), w(:)
    contains
    subroutine sample()
      integer :: i
      do i = 1, size(points)
        w(i) = sw(points(i), u) + ow(items(i))
      end do
    end subroutine
    end module
    """)

# The distances of the points are 1, 2 and 3, the values of the items 100,
# 200 and 300.
WEIGHTED_MAIN = dedent("""\
    program check
    use shapes, only: point, points
    use user, only: item, items, u, w, sample
    implicit none
    integer :: n
    allocate(points(3), items(3), u(1, 1, 1), w(3))
    u = 1
    do n = 1, 3
      points(n) = point(1, 1, 1, real(n, 8))
      items(n) = item(real(100 * n, 8))
    end do
    call sample()
    print '(3f8.1)', w
    end program
    """)


# The routines of the points, and a selected routine that hands one point to the
# first: it makes a version of it before any caller in another source does.
REPORTING = dedent("""\
    module shapes
    implicit none
    type point
      integer :: xi, yj, zk
      real(8) :: dist
    end type
    type(point), allocatable :: points(:)
    contains
    pure function weighted(p, f) result(r)
      type(point), intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = p%dist * sampled(p, f)
    end function

    pure function sampled(q, f)
      type(point), intent(in) :: q
      real(8), intent(in) :: f(:,:,:)
      real(8) :: sampled
      sampled = f(q%xi, q%yj, q%zk)
    end function

    subroutine report(f, first)
      real(8), intent(in) :: f(:,:,:)
      real(8), intent(out) :: first
      first = weighted(points(1), f)
    end subroutine
    end module
    """)

# The items' routine, and a selected routine that hands it one item.
TALLYING = dedent("""\
    module others
    implicit none
    type item
      real(8) :: v
    end type
    type(item), allocatable :: items(:)
    contains
    pure function weighted(q) result(r)
      type(item), intent(in) :: q
      real(8) :: r
      r = q%v
    end function

    subroutine tally(total)
      real(8), intent(out) :: total
      total = weighted(items(1))
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("texts", "selected"),
    [
        ({"shapes": SHAPES, "user": OWN_WEIGHTED}, ["user::sample"]),
        (
            {"shapes": SHAPES, "others": OTHERS, "user": OTHER_WEIGHTED},
            ["user::sample"],
        ),
        # The points' module makes its version first, for a routine of its own.
        (
            {"shapes": REPORTING, "user": OWN_WEIGHTED},
            ["user::sample", "shapes::report"],
        ),
        (
            {"shapes": REPORTING, "user": SEEING_ALL},
            ["user::sample", "shapes::report"],
        ),
        # Each of the two modules makes its version first.
        (
            {"shapes": REPORTING, "others": TALLYING, "user": OTHER_WEIGHTED},
            ["user::sample", "shapes::report", "others::tally"],
        ),
    ],
)
def test_version_takes_name_that_no_source_has(tmp_path, texts, selected):
    rewritten, records = prepare_helpers_across(texts, selected)
    called = {}
    for _source, record in records:
        if record.get("caller") == "user::sample":
            assert "callee" in record
            called[record["callee"]] = record.get("version")
    assert None not in called.values()
    assert len(set(called.values())) == 2

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), WEIGHTED_MAIN
    )
    assert printed == [["101.0", "202.0", "303.0"]] * 2


# The distances of the points are 1, 2 and 3.
USER_MAIN = dedent("""\
    program check
    use shapes, only: point, points
    use user, only: u, w, sample
    implicit none
    integer :: n
    allocate(points(3), u(1, 1, 1), w(3))
    u = 1
    do n = 1, 3
      points(n) = point(1, 1, 1, real(n, 8))
    end do
    call sample()
    print '(3f8.1)', w
    end program
    """)


def test_version_made_before_is_public_for_caller_in_another_source(
    tmp_path,
):
    # The module keeps to itself what it does not declare PUBLIC.
    shapes = REPORTING.replace(
        "implicit none\n",
        """\
implicit none
private
public :: point, points, weighted, report
""",
    )
    texts = {"shapes": shapes, "user": USER}
    rewritten, records = prepare_helpers_across(
        texts, ["user::sample", "shapes::report"]
    )
    assert ("shapes::weighted", "weighted_fort_1") in [
        (record.get("callee"), record.get("version"))
        for _source, record in records
        if record.get("caller") == "user::sample"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), USER_MAIN
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


def test_call_stays_where_its_routine_could_not_use_version_s_module(
    tmp_path,
):
    # The routine has a variable of the name of the points' module.
    user = USER.replace(
        "  integer :: i\n",
        """\
  integer :: i
  real(8) :: shapes
""",
    )
    texts = {"shapes": SHAPES, "user": user}
    rewritten, records = prepare_helpers_across(texts, ["user::sample"])
    assert _list_reasons(records) == [
        "user::sample names shapes otherwise, and could not use the module "
        "of a version"
    ]

    printed = _run_before_and_after(
        tmp_path, texts.values(), rewritten.values(), USER_MAIN
    )
    assert printed == [["1.0", "2.0", "3.0"]] * 2


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        # The statement hands the routine an object that is no element as well.
        (
            "    w(i) = weighted(points(i), u) + weighted(q, u)",
            "a call of weighted hands p another argument",
        ),
        # The name of the routine goes on over lines.
        (
            """\
    w(i) = weigh&
      &ted(points(i), u)""",
            "the statement may split a name, a component, an operator or a "
            "character constant over lines",
        ),
    ],
)
def test_call_that_stays_leaves_no_version_in_another_source(
    tmp_path, statement, reason
):
    user = dedent("""\
        module user
        use shapes, only: point, points, weighted
        implicit none
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        subroutine sample()
          integer :: i
          type(point) :: q
          q = points(1)
          do i = 1, size(points)
        {statement}
          end do
        end subroutine
        end module
        """).format(statement=statement)
    _prepared, records = _prepare(
        tmp_path,
        {"shapes.f90": SHAPES_SOURCE, "user.f90": user},
        "user::sample",
    )
    (record,) = records
    assert record["reason"] == reason
    assert "version" not in record
    for name in ("shapes.f90", "user.f90"):
        assert (
            "weighted_fort_"
            not in (tmp_path / "prepared/sources" / name).read_text()
        )


def test_call_of_routine_of_another_module_of_same_source_stays(
    tmp_path,
):
    prepared, records = _prepare(
        tmp_path, {"all.f90": SHAPES + "\n" + USER}, "user::sample"
    )
    assert records == [
        {
            "caller": "user::sample",
            "callee": "shapes::weighted",
            "handed": {"p": "points"},
            "reason": "the routine is of another module of the same source",
        }
    ]
    assert (
        "weighted_fort_"
        not in (tmp_path / "prepared/sources/all.f90").read_text()
    )
    assert prepared["selection"]["entries"] == 0


def test_optional_arguments_get_versions_where_element_stays(tmp_path):
    shapes = SHAPES.replace(
        "end module\n",
        dedent("""
            subroutine scale(x, y, factor)
              real(8), intent(inout) :: x
              real(8), intent(in) :: y
              real(8), intent(in), optional :: factor
              if (present(factor)) then
                x = x * y * factor
              else
                x = x * y
              end if
            end subroutine
            end module
            """),
    )

    # The element stays: the statement hands an object that is no element as
    # well.
    user = dedent("""\
        module user
        use shapes, only: point, points, scale, weighted
        implicit none
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        subroutine sample()
          integer :: i
          type(point) :: q
          q = points(1)
          do i = 1, size(points)
            call scale(w(i), weighted(points(i), u) + weighted(q, u))
          end do
        end subroutine
        end module
        """)
    _prepare(tmp_path, {"shapes.f90": shapes, "user.f90": user}, "user::sample")
    assert (
        "    call scale_fort_1(w(i), weighted(points(i), u) + weighted(q, u))\n"
        in (tmp_path / "prepared/sources/user.f90").read_text()
    )


# A gas of its own module, whose fraction a function reads of one gas.
GASES = dedent("""\
    module gases
    implicit none
    type gas
      real(8) :: eps
    end type
    type(gas), allocatable :: species(:)
    logical :: enabled = .false.
    contains
    elemental function fraction(sc, rho)
      type(gas), intent(in) :: sc
      real(8), intent(in) :: rho
      real(8) :: fraction
      fraction = rho * sc%eps
    end function
    end module
    """)

# The routines of the loop see the gases, through a USE statement of their
# own, where the routine that holds them does not.
FORCES = dedent("""\
    module forces
    implicit none
    real(8), allocatable :: w(:), scalar(:)
    contains
    subroutine buoyancy()
      use gases, only: enabled
      if (enabled) then
        call apply(1)
        call apply(2)
      end if
    contains
      subroutine apply(start)
        integer, intent(in) :: start
        integer :: i
        do i = start, size(w), 2
          w(i) = w(i) + theta(i)
        end do
      end subroutine

      real(8) function theta(i)
        use gases
        integer, intent(in) :: i
        integer :: n
        theta = 0
        do n = 1, size(species)
          theta = theta + species(n)%eps * fraction(species(n), scalar(i))
        end do
      end function
    end subroutine
    end module
    """)


def test_function_of_nest_calls_version_of_routine_of_another_source(
    tmp_path,
):
    prepared, records = _prepare(
        tmp_path,
        {"gases.f90": GASES, "forces.f90": FORCES},
        "forces::buoyancy",
        "forces::buoyancy::apply",
    )
    assert records == [
        {
            "caller": "forces::buoyancy::theta",
            "callee": "gases::fraction",
            "handed": {"sc": "species"},
            "version": "fraction_fort_1",
        }
    ]
    assert prepared["selection"]["entries"] == 1

    # The function names the version in a USE statement of its own.
    text = (tmp_path / "prepared/sources/forces.f90").read_text()
    assert "    use gases, only: fraction_fort_1\n" in text
    assert (
        "      theta = theta + species(n)%eps * fraction_fort_1(n, scalar(i))\n"
        in text
    )


def test_array_whose_bound_holds_comma_is_of_rank_one(tmp_path):
    bounded = WALLS.replace(
        "type(point), allocatable :: points(:)\n",
        """\
integer, parameter :: n = 7
type(point) :: points(max(n, 1))
""",
    )
    prepared, records = _prepare(
        tmp_path, {"walls.f90": bounded}, "walls::sample"
    )
    assert [record.get("version") for record in records] == ["weighted_fort_1"]
    assert prepared["selection"]["entries"] == 1


@pytest.mark.parametrize("separate", [False, True])
def test_caller_supplies_fields_from_own_module(tmp_path, separate):
    geometry = dedent("""\
        module constants
        real(8), parameter :: p_dist = 2d0
        end module
        module geometry
        implicit none
        type hidden
          private
          integer :: val
        end type
        type point
          integer :: xi, yj, zk
          real(8) :: dist
        end type
        contains
        pure function weighted(p, f) result(r)
          use constants
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:,:,:)
          real(8) :: r
          r = p%dist * f(p%xi, p%yj, p%zk)
        end function
        end module
        """)
    walls = dedent("""\
        module walls
        use geometry, only: point, weighted
        implicit none
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:,:,:), w(:)
        contains
        subroutine sample()
          integer :: i
          do i = 1, size(points)
            w(i) = weighted(points(i), u)
          end do
        end subroutine
        end module
        """)
    if separate:
        walls = walls.replace(
            "weighted(points(i), u)", "weighted(f=u, p=points(i))"
        )
    texts = (
        {"geometry.f90": geometry, "walls.f90": walls}
        if separate
        else {"both.f90": geometry + walls}
    )
    prepared, records = _prepare(tmp_path, texts, "walls::sample")
    assert prepared["selection"]["entries"] == 1, records
    rewritten, _records = prepare_helpers_across(texts, ["walls::sample"])
    main = dedent("""\
        program check
        use walls
        implicit none
        allocate(points(2), u(2,2,2), w(2))
        points = [point(1,2,1,3d0), point(2,1,2,4d0)]
        u = 0
        u(1,2,1) = 5
        u(2,1,2) = 7
        call sample()
        print '(2f8.1)', w
        end program
        """)
    assert (
        _run_before_and_after(
            tmp_path,
            texts.values(),
            rewritten.values(),
            main,
            ["-fcheck=bounds"],
        )
        == [["15.0", "28.0"]] * 2
    )


def test_imported_type_hides_different_field_type_in_host():
    # The host type has a different precision. Its fields cannot be used to
    # declare arguments for a routine that imports its own type.
    source = dedent("""\
        module other
        type point
          real :: dist
        end type
        end module
        module geometry
        type point
          real(8) :: dist
        end type
        contains
        pure real function weighted(p)
          use other, only: point
          type(point), intent(in) :: p
          weighted = p%dist
        end function
        end module
        module walls
        use geometry, only: weighted
        use other, only: point
        type(point) :: points(1)
        real :: w
        contains
        subroutine sample()
          w = weighted(points(1))
        end subroutine
        end module
        """)
    original = {"walls": source}
    rewritten, records = prepare_helpers_across(original, ["walls::sample"])
    assert rewritten == original
    assert _list_reasons(records) == [
        "geometry::weighted does not see walls::points"
    ]


# A routine of another source whose Header may name its result's type spec.
TYPED_WALLS = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi
      real(8) :: dist
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: w(:)
    contains
    {header}
      type(point), intent(in) :: p
      {body}
    end function
    end module
    """)

# The selected routine, in a source of its own, hands each point in turn.
TYPED_DRIVER = dedent("""\
    module driver
    implicit none
    contains
    subroutine sample()
      use walls, only: point, points, w, weighted
      type(point) :: q
      integer :: i
      do i = 1, size(points)
        {statement}
      end do
    end subroutine
    end module
    """)

TYPED_MAIN = dedent("""\
    program check
    use walls
    use driver
    implicit none
    integer :: n
    allocate(points(3), w(3))
    do n = 1, 3
      points(n) = point(n, real(n, 8))
    end do
    call sample()
    print '(3f8.1)', w
    end program
    """)


@pytest.mark.parametrize(
    ("header", "body", "statement", "printed"),
    [
        (
            "pure real(8) function weighted(p) result(r)",
            "r = 2 * p%dist",
            "w(i) = weighted(points(i))",
            ["2.0", "4.0", "6.0"],
        ),
        (
            "real*8 pure function weighted(p) result(r)",
            "r = 2 * p%dist",
            "w(i) = weighted(points(i))",
            ["2.0", "4.0", "6.0"],
        ),
        (
            "pure &\n  real(kind=8) function weighted(p) result(r)",
            "r = 2 * p%dist",
            "w(i) = weighted(points(i))",
            ["2.0", "4.0", "6.0"],
        ),
        (
            "pure character(len=4) function weighted(p) result(r)",
            "r = merge('far ', 'near', p%dist > 1)",
            "w(i) = len_trim(weighted(points(i)))",
            ["4.0", "3.0", "3.0"],
        ),
        (
            "pure type(point) function weighted(p) result(r)",
            "r = point(p%xi, 2 * p%dist)",
            "q = weighted(points(i))\n    w(i) = q%dist",
            ["2.0", "4.0", "6.0"],
        ),
    ],
    ids=[
        "real(8)",
        "real*8 pure",
        "continued",
        "character",
        "type",
    ],
)
def test_routine_of_another_source_gets_version_whatever_its_header_names(
    tmp_path, header, body, statement, printed
):
    texts = {
        "walls": TYPED_WALLS.format(header=header, body=body),
        "driver": TYPED_DRIVER.format(statement=statement),
    }
    rewritten, records = prepare_helpers_across(texts, ["driver::sample"])
    assert _list_reasons(records) == [None]
    assert "weighted_fort_1(i)" in rewritten["driver"]
    assert (
        _run_before_and_after(
            tmp_path, texts.values(), rewritten.values(), TYPED_MAIN
        )
        == [printed] * 2
    )


@pytest.mark.parametrize(
    "gap", ["! the weight\n", "\n"], ids=["comment", "blank"]
)
def test_routine_of_another_source_is_found_past_line_in_its_header(gap):
    texts = {
        "walls": TYPED_WALLS.format(
            header=f"pure real(8) function &\n{gap}  weighted(p) result(r)",
            body="r = 2 * p%dist",
        ),
        "driver": TYPED_DRIVER.format(statement="w(i) = weighted(points(i))"),
    }
    rewritten, records = prepare_helpers_across(texts, ["driver::sample"])
    assert rewritten == texts
    assert _list_reasons(records) == [
        "the header of walls::weighted is not found"
    ]


@pytest.mark.parametrize(
    "header",
    [
        "pure real(8) func&\n  &tion weighted(p) result(r)",
        "pure real(8) function weigh&\n  &ted(p) result(r)",
    ],
    ids=["keyword split", "name split"],
)
def test_routine_of_another_source_is_found_where_word_goes_on(
    tmp_path, header
):
    texts = {
        "walls": TYPED_WALLS.format(header=header, body="r = 2 * p%dist"),
        "driver": TYPED_DRIVER.format(statement="w(i) = weighted(points(i))"),
    }
    _rewritten, records = prepare_helpers_across(texts, ["driver::sample"])
    assert len(_list_reasons(records)) == 1
