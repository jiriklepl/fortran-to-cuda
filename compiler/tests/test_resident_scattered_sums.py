"""
A nest that sums into elements that its own values choose sums into a copy of
the arrays for each of many slots.
"""

import json
import subprocess
from textwrap import dedent

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.reductions import lower_scattered_sums
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    require_fortran,
)

# The stresses of the wall model, each point's added to the level of the profile
# that the point stands at.
STRESS = dedent("""\
    module params
    implicit none
    integer, parameter :: knd = 8
    end module

    module grid
    use params
    implicit none
    integer :: nz = 6
    real(knd), allocatable :: dz(:)
    end module

    module profiles
    use params
    implicit none
    type profile_set
      real(knd), allocatable :: uwsgs(:), vwsgs(:)
    end type
    type(profile_set) :: current_profiles
    end module

    module wall
    use params
    implicit none
    type wmpoint
      integer :: xi, yj

      ! The level of the point.
      integer :: zk
      real(knd) :: fluxp, fluxm
    end type
    type(wmpoint), allocatable, target :: lower(:), upper(:)
    end module

    module kernels
    use params
    use grid
    use profiles, only: current_profiles
    use wall, only: lower, upper
    implicit none
    contains
    subroutine stress_profiles()
    integer :: k, l
    do l = 1, size(lower)
      k = lower(l)%zk
      current_profiles%uwsgs(k-1) = current_profiles%uwsgs(k-1) + lower(l)%fluxp * dz(k)
    end do
    do l = 1, size(upper)
      k = upper(l)%zk
      current_profiles%uwsgs(k) = current_profiles%uwsgs(k) + upper(l)%fluxm * dz(k)
    end do
    end subroutine
    end module
    """)

# A histogram of cells, and a sum of weights by cell, into dummy arrays, each in
# an order a directive leaves free.
HISTOGRAM = dedent("""\
    module counts
    implicit none
    integer, allocatable :: cell(:)
    contains
    subroutine histogram(hist, weights, sums)
    integer, intent(inout) :: hist(0:)
    real(8), intent(in) :: weights(:)
    real(8), intent(inout) :: sums(0:)
    integer :: i, c
    !$fort reduction(+: hist)
    do i = 1, size(cell)
      c = cell(i)
      hist(c) = hist(c) + 1
    end do
    !$fort reduction(+: sums)
    do i = 1, size(cell)
      sums(cell(i)) = sums(cell(i)) + weights(i)
    end do
    end subroutine
    end module
    """)

# The histogram alone, without a directive.
COUNTS = (
    HISTOGRAM.split("!$fort")[0]
    + HISTOGRAM.split("!$fort reduction(+: hist)\n")[1].split("!$fort")[0]
    + dedent("""\
        end subroutine
        end module
        """)
)

# A function of the module, which may read what the nest sums into.
PICK = dedent("""\
    integer function pick(i)
    integer, intent(in), optional :: i
    pick = 0
    end function
    """)

MAIN = dedent("""\
    program main
    use params
    use grid
    use profiles
    use wall
    use kernels
    implicit none
    integer :: l
    allocate(dz(0:nz + 1))
    dz = [(0.5_knd * l, l = 0, nz + 1)]
    allocate(current_profiles%uwsgs(0:nz))
    current_profiles%uwsgs = 1
    allocate(lower(1000), upper(700))
    do l = 1, size(lower)
      lower(l)%zk = 1 + mod(7 * l, nz)
      lower(l)%fluxp = 0.25_knd * mod(l, 13)
    end do
    do l = 1, size(upper)
      upper(l)%zk = mod(5 * l, nz)
      upper(l)%fluxm = 0.5_knd * mod(l, 11)
    end do
    call stress_profiles()
    print '(7es25.17)', current_profiles%uwsgs
    end program
    """)


def test_a_sum_that_a_value_of_the_nest_chooses_the_element_of_goes_into_a_copy_of_each_slot():
    text, records = lower_scattered_sums(
        STRESS, ["kernels::stress_profiles"], unordered=["*"]
    )
    assert records == [
        {
            "procedure": "kernels::stress_profiles",
            "line": 44,
            "arrays": ["current_profiles%uwsgs"],
        },
        {
            "procedure": "kernels::stress_profiles",
            "line": 48,
            "arrays": ["current_profiles%uwsgs"],
        },
    ]

    # The copies have the type of the component, which the procedure names as
    # the type's module does.
    assert (
        "  REAL(KIND = knd), allocatable, save :: fort_sct1_p1(:, :)\n" in text
    )

    # The nest runs as it is where it has no iterations, or the array is not
    # allocated or has more elements than the copies take; its bounds are asked
    # for only where it is allocated.
    assert (
        dedent("""\
            fort_sct1_on = fort_sct1_wide > 0 .and. fort_sct1_wide <= huge(fort_sct1_total)
            if (fort_sct1_on) fort_sct1_on = allocated(current_profiles%uwsgs)
            if (fort_sct1_on) fort_sct1_on = size(current_profiles%uwsgs) <= 4096
            if (fort_sct1_on) then
            """)
    ) in text
    assert (
        dedent("""\
            else
            do l = 1, size(lower)
              k = lower(l)%zk
            """)
        in text
    )

    # Each slot takes every 256th point and sums into its copy, at the level the
    # point chooses.
    assert (
        """\
  do fort_sct1_slot = 1, fort_sct1_used
    do fort_sct1_t = fort_sct1_slot, fort_sct1_total, 256
      fort_sct1_v_l = fort_sct1_l1 + (fort_sct1_t - 1) * fort_sct1_s1
  fort_sct1_v_k = lower(fort_sct1_v_l)%zk
  fort_sct1_p1(fort_sct1_v_k-1, fort_sct1_slot) = fort_sct1_p1(fort_sct1_v_k-1, fort_sct1_slot) + lower(fort_sct1_v_l)%fluxp * dz(fort_sct1_v_k)
"""
    ) in text

    # Then each level is the sum of the copies, slot after slot.
    assert (
        """\
    do fort_sct1_slot = 1, fort_sct1_used
      current_profiles%uwsgs(fort_sct1_e) = current_profiles%uwsgs(fort_sct1_e) + fort_sct1_p1(fort_sct1_e, fort_sct1_slot)
"""
    ) in text


@pytest.mark.skipif(
    find_fortran_compiler() is None, reason="GNU Fortran is required"
)
def test_the_sums_into_copies_give_what_the_loops_give(tmp_path):
    # Every term is a multiple of a quarter, so that every order of the sums
    # gives the same values.
    outputs = []
    for name, text in (
        ("original", STRESS),
        (
            "copies",
            lower_scattered_sums(
                STRESS, ["kernels::stress_profiles"], unordered=["*"]
            )[0],
        ),
    ):
        (tmp_path / f"{name}.f90").write_text(text)
        (tmp_path / "main.f90").write_text(MAIN)
        subprocess.run(
            [
                require_fortran(),
                "-ffree-line-length-none",
                f"{name}.f90",
                "main.f90",
                "-o",
                name,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        outputs.append(
            subprocess.run(
                [str(tmp_path / name)],
                cwd=tmp_path,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    assert outputs[0] == outputs[1]
    assert outputs[0].split()[1] == "3.94750000000000000E+02"


# A histogram over two loops, one of them counting down, whose loop variables
# are read after the nest.
GRID = dedent("""\
    module cells
    implicit none
    integer, allocatable :: map(:, :), hist(:)
    contains
    subroutine count_cells()
    integer :: i, j, c
    !$fort reduction(+: hist)
    do j = size(map, 2), 1, -2
      do i = 2, size(map, 1)
        c = map(i, j)
        if (c > 0) hist(c) = hist(c) + i * j
      end do
    end do
    print '(i4, i4)', i, j
    end subroutine
    end module

    program main
    use cells
    implicit none
    integer :: i, j
    allocate(map(7, 9), hist(10))
    map = reshape([((mod(3 * i + 5 * j, 11), i = 1, 7), j = 1, 9)], [7, 9])
    hist = 0
    call count_cells()
    print '(10i6)', hist
    end program
    """)


@pytest.mark.skipif(
    find_fortran_compiler() is None, reason="GNU Fortran is required"
)
def test_the_slots_take_the_iterations_of_all_the_loops_and_leave_the_loop_variables_as_the_loops_do(
    tmp_path,
):
    rewritten, records = lower_scattered_sums(GRID, ["cells::count_cells"])
    assert [record["arrays"] for record in records] == [["hist"]]
    outputs = []
    for name, text in (("original", GRID), ("copies", rewritten)):
        (tmp_path / f"{name}.f90").write_text(text)
        subprocess.run(
            [
                require_fortran(),
                "-ffree-line-length-none",
                f"{name}.f90",
                "-o",
                name,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        outputs.append(
            subprocess.run(
                [str(tmp_path / name)],
                cwd=tmp_path,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    assert outputs[0] == outputs[1]
    assert outputs[0].split()[:2] == ["8", "-1"]


def test_a_directive_leaves_the_order_of_a_histogram_and_of_a_sum_of_reals_free():
    text, records = lower_scattered_sums(HISTOGRAM, ["counts::histogram"])
    assert [record["arrays"] for record in records] == [["hist"], ["sums"]]
    assert "  INTEGER, allocatable, save :: fort_sct1_p1(:, :)\n" in text
    assert (
        "fort_sct2_p1(cell(fort_sct2_v_i), fort_sct2_slot) = fort_sct2_p1(cell(fort_sct2_v_i), fort_sct2_slot)"
        " + weights(fort_sct2_v_i)\n" in text
    )

    # A dummy array is there: only its size is asked for.
    assert "size(hist) <= 4096" in text
    assert "allocated(hist)" not in text

    # The directives have done their work.
    assert "!$fort reduction" not in text


def test_a_sum_in_an_order_nothing_leaves_free_stays_as_it_is():
    assert lower_scattered_sums(STRESS, ["kernels::stress_profiles"]) == (
        STRESS,
        [],
    )

    # Not even a histogram's: sums in parts may overflow where the sums in order
    # do not.
    assert lower_scattered_sums(COUNTS, ["counts::histogram"]) == (COUNTS, [])
    unordered = lower_scattered_sums(
        COUNTS, ["counts::histogram"], unordered=["*"]
    )[1]
    assert [record["arrays"] for record in unordered] == [["hist"]]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A loop chooses the element: no value of the nest's does.
        ("  hist(c) = hist(c) + 1\n", "  hist(i) = hist(i) + 1\n"),
        # The nest reads the array otherwise as well.
        ("  hist(c) = hist(c) + 1\n", "  hist(c) = hist(c) + hist(0)\n"),
        # The array may have another name, two axes, a size the procedure does
        # not know, or be absent.
        (":: hist(0:)\n", ", target :: hist(0:)\n"),
        (":: hist(0:)\n", ":: hist(0:, 0:)\n"),
        (
            "integer, intent(inout) :: hist(0:)\n",
            "integer, intent(inout) :: hist(0:*)\n",
        ),
        (":: hist(0:)\n", ", optional :: hist(0:)\n"),
        # What the nest computes is read after it.
        (
            dedent("""\
                  hist(c) = hist(c) + 1
                end do
                """),
            dedent("""\
                  hist(c) = hist(c) + 1
                end do
                hist(0) = c
                """),
        ),
        # One iteration reads what one before it left.
        ("  c = cell(i)\n", "  c = c + cell(i)\n"),
        # The nest calls a function, which may read the array.
        ("  c = cell(i)\n", "  c = pick(i)\n"),
        ("  c = cell(i)\n", "  c = pick()\n"),
        # The nest stands in a loop that no directive speaks of.
        (
            dedent("""\
                do i = 1, size(cell)
                  c = cell(i)
                  hist(c) = hist(c) + 1
                end do
                """),
            dedent("""\
                do j = 1, 2
                print *, j
                do i = 1, size(cell)
                  c = cell(i)
                  hist(c) = hist(c) + 1
                end do
                end do
                """),
        ),
    ],
)
def test_a_histogram_that_does_more_stays_as_it_is(old, new):
    assert lower_scattered_sums(COUNTS, ["counts::histogram"], unordered=["*"])[
        1
    ]
    assert COUNTS.count(old) == 1
    changed = (
        COUNTS.replace(old, new)
        .replace("integer :: i, c\n", "integer :: i, c, j\n")
        .replace("end subroutine\n", "end subroutine\n" + PICK)
    )
    assert lower_scattered_sums(
        changed, ["counts::histogram"], unordered=["*"]
    ) == (changed, [])


@pytest.mark.parametrize(
    ("old", "new", "taken"),
    [
        # The object that holds the array may be absent: no nest is taken.
        (
            "type(profile_set) :: current_profiles\n",
            "type(profile_set), allocatable :: current_profiles\n",
            [],
        ),
        # The first nest names a component that the type does not define as
        # data: a type-bound procedure, say.
        ("lower(l)%fluxp * dz(k)", "lower(l)%flux(1) * dz(k)", [48]),
    ],
)
def test_a_sum_into_a_component_that_does_more_stays_as_it_is(old, new, taken):
    assert STRESS.count(old) == 1
    changed = STRESS.replace(old, new)
    records = lower_scattered_sums(
        changed, ["kernels::stress_profiles"], unordered=["*"]
    )[1]
    assert [record["line"] for record in records] == taken


def test_copies_of_a_type_of_a_kind_the_procedure_sees_otherwise_are_not_declared():
    # The procedure has a constant of its own under the name of the kind of the
    # component.
    shadowed = STRESS.replace(
        "subroutine stress_profiles()\n",
        dedent("""\
            subroutine stress_profiles()
            integer, parameter :: knd = 4
            """),
    )
    assert lower_scattered_sums(
        shadowed, ["kernels::stress_profiles"], unordered=["*"]
    ) == (shadowed, [])


@pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_the_loops_over_the_wall_points_become_entries(tmp_path):
    source = tmp_path / "stress.f90"
    source.write_text(STRESS)
    prepared = prepare(
        ResidentProject(
            (source,),
            Selection(("kernels::stress_profiles",), reorder_sums=("*",)),
        ),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert [record["arrays"] for record in prepared["scattered_sums"]] == [
        ["current_profiles%uwsgs"]
    ] * 2

    # The nests of the copies are entries; the loops as they are stay on the
    # host for an array the copies do not take.
    assert prepared["selection"]["entries"] == 6
    rejected = prepared["selection"]["rejected"]
    assert len(rejected) == 2
    assert all(
        "RAW possible loop-carried conflict" in item["reason"]
        for item in rejected
    )


@pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_an_openmp_reduction_into_a_histogram_becomes_entries(tmp_path):
    source = tmp_path / "counts.f90"
    source.write_text(
        HISTOGRAM.replace(
            "!$fort reduction(+: hist)",
            "!$omp parallel do private(c) reduction(+:hist)",
        ).replace(
            "!$fort reduction(+: sums)", "!$omp parallel do reduction(+:sums)"
        )
    )
    prepared = prepare(
        ResidentProject((source,), Selection(("counts::histogram",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert [record["arrays"] for record in prepared["scattered_sums"]] == [
        ["hist"],
        ["sums"],
    ]

    # The three nests of each rewrite are one entry.
    # The loops as they are are one each, which a check that their cells differ
    # sends back to the host where they do not.
    assert {
        key: prepared["selection"][key]
        for key in ("entries", "nests", "rejected")
    } == {
        "entries": 4,
        "nests": 8,
        "rejected": [],
    }


# The mass sources of ELMM's immersed boundary: each point adds its flux to the
# cell on one side of its face and takes it from the cell on the other, so two
# points next to each other add to one cell.
SOURCES = dedent("""\
    module forcing
    implicit none
    type point
      integer :: xi, yj, zk
    end type
    type(point), allocatable :: up(:)
    real(8), allocatable :: dx(:)
    contains
    subroutine sources(q, u)
    real(8), intent(inout) :: q(0:,0:,0:)
    real(8), intent(in) :: u(-2:,-2:,-2:)
    integer :: i, xi, yj, zk
    do i = 1, ubound(up, 1)  !$fort private(xi, yj, zk)
      xi = up(i)%xi
      yj = up(i)%yj
      zk = up(i)%zk
      q(xi,yj,zk) = q(xi,yj,zk) + u(xi,yj,zk) / dx(xi)
      q(xi+1,yj,zk) = q(xi+1,yj,zk) - u(xi,yj,zk) / dx(xi+1)
    end do
    end subroutine
    end module
    """)


# The same, with functions that a nest may call and a loop bound to change: the
# functions are written inside the routine, as ELMM writes the velocity of a
# face, and one of them calls a function of another module.
WITH_FUNCTIONS = SOURCES.replace(
    "real(8), allocatable :: dx(:)\n",
    """\
real(8), allocatable :: dx(:)
integer :: last = 0
""",
).replace(
    """\
end subroutine
end module
""",
    dedent("""\
        contains
        integer function first(i)
        integer, intent(in) :: i
        first = up(i)%xi
        end function
        integer function counted(i)
        integer, intent(in) :: i
        last = last + 1
        counted = up(i)%xi
        end function
        real(8) function peek(i)
        integer, intent(in) :: i
        peek = q(i,1,1)
        end function
        integer function depth(i)
        integer, intent(in) :: i
        depth = zk + i
        end function
        real(8) function face(i, j, k)
        integer, intent(in) :: i, j, k
        face = merge(0d0, u(i,j,k), closed(i))
        end function
        end subroutine
        end module
        """),
)

# The module of the function that the face calls.
WALLS = dedent("""\
    module walls
    implicit none
    integer :: wall = 0
    contains
    logical function closed(i) result(res)
    integer, intent(in) :: i
    res = i == wall
    end function
    end module
    """)


def test_a_split_nest_may_call_functions_that_only_compute_their_results():
    with_face = WITH_FUNCTIONS.replace(
        """\
module forcing
implicit none
""",
        """\
module forcing
use walls
implicit none
""",
    ).replace("u(xi,yj,zk) / dx(xi+1)", "face(xi,yj,zk) / dx(xi+1)")
    assert "face(xi,yj,zk)" in with_face
    assert "use walls" in with_face
    text, records = lower_scattered_sums(
        with_face, ["forcing::sources"], unordered=["*"], sources=[WALLS]
    )
    assert records[0].get("split") == 2

    # The assignments of the scalars, which every nest repeats, may call a
    # function that only computes its result too.
    first = with_face.replace("  xi = up(i)%xi\n", "  xi = first(i)\n")
    assert "xi = first(i)" in first
    assert (
        lower_scattered_sums(
            first, ["forcing::sources"], unordered=["*"], sources=[WALLS]
        )[1][0].get("split")
        == 2
    )

    # Without the source of the module, the function it calls is unknown.
    assert lower_scattered_sums(
        with_face, ["forcing::sources"], unordered=["*"]
    ) == (with_face, [])

    # A function that changes a variable does more than compute its result.
    changing = WALLS.replace(
        "res = i == wall\n",
        """\
res = i == wall
wall = wall + 1
""",
    )
    assert lower_scattered_sums(
        with_face, ["forcing::sources"], unordered=["*"], sources=[changing]
    ) == (with_face, [])


def test_a_nest_that_adds_to_elements_in_several_statements_is_split_in_one_nest_for_each():
    text, records = lower_scattered_sums(
        SOURCES, ["forcing::sources"], unordered=["*"]
    )
    assert records == [
        {
            "procedure": "forcing::sources",
            "line": 13,
            "arrays": ["q"],
            "split": 2,
        }
    ]
    head = "do i = 1, ubound(up, 1)  !$fort private(xi, yj, zk)  !$fort alone\n"
    scalars = "  xi = up(i)%xi\n  yj = up(i)%yj\n  zk = up(i)%zk\n"
    assert (
        head
        + scalars
        + "  q(xi,yj,zk) = q(xi,yj,zk) + u(xi,yj,zk) / dx(xi)\nend do\n"
        + head
        + scalars
        + "  q(xi+1,yj,zk) = q(xi+1,yj,zk) - u(xi,yj,zk) / dx(xi+1)\nend do\n"
        in text
    )

    # The order of the sums is that of the source unless something leaves it
    # free.
    assert lower_scattered_sums(SOURCES, ["forcing::sources"]) == (SOURCES, [])
    licensed = SOURCES.replace("do i = 1", "!$fort reduction(+: q)\ndo i = 1")
    assert (
        lower_scattered_sums(licensed, ["forcing::sources"])[1][0].get("split")
        == 2
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A value one iteration leaves for the next would start each nest anew.
        ("  zk = up(i)%zk\n", "  zk = zk + up(i)%zk\n"),
        # The first nest would have changed what the second reads.
        ("  zk = up(i)%zk\n", "  zk = up(i)%zk + int(q(1,1,1))\n"),
        ("u(xi,yj,zk) / dx(xi+1)", "q(xi,yj,zk) / dx(xi+1)"),
        # Not an addition.
        ("q(xi,yj,zk) + u(xi,yj,zk) / dx(xi)", "u(xi,yj,zk) / dx(xi)"),
        # Two additions to one element: one entry checks that tuple alone.
        ("q(xi+1,yj,zk) = q(xi+1,yj,zk)", "q(xi,yj,zk) = q(xi,yj,zk)"),
        # Elements that the loop's own variable chooses: the proof takes the
        # nest as it is, in one entry.
        (
            "q(xi+1,yj,zk) = q(xi+1,yj,zk) - u(xi,yj,zk) / dx(xi+1)",
            "q(i+1,1,1) = q(i+1,1,1) - u(xi,yj,zk) / dx(xi+1)",
        ),
        # A copy of the loop would count from the bound the first nest left,
        # begin from where it left the loop's variable, or call a function
        # that counts its calls again.
        (
            "do i = 1, ubound(up, 1)  !$fort private(xi, yj, zk)\n",
            """\
do i = 1, last  !$fort private(xi, yj, zk)
  last = 1
""",
        ),
        ("do i = 1, ubound(up, 1)", "do i = i, ubound(up, 1)"),
        ("do i = 1, ubound(up, 1)", "do i = 1, counted(1)"),
        # The function reads zk before the iteration assigns it: the second
        # nest would begin with the zk that the first one left.
        ("  xi = up(i)%xi\n", "  xi = up(i)%xi + depth(i)\n"),
        # Another name may reach q.
        (
            "real(8), intent(inout) :: q(0:,0:,0:)",
            "real(8), intent(inout), target :: q(0:,0:,0:)",
        ),
        # Every nest repeats the assignments of the scalars, and their calls:
        # one that counts its calls would count each twice.
        ("  xi = up(i)%xi\n", "  xi = counted(i)\n"),
        # The second nest's function would read what the first nest added.
        ("u(xi,yj,zk) / dx(xi+1)", "peek(xi) / dx(xi+1)"),
    ],
)
def test_a_nest_whose_additions_depend_on_each_other_is_not_split(old, new):
    assert old in WITH_FUNCTIONS
    changed = WITH_FUNCTIONS.replace(old, new)
    assert lower_scattered_sums(
        changed, ["forcing::sources"], unordered=["*"]
    ) == (changed, [])


def test_a_nest_whose_bound_another_name_changes_is_not_split():
    # p is another name for last: the first nest leaves last at 1, and the
    # second would count to that.
    changed = WITH_FUNCTIONS
    for old, new in [
        ("integer :: last = 0\n", "integer, target :: last = 0\n"),
        (
            "integer :: i, xi, yj, zk\n",
            """\
integer :: i, xi, yj, zk
integer, pointer :: p
""",
        ),
        (
            "do i = 1, ubound(up, 1)  !$fort private(xi, yj, zk)\n",
            """\
p => last
do i = 1, last  !$fort private(xi, yj, zk)
  p = 1
""",
        ),
    ]:
        assert changed.count(old) == 1
        changed = changed.replace(old, new)
    assert lower_scattered_sums(
        changed, ["forcing::sources"], unordered=["*"]
    ) == (changed, [])

    # Through its own name, as the bound reads it, the change shows.
    plain = changed.replace("  p = 1\n", "  last = 1\n")
    assert lower_scattered_sums(
        plain, ["forcing::sources"], unordered=["*"]
    ) == (plain, [])


@pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_each_nest_of_a_split_checks_only_its_own_elements(tmp_path):
    source = tmp_path / "forcing.f90"
    source.write_text(SOURCES)
    prepared = prepare(
        ResidentProject(
            (source,), Selection(("forcing::sources",), reorder_sums=("*",))
        ),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert prepared["scattered_sums"][0]["split"] == 2
    assert prepared["selection"]["entries"] == 2
    assert prepared["selection"]["rejected"] == []

    # Each entry asks that the cells of its own addition differ.
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    entry_nests = [item["entry_nests"] for item in package[0]["entries"]]
    assert [
        [item["indices"] for item in nests["checked_tuples"]]
        for nests in entry_nests
    ] == [
        [
            [
                "int(up(i) % xi, kind(xi))",
                "int(up(i) % yj, kind(yj))",
                "int(up(i) % zk, kind(zk))",
            ]
        ],
        [
            [
                "int(up(i) % xi, kind(xi)) + 1",
                "int(up(i) % yj, kind(yj))",
                "int(up(i) % zk, kind(zk))",
            ]
        ],
    ]
