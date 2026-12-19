"""
A private array of run-time size gets elements for each iteration of the loops
it is private to.
"""

import re
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.resident.private_arrays import expand_private_arrays
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    read_execution_plans,
    require_fortran,
)

# A routine as the preparation leaves it: the loop's OpenMP directive is the
# comment at the end of its DO statement.
LINE = dedent("""\
    module lines
    implicit none
    integer :: nmod
    contains
    subroutine smooth(u, n, m)
    integer, intent(in) :: n, m
    real, intent(inout) :: u(0:n, m)
    real :: s
    real :: line({bounds})
    {more}integer :: i, j
    {first}do j = {loop}  !$fort private(i, j, line{private})
    {body}
    end do
    {after}end subroutine
    end module
    """)
BODY = """  line = u(:, j)
  do i = 1, n - 1
    u(i, j) = 0.5 * (line(i-1) + line(i+1))
  end do"""


def write_line_source(
    body=BODY,
    *,
    bounds="0:n",
    loop="1, m",
    more="",
    first="",
    private="",
    after="",
):
    """
    Write the module LINE with `body` as the body of its loop.

    Each keyword argument stands for the placeholder of its name in LINE.
    """
    return LINE.format(
        body=body,
        bounds=bounds,
        loop=loop,
        more=more,
        first=first,
        private=private,
        after=after,
    )


def test_renamed_unit_step_allows_openmp_private_arrays_to_expand():
    constants = dedent("""\
        module sizes
          integer, parameter :: stride = 1
        end module
        """)
    source = write_line_source(loop="1, m, width").replace(
        "implicit none",
        dedent("""\
            use sizes, only: width => stride
            implicit none"""),
    )

    _, records = expand_private_arrays(source, ["lines::smooth"], [constants])
    assert records[0].get("expanded")


def test_array_gets_dimension_for_loop_and_its_statements_get_loop_each_for_itself():
    text, records = expand_private_arrays(
        write_line_source(), ["lines::smooth"]
    )
    assert records == [
        {
            "procedure": "lines::smooth",
            "array": "line",
            "line": 11,
            "expanded": True,
            "loops": 1,
        }
    ]
    assert "REAL, allocatable :: line(:, :)\n" in text
    assert "integer :: fort_prv1_1\n" in text

    # It is allocated around the loop, for the loop's iterations, and no longer
    # named as private.
    assert (
        """allocate(line(0:n, 1:m))
do j = 1, m  !$fort private(i, j)
  do fort_prv1_1 = lbound(line,1), ubound(line,1)
    line(fort_prv1_1, j) = u(fort_prv1_1 - (lbound(line,1)) + (lbound(u,1)), j)
  end do
end do
do j = 1, m  !$fort private(i, j)
  do i = 1, n - 1
    u(i, j) = 0.5 * (line(i-1, j) + line(i+1, j))
  end do
end do
deallocate(line)
"""
        in text
    )

    # A directive may name the array for a loop that never touches it: that loop
    # stays as it is.
    idle = dedent("""\
        do j = 1, m  !$fort private(i, j, line)
          u(0, j) = 0
        end do
        """)
    text, records = expand_private_arrays(
        write_line_source(after=idle), ["lines::smooth"]
    )
    assert len(records) == 1
    assert text.count("allocate(line(") == 1
    assert idle in text

    # Nothing of it for a routine that is not selected, nor for an array of
    # constant size.
    assert expand_private_arrays(write_line_source(), ["lines::other"]) == (
        write_line_source(),
        [],
    )
    assert expand_private_arrays(
        write_line_source(bounds="0:8"), ["lines::smooth"]
    ) == (
        write_line_source(bounds="0:8"),
        [],
    )


def test_two_loops_that_stand_directly_in_one_another_both_carry_array():
    body = """  do i = 1, n - 1
    line(0) = u(i, j)
    u(i, j) = line(0) + size(line) + ubound(line, 1)
  end do"""
    text, records = expand_private_arrays(
        write_line_source(body), ["lines::smooth"]
    )
    assert "loops" in records[0]
    assert records[0]["loops"] == 2
    assert "REAL, allocatable :: line(:, :, :)\n" in text
    assert "allocate(line(0:n, 1:m, 1:n - 1))\n" in text

    # The bounds of its own dimension are what they were.
    assert (
        "    u(i, j) = line(0, j, i) + size(line, 1) + ubound(line, 1)\n"
        in text
    )

    # One statement gives the element its value and the next reads it.
    # The element is the iteration's own, so each statement gets the two loops.
    assert (
        """  do i = 1, n - 1
    line(0, j, i) = u(i, j)
  end do
end do
do j = 1, m  !$fort private(i, j)
  do i = 1, n - 1
    u(i, j) = line("""
        in text
    )


def test_logical_array_is_kept_as_ones_and_zeros():
    body = """  on = u(:, j) > 0
  if (j == 1) on(0:1) = .false.
  do i = 1, n - 1
    if (on(i) .and. .not. on(i-1)) u(i, j) = 0
    on(i) = on(i+1)
  end do"""
    text, records = expand_private_arrays(
        write_line_source(body, more="logical :: on(0:n)\n", private=", on"),
        ["lines::smooth"],
    )
    assert [
        (record["array"], record.get("expanded")) for record in records
    ] == [("on", True)]
    assert "integer, allocatable :: on(:, :)\n" in text
    assert (
        "    on(fort_prv1_1, j) = merge(1, 0, u(fort_prv1_1 - (lbound(on,1)) + (lbound(u,1)), j) > 0)\n"
        in text
    )
    assert (
        """\
  if (j == 1) then
    do fort_prv2_1 = 0, 1
      on(fort_prv2_1, j) = merge(1, 0, .FALSE.)
"""
        in text
    )
    assert (
        "    if ((on(i, j) /= 0) .and. .not. (on(i-1, j) /= 0)) u(i, j) = 0\n"
        in text
    )
    assert "    on(i, j) = merge(1, 0, (on(i+1, j) /= 0))\n" in text

    # A bit of each element is a value of each element.
    text, records = expand_private_arrays(
        write_line_source(
            "  on = btest(nint(u(:, j)), 0)\n  u(1, j) = merge(1., 0., on(1))",
            more="logical :: on(0:n)\n",
            private=", on",
        ),
        ["lines::smooth"],
    )
    assert records[0].get("expanded")
    assert (
        "    on(fort_prv1_1, j) = merge(1, 0, BTEST(NINT(u(fort_prv1_1 - (lbound(on,1)) + (lbound(u,1)), j)), 0))\n"
        in text
    )


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"after": "u(0, 1) = line(0)\n"}, "outside the loops"),
        ({"loop": "1, m, 2"}, "count by one"),
        ({"body": BODY + "\n  if (u(0, j) > 1) exit"}, None),
        (
            {
                "first": "contains_ = 0\n",
                "more": "integer :: contains_\n",
                "after": dedent("""\
                    contains
                    subroutine inner()
                    line = 0
                    end subroutine
                    """),
            },
            "internal procedure",
        ),
        ({"more": "real :: other(size(line))\n"}, "another declaration"),
        ({"body": "  m = m\n" + BODY}, "bounds of a loop"),
        # Statements that give a name a value without assigning it.
        ({"body": BODY + "\n  write(6, *, iostat=m) j"}, "bounds of a loop"),
        ({"body": BODY + "\n  open(newunit=m, file='f')"}, "bounds of a loop"),
        (
            {"body": BODY + "\n  print *, (u(m, j), m = 1, 2)"},
            "bounds of a loop",
        ),
        (
            {"body": BODY + "\n  do 10 m = 1, 2\n10 continue"},
            "bounds of a loop",
        ),
        (
            {"body": BODY + "\n  associate(a => m)\n  a = 1\n  end associate"},
            "bounds of a loop",
        ),
    ],
)
def test_array_that_is_more_than_iterations_own_stays_as_it_is(changes, reason):
    source = write_line_source(**changes)
    text, records = expand_private_arrays(source, ["lines::smooth"])
    if reason is None:
        # Leaving the loop early is no reason: the statements only stay together
        # in it.
        assert records[0].get("expanded")
        assert text.count("do j = 1, m  !$fort private(i, j)") == 1
        return
    assert text == source
    assert [
        (record["array"], reason in record.get("reason", ""))
        for record in records
    ] == [("line", True)]


# A module whose namelist group ``cfg`` has the module's ``k`` as its object.
SETTINGS = dedent("""\
    module settings
    implicit none
    integer :: k = 4
    namelist /cfg/ k
    end module
    """)

# A routine whose inner loop counts to ``k`` and reads the group ``cfg``.
READING = dedent("""\
    module lines
    {used}implicit none
    {module}contains
    subroutine smooth(u, n, m)
    integer, intent(in) :: n, m
    real, intent(inout) :: u(0:n, m)
    real :: line(0:n)
    integer :: i, j
    {routine}do j = 1, m  !$fort private(i, j, line)
      do i = 1, k
        line(i) = u(i, j)
        read(5, {group})
      end do
    end do
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("where", "sources"),
    [
        ({"routine": "integer :: k\nnamelist /cfg/ k\n"}, ()),
        ({"module": "integer :: k = 4\nnamelist /cfg/ k\n"}, ()),
        ({"used": "use settings\n"}, (SETTINGS,)),
        # The sources do not show what the group holds.
        ({"used": "use settings\n"}, ()),
    ],
)
@pytest.mark.parametrize("group", ["nml=cfg", "cfg"])
def test_namelist_read_changes_objects_of_its_group(where, sources, group):
    source = READING.format(
        **{"used": "", "module": "", "routine": "", **where}, group=group
    )
    text, records = expand_private_arrays(source, ["lines::smooth"], sources)
    assert text == source
    assert [(record["array"], record.get("reason")) for record in records] == [
        (
            "line",
            "the bounds of a loop around it change while the loops run",
        )
    ]


def test_namelist_read_leaves_what_its_group_does_not_hold_alone():
    source = READING.format(
        used="",
        module="integer :: k = 4, w\nnamelist /cfg/ w\n",
        routine="",
        group="nml=cfg",
    )
    _text, records = expand_private_arrays(source, ["lines::smooth"])
    assert [record.get("expanded") for record in records] == [True]


def test_logical_array_that_is_used_as_whole_stays_and_others_do_not():
    body = """  on = u(:, j) > 0
  line = u(:, j)
  if (any(on)) u(1, j) = line(1)"""
    text, records = expand_private_arrays(
        write_line_source(body, more="logical :: on(0:n)\n", private=", on"),
        ["lines::smooth"],
    )
    assert {
        record["array"]: record.get("reason", "expanded") for record in records
    } == {
        "line": "expanded",
        "on": "the LOGICAL array is used other than by its elements",
    }
    assert "logical :: on(0:n)\n" in text
    assert "  on = u(:, j) > 0\n" in text
    assert "REAL, allocatable :: line(:, :)\n" in text


def test_changing_bounds_are_taken_at_routine_start():
    text, _records = expand_private_arrays(
        write_line_source(bounds="0:nmod", first="call resize()\n"),
        ["lines::smooth"],
    )

    # The array was declared with the value the module's variable had then.
    assert "integer :: fort_prvb1\n" in text
    assert (
        dedent("""\
            fort_prvb1 = nmod
            call resize()
            allocate(line(0:fort_prvb1, 1:m))
            """)
        in text
    )


def test_statements_stay_in_one_run_of_loop_where_one_needs_what_another_leaves():
    # A scalar carries a value from the second statement to the third.
    body = """  line = u(:, j)
  s = line(0)
  do i = 1, n - 1
    u(i, j) = line(i) - s
  end do"""
    text, _records = expand_private_arrays(
        write_line_source(body), ["lines::smooth"]
    )
    assert text.count("do j = 1, m  !$fort private(i, j)") == 2
    assert (
        dedent("""\
            end do
            do j = 1, m  !$fort private(i, j)
              s = line(0, j)
              do i = 1, n - 1
            """)
        in text
    )

    # The array that is assigned belongs to another iteration than the one that
    # reads it.
    body = """  line = u(:, j)
  do i = 1, n - 1
    u(i, m + 1 - j) = line(i)
  end do"""
    text, _records = expand_private_arrays(
        write_line_source(body), ["lines::smooth"]
    )
    assert text.count("do j = 1, m  !$fort private(i, j)") == 1

    # A routine may do anything.
    body = """  line = u(:, j)
  call other(u, j)"""
    text, _records = expand_private_arrays(
        write_line_source(body), ["lines::smooth"]
    )
    assert text.count("do j = 1, m  !$fort private(i, j)") == 1


def test_statement_alone_under_condition_loops_leave_alone_takes_it_outside_them():
    body = """  line = u(:, j)
  if (n > 3) line(0:1) = 0
  if (present(w)) line = line * w(:, j)
  if (j > 3) line(1:2) = 1
  do i = 1, n - 1
    u(i, j) = line(i)
  end do"""
    source = (
        write_line_source(body)
        .replace("subroutine smooth(u, n, m)", "subroutine smooth(u, n, m, w)")
        .replace(
            "real :: s\n",
            dedent("""\
                real :: s
                real, intent(in), optional :: w(0:n, m)
                """),
        )
    )
    text, _records = expand_private_arrays(source, ["lines::smooth"])

    # A scalar the loops give no value, and whether an optional argument is
    # there, are known before the loops.
    assert (
        """  if (n > 3) then
do j = 1, m  !$fort private(i, j)
    do fort_prv2_1 = 0, 1
      line(fort_prv2_1, j) = 0
    end do
end do
  end if
  if (PRESENT(w)) then
do j = 1, m  !$fort private(i, j)
    do fort_prv3_1 = lbound(line,1), ubound(line,1)
"""
        in text
    )

    # The loop's own variable is not.
    assert (
        dedent("""\
            do j = 1, m  !$fort private(i, j)
              if (j > 3) then
                do fort_prv4_1 = 1, 2
            """)
        in text
    )


ROWS = dedent("""\
    module lines
    implicit none
    contains
    subroutine rows(u, v, w, n, m, l)
    integer, intent(in) :: n, m, l
    real, intent(inout) :: u(m, 0:n, l)
    real, intent(in) :: v(0:n, m), w(l, 0:n, m)
    real :: line(0:ubound(u,2))
    logical :: on(0:ubound(u,2))
    integer :: i, j, k
    do k = 1, l  !$fort private(i, j, k, line, on)
      do j = 1, m
        line = u(j, :, k)
        on = {mask} > 0
        do i = lbound(line, 1) + 1, {last} - 2
          if (on(i)) u(j, i, k) = 0.5 * (line(i-1) + line(i+1))
        end do
      end do
    end do
    end subroutine
    end module
    """)


def expand_rows(mask="u(j, :, k)", last="size(line)"):
    """
    Expand the private arrays of ROWS, with `mask` and `last` for its
    placeholders, and return the text.
    """
    return expand_private_arrays(
        ROWS.format(mask=mask, last=last), ["lines::rows"]
    )[0]


def test_array_filled_from_section_of_another_is_laid_out_like_that_one():
    text = expand_rows()

    # The loops' dimensions stand where the section has their variables, around
    # the array's own.
    assert (
        dedent("""\
            allocate(line(1:m, 0:ubound(u,2), 1:l))
            allocate(on(1:m, 0:ubound(u,2), 1:l))
            """)
        in text
    )
    assert (
        """    do fort_prv1_1 = lbound(line,2), ubound(line,2)
      line(j, fort_prv1_1, k) = u(j, fort_prv1_1 - (lbound(line,2)) + (lbound(u,2)), k)
    end do
"""
        in text
    )

    # An inquiry about the array's own dimension asks about the place it has
    # now.
    assert (
        """    do i = lbound(line, 2) + 1, size(line, 2) - 2
      if ((on(j, i, k) /= 0)) u(j, i, k) = 0.5 * (line(j, i-1, k) + line(j, i+1, k))
    end do
"""
        in text
    )

    # A section that does not name every loop's variable says nothing of a
    # layout: the other one decides.
    assert "allocate(on(1:m, 0:ubound(u,2), 1:l))\n" in expand_rows(
        mask="v(:, j)"
    )
    assert (
        "on(j, fort_prv2_1, k) = merge(1, 0, v(fort_prv2_1 - (lbound(on,2)) + (lbound(v,1)), j) > 0)"
        in expand_rows(mask="v(:, j)")
    )


def test_loops_dimensions_follow_arrays_own_where_no_one_layout_is_named():
    # Two sections that disagree, and an inquiry whose dimension is no number.
    for text in (
        expand_rows(mask="w(k, :, j)"),
        expand_rows(last="ubound(line, dim=1)"),
    ):
        assert (
            dedent("""\
                allocate(line(0:ubound(u,2), 1:l, 1:m))
                allocate(on(0:ubound(u,2), 1:l, 1:m))
                """)
            in text
        )
        assert (
            "line(fort_prv1_1, k, j) = u(j, fort_prv1_1 - (lbound(line,1)) + (lbound(u,2)), k)"
            in text
        )
        assert "u(j, i, k) = 0.5 * (line(i-1, k, j) + line(i+1, k, j))" in text


FILTER = dedent("""\
    module filters
    implicit none
    integer, parameter :: knd = 8
    contains
    subroutine smooth(u, flag, dir)
    real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
    integer, dimension(-2:,-2:,-2:), intent(in) :: flag
    integer, intent(in) :: dir
    real(knd), parameter :: w(-1:1) = [0.25_knd, 0.5_knd, 0.25_knd]
    real(knd) :: s
    integer :: i, j, k, ii, n1, n2, n3
    real(knd) :: tmp(-2:ubound(u,dir))
    n1 = ubound(u,1) - 3
    n2 = ubound(u,2) - 3
    n3 = ubound(u,3) - 3
    if (dir == 1) then
      !$omp parallel do private(i, j, k, ii, s, tmp)
      do k = 1, n3
        do j = 1, n2
          tmp = u(:,j,k)
          do i = 1, n1
            if (flag(i,j,k) == 0) then
              s = 0
              do ii = i-1, i+1
                s = s + w(ii-i) * tmp(ii)
              end do
              u(i,j,k) = s
            end if
          end do
        end do
      end do
      !$omp end parallel do
    else
      !$omp parallel do private(i, j, k, ii, s, tmp)
      do k = 1, n3
        do i = 1, n1
          tmp = u(i,:,k)
          do j = 1, n2
            if (flag(i,j,k) == 0) then
              s = 0
              do ii = j-1, j+1
                s = s + w(ii-j) * tmp(ii)
              end do
              u(i,j,k) = s
            end if
          end do
        end do
      end do
      !$omp end parallel do
    end if
    end subroutine
    end module
    """)


def test_filter_with_line_buffer_becomes_entries_whose_loops_all_run_at_once(
    tmp_path,
):
    source = tmp_path / "filters.f90"
    source.write_text(FILTER)
    result = prepare(
        ResidentProject((source,), Selection(("filters::smooth",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert [
        (record["array"], record["expanded"], record["loops"])
        for record in result["private_arrays"]
    ] == [
        ("tmp", True, 2),
        ("tmp", True, 2),
    ]

    # The copy of the lines and the filtering are nests of their own, and none
    # stays on the host.
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (4, [])
    plans = read_execution_plans(result)
    schedules = [
        names.split(",")
        for plan in plans
        for names in re.findall(r"schedule fastest-first \[(.*?)\]", plan)
    ]
    assert [len(names) for names in schedules] == [3, 3, 3, 3]

    # Each branch allocates the buffer for its own loops; the domain lends both.
    assert result["temporaries"] == [
        {"procedure": "filters::smooth", "name": "tmp"}
    ]
    assert result["audit"] == []
    text = (tmp_path / "prepared/sources/filters.f90").read_text()
    assert (
        text.count("call resident%work(")
        == text.count("call resident%work_done(tmp)")
        == 2
    )

    # The copy gives every element of the buffer a value, which the entry says:
    # what reads it next needs no more.
    for entry in result["entries"]:
        assert not re.search(
            r"fort_effect_\w*_tmp\.flags \|= FORT_SCOPE_WRITE_ALL;",
            (Path(entry) / "shared_entry.cu").read_text(),
        )


# The same work with the line handed to an internal routine, and with a
# LOGICAL buffer beside the REAL one.
EXCHANGE = dedent("""\
    module exchange
    implicit none
    integer, parameter :: knd = 8
    integer :: btype(6) = [1, 0, 0, 1, 0, 0]
    contains
    subroutine smooth(u, flag, dir)
    real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
    integer, dimension(-2:,-2:,-2:), intent(in) :: flag
    integer, intent(in) :: dir
    real(knd), parameter :: w1 = 9._knd/32, w3 = -1._knd/32
    integer :: i, j, k, n(3)
    logical :: open_lo, open_hi
    real(knd) :: tmp(-2:ubound(u,dir))
    logical :: act(-2:ubound(u,dir))
    n = ubound(u) - 3
    open_lo = btype(2*dir-1) == 1
    open_hi = btype(2*dir) == 1
    if (dir == 1) then
      !$omp parallel do private(i, j, k, tmp, act)
      do k = 1, n(3)
        do j = 1, n(2)
          tmp = u(:,j,k)
          act = flag(:,j,k) <= 0
          call line(u(:,j,k), tmp, act)
        end do
      end do
      !$omp end parallel do
    else
      !$omp parallel do private(i, j, k, tmp, act)
      do k = 1, n(3)
        do i = 1, n(1)
          tmp = u(i,:,k)
          act = flag(i,:,k) <= 0
          call line(u(i,:,k), tmp, act)
        end do
      end do
      !$omp end parallel do
    end if
    contains
      subroutine line(new, tmp, act)
        real(knd), intent(inout) :: new(-2:)
        real(knd), intent(in) :: tmp(-2:)
        logical, intent(inout) :: act(-2:)
        integer :: m
        real(knd) :: d
        if (.not. open_lo) act(-2:0) = .false.
        if (.not. open_hi) act(n(dir)+1:) = .false.
        do m = 1, n(dir)
          if (.not. act(m)) cycle
          d = 0
          if (act(m-1)) then
            d = d + w1 * (tmp(m-1) - tmp(m))
            if (act(m-2) .and. act(m-3)) d = d + w3 * (tmp(m-3) - tmp(m))
          end if
          if (act(m+1)) then
            d = d + w1 * (tmp(m+1) - tmp(m))
            if (act(m+2) .and. act(m+3)) d = d + w3 * (tmp(m+3) - tmp(m))
          end if
          new(m) = tmp(m) + d
        end do
      end subroutine line
    end subroutine
    end module
    """)


def test_entries_filter_line_passed_to_internal_routine(
    tmp_path,
):
    source = tmp_path / "exchange.f90"
    source.write_text(EXCHANGE)
    selection = Selection(("exchange::smooth",), inline=("*::smooth::line",))
    result = prepare(
        ResidentProject((source,), selection),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert [record.get("inlined") for record in result["inlined"]] == [
        True,
        True,
    ]
    assert [
        (record["array"], record["loops"])
        for record in result["private_arrays"]
    ] == [
        ("act", 2),
        ("tmp", 2),
        ("act", 2),
        ("tmp", 2),
    ]
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (10, [])

    # Both buffers are lent, the LOGICAL one as the INTEGER array it is kept as.
    assert result["temporaries"] == [
        {"procedure": "exchange::smooth", "name": "act"},
        {"procedure": "exchange::smooth", "name": "tmp"},
    ]
    text = (tmp_path / "prepared/sources/exchange.f90").read_text()
    assert "INTEGER, POINTER, CONTIGUOUS :: act(:, :, :)\n" in text

    # The copies and the filtering run all their loops at once, and so do the
    # two that close a line at a boundary of the field: their conditions are
    # those of the whole call, and stand outside the loops.
    plans = read_execution_plans(result)
    schedules = [
        len(names.split(","))
        for plan in plans
        for names in re.findall(r"schedule fastest-first \[(.*?)\]", plan)
    ]
    assert schedules == [3] * 10


def write_counted_loop(
    limit, statement, *, routine="", internal=False, after="", **kwargs
):
    """Write nested loops with an optional module or internal routine."""
    if internal:
        after = dedent("""\
            contains
            {routine}""").format(routine=routine)

    source = write_line_source(
        dedent(f"""\
            do i = 1, {limit}
              line(i) = u(i, j)
              {statement}
            end do"""),
        after=after,
        **kwargs,
    )
    if internal:
        return source
    return source.replace("end module", f"{routine}end module")


def assert_refused(source, reason):
    """Expect the loop to stay unchanged for this reason."""
    text, records = expand_private_arrays(source, ["lines::smooth"])
    assert text == source
    assert records[0].get("reason") == reason


CHANGING = "the bounds of a loop around it change while the loops run"


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("changes_bound", [False, True])
def test_loop_call_may_change_module_or_host_bound(internal, changes_bound):
    limit = "k" if internal else "nmod"
    changed = limit if changes_bound else "other"
    source = write_counted_loop(
        limit,
        "call bump()",
        more="integer :: k\n",
        first="k = 1\n",
        routine=dedent(f"""\
            subroutine bump()
              integer :: other
              {changed} = 4
            end subroutine
            """),
        internal=internal,
    )
    if changes_bound:
        assert_refused(source, CHANGING)
    else:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")


def test_function_in_body_changes_module_bound():
    source = write_counted_loop(
        "nmod",
        "s = bump()",
        routine=dedent("""\
            integer function bump()
              nmod = nmod + 1
              bump = nmod
            end function
            """),
    )
    assert_refused(source, CHANGING)


@pytest.mark.parametrize(
    ("limit", "call", "expanded"),
    [
        ("nmod", "call missing()", False),
        ("k", "call missing(k)", False),
        ("k", "call missing()", True),
    ],
)
def test_unknown_call_may_change_only_bounds_it_reaches(limit, call, expanded):
    source = write_counted_loop(
        limit,
        call,
        more="integer :: k\n",
        first="k = n\n",
    )
    if expanded:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, CHANGING)


def test_call_may_change_bound_through_pointer():
    source = write_counted_loop(
        "k",
        "call bump()",
        more=dedent("""\
            integer, target :: k
            integer, pointer :: p
            """),
        first=dedent("""\
            k = 1
            p => k
            """),
        internal=True,
        routine=dedent("""\
            subroutine bump()
              p = p + 1
            end subroutine
            """),
    )
    assert_refused(source, CHANGING)


CALLING = "a bound of a loop around it calls a function"


@pytest.mark.parametrize(
    ("effect", "expanded"),
    [
        ("", True),
        ("nmod = 4", False),
        ("call missing()", False),
        ("p = 4", False),
    ],
)
def test_bound_function_needs_known_summary_without_changes(effect, expanded):
    source = write_counted_loop(
        "width()",
        "",
        routine=dedent(f"""\
            integer function width()
              {effect}
              width = 4
            end function
            """),
    ).replace(
        "integer :: nmod",
        dedent("""\
            integer :: nmod
            integer, pointer :: p"""),
    )
    if expanded:
        text, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
        assert "allocate(line(0:n, 1:m, 1:width()))" in text
    else:
        assert_refused(source, CALLING)


@pytest.mark.parametrize(
    "effect", ["print *, 4", "stop", "error stop", "flush(6)"]
)
def test_bound_cannot_repeat_input_output_or_stop_through_calls(effect):
    source = write_counted_loop(
        "width()",
        "",
        routine=dedent(f"""\
            integer function width()
              call report()
              width = 4
            end function
            subroutine report()
              if (nmod == 0) {effect}
            end subroutine
            """),
    )
    assert_refused(source, CALLING)


def test_bound_cannot_repeat_internal_function():
    source = write_counted_loop(
        "width()",
        "",
        internal=True,
        routine=dedent("""\
            integer function width()
              width = n
            end function
            """),
    )
    assert_refused(source, CALLING)


@pytest.mark.parametrize(
    ("statement", "expanded"),
    [
        ("s = 0", True),
        ("k = 2", False),
        ("call reset()", False),
        ("call reset_common()", False),
    ],
)
def test_bound_function_requires_stable_arguments_module_and_common(
    statement, expanded
):
    source = write_counted_loop(
        "width(k)",
        statement,
        more="integer :: k\n",
        first="k = n\n",
        routine=dedent("""\
            integer function width(size)
              integer, intent(in) :: size
              width = size
            end function
            subroutine reset()
              nmod = 2
            end subroutine
            subroutine reset_common()
              integer :: value
              common /state/ value
              value = 2
            end subroutine
            """),
    )
    if expanded:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, CALLING)


@pytest.mark.parametrize(
    ("effect", "expanded"),
    [("call log_step()", True), ("k = k + 1", False), ("!$ k = k + 1", False)],
)
def test_prepare_follows_calls_across_sources_without_assumptions(
    tmp_path, effect, expanded
):
    sizes = tmp_path / "sizes.f90"
    sizes.write_text(
        dedent(f"""\
        module sizes
          integer :: k = 4
        contains
          subroutine report()
            {effect}
          end subroutine
        end module
        """)
    )
    lines = tmp_path / "lines.f90"
    lines.write_text(
        dedent("""\
        module lines
          use sizes, only: width => k, report
          implicit none
        contains
          subroutine smooth(u, n, m)
            integer, intent(in) :: n, m
            real, intent(inout) :: u(0:n, m)
            real :: line(0:n)
            integer :: i, j
            !$omp parallel do private(i, j, line)
            do j = 1, m
              do i = 1, width
                line(i) = u(i, j)
                call report()
              end do
            end do
            !$omp end parallel do
          end subroutine
        end module
        """)
    )
    selection = Selection(("lines::smooth",), outside_code=("log_step",))
    result = prepare(
        ResidentProject((sizes, lines), selection),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    (record,) = result["private_arrays"]
    assert record["array"] == "line"
    assert record.get("expanded", False) == expanded


def test_unknown_function_may_change_bound_handed_by_associate_name():
    source = write_counted_loop(
        "k",
        dedent("""\
            associate (length => k)
              s = missing(arg=length)
            end associate"""),
        more=dedent("""\
            integer :: k
            interface
              real function missing(arg)
                integer :: arg
              end function
            end interface
            """),
        first="k = 1\n",
    )
    assert_refused(source, CHANGING)


def test_call_may_change_variable_that_associate_bound_names():
    source = write_counted_loop(
        "length",
        "call bump()",
        first="associate (length => nmod)\n",
        routine=dedent("""\
            subroutine bump()
              nmod = nmod + 1
            end subroutine
            """),
        after="end associate\n",
    )
    assert_refused(source, CHANGING)


def test_intrinsic_bound_stays_allowed_when_loop_changes_module_variable():
    source = write_counted_loop("min(n, size(u, 1))", "nmod = 1")
    _, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")


def test_bound_function_must_leave_actual_argument_unchanged():
    source = write_counted_loop(
        "width(k)",
        "",
        more="integer :: k\n",
        first="k = 1\n",
        routine=dedent("""\
            integer function width(size)
              integer, intent(inout) :: size
              size = size + 1
              width = size
            end function
            """),
    )
    assert_refused(source, CALLING)


@pytest.mark.parametrize("statement", ["k = k + 1", "call bump(k)"])
@pytest.mark.parametrize("block", [False, True])
def test_loop_changes_implicit_or_block_bound(statement, block):
    source = write_counted_loop(
        "k",
        statement,
        first=dedent("""\
            block
            integer :: k
            k = 1
            """)
        if block
        else "k = 1\n",
        after="end block\n" if block else "",
        routine=dedent("""\
            subroutine bump(x)
              integer :: x
              x = x + 1
            end subroutine
            """),
    )
    if not block:
        source = source.replace("implicit none", "")

    assert_refused(source, CHANGING)


@pytest.mark.parametrize("block", ["state", "", "other"])
def test_loop_call_writes_common_bound_under_another_name(block):
    source = write_counted_loop(
        "k",
        "call bump()",
        more=dedent(f"""\
            integer :: k
            common /{block}/ k
            """),
        first="k = 1\n",
        routine=dedent(f"""\
            subroutine bump()
              integer :: extent
              common /{"STATE" if block else ""}/ extent
              extent = 2
            end subroutine
            """),
    )
    if block == "other":
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, CHANGING)


@pytest.mark.parametrize("changed", ["extent", "alias"])
@pytest.mark.parametrize(
    "storage",
    [
        dedent("""\
            common /state/ extent
            equivalence (alias, extent)
            """),
        dedent("""\
            equivalence (alias, extent)
            common /state/ extent
            """),
    ],
)
def test_bound_function_requires_unchanged_common_with_equivalence(
    storage, changed
):
    source = write_counted_loop(
        "width()",
        "call reset()",
        routine=dedent("""\
            integer function width()
              width = 4
            end function
            subroutine reset()
              integer :: extent, alias
              {storage}
              {changed} = 2
            end subroutine
            """).format(storage=storage, changed=changed),
    )
    assert_refused(source, CALLING)


@pytest.mark.parametrize(
    ("statement", "effect", "changes_bound"),
    [
        ("!$ call bump()", "nmod = 2", True),
        ("call bump()", "!$ nmod = 2", True),
        ("!$ call bump()", "other = 2", False),
    ],
)
def test_loop_follows_openmp_only_changes(statement, effect, changes_bound):
    source = write_counted_loop(
        "nmod",
        statement,
        first="nmod = 1\n",
        routine=dedent(f"""\
            subroutine bump()
              integer :: other
              {effect}
            end subroutine
            """),
    )
    if changes_bound:
        assert_refused(source, CHANGING)
    else:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")


def test_bound_cannot_repeat_openmp_only_output():
    source = write_counted_loop(
        "width()",
        "",
        routine=dedent("""\
            integer function width()
              !$ print *, 'oops'
              width = 4
            end function
            """),
    )
    assert_refused(source, CALLING)
