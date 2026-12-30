"""Which values later statements read before they set them."""

from textwrap import dedent

import pytest
from fparser.two.Fortran2003 import Name
from fparser.two.utils import walk

from compiler.frontend.control_flow import ControlFlow, Effects
from compiler.frontend.syntax import (
    find_do_counter,
    get_assignment_target,
    get_assignment_value,
    kind_of,
    list_children,
    parse_fortran,
    require_part,
)

READ, NOT_READ, UNKNOWN = "read", "not read", "unknown"


def _list_names(node):
    return {str(name).lower() for name in walk(node, Name)}


def _describe(part):
    """Look values up by name. A CALL may do anything with what it names."""
    if kind_of(part) == "Assignment_Stmt":
        target = get_assignment_target(part)
        if kind_of(target) == "Name":
            return Effects(
                reads=_list_names(get_assignment_value(part)),
                sets=_list_names(target),
            )
    if kind_of(part) == "Loop_Control" and (counter := find_do_counter(part)):
        return Effects(reads=_list_names(counter.limits), sets={counter.name})
    if kind_of(part) == "Call_Stmt":
        return Effects(unsure=_list_names(part))
    return Effects(reads=_list_names(part))


_ROUTINE = dedent("""\
    subroutine work(x, y, k)
    {}
    end subroutine
    """)

_NEST = dedent("""\
    do i = 1, 5
      p = x(i)
    end do
    """)


def _parse_statements(statements):
    """Parse ``statements``, where ``NEST`` stands for one that sets ``p``."""
    text = _ROUTINE.format(dedent(statements)).replace("NEST\n", _NEST)
    (routine,) = list_children(parse_fortran(text))
    return list_children(require_part(routine, "Execution_Part"))


def _find_nests(statements):
    """Find the **Nests** that count with ``i``."""
    return [
        loop
        for loop in walk(statements)
        if kind_of(loop) == "Block_Nonlabel_Do_Construct"
        and (counter := find_do_counter(loop)) is not None
        and counter.name == "i"
    ]


def _find_later_reads(statements, *values):
    nodes = _parse_statements(statements)
    return ControlFlow(nodes).find_later_reads(
        _find_nests(nodes), values, _describe
    )


def _check(statements, answer):
    """Check whether a statement after the Nest reads its ``p``."""
    reads = _find_later_reads(statements, "p")
    assert reads == (
        {"p"} if answer == READ else set(),
        {"p"} if answer == UNKNOWN else set(),
    )


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do trip = 1, 2
              y = p
              NEST
            end do
            """,
            READ,
            id="next-trip",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              p = 3
              y = p
              NEST
            end do
            """,
            NOT_READ,
            id="each-trip-sets",
        ),
        pytest.param(
            """\
            NEST
            do j = 1, k
              p = 3
            end do
            y = p
            """,
            READ,
            id="no-trip",
        ),
        pytest.param(
            """\
            NEST
            do p = 1, k
              y = p
            end do
            y = p
            """,
            NOT_READ,
            id="loop-variable",
        ),
        pytest.param(
            """\
            NEST
            do p = p, k
            end do
            """,
            READ,
            id="bounds-below",
        ),
        pytest.param(
            """\
            do trip = 1, p
              NEST
            end do
            """,
            NOT_READ,
            id="bounds-around",
        ),
        pytest.param(
            """\
            NEST
            do concurrent (j = 1:3, j /= p)
            end do
            """,
            READ,
            id="do-concurrent",
        ),
        pytest.param(
            """\
            do while (p > 0)
              NEST
            end do
            """,
            READ,
            id="condition-around",
        ),
        pytest.param(
            """\
            do while (p > 0)
              NEST
              p = 3
            end do
            """,
            NOT_READ,
            id="set-before-condition",
        ),
        pytest.param(
            """\
            do
              NEST
            end do
            y = p
            """,
            NOT_READ,
            id="endless-loop",
        ),
        pytest.param(
            """\
            do 10 trip = 1, 2
              y = p
              do 10 j = 1, k
                NEST
            10 p = 3
            """,
            NOT_READ,
            id="loops-that-share-end",
        ),
    ],
)
def test_loop_may_run_no_trip_or_another(statements, answer):
    _check(statements, answer)


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            NEST
            if (k == 1) then
              p = 1
            else if (p > 0) then
              p = 2
            end if
            """,
            READ,
            id="second-condition",
        ),
        pytest.param(
            """\
            NEST
            if (k == 1) then
              p = 1
            else if (k == 2) then
              p = 2
            end if
            y = p
            """,
            READ,
            id="no-else",
        ),
        pytest.param(
            """\
            NEST
            if (k == 1) then
              p = 1
            else
              p = 3
            end if
            y = p
            """,
            NOT_READ,
            id="every-branch-sets",
        ),
        pytest.param(
            """\
            if (k == 1) then
              NEST
            else if (p > 0) then
              y = p
            end if
            """,
            NOT_READ,
            id="other-branch-reads",
        ),
        pytest.param(
            """\
            NEST
            if (k == 1) p = 3
            y = p
            """,
            READ,
            id="if-statement",
        ),
        pytest.param(
            """\
            NEST
            select case (k)
            case (1)
              p = 1
            end select
            y = p
            """,
            READ,
            id="no-default",
        ),
        pytest.param(
            """\
            NEST
            select case (k)
            case default
              p = 2
            case (1)
              p = 1
            end select
            y = p
            """,
            NOT_READ,
            id="every-case-sets",
        ),
        pytest.param(
            """\
            NEST
            select case (p)
            case default
            end select
            """,
            READ,
            id="selector",
        ),
        pytest.param(
            """\
            NEST
            select type (y)
            class default
              p = 2
            end select
            y = p
            """,
            NOT_READ,
            id="select-type",
        ),
    ],
)
def test_one_branch_runs(statements, answer):
    _check(statements, answer)


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do
              NEST
              if (k == 1) exit
              p = 3
            end do
            y = p
            """,
            READ,
            id="exit",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              y = p
              NEST
              if (k == 1) cycle
              p = 3
            end do
            """,
            READ,
            id="cycle",
        ),
        pytest.param(
            """\
            Outer: do trip = 1, 2
              y = p
              do while (k > 0)
                NEST
                if (k == 1) cycle outer
                p = 3
              end do
              p = 3
            end do outer
            """,
            READ,
            id="name-of-outer-loop",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              NEST
              pick: select case (k)
              case default
                exit
              end select pick
              p = 4
            end do
            y = p
            """,
            READ,
            id="exit-without-name-leaves-loop",
        ),
        pytest.param(
            """\
            NEST
            if (k == 1) return
            p = 3
            y = p
            """,
            NOT_READ,
            id="return",
        ),
        pytest.param(
            """\
            NEST
            stop p
            """,
            READ,
            id="stop-code",
        ),
    ],
)
def test_control_leaves_loop_or_routine(statements, answer):
    _check(statements, answer)


@pytest.mark.parametrize(
    ("opening", "ending"),
    [
        ("blk: if (k > 0) then", "end if blk"),
        ("blk: block", "end block blk"),
        ("blk: associate (z => k)", "end associate blk"),
        ("blk: critical", "end critical blk"),
        ("blk: select case (k); case default", "end select blk"),
        ("blk: select type (y); class default", "end select blk"),
    ],
)
def test_named_exit_leaves_construct(opening, ending):
    statements = f"""\
        {opening}
          NEST
          ! The parser takes this comment for a declaration in a BLOCK.
          if (k == 1) exit blk
          p = 3
        {ending}
        y = p
        """
    _check(statements, READ)
    _check(statements.replace("exit blk", "y = 1"), NOT_READ)


@pytest.mark.parametrize(
    "statement",
    [
        "goto 10",
        "goto (10, 20), k",
        "if (k) 10, 20, 10",
        "read (5, *, end=10) n",
        "open (7, err=10)",
        "call leave(*10)",
        "entry other(x)",
        "include 'more.inc'",
    ],
)
def test_other_ways_of_control_are_unknown(statement):
    ending = "10 continue\n20 continue\ny = p"
    _check(f"NEST\n{statement}\np = 3\n{ending}", UNKNOWN)
    _check(f"NEST\np = 3\n{statement}\n{ending}", NOT_READ)

    # Neither the statement nor its label matters where control does not come
    # from the Nest.
    _check(f"{statement}\n{ending}\nNEST", NOT_READ)

    nested = f"do i = 1, 5\n  p = x(i)\n  {statement}\nend do"
    _check(f"{nested}\n{ending}", UNKNOWN)


@pytest.mark.parametrize(
    "statement", ["write (*, 10) k", "write (*, fmt=10) k", "print 10, k"]
)
def test_label_of_format_leads_nowhere(statement):
    _check(f"NEST\n{statement}\np = 3\n10 format (i0)\ny = p", NOT_READ)


def test_include_line_that_begins_block_is_unknown():
    _check("NEST\nblock\n  include 'more.inc'\nend block", UNKNOWN)


def test_nest_in_construct_that_is_not_followed_is_unknown():
    _check(
        """\
        select rank (x)
        rank (1)
          NEST
        end select
        """,
        UNKNOWN,
    )


def test_certain_read_counts_before_unknown_one():
    _check("NEST\nif (k == 1) call step(p)\ny = p", READ)
    _check("NEST\ncall step(p)\ny = p", UNKNOWN)


def test_adjacent_nests_count_as_one():
    # The second nest reads what the first one sets.
    nests = "NEST\ndo i = 1, 5\n  y = p\nend do\n"
    _check(nests, NOT_READ)
    _check(nests + "y = p", READ)


def test_each_value_has_answer_of_its_own():
    reads = _find_later_reads(
        """\
        NEST
        p = 3
        y = p + q
        call step(r)
        """,
        *"pqr",
    )
    assert reads == ({"q"}, {"r"})


@pytest.mark.parametrize(
    ("statements", "names"),
    [
        ("p = x(1)\ny = p", set()),
        ("if (k == 1) p = x(1)\ny = p", {"p"}),
    ],
)
def test_first_reads_start_at_first_statement(statements, names):
    flow = ControlFlow(_parse_statements(statements))
    assert flow.find_first_reads(["p"], _describe) == (names, set())
