"""Which values later statements read before they set them."""

from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.Fortran2003 import Assignment_Stmt, Name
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


def _list_names(node):
    return {str(name).lower() for name in walk(node, Name)}


def _describe(part):
    """Look values up by name alone, as each statement writes them."""
    if isinstance(part, Assignment_Stmt):
        target = get_assignment_target(part)
        if kind_of(target) == "Name":
            return Effects(
                reads=_list_names(get_assignment_value(part)),
                sets=_list_names(target),
            )
    if kind_of(part) == "Loop_Control" and (counter := find_do_counter(part)):
        return Effects(reads=_list_names(counter.limits), sets={counter.name})
    return Effects(reads=_list_names(part))


def _parse_statements(statements, ending="end subroutine"):
    source = f"subroutine work(x, y, k)\n{dedent(statements)}\n{ending}"
    (routine,) = list_children(parse_fortran(source))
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


def _write_answer(read):
    """
    Write the statement that reads a value, the same after "unknown:", or "not
    read".
    """
    if read is None:
        return "not read"
    text, *_ = str(read.statement).lower().splitlines()
    return text if read.certain else f"unknown: {text}"


def _find_later_read(statements, describe=_describe, **ending):
    """Answer for ``p`` after the **Nests** that count with ``i``."""
    nodes = _parse_statements(statements, **ending)
    reads = ControlFlow(nodes).find_later_reads(
        _find_nests(nodes), ["p"], describe
    )
    return _write_answer(reads.get("p"))


def test_next_statement_reads_value():
    assert (
        _find_later_read("""\
            do i = 1, 5; p = x(i); end do
            y = p
            """)
        == "y = p"
    )


def test_assignment_protects_later_read():
    assert (
        _find_later_read("""\
            do i = 1, 5; p = x(i); end do
            p = 3
            y = p
            """)
        == "not read"
    )


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do trip = 1, 2
              y = p
              do i = 1, 5; p = x(i); end do
            end do
            """,
            "y = p",
            id="next-trip",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              p = 3
              y = p
              do i = 1, 5; p = x(i); end do
            end do
            """,
            "not read",
            id="each-trip-sets",
        ),
        pytest.param(
            """\
            y = p
            do trip = 1, 2
              do i = 1, 5; p = x(i); end do
            end do
            """,
            "not read",
            id="before-loop",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do j = 1, k
              p = 3
            end do
            y = p
            """,
            "y = p",
            id="zero-trips",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do j = 1, k
              p = 3
              y = p
            end do
            """,
            "not read",
            id="within-trip",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do p = 1, k
              y = p
            end do
            y = p
            """,
            "not read",
            id="loop-variable",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do p = p, k
            end do
            """,
            "do p = p, k",
            id="bounds",
        ),
        pytest.param(
            """\
            do trip = 1, p
              do i = 1, 5; p = x(i); end do
            end do
            """,
            "not read",
            id="bounds-around-nest",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do concurrent (j = 1:k)
              p = 3
            end do
            y = p
            """,
            "y = p",
            id="concurrent-sets",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do concurrent (j = 1:3, j /= p)
            end do
            """,
            "do concurrent (j = 1 : 3, j /= p)",
            id="concurrent-mask",
        ),
    ],
)
def test_counted_loop_may_run_no_trip_or_another(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do while (p > 0)
              do i = 1, 5; p = x(i); end do
            end do
            """,
            "do while (p > 0)",
            id="around-nest",
        ),
        pytest.param(
            """\
            do while (p > 0)
              do i = 1, 5; p = x(i); end do
              p = 3
            end do
            """,
            "not read",
            id="set-before-condition",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do while (p > 0)
              p = 0
            end do
            """,
            "do while (p > 0)",
            id="after-nest",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do while (k > 0)
              p = 0
            end do
            y = p
            """,
            "y = p",
            id="zero-trips",
        ),
        pytest.param(
            """\
            do while (k > 0)
              y = p
              do i = 1, 5; p = x(i); end do
            end do
            """,
            "y = p",
            id="next-trip",
        ),
    ],
)
def test_do_while_reads_condition_before_each_trip(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do
              y = p
              do i = 1, 5; p = x(i); end do
            end do
            """,
            "y = p",
            id="next-trip",
        ),
        pytest.param(
            """\
            do
              p = 3
              y = p
              do i = 1, 5; p = x(i); end do
            end do
            """,
            "not read",
            id="each-trip-sets",
        ),
        pytest.param(
            """\
            do
              do i = 1, 5; p = x(i); end do
            end do
            y = p
            """,
            "not read",
            id="never-ends",
        ),
    ],
)
def test_plain_do_repeats_without_end(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (p > 0) then
            end if
            """,
            "if (p > 0) then",
            id="condition",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) then
              p = 1
            else if (p > 0) then
              p = 2
            end if
            """,
            "else if (p > 0) then",
            id="second-condition",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) then
              p = 1
            else if (k == 2) then
              p = 2
            end if
            y = p
            """,
            "y = p",
            id="no-else",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) then
              p = 1
            else if (k == 2) then
              p = 2
            else
              p = 3
            end if
            y = p
            """,
            "not read",
            id="every-branch-sets",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) then
              p = 1
            else if (k == 2) then
              y = 2
            else
              p = 3
            end if
            y = p
            """,
            "y = p",
            id="one-branch-does-not",
        ),
        pytest.param(
            """\
            if (k == 1) then
              do i = 1, 5; p = x(i); end do
            else if (p > 0) then
              y = p
            else
              y = p
            end if
            """,
            "not read",
            id="other-branches-read",
        ),
        pytest.param(
            """\
            if (k == 1) then
              do i = 1, 5; p = x(i); end do
            else
              p = 3
            end if
            y = p
            """,
            "y = p",
            id="other-branch-sets",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              if (k == trip) then
                do i = 1, 5; p = x(i); end do
              else
                y = p
              end if
            end do
            """,
            "y = p",
            id="other-branch-in-next-trip",
        ),
    ],
)
def test_one_branch_of_if_runs(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (p > 0) k = 1
            """,
            "if (p > 0) k = 1",
            id="condition",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) y = p
            """,
            "if (k == 1) y = p",
            id="action-reads",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) p = 3
            y = p
            """,
            "y = p",
            id="action-sets",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            p = 3
            if (k == 1) y = p
            """,
            "not read",
            id="set-before",
        ),
    ],
)
def test_logical_if_may_skip_its_statement(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            select case (p)
            case default
            end select
            """,
            "select case (p)",
            id="selector",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            select case (k)
            case (1)
              p = 1
            case (2:4, 7)
              p = 2
            end select
            y = p
            """,
            "y = p",
            id="no-default",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            pick: select case (k)
            case default pick
              p = 1
            case (2:4, 7) pick
              p = 2
            end select pick
            y = p
            """,
            "not read",
            id="every-case-sets",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            select case (k)
            case default
              p = 1
            case (2)
              y = 2
            end select
            y = p
            """,
            "y = p",
            id="one-case-does-not",
        ),
        pytest.param(
            """\
            select case (k)
            case (1)
              do i = 1, 5; p = x(i); end do
            case (2)
              y = p
            case default
              y = p
            end select
            """,
            "not read",
            id="other-cases-read",
        ),
        pytest.param(
            """\
            select case (k)
            case (1)
              do i = 1, 5; p = x(i); end do
            case default
              p = 3
            end select
            y = p
            """,
            "y = p",
            id="other-case-sets",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              y = p
              do i = 1, 5; p = x(i); end do
              select case (trip)
              case (1)
                p = 3
              end select
            end do
            """,
            "y = p",
            id="no-default-in-next-trip",
        ),
    ],
)
def test_one_case_runs_or_none_without_default(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            10 continue
            y = p
            do i = 1, 5; p = x(i); end do
            goto 10
            """,
            "y = p",
            id="backward",
        ),
        pytest.param(
            """\
            10 y = p
            do i = 1, 5; p = x(i); end do
            if (k < 2) go to 10
            """,
            "y = p",
            id="backward-conditional",
        ),
        pytest.param(
            """\
            y = p
            10 p = 3
            y = p
            do i = 1, 5; p = x(i); end do
            if (k < 2) goto 10
            """,
            "not read",
            id="backward-to-assignment",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            goto 20
            p = 3
            20 continue
            y = p
            """,
            "y = p",
            id="over-assignment",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 0) goto 20
            p = 3
            20 continue
            y = p
            """,
            "y = p",
            id="over-assignment-conditional",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            goto 20
            y = p
            20 continue
            """,
            "not read",
            id="over-read",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            goto 20
            10 y = p
            20 if (k == 1) then
              p = 3
            else
              goto 10
            end if
            """,
            "y = p",
            id="to-construct",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) then
              if (x(1) > 0) goto 20
              p = 1
            else
              p = 2
            20 end if
            y = p
            """,
            "y = p",
            id="to-end-if",
        ),
    ],
)
def test_goto_leads_to_label(statements, answer):
    assert _find_later_read(statements) == answer


def test_goto_leads_to_end_of_routine():
    assert (
        _find_later_read(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) goto 99
            p = 3
            y = p
            """,
            ending="99 end subroutine",
        )
        == "not read"
    )


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            10 y = p
            20 continue
            do i = 1, 5; p = x(i); end do
            goto (20, 10), k
            """,
            "y = p",
            id="computed-backward",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            goto (10, 20), k
            y = p
            10 continue
            20 continue
            """,
            "y = p",
            id="computed-falls-through",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            goto (10, 20), p
            10 continue
            20 continue
            """,
            "go to (10, 20), p",
            id="computed-index",
        ),
        pytest.param(
            """\
            10 p = 3
            20 continue
            do i = 1, 5; p = x(i); end do
            goto (10, 20), k
            p = 3
            y = p
            """,
            "not read",
            id="computed-set-on-each-way",
        ),
        pytest.param(
            """\
            10 y = p
            20 continue
            do i = 1, 5; p = x(i); end do
            if (k) 10, 20, 30
            30 continue
            """,
            "y = p",
            id="arithmetic-backward",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k) 10, 20, 30
            y = p
            10 continue
            20 continue
            30 continue
            """,
            "not read",
            id="arithmetic-never-falls-through",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (p) 10, 10, 10
            10 continue
            """,
            "if (p) 10, 10, 10",
            id="arithmetic-expression",
        ),
    ],
)
def test_statement_chooses_among_labels(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    "statement",
    [
        "read (5, *, end=20) k",
        "read (5, *, err=20) k",
        "read (5, '(i5)', advance='no', eor=20) k",
        "if (k == 1) read (5, *, end=20) k",
        "write (6, *, err=20) k",
        "open (5, file='x', err=20)",
        "close (5, err=20)",
        "inquire (5, exist=known, err=20)",
        "rewind (5, err=20)",
        "backspace (5, err=20)",
        "endfile (5, err=20)",
        "flush (5, err=20)",
        "wait (5, err=20)",
        "call skip(*20)",
        "call skip(k, *10, *20)",
        "call x%skip(k, *20)",
    ],
)
def test_statement_may_go_to_label_instead_of_next(statement):
    over_assignment = f"""\
        do i = 1, 5; p = x(i); end do
        {statement}
        p = 3
        10 continue
        20 continue
        y = p
        """
    assert _find_later_read(over_assignment) == "y = p"

    back_to_read = f"""\
        10 continue
        20 y = p
        do i = 1, 5; p = x(i); end do
        {statement}
        """
    assert _find_later_read(back_to_read) == "y = p"

    set_on_each_way = f"""\
        do i = 1, 5; p = x(i); end do
        {statement}
        y = 1
        10 continue
        20 p = 3
        y = p
        """
    assert _find_later_read(set_on_each_way) == "not read"


@pytest.mark.parametrize(
    "statement", ["read (5, 20) k", "write (6, fmt=20) k", "print 20, k"]
)
def test_format_label_leads_nowhere(statement):
    assert (
        _find_later_read(f"""\
            do i = 1, 5; p = x(i); end do
            {statement}
            p = 3
            20 format (i5)
            y = p
            """)
        == "not read"
    )


@pytest.mark.parametrize(
    "statement", ["return", "stop", "stop 1", "error stop 'x'"]
)
def test_routine_or_program_ends(statement):
    ended = f"""\
        do i = 1, 5; p = x(i); end do
        {statement}
        y = p
        """
    assert _find_later_read(ended) == "not read"

    may_go_on = f"""\
        do i = 1, 5; p = x(i); end do
        if (k == 1) {statement}
        y = p
        """
    assert _find_later_read(may_go_on) == "y = p"

    reads_code = """\
        do i = 1, 5; p = x(i); end do
        stop p
        """
    assert _find_later_read(reads_code) == "stop p"


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do
              do i = 1, 5; p = x(i); end do
              if (k == 1) exit
              p = 3
            end do
            y = p
            """,
            "y = p",
            id="exit-skips-assignment",
        ),
        pytest.param(
            """\
            do
              do i = 1, 5; p = x(i); end do
              p = 3
              if (k == 1) exit
            end do
            y = p
            """,
            "not read",
            id="exit-after-assignment",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do
              p = 3
              exit
            end do
            y = p
            """,
            "not read",
            id="exit-is-only-end",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              y = p
              do i = 1, 5; p = x(i); end do
              if (k == 1) cycle
              p = 3
            end do
            """,
            "y = p",
            id="cycle-skips-assignment",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              y = p
              do i = 1, 5; p = x(i); end do
              exit
            end do
            """,
            "not read",
            id="exit-ends-first-trip",
        ),
        pytest.param(
            """\
            Outer: do trip = 1, 2
              y = p
              do while (k > 0)
                do i = 1, 5; p = x(i); end do
                if (k == 1) cycle outer
                p = 3
              end do
              p = 3
            end do outer
            """,
            "y = p",
            id="cycle-names-outer-loop",
        ),
        pytest.param(
            """\
            outer: do trip = 1, 2
              y = p
              do while (k > 0)
                do i = 1, 5; p = x(i); end do
                if (k == 1) cycle
                p = 3
              end do
              p = 3
            end do outer
            """,
            "not read",
            id="cycle-means-inner-loop",
        ),
        pytest.param(
            """\
            outer: do trip = 1, 2
              do while (k > 0)
                do i = 1, 5; p = x(i); end do
                if (k == 1) exit outer
                p = 3
              end do
              p = 3
            end do outer
            y = p
            """,
            "y = p",
            id="exit-names-outer-loop",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              do i = 1, 5; p = x(i); end do
              pick: select case (k)
              case (1)
                exit
              case default
                p = 3
              end select pick
              p = 4
            end do
            y = p
            """,
            "y = p",
            id="exit-without-name-leaves-loop",
        ),
    ],
)
def test_exit_and_cycle_lead_past_loop_or_to_next_trip(statements, answer):
    assert _find_later_read(statements) == answer


class _Construct(NamedTuple):
    """The first and the last line of a construct named ``blk``."""

    opening: str
    ending: str


_NAMED = [
    _Construct("blk: if (k > 0) then", "end if blk"),
    _Construct("blk: block", "end block blk"),
    _Construct("blk: associate (z => k)", "end associate blk"),
    _Construct("blk: critical", "end critical blk"),
    _Construct("blk: select case (k); case default", "end select blk"),
    _Construct("blk: select type (y); class default", "end select blk"),
    _Construct("blk: select rank (x); rank default", "end select blk"),
]


@pytest.mark.parametrize(
    "construct", _NAMED, ids=lambda construct: construct.ending
)
def test_named_exit_leaves_construct(construct):
    skips_assignment = f"""\
        {construct.opening}
          do i = 1, 5; p = x(i); end do
          if (k == 1) exit blk
          p = 1
        {construct.ending}
        y = p
        """
    assert _find_later_read(skips_assignment) == "y = p"

    without_exit = f"""\
        {construct.opening}
          do i = 1, 5; p = x(i); end do
          p = 1
        {construct.ending}
        y = p
        """
    assert _find_later_read(without_exit) == "not read"

    after_nest = f"""\
        do i = 1, 5; p = x(i); end do
        {construct.opening}
          if (k == 1) exit blk
          p = 1
        {construct.ending}
        y = p
        """
    assert _find_later_read(after_nest) == "y = p"

    set_afterwards = f"""\
        do i = 1, 5; p = x(i); end do
        {construct.opening}
          if (k == 1) exit blk
          y = 1
        {construct.ending}
        p = 1
        y = p
        """
    assert _find_later_read(set_afterwards) == "not read"


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            associate (z => p)
            end associate
            """,
            "associate(z => p)",
            id="associate-selector",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            block
              real :: work(int(p))
              p = 3
            end block
            """,
            "block",
            id="block-declaration",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            block
              integer :: j
              j = 1

              ! fparser reads these lines as declarations.
              10 format (i5)
              p = j
            end block
            y = p
            """,
            "not read",
            id="lines-between-statements-of-block",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            select type (z => p)
            class default
              p = 3
            end select
            """,
            "select type(z=>p)",
            id="select-type-selector",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            select type (y)
            type is (integer)
              p = 1
            class is (shape)
              p = 2
            end select
            y = p
            """,
            "y = p",
            id="select-type-without-default",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            select rank (x)
            rank (1)
              p = 1
            rank default
              p = 2
            end select
            y = p
            """,
            "not read",
            id="select-rank-sets-in-each",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            where (x > p) x = 0
            """,
            "where (x > p) x = 0",
            id="where-statement",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            forall (j = 1:5) x(j) = 0
            where (x > 1)
              x = 0
            elsewhere
              x = 1
            end where
            p = 3
            y = p
            """,
            "not read",
            id="array-constructs-go-on",
        ),
    ],
)
def test_statements_of_construct_run_in_order(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do 10 trip = 1, 2
              y = p
              do i = 1, 5; p = x(i); end do
              if (k == 1) goto 10
              p = 3
            10 continue
            """,
            "y = p",
            id="goto-end-of-trip",
        ),
        pytest.param(
            """\
            do 10 trip = 1, 2
              y = p
              do i = 1, 5; p = x(i); end do
              if (k == 1) goto 10
              y = 1
            10 p = 3
            """,
            "not read",
            id="last-statement-sets",
        ),
        pytest.param(
            """\
            do 10 trip = 1, 2
              y = p
              do i = 1, 5; p = x(i); end do
              if (k == 1) cycle
            10 p = 3
            """,
            "y = p",
            id="cycle-skips-last-statement",
        ),
        pytest.param(
            """\
            do 10 while (p > 0)
              do i = 1, 5; p = x(i); end do
              if (k == 1) goto 10
              p = 3
            10 end do
            """,
            "do 10 while (p > 0)",
            id="goto-end-do",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do 10 p = 1, k
            10 continue
            y = p
            """,
            "not read",
            id="loop-variable",
        ),
        pytest.param(
            """\
            outer: do 10
              do i = 1, 5; p = x(i); end do
              if (k == 1) exit outer
              p = 3
            10 end do outer
            y = p
            """,
            "y = p",
            id="exit-skips-assignment",
        ),
        pytest.param(
            """\
            do 10 trip = 1, 2
              y = p
              do 10 j = 1, k
                do i = 1, 5; p = x(i); end do
            10 p = 3
            """,
            "not read",
            id="shared-last-statement-sets",
        ),
        pytest.param(
            """\
            do 10 trip = 1, 2
              y = p
              do 10 j = 1, k
                do i = 1, 5; p = x(i); end do
                if (k == 1) cycle
            10 p = 3
            """,
            "y = p",
            id="cycle-skips-shared-last-statement",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            do 10 trip = 1, 2
              y = 1
              do 10 j = 1, k
            10 p = 3
            y = p
            """,
            "y = p",
            id="shared-last-statement-may-not-run",
        ),
    ],
)
def test_labelled_do_ends_at_label(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            include 'more.inc'
            """,
            "unknown: include 'more.inc'",
            id="include",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            include 'more.inc'
            y = p
            """,
            "unknown: include 'more.inc'",
            id="read-after-include",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            select case (k)
            include 'more.inc'
            case default
              p = 3
            end select
            """,
            "unknown: include 'more.inc'",
            id="include-before-first-case",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            block
              include 'more.inc'
            end block
            """,
            "unknown: block",
            id="include-first-in-block",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            block
              y = 1

              include 'more.inc'
            end block
            """,
            "unknown: include 'more.inc'",
            id="include-later-in-block",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            #ifdef SKIP
            p = 3
            #endif
            """,
            "unknown: #ifdef skip",
            id="preprocessor",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            goto 10
            """,
            "unknown: go to 10",
            id="jump-to-unseen-label",
        ),
        pytest.param(
            """\
            do i = 1, 5
              p = x(i)
              include 'more.inc'
            end do
            """,
            "unknown: include 'more.inc'",
            id="include-in-nest",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            p = 3
            include 'more.inc'
            """,
            "not read",
            id="include-after-assignment",
        ),
        pytest.param(
            """\
            include 'more.inc'
            do i = 1, 5; p = x(i); end do
            """,
            "not read",
            id="include-before-nest",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) then
              include 'more.inc'
            else
              y = p
            end if
            """,
            "y = p",
            id="certain-read-on-other-path",
        ),
    ],
)
def test_unknown_control_flow_is_never_not_read(statements, answer):
    assert _find_later_read(statements) == answer


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            call step(p)
            """,
            "unknown: call step(p)",
            id="unsure",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            call step(p)
            y = p
            """,
            "unknown: call step(p)",
            id="read-after-unsure",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            if (k == 1) call step(p)
            y = p
            """,
            "y = p",
            id="read-around-unsure",
        ),
        pytest.param(
            """\
            do i = 1, 5; p = x(i); end do
            p = 3
            call step(p)
            """,
            "not read",
            id="unsure-after-assignment",
        ),
    ],
)
def test_caller_can_leave_statement_unknown(statements, answer):
    def describe(part):
        if kind_of(part) == "Call_Stmt":
            return Effects(unsure={"p"})
        return _describe(part)

    assert _find_later_read(statements, describe) == answer


def test_statement_sets_nothing_where_it_goes_to_label():
    def describe(part):
        if kind_of(part) == "Read_Stmt":
            return Effects(sets={"p"})
        return _describe(part)

    assert (
        _find_later_read(
            """\
            do i = 1, 5; p = x(i); end do
            read (5, *) p
            y = p
            """,
            describe,
        )
        == "not read"
    )
    assert (
        _find_later_read(
            """\
            do i = 1, 5; p = x(i); end do
            read (5, *, end=20) p
            20 y = p
            """,
            describe,
        )
        == "y = p"
    )


def test_adjacent_nests_count_as_one_selection():
    # The second nest sets what the first one reads.
    assert (
        _find_later_read("""\
            do i = 1, 5; p = x(i); end do
            do i = 1, 5; y = p; end do
            """)
        == "not read"
    )
    assert (
        _find_later_read("""\
            do i = 1, 5; p = x(i); end do
            ! Nothing runs in between.
            do i = 1, 5; y = p; end do
            y = p
            """)
        == "y = p"
    )


def test_statements_of_selection_are_left_to_caller():
    assert (
        _find_later_read("""\
            do trip = 1, 2
              do i = 1, 5; y = p; p = x(i); end do
            end do
            """)
        == "not read"
    )


def test_first_read_follows_source_from_selection():
    assert (
        _find_later_read("""\
            do trip = 1, 2
              y = p + 1
              do i = 1, 5; p = x(i); end do
              if (k == 1) y = 0
              y = p + 2
              y = p + 3
            end do
            """)
        == "y = p + 2"
    )


def test_each_value_has_answer_of_its_own():
    nodes = _parse_statements("""\
        do i = 1, 5; p = x(i); q = p; r = q; end do
        p = 3
        y = p + q
        """)
    reads = ControlFlow(nodes).find_later_reads(
        _find_nests(nodes), ["p", "q", "r"], _describe
    )
    assert {name: _write_answer(read) for name, read in reads.items()} == {
        "q": "y = p + q"
    }


def test_selection_has_to_stand_in_flow():
    nodes = _parse_statements("y = p")
    others = _parse_statements("do i = 1, 5; p = x(i); end do")
    flow = ControlFlow(nodes)
    with pytest.raises(ValueError, match="is not in the flow"):
        flow.find_later_reads(_find_nests(others), ["p"], _describe)
    with pytest.raises(ValueError, match="empty selection"):
        flow.find_later_reads([], ["p"], _describe)


@pytest.mark.parametrize(
    ("statements", "answer"),
    [
        pytest.param(
            """\
            p = x(1)
            y = p
            """,
            "not read",
            id="set-first",
        ),
        pytest.param(
            """\
            if (k == 1) p = x(1)
            y = p
            """,
            "y = p",
            id="set-on-one-path",
        ),
        pytest.param(
            """\
            do while (p > 0)
              p = 0
            end do
            """,
            "do while (p > 0)",
            id="inner-condition",
        ),
    ],
)
def test_first_reads_start_at_first_statement(statements, answer):
    reads = ControlFlow(_parse_statements(statements)).find_first_reads(
        ["p"], _describe
    )
    assert _write_answer(reads.get("p")) == answer
