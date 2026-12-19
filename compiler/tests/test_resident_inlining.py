"""
Calls to a small procedure are replaced by its statements, so that its nests
join the caller's.
"""

from textwrap import dedent

import pytest

from compiler.resident.inlining import inline_calls
from compiler.resident.named_constants import collect_integer_constants
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    require_fortran,
    run_before_and_after,
)

SOURCE = dedent("""\
    module halos
      implicit none
      integer, parameter :: knd = kind(1.0d0)
      integer :: unx, vnx
    contains
      subroutine edge(a, component)
        real(knd), intent(inout) :: a(-1:)
        integer, intent(in) :: component
        integer :: i, n

        if (component==1) then
          n = unx
        else
          n = vnx
        end if
        ! what the field's own cells hold, doubled
        do i = 1, n
          a(i) = 2 * a(i)
        end do
      end subroutine edge

      subroutine both(u, v, w)
        real(knd), intent(inout) :: u(-1:), v(-1:), w(0:)
        integer :: i
        call edge(u, 1)
        call edge(v, 2)   ! the other component
        do i = 1, vnx
          w(i) = u(i) + v(i)
        end do
      end subroutine both
    end module halos
    """)


def inline_edge_calls(source=SOURCE, callers=("halos::both",)):
    return inline_calls(source, callers, ["halos::edge"])


def test_each_call_becomes_the_statements_its_arguments_select():
    text, records = inline_edge_calls()
    assert records == [
        {
            "caller": "halos::both",
            "callee": "halos::edge",
            "line": line,
            "inlined": True,
        }
        for line in (25, 26)
    ]
    body = text[
        text.index("subroutine both") : text.index("end subroutine both")
    ]

    # The constant argument decides the branch on it, and the one value the
    # branch assigned is put in its place: nothing but the loop is left of each
    # call, on the caller's array.
    assert (
        """\
    ! what the field's own cells hold, doubled
    do fort_inl1_i = 1, unx
      u(fort_inl1_i) = 2 * u(fort_inl1_i)
    end do
"""
    ) in body
    assert (
        """\
    do fort_inl2_i = 1, vnx
      v(fort_inl2_i) = 2 * v(fort_inl2_i)
"""
        in body
    )
    assert "call edge" not in body
    assert "component" not in body
    assert "fort_inl1_n" not in body

    # The callee, like the caller, may be named by a pattern, such as one for
    # whichever module it stands in.
    assert inline_calls(SOURCE, ("*::both",), ["*::edge"]) == (text, records)

    # The callee's loop variable gets a name of its own per call, declared after
    # the caller's declarations.
    assert (
        body.index("    integer :: i\n")
        < body.index("    INTEGER :: fort_inl1_i\n")
        < body.index("    INTEGER :: fort_inl2_i\n")
        < body.index("    ! what the field's own cells hold")
    )

    # The callee itself, and procedures that were not asked for, stay as they
    # are.
    assert (
        text[: text.index("subroutine both")]
        == SOURCE[: SOURCE.index("subroutine both")]
    )
    assert inline_edge_calls(callers=("halos::edge",)) == (SOURCE, [])


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (
            "    call edge(u, 1)\n",
            "    call edge(u(1:), 1)\n",
            "u(1 :) is less than whole lines of u",
        ),
        (
            "    call edge(u, 1)\n",
            "    call edge(u + 1, 1)\n",
            "u + 1 is not a whole array declared with the bounds of a",
        ),
        (
            "    call edge(u, 1)\n",
            "    call edge(u, component=1)\n",
            "the arguments are not all given, by position",
        ),
        (
            "    integer, intent(in) :: component\n",
            "    integer :: component\n",
            "its scalar argument component is not INTENT(IN)",
        ),
        (
            "    integer :: i, n\n",
            """\
    integer :: i, n
    real(knd) :: work(4)
""",
            "its local work is more than a plain scalar",
        ),
        (
            """\
    do i = 1, n
      a(i)""",
            """\
    if (n < 1) return
    do i = 1, n
      a(i)""",
            "it has a RETURN statement",
        ),
        (
            SOURCE[
                SOURCE.index("    if (component==1)") : SOURCE.index(
                    "  end subroutine edge"
                )
            ],
            "",
            "it is not a subroutine with statements",
        ),
    ],
)
def test_a_call_that_text_substitution_would_not_reproduce_stays_a_call(
    old, new, reason
):
    assert old in SOURCE
    changed = SOURCE.replace(old, new)
    text, records = inline_edge_calls(changed)
    assert "reason" in records[0]
    assert reason in records[0]["reason"]
    assert "call edge(u" in text


CAPTURED = dedent("""\
    module m
    implicit none
    integer :: n = 3
    contains
    subroutine callee(a, lo)
    integer, intent(in) :: lo
    real :: a(lo:)
    integer :: i
    do i = lo, n
      a(i) = 0
    end do
    end subroutine
    subroutine caller(y, lo)
    integer :: lo
    real :: y(lo:10)
    call callee(y, 1)
    end subroutine
    end module
    """)


def test_the_bounds_of_an_array_dummy_are_read_in_the_callers_names():
    # a(lo:) with lo = 1 starts where y does: a(i) is y(i - 1 + lo), whatever lo
    # is in the caller.
    text, records = inline_calls(CAPTURED, ["m::caller"], ["m::callee"])
    assert records[0].get("inlined")
    body = text[text.index("subroutine caller") :]
    assert "y(fort_inl1_i - (1) + (lo)) = 0" in body


def write_assigned_once(value):
    """
    Write a module whose callee assigns `value` to its local `last` once and
    loops up to it.
    """
    return dedent(f"""\
        module m
        implicit none
        integer :: n = 3
        contains
        subroutine callee(a)
        real, intent(inout) :: a(1:)
        integer :: i, last
        last = {value}
        do i = 1, last
          a(i) = 0
        end do
        end subroutine
        subroutine caller(y)
        real :: y(1:10)
        call callee(y)
        end subroutine
        end module
        """)


@pytest.mark.parametrize(
    ("value", "bound"),
    [
        ("n-1", "(n-1)"),
        ("n - 1", "(n - 1)"),
        ("(n - 1) * 2", "((n - 1) * 2)"),
        ("n", "n"),
        ("size (a) - 1", None),
    ],
)
def test_a_local_assigned_once_from_integers_is_replaced_by_its_value(
    value, bound
):
    # Blanks do not matter; a call, as of `size`, keeps the local.
    text, records = inline_calls(
        write_assigned_once(value), ["m::caller"], ["m::callee"]
    )
    assert records[0].get("inlined")
    body = text[text.index("subroutine caller") :]
    if bound is None:
        assert "do fort_inl1_i = 1, fort_inl1_last\n" in body
    else:
        assert f"do fort_inl1_i = 1, {bound}\n" in body
        assert "fort_inl1_last" not in body


def test_a_name_of_the_callees_module_that_the_caller_declares_itself_stays_a_call():
    shadowed = CAPTURED.replace(
        "integer :: lo\nreal :: y", "integer :: lo, n\nreal :: y"
    )
    assert shadowed != CAPTURED
    text, records = inline_calls(shadowed, ["m::caller"], ["m::callee"])
    assert "reason" in records[0]
    assert records[0]["reason"] == "the caller names n itself"
    assert "call callee(y, 1)" in text


CALLER_USE = dedent("""\
    module unrelated
      integer, parameter :: flag = 1
    end module
    module config
      integer, parameter :: flag = 2
    contains
      subroutine step(mode, v)
        integer, intent(in) :: mode
        integer, intent(inout) :: v(:)
        if (mode == flag) then
          v(1) = flag
        else
          v(1) = 20
        end if
      end subroutine
      subroutine run(v)
        use unrelated, only: flag
        integer, intent(inout) :: v(:)
        call step(2, v)
      end subroutine
    end module
    """)

RUN_V_MAIN = dedent("""\
    program main
      use config, only: run
      integer :: v(1)
      v = 0
      call run(v)
      print '(i0)', v(1)
    end program
    """)


# Inlined into `run`, `error_unit` would be the intrinsic module's.
INTRINSIC_USE = dedent("""\
    module config
      integer, parameter :: error_unit = 99
    contains
      subroutine step(mode, v)
        integer, intent(in) :: mode
        integer, intent(inout) :: v(:)
        if (mode == error_unit) then
          v(1) = 1
        else
          v(1) = 2
        end if
      end subroutine
      subroutine run(m, v)
        use iso_fortran_env
        integer, intent(in) :: m
        integer, intent(inout) :: v(:)
        call step(m, v)
      end subroutine
    end module
    """)

INTRINSIC_USE_MAIN = dedent("""\
    program main
      use config, only: run
      integer :: v(1), u(1)
      v = 0
      u = 0
      call run(0, v)
      call run(99, u)
      print '(i0, 1x, i0)', v(1), u(1)
    end program
    """)


# The lower bound of `a` stands in `run` where `a(1)` is written as an element
# of `u`.
BOUND_USE = dedent("""\
    module unrelated
      integer, parameter :: lo = 0
    end module
    module config
      integer, parameter :: lo = 1
    contains
      subroutine step(a)
        real, intent(inout) :: a(lo:)
        a(1) = 5
      end subroutine
      subroutine run(u)
        use unrelated, only: lo
        real, intent(inout) :: u(:, :)
        integer :: j
        do j = 1, 2
          call step(u(:, j))
        end do
      end subroutine
    end module
    """)

BOUND_USE_MAIN = dedent("""\
    program main
      use config, only: run
      real :: u(2, 2)
      u = 0
      call run(u)
      print '(4f4.1)', u
    end program
    """)


# `size` in `run` is the function of `unrelated`, not the intrinsic one.
FUNCTION_USE = dedent("""\
    module unrelated
    contains
      integer function size(x)
        integer, intent(in) :: x(:)
        size = 100
      end function
    end module
    module config
    contains
      subroutine step(v)
        integer, intent(inout) :: v(:)
        v(1) = size(v)
      end subroutine
      subroutine run(v)
        use unrelated, only: size
        integer, intent(inout) :: v(:)
        call step(v)
      end subroutine
    end module
    """)

# `f()` in `run` calls the function of `unrelated`.
CALL_USE = dedent("""\
    module unrelated
    contains
      integer function f()
        f = 1
      end function
    end module
    module config
    contains
      integer function f()
        f = 2
      end function
      subroutine step(v)
        integer, intent(inout) :: v(:)
        v(1) = f()
      end subroutine
      subroutine run(v)
        use unrelated, only: f
        integer, intent(inout) :: v(:)
        call step(v)
      end subroutine
    end module
    """)

# `1.0_rk` in `run` is of the kind of `unrelated`.
LITERAL_USE = dedent("""\
    module unrelated
      integer, parameter :: rk = 4
    end module
    module config
      integer, parameter :: rk = 8
    contains
      subroutine step(v)
        integer, intent(inout) :: v(:)
        v(1) = exponent(huge(1.0_rk))
      end subroutine
      subroutine run(v)
        use unrelated, only: rk
        integer, intent(inout) :: v(:)
        call step(v)
      end subroutine
    end module
    """)

# Without IMPLICIT NONE, `x` is a local of `step`, typed implicitly; in `run`
# it would be the local `x` of `run`.
IMPLICIT_LOCAL = dedent("""\
    module config
    contains
      subroutine step(v)
        real, intent(inout) :: v(:)
        x = 5
        v(1) = x
      end subroutine
      subroutine run(v)
        real, intent(inout) :: v(:)
        x = 1.5
        call step(v)
        v(2) = x
      end subroutine
    end module
    """)

IMPLICIT_LOCAL_MAIN = dedent("""\
    program main
      use config, only: run
      real :: v(2)
      v = 0
      call run(v)
      print '(2f4.1)', v
    end program
    """)

# The declaration of `t` stands in `run` for the local that `t` becomes.
KIND_USE = dedent("""\
    module unrelated
      integer, parameter :: rk = 4
    end module
    module config
      integer, parameter :: rk = 8
    contains
      subroutine step(v)
        integer, intent(inout) :: v(:)
        real(rk) :: t
        t = huge(t)
        v(1) = exponent(t)
      end subroutine
      subroutine run(v)
        use unrelated, only: rk
        integer, intent(inout) :: v(:)
        call step(v)
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("source", "main", "reason", "values"),
    [
        (
            CALLER_USE,
            RUN_V_MAIN,
            "the caller brings flag from unrelated",
            ["2"],
        ),
        (
            INTRINSIC_USE,
            INTRINSIC_USE_MAIN,
            "the sources do not show what error_unit means in the caller",
            ["2", "1"],
        ),
        (
            BOUND_USE,
            BOUND_USE_MAIN,
            "the caller brings lo from unrelated",
            ["5.0", "0.0", "5.0", "0.0"],
        ),
        (
            FUNCTION_USE,
            RUN_V_MAIN,
            "the caller brings size from unrelated",
            ["1"],
        ),
        (
            CALL_USE,
            RUN_V_MAIN,
            "the caller brings f from unrelated",
            ["2"],
        ),
        (
            LITERAL_USE,
            RUN_V_MAIN,
            "the caller brings rk from unrelated",
            ["1024"],
        ),
        (
            IMPLICIT_LOCAL,
            IMPLICIT_LOCAL_MAIN,
            "its local x has no type declaration",
            ["5.0", "1.5"],
        ),
        (
            KIND_USE,
            RUN_V_MAIN,
            "the caller brings rk from unrelated",
            ["1024"],
        ),
    ],
)
def test_helper_name_caller_gives_another_meaning_keeps_call(
    tmp_path, source, main, reason, values
):
    text, records = inline_calls(
        source,
        ["config::run"],
        ["config::step"],
        collect_integer_constants([source]),
    )
    assert records[0].get("reason") == reason
    assert run_before_and_after(tmp_path, source, main, text) == [
        values,
        values,
    ]


def write_named_by_caller(
    dummy="j", host_local="h", block_local="b", internal_routine="other"
):
    """
    Write a module whose routine `caller` calls `callee`, which reads the
    module's `n`, in a BLOCK construct.

    The names that `caller`, its host and the construct give are the
    arguments.
    """
    return dedent(f"""\
        module m
        implicit none
        integer :: n = 3
        contains
        subroutine callee(a)
        real, intent(inout) :: a(:)
        integer :: i
        do i = 1, n
          a(i) = 0
        end do
        end subroutine
        subroutine host(y)
        real :: y(10)
        integer :: {host_local}
        call caller(y, 2)
        contains
        subroutine caller(y, {dummy})
        real :: y(10)
        integer :: {dummy}
        block
          integer :: {block_local}
          call callee(y)
        end block
        contains
        subroutine {internal_routine}()
        end subroutine
        end subroutine
        end subroutine
        end module
        """)


@pytest.mark.parametrize(
    ("names", "reason"),
    [
        ({"dummy": "n"}, "the caller names n itself"),
        ({"internal_routine": "n"}, "the caller names n itself"),
        ({"host_local": "n"}, "the caller's host names n itself"),
        ({"block_local": "n"}, "a BLOCK construct around the call names n"),
    ],
)
def test_helper_name_caller_scopes_name_keeps_call(names, reason):
    _text, records = inline_calls(
        write_named_by_caller(), ["m::host::caller"], ["m::callee"]
    )
    assert records[0].get("inlined")

    text, records = inline_calls(
        write_named_by_caller(**names), ["m::host::caller"], ["m::callee"]
    )
    assert records[0].get("reason") == reason
    assert "call callee(y)" in text


@pytest.mark.parametrize(
    ("caller_line", "type_spec"),
    [
        # A type spec without a selector takes no names from the callee.
        ("use omp_lib, only: omp_get_num_threads", "real"),
        # KIND= and LEN= in a selector are keywords, no names, as are those
        # of the arguments of a function there.
        ("integer :: kind, len", "real(kind=rk)"),
        ("integer :: p", "real(kind=selected_real_kind(p=15))"),
    ],
)
def test_keywords_of_helper_type_specs_keep_call_inlined(
    caller_line, type_spec
):
    source = dedent(f"""\
        module m
        implicit none
        integer, parameter :: rk = 8
        contains
        subroutine callee(a)
        real(rk), intent(inout) :: a(:)
        integer :: i
        {type_spec} :: t
        t = 1
        do i = 1, 2
          a(i) = t
        end do
        end subroutine
        subroutine caller(y)
        {caller_line}
        real(8) :: y(10)
        call callee(y)
        end subroutine
        end module
        """)
    _text, records = inline_calls(source, ["m::caller"], ["m::callee"])
    assert records[0].get("inlined")


CONSTS_MODULE = dedent("""\
    module consts
      integer, parameter :: flag = 2
    end module
    """)

# `run` brings the `flag` that `step` means.
SHARED_USE = dedent("""\
    module config
      use consts
    contains
      subroutine step(mode, v)
        integer, intent(in) :: mode
        integer, intent(inout) :: v(:)
        if (mode == flag) v(1) = flag
      end subroutine
      subroutine run(m, v)
        use consts, only: flag
        integer, intent(in) :: m
        integer, intent(inout) :: v(:)
        call step(m, v)
      end subroutine
    end module
    """)


@pytest.mark.parametrize("use", ["use consts, only: flag", "use consts"])
def test_helper_name_caller_brings_from_same_module_is_inlined(use):
    source = SHARED_USE.replace("use consts, only: flag", use)
    constants = collect_integer_constants([CONSTS_MODULE, source])
    text, records = inline_calls(
        source, ["config::run"], ["config::step"], constants, [CONSTS_MODULE]
    )
    assert records[0].get("inlined")
    assert "    if (m == flag) v(1) = flag\n" in text

    # Without the source of `consts`, its USE statements may bring any `flag`.
    _text, records = inline_calls(
        source, ["config::run"], ["config::step"], constants
    )
    assert records[0].get("reason") == (
        "the sources do not show what flag means in the caller"
        if "only" in use
        else "the sources do not show what step means in config::run"
    )


# Two modules give `k` two types: the INTEGER of `ints` is not the `k` that
# `config` uses.
KINDS = dedent("""\
    module ints
      integer :: k = 7
    end module
    module reals
      real, parameter :: k = 2.5
    end module
    """)

# `last = k` converts 2.5 to 2.
CONVERTING = dedent("""\
    module config
      use reals
    contains
      subroutine step(a)
        real, intent(inout) :: a(:)
        integer :: i, last
        last = k
        do i = 1, 2
          a(i) = last * 2
        end do
      end subroutine
      subroutine run(a)
        real, intent(inout) :: a(:)
        call step(a)
      end subroutine
    end module
    """)

CONVERTING_MAIN = dedent("""\
    program main
      use config, only: run
      real :: a(2)
      a = 0
      call run(a)
      print '(2f4.1)', a
    end program
    """)


def test_local_assigned_value_of_another_type_keeps_assignment(tmp_path):
    fortran = require_fortran()
    paths = []
    for name, text in (("kinds.f90", KINDS), ("config.f90", CONVERTING)):
        paths.append(tmp_path / name)
        paths[-1].write_text(text)

    prepared = prepare(
        ResidentProject(
            sources=tuple(paths),
            selection=Selection(("config::run",), inline=("config::step",)),
        ),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert [record.get("inlined") for record in prepared["inlined"]] == [True]

    (rewritten,) = (tmp_path / "prepared/rewritten").glob("*config.f90")
    text = rewritten.read_text()
    assert "fort_inl1_last = k\n" in text

    assert run_before_and_after(
        tmp_path, KINDS + CONVERTING, CONVERTING_MAIN, KINDS + text
    ) == [["4.0", "4.0"], ["4.0", "4.0"]]


def test_a_call_that_an_if_statement_guards_stays_a_call():
    guarded = SOURCE.replace(
        "    call edge(u, 1)\n", "    if (n > 0) call edge(u, 1)\n"
    )
    assert guarded != SOURCE
    text, records = inline_edge_calls(guarded)
    assert "reason" in records[0]
    assert records[0]["reason"] == "the call is not a statement of its own"
    assert "if (n > 0) call edge(u, 1)" in text


def test_a_constant_argument_decides_no_branch_on_a_constant_of_another_module():
    # The callee's module gives `flag` a value that is no literal.
    source = dedent("""\
        module unrelated
          integer, parameter :: flag = 1
        end module
        module config
          integer, parameter :: flag = 1 + 1
        contains
          subroutine step(mode, v)
            integer, intent(in) :: mode
            integer, intent(inout) :: v(:)
            if (mode == flag) then
              v(1) = 1
            else
              v(1) = 2
            end if
          end subroutine
          subroutine run(v)
            integer, intent(inout) :: v(:)
            call step(1, v)
          end subroutine
        end module
        """)
    text, records = inline_calls(
        source,
        ["config::run"],
        ["config::step"],
        collect_integer_constants([source]),
    )
    assert records[0].get("inlined")
    assert text.endswith(
        dedent("""\
              subroutine run(v)
                integer, intent(inout) :: v(:)
                if (1 == flag) then
                  v(1) = 1
                else
                  v(1) = 2
                end if
              end subroutine
            end module
            """)
    )


def test_a_constant_argument_decides_no_branch_on_a_name_its_host_may_bring():
    # The host of `step` uses a module that no source holds, which may bring
    # another `flag`.
    source = dedent("""\
        module config
          integer, parameter :: flag = 2
        contains
          subroutine run(v)
            use outside
            integer, intent(inout) :: v(:)
            call step(1, v)
          contains
            subroutine step(mode, w)
              integer, intent(in) :: mode
              integer, intent(inout) :: w(:)
              if (mode == flag) then
                w(1) = 1
              else
                w(1) = 2
              end if
            end subroutine
          end subroutine
        end module
        """)
    text, records = inline_calls(
        source,
        ["config::run"],
        ["config::run::step"],
        collect_integer_constants([source]),
    )
    assert records[0].get("inlined")
    assert "    if (1 == flag) then\n" in text


LINES = dedent("""\
    module halos
      implicit none
      integer :: n
    contains
      subroutine sweep(u, total)
        real, intent(inout) :: u(0:, -2:, :)
        real, intent(inout) :: total(:)
        integer :: j, k
        do k = 1, n
          do j = 1, n
            call line(u(:, j, k), total, k)
          end do
        end do
      contains
        subroutine line(a, sums, k)
          real, intent(inout) :: a(-1:)
          real, intent(inout) :: sums(0:)
          integer, intent(in) :: k
          integer :: i
          do i = 1, n
            if (a(i) < 0) cycle
            a(i) = a(i - 1) + sum(a(i:)) + sum(a)
            sums(k - 1) = sums(k - 1) + size(a) + maxval(sums(:k))
          end do
        end subroutine line
      end subroutine sweep
    end module halos
    """)


def test_a_dummy_that_takes_its_shape_from_the_call_is_written_as_the_elements_it_stands_for():
    text, records = inline_calls(LINES, ["halos::sweep"], ["*::line"])

    # The internal procedure is the caller's own, and its CYCLE goes on in its
    # own loop.
    assert records == [
        {
            "caller": "halos::sweep",
            "callee": "halos::sweep::line",
            "line": 11,
            "inlined": True,
        }
    ]
    body = text[
        text.index("    do k = 1, n\n") : text.index(
            "  contains\n    subroutine line"
        )
    ]

    # A line of the field: the dummy's subscript, moved by the two lower bounds,
    # stands where the call has the colon, in an element, in a section and in
    # the whole of it.
    assert (
        "          if (u(fort_inl1_i - (-1) + (0), j, k) < 0) cycle\n" in body
    )
    assert (
        "          u(fort_inl1_i - (-1) + (0), j, k) = u(fort_inl1_i - 1 - (-1) + (0), j, k)"
        " + sum(u(fort_inl1_i - (-1) + (0):, j, k)) + sum(u(:, j, k))\n"
    ) in body

    # A whole array with another lower bound.
    assert (
        "          total(k - 1 - (0) + (1)) = total(k - 1 - (0) + (1)) + size(u(:, j, k))"
        " + maxval(total(:k - (0) + (1)))\n"
    ) in body

    # The array is the caller's with the dummy's bounds: its name is all that
    # changes.
    same = LINES.replace("u(0:, -2:, :)", "u(-1:, -2:, :)")
    text, _records = inline_calls(same, ["halos::sweep"], ["*::line"])
    assert "          if (u(fort_inl1_i, j, k) < 0) cycle\n" in text

    # The line has the field's bounds, not those the dummy would have.
    asked = LINES.replace(
        "        if (a(i) < 0) cycle\n",
        "        if (i == ubound(a, 1)) cycle\n",
    )
    text, records = inline_calls(asked, ["halos::sweep"], ["*::line"])
    assert "reason" in records[0]
    assert (text, records[0]["reason"]) == (
        asked,
        "the bounds of a are asked for",
    )


def test_an_argument_the_statements_change_is_not_substituted():
    # n is assigned in the callee; a caller variable of that name passed for a
    # scalar would change meaning.
    changed = SOURCE.replace(
        """\
    integer, intent(in) :: component
    integer :: i, n
""",
        """\
    integer, intent(in) :: component
    integer :: i, n
""",
    ).replace(
        """\
    integer :: i
    call edge(u, 1)""",
        """\
    integer :: i, n
    n = 1
    call edge(u, n)""",
    )
    text, records = inline_edge_calls(changed)
    assert "reason" in records[0]
    assert (
        "the statements change what the argument n names"
        in records[0]["reason"]
    )
    assert "call edge(u, n)" in text
    assert records[1] == {
        "caller": "halos::both",
        "callee": "halos::edge",
        "line": 27,
        "inlined": True,
    }


def test_the_nests_of_inlined_calls_share_the_callers_entry(tmp_path):
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")
    source = tmp_path / "halos.f90"
    source.write_text(SOURCE)

    def prepare_and_summarize(name, **options):
        project = ResidentProject(
            sources=(source,),
            selection=Selection(("halos::both", "halos::edge"), **options),
        )
        prepared = prepare(project, tmp_path / name, fortran=fortran)
        row = prepared["selection"]
        return prepared, (row["entries"], row["nests"], row["rejected"])

    # As calls, the callee's nest and the caller's are entries of their own
    # procedures.
    assert prepare_and_summarize("calls")[1] == (2, 2, [])

    # In place of the calls, the two copied nests and the caller's own form one
    # entry.
    prepared, counts = prepare_and_summarize("inlined", inline=("halos::edge",))
    assert [item.get("inlined") for item in prepared["inlined"]] == [True, True]
    assert counts == (2, 4, [])
    text = (tmp_path / "inlined/sources/halos.f90").read_text()
    both = text[
        text.index("subroutine both") : text.index("end subroutine both")
    ]
    assert both.count("fort_device_run(") == 1
    assert "call edge" not in both


ROWS = dedent("""\
    module rows
      implicit none
      integer, parameter :: width = 8
    contains
      subroutine twice(a)
        real, intent(inout) :: a(:)
        integer :: i
        do i = 1, size(a)
          a(i) = 2 * a(i)
        end do
      end subroutine twice

      subroutine sweep(u, m)
        real, intent(inout) :: u(:, :)
        integer, intent(in) :: m
        integer :: j
        real :: line(m), fixed(width)
        do j = 1, size(u, 2)  !$fort private(j, line, fixed)
          call half(u(:, j))
        end do
      contains
        subroutine half(a)
          real, intent(inout) :: a(:)
          integer :: i
          do i = 1, size(a)
            a(i) = a(i) / 2
          end do
        end subroutine half
      end subroutine sweep
    end module rows
    """)


def inline_unasked_calls(source):
    """
    Inline calls in `rows::sweep` without naming a callee.

    Only a call that keeps its nest on the host may then be replaced.
    """
    return inline_calls(
        source, ["rows::sweep"], [], collect_integer_constants([source])
    )


@pytest.mark.parametrize(
    ("call", "body"),
    [
        # A line of the field: an entry passes whole arrays only.
        (
            "call half(u(:, j))",
            """\
      do fort_inl1_i = 1, size(u(:, j))
        u(fort_inl1_i, j) = u(fort_inl1_i, j) / 2
""",
        ),
        # An array of the caller's that the loop makes private, of a size the
        # run decides: an entry has none.
        (
            "call half(line)",
            """\
      do fort_inl1_i = 1, size(line)
        line(fort_inl1_i) = line(fort_inl1_i) / 2
""",
        ),
    ],
)
def test_a_call_in_a_loop_that_passes_what_an_entry_cannot_is_replaced_unasked(
    call, body
):
    source = ROWS.replace("call half(u(:, j))", call)
    text, records = inline_unasked_calls(source)
    assert records == [
        {
            "caller": "rows::sweep",
            "callee": "rows::sweep::half",
            "line": 19,
            "inlined": True,
        }
    ]
    assert (
        f"""\
    do j = 1, size(u, 2)  !$fort private(j, line, fixed)
{body}      end do
    end do
"""
        in text
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A private array of the size the source fixes is one an entry holds
        # itself.
        ("call half(u(:, j))", "call half(fixed)"),
        # A procedure of the module is replaced where the description names it.
        ("call half(u(:, j))", "call twice(u(:, j))"),
        # Outside loops a call keeps no nest on the host.
        (
            """\
    do j = 1, size(u, 2)  !$fort private(j, line, fixed)
      call half(u(:, j))
    end do
""",
            "    call half(u(:, 1))\n",
        ),
    ],
)
def test_a_call_that_an_entry_can_make_stays_a_call_unless_its_procedure_is_named(
    old, new
):
    assert old in ROWS
    source = ROWS.replace(old, new)
    assert inline_unasked_calls(source) == (source, [])


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (
            "call half(u(:, j))",
            "call half(u(1:2, j))",
            "u(1 : 2, j) is less than whole lines of u",
        ),
        (
            """\
      integer :: i
      do i""",
            """\
      integer :: i
      if (size(a) == 0) return
      do i""",
            "it has a RETURN statement",
        ),
    ],
)
def test_a_call_that_keeps_its_nest_on_the_host_and_does_not_fit_stays_with_its_reason(
    old, new, reason
):
    assert old in ROWS
    source = ROWS.replace(old, new)
    assert inline_unasked_calls(source) == (
        source,
        [
            {
                "caller": "rows::sweep",
                "callee": "rows::sweep::half",
                "line": 19,
                "reason": reason,
            }
        ],
    )


FILTERS = dedent("""\
    module filters
      implicit none
      integer, parameter :: knd = kind(1.0d0)
    contains
      subroutine filter5(u, dir)
        real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
        integer, intent(in) :: dir
        integer :: i, j, k, n(3)
        real(knd) :: tmp(-4:ubound(u,dir)+2)
        logical :: act(-4:ubound(u,dir)+2)
        n = ubound(u) - 3
        !$omp parallel do private(i, j, k, tmp, act)
        do k = 1, n(3)
          do j = 1, n(2)
            tmp(1:n(1)) = u(1:n(1),j,k)
            act(1:n(1)) = u(1:n(1),j,k) > 0
            call line(u(:,j,k), tmp, act)
          end do
        end do
        !$omp end parallel do
      contains
        subroutine line(l, tmp, act)
          real(knd), intent(inout) :: l(-2:)
          real(knd), intent(inout) :: tmp(-4:)
          logical, intent(inout) :: act(-4:)
          integer :: m, nd
          nd = n(dir)
          act(-4:0) = .false.
          act(nd+1:nd+5) = .false.
          do m = 1, nd
            if (.not. act(m)) cycle
            l(m) = tmp(m) + 0.5_knd * (tmp(m-1) - tmp(m))
          end do
        end subroutine line
      end subroutine filter5

      subroutine gradient(u, s)
        real(knd), intent(in) :: u(:,:,:)
        real(knd), intent(inout) :: s(:,:,:)
        real(knd) :: g(3)
        integer :: i, j, k
        !$omp parallel do private(i, j, k, g)
        do k = 2, size(u,3) - 1
          do j = 2, size(u,2) - 1
            do i = 2, size(u,1) - 1
              call differences(g, i, j, k)
              s(i,j,k) = g(1) + g(2) + g(3)
            end do
          end do
        end do
        !$omp end parallel do
      contains
        pure subroutine differences(g, i, j, k)
          real(knd), intent(out) :: g(3)
          integer, intent(in) :: i, j, k
          g(1) = u(i+1,j,k) - u(i-1,j,k)
          g(2) = u(i,j+1,k) - u(i,j-1,k)
          g(3) = u(i,j,k+1) - u(i,j,k-1)
        end subroutine differences
      end subroutine gradient
    end module filters
    """)


def test_a_filter_whose_line_procedure_takes_private_arrays_of_run_time_size_compiles_unasked(
    tmp_path,
):
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")
    source = tmp_path / "filters.f90"
    source.write_text(FILTERS)
    project = ResidentProject(
        sources=(source,),
        selection=Selection(("filters::filter5", "filters::gradient")),
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    row = prepared["selection"]

    # In place of the call, the line's statements work on elements of the
    # private arrays, which get elements for each iteration: the filter's three
    # nests are entries.
    # The gradient's call passes scalars and a private array of fixed size,
    # which the entry takes in as they stand: it stays a call.
    assert (row["entries"], row["nests"], row["rejected"]) == (2, 4, [])
    assert [
        (item["callee"], item.get("inlined")) for item in prepared["inlined"]
    ] == [("filters::filter5::line", True)]
    assert sorted(
        (item["array"], item.get("expanded"))
        for item in prepared["private_arrays"]
    ) == [
        ("act", True),
        ("tmp", True),
    ]
    text = (tmp_path / "prepared/sources/filters.f90").read_text()
    assert "call line(" not in text
    assert "call differences(g, i, j, k)" in text


OTHER_STEP = dedent("""\
    module other
      implicit none
    contains
      subroutine step(w)
        integer, intent(inout) :: w(:)
        w(1) = -1
      end subroutine
    end module
    """)

MODULE_STEP = dedent("""\
    module config
      implicit none
    contains
      subroutine step(v)
        integer, intent(inout) :: v(:)
        v(1) = 1
      end subroutine
      subroutine run(v)
        use other, only: step
        integer, intent(inout) :: v(:)
        call step(v)
      end subroutine
    end module
    """)


def prepare_step(tmp_path, source, callers, inline):
    """Prepare the source and check both passes keep the call to step."""
    text, records = inline_calls(source, callers, inline)
    assert text == source
    assert "reason" in records[0]

    path = tmp_path / "config.f90"
    path.write_text(source)
    prepared = prepare(
        ResidentProject((path,), Selection(callers, inline=inline)),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert "reason" in prepared["inlined"][0]
    directory = tmp_path / "prepared"
    assert "call step(" in (directory / "sources/config.f90").read_text()

    # Before splicing in the runtime calls, preparation reads the configured
    # source wherever the passes wrote no replacement for it.
    (configured,) = (directory / "configured").glob("*config.f90")
    rewritten = directory / "rewritten" / configured.name
    return (rewritten if rewritten.exists() else configured).read_text()


def test_use_hides_module_step_on_inline_list(tmp_path):
    source = OTHER_STEP + MODULE_STEP
    text = prepare_step(tmp_path, source, ("config::run",), ("config::step",))
    assert run_before_and_after(tmp_path, source, RUN_V_MAIN, text) == [
        ["-1"],
        ["-1"],
    ]


def test_use_hides_internal_step_that_would_keep_nest_on_host(tmp_path):
    source = OTHER_STEP + dedent("""\
        module config
          implicit none
        contains
          subroutine outer(v)
            integer, intent(inout) :: v(:, :)
            call run(v)
          contains
            subroutine run(v)
              use other, only: step
              integer, intent(inout) :: v(:, :)
              integer :: i
              do i = 1, 2
                call step(v(:, i))
              end do
            end subroutine
            subroutine step(w)
              integer, intent(inout) :: w(:)
              w(1) = 1
            end subroutine
          end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use config, only: outer
          integer :: v(2, 2)
          v = 0
          call outer(v)
          print *, v(1, :)
        end program
        """)
    text = prepare_step(tmp_path, source, ("config::*",), ())
    assert run_before_and_after(tmp_path, source, main, text) == [
        ["-1", "-1"],
        ["-1", "-1"],
    ]


def test_use_of_same_module_step_allows_inlining():
    source = MODULE_STEP.replace("use other", "use config")
    text, records = inline_calls(source, ["config::run"], ["config::step"])
    assert records[0].get("inlined")
    assert "call step(v)" not in text


@pytest.mark.parametrize(
    ("declaration", "setup"),
    [
        ("integer :: a(0:1)", ""),
        ("integer :: a(lo:1)", ""),
        ("integer, allocatable :: a(:)", "allocate(a(0:1))"),
    ],
)
def test_inlining_uses_bounds_of_imported_array(tmp_path, declaration, setup):
    source = dedent(f"""\
        module data
          integer, parameter :: lo = 0
          {declaration}
        end module
        module config
          implicit none
          integer, parameter :: lo = 1
          integer :: a(1:2)
        contains
          subroutine step(v)
            integer, intent(inout) :: v(:)
            v(1) = 7
          end subroutine
          subroutine run()
            use data, only: a
            call step(a)
          end subroutine
        end module
        """)
    main = dedent(f"""\
        program main
          use config, only: run
          use data, only: a
          {setup}
          a = 0
          call run()
          print *, a
        end program
        """)
    text, _records = inline_calls(source, ["config::run"], ["config::step"])
    assert run_before_and_after(tmp_path, source, main, text) == [
        ["7", "0"],
        ["7", "0"],
    ]


@pytest.mark.parametrize(
    ("declaration", "setup"),
    [
        ("integer :: a(lo:1)", ""),
        ("integer, allocatable :: a(:)", "allocate(a(0:1))"),
    ],
)
def test_block_array_with_nonliteral_bounds_keeps_call(
    tmp_path, declaration, setup
):
    source = dedent(f"""\
        module config
        implicit none
        contains
        subroutine step(v)
          integer, intent(inout) :: v(:)
          v(1) = 7
        end subroutine
        subroutine run()
          block
            integer, parameter :: lo = 0
            {declaration}
            {setup}
            a = 0
            block
              integer, parameter :: lo = 1
              call step(a)
            end block
            print *, a
          end block
        end subroutine
        end module
        """)
    main = dedent("""\
        program main
          use config, only: run
          call run()
        end program
        """)
    text, records = inline_calls(source, ["config::run"], ["config::step"])
    assert run_before_and_after(tmp_path, source, main, text) == [
        ["7", "0"],
        ["7", "0"],
    ]
    assert "reason" in records[0]
