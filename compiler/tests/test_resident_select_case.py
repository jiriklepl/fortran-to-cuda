"""A SELECT CASE on a variable becomes an IF construct, whatever is above it."""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.directives import expand_directives
from compiler.resident.helpers import prepare_helpers
from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    check_queue_modes,
    prepare_sources,
    run_before_and_after,
)

# What stands above a SELECT CASE and says nothing to the compiler.
ABOVE = {
    "nothing": "",
    "comment": "! note\n",
    "blank line": "\n",
    "several": "\n! note\n\n! more\n",
}

above_construct = pytest.mark.parametrize("above", ABOVE.values(), ids=ABOVE)


def write_work(statements: str, helper: str = "") -> str:
    """Write a module whose routine `step` runs `statements` for each `i`."""
    return (
        dedent("""\
        module work
          implicit none
          integer, parameter :: one = 1
          logical, parameter :: yes = .true.
          type point
            integer :: kind
            logical :: wet
          end type
        contains
        HELPER
        integer function next(k)
          integer, intent(in) :: k
          next = k + 1
        end function
        subroutine step(a, b, k, points, flag, n)
          integer, intent(in) :: n, k(n)
          type(point), intent(in) :: points(n)
          logical, intent(in) :: flag
          real(8), intent(inout) :: a(n), b(n)
          integer :: i, j
          do i = 1, n
            j = k(i)
        STATEMENTS
          end do
        end subroutine
        end module
        """)
        .replace("HELPER\n", helper)
        .replace("STATEMENTS\n", statements)
    )


# The programs whose Nest is an Entry with nothing above the construct.
# ABOVE stands for what comes above it.
NEST = dedent("""\
    ABOVEselect case (j)
    case (1)
      a(i) = a(i) + 1
    case (2:3, 7)
      b(i) = b(i) + 2
    case default
      a(i) = a(i) + b(i)
    end select
    """)

IN_CASE = dedent("""\
    select case (j)
    case (:3)
      ABOVEselect case (j)
      case (1)
        a(i) = a(i) + 1
      case default
        b(i) = b(i) + 2
      end select
    case default
      a(i) = a(i) + b(i)
    end select
    """)

HELPER = dedent("""\
    subroutine add(x, j)
      real(8), intent(inout) :: x
      integer, intent(in) :: j
      x = x + 1
      ABOVEselect case (j)
      case (1)
        x = x + 1
      case default
        x = x + 2
      end select
    end subroutine
    """)

PROGRAMS = {
    "nest": write_work(NEST),
    "in case": write_work(IN_CASE),
    "helper": write_work("call add(a(i), j)\n", HELPER),
}

each_program = pytest.mark.parametrize(
    "program", PROGRAMS.values(), ids=PROGRAMS
)


@above_construct
@each_program
def test_comment_above_construct_leaves_nest_its_entry(
    tmp_path, program, above
):
    prepared, _ = prepare_sources(
        tmp_path,
        {"work.f90": program.replace("ABOVE", above)},
        ("work::step",),
    )
    selection = prepared["selection"]
    assert (selection["entries"], selection["rejected"]) == (1, [])


@above_construct
def test_comments_and_directives_keep_their_places(above):
    source = dedent("""\
        subroutine step(a, k, n)
          integer, intent(in) :: k, n
          real(8), intent(inout) :: a(n)
          integer :: i
          !$fort enter
        {above}{construct}
        end subroutine
        """)
    construct = dedent("""\
        select case (k)
        ! ahead of the first case
        !$fort observe(a)
        case (1) ! first
          ! above the loop
          !$fort publish
          do i = 1, n
            a(i) = a(i) + 1
          end do
        case default
          ! above the inner construct
          select case (n)
          case (2)
            a(1) = 0
          end select
        end select""")
    text, _ = prepare_helpers(
        source.format(above=above, construct=construct), ["$external::step"]
    )
    assert text == source.format(
        above=above,
        construct=dedent("""\
            ! ahead of the first case
            !$fort observe(a)
            if (k == (1)) then
              ! above the loop
              !$fort publish
              do i = 1, n
                a(i) = a(i) + 1
              end do
            else
              ! above the inner construct
              if (n == (2)) then
                a(1) = 0
              end if
            end if"""),
    )


# Each selector value has its own branch, and 9 takes the default.
MAIN = dedent("""\
    program main
      use work
      implicit none
      integer, parameter :: n = 9
      type(point) :: points(n)
      real(8) :: a(n), b(n)
      integer :: i
      points = point(1, .true.)
      a = [(i, i = 1, n)]
      b = [(10*i, i = 1, n)]
      !$fort enter
      call step(a, b, [(i, i = 1, n)], points, .true., n)
      !$fort leave
      print *, a, b
      !$fort close
    end program
    """)


@each_program
def test_construct_below_comment_gives_native_values(tmp_path, program):
    source = program.replace("ABOVE", ABOVE["several"])
    text, records = prepare_helpers(source, ["work::step"])
    assert any("cases" in record for record in records)
    assert "select case" not in text
    before, after = run_before_and_after(tmp_path, source, MAIN, text)
    assert after == before


@pytest.mark.cuda
@each_program
def test_device_gives_native_values_below_comment(
    tmp_path, resident_builder, program
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": program.replace("ABOVE", ABOVE["several"])},
        {"main": MAIN},
        ("work::step",),
    )
    check_queue_modes(binaries, "main", tmp_path, launches=1)


# LOGICAL selectors with their CASE values.
# None is spelled as a literal constant, so only its type tells.
LOGICAL_SELECTORS = {
    "dummy argument": ("flag", "yes"),
    "component": ("points(i)%wet", "yes"),
    "operation": ("flag", ".not. yes"),
    "comparison": ("flag", "one == 1"),
}

# Where the named constants come from.
CONSTANTS = {
    "same module": "",
    "other module": dedent("""\
        module values
          implicit none
          integer, parameter :: one = 1
          logical, parameter :: yes = .true.
        end module
        """),
}

each_origin = pytest.mark.parametrize(
    "constants", CONSTANTS.values(), ids=CONSTANTS
)


def write_sources(program: str, constants: str) -> dict[str, str]:
    """Write the program, with its constants in another module if given."""
    if not constants:
        return {"work.f90": program}

    declared = "\n".join(program.splitlines()[2:4]) + "\n"
    assert "one = 1" in declared
    assert "yes = .true." in declared
    program = program.replace(declared, "").replace(
        "  implicit none\n", "  use values\n  implicit none\n", 1
    )
    return {"values.f90": constants, "work.f90": program}


@above_construct
@each_origin
@pytest.mark.parametrize(
    ("selector", "value"), LOGICAL_SELECTORS.values(), ids=LOGICAL_SELECTORS
)
def test_logical_selector_stays_as_written(
    tmp_path, selector, value, constants, above
):
    construct = dedent(f"""\
        select case ({selector})
        case ({value})
          a(i) = a(i) + 1
        case default
          b(i) = b(i) + 1
        end select
        """)
    prepared, texts = prepare_sources(
        tmp_path,
        write_sources(write_work(above + construct), constants),
        ("work::step",),
    )
    assert construct in texts["work.f90"]
    check_prepared_fortran(tmp_path, prepared)

    selection = prepared["selection"]
    assert selection["entries"] == 0
    assert [record["reason"] for record in selection["rejected"]] == [
        "unsupported inline numerical statement: Case_Construct"
    ]


@above_construct
@each_origin
@pytest.mark.parametrize("selector", ["j", "points(i)%kind"])
def test_integer_constant_as_case_value_leaves_nest_its_entry(
    tmp_path, selector, constants, above
):
    construct = dedent(f"""\
        select case ({selector})
        case (one)
          a(i) = a(i) + 1
        case (one + 1:)
          b(i) = b(i) + 1
        end select
        """)
    prepared, _ = prepare_sources(
        tmp_path,
        write_sources(write_work(above + construct), constants),
        ("work::step",),
    )
    selection = prepared["selection"]
    assert (selection["entries"], selection["rejected"]) == (1, [])


class Shadowed(NamedTuple):
    """A selector whose name an inner scope or a missing module gives."""

    # The statements with `SELECT` for the construct.
    statements: str

    selector: str
    value: str
    becomes_if: bool


SHADOWED = {
    "logical over integer": Shadowed(
        "associate (j => points(i)%wet)\nSELECTend associate\n",
        "j",
        "yes",
        False,
    ),
    "integer over logical": Shadowed(
        "associate (flag => points(i)%kind)\nSELECTend associate\n",
        "flag",
        "one",
        True,
    ),
    "logical in block": Shadowed(
        "block\nlogical :: j\nj = flag\nSELECTend block\n", "j", "yes", False
    ),
    "integer in block": Shadowed(
        "block\ninteger :: flag\nflag = j\nSELECTend block\n",
        "flag",
        "one",
        True,
    ),
    "unknown type": Shadowed(
        "block\nuse elsewhere\nSELECTend block\n", "mode", "chosen", False
    ),
    "unknown selector": Shadowed(
        "block\nuse elsewhere\nSELECTend block\n", "mode", "2", True
    ),
}


@pytest.mark.parametrize("shadowed", SHADOWED.values(), ids=SHADOWED)
def test_innermost_scope_gives_type_of_selector(shadowed):
    construct = dedent(f"""\
        select case ({shadowed.selector})
        case ({shadowed.value})
          a(i) = a(i) + 1
        end select
        """)
    source = write_work(shadowed.statements.replace("SELECT", construct))
    text, _ = prepare_helpers(source, ["work::step"])
    assert ("select case" in text) is not shadowed.becomes_if


# Constructs that stay as they are, by what makes them stay.
STAYING = {
    "computed selector": ("select case (k + 1)", "case (1)", "end select"),
    "function in selector": (
        "select case (points(next(k))%kind)",
        "case (1)",
        "end select",
    ),
    "name": ("pick: select case (k)", "case (1)", "end select pick"),
    "logical selector": ("select case (flag)", "case (yes)", "end select"),
}

# A directive of each kind that writes code.
WRITING = (
    "enter",
    "leave",
    "stay",
    "end stay",
    "close",
    "publish",
    "observe(a)",
    "release(a)",
    "active(flag)",
)


def write_directive_source(construct, above="", ahead=""):
    """Write a module with a Nest in a SELECT CASE outside every loop."""
    opening, case, end = construct
    return dedent("""\
        module work
          implicit none
          logical, parameter :: yes = .true.
          type point
            integer :: kind
          end type
          logical :: flag = .true.
        contains
        integer function next(k)
          integer, intent(in) :: k
          next = k + 1
        end function
        subroutine step(a, k, points, n)
          integer, intent(in) :: n, k
          type(point), intent(in) :: points(n)
          real(8), intent(inout) :: a(n)
          integer :: i
        {above}{opening}
        {ahead}{case}
          do i = 1, n
            a(i) = a(i) + 1
          end do
        {end}
        end subroutine
        end module
        """).format(
        opening=opening, case=case, end=end, above=above, ahead=ahead
    )


@above_construct
@pytest.mark.parametrize("construct", STAYING.values(), ids=STAYING)
def test_directive_ahead_of_first_case_of_staying_construct_is_refused(
    tmp_path, construct, above
):
    source = write_directive_source(construct, above, "! note\n!$fort enter\n")
    line = source.splitlines().index("!$fort enter") + 1
    with pytest.raises(
        ValueError, match=rf"enter .* line {line} of .*work\.f90"
    ):
        prepare_sources(tmp_path, {"work.f90": source}, ("work::step",))


@pytest.mark.parametrize("directive", WRITING)
def test_every_directive_with_code_is_refused_ahead_of_first_case(directive):
    source = write_directive_source(
        STAYING["computed selector"], ahead=f"!$fort {directive}\n"
    )
    line = source.splitlines().index(f"!$fort {directive}") + 1
    name = directive.partition("(")[0]
    with pytest.raises(
        ValueError, match=f"The {name} directive on line {line}"
    ):
        expand_directives(source)


@pytest.mark.parametrize("directive", ["host", "reduction(+: a)"])
def test_directive_without_code_is_accepted_ahead_of_first_case(directive):
    construct = STAYING["computed selector"]
    text, records = expand_directives(
        write_directive_source(construct, ahead=f"!$fort {directive}\n")
    )
    assert text == write_directive_source(construct)
    assert len(records) == 1


@above_construct
def test_directives_around_construct_that_becomes_if_take_effect(
    tmp_path, above
):
    source = write_directive_source(
        ("select case (k)", "case (1)", "end select"),
        "!$fort enter\n" + above,
        "!$fort publish\n",
    ).replace("  do i", "  !$fort observe(a)\n  do i")
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )
    text = texts["work.f90"]
    places = [
        text.index(part)
        for part in ("%begin_epoch(", "%publish()", "if (k == (1))")
    ]
    assert places == sorted(places)
    assert "%observe(" in text[places[-1] :]
    check_prepared_fortran(tmp_path, prepared)


# The construct in a loop between two Nests, which keep `a` on the device.
HOST_LOOP = dedent("""\
    module work
      implicit none
      logical, parameter :: yes = .true.
      real(8), allocatable :: a(:)
    contains
    subroutine step(k, flag, n)
      integer, intent(in) :: n, k
      logical, intent(in) :: flag
      integer :: i, m
      do i = 1, n
        a(i) = a(i) + 1
      end do
      do m = 1, 2
    {above}{opening}
        {case}
          print *, a(1)
        {end}
      end do
      do i = 1, n
        a(i) = a(i) * 2
      end do
    end subroutine
    end module
    """)


@above_construct
@pytest.mark.parametrize(
    "construct",
    [
        ("select case (k)", "case (1)", "end select"),
        STAYING["computed selector"],
        STAYING["name"],
        STAYING["logical selector"],
    ],
    ids=["becomes if", "computed selector", "name", "logical selector"],
)
def test_host_directive_above_construct_speaks_of_loop_around_it(
    tmp_path, construct, above
):
    opening, case, end = construct
    source = HOST_LOOP.format(
        above="!$fort host\n" + above, opening=opening, case=case, end=end
    )
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )

    # The loop takes care of its own accesses, so FTC writes and reports none.
    assert prepared["selection"]["entries"] == 2
    assert prepared["audit"] == []
    assert "%observe(" not in texts["work.f90"]
