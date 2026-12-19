"""
A procedure gets a second body with the branches that assumed conditions decide
folded away.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.frontend.syntax import parse_fortran
from compiler.resident.named_constants import (
    NO_CONSTANTS,
    collect_integer_constants,
)
from compiler.resident.procedures import list_procedures
from compiler.resident.project import (
    Assumption,
    ResidentProject,
    Selection,
    prepare,
)
from compiler.resident.specialize import specialize
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    require_fortran,
)

CONSTANTS = dedent("""\
    module kinds
      integer, parameter :: WALL = 1, PERIODIC = 3, &  ! boundary kinds
                            INLET = 4
      integer, parameter :: west = 1, east = 2
      integer, parameter :: shifted = WALL + 1
      real, parameter :: half = 0.5
    end module
    module other
      integer, parameter :: INLET = 4, east = 7
    end module
    """)

SOURCE = dedent("""\
    module faces
      use kinds
      implicit none
      integer :: bc(2), mode
    contains
      subroutine apply(u, n)
        real, intent(inout) :: u(0:)
        integer, intent(in) :: n
        integer :: i
        ! West.
        if (bc(west)==INLET .and. mode/=2) then
          u(0) = 1
        else if (bc(west)==WALL .or. (bc(west)==INLET .and. mode==2)) then
          u(0) = -u(1)
        else if (bc(west)==PERIODIC) then
          do i = 0, 0
            u(i) = u(n)
          end do
        else
          u(0) = u(1)
        end if
        if (bc(east)==PERIODIC) then
          do i = n+1, n+1
            u(i) = u(1)
          end do
        end if
        if (mode==2) then
          u(1) = 0
        else if (bc(west)/=PERIODIC) then
          u(1) = 2
        else
          u(1) = 3
        end if
        if (.not. bc(west)==PERIODIC) u(2) = 0
      end subroutine
    end module
    """)


def find_constant_values(routine, *texts):
    """
    Find the values of the named constants that `routine`, of the last of
    `texts`, sees.
    """
    scope = next(
        scope
        for scope in list_procedures(parse_fortran(texts[-1]))
        if scope.qualified == routine
    )
    return collect_integer_constants(texts).find_values(scope)


def test_a_routine_sees_the_integer_constants_of_the_modules_it_uses():
    # The module `other` gives east another value, but `faces` does not use it.
    # shifted is not a literal, half is not an integer.
    assert find_constant_values("faces::apply", CONSTANTS, SOURCE) == {
        "wall": 1,
        "periodic": 3,
        "inlet": 4,
        "west": 1,
        "east": 2,
    }


def test_a_named_constant_is_read_from_its_declaration_whatever_lines_it_spans():
    # A comment line inside a continued declaration, as ELMM's config_types.f90
    # has one.
    modes = dedent("""\
        module modes
          integer, parameter :: A = 1, &
          ! the masked solver
            B = -4
        contains
          subroutine solve()
          end subroutine
        end module
        """)
    assert find_constant_values("modes::solve", modes) == {"a": 1, "b": -4}


def write_config(module_line, routine_line=""):
    """
    Write the module `config`, whose routine `step` tests `flag`.

    `module_line` comes first in the specification part of `config`, and
    `routine_line` in that of `step`.
    """
    return dedent("""\
        module config
          {module_line}
        contains
          subroutine step(mode, v)
            {routine_line}
            integer, intent(in) :: mode
            integer, intent(out) :: v
            if (mode == flag) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """).format(module_line=module_line, routine_line=routine_line)


def specialize_step(source, condition="mode == 1"):
    """Specialize `config::step` of `source` for `condition`."""
    return specialize(
        source,
        ["config::step"],
        (condition,),
        collect_integer_constants([source]),
    )


def fold_step(source):
    """Write the body of `config::step` that `specialize` folds for mode 1."""
    text = specialize_step(source)
    return text[
        text.index("if ((mode == 1)) then\n") : text.index("    else\n")
    ]


# Two modules give the name `flag` a value; the module of `step` gives it one
# that is no literal.
UNRELATED = dedent("""\
    module unrelated
      integer, parameter :: flag = 1
    end module
    """)

CONFIG = write_config("integer, parameter :: flag = 1 + 1")


@pytest.mark.parametrize("modules", [(UNRELATED, CONFIG), (CONFIG, UNRELATED)])
def test_a_constant_of_another_module_does_not_decide_a_branch(modules):
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step("".join(modules))


@pytest.mark.parametrize(
    "statement",
    [
        "integer :: flag",
        "integer, parameter :: flag = 1 + 1",
        "parameter (flag = 2)",
        "common /shared/ flag",
        "save :: flag",
        "use computed",
        # A module that no source holds may bring any name, also through a
        # module that passes its names on.
        "use outside",
        "use passing",
        # An included file may declare any name, and in a module make any name
        # public.
        "include 'names.inc'",
        "use including",
    ],
)
def test_a_name_of_no_known_value_hides_the_constant_of_an_outer_scope(
    statement,
):
    modules = dedent("""\
        module computed
          integer, parameter :: flag = 1 + 1
        end module
        module passing
          use outside
        end module
        module including
          private
          include 'names.inc'
        end module
        """)
    config = write_config("integer, parameter :: flag = 1", statement)
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step(modules + config)


@pytest.mark.parametrize(
    "statement",
    ["use iso_fortran_env", "use ieee_exceptions", "use iso_c_binding"],
)
def test_intrinsic_module_brings_only_its_own_names(statement):
    # `flag` is no name of an intrinsic module.
    config = write_config("integer, parameter :: flag = 2", statement)
    assert fold_step(config).endswith("then\n      v = 2\n")


def test_name_of_intrinsic_module_hides_outer_constant():
    # `int32` is a name of `iso_fortran_env`.
    config = write_config(
        "integer, parameter :: int32 = 1", "use iso_fortran_env"
    ).replace("mode == flag", "mode == int32")
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step(config)


def test_use_statement_with_intrinsic_uses_no_module_that_source_holds():
    # The intrinsic module, not this one, would bring `int32`.
    environment = dedent("""\
        module iso_fortran_env
          integer, parameter :: flag = 1, int32 = 1
        end module
        """)
    config = write_config(
        "integer, parameter :: flag = 2", "use, intrinsic :: iso_fortran_env"
    )
    assert fold_step(environment + config).endswith("then\n      v = 2\n")
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step(environment + config.replace("mode == flag", "mode == int32"))


@pytest.mark.parametrize(
    "statement",
    [
        "asynchronous :: flag",
        "bind(c) :: flag",
        "data flag /5/",
        "namelist /names/ flag",
        "protected :: flag",
        "public :: flag",
        "save :: flag",
        "volatile :: flag",
    ],
)
def test_a_variable_that_a_used_module_gives_no_type_hides_an_outer_constant(
    statement,
):
    # Without IMPLICIT NONE, each of these statements makes `flag` a variable.
    variables = f"""module variables
  {statement}
end module
"""
    config = write_config("integer, parameter :: flag = 1", "use variables")
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step(variables + config)


def test_a_constant_brought_under_another_name_decides_with_its_value():
    settings = dedent("""\
        module settings
          integer, parameter :: two = 2
        end module
        """)
    config = write_config("use settings, only: flag => two")
    assert fold_step(UNRELATED + settings + config).endswith(
        "then\n      v = 2\n"
    )


# Modules that pass on the `flag` of `unrelated`, or keep a `flag` to
# themselves.
ACCESS = dedent("""\
    module forwarding
      use unrelated
    end module
    module public_listed
      use unrelated
      private
      public :: flag
    end module
    module private_default
      use unrelated
      private
    end module
    module private_statement
      private :: flag
      integer, parameter :: flag = 1
    end module
    module private_attribute
      integer, parameter, private :: flag = 1
    end module
    module private_outside
      use outside
      private
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "assigned"),
    [
        # What a USE statement of the routine brings hides its module's name.
        ("use unrelated", "v = 1"),
        ("use forwarding", "v = 1"),
        ("use public_listed", "v = 1"),
        # A renamed constant comes by the new name alone, also where another USE
        # statement of its module has no list.
        ("use unrelated, only: one => flag", "v = 2"),
        ("use unrelated, one => flag", "v = 2"),
        ("use unrelated, only: one => flag; use unrelated", "v = 2"),
        # A private constant stays in its module.
        ("use private_default", "v = 2"),
        ("use private_statement", "v = 2"),
        ("use private_attribute", "v = 2"),
        # A module that is PRIVATE by default passes on no name that a module no
        # source holds may bring.
        ("use private_outside", "v = 2"),
        # A constant that a DATA statement reads stays one.
        ("integer :: k; data k /flag/", "v = 2"),
        ("real :: a(2); data (a(i), i = 1, flag) /flag*0.0/", "v = 2"),
    ],
)
def test_a_routine_sees_the_constant_that_its_scopes_give_the_name(
    statement, assigned
):
    config = write_config("integer, parameter :: flag = 2", statement)
    assert fold_step(UNRELATED + ACCESS + config).endswith(
        f"then\n      {assigned}\n"
    )


def test_without_constants_each_module_that_a_routine_uses_may_bring_any_name():
    # The `flag` of `unrelated` hides that of `config`.
    config = write_config("integer, parameter :: flag = 2", "use unrelated")
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        specialize(
            UNRELATED + config, ["config::step"], ("mode == 1",), NO_CONSTANTS
        )


def test_decided_branches_are_folded_in_a_copy_of_the_body():
    constants = collect_integer_constants([CONSTANTS])
    result = specialize(
        SOURCE,
        ["faces::apply"],
        ("bc(west) == PERIODIC", "bc(east) == PERIODIC"),
        constants,
    )
    head, rest = result.split("""\
    if ((bc(west) == PERIODIC) .and. &
        (bc(east) == PERIODIC)) then
""")
    folded, original = rest.split(
        """\
    else
    if (bc(west)==INLET .and. mode/=2) then
""",
        1,
    )

    # Declarations and the comment before the first statement come first,
    # unchanged; the original body follows.
    first = "    if (bc(west)==INLET .and. mode/=2) then\n"
    assert head == SOURCE.split(first)[0]
    assert (
        original
        == SOURCE.split(first)[1].split("  end subroutine")[0]
        + """\
    end if
  end subroutine
end module
"""
    )

    # The two decided chains leave their periodic nests next to each other.
    assert folded.startswith("""\
      do i = 0, 0
        u(i) = u(n)
      end do
      do i = n+1, n+1
        u(i) = u(1)
      end do
""")

    # An undecided branch stays, a decided false one goes, and a decided true
    # one becomes the ELSE.
    assert (
        """\
    if (mode==2) then
      u(1) = 0
    else
      u(1) = 3
    end if
"""
        in folded
    )
    assert "u(1) = 2" not in folded

    # A one-line IF is left as it is.
    assert folded.rstrip().endswith("if (.not. bc(west)==PERIODIC) u(2) = 0")


def test_an_else_if_that_becomes_the_first_branch_is_an_if():
    constants = collect_integer_constants([CONSTANTS])
    result = specialize(
        SOURCE, ["faces::apply"], ("bc(west) == WALL",), constants
    )
    folded = result.split("    if ((bc(west) == WALL)) then\n")[1].split(
        """\
    else
    if (bc(west)==INLET .and. mode/=2) then
"""
    )[0]

    # The inlet branch needs another kind and goes; the wall branch after it is
    # decided and replaces the chain.
    assert folded.startswith("""\
      u(0) = -u(1)
    if (bc(east)==PERIODIC) then
""")

    # In the third chain the first branch is undecided, so the decided one after
    # it becomes its ELSE.
    assert (
        """\
    if (mode==2) then
      u(1) = 0
    else
      u(1) = 2
    end if
"""
        in folded
    )

    # With the first branch dropped and the second undecided, an ELSE IF would
    # have to open the construct.
    result = specialize(
        SOURCE.replace("mode/=2) then", "mode==9) then"),
        ["faces::apply"],
        ("mode == 2",),
        collect_integer_constants([CONSTANTS]),
    )
    folded = result.split("    if ((mode == 2)) then\n")[1].split(
        "    else\n    if (bc(west)==INLET"
    )[0]
    assert folded.startswith(
        "    if (bc(west)==WALL .or. (bc(west)==INLET .and. mode==2)) then\n"
    )


def test_an_order_comparison_of_known_values_is_decided_too():
    # ELMM tells its ordinary boundary kinds from the parallel ones by a range.
    source = SOURCE.replace(
        "    else if (bc(west)==PERIODIC) then\n",
        "    else if (bc(west) < INLET .or. bc(west) >= 9) then\n",
    )
    constants = collect_integer_constants([CONSTANTS])
    folded = specialize(
        source, ["faces::apply"], ("bc(west) == PERIODIC",), constants
    ).split("    else\n    if (bc(west)==INLET")[0]
    assert (
        """\
      do i = 0, 0
        u(i) = u(n)
      end do
    if (bc(east)==PERIODIC) then
"""
        in folded
    )

    folded = specialize(
        source.replace("< INLET", "> INLET"),
        ["faces::apply"],
        ("bc(west) == PERIODIC",),
        constants,
    ).split("    else\n    if (bc(west)==INLET")[0]
    assert (
        """\
      u(0) = u(1)
    if (bc(east)==PERIODIC) then
"""
        in folded
    )
    assert "u(i) = u(n)" not in folded


@pytest.mark.parametrize(
    ("conditions", "message"),
    [
        (
            ("mode == 2 .or. mode == 3",),
            "has the form <expression> <relation> <integer constant>",
        ),
        (
            ("mode /= 2",),
            "has the form <expression> <relation> <integer constant>",
        ),
        (("bc(west) == shifted",), "no known integer value"),
        (("bc(west) == WALL", "bc(west) == PERIODIC"), "contradict each other"),
        (("n == 5",), "decide no branch of faces::apply"),
    ],
)
def test_conditions_that_cannot_be_used_are_refused(conditions, message):
    with pytest.raises(ValueError, match=message):
        specialize(
            SOURCE,
            ["faces::apply"],
            conditions,
            collect_integer_constants([CONSTANTS]),
        )


def test_a_body_that_cannot_be_written_twice_is_refused():
    named = SOURCE.replace(
        "      do i = 0, 0\n", "      halo: do i = 0, 0\n"
    ).replace(
        """\
        u(i) = u(n)
      end do
""",
        """\
        u(i) = u(n)
      end do halo
""",
    )
    with pytest.raises(ValueError, match="cannot be written twice"):
        specialize(
            named,
            ["faces::apply"],
            ("bc(west) == PERIODIC",),
            collect_integer_constants([CONSTANTS]),
        )

    with pytest.raises(
        ValueError, match="Expected the procedure faces::missing"
    ):
        specialize(
            SOURCE,
            ["faces::missing"],
            ("bc(west) == PERIODIC",),
            collect_integer_constants([CONSTANTS]),
        )


@pytest.mark.parametrize(
    "statement",
    [
        "bc(west) = WALL",
        "call reset(bc)",
        "mode = 2",
        dedent("""\
            do mode = 1, 2
                    u(mode) = 0
                  end do"""),
        "forall (mode = 1:2) u(mode) = 0",
        dedent("""\
            associate (mode => n)
                    u(mode) = 0
                  end associate"""),
        dedent("""\
            associate (mode => mode + 1)
                    u(mode) = 0
                  end associate"""),
    ],
)
def test_a_body_that_may_change_what_a_condition_tests_is_refused(statement):
    changing = SOURCE.replace(
        "      u(0) = 1\n", "      u(0) = 1\n      " + statement + "\n"
    )
    conditions = (
        ("mode == 1",) if "mode" in statement else ("bc(west) == PERIODIC",)
    )
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize(
            changing,
            ["faces::apply"],
            conditions,
            collect_integer_constants([CONSTANTS]),
        )


# `step` sets `v` by what `mode` is after `{statement}`, with `buf` holding
# `{buffer}`.
STEP_AFTER_STATEMENT = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(inout) :: mode
        integer, intent(out) :: v
        character(len=64) :: buf
        integer :: k, w(2)
        integer, allocatable :: a(:)
        w = 0
        buf = '{buffer}'
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP = dedent("""\
    program check
      use config
      implicit none
      integer :: mode, v
      mode = 1
      call step(mode, v)
      print *, v
    end program
    """)


def run_program(directory, *texts):
    """Build and run the program with gfortran and return its output words."""
    directory.mkdir()
    (directory / "all.f90").write_text("".join(texts))
    built = subprocess.run(
        [require_fortran(), "all.f90", "-o", "run"],
        cwd=directory,
        check=False,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    return subprocess.run(
        ["./run"], cwd=directory, check=True, capture_output=True, text=True
    ).stdout.split()


@pytest.mark.parametrize(
    ("buffer", "statement"),
    [
        ("2", "read (buf, *) mode"),
        ("x", "read (buf, *, iostat=mode) k"),
        ("", "allocate (a(2), stat=mode)"),
        ("", "write (buf, *) (w(mode), mode = 1, 2)"),
        (
            "",
            dedent("""\
                associate (m => mode)
                      m = 2
                    end associate"""),
        ),
    ],
)
def test_body_changing_tested_variable_without_assigning_its_name_is_refused(
    tmp_path, buffer, statement
):
    source = STEP_AFTER_STATEMENT.format(buffer=buffer, statement=statement)

    # The statement changes `mode` before the IF tests it: called with mode 1,
    # the routine takes the ELSE branch.
    assert run_program(tmp_path / "original", source, CALL_STEP) == ["2"]

    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


@pytest.mark.parametrize(
    "statement",
    [
        "write (buf, *) mode",
        "k = w(mode)",
        "k = abs(mode)",
        "k = max(mode, 1)",
        "read (buf, *, iostat=k) w(mode)",
        "read (buf, *) (w(k), k = 1, mode)",
        "allocate (a(mode), stat=k)",
        "write (buf, *) (w(k), k = 1, mode)",
        "forall (k = 1:mode) w(k) = mode",
        dedent("""\
            do concurrent (k = 1:mode)
                  w(k) = mode
                end do"""),
        dedent("""\
            associate (m => mode)
                  w(m) = m
                end associate
                associate (m => mode)
                  w(m) = m
                end associate"""),
    ],
)
def test_body_only_reading_tested_variable_is_specialized(tmp_path, statement):
    source = STEP_AFTER_STATEMENT.format(buffer="2", statement=statement)
    text = specialize_step(source)
    assert run_program(tmp_path / "original", source, CALL_STEP) == ["1"]
    assert run_program(tmp_path / "specialized", text, CALL_STEP) == ["1"]


def write_namelist_step(statement, buffer):
    """
    Write `step` of `STEP_AFTER_STATEMENT` where the group `settings` holds
    `mode` and the group `others` holds `k`.
    """
    return STEP_AFTER_STATEMENT.format(
        buffer=buffer, statement=statement
    ).replace(
        "    integer :: k, w(2)\n",
        "    integer :: k, w(2)\n"
        "    namelist /settings/ mode\n"
        "    namelist /others/ k\n",
    )


# A NAMELIST read changes the objects of its group, which it does not name.
@pytest.mark.parametrize(
    "statement", ["read (buf, nml=settings)", "read (buf, settings)"]
)
def test_namelist_read_changing_tested_variable_is_refused(tmp_path, statement):
    source = write_namelist_step(statement, "&settings mode=2 /")
    assert run_program(tmp_path / "original", source, CALL_STEP) == ["2"]

    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


def test_namelist_read_of_other_variables_is_specialized(tmp_path):
    source = write_namelist_step("read (buf, nml=others)", "&others k=2 /")
    text = specialize_step(source)
    assert run_program(tmp_path / "original", source, CALL_STEP) == ["1"]
    assert run_program(tmp_path / "specialized", text, CALL_STEP) == ["1"]


def test_namelist_read_of_group_sources_do_not_show_is_refused():
    source = STEP_AFTER_STATEMENT.format(
        buffer="", statement="read (buf, nml=settings)"
    ).replace("  implicit none\n", "  use outside\n  implicit none\n", 1)
    with pytest.raises(
        ValueError,
        match="reads the namelist group settings, whose objects the sources do not show",
    ):
        specialize_step(source)


def test_namelist_read_of_used_group_changing_renamed_variable_is_refused(
    tmp_path,
):
    source = dedent("""\
        module settings
          implicit none
          integer :: mode = 1
          namelist /inputs/ mode
        end module
        module config
          use settings, only: inputs, chosen => mode
          implicit none
        contains
          subroutine step(v)
            integer, intent(out) :: v
            character(len=64) :: buf
            buf = '&inputs mode=2 /'
            read (buf, nml=inputs)
            if (chosen == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    main = dedent("""\
        program check
          use config
          implicit none
          integer :: v
          call step(v)
          print *, v
        end program
        """)
    assert run_program(tmp_path / "original", source, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize(
            source,
            ["config::step"],
            ("chosen == 1",),
            collect_integer_constants([source]),
        )


STEP_WITH_FUNCTION = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(inout) :: mode
        integer, intent(out) :: v
        integer :: k, w(2)
        w = 0
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine

      integer function bump(m)
        integer, intent(inout) :: m
        m = 2
        bump = 1
      end function
    end module
    """)


@pytest.mark.parametrize(
    "statement",
    [
        "k = bump(mode)",
        "if (bump(mode) > 0) k = 1",
        dedent("""\
            do k = 1, bump(mode)
                  w(k) = k
                end do"""),
        "w(bump(mode)) = 1",
        "k = bump(m = mode)",
        dedent("""\
            associate (m => mode)
                  k = bump(m)
                end associate"""),
    ],
)
def test_function_reference_changing_tested_variable_is_refused(
    tmp_path, statement
):
    source = STEP_WITH_FUNCTION.format(statement=statement)
    assert run_program(tmp_path / "original", source, CALL_STEP) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


def test_defined_operation_naming_tested_variable_is_refused(tmp_path):
    source = dedent("""\
        module config
          implicit none
          integer :: mode
          interface operator(.bump.)
            module procedure bump
          end interface
        contains
          subroutine step(v)
            integer, intent(out) :: v
            integer :: k
            k = .bump. mode
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine

          integer function bump(m)
            integer, intent(in) :: m
            mode = m + 1
            bump = 1
          end function
        end module
        """)
    main = dedent("""\
        program check
          use config
          implicit none
          integer :: v
          mode = 1
          call step(v)
          print *, v
        end program
        """)
    assert run_program(tmp_path / "original", source, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


def test_shadowed_intrinsic_changing_tested_variable_is_refused(tmp_path):
    source = dedent("""\
        module config
          implicit none
        contains
          subroutine step(mode, v)
            integer, intent(inout) :: mode
            integer, intent(out) :: v
            integer :: k
            k = abs(mode)
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine

          integer function abs(m)
            integer, intent(inout) :: m
            m = 2
            abs = 1
          end function
        end module
        """)
    assert run_program(tmp_path / "original", source, CALL_STEP) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


def test_cross_module_array_reference_is_specialized(tmp_path):
    other = dedent("""\
        module tables
          implicit none
          integer :: table(2) = (/ 10, 20 /)
        end module
        """)
    source = dedent("""\
        module config
          use tables
          implicit none
        contains
          subroutine step(mode, v)
            integer, intent(inout) :: mode
            integer, intent(out) :: v
            integer :: k
            k = table(mode)
            if (mode == 1) then
              v = k
            else
              v = 0
            end if
          end subroutine
        end module
        """)
    text = specialize(
        source,
        ["config::step"],
        ("mode == 1",),
        collect_integer_constants([source, other]),
    )
    assert run_program(tmp_path / "original", other, source, CALL_STEP) == [
        "10"
    ]
    assert run_program(tmp_path / "specialized", other, text, CALL_STEP) == [
        "10"
    ]


STEP_WITH_POINTER = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(inout), target :: mode
        integer, intent(out) :: v
        integer, pointer :: p
        integer :: k
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        (
            dedent("""\
                p => mode
                    p = 2"""),
            ["2"],
        ),
        (
            dedent("""\
                p => mode
                    k = p"""),
            ["1"],
        ),
        (
            dedent("""\
                associate (m => mode)
                      p => m
                      p = 2
                    end associate"""),
            ["2"],
        ),
    ],
)
def test_pointer_assignment_targeting_tested_variable_is_refused(
    tmp_path, statement, expected
):
    source = STEP_WITH_POINTER.format(statement=statement)
    assert run_program(tmp_path / "original", source, CALL_STEP) == expected
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


def test_target_tested_variable_refused_when_pointer_is_changed(tmp_path):
    source = dedent("""\
        module config
          implicit none
          type holder
            integer, pointer :: p => null()
            integer :: x = 0
          end type
        contains
          subroutine step(mode, p, obj, v)
            integer, intent(inout), target :: mode
            integer, pointer, intent(inout) :: p
            type(holder), intent(inout) :: obj
            integer, intent(out) :: v
            {statement}
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    main = dedent("""\
        program check
          use config
          implicit none
          integer, target :: mode
          integer, pointer :: p
          type(holder) :: obj
          integer :: v
          mode = 1
          p => mode
          obj%p => mode
          call step(mode, p, obj, v)
          print *, v
        end program
        """)
    for index, statement in enumerate(
        (
            "p = 2",
            "obj%p = 2",
            dedent("""\
                associate (m => p)
                      m = 2
                    end associate"""),
        )
    ):
        case = source.format(statement=statement)
        assert run_program(tmp_path / f"original_{index}", case, main) == ["2"]
        with pytest.raises(
            ValueError, match="may change what an assumed condition tests"
        ):
            specialize_step(case)

    # A separate TARGET statement marks `mode` as a target too.
    separate_target = source.replace(
        "    integer, intent(inout), target :: mode\n",
        """\
    integer, intent(inout) :: mode
    target :: mode
""",
    ).format(statement="p = 2")
    assert run_program(tmp_path / "separate", separate_target, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(separate_target)

    # Writing only known non-pointers, including allocating a temporary array,
    # leaves the routine specialized.
    safe = source.replace(
        "    integer, intent(out) :: v\n",
        """\
    integer, intent(out) :: v
    integer, allocatable :: work(:)
""",
    ).format(
        statement=dedent("""\
            allocate (work(2))
                work(1) = 3
                obj%x = work(1)""")
    )
    text = specialize_step(safe)
    assert run_program(tmp_path / "safe_orig", safe, main) == ["1"]
    assert run_program(tmp_path / "safe_spec", text, main) == ["1"]


@pytest.mark.parametrize(
    "statement",
    [
        "get_ptr(1) = 2",
        "call mutate_val(get_ptr())",
        "call mutate_val(get_ptr(k = 1))",
        "k = bump_val(get_ptr())",
        "call mutate_holder((obj))",
        "call mutate_holder(merge(obj, obj, .true.))",
    ],
)
def test_pointer_result_or_argument_copy_with_tested_target_is_refused(
    tmp_path, statement
):
    source = dedent("""\
        module config
          implicit none
          integer, target :: mode
          type holder
            integer, pointer :: p => null()
          end type
        contains
          function get_ptr(k) result(res)
            integer, intent(in), optional :: k
            integer, pointer :: res
            res => mode
          end function

          subroutine mutate_val(x)
            integer, intent(inout) :: x
            x = 2
          end subroutine

          integer function bump_val(x)
            integer, intent(inout) :: x
            x = 2
            bump_val = 0
          end function

          subroutine mutate_holder(h)
            type(holder), intent(in) :: h
            h%p = 2
          end subroutine

          subroutine step(obj, v)
            type(holder), intent(in) :: obj
            integer, intent(out) :: v
            integer :: k
            {statement}
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """).format(statement=statement)
    main = dedent("""\
        program check
          use config
          implicit none
          type(holder) :: obj
          integer :: v
          mode = 1
          obj%p => mode
          call step(obj, v)
          print *, v
        end program
        """)
    assert run_program(tmp_path / "original", source, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


@pytest.mark.parametrize(
    "statement",
    [
        "call mutate(p)",
        "k = obj%mutate()",
        "k = obj%mutate(a = 1)",
        "k = objs(1)%mutate(k)",
    ],
)
def test_type_bound_and_call_aliasing_with_target_is_refused(
    tmp_path, statement
):
    source = dedent("""\
        module config
          implicit none
          type holder
            integer, pointer :: p => null()
          contains
            procedure :: mutate => holder_mutate
          end type
        contains
          integer function holder_mutate(self, a)
            class(holder), intent(inout) :: self
            integer, intent(in), optional :: a
            self%p = 2
            holder_mutate = 0
          end function

          subroutine mutate(q)
            integer, pointer, intent(inout) :: q
            q = 2
          end subroutine

          subroutine step(mode, p, obj, objs, v)
            integer, intent(inout), target :: mode
            integer, pointer, intent(inout) :: p
            type(holder), intent(inout) :: obj
            type(holder), intent(inout) :: objs(2)
            integer, intent(out) :: v
            integer :: k
            k = 1
            {statement}
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """).format(statement=statement)
    main = dedent("""\
        program check
          use config
          implicit none
          integer, target :: mode
          integer, pointer :: p
          type(holder) :: obj, objs(2)
          integer :: v
          mode = 1
          p => mode
          obj%p => mode
          objs(1)%p => mode
          call step(mode, p, obj, objs, v)
          print *, v
        end program
        """)
    assert run_program(tmp_path / "original", source, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


def test_tested_pointer_component_with_separate_attribute_is_refused(tmp_path):
    source = dedent("""\
        module config
          implicit none
          type holder
            integer, pointer :: p => null()
          end type
        contains
          subroutine step(cfg, t, v)
            type(holder), intent(inout) :: cfg
            allocatable :: cfg
            integer, target, intent(inout) :: t
            integer, intent(out) :: v
            t = 2
            if (cfg%p == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    main = dedent("""\
        program check
          use config
          implicit none
          type(holder), allocatable :: cfg
          integer, target :: t
          integer :: v
          allocate (cfg)
          t = 1
          cfg%p => t
          call step(cfg, t, v)
          print *, v
        end program
        """)
    assert run_program(tmp_path / "original", source, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source, "cfg%p == 1")


def test_pointer_changing_tested_target_of_another_module_is_refused(tmp_path):
    other = dedent("""\
        module state
          implicit none
          integer, target :: mode
        end module
        """)
    source = dedent("""\
        module config
          use state
          implicit none
        contains
          subroutine step(p, v)
            integer, pointer, intent(inout) :: p
            integer, intent(out) :: v
            p = 2
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    main = dedent("""\
        program check
          use state
          use config
          implicit none
          integer, pointer :: p
          integer :: v
          mode = 1
          p => mode
          call step(p, v)
          print *, v
        end program
        """)
    assert run_program(tmp_path / "original", other, source, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize(
            source,
            ["config::step"],
            ("mode == 1",),
            collect_integer_constants([source, other]),
        )


def test_pointer_to_substring_subscripted_by_tested_variable_is_specialized(
    tmp_path,
):
    source = dedent("""\
        module config
          implicit none
        contains
          subroutine step(mode, v)
            integer, intent(in) :: mode
            integer, intent(out) :: v
            character(len=4), target :: strs(2)
            character(len=2), pointer :: p
            strs = 'abcd'
            p => strs(mode)(1:2)
            if (mode == 1) then
              v = len(p)
            else
              v = 0
            end if
          end subroutine
        end module
        """)
    text = specialize_step(source)
    assert run_program(tmp_path / "original", source, CALL_STEP) == ["2"]
    assert run_program(tmp_path / "specialized", text, CALL_STEP) == ["2"]


def test_target_tested_variable_refused_when_undeclared_variable_changes():
    source = dedent("""\
        module config
          use outside
          implicit none
        contains
          subroutine step(mode, v)
            integer, intent(inout), target :: mode
            integer, intent(out) :: v
            ext = 2
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


def test_pointer_tested_variable_refused_when_pointer_or_target_changes(
    tmp_path,
):
    source = dedent("""\
        module config
          implicit none
        contains
          subroutine step(mode, p, t, v)
            integer, pointer, intent(inout) :: mode
            integer, pointer, intent(inout) :: p
            integer, target, intent(inout) :: t
            integer, intent(out) :: v
            {statement}
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    main = dedent("""\
        program check
          use config
          implicit none
          integer, target :: t
          integer, pointer :: mode, p
          integer :: v
          t = 1
          mode => t
          p => t
          call step(mode, p, t, v)
          print *, v
        end program
        """)
    for index, statement in enumerate(("p = 2", "t = 2")):
        case = source.format(statement=statement)
        assert run_program(tmp_path / f"original_{index}", case, main) == ["2"]
        with pytest.raises(
            ValueError, match="may change what an assumed condition tests"
        ):
            specialize_step(case)

    safe = source.format(statement="v = 0")
    text = specialize_step(safe)
    assert run_program(tmp_path / "safe_orig", safe, main) == ["1"]
    assert run_program(tmp_path / "safe_spec", text, main) == ["1"]

    undeclared = dedent("""\
        module config
          use outside
          implicit none
        contains
          subroutine step(mode, v)
            integer, pointer, intent(inout) :: mode
            integer, intent(out) :: v
            ext = 2
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(undeclared)


def test_equivalence_tested_variable_refused_when_equivalence_changes(tmp_path):
    source = dedent("""\
        module config
          implicit none
          integer :: mode, alias
          equivalence (mode, alias)
        contains
          subroutine step(v)
            integer, intent(out) :: v
            {statement}
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    main = dedent("""\
        program check
          use config
          implicit none
          integer :: v
          mode = 1
          call step(v)
          print *, v
        end program
        """)
    changing = source.format(statement="alias = 2")
    assert run_program(tmp_path / "original", changing, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(changing)

    safe = source.format(statement="v = 0")
    text = specialize_step(safe)
    assert run_program(tmp_path / "safe_orig", safe, main) == ["1"]
    assert run_program(tmp_path / "safe_spec", text, main) == ["1"]


def test_undeclared_tested_variable_without_sources_stays_allowed():
    source = dedent("""\
        module config
          use outside
          implicit none
        contains
          subroutine step(p, v)
            integer, pointer, intent(inout) :: p
            integer, intent(out) :: v
            p = 2
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    text = specialize_step(source)
    assert "if ((mode == 1)) then" in text

    # Targeting an undeclared tested variable with => is still refused.
    targeting = source.replace("p = 2", "p => mode")
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(targeting)


@pytest.mark.parametrize(
    ("attribute", "body"),
    [
        ("", "m%mode = 2"),
        ("", "k = bump(m)"),
        (
            ", target",
            dedent("""\
                p => m%mode
                      p = 2"""),
        ),
    ],
)
def test_associate_name_of_select_type_changing_tested_variable_is_refused(
    tmp_path, attribute, body
):
    source = dedent("""\
        module config
          implicit none
          type t
            integer :: mode
          end type
        contains
          integer function bump(x)
            type(t), intent(inout) :: x
            x%mode = 2
            bump = 0
          end function

          subroutine step(cfg, v)
            class(t), intent(inout){attribute} :: cfg
            integer, intent(out) :: v
            integer, pointer :: p
            integer :: k
            select type (m => cfg)
            type is (t)
              {body}
            end select
            if (cfg%mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """).format(attribute=attribute, body=body)
    main = dedent(f"""\
        program check
          use config
          implicit none
          type(t){attribute} :: cfg
          integer :: v
          cfg%mode = 1
          call step(cfg, v)
          print *, v
        end program
        """)
    assert run_program(tmp_path / "original", source, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source, "cfg%mode == 1")


def test_index_hiding_tested_variable_is_refused(tmp_path):
    source = dedent("""\
        module config
          implicit none
        contains
          subroutine step(mode, v)
            integer, intent(in) :: mode
            integer, intent(out) :: v(2)
            v = 0
            do concurrent (mode = 1:2)
              if (mode == 1) then
                v(mode) = 10
              else
                v(mode) = 20
              end if
            end do
          end subroutine
        end module
        """)
    main = dedent("""\
        program check
          use config
          implicit none
          integer :: v(2)
          call step(1, v)
          print *, v
        end program
        """)

    # Inside the loop `mode` is its index, which the condition does not decide.
    assert run_program(tmp_path / "original", source, main) == ["10", "20"]

    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


def test_a_bound_decides_the_comparisons_it_settles_also_inside_loops():
    source = dedent("""\
        module walls
          implicit none
          real :: viscosity
        contains
          subroutine visc(u, n)
            real, intent(inout) :: u(:)
            integer, intent(in) :: n
            integer :: i
            do i = 1, n   ! every point

              if (viscosity <= 0) then
                call stop_run()
              else if (u(i) > 0) then
                u(i) = viscosity * u(i)
              end if
              if (viscosity < 1) u(i) = 2 * u(i)
            end do
          end subroutine
        end module
        """)
    text = specialize(source, ["walls::visc"], ("viscosity > 0",), NO_CONSTANTS)
    folded = text[
        text.index("if ((viscosity > 0)) then") : text.index(
            "    else\n    do i"
        )
    ]

    # The bound settles the first comparison, not the second; what lies between
    # the statements stays.
    assert "stop_run" not in folded
    assert (
        """\
      if (u(i) > 0) then
        u(i) = viscosity * u(i)
      end if
"""
        in folded
    )
    assert "if (viscosity < 1) u(i) = 2 * u(i)" in folded
    assert (
        """\
    do i = 1, n   ! every point

      if (u(i) > 0) then"""
        in folded
    )


def test_a_logical_variable_or_its_negation_decides_the_branches_on_it():
    source = dedent("""\
        module flags
          implicit none
          logical :: buoyant, moist
        contains
          subroutine step(u, n)
            real, intent(inout) :: u(:)
            integer, intent(in) :: n
            integer :: i
            do i = 1, n
              if (buoyant .and. u(i) > 0) then
                u(i) = 2 * u(i)
              else if (moist) then
                u(i) = 0
              end if
            end do
          end subroutine
        end module
        """)
    text = specialize(source, ["flags::step"], (".not. buoyant",), NO_CONSTANTS)
    folded = text[
        text.index("if ((.not. buoyant)) then") : text.index(
            "    else\n    do i"
        )
    ]
    assert "2 * u(i)" not in folded
    assert (
        """\
      if (moist) then
        u(i) = 0
      end if
"""
        in folded
    )


@pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_a_selection_with_assumed_conditions_names_its_procedure_whichever_module_it_is_in(
    tmp_path,
):
    kinds, faces = tmp_path / "kinds.f90", tmp_path / "faces.f90"
    kinds.write_text(CONSTANTS)
    faces.write_text(SOURCE)
    conditions = ("bc(west) == PERIODIC", "bc(east) == PERIODIC")
    prepared = prepare(
        ResidentProject(
            (kinds, faces),
            Selection(
                ("*::apply",),
                assumptions=(Assumption(("*::apply",), conditions),),
            ),
        ),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    text = Path(
        next(
            row["resident"]
            for row in prepared["sources"]
            if row["original"] == str(faces)
        )
    ).read_text()
    assert (
        "if ((bc(west) == PERIODIC) .and. &\n        (bc(east) == PERIODIC)) then"
        in text
    )

    # The conditions are assumed of one procedure: a pattern that names two says
    # too little.
    twice = tmp_path / "twice.f90"
    twice.write_text(SOURCE.replace("module faces", "module others"))
    with pytest.raises(
        ValueError, match=r"need the name of one procedure: \*::apply names 2"
    ):
        prepare(
            ResidentProject(
                (kinds, faces, twice),
                Selection(
                    ("*::apply",),
                    assumptions=(Assumption(("*::apply",), conditions),),
                ),
            ),
            tmp_path / "ambiguous",
            fortran=require_fortran(),
        )


@pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_prepare_specializes_test_of_array_of_another_source(
    tmp_path,
):
    kinds = tmp_path / "kinds.f90"
    kinds.write_text(
        dedent("""\
            module kinds
              implicit none
              integer, parameter :: west = 1, PERIODIC = 3
              integer :: bc(2)
            end module
            """)
    )
    faces = tmp_path / "faces.f90"
    faces.write_text(
        dedent("""\
            module faces
              use kinds
              implicit none
            contains
              subroutine apply(u, n)
                real, intent(inout) :: u(:)
                integer, intent(in) :: n
                integer :: i
                if (bc(west) == PERIODIC) then
                  do i = 1, n
                    u(i) = u(i) + 1.0
                  end do
                else
                  do i = 1, n
                    u(i) = 0.0
                  end do
                end if
              end subroutine
            end module
            """)
    )
    prepared = prepare(
        ResidentProject(
            (kinds, faces),
            Selection(
                ("*::apply",),
                assumptions=(
                    Assumption(("*::apply",), ("bc(west) == PERIODIC",)),
                ),
            ),
        ),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    text = Path(
        next(
            row["resident"]
            for row in prepared["sources"]
            if row["original"] == str(faces)
        )
    ).read_text()
    assert "if ((bc(west) == PERIODIC)) then" in text


# A TARGET dummy may share its storage with another TARGET: with
# `call step(mode, mode, v)`, `x = 2` changes `mode`.
STEP_WITH_TARGETS = dedent("""\
    module config
      implicit none
      integer, target :: shared = 1
    contains
      subroutine step(mode, x, v)
        integer, intent(inout), target :: mode, x
        integer, intent(out) :: v
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "call"),
    [
        ("x = 2", "call step(mode, mode, v)"),
        ("shared = 2", "call step(shared, mode, v)"),
    ],
)
def test_target_changing_tested_target_is_refused(tmp_path, statement, call):
    source = STEP_WITH_TARGETS.format(statement=statement)
    main = dedent("""\
        program check
          use config
          implicit none
          integer, target :: mode
          integer :: v
          mode = 1
          {call}
          print *, v
        end program
        """).format(call=call)
    assert run_program(tmp_path / "original", source, main) == ["2"]
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize_step(source)


# Pointing a pointer elsewhere changes no target's value.
@pytest.mark.parametrize(
    "statement",
    [
        "q => other",
        "nullify (q)",
        dedent("""\
            allocate (q)
                deallocate (q)"""),
    ],
)
def test_pointing_pointer_elsewhere_beside_tested_target_is_specialized(
    tmp_path, statement
):
    source = STEP_WITH_TARGETS.replace(
        "    integer, intent(out) :: v\n",
        "    integer, intent(out) :: v\n"
        "    integer, pointer :: q\n"
        "    integer, target :: other\n",
    ).format(statement=statement)
    main = dedent("""\
        program check
          use config
          implicit none
          integer, target :: mode, x
          integer :: v
          mode = 1
          call step(mode, x, v)
          print *, v
        end program
        """)
    text = specialize_step(source)
    assert run_program(tmp_path / "original", source, main) == ["1"]
    assert run_program(tmp_path / "specialized", text, main) == ["1"]


# Soundness of Specialization: each program below changes, or only reads, the
# variable that the condition of its routine `config::step` tests.
# `specialize` must refuse the routine, or keep what the program prints. A newly
# found hole becomes one more entry; one that `main` still gets wrong carries
# `open_until(<issue>)`, the sub-issue of #153 that fixes it.


@dataclass(frozen=True)
class Program:
    """
    A program whose routine `config::step`, in the last of `sources`, tests
    `condition`; `main` calls it, and the original prints `prints`.

    Where `must_specialize` is set, the program only reads what the condition
    tests: refusing it would be an allowlist that refuses everything.
    """

    sources: tuple[str, ...]
    prints: str
    main: str = CALL_STEP
    condition: str = "mode == 1"
    must_specialize: bool = False


def program(name, *sources, prints, marks=(), **options):
    """List `Program(sources, prints, **options)` as the case `name`."""
    return pytest.param(
        Program(sources, prints, **options), id=name, marks=marks
    )


def open_until(issue):
    """Mark a program that `specialize` gets wrong until `issue` lands."""
    return pytest.mark.xfail(
        strict=True, reason=f"specialize keeps the routine until #{issue}"
    )


# A module variable that `config::step` tests, and procedures that change or
# only read it.
SETTINGS = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    contains
      integer function get_mode()
        get_mode = mode
      end function

      subroutine set()
        mode = 2
      end subroutine
    end module
    """)


def write_settings_step(
    statement,
    use="use settings",
    condition="mode == 1",
    internal="",
    procedures="",
):
    """
    Write `config::step`, which sets `v` by `condition` after `statement`.

    `use` is the USE statement of `config`, `internal` holds the internal
    routines of `step`, and `procedures` the module procedures after it.
    """
    return dedent("""\
        module config
          {use}
          implicit none
        contains
          subroutine step(v)
            integer, intent(out) :: v
            integer :: k
            {statement}
            if ({condition}) then
              v = 1
            else
              v = 2
            end if
        {internal}  end subroutine
        {procedures}end module
        """).format(
        statement=statement,
        use=use,
        condition=condition,
        internal=internal,
        procedures=procedures,
    )


CALL_STEP_OF_SETTINGS = dedent("""\
    program check
      use config
      implicit none
      integer :: v
      call step(v)
      print *, v
    end program
    """)


def settings_program(name, prints, marks=(), must_specialize=False, **parts):
    """List the program of `SETTINGS` and `write_settings_step(**parts)`."""
    return program(
        name,
        SETTINGS,
        write_settings_step(**parts),
        prints=prints,
        main=CALL_STEP_OF_SETTINGS,
        condition=parts.get("condition", "mode == 1"),
        must_specialize=must_specialize,
        marks=marks,
    )


PROGRAMS = [
    # Ways of #153 that `main` does not refuse.
    settings_program(
        "internal function changes mode",
        "2",
        statement="k = inner()",
        internal="""\
  contains
    integer function inner()
      mode = 2
      inner = 0
    end function
""",
        marks=open_until(157),
    ),
    settings_program(
        "internal subroutine changes mode",
        "2",
        statement="call inner()",
        internal="""\
  contains
    subroutine inner()
      mode = 2
    end subroutine
""",
        marks=open_until(157),
    ),
    settings_program(
        "USE rename changes mode",
        "2",
        statement="m2 = 2",
        use="use settings, only: mode, m2 => mode",
        marks=open_until(154),
    ),
    settings_program(
        "module procedure of another source changes mode",
        "2",
        statement="call set()",
        marks=open_until(157),
    ),
    settings_program(
        "module procedure of the same module changes mode",
        "2",
        statement="call set_here()",
        procedures="""\
  subroutine set_here()
    mode = 2
  end subroutine
""",
        marks=open_until(157),
    ),
    settings_program(
        "condition calls a function",
        "2",
        statement="mode = 2",
        condition="get_mode() == 1",
        marks=open_until(154),
    ),
    # Procedures that only read mode, or change another variable.
    settings_program(
        "internal function reads mode",
        "1",
        must_specialize=True,
        statement="k = inner()",
        internal="""\
  contains
    integer function inner()
      inner = mode
    end function
""",
    ),
    settings_program(
        "internal function changes its own mode",
        "1",
        must_specialize=True,
        statement="k = inner()",
        internal="""\
  contains
    integer function inner()
      integer :: mode
      mode = 2
      inner = mode
    end function
""",
    ),
    settings_program(
        "module procedure reads mode",
        "1",
        must_specialize=True,
        statement="k = get_mode()",
    ),
    settings_program(
        "store through pointer to another variable",
        "1",
        must_specialize=True,
        statement="""\
block
      integer, target :: other
      integer, pointer :: p
      p => other
      p = 2
    end block""",
    ),
]


@pytest.mark.parametrize("example", PROGRAMS)
def test_specialization_refuses_routine_or_keeps_what_it_prints(
    tmp_path, example
):
    original = run_program(
        tmp_path / "original", *example.sources, example.main
    )
    assert original == example.prints.split()
    try:
        text = specialize(
            example.sources[-1],
            ["config::step"],
            (example.condition,),
            collect_integer_constants(example.sources),
        )
    except ValueError:
        assert not example.must_specialize
        return
    specialized = run_program(
        tmp_path / "specialized", *example.sources[:-1], text, example.main
    )
    assert specialized == original
