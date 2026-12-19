"""
What a name means in a routine: the passes on the source text (``Names``), the
reader of **Named constants** and the frontend (``SourceEffects``) give one
answer, the resolver's.
"""

import gc
import weakref
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.utils import walk

from compiler.frontend.resolver import UNKNOWN, Declared, Resolver
from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import kind_of, parse_fortran, parse_fortran_once
from compiler.resident.associations import Scopes
from compiler.resident.named_constants import collect_integer_constants
from compiler.resident.names import Modules, Names, Variable
from compiler.resident.procedures import Procedure, list_procedures
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.result_functions import ResultFunctions
from compiler.tests.resident_application_support import require_fortran

# A module that gives `x` a value of its own.
USED_MODULE = dedent("""\
    module used
    implicit none
    integer, parameter :: x = 2, y = 3
    end module
    """)

# It, and modules that keep `x` private and that show it alone.
MODULES = USED_MODULE + dedent("""
        module kept
        implicit none
        integer, parameter :: x = 4
        private :: x
        end module

        module listed
        implicit none
        private
        integer, parameter :: x = 5
        public :: x
        end module
        """)

# The module whose routine `s` asks what `x` means.
HOST = dedent("""\
    module host
    implicit none
    integer, parameter :: x = 1
    contains
    subroutine s(v)
    {statements}
    integer, intent(out) :: v
    v = x
    end subroutine
    end module
    """)


class Answers(NamedTuple):
    """What `x` means in `s`, as each of the three users answers."""

    # The module of the named constant that `Names.locate` finds, "host" for
    # the host's; None where it finds no declaration.
    located: str | None

    # The value that the reader of named constants gives `x`.
    value: int | None

    # The resource of the binding that the frontend finds.
    resource: str | None


def _find_routine(text: str, qualified: str) -> Procedure:
    """Find the routine ``qualified`` of ``text``."""
    return next(
        item
        for item in list_procedures(parse_fortran(text))
        if item.qualified == qualified
    )


def _ask(tmp_path: Path, host: str, sources: str = MODULES) -> Answers:
    """Ask the three users what `x` means in `host::s` of ``host``."""
    routine = _find_routine(host, "host::s")
    located = Names(routine, Modules.read(host, [sources])).locate("x")
    value = collect_integer_constants([sources, host]).find_values(routine)

    paths = [tmp_path / "modules.f90", tmp_path / "host.f90"]
    paths[0].write_text(sources)
    paths[1].write_text(host)
    analysis = SourceEffects(paths)
    binding = analysis.variables.resolve(
        analysis.routines["host::s"].scope, "x"
    )
    return Answers(
        None if located is None else located.module or "host",
        value.get("x"),
        None if binding is None else binding.root,
    )


HOSTS = Answers("host", 1, "host::x")
USED = Answers("used", 2, "used::x")
NOTHING_KNOWN = Answers(None, None, None)


@pytest.mark.parametrize(
    ("statements", "expected"),
    [
        ("use used, only: x", USED),
        ("use used", USED),
        ("use used, only: y", HOSTS),
        ("use used, only: z => x", HOSTS),
        ("use used, z => x", HOSTS),
        # A rename beside a USE statement without ONLY, and two such
        # statements (Fortran 2018, 14.2.2).
        ("use used, only: z => x\nuse used", HOSTS),
        ("use used, z => x\nuse used", HOSTS),
        ("use used\nuse used, z => x", HOSTS),
        # Another name of the same named constant.
        ("use used, only: x\nuse used, only: z => x", USED),
        # PRIVATE and PUBLIC.
        ("use kept", HOSTS),
        ("use listed", Answers("listed", 5, "listed::x")),
        # An intrinsic module brings its own names alone.
        ("use iso_fortran_env", HOSTS),
        ("use, intrinsic :: iso_c_binding", HOSTS),
        # A module that no source holds may bring any name where the users
        # are not given the patterns of its names, but only those that its
        # ONLY list names.
        ("use outside", NOTHING_KNOWN),
        ("use outside, only: z", HOSTS),
        ("use outside, only: x", NOTHING_KNOWN),
        # An included file may declare any name.
        ("include 'names.inc'", NOTHING_KNOWN),
    ],
)
def test_users_agree_on_use_forms(tmp_path, statements, expected):
    host = HOST.format(statements=statements)
    assert _ask(tmp_path, host) == expected


@pytest.mark.parametrize(
    "statement",
    [
        "save :: x",
        "data x /3/",
        "parameter (x = 3)",
        "volatile :: x",
    ],
)
def test_name_of_inner_statement_hides_host_constant(tmp_path, statement):
    # Without IMPLICIT NONE, the statement alone gives `x` a meaning in `s`.
    host = HOST.replace("implicit none\n", "").format(statements=statement)
    assert _ask(tmp_path, host) == NOTHING_KNOWN


def test_routine_written_inside_hides_host_constant(tmp_path):
    host = HOST.format(statements="").replace(
        "v = x\nend subroutine",
        dedent("""\
            v = x()
            contains
            integer function x()
            x = 7
            end function
            end subroutine"""),
    )
    assert _ask(tmp_path, host) == NOTHING_KNOWN


def test_preparation_refuses_module_that_two_sources_hold(tmp_path):
    fortran = require_fortran()
    first, second = tmp_path / "first.f90", tmp_path / "second.f90"
    first.write_text(MODULES)
    second.write_text(USED_MODULE)
    project = ResidentProject((first, second), Selection(("used::*",)))
    with pytest.raises(
        ValueError, match=r"module used is held by .*first\.f90.*second\.f90"
    ):
        prepare(project, tmp_path / "prepared", fortran=fortran)


# A generic name whose routine for REAL(8) changes a variable of its module.
GENERIC = dedent("""\
    module counting
    implicit none
    real(8) :: total = 0
    interface f
      module procedure f, f_counted
    end interface
    contains
    real function f(x)
      real, intent(in) :: x
      f = 2 * x
    end function
    real(8) function f_counted(x)
      real(8), intent(in) :: x
      total = total + x
      f_counted = total
    end function
    end module
    """)

GENERIC_USER = dedent("""\
    module user
    use counting
    implicit none
    contains
    subroutine s(a, b)
      real(8), intent(inout) :: a(:)
      real(8), intent(in) :: b(:)
      integer :: i
      do i = 1, size(a)
        a(i) = f(b(i))
      end do
    end subroutine
    end module
    """)


def test_generic_name_is_no_function_that_only_computes_its_result():
    routine = _find_routine(GENERIC_USER, "user::s")
    statement = next(
        node
        for node in walk(routine.node)
        if kind_of(node) == "Assignment_Stmt"
    )
    functions = ResultFunctions(routine, Modules.read(GENERIC_USER, [GENERIC]))
    assert not functions.calls_only_results(statement, (), ())


# A named constant of a module for kinds, and the host's of the same name.
KINDS = dedent("""\
    module kinds
    implicit none
    integer, parameter :: wp = 4
    end module

    module including
    implicit none
    integer, parameter :: wp = 4
    include 'access.inc'
    contains
    real function f()
      f = 1
    end function
    end module
    """)

KIND_HOST = dedent("""\
    module host
    implicit none
    integer, parameter :: wp = 8
    contains
    subroutine s()
    {statements}
    real(wp) :: a
    a = 1
    end subroutine
    end module
    """)


def _read_kind(tmp_path: Path, host: str) -> int | None:
    """Read the kind that the frontend gives `a` of `host::s` in ``host``."""
    paths = [tmp_path / "kinds.f90", tmp_path / "host.f90"]
    paths[0].write_text(KINDS)
    paths[1].write_text(host)
    analysis = SourceEffects(paths)
    binding = analysis.variables.resolve(
        analysis.routines["host::s"].scope, "a"
    )
    assert binding is not None
    return binding.kind


@pytest.mark.parametrize(
    ("statements", "kind"),
    [
        ("use kinds", 4),
        ("use kinds, only: wp", 4),
        ("use kinds, only: other => wp", 8),
        ("use kinds, only: other => wp\nreal(other) :: b", 8),
        ("use kinds, only: other => wp\nuse kinds", 8),
        ("use kinds, other => wp\nuse kinds", 8),
        ("use outside", None),
        ("include 'kinds.inc'", None),
        # The included file may make `wp` private.
        ("use including", None),
    ],
)
def test_kind_constant_means_what_resolver_says(tmp_path, statements, kind):
    host = KIND_HOST.format(statements=statements)
    assert _read_kind(tmp_path, host) == kind


def test_constant_of_inner_parameter_statement_hides_host_kind(tmp_path):
    # Without IMPLICIT NONE, the statement makes `wp` a named constant of `s`.
    host = KIND_HOST.replace("implicit none\n", "").format(
        statements="parameter (wp = 4)"
    )
    # The frontend may read the named constant, or know only that it is the
    # routine's own.
    assert _read_kind(tmp_path, host) in {4, None}


@pytest.mark.parametrize(
    ("statements", "expected"),
    [
        ("use used\nnamelist /settings/ x", USED),
        ("namelist /settings/ x", HOSTS),
    ],
)
def test_namelist_object_means_what_scopes_give_its_name(
    tmp_path, statements, expected
):
    # A namelist object is no declaration: it is what a USE statement brings,
    # else what the host means by its name.
    host = HOST.replace("implicit none\n", "").format(statements=statements)
    assert _ask(tmp_path, host) == expected


# Two NAMELIST statements of one group, a group that a USE statement brings
# under other names of its objects, and one of the host.
NAMELISTS = dedent("""\
    module settings
    implicit none
    integer :: k, x
    namelist /grp/ k
    namelist /grp/ x
    end module

    module host
    use settings, only: grp, kk => k, xx => x
    implicit none
    integer :: h
    namelist /own/ h
    contains
    subroutine s()
    character(8) :: fmt
    fmt = '(i1)'
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("group", "objects"),
    [
        ("grp", frozenset({"kk", "xx"})),
        ("own", frozenset({"h"})),
        ("fmt", frozenset()),
        ("missing", None),
    ],
)
def test_namelist_group_lists_objects_by_names_routine_sees(group, objects):
    names = Names(
        _find_routine(NAMELISTS, "host::s"), Modules.read(NAMELISTS, [])
    )
    assert names.list_namelist_objects(group) == objects


def test_constants_keep_no_tree_of_routine_asked_about():
    constants = collect_integer_constants([MODULES])
    tree = parse_fortran_once(HOST.format(statements="use used"))
    routine = next(
        item for item in list_procedures(tree) if item.qualified == "host::s"
    )
    assert constants.find_values(routine)["x"] == 2

    kept = weakref.ref(tree)
    del tree, routine
    gc.collect()
    assert kept() is None


def test_kind_constant_comes_by_its_new_name(tmp_path):
    host = KIND_HOST.format(statements="use kinds, only: other => wp").replace(
        "real(wp) :: a", "real(other) :: a"
    )
    assert _read_kind(tmp_path, host) == 4


# Modules that may bring names that no source shows: through a module that
# uses one that no source holds, and through an INCLUDE line.
HIDDEN = dedent("""\
    module passing
    use outside
    end module

    module including
    include 'names.inc'
    end module
    """)


@pytest.mark.parametrize(
    ("statements", "unknown"),
    [
        ("use outside", True),
        ("use passing", True),
        ("use including", True),
        ("include 'names.inc'", True),
        ("use outside, only: z", False),
        ("use iso_fortran_env", False),
    ],
)
def test_names_that_sources_do_not_show_leave_intrinsics_uncertain(
    tmp_path, statements, unknown
):
    paths = [tmp_path / "hidden.f90", tmp_path / "host.f90"]
    paths[0].write_text(HIDDEN)
    paths[1].write_text(HOST.format(statements=statements))
    analysis = SourceEffects(paths)
    scope = analysis.routines["host::s"].scope
    assert analysis._has_unknown_exports(scope) == unknown


def test_renamed_ieee_routine_leaves_host_routine_to_its_name(tmp_path):
    path = tmp_path / "host.f90"
    path.write_text(
        dedent("""\
            module host
            implicit none
            contains
            logical function ieee_is_nan(x)
              real(8), intent(in) :: x
              ieee_is_nan = .false.
            end function
            subroutine s(x, v)
              use, intrinsic :: ieee_arithmetic, only: isnan => ieee_is_nan
              use, intrinsic :: ieee_arithmetic
              real(8), intent(in) :: x
              logical, intent(out) :: v
              v = ieee_is_nan(x)
            end subroutine
            end module
            """)
    )
    analysis = SourceEffects([path])
    scope = analysis.routines["host::s"].scope
    assert analysis._list_candidates(scope, "ieee_is_nan") == [
        "host::ieee_is_nan"
    ]


def test_routine_of_module_that_includes_file_is_no_known_routine(tmp_path):
    host = KIND_HOST.format(statements="use including").replace(
        "a = 1", "a = f()"
    )
    paths = [tmp_path / "kinds.f90", tmp_path / "host.f90"]
    paths[0].write_text(KINDS)
    paths[1].write_text(host)
    analysis = SourceEffects(paths)
    scope = analysis.routines["host::s"].scope
    assert analysis._list_candidates(scope, "f") == []


# A module that gives a derived type of another module a generic constructor
# of the type's name (Fortran 2018, 15.4.3.4.1).
CONSTRUCTED = dedent("""\
    module shapes
    implicit none
    type box
      real(8), allocatable :: w(:)
    end type
    end module

    module boxes
    use shapes
    implicit none
    interface box
      module procedure make_box
    end interface
    contains
    function make_box(n) result(b)
      integer, intent(in) :: n
      type(box) :: b
      allocate(b%w(n))
    end function
    subroutine fill(b)
      type(box), intent(inout) :: b
      b%w = 1
    end subroutine
    end module
    """)


def test_generic_constructor_leaves_type_to_its_name(tmp_path):
    routine = _find_routine(CONSTRUCTED, "boxes::fill")
    names = Names(routine, Modules.read(CONSTRUCTED, []))
    w = names.locate_component(["b", "w"])
    assert w is not None
    assert w.module == "shapes"

    path = tmp_path / "boxes.f90"
    path.write_text(CONSTRUCTED)
    analysis = SourceEffects([path])
    scope = analysis.routines["boxes::fill"].scope
    schema = analysis.derived_types.resolve(scope, "box")
    assert schema is not None
    assert schema.scope.module == "shapes"


@pytest.mark.parametrize(
    ("outside_patterns", "hidden"),
    [
        pytest.param((), False, id="no patterns"),
        pytest.param(("mpi_*",), False, id="names of the patterns"),
        pytest.param(("mpi_*", "mode"), True, id="pattern names it"),
    ],
)
def test_module_no_source_holds_brings_only_names_of_its_patterns(
    outside_patterns, hidden
):
    # `mpi` may hide the host's `mode` in `step` only where it may bring the
    # name.
    text = dedent("""\
        module config
          implicit none
          integer :: mode = 1
        contains
          subroutine step()
            use mpi
            mode = 2
          end subroutine
        end module
        """)
    step = _find_routine(text, "config::step")

    origins = Resolver.read([text], outside_patterns).find_origins(
        step.chain, "mode"
    )

    assert origins is not None
    assert origins.hidden == hidden


# A held module's variable and array, and a derived type with an array
# component, beside USE statements of modules that no source holds.
BESIDE_OUTSIDE = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    end module
    module stepping
      implicit none
    contains
      subroutine step(v)
        use outside
        use settings, only: mode
        integer, intent(out) :: v
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    module grid
      implicit none
      type field
        real :: a(3) = 0
      end type
      type(field) :: f
      real :: w(3) = 0
    end module
    module user
      implicit none
    contains
      subroutine total(v)
        use mpi
        use grid
        real, intent(out) :: v
        v = f%a(1) + w(1)
      end subroutine
    end module
    """)

PATTERNS = [
    pytest.param((), id="no patterns"),
    pytest.param(("MPI_*",), id="MPI patterns"),
]


def _read_names(text: str, qualified: str, outside_patterns) -> Names:
    """Make the names of the routine ``qualified`` of ``text``."""
    routine = _find_routine(text, qualified)
    return Names(routine, Modules(Resolver.read([text], outside_patterns)))


@pytest.mark.parametrize("outside_patterns", PATTERNS)
def test_name_that_held_module_brings_beside_outside_module_is_its_own(
    outside_patterns,
):
    names = _read_names(BESIDE_OUTSIDE, "stepping::step", outside_patterns)
    assert names.find_variable("mode") == Variable("settings", "mode")


@pytest.mark.parametrize("outside_patterns", PATTERNS)
def test_arrays_that_held_module_brings_beside_outside_module_are_arrays(
    outside_patterns,
):
    total = _find_routine(BESIDE_OUTSIDE, "user::total")
    names = Names(
        total, Modules(Resolver.read([BESIDE_OUTSIDE], outside_patterns))
    )
    assert names.find_variable("w") == Variable("grid", "w")
    assert names.is_array("w")
    assert Scopes(total, names).is_array(["f", "a"], total.node)


# Namelist objects that the scope of their group does not declare: one that a
# USE statement of the module brings, one that a USE statement of the routine
# brings, and one that nothing brings.
NAMELIST_OBJECTS = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    end module
    module config
      use settings, only: mode
      implicit none
      namelist /cfg/ mode
    contains
      subroutine bump()
        mode = 2
      end subroutine
    end module
    module reader
      implicit none
    contains
      subroutine read_mode(u)
        use settings, only: mode
        integer, intent(in) :: u
        namelist /own/ mode
        read(u, nml=own)
      end subroutine
    end module
    module implicit
      namelist /grp/ k
    contains
      subroutine set_k()
        k = 2
      end subroutine
      subroutine read_j(u)
        integer, intent(in) :: u
        namelist /local/ j
        read(u, nml=local)
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("qualified", "name", "variable"),
    [
        ("config::bump", "mode", Variable("settings", "mode")),
        ("reader::read_mode", "mode", Variable("settings", "mode")),
        # Where nothing brings it, it is an implicit variable of its scope.
        ("implicit::set_k", "k", Variable("implicit", "k")),
        ("implicit::read_j", "j", Variable("implicit::read_j", "j")),
    ],
)
@pytest.mark.parametrize("outside_patterns", PATTERNS)
def test_namelist_object_means_what_a_reference_means(
    qualified, name, variable, outside_patterns
):
    names = _read_names(NAMELIST_OBJECTS, qualified, outside_patterns)
    assert names.find_variable(name) == variable


# `inspect` hands `set`, of the module `settings` that its host uses, to a
# routine beside `use outside`.
HANDING_SET = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    contains
      subroutine set()
        mode = 2
      end subroutine
    end module
    module config
      use settings
      implicit none
    contains
      subroutine inspect()
        use outside
        call run_it(set)
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("outside_patterns", "meaning", "outside"),
    [
        pytest.param((), Declared("settings", "set"), False, id="none"),
        pytest.param(
            ("run_it", "ext"), Declared("settings", "set"), False, id="others"
        ),
        # Where `outside` may bring it, its meaning is undecided.
        pytest.param(("run_it", "set"), UNKNOWN, True, id="names set"),
    ],
)
def test_name_that_outside_module_cannot_bring_means_host_routine(
    outside_patterns, meaning, outside
):
    inspect = _find_routine(HANDING_SET, "config::inspect")
    resolver = Resolver.read([HANDING_SET], outside_patterns)

    origins = resolver.find_origins(inspect.chain, "set")

    assert resolver.find_meaning(inspect.chain, "set") == meaning
    assert origins is not None
    assert origins.declared == (Declared("settings", "set"),)
    assert bool(origins.outside) == outside


def test_name_that_only_outside_module_brings_is_its_own():
    text = dedent("""\
        module m
          use mpi
          implicit none
          integer, target :: t = 1
        contains
          subroutine s()
            integer :: ierr
            call mpi_barrier(mpi_comm_world, ierr)
          end subroutine
        end module
        """)
    s = _find_routine(text, "m::s")
    resolver = Resolver.read([text], ("MPI_*",))

    origins = resolver.find_origins(s.chain, "mpi_comm_world")

    assert resolver.find_meaning(s.chain, "mpi_comm_world") is UNKNOWN
    assert origins is not None
    assert not origins.declared
    assert origins.outside == {"mpi"}
