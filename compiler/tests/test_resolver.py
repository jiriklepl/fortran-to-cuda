"""
What a name means in a routine: the passes on the source text (``Names``), the
reader of **Named constants** and the frontend (``SourceEffects``) give one
answer, the resolver's.
"""

from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import parse_fortran
from compiler.resident.named_constants import collect_integer_constants
from compiler.resident.names import Modules, Names
from compiler.resident.procedures import list_procedures
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import require_fortran

# Modules that give `x` a value of their own: `used` shows it, `kept` keeps it
# private, and `listed` shows it alone.
MODULES = """module used
implicit none
integer, parameter :: x = 2, y = 3
end module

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
"""

# The module whose routine `s` asks what `x` means.
HOST = """module host
implicit none
integer, parameter :: x = 1
contains
subroutine s(v)
{statements}
integer, intent(out) :: v
v = x
end subroutine
end module
"""


class Meaning(NamedTuple):
    """What `x` means in `s`, as each of the three users answers."""

    # The module of the constant that `Names.locate` finds, "host" for the
    # host's; None where it finds no declaration.
    located: str | None

    # The value that the reader of named constants gives `x`.
    value: int | None

    # The resource of the binding that the frontend finds.
    resource: str | None


def _ask(tmp_path: Path, host: str, sources: str = MODULES) -> Meaning:
    """Ask the three users what `x` means in `host::s` of ``host``."""
    routine = next(
        item
        for item in list_procedures(parse_fortran(host))
        if item.qualified == "host::s"
    )
    located = Names(routine, Modules(host, [sources])).locate("x")
    value = collect_integer_constants([sources, host]).find_values(routine)

    paths = [tmp_path / "modules.f90", tmp_path / "host.f90"]
    paths[0].write_text(sources)
    paths[1].write_text(host)
    analysis = SourceEffects(paths)
    binding = analysis.variables.resolve(
        analysis.routines["host::s"].scope, "x"
    )
    return Meaning(
        None if located is None else located.module or "host",
        value.get("x"),
        None if binding is None else binding.root,
    )


HOSTS = Meaning("host", 1, "host::x")
USED = Meaning("used", 2, "used::x")
NOTHING_KNOWN = Meaning(None, None, None)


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
        # Another name of the same constant.
        ("use used, only: x\nuse used, only: z => x", USED),
        # PRIVATE and PUBLIC.
        ("use kept", HOSTS),
        ("use listed", Meaning("listed", 5, "listed::x")),
        # An intrinsic module brings its own names alone.
        ("use iso_fortran_env", HOSTS),
        ("use, intrinsic :: iso_c_binding", HOSTS),
        # A module that no source holds may bring any name, but only those
        # that its ONLY list names.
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
        "namelist /settings/ x",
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
        "v = x()\ncontains\ninteger function x()\nx = 7\nend function\n"
        "end subroutine",
    )
    assert _ask(tmp_path, host) == NOTHING_KNOWN


def test_preparation_refuses_module_that_two_sources_hold(tmp_path):
    fortran = require_fortran()
    first, second = tmp_path / "first.f90", tmp_path / "second.f90"
    first.write_text(MODULES)
    second.write_text(MODULES.split("\n\n")[0] + "\n")
    project = ResidentProject((first, second), Selection(("used::*",)))
    with pytest.raises(
        ValueError, match=r"module used is held by .*first\.f90.*second\.f90"
    ):
        prepare(project, tmp_path / "prepared", fortran=fortran)
