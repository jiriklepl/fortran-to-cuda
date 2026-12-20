"""Names shared by the resolver, kind selectors and calls."""

from textwrap import dedent

import pytest

from compiler.frontend.call_bindings import resolve_original_call
from compiler.frontend.resolver import UNKNOWN, Declared, Import, Resolver
from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import require_part
from compiler.ir import CompilationError
from compiler.tests.source_paths import LANGUAGE


def test_outside_call_keeps_original_name_through_rename(tmp_path):
    path = tmp_path / "host.f90"
    path.write_text(
        dedent("""\
            module host
            contains
              subroutine step()
                use external_mod, only: local => remote
                call local()
              end subroutine
            end module
            """)
    )
    analysis = SourceEffects([path])
    step = analysis.routines["host::step"]
    assert step.execution is not None
    call = require_part(step.execution, "Call_Stmt")
    with pytest.raises(CompilationError, match="external_mod::remote"):
        resolve_original_call(analysis, step.scope, call)

    origins = analysis.resolver.find_origins([step.scope.node], "local")
    assert origins is not None
    assert {
        (item.module, item.original_name) for item in origins.outside_names
    } == {("external_mod", "remote")}


@pytest.mark.parametrize(
    ("first", "second"), [("left", "right"), ("right", "left")]
)
def test_use_cycle_does_not_cache_partial_result(first, second):
    # Invalid source, but cutting the cycle must leave other imports visible
    # regardless of which module was asked about first.
    text = dedent("""\
        module sizes
          integer, parameter :: n = 3
        end module
        module left
          use right
          use sizes
        end module
        module right
          use left
        end module
        """)
    resolver = Resolver.read([text])
    for name in (first, second, first):
        assert resolver.find_brought(
            [Import(name, False, {}, "")], "n"
        ) == Declared("sizes", "n")


@pytest.mark.parametrize(
    ("other", "kind"),
    [
        ("use iso_fortran_env, only: wp => real64", 8),
        ("use iso_c_binding, only: wp => c_double", None),
        ("use other", None),
    ],
)
def test_kind_depends_on_identity_of_reexported_name(tmp_path, other, kind):
    path = tmp_path / "host.f90"
    path.write_text(
        dedent(f"""\
            module kinds
              use iso_fortran_env
            end module
            module other
              integer, parameter :: wp = 8
            end module
            module host
              integer, parameter :: wp = 4
            contains
              subroutine step()
                use kinds, only: wp => real64
                {other}
                real(wp) :: y
              end subroutine
            end module
            """)
    )
    analysis = SourceEffects([path])
    step = analysis.routines["host::step"]
    assert step.scope.bindings["y"].kind == kind


def test_explicit_imports_of_distinct_routines_stay_ambiguous():
    analysis = SourceEffects([LANGUAGE / "resolver/conflicting_calls.f90"])
    host = analysis.modules["host"].node
    run = analysis.routines["host::run"]
    assert run.execution is not None
    call = require_part(run.execution, "Call_Stmt")
    with pytest.raises(CompilationError, match="unresolved or ambiguous"):
        resolve_original_call(analysis, run.scope, call)

    origins = analysis.resolver.find_origins([host], "step")
    assert origins is not None
    assert origins.declared == (
        Declared("first", "step"),
        Declared("second", "step"),
    )
    assert analysis.resolver.find_in_scope(host, "step") is UNKNOWN


def test_reexports_share_declaration_and_keep_constructor_separate():
    text = dedent("""\
        module shapes
          type box
          end type
        end module
        module boxes
          use shapes
          interface box
          end interface
        end module
        module more
          use shapes
        end module
        """)
    resolver = Resolver.read([text])
    boxes = Import("boxes", False, {}, "")
    more = Import("more", False, {}, "")
    for type_name in (False, True, False):
        assert resolver.find_brought(
            [boxes], "box", type_name=type_name
        ) == Declared("shapes" if type_name else "boxes", "box")

    imports = [boxes, more]
    assert resolver.find_brought(imports, "box", type_name=True) == Declared(
        "shapes", "box"
    )
    assert resolver.find_brought(imports, "box") is UNKNOWN


def test_private_name_is_indeterminate_only_when_listed():
    text = dedent("""\
        module first
          integer, private :: n
        end module
        """)
    resolver = Resolver.read([text])
    listed = [Import("first", True, {"n": "n"}, "")]
    assert resolver.find_brought_origins(listed, "n") is None
    assert resolver.find_brought(listed, "n") is UNKNOWN
    whole = [Import("first", False, {}, "")]
    origins = resolver.find_brought_origins(whole, "n")
    assert origins is not None
    assert origins.is_empty()
    assert resolver.find_brought(whole, "n") is None


def test_reexported_ieee_observer_keeps_intrinsic_identity(tmp_path):
    path = tmp_path / "host.f90"
    path.write_text(
        dedent("""\
            module flags
              use ieee_exceptions, only: read_flags => ieee_get_status, ieee_status_type
            end module
            module host
              use flags, only: observe => read_flags, ieee_status_type
            contains
              subroutine step()
                type(ieee_status_type) :: flags
                call observe(flags)
              end subroutine
            end module
            """)
    )
    assert SourceEffects([path]).exception_observers == (
        "host::step calls $intrinsic::ieee_exceptions::ieee_get_status",
    )
