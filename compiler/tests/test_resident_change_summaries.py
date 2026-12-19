"""
Each **Routine** of the sources gets a summary of what it may change,
following its calls.
"""

import os
import tomllib
from pathlib import Path
from textwrap import dedent

import pytest
from fparser.two.utils import walk

from compiler.frontend.syntax import kind_of, parse_fortran
from compiler.resident.associations import Scopes
from compiler.resident.change_summaries import (
    Reason,
    ReasonKind,
    summarize_changes,
)
from compiler.resident.names import Modules, Names, Variable
from compiler.resident.procedures import list_procedures

ROOT = Path(__file__).resolve().parents[2]

# A directory of ELMM's configured sources at the pin of
# benchmarks/elmm/master.toml, as a preparation writes them under
# ``resident/configured``.
# Reading them all takes minutes, so the test that does runs only where this
# names them.
ELMM_CONFIGURED = os.environ.get("ELMM_CONFIGURED")

SETTINGS = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    contains
      subroutine set()
        mode = 2
      end subroutine
    end module
    """)


def test_module_variable_change_is_summarized():
    summary = summarize_changes([SETTINGS])["settings::set"]

    assert summary.variables == {Variable("settings", "mode")}
    assert summary.is_known()


STEP = dedent("""\
    module config
      implicit none
    contains
      subroutine step(v)
        integer, intent(out) :: v
        integer :: k
        k = 0
        call inner()
        v = k
      contains
        subroutine inner()
          integer :: j
          j = 1
          k = j
        end subroutine
      end subroutine
    end module
    """)


def test_host_variable_change_from_internal_routine_is_summarized():
    summary = summarize_changes([STEP])["config::step::inner"]

    assert summary.variables == {Variable("config::step", "k")}


def test_own_locals_are_left_out():
    summaries = summarize_changes([STEP])

    assert Variable("config::step::inner", "j") not in (
        summaries["config::step::inner"].variables
    )
    assert summaries["config::step"].variables == set()


ARGUMENTS = dedent("""\
    module fields
      implicit none
      integer :: a, b, c, d, e
    contains
      subroutine update()
        call give(a, b, c, d)
        e = twice(e)
      end subroutine

      subroutine give(out, inout, in, by_value)
        integer, intent(out) :: out
        integer, intent(inout) :: inout
        integer, intent(in) :: in
        integer, value :: by_value
        out = in
        inout = inout + by_value
        by_value = 0
      end subroutine

      integer function twice(x)
        integer, intent(in) :: x
        twice = 2 * x
      end function
    end module
    """)


def test_actual_argument_changes_through_intent_out_or_inout_dummy():
    summaries = summarize_changes([ARGUMENTS])

    assert summaries["fields::give"].changed_dummies == {"out", "inout"}
    assert summaries["fields::update"].variables == {
        Variable("fields", "a"),
        Variable("fields", "b"),
        Variable("fields", "e"),
    }


POINTERS = dedent("""\
    module pointers
      implicit none
      integer, target :: t = 1
      integer :: x = 1
      integer, pointer :: p => null()
    contains
      subroutine store()
        p = 2
      end subroutine
    end module
    """)


def test_store_aliased_counts_against_targets_only():
    summary = summarize_changes([POINTERS])["pointers::store"]
    (store,) = (
        routine
        for routine in list_procedures(parse_fortran(POINTERS))
        if routine.qualified == "pointers::store"
    )
    names = Names(store, Modules.read(POINTERS, []))

    assert summary.stores_aliased
    for name, changed in (("t", True), ("x", False)):
        aliasing = names.read_aliasing([[name]])
        assert (
            summary.may_change(
                Variable("pointers", name), aliasing.target or aliasing.pointer
            )
            == changed
        )


def test_target_dummy_changed_aliased_changes_actual():
    source = dedent("""\
        module m
          implicit none
          integer :: x = 1
        contains
          subroutine s(d)
            integer, target :: d
            integer, pointer :: p
            p => d
            p = 3
          end subroutine
          subroutine caller()
            call s(x)
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::caller"]

    assert summary.variables == {Variable("m", "x")}


def test_actual_function_reference_with_pointer_result_stores_through_it():
    source = dedent("""\
        module m
          implicit none
          integer, target :: t = 1
        contains
          function get() result(p)
            integer, pointer :: p
            p => t
          end function
          subroutine set_out(v)
            integer, intent(out) :: v
            v = 5
          end subroutine
          subroutine caller()
            call set_out(get())
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::caller"]

    assert summary.stores_aliased


MUTUAL = dedent("""\
    module ping
      implicit none
      integer :: a = 0, b = 0
    contains
      recursive subroutine even(n)
        integer, intent(in) :: n
        a = n
        if (n > 0) call odd(n - 1)
      end subroutine

      recursive subroutine odd(n)
        integer, intent(in) :: n
        b = n
        if (n > 0) call even(n - 1)
      end subroutine
    end module
    """)


def test_routines_calling_each_other_share_their_changes():
    summaries = summarize_changes([MUTUAL])

    both = {Variable("ping", "a"), Variable("ping", "b")}
    assert summaries["ping::even"].variables == both
    assert summaries["ping::odd"].variables == both


def test_call_that_no_source_defines_gives_reason():
    source = dedent("""\
        module outside
          implicit none
          integer :: mode = 1
        contains
          subroutine step()
            call configure(mode)
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["outside::step"]

    assert summary.reasons == {
        Reason(
            "outside::step",
            ReasonKind.UNRESOLVED_CALL,
            "calls configure, which no source defines",
        )
    }
    assert summary.may_change(Variable("outside", "mode"), aliased=False)


def test_unrecognized_statement_gives_reason():
    source = dedent("""\
        subroutine jump(k)
          integer, intent(inout) :: k
          go to 10
          k = 1
        10 continue
        end subroutine
        """)

    summary = summarize_changes([source])["$external::jump"]

    assert summary.reasons == {
        Reason(
            "$external::jump",
            ReasonKind.UNRECOGNIZED_STATEMENT,
            "has a statement that the summary does not recognize: GO TO 10",
        )
    }


def test_statements_that_change_nothing_give_no_reason():
    source = dedent("""\
        module report
          implicit none
          integer :: mode = 1
        contains
          subroutine check(k)
            integer, intent(in) :: k
            if (k > mode) stop 1
            print *, k
            write (*, *) k
            !$omp parallel do
            do mode = 1, k
            end do
            !$omp end parallel do
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["report::check"]

    assert summary.is_known()
    assert summary.variables == {Variable("report", "mode")}


def test_renamed_module_variable_is_one_variable():
    source = dedent("""\
        module config
          use settings, only: m2 => mode
          implicit none
        contains
          subroutine step()
            m2 = 2
          end subroutine
        end module
        """)

    summary = summarize_changes([SETTINGS, source])["config::step"]

    assert summary.variables == {Variable("settings", "mode")}


def test_function_reference_adds_what_function_changes():
    source = dedent("""\
        module config
          use settings, only: mode
          implicit none
        contains
          subroutine step(v)
            integer, intent(out) :: v
            v = inner()
          contains
            integer function inner()
              mode = 2
              inner = 1
            end function
          end subroutine
        end module
        """)

    summaries = summarize_changes([SETTINGS, source])

    assert summaries["config::step::inner"].variables == {
        Variable("settings", "mode")
    }
    assert summaries["config::step"].variables == {Variable("settings", "mode")}
    assert summaries["config::step"].changed_dummies == {"v"}


def test_host_dummy_changed_by_internal_routine_is_changed_dummy():
    source = dedent("""\
        module config
          implicit none
        contains
          subroutine step(mode)
            integer, intent(inout) :: mode
            call inner()
          contains
            subroutine inner()
              mode = 2
            end subroutine
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries["config::step::inner"].variables == {
        Variable("config::step", "mode")
    }
    assert summaries["config::step"].variables == set()
    assert summaries["config::step"].changed_dummies == {"mode"}


def test_associate_name_changes_variable_of_its_selector():
    source = dedent("""\
        module config
          use settings, only: mode
          implicit none
        contains
          subroutine step()
            associate (m => mode)
              m = 2
            end associate
          end subroutine
        end module
        """)

    summary = summarize_changes([SETTINGS, source])["config::step"]

    assert summary.variables == {Variable("settings", "mode")}


def test_structure_constructor_calls_nothing():
    source = dedent("""\
        module shapes
          implicit none
          type point
            integer :: x, y
          end type
          type(point) :: origin
        contains
          subroutine reset()
            origin = point(0, 0)
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["shapes::reset"]

    assert summary.is_known()
    assert summary.variables == {Variable("shapes", "origin")}


def test_callees_are_listed():
    summaries = summarize_changes([MUTUAL])

    assert summaries.list_called_routines("ping::even") == {"ping::odd"}


def test_constructor_of_generic_interface_gives_reason():
    source = dedent("""\
        module m
          implicit none
          integer :: made = 0
          type point
            integer :: x
          end type
          interface point
            module procedure make_point
          end interface
        contains
          function make_point(x) result(p)
            integer, intent(in) :: x
            type(point) :: p
            made = made + 1
            p%x = x
          end function
          subroutine caller()
            type(point) :: q
            q = point(3)
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::caller"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRESOLVED_CALL
    }


def test_output_where_sources_define_input_or_output_gives_reason():
    source = dedent("""\
        module m
          implicit none
          integer :: count = 0
          type :: t
            integer :: a
          contains
            procedure :: wf
            generic :: write(formatted) => wf
          end type
        contains
          subroutine wf(dtv, unit, iotype, vlist, iostat, iomsg)
            class(t), intent(in) :: dtv
            integer, intent(in) :: unit
            character(*), intent(in) :: iotype
            integer, intent(in) :: vlist(:)
            integer, intent(out) :: iostat
            character(*), intent(inout) :: iomsg
            count = count + 1
            iostat = 0
          end subroutine
          subroutine caller()
            type(t) :: o
            o%a = 1
            print *, o
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::caller"]

    assert not summary.is_known()


def test_character_function_reference_is_call_and_range_is_substring():
    source = dedent("""\
        module m
          implicit none
          integer :: mode = 1
        contains
          subroutine caller()
            character(len=4) :: g, text, y
            text = 'abcd'
            y = g(1)
            y = text(1:2)
          end subroutine
        end module
        character(len=4) function g(n)
          use m, only: mode
          integer :: n
          mode = n
          g = 'abcd'
        end function
        """)

    summary = summarize_changes([source])["m::caller"]

    assert summary.is_known()
    assert summary.variables == {Variable("m", "mode")}


def test_routine_declared_external_resolves_to_its_body():
    source = dedent("""\
        module m
          implicit none
          integer :: mode = 1
        contains
          subroutine caller()
            external :: ext
            call ext()
          end subroutine
        end module
        subroutine ext()
          use m, only: mode
          mode = 2
        end subroutine
        """)

    summary = summarize_changes([source])["m::caller"]

    assert summary.is_known()
    assert summary.variables == {Variable("m", "mode")}


def test_line_that_only_openmp_compiles_gives_reason():
    source = dedent("""\
        module m
          implicit none
          integer :: mode = 1
        contains
          subroutine caller()
        !$  mode = 2
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::caller"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRECOGNIZED_STATEMENT
    }


def test_undeclared_name_of_internal_routine_gives_reason():
    source = dedent("""\
        subroutine host()
          k = 1
          call inner()
        contains
          subroutine inner()
            k = 2
          end subroutine
        end subroutine
        """)

    summary = summarize_changes([source])["$external::host::inner"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNSEEN_VARIABLE
    }


def test_saved_variable_of_block_counts_as_routine_own():
    source = dedent("""\
        module m
          implicit none
        contains
          subroutine s()
            block
              integer, save :: n = 0
              integer :: k
              k = 1
              n = n + k
            end block
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::s"]

    assert summary.variables == {Variable("m::s", "n")}


def test_defined_assignment_of_block_gives_reason():
    source = dedent("""\
        module ops
          implicit none
          integer :: hits = 0
          type :: w
            integer :: v = 0
          end type
          interface assignment(=)
            module procedure assign_w
          end interface
        contains
          subroutine assign_w(a, b)
            type(w), intent(out) :: a
            type(w), intent(in) :: b
            hits = hits + 1
            a%v = b%v
          end subroutine
        end module
        module user
          implicit none
        contains
          subroutine s()
            block
              use ops, only: w, assignment(=)
              type(w) :: x, y
              x = y
            end block
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["user::s"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRESOLVED_CALL
    }


def test_reassociation_through_pointer_stores_aliased():
    source = dedent("""\
        module m
          implicit none
          type :: holder
            integer, pointer :: p => null()
          end type
          type(holder), pointer :: through => null()
          type(holder) :: plain
          integer, target :: x = 1
        contains
          subroutine repoint()
            through%p => x
          end subroutine
          subroutine point()
            plain%p => x
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries["m::repoint"].stores_aliased
    assert not summaries["m::point"].stores_aliased


def test_change_of_target_stores_aliased():
    source = dedent("""\
        module m
          implicit none
          integer, target :: t = 1
        contains
          subroutine set()
            t = 2
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::set"]

    # A pointer to ``t`` sees the change under another name.
    assert summary.may_change(Variable("m", "p"), aliased=True)


def test_procedure_pointer_gives_reason():
    source = dedent("""\
        subroutine f()
        end subroutine
        subroutine g()
        end subroutine
        subroutine caller()
          external :: f, g
          pointer :: f
          f => g
          call f()
        end subroutine
        """)

    summary = summarize_changes([source])["$external::caller"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRESOLVED_CALL
    }


def test_implicit_locals_are_left_out():
    source = dedent("""\
        subroutine count()
          k = 0
          do i = 1, 3
            k = k + i
          end do
        end subroutine
        """)

    summary = summarize_changes([source])["$external::count"]

    assert summary.variables == set()


def test_target_changed_as_actual_argument_stores_aliased():
    source = dedent("""\
        module m
          implicit none
          integer, target :: t = 1
        contains
          subroutine change(x)
            integer, intent(out) :: x
            x = 2
          end subroutine
          subroutine caller()
            call change(t)
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::caller"]

    assert summary.may_change(Variable("m", "p"), aliased=True)


def test_line_that_only_openmp_compiles_in_module_gives_reason():
    source = dedent("""\
        module n
          implicit none
          integer :: k = 0
        end module
        module m
        !$ use n, only: k
        contains
          subroutine s()
            k = 1
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::s"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRECOGNIZED_STATEMENT
    }


def test_literal_substring_as_actual_argument_designates_nothing():
    source = dedent("""\
        module m
          implicit none
        contains
          subroutine show(text)
            character(*), intent(inout) :: text
            text = 'x'
          end subroutine
          subroutine caller()
            call show('abcdef'(2:3))
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["m::caller"]

    assert summary.is_known()
    assert summary.variables == set()


def test_two_routines_of_one_qualified_name_are_refused():
    source = dedent("""\
        subroutine f()
        end subroutine
        """)

    with pytest.raises(ValueError, match=r"\$external::f"):
        summarize_changes([source, source])


def test_statement_changes_follow_calls():
    summaries = summarize_changes([MUTUAL])
    (even,) = (
        routine
        for routine in list_procedures(parse_fortran(MUTUAL))
        if routine.qualified == "ping::even"
    )
    scopes = Scopes(even, Names(even, summaries.modules))
    (call,) = (node for node in walk(even.node) if kind_of(node) == "Call_Stmt")

    changes = summaries.list_statement_changes(call, scopes)

    assert changes.variables == {Variable("ping", "a"), Variable("ping", "b")}
    assert not changes.reasons


@pytest.mark.skipif(
    ELMM_CONFIGURED is None, reason="ELMM_CONFIGURED names no sources"
)
def test_elmm_assumed_routines_are_unknown_only_by_unresolved_calls():
    description = tomllib.loads(
        (ROOT / "benchmarks/elmm/master.toml").read_text()
    )
    summaries = summarize_changes(
        path.read_text()
        for path in sorted(Path(ELMM_CONFIGURED or "").glob("*.f90"))
    )

    assumed = [
        qualified
        for assumption in description["assume"]
        for name in assumption["procedures"]
        for qualified in summaries
        if qualified.endswith("::" + name.lower())
    ]

    # Each of them has one summary.
    # A summary keeps the reasons of each routine that it reaches.
    assert len(assumed) == sum(
        len(assumption["procedures"]) for assumption in description["assume"]
    )
    reasons = {
        reason
        for qualified in assumed
        for reason in summaries[qualified].reasons
    }
    assert all(
        reason.kind == ReasonKind.UNRESOLVED_CALL for reason in reasons
    ), reasons
