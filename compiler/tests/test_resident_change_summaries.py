"""
Each **Routine** of the sources gets a summary of what it may change,
following its calls.
"""

import os
import tomllib
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.resident.change_summaries import summarize_changes
from compiler.resident.names import Variable

ROOT = Path(__file__).resolve().parents[2]

# A directory of ELMM's configured sources at the pin of
# benchmarks/elmm/master.toml, as a preparation writes them under
# ``resident/configured``.
# Reading them all takes minutes, so the test that does runs only where this
# names them.
ELMM_CONFIGURED = os.environ.get("ELMM_CONFIGURED")

# What the reasons of a summary say of a call that resolves to no routine of
# the sources by its name (#156 resolves these).
UNRESOLVED_CALLS = (
    "calls the generic interface ",
    ", which no source defines",
    ", whose meaning the sources do not show",
    "calls through a binding of a type or a pointer: ",
    "runs a defined operation: ",
    "may run a defined assignment, a defined operator or a FINAL binding",
)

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

    assert summaries["fields::give"].dummies == {"out", "inout"}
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


def test_store_through_pointer_counts_against_targets_only():
    summary = summarize_changes([POINTERS])["pointers::store"]

    assert summary.stores_through_pointer
    assert summary.may_change(Variable("pointers", "t"), aliased=True)
    assert not summary.may_change(Variable("pointers", "x"), aliased=False)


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
        "outside::step calls configure, which no source defines"
    }
    assert summary.may_change(Variable("outside", "mode"), aliased=False)


def test_statement_outside_allowlist_gives_reason():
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
        "$external::jump has a statement that the summary does not"
        " recognize: GO TO 10"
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
    assert summaries["config::step"].dummies == {"v"}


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
    assert summaries["config::step"].dummies == {"mode"}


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

    assert summaries.list_callees("ping::even") == {"ping::odd"}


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
        key
        for assumption in description["assume"]
        for name in assumption["procedures"]
        for key in summaries
        if key.endswith("::" + name.lower())
    ]
    assert len(assumed) == 6

    reached: set[str] = set()
    calling = list(assumed)
    while calling:
        key = calling.pop()
        if key not in reached:
            reached.add(key)
            calling += summaries.list_callees(key)
    assert reached <= summaries.keys()

    reasons = {reason for key in assumed for reason in summaries[key].reasons}
    assert all(
        any(phrase in reason for phrase in UNRESOLVED_CALLS)
        for reason in reasons
    ), reasons
