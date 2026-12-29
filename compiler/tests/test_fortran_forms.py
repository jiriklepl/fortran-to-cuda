"""Fortran declarations shared by lowering and resident preparation."""

from itertools import product
from textwrap import dedent, indent
from typing import NamedTuple

import pytest
from fparser.two.utils import FortranSyntaxError

from compiler.frontend import lower_file
from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import parse_fortran, require_part
from compiler.ir import CompilationError
from compiler.resident.routines import (
    list_routines,
    map_units,
    read_declarations,
)
from compiler.scopes.regions import check_assumed_rank
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import build_host_routine_records
from compiler.scopes.resident_uses import collect_array_uses
from compiler.tests.frontend_support import write_module
from compiler.tests.pairwise_support import PairwiseCases
from compiler.tests.resident_application_support import (
    build_and_run,
    check_prepared_fortran,
    count_launches,
    prepare_sources,
    read_entry_source,
)
from compiler.tests.source_paths import RESIDENT


def prepare_fill(tmp_path, source):
    """Prepare only m::fill and return the report and host sources."""
    return prepare_sources(tmp_path, {"m.f90": source}, ("m::fill",))


@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize(
    ("statement", "b_is_contiguous"),
    [
        ("contiguous :: a", False),
        ("contiguous a", False),
        ("contiguous A, b", True),
    ],
)
def test_contiguous_applies_only_to_listed_names(
    tmp_path, statement, b_is_contiguous, before
):
    path = write_module(
        tmp_path,
        dedent(f"""\
        subroutine fill(a, b)
        {statement if before else ""}
        real, intent(inout) :: a(:), b(:)
        {"" if before else statement}
        integer :: i
        do i = 1, 10
          a(i) = b(i)
        end do
        end subroutine
        subroutine other(a)
        real :: a(:)
        end subroutine
        """),
    )
    routines = SourceEffects([path]).routines
    fill = routines["example::fill"]
    assert not fill.issues
    assert fill.scope.bindings["a"].contiguous
    assert fill.scope.bindings["b"].contiguous is b_is_contiguous
    assert not routines["example::other"].scope.bindings["a"].contiguous
    lower_file(path, "fill")


@pytest.mark.parametrize(
    "spec",
    ["()", "(type)", "(external, type)", "(type, external)", "(external)"],
)
def test_lowering_accepts_implicit_none_lists(tmp_path, spec):
    path = write_module(
        tmp_path,
        dedent(f"""\
        subroutine fill(a)
        implicit none {spec}
        real, intent(out) :: a(:)
        integer :: i
        do i = 1, 10
          a(i) = 1
        end do
        end subroutine
        """),
    )
    lower_file(path, "fill")


@pytest.mark.parametrize(
    ("selector", "array"),
    [("x", "x"), ("v => x", "v"), ("resident => x", "resident")],
)
def test_select_rank_keeps_dependent_nest_on_host(tmp_path, selector, array):
    source = dedent(f"""\
        module m
        implicit none (type, external)
        contains
        subroutine fill(a, n)
        real, intent(inout) :: a(:)
        contiguous :: a
        integer, intent(in) :: n
        integer :: i
        do i = 1, n
          a(i) = a(i) + 1
        end do
        end subroutine
        subroutine update(x, v)
        real, intent(inout) :: x(..), v(:)
        integer :: i
        select rank ({selector})
        rank (1)
          do i = 1, size({array})
            {array}(i) = {array}(i) + 1
          end do
        rank (*)
          continue
        rank default
          continue
        end select
        end subroutine
        subroutine unused(y, z)
        type(*) :: y(..), z
        end subroutine
        end module
        """)
    prepared, texts = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::fill", "m::update")
    )
    assert prepared["selection"]["entries"] == 1
    rejected = check_rank_rejection(prepared)
    assert rejected["routine"] == "m::update"
    assert rejected["reason"].endswith(array)
    assert f"select rank ({selector})" in texts["m.f90"].lower()
    assert "implicit none (type, external)" in texts["m.f90"].lower()
    entry = read_entry_source(prepared["entries"][0])
    assert "implicit none (external)" in entry.lower()

    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.parametrize(
    "declaration",
    [
        "real :: x(..)",
        "real, dimension(..) :: x",
        dedent("""\
            real :: x(..)
            intent(in) :: x"""),
        dedent("""\
            optional :: x
            real :: x(..)"""),
        dedent("""\
            real :: x(..)
            allocatable :: x"""),
        dedent("""\
            real :: x(..)
            pointer :: x"""),
        dedent("""\
            real :: x(..)
            asynchronous :: x"""),
        dedent("""\
            real :: x(..)
            volatile :: x"""),
        dedent("""\
            target x
            real :: x(..)"""),
        dedent("""\
            real :: x(..)
            target x"""),
        dedent("""\
            real :: x
            dimension x(..)"""),
        dedent("""\
            real :: x
            target x(..)"""),
    ],
)
def test_assumed_rank_inquiry_keeps_only_dependent_nest_on_host(
    tmp_path, declaration
):
    declaration = indent(declaration, " " * 8).lstrip()
    source = dedent(f"""\
        module m
        contains
        subroutine fill(x, a, b)
        {declaration}
        real, intent(out) :: a(:), b(:)
        integer :: i
        do i = 1, 10
          a(i) = size(x)
        end do
        do i = 1, 10
          b(i) = i
        end do
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    check_rank_rejection(prepared)


def test_named_select_rank_survives_submodule_round_trip():
    source = dedent("""\
        submodule (m) impl
        contains
        module procedure update
        choose: select rank (v => x)
        rank (1) choose
          v = 1
        rank default choose
          continue
        end select choose
        end procedure
        end submodule
        """)
    written = str(parse_fortran(source))
    assert "SELECT RANK (v => x)" in written
    assert "RANK (1) choose" in written
    parse_fortran(written)


@pytest.mark.parametrize(
    "statement",
    [
        "contiguous ::",
        "contiguous :: a,",
        "contiguous :: a(1)",
        "implicit none (type, type)",
        "implicit none (other)",
        "implicit none (external,)",
        "real :: x(..,:)",
        "type(**) :: x",
    ],
)
def test_malformed_statements_fail_parsing(statement):
    source = dedent(f"""\
        subroutine read_values(x)
        {statement}
        end subroutine
        """)
    with pytest.raises(FortranSyntaxError):
        parse_fortran(source)


def check_rank_rejection(prepared):
    """The only rejection names an assumed-rank dependency."""
    (rejected,) = prepared["selection"]["rejected"]
    assert "assumed-rank" in rejected["reason"]
    return rejected


def check_host_only_rank_nest(tmp_path, prepared):
    """The only Nest stays on the host and compiles."""
    assert prepared["selection"]["entries"] == 0
    check_rank_rejection(prepared)
    check_prepared_fortran(tmp_path, prepared)


def check_rank_source(tmp_path, source):
    """Prepare m::fill and compile its host-only Nest."""
    prepared, _ = prepare_fill(tmp_path, source)
    check_host_only_rank_nest(tmp_path, prepared)


@pytest.mark.parametrize("guard_name", ["resident", "c_loc", "fort_local", "k"])
def test_rank_guard_needs_no_runtime_access(tmp_path, guard_name):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..), a(:)
          integer :: i
          integer, parameter :: {guard_name} = 1
          select rank (v => x)
          rank ({guard_name})
            do i = 1, 10
              a(i) = v(i)
            end do
          end select
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


@pytest.mark.parametrize(
    ("control", "entries"),
    [("concurrent (j=1:2)", 0), ("concurrent (j=1:2, j>1)", 0), ("j=1,2", 1)],
)
def test_rank_access_stays_outside_concurrent_loop(tmp_path, control, entries):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, z)
          real :: x(..), z(:,:)
          integer :: i, j
          select rank (v => x)
          rank (1)
            do {control}
              do i = 1, 10
                z(i,j) = v(j)
              end do
              do i = 1, 10
                z(i,j) = 2
              end do
            end do
          end select
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    check_prepared_fortran(tmp_path, prepared)
    check_rank_rejection(prepared)
    assert prepared["selection"]["entries"] == entries


@pytest.mark.parametrize("bound", ["size(v)", "int(v(1))"])
def test_rank_access_precedes_block_declarations(tmp_path, bound):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, y)
          real :: x(..), y(:)
          integer :: i
          select rank(v => x)
          rank (1)
            go to 30
        30  block
              real :: t({bound})
              do i = 1, 10
                y(i) = v(i)
              end do
            end block
          end select
        end subroutine
        end module
        """)
    prepared, texts = prepare_fill(tmp_path, source)
    check_host_only_rank_nest(tmp_path, prepared)
    before, _ = texts["m.f90"].lower().split("real :: t(")
    assert before.index("30 continue") < before.index("call resident%publish()")


@pytest.mark.parametrize(("selector", "array"), [("x", "x"), ("v => x", "v")])
def test_labeled_do_records_rank_dependency(tmp_path, selector, array):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..), a(:)
          integer :: i
          select rank ({selector})
          rank (1)
            do 10 i = 1, 10
              a(i) = {array}(i)
        10  continue
          end select
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


@pytest.mark.parametrize("alias", ["rank", "select", "default", "do"])
def test_outer_associate_keeps_rank_keywords(tmp_path, alias):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..), a(:)
          integer :: i
          associate ({alias} => a)
            select rank (v => x)
            rank (1)
              do i = 1, 10
                {alias}(i) = v(i)
              end do
            rank default
              continue
            end select
          end associate
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


@pytest.mark.parametrize("alias", ["ra", "nk", "tmp", "name"])
def test_outer_associate_keeps_continued_rank_header(tmp_path, alias):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..), a(:)
          integer :: i
          associate ({alias} => a)
            select ra&
            &nk (tmp&
            &name => x)
            rank (1)
              do i = 1, 10
                {alias}(i) = tmpname(i)
              end do
            end select
          end associate
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


@pytest.mark.parametrize("alias", ["type", "is", "real", "result"])
def test_outer_associate_keeps_type_guard_inside_rank_branch(tmp_path, alias):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          class(*) :: x(..)
          real :: a(:)
          integer :: i
          associate ({alias} => a)
            select rank (v => x)
            rank (1)
              select type (w => v)
              type is (real)
                do i = 1, 10
                  {alias}(i) = w(i)
                end do
              end select
            end select
          end associate
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


@pytest.mark.parametrize(
    "expression",
    [
        "values(i)",
        dedent("""\
            val&
            &ues(i)"""),
        "values(i) + obj%w",
        dedent("""\
            values(i) + &
            obj%w"""),
    ],
)
def test_unrelated_continuation_keeps_fixed_rank_entry(tmp_path, expression):
    expression = indent(expression, " " * 14).lstrip()
    source = dedent(f"""\
        module m
        implicit none
        type p
          real :: w
        end type
        contains
        subroutine fill(a, values, obj)
          real, intent(inout) :: a(:)
          real, intent(in) :: values(:)
          type(p), intent(in) :: obj
          integer :: i
          do i = 1, 10
            associate (w => a)
              w(i) = {expression}
            end associate
          end do
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.parametrize("outer", [True, False])
@pytest.mark.parametrize("alias", ["w", "resident"])
def test_fixed_rank_association_keeps_entry_around_rank_guard(
    tmp_path, outer, alias
):
    opening = f"associate ({alias} => a)"
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..)
          real, intent(out) :: a(:)
          integer :: i
          {opening if outer else ""}
          select rank (v => x)
          rank (1)
            {"continue" if outer else opening}
          {"end select" if outer else ""}
            do i = 1, 10
              {alias}(i) = i
            end do
          end associate
          {"" if outer else "end select"}
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.parametrize("outer", [True, False])
def test_continued_rank_alias_never_binds_outer_array(tmp_path, outer):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a, tmpname, aname)
          real :: x(..), a(:), tmpname(:), aname(:)
          integer :: i
          {"associate (tmp => a)" if outer else ""}
          select rank ({"tmpname" if outer else "v"} => x)
          rank (1)
            {"" if outer else "associate (tmpname => v)"}
            do i = 1, 10
              {"tmp" if outer else "a"}(i) = tmp&
              &name(i)
            end do
            {"" if outer else "end associate"}
          end select
          {"end associate" if outer else ""}
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


@pytest.mark.parametrize("opening", [True, False])
def test_branch_to_associate_inside_rank_guard(tmp_path, opening):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..), a(:)
          integer :: i
          select rank (x)
          rank (1)
            {"go to 10" if opening else ""}
        {"10" if opening else ""}  associate (b => x)
              do i = 1, 10
                b(i) = b(i) + a(i)
              end do
              {"" if opening else "go to 20"}
        {"" if opening else "20"}  end associate
          end select
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


def test_unused_associate_labels_keep_fixed_rank_entry(tmp_path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine fill(a)
          real :: a(:)
          integer :: i
        10 associate (v => a)
          do i = 1, 10
            v(i) = v(i) + 1
          end do
        20 end associate
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.parametrize("alias", ["v", "resident"])
def test_rank_dependent_branch_keeps_entire_nest_on_host(tmp_path, alias):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a, flag)
          real :: x(..), a(:)
          logical, intent(in) :: flag
          integer :: i
          select rank ({alias} => x)
          rank (1)
            do i = 1, 10
              if (flag) then
                a(i) = {alias}(i)
              else
                a(i) = 1
              end if
            end do
          end select
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


class RankLoop(NamedTuple):
    """Opening and closing statements of a loop that calls a Helper."""

    opening: str
    closing: str


@pytest.fixture(
    name="rank_loop",
    params=[
        RankLoop("do i = 1, 10", "end do"),
        RankLoop("do 55 i = 1, 10", "55 continue"),
    ],
)
def get_rank_loop(request):
    """Exercise both block and labeled DO statements."""
    return request.param


@pytest.mark.parametrize("function", ["resident", "amount"])
def test_branch_calling_helper_that_reads_assumed_rank(
    tmp_path, rank_loop, function
):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a, flag)
          real :: x(..), a(:)
          logical, intent(in) :: flag
          integer :: i
          {rank_loop.opening}
            if (flag) then
              a(i) = {function}()
            else
              a(i) = 1
            end if
          {rank_loop.closing}
        contains
          integer function {function}()
            {function} = size(x)
          end function
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


@pytest.mark.parametrize("function", ["length_of", "wrapper"])
@pytest.mark.parametrize("prefix", ["", "pure "])
def test_assumed_rank_helper_keeps_calling_nest_on_host(
    tmp_path, rank_loop, function, prefix
):
    source = dedent(f"""\
        module m
        implicit none
        contains
        pure integer function length_of(x)
          real, intent(in) :: x(..)
          length_of = size(x)
        end function
        {prefix}integer function wrapper(x)
          real, intent(in) :: x(:)
          wrapper = length_of(x)
        end function
        {prefix}subroutine fill(a, b)
          real, intent(in) :: a(:)
          real, intent(out) :: b(:)
          integer :: i
          {rank_loop.opening}
            b(i) = {function}(a)
          {rank_loop.closing}
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


@pytest.mark.parametrize("target", ["v(i)", "a(i)"])
def test_pure_rank_access_avoids_runtime_calls(tmp_path, target):
    source = dedent(f"""\
        module m
        implicit none
        contains
        pure subroutine fill(x, a)
          real, intent(inout) :: x(..), a(:)
          integer :: i
          select rank (v => x)
          rank (1)
            do i = 1, size(v)
              {target} = v(i) + 1
            end do
          end select
        end subroutine
        end module
        """)
    prepared, texts = prepare_fill(tmp_path, source)
    assert "use fort_resident_application" not in texts["m.f90"].lower()
    check_host_only_rank_nest(tmp_path, prepared)


class RankArgument(NamedTuple):
    """Caller variable, actual argument and required Host access."""

    variable: str
    argument: str
    access: str


@pytest.mark.parametrize(
    "case",
    [
        RankArgument("resident", "resident", access="publish"),
        RankArgument("fort_host", "fort_host", access="publish"),
        RankArgument("a", "a", access="host_takes"),
        RankArgument("a", "resident=a", access="host_takes"),
    ],
)
def test_assumed_rank_call_keeps_actual_visible(tmp_path, case):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill({case.variable})
          real :: {case.variable}(:)
          call update({case.argument})
        end subroutine
        subroutine update(resident)
          real :: resident(..)
          integer :: i
          select rank (v => resident)
          rank (1)
            do i = 1, size(v)
              v(i) = v(i) + 1
            end do
          end select
        end subroutine
        end module
        """)
    prepared, texts = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::fill", "m::update")
    )
    before, _ = texts["m.f90"].lower().split("call update(")
    assert f"call resident%{case.access}(" in before
    check_host_only_rank_nest(tmp_path, prepared)


@pytest.mark.parametrize("target", ["update", "wrapper"])
def test_rank_call_through_pure_wrapper_keeps_actual_visible(tmp_path, target):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(resident)
          real, intent(inout) :: resident(:)
          call {target}(resident)
        end subroutine
        pure subroutine wrapper(a)
          real, intent(inout) :: a(:)
          call update(a)
        end subroutine
        pure subroutine update(x)
          real, intent(inout) :: x(..)
          select rank (v => x)
          rank (1)
            v = v * 2
          end select
        end subroutine
        end module
        """)
    prepared, texts = prepare_fill(tmp_path, source)
    before, _ = texts["m.f90"].lower().split(f"call {target}(resident)")
    assert "call resident%publish()" in before
    check_prepared_fortran(tmp_path, prepared)


def test_rank_inquiry_keeps_associate_visible_in_host_loop(tmp_path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..), a(:)
          integer :: i
          select rank (resident => x)
          rank (1)
            do i = 1, size(resident)
              a(i) = i
            end do
          end select
        end subroutine
        end module
        """)
    check_rank_source(tmp_path, source)


def test_if_construct_named_like_assumed_rank_dummy_keeps_entry(tmp_path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..), a(:)
          integer :: i
          select rank (v => x)
          rank (1)
            do i = 1, 10
              x: if (i > 0) then
                a(i) = 1
              end if x
            end do
          end select
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 1


def test_component_named_like_assumed_rank_dummy_still_gets_entry(tmp_path):
    source = dedent("""\
        module m
        type :: cell
          real :: x
        end type
        contains
        subroutine fill(x, cells)
        real :: x(..)
        type(cell), intent(inout) :: cells(:)
        integer :: i
        do i = 1, 10
          cells(i)%x = cells(i)%x + 1
        end do
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 1


def test_separate_attributes_after_statement_function():
    tree = parse_fortran(
        dedent("""\
        subroutine fill(a, b)
        real :: a(:), b
        real twice, z
        twice(z) = 2*z
        contiguous :: a
        dimension b(..)
        end subroutine
        """)
    )
    (routine,) = list_routines(tree, map_units([tree]))
    declared = read_declarations(routine.node)
    assert declared["a"].attributes == "contiguous"
    assert declared["a"].rank == 1
    assert declared["b"].attributes == ""
    assert declared["b"].rank is None


def test_separate_module_body_inherits_contiguity_per_dummy():
    tree = parse_fortran(
        dedent("""\
        module m
        interface
          module subroutine fill(a, b)
            real :: a(:), b(:)
            contiguous :: a
          end subroutine
        end interface
        end module
        submodule (m) impl
        contains
          module procedure fill
          end procedure
        end submodule
        """)
    )
    (routine,) = list_routines(tree, map_units([tree]))
    declared = read_declarations(routine.node)
    assert declared["a"].attributes == "contiguous"
    assert declared["b"].attributes == ""


@pytest.mark.parametrize(
    ("opening", "guard"),
    [
        ("selectrank (x)", "rank (1)"),
        ("select rank (=> x)", "rank (1)"),
        ("select rank (x)", "rank ()"),
        ("select rank (x)", "rank ( )"),
        ("select rank (x)", "rank (1, 2)"),
        ("select rank (x)", "continue"),
    ],
)
def test_malformed_select_rank_fails_parsing(opening, guard):
    source = dedent(f"""\
        subroutine read_values(x)
        real :: x(..)
        {opening}
        {guard}
        end select
        end subroutine
        """)
    with pytest.raises(FortranSyntaxError):
        parse_fortran(source)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("default", "default"),
        ("(*)", "(*)"),
        ("(1)", "(1)"),
        ("(k)", "(K)"),
        ("(k + 1)", "(K + 1)"),
        ("(1)", "(01)"),
        ("(1)", "(+1)"),
        ("(0)", "(-00_4)"),
    ],
)
def test_duplicate_rank_guards_fail_parsing(first, second):
    source = dedent(f"""\
        subroutine read_values(x)
        real :: x(..)
        integer, parameter :: k = 1
        select rank (x)
        rank {first}
        rank {second}
        end select
        end subroutine
        """)
    with pytest.raises(FortranSyntaxError):
        parse_fortran(source)


def test_rank_guards_preserve_case_of_character_literals():
    source = dedent("""\
        subroutine read_values(x)
        real :: x(..)
        select rank (x)
        rank (index('A', 'a'))
        rank (index('A', 'A'))
        end select
        end subroutine
        """)
    parse_fortran(source)


def test_contiguous_statement_allows_inlining(tmp_path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine fill(a)
          real, intent(inout) :: a(:)
          contiguous :: a
          integer :: i
          do i = 1, 10
            a(i) = a(i) + 1
          end do
        end subroutine
        subroutine step(values)
          real, contiguous, intent(inout) :: values(:)
          call fill(values)
        end subroutine
        end module
        """)
    prepared, _ = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::step",), inline=("m::fill",)
    )
    assert prepared["selection"]["entries"] == 1


@pytest.mark.parametrize(
    ("attribute", "statement"),
    [(", contiguous", ""), ("", "contiguous :: x")],
)
@pytest.mark.parametrize(
    ("shape", "error"),
    [
        ("", "CONTIGUOUS requires an array"),
        (
            "dimension x(:)",
            "unsupported specification statement Dimension_Stmt",
        ),
        ("target x(:)", "unsupported specification statement Target_Stmt"),
        ("pointer x(:)", "unsupported specification statement Pointer_Stmt"),
    ],
)
def test_lowering_checks_contiguous_shape(
    tmp_path, attribute, statement, shape, error
):
    routine = dedent(f"""\
        subroutine fill(x)
        real{attribute} :: x
        {shape}
        {statement}
        end subroutine
        """)
    with pytest.raises(CompilationError, match=error):
        lower_file(write_module(tmp_path, routine), "fill")


class RankAssociation(NamedTuple):
    """The selector, its rank and the name given to it."""

    form: str
    rank: int
    alias: str


RANK_ASSOCIATIONS = PairwiseCases(
    valid=(
        RankAssociation(*values)
        for values in product(
            ("direct", "section", "expression", "plus"), (1, 2), ("w", "abs")
        )
    ),
    defaults=(
        RankAssociation("direct", 1, "abs"),
        RankAssociation("direct", 2, "w"),
        RankAssociation("section", 1, "w"),
        RankAssociation("section", 2, "abs"),
        RankAssociation("expression", 1, "abs"),
        RankAssociation("expression", 2, "w"),
        RankAssociation("plus", 1, "w"),
        RankAssociation("plus", 2, "abs"),
    ),
    exhaustive_env="FORT_TEST_RANK_ASSOCIATIONS_EXHAUSTIVE",
)


def test_rank_associations_cover_pairs():
    RANK_ASSOCIATIONS.assert_coverage(
        required=[RankAssociation("direct", 1, "abs")]
    )


@pytest.mark.parametrize("case", RANK_ASSOCIATIONS.select())
def test_direct_and_nested_rank_associates_keep_nest_on_host(tmp_path, case):
    form, rank, alias = case
    indices = "i" if rank == 1 else "i, 1"
    selector = {
        "direct": None,
        "section": "v(:)" if rank == 1 else "v(:, :)",
        "expression": "(v)",
        "plus": "+v",
    }[form]
    rank_name = "v" if selector else alias
    opening = f"associate ({alias} => {selector})" if selector else ""
    closing = "end associate" if selector else ""
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a)
          real :: x(..)
          real, intent(out) :: a(:)
          integer :: i
          select rank ({rank_name} => x)
          rank ({rank})
            {opening}
              do i = 1, 10
                a(i) = {alias}({indices})
              end do
            {closing}
          end select
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 0
    check_rank_rejection(prepared)


def test_separate_attribute_on_mixed_ranks_keeps_fixed_rank_check(tmp_path):
    path = write_module(
        tmp_path,
        dedent("""\
        subroutine fill(x, y)
          real :: x(..), y(:)
          intent(in) :: x, y
        end subroutine
        """),
    )
    fill = SourceEffects([path]).routines["example::fill"]
    assert "specification effect unavailable: Intent_Stmt" in fill.issues


class TypeGuardCase(NamedTuple):
    """What SELECT TYPE names and whether the loop uses the rank associate."""

    dtype: str
    association: str
    array: str
    depends: bool


@pytest.mark.parametrize(
    "case",
    [
        TypeGuardCase("real", "w => obj", "v", depends=True),
        TypeGuardCase("class(*)", "w => v", "w", depends=True),
        TypeGuardCase("class(*)", "abs => v", "abs", depends=True),
        TypeGuardCase("real", "v => obj", "v", depends=False),
    ],
)
def test_select_type_keeps_rank_rejection(tmp_path, case):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(x, a, obj)
          {case.dtype} :: x(..)
          real, intent(out) :: a(:)
          class(*) :: obj(:)
          integer :: i
          select rank (v => x)
          rank (1)
            select type ({case.association})
            type is(real)
              do i = 1, size({case.array})
                a(i) = {case.array}(i)
              end do
            end select
          end select
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 0
    if case.depends:
        check_rank_rejection(prepared)
    else:
        assert prepared["selection"]["rejected"] == []


class RankCall(NamedTuple):
    """The sources, selected Routines and expected device launches."""

    module: str
    program: str
    routines: tuple[str, ...]
    launches: int


ASSUMED_RANK = RESIDENT / "assumed_rank"
BETWEEN_ENTRIES = RankCall(
    "m.f90", "main.f90", ("m::fill", "m::update"), launches=2
)
LOOP_CALL = RankCall(
    "loop.f90", "loop_caller.f90", ("m::fill", "m::triple"), launches=1
)
FORWARD = RankCall(
    "forward.f90",
    "caller.f90",
    ("forwarding::update", "forwarding::triple"),
    launches=1,
)


@pytest.mark.parametrize(
    ("selection", "prefix"),
    [
        (("m::fill",), ""),
        (BETWEEN_ENTRIES.routines, ""),
        (BETWEEN_ENTRIES.routines, "pure "),
    ],
)
def test_caller_takes_array_before_assumed_rank_call(
    tmp_path, selection, prefix
):
    path = ASSUMED_RANK / BETWEEN_ENTRIES.module
    source = path
    if prefix:
        text = path.read_text()
        header = "subroutine update(values)"
        assert text.count(header) == 1
        source = text.replace(header, prefix + header)

    prepared, texts = prepare_sources(tmp_path, {path.name: source}, selection)
    assert prepared["selection"]["entries"] == 2
    before, _ = texts[BETWEEN_ENTRIES.module].lower().split("call update(")

    # Exclude the first Entry's own fallback on the host.
    _, access = before.rsplit("end do", 1)
    assert "call resident%host_takes(" in access
    assert "resident%held(x)" in access


class InnerAssociation(NamedTuple):
    """Construct introducing a local alias named x."""

    opening: str
    guard: str
    closing: str


@pytest.mark.parametrize(
    "case",
    [
        InnerAssociation("associate (x => a(i))", "", "end associate"),
        InnerAssociation(
            "select type (x => c(i))", "type is(real)", "end select"
        ),
    ],
)
def test_inner_alias_hides_assumed_rank_dummy(tmp_path, case):
    path = write_module(
        tmp_path,
        dedent(f"""\
        subroutine fill(x, a, b, c)
          real :: x(..), a(:), b(:)
          class(*) :: c(:)
          integer :: i
          do i = 1, 10
            {case.opening}
            {case.guard}
              b(i) = x
            {case.closing}
          end do
        end subroutine
        """),
    )
    analysis = SourceEffects([path])
    routine = analysis.routines["example::fill"]
    assert routine.execution is not None
    check_assumed_rank(analysis, routine, (routine.execution,))


@pytest.mark.parametrize(
    "values", ["length_of(resident), j=1, 2", "1, j=1, length_of(resident)"]
)
def test_assumed_rank_call_in_implied_do_keeps_actual_visible(tmp_path, values):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine fill(resident, n)
          real :: resident(:)
          integer :: j, n
          n = sum([({values})])
        end subroutine
        pure integer function length_of(x)
          real, intent(in) :: x(..)
          length_of = size(x)
        end function
        end module
        """)
    prepared, texts = prepare_fill(tmp_path, source)
    before, _ = texts["m.f90"].lower().split("n = sum(")
    assert "call resident%publish()" in before
    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.parametrize(
    ("statement", "depends"),
    [
        ("a(1) = sum([(v, v=1,10)])", False),
        ("a(1) = sum([(j, j=1,v)])", True),
        ("forall(v=1:10) a(v) = v", False),
        ("forall(j=1:v) a(j) = j", True),
        (
            dedent("""\
            do concurrent(v=1:10, v>2)
              a(v) = v
            end do"""),
            False,
        ),
        (
            dedent("""\
            do concurrent(j=1:v)
              a(j) = j
            end do"""),
            True,
        ),
    ],
)
def test_local_index_hides_rank_associate_only_in_body(
    tmp_path, statement, depends
):
    statement = indent(statement, " " * 14).lstrip()
    path = write_module(
        tmp_path,
        dedent(f"""\
        subroutine fill(x, a)
          integer :: x(..), a(10), i, j
          select rank (v => x)
          rank (0)
            do i = 1, 10
              {statement}
            end do
          end select
        end subroutine
        """),
    )
    analysis = SourceEffects([path])
    routine = analysis.routines["example::fill"]
    assert routine.execution is not None

    # Exclude the opening statements, where the selector reads x.
    select = require_part(routine.execution, "Select_Rank_Construct")
    nodes = (require_part(select, "Block_Nonlabel_Do_Construct"),)
    uses = collect_array_uses(ExportFacts(analysis), routine, nodes)
    assert uses.needs_rank_publication is depends
    if depends:
        with pytest.raises(CompilationError, match="assumed-rank"):
            check_assumed_rank(analysis, routine, nodes)
    else:
        check_assumed_rank(analysis, routine, nodes)


def test_rank_associate_in_implied_do_bound_needs_publication(tmp_path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine fill(x, n)
          real :: x(..)
          integer :: j, n
          select rank (v => x)
          rank (1)
            n = sum([(1, j=1, int(v(1)))])
          end select
        end subroutine
        end module
        """)
    _, texts = prepare_fill(tmp_path, source)
    before, _ = texts["m.f90"].lower().split("n = sum(")
    assert "call resident%publish()" in before


@pytest.mark.parametrize(
    "replacement",
    [
        dedent("""\
            if (v(1) > 4) v(1) = v(1) + 1
            do i = 1, size(v)"""),
        "do i = 1, int(maxval(v)) - 4",
    ],
)
def test_rank_associate_published_before_control_expression(
    tmp_path, replacement
):
    source = (ASSUMED_RANK / FORWARD.module).read_text()
    loop = "do i = 1, size(v)"
    _, texts = prepare_sources(
        tmp_path,
        {FORWARD.module: source.replace(loop, replacement)},
        FORWARD.routines,
    )
    _, after = texts[FORWARD.module].lower().split("call triple(v)")
    before, published = after.split("call resident%publish()", 1)
    assert replacement.splitlines()[0] in published
    assert "v(1)" not in before
    assert "maxval(v)" not in before


class HostCapture(NamedTuple):
    """Dummy of the internal Routine and argument passed to update."""

    dummy: str
    argument: str
    captures: bool


@pytest.mark.parametrize(
    "case",
    [
        HostCapture("a", "a", captures=False),
        HostCapture("resident", "resident", captures=False),
        HostCapture("a", "x", captures=True),
    ],
)
def test_only_reference_to_host_dummy_counts_as_capture(tmp_path, case):
    path = write_module(
        tmp_path,
        dedent(f"""\
        subroutine outer(x, values)
          real :: x(..), values(:)
          call inner(values)
        contains
          subroutine inner({case.dummy})
            real :: {case.dummy}(:)
            call update({case.argument})
          end subroutine
        end subroutine
        subroutine update(y)
          real :: y(..)
        end subroutine
        """),
    )
    scan, _ = build_host_routine_records(
        ExportFacts(SourceEffects([path])), ["example::outer"]
    )
    record = scan("example::outer::inner")
    assert record is not None
    assert record.get("captures_assumed_rank", False) is case.captures


def test_rank_loop_that_launches_entry_and_reads_result_leaves_epoch(tmp_path):
    prepared, texts = prepare_sources(
        tmp_path, (ASSUMED_RANK / LOOP_CALL.module,), LOOP_CALL.routines
    )
    assert prepared["selection"]["entries"] == 1
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["leave"]
    before, _ = texts[LOOP_CALL.module].lower().split("do i = 1, size(v)")
    assert "call resident%end_epoch()" in before


def test_rank_associate_recovers_values_written_by_entry(tmp_path):
    prepared, texts = prepare_sources(
        tmp_path,
        (ASSUMED_RANK / FORWARD.module,),
        FORWARD.routines,
    )
    assert prepared["selection"]["entries"] == 1
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["publish"]
    _, after = texts[FORWARD.module].lower().split("go to 20")
    before, loop = after.split("do i = 1, size(v)")
    assert before.index("20 ") < before.index("call resident%publish()")
    assert "v(i) = v(i) + 1" in loop
    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.cuda
@pytest.mark.parametrize("case", [BETWEEN_ENTRIES, FORWARD, LOOP_CALL])
def test_assumed_rank_calls_see_device_values(tmp_path, resident_builder, case):
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        ASSUMED_RANK / case.module,
        ASSUMED_RANK / case.program,
        *case.routines,
    )
    assert device.output == native.output
    assert count_launches(device.trace) == case.launches
