"""Names and argument values across the two ways of choosing a call."""

from itertools import product
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.inlining_support import check_inlining
from compiler.tests.pairwise_support import PairwiseCases


class Call(NamedTuple):
    actual: str
    clash: str
    construct: str
    selection: str


class Argument(NamedTuple):
    declaration: str
    actual: str
    dummy: str
    read: str


# Each actual argument gives add the value 5. Even the constant names a.
ARGUMENTS = {
    "array": Argument("integer :: a(2) = 5", "a", "x(:)", "x(1)"),
    "section": Argument(
        "integer :: a(2,2) = reshape([0,0,5,5], [2,2])",
        "a(:,2)",
        "x(:)",
        "x(1)",
    ),
    "variable": Argument("integer :: a = 5", "a", "x", "x"),
    "expression": Argument("integer :: a = 4", "a + 1", "x", "x"),
    "constant": Argument("integer, parameter :: a = 5", "a", "x", "x"),
}
REGRESSION = Call("array", "dummy", "none", "unasked")
CALLS = PairwiseCases(
    valid=(
        Call(*row)
        for row in product(
            ARGUMENTS,
            ("none", "dummy", "local", "module"),
            ("none", "caller", "callee"),
            ("named", "unasked"),
        )
    ),
    defaults=(
        Call("array", "none", "caller", "named"),
        REGRESSION,
        Call("array", "local", "callee", "named"),
        Call("array", "module", "caller", "unasked"),
        Call("section", "none", "none", "unasked"),
        Call("section", "dummy", "callee", "named"),
        Call("section", "local", "caller", "unasked"),
        Call("section", "module", "none", "named"),
        Call("variable", "none", "callee", "named"),
        Call("variable", "dummy", "caller", "unasked"),
        Call("variable", "local", "none", "named"),
        Call("variable", "module", "callee", "unasked"),
        Call("expression", "none", "caller", "unasked"),
        Call("expression", "dummy", "none", "named"),
        Call("expression", "local", "callee", "unasked"),
        Call("expression", "module", "caller", "named"),
        Call("constant", "none", "none", "named"),
        Call("constant", "dummy", "callee", "unasked"),
        Call("constant", "local", "caller", "named"),
        Call("constant", "module", "none", "unasked"),
    ),
    exhaustive_env="FORT_TEST_INLINING_EXHAUSTIVE",
)


def test_inlining_cases_cover_pairs():
    CALLS.assert_coverage(required=[REGRESSION])


MAIN = dedent("""\
    program main
      use m
      call step()
      print *, u
    end program
    """)


@pytest.mark.parametrize(
    "case", CALLS.select(), ids=lambda case: "-".join(case)
)
def test_inlining_preserves_names_and_values(tmp_path, case: Call):
    argument = ARGUMENTS[case.actual]
    output = "a" if case.clash == "dummy" else "y"
    factor = "a" if case.clash == "local" else "k"
    bias = "a" if case.clash == "module" else "bias"

    # As siblings, apply and add can see different variables named a.
    # A counted loop and an output section trigger inlining unasked.
    named = case.selection == "named"
    caller = case.construct == "caller"
    callee = case.construct == "callee"
    source = dedent(f"""\
        module m
          implicit none
          integer :: u(1,2), offset = 1, {bias} = 3
        contains
          subroutine step()
            u(1,:) = [10, 20]
            call apply()
          contains
            subroutine apply()
              integer :: j
              {"integer :: a = 99" if caller and case.clash != "module" else ""}
              {"block" if caller else ""}
                {argument.declaration}
                {"j = 2" if named else "do j = 1, 2"}
                  call add({argument.actual}, u(:,j))
                {"" if named else "end do"}
              {"end block" if caller else ""}
            end subroutine
            subroutine add(x, {output})
              integer, intent(in) :: {argument.dummy}
              integer, intent(inout) :: {output}(:)
              integer :: {factor}, value
              {factor} = 2
              {"associate (a => offset)" if callee else ""}
                value = {argument.read} + {"a" if callee else "offset"}
              {"end associate" if callee else ""}
              {output}(1) = {output}(1) + {factor} * value + {bias}
            end subroutine
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(
        tmp_path,
        source,
        MAIN,
        "10 35" if named else "25 35",
        callers=("m::step::apply",),
        inline=("m::step::add",) if named else (),
    )
    if callee:
        assert (
            record.get("reason")
            == "an ASSOCIATE construct in the callee names a"
        )
    elif case.clash == "module":
        assert record.get("reason") == (
            "a BLOCK construct around the call names a"
            if caller
            else "the caller names a itself"
        )
    elif (
        case.actual in ("variable", "constant")
        and case.clash == "local"
        and "reason" in record
    ):
        # Inlining can conservatively keep a plain scalar argument when
        # the callee assigns to another variable of the same name.
        assert "argument a" in record["reason"]
    else:
        assert record.get("inlined")
