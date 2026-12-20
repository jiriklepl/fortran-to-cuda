"""Actual arguments in written order, including those with no known dummy."""

from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.Fortran2003 import Call_Stmt, Expr
from fparser.two.utils import walk

from compiler.frontend.arguments import (
    Misplaced,
    MisplacedArgument,
    map_actual_arguments,
    match_actuals_to_dummies,
    pair_actuals,
)
from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import list_actual_arguments, parse_alone
from compiler.ir import CompilationError
from compiler.scopes.helper_closure import resolve_helper_actuals


class Pair(NamedTuple):
    value: str
    dummy: str | None


class Call(NamedTuple):
    source: str
    pairs: list[Pair]
    error: Misplaced | None = None
    dummies: tuple[str, ...] = ("a", "b", "c")
    first: int = 0


@pytest.mark.parametrize(
    "call",
    [
        Call("call s(x, c=z)", [Pair("x", "a"), Pair("z", "c")]),
        # fparser reads this reference with Component_Spec arguments.
        Call("s(C=z, a=x)", [Pair("z", "c"), Pair("x", "a")]),
        Call(
            "call s(x, a=y)",
            [Pair("x", "a"), Pair("y", None)],
            Misplaced.DUPLICATE,
        ),
        Call(
            "call s(x, d=z)",
            [Pair("x", "a"), Pair("z", None)],
            Misplaced.UNKNOWN_KEYWORD,
        ),
        Call(
            "call s(d=x, b=y)",
            [Pair("x", None), Pair("y", "b")],
            Misplaced.UNKNOWN_KEYWORD,
        ),
        Call(
            "call s(a=x, y)",
            [Pair("x", "a"), Pair("y", None)],
            Misplaced.POSITIONAL_AFTER_KEYWORD,
        ),
        Call(
            "sum(array=a, b)",
            [Pair("a", "array"), Pair("b", None)],
            Misplaced.POSITIONAL_AFTER_KEYWORD,
            ("array", "dim", "mask"),
        ),
        Call(
            "call s(x,y,z,w)",
            [Pair("x", "a"), Pair("y", "b"), Pair("z", "c"), Pair("w", None)],
            Misplaced.TOO_MANY,
        ),
        Call("call obj%s(x,c=z)", [Pair("x", "b"), Pair("z", "c")], first=1),
        Call(
            "call obj%s(a=x)",
            [Pair("x", None)],
            Misplaced.UNKNOWN_KEYWORD,
            first=1,
        ),
    ],
)
def test_match_actual_arguments(call: Call):
    syntax = Call_Stmt if call.source.startswith("call ") else Expr
    actuals = list_actual_arguments(parse_alone(syntax, call.source))
    dummies = call.dummies[call.first :]
    pairs = pair_actuals(call.dummies, actuals, first=call.first)
    assert [Pair(str(value), dummy) for value, dummy in pairs] == call.pairs

    if call.error is None:
        matched = match_actuals_to_dummies(dummies, actuals)
        assert [
            Pair(str(value), dummy) for dummy, value in matched.items()
        ] == call.pairs
        assert map_actual_arguments(dummies, actuals) == matched
    else:
        with pytest.raises(MisplacedArgument) as failure:
            match_actuals_to_dummies(dummies, actuals)
        assert failure.value.reason is call.error
        assert map_actual_arguments(dummies, actuals) is None


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ("x, c=z", None),
        ("x, a=z", "association is ambiguous"),
        ("x, d=z", "association is ambiguous"),
        ("a=x, z", "association is unsupported"),
        ("x, x, z, z", "association is unsupported"),
        ("x", "requires all original arguments"),
    ],
)
def test_helper_allows_omitted_optional_argument(tmp_path, arguments, error):
    path = tmp_path / "source.f90"
    path.write_text(
        dedent(f"""\
        module m
        contains
        subroutine caller(x, z)
          integer :: x, z
          call s({arguments})
        end subroutine
        pure subroutine s(a, b, c)
          integer, intent(in) :: a, c
          integer, intent(in), optional :: b
        end subroutine
        end module
        """)
    )
    analysis = SourceEffects([path])
    caller = analysis.routines["m::caller"]
    (call,) = walk(caller.execution, Call_Stmt)
    if error is not None:
        with pytest.raises(CompilationError, match=error):
            resolve_helper_actuals(
                analysis, caller, call, allow_omitted_optional=True
            )
        return

    _, actuals = resolve_helper_actuals(
        analysis, caller, call, allow_omitted_optional=True
    )
    assert [str(value) if value is not None else None for value in actuals] == [
        "x",
        None,
        "z",
    ]
