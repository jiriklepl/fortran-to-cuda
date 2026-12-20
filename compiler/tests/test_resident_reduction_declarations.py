"""Where a reduction can take its accumulator's type spec from."""

from textwrap import dedent

import pytest

from compiler.resident.reductions import (
    lower_element_accumulators,
    lower_reductions,
)


@pytest.mark.parametrize(("suffix", "name"), [("", "f"), (" result(r)", "r")])
def test_header_types_reduced_function_result(suffix, name):
    source = dedent(f"""\
        module m
        contains
          real function f(){suffix}
          integer :: i
          {name} = 0
          !$fort reduction(+: {name})
          do i = 1, 4
            {name} = {name} + i
          end do
          end function
        end module
        """)
    text, (record,) = lower_reductions(source, ["m::f"])
    assert record.get("variables") == [name]
    assert "REAL :: fort_red1_a1" in text


@pytest.mark.parametrize(
    ("local", "host", "block", "expected"),
    [
        ("real(8) :: s", "real :: s", "", "REAL(KIND = 8)"),
        ("", "real :: s", "", "REAL"),
        ("use fields, only: s", "real :: s", "", None),
        ("", "real :: s", "real(8) :: s", None),
    ],
)
def test_innermost_declaration_decides_reduction(local, host, block, expected):
    source = dedent(f"""\
        module fields
        real :: s
        end module
        module m
        {host}
        contains
          subroutine add()
          {local}
          integer :: i
          block
            {block}
            !$fort reduction(+: s)
            do i = 1, 4
              s = s + i
            end do
          end block
          end subroutine
        end module
        """)
    text, (record,) = lower_reductions(source, ["m::add"])
    if expected is None:
        assert record.get("reason") == (
            "no scalar declaration of s in the procedure, its host or its module"
        )
        assert "s = s + i" in text
    else:
        assert record.get("variables") == ["s"]
        assert f"{expected} :: fort_red1_a1" in text


def test_header_type_alone_does_not_allow_split():
    source = dedent("""\
        module m
        contains
        real function f(a) result(r)
        real :: a(10)
        integer i
        r = 0.0
        !$fort reduction(+: r)
        do i = 1, 10
          a(i) = 2.
          r = r + i
        end do
        end function
        end module
        """)
    text, (record,) = lower_reductions(source, ["m::f"])
    assert (
        record.get("reason") == "an assignment to an array element or a field"
    )
    assert text.count("do i = 1, 10") == 1


def test_header_type_alone_does_not_allow_array_constructor():
    source = dedent("""\
        module m
        contains
        real function f() result(r)
        real :: s(2)
        integer i
        r = 1.0
        s = 0.0
        do i = 1, 10
          s = s + [r, r]
        end do
        r = sum(s)
        end function
        end module
        """)
    assert lower_element_accumulators(source, ["m::f"]) == (source, [])
