"""Inlining keeps argument and local values at their first evaluation."""

from textwrap import dedent

import pytest

from compiler.tests.inlining_support import check_inlining

MAIN = dedent("""\
    program main
      use m
      call step()
      print *, h
    end program
    """)


@pytest.mark.parametrize(
    ("change", "inlined"),
    [
        ("call bump()", False),
        ("scratch = bump_and_return()", False),
        ("read (line, *) g", False),
        ("g = 5", False),
        ("q = q + 100", False),
        ("call bump_other(g)", True),
    ],
)
def test_expression_names_what_statements_may_change(tmp_path, change, inlined):
    source = dedent(f"""\
        module m
          implicit none
          integer, target :: g = 0
          integer, pointer :: q
          integer :: h = 0, scratch = 0
          character(2) :: line = '77'
        contains
          subroutine bump()
            g = g + 100
          end subroutine
          integer function bump_and_return()
            call bump()
            bump_and_return = g
          end function
          subroutine bump_other(value)
            integer, intent(in) :: value
            scratch = value + 100
          end subroutine
          subroutine add(n)
            integer, intent(in) :: n
            {change}
            h = h + n
          end subroutine
          subroutine step()
            q => g
            call add(g + 1)
          end subroutine
        end module
        """)
    result = check_inlining(tmp_path, source, MAIN, "1")
    (record,) = result.records
    if inlined:
        assert record.get("inlined")
    else:
        assert "g + 1" in record.get("reason", "")


@pytest.mark.parametrize(
    ("argument", "expected", "inlined"),
    [("next(g)", "2 1", False), ("max(g, 1)", "2 0", True)],
)
def test_function_in_argument_runs_once(tmp_path, argument, expected, inlined):
    source = dedent(f"""\
        module m
          implicit none
          integer :: g = 0, h = 0, counter = 0
        contains
          integer function next(n)
            integer, intent(in) :: n
            counter = counter + 1
            next = n + counter
          end function
          subroutine add(n)
            integer, intent(in) :: n
            h = h + n
            h = h + n
          end subroutine
          subroutine step()
            call add({argument})
          end subroutine
        end module
        """)
    main = MAIN.replace("print *, h", "print *, h, counter")
    result = check_inlining(tmp_path, source, main, expected)
    (record,) = result.records
    if inlined:
        assert record.get("inlined")
    else:
        assert argument in record.get("reason", "")


def test_section_subscript_keeps_value_on_entry(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: g = 1, u(1,2) = 0
        contains
          subroutine bump()
            g = 2
          end subroutine
          subroutine add(x)
            integer, intent(inout) :: x(:)
            integer :: i
            do i = 1, 2
              x(1) = x(1) + 1
              call bump()
            end do
          end subroutine
          subroutine step()
            call add(u(:,g))
          end subroutine
        end module
        """)
    result = check_inlining(
        tmp_path, source, MAIN.replace("*, h", "*, u"), "2 0"
    )
    assert "u(:, g)" in result.records[0].get("reason", "")


@pytest.mark.parametrize(
    ("array", "argument", "expected", "inlined"),
    [
        ("a", "(a(1))", "9 9", False),
        ("a", "(b(1))", "6 6", True),
        ("c", "(c(1))", "9 9", False),
    ],
)
def test_parenthesized_element_keeps_value_on_entry(
    tmp_path, array, argument, expected, inlined
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: a(2) = 3, b(2) = 2
        contains
          subroutine add(x, k)
            integer, intent(inout) :: x(:)
            integer, intent(in) :: k
            integer :: i
            do i = 1, 2
              x(i) = x(i) * k
            end do
          end subroutine
          subroutine step()
            block
              integer :: c(2)
              c = 3
              call add({array}, {argument})
              a = {array}
            end block
          end subroutine
        end module
        """)
    result = check_inlining(
        tmp_path, source, MAIN.replace("*, h", "*, a"), expected
    )
    (record,) = result.records
    if inlined:
        assert record.get("inlined")
    else:
        assert argument in record.get("reason", "")


@pytest.mark.parametrize(
    ("argument", "changed"),
    [("k + 1", "g"), ("g + 1", "alias")],
)
def test_associate_names_expose_changes_in_caller_and_callee(
    tmp_path, argument, changed
):
    source = dedent(f"""\
        module m
          implicit none
          integer :: g = 0, h = 0
        contains
          subroutine add(n)
            integer, intent(in) :: n
            associate (alias => g)
              {changed} = {changed} + 100
            end associate
            h = h + n
          end subroutine
          subroutine step()
            associate (k => g)
              call add({argument})
            end associate
          end subroutine
        end module
        """)
    result = check_inlining(tmp_path, source, MAIN, "1")
    assert argument in result.records[0].get("reason", "")


def test_opaque_call_may_change_module_variable(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: g = 0, h = 0
        contains
          subroutine add(n)
            integer, intent(in) :: n
            call opaque()
            h = h + n
          end subroutine
          subroutine step()
            call add(g + 1)
          end subroutine
        end module
        """)
    main = MAIN + dedent("""\
        subroutine opaque()
          use m
          g = g + 100
        end subroutine
        """)
    result = check_inlining(tmp_path, source, main, "1")
    assert "g + 1" in result.records[0].get("reason", "")


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("call bump()", "0 100"),
        ("read (line, *) g", "0 77"),
        ("read (line, *) k", "77 0"),
    ],
)
def test_local_keeps_assignment_before_change(tmp_path, change, expected):
    source = dedent(f"""\
        module m
          implicit none
          integer :: g = 0, h = 0
          character(2) :: line = '77'
        contains
          subroutine bump()
            g = g + 100
          end subroutine
          subroutine add()
            integer :: k
            k = g
            {change}
            h = h + k
          end subroutine
          subroutine step()
            call add()
          end subroutine
        end module
        """)
    main = MAIN.replace("*, h", "*, h, g")
    result = check_inlining(tmp_path, source, main, expected)
    assert result.records[0].get("inlined")


def test_local_reads_another_local_changed_by_input(tmp_path):
    source = dedent("""\
        module m
          implicit none
          integer :: h = 0
          character(2) :: before = '12', after = '77'
        contains
          subroutine add()
            integer :: k, t
            read (before, *) t
            k = t
            read (after, *) t
            h = h + k
          end subroutine
          subroutine step()
            call add()
          end subroutine
        end module
        """)
    result = check_inlining(tmp_path, source, MAIN, "12")
    assert result.records[0].get("inlined")


@pytest.mark.parametrize("pointer", [True, False])
def test_associate_selector_can_return_changed_target(tmp_path, pointer):
    source = dedent(f"""\
        module m
          implicit none
          integer, target :: t = 4
          integer :: h
        contains
          function f() result(p)
            integer{", pointer" if pointer else ""} :: p
            p {"=>" if pointer else "="} t
          end function
          subroutine add(n)
            integer, intent(in) :: n
            t = 3
            h = n
          end subroutine
          subroutine step()
            associate (k => f())
              call add(k + 1)
            end associate
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(tmp_path, source, MAIN, "5")
    if pointer:
        assert "k + 1" in record.get("reason", "")
    else:
        assert record.get("inlined")


@pytest.mark.parametrize(
    ("bound", "changed"),
    [
        ("g", "g"),
        ("idx(1)", "idx"),
        ("sum(idx)", "idx"),
        ("size(idx)", None),
        ("lbound(dim=1, array=idx)", None),
        ("size(idx) + idx(1)", "idx"),
    ],
)
def test_call_keeps_lower_bound_value(tmp_path, bound, changed):
    source = dedent(f"""\
        module m
          implicit none
          integer :: g = 1, idx(1) = 1, h(2) = 0
        contains
          subroutine add(x)
            integer, intent(inout) :: x(:)
            g = 2
            idx(1) = 2
            x(1) = 5
          end subroutine
          subroutine step(a)
            integer :: a({bound}:)
            call add(a)
          end subroutine
        end module
        """)
    _, (record,) = check_inlining(
        tmp_path, source, MAIN.replace("step()", "step(h)"), "5 0"
    )
    if changed:
        assert record.get("reason") == (
            f"the statements may change {changed} in a lower bound"
        )
    else:
        assert record.get("inlined")


@pytest.mark.parametrize(
    ("attribute", "assignment"), [("allocatable", "="), ("pointer", "=>")]
)
@pytest.mark.parametrize(
    "declaration",
    [
        "integer, {attribute} :: idx(:)",
        dedent("""\
            integer :: idx(:)
            {attribute} :: idx
            """),
        dedent("""\
            integer :: idx
            {attribute} :: idx(:)
            """),
    ],
)
def test_call_keeps_lower_bound_when_array_shape_changes(
    tmp_path, attribute, assignment, declaration
):
    source = dedent(f"""\
        module m
          implicit none
          {declaration.format(attribute=attribute)}
          integer, target :: first(1) = 1, second(2) = 1
          integer :: h(2) = 0
        contains
          subroutine add(x)
            integer, intent(inout) :: x(:)
            idx {assignment} second
            x(1) = 5
          end subroutine
          subroutine step(a)
            integer :: a(size(idx):)
            call add(a)
          end subroutine
        end module
        """)
    main = dedent(f"""\
        program main
          use m
          idx {assignment} first
          call step(h)
          print *, h
        end program
        """)
    _, (record,) = check_inlining(tmp_path, source, main, "5 0")
    assert record.get("reason") == (
        "the statements may change idx in a lower bound"
    )
