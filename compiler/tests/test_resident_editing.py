"""The helpers that the source-to-source passes share: edits of lines, text of a line, and the model of a loop."""
from fparser.two.utils import walk

from compiler.frontend.syntax import ancestors, index_of, inside, kind_of, parse_fortran_once, statement_of
from compiler.resident.editing import (
    Code,
    Edit,
    Numbered,
    apply_edits,
    called_before,
    closing_parenthesis,
    code_of,
    comment_of,
    indent_of,
    margin_of,
    name_pattern,
    outside_literals,
    top_level_parts,
)
from compiler.resident.procedures import LOOP, Loop, called, declarations_of, declare, procedures_of

SOURCE = """module m
contains
  subroutine s(a, n)
    integer :: n, i, j
    real :: a(n, n)
    do j = 1, n
      do i = n, 1, -1
        if (a(i, j) > 0) a(i, j) = 0
      end do
    end do
    do while (n > 0)
      n = n - 1
    end do
  end subroutine
end module
"""


def test_edits_of_one_place_are_applied_in_the_order_they_were_made():
    lines = ["a\n", "b\n", "c\n"]
    edits = [Edit.before(2, ["first\n"]), Edit.after(1, ["second\n"]), Edit(3, 3, ["C\n"])]
    assert apply_edits(list(lines), edits) == ["a\n", "second\n", "first\n", "b\n", "C\n"]
    assert Edit.before(2, []) == Edit.after(1, []) == (2, 1, [])


def test_edits_of_one_span_can_be_ordered_by_their_text():
    edits = [Edit(1, 1, ["x\n"]), Edit(1, 1, ["y\n"])]
    assert apply_edits(["a\n"], edits) == ["y\n"]
    assert apply_edits(["a\n"], edits, ties_by_text=True) == ["x\n"]


def test_a_line_is_code_and_comment_and_names_are_whole():
    line = "    x = 'a ! b' // y%x  ! x here\n"
    assert (indent_of(line), margin_of(line)) == ("    ", "      ")
    assert code_of(line) == "    x = 'a ! b' // y%x  "
    assert comment_of(line) == "! x here"
    assert [match.start() for match in name_pattern("x").finditer(code_of(line))] == [4]
    assert name_pattern(["ab", "a"], r"\s*\(").findall("A (1) + ab(2) + abc(3) + b%a(4)") == ["A (", "ab("]
    assert outside_literals(line, str.upper) == "    X = 'a ! b' // Y%X  ! x here\n"


def test_parentheses_and_the_parts_between_separators():
    text = "f(a(1, 2), [3, 4]), g(5)"
    assert closing_parenthesis(text, 1) == 17
    assert closing_parenthesis("(a", 0) is None
    assert [text[first:last] for first, last in top_level_parts(text, ",")] == ["f(a(1, 2), [3, 4])", " g(5)"]
    assert called_before("size( x", 6) == "size"
    assert called_before("a + x", 4) is None


def test_code_changes_at_one_place_come_in_their_order():
    code = Code(["x = y(1)  ! one\n"])
    code.change(4, 5, "z", 1)
    code.change(4, 4, "(", 0)
    assert code.lines() == ["x = (z(1)  ! one\n"]


def test_numbered_names_count_from_one():
    numbers = Numbered("fort_x")
    assert (numbers.next, numbers.fresh(), numbers.take(2), numbers.next) == (1, "fort_x1", 2, 4)


def test_a_loop_knows_its_statements_and_how_it_counts():
    tree = parse_fortran_once(SOURCE)
    outer, inner, endless = (Loop(node) for node in walk(tree) if kind_of(node) == LOOP)
    assert Loop.of(outer.statement) is None
    assert Loop.of(outer.node) is not None
    assert outer.counting() == ("j", "1", "n", "1")
    assert inner.counting() == ("i", "n", "1", "- 1")
    assert (endless.variable, endless.limits, endless.counting()) == (None, [], None)
    assert [loop.node for loop in outer.chain()] == [outer.node, inner.node]
    assert [loop.node for loop in outer.chain(1)] == [outer.node]
    assert inner.inner() is None
    assert [kind_of(item) for item in inner.body()] == ["If_Stmt"]
    assert not outer.runs_around_nests()
    assert kind_of(inner.end) == "End_Do_Stmt"


def test_a_node_knows_its_statement_and_what_it_stands_in():
    tree = parse_fortran_once(SOURCE)
    assignment = next(node for node in walk(tree) if kind_of(node) == "Assignment_Stmt")
    statement = statement_of(assignment.items[0])
    assert kind_of(statement) == "If_Stmt"
    assert statement_of(statement) is statement
    assert inside(assignment, {LOOP}, tree)
    assert not inside(assignment, {"If_Construct"}, tree)
    assert tree in list(ancestors(assignment))
    loops = [node for node in walk(tree) if kind_of(node) == LOOP]
    assert index_of(loops, loops[1]) == 1


def test_declarations_and_calls_of_a_procedure():
    lines = SOURCE.splitlines(keepends=True)
    scope = next(procedures_of(parse_fortran_once(SOURCE)))
    found = declarations_of(scope.node)
    assert found["a"].bounds == "n,n"
    assert found["n"].bounds is None
    assert found["a"].dtype == "REAL"
    assert declare(scope.node, lines, ["logical :: flag"]) == (6, 5, ["    logical :: flag\n"])
    assert called(scope, "s", {"m::s": 1}) == 1
    assert called(scope, "t", {"m::s": 1}) is None
