"""
What the kinds of **Version** share: a **Pruned copy** (see ``helpers``), a
version that takes an element's index (see ``element_versions``), and one that
reads gathered copies of lists (see ``list_gathers``).
A version of a module routine that another module calls is declared PUBLIC,
and the caller names it in a USE statement (see ``declare_public`` and
``add_use``).

A version is a copy of a **Routine**'s text under a name of its own, which a
call names in place of the routine's (see ``rename_in_copy``).
It computes what the routine computes only where:

- the routine has no ENTRY statement, which the copy would define a second
  time;
- it keeps no values between calls, which the original and the copy would
  keep apart, and has no INCLUDE line, whose file may do either;
- a function whose result goes by the function's name names itself as no
  keyword;
- the name of the call means the routine where the call stands (see
  ``calls.find_reason_in_caller``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.resolver import read_imports
from compiler.frontend.syntax import (
    find_part,
    get_routine_name,
    has_result_clause,
    kind_of,
    list_children,
)
from compiler.resident.editing import (
    INDENT,
    Code,
    Edit,
    read_indent,
    rename_in_lines,
)
from compiler.resident.names import Unchanged
from compiler.resident.procedures import (
    Procedure,
    has_entry_statement,
    read_declarations,
    read_heading,
    read_line_span,
)

# What the declaration of a pointer at a routine keeps it by: SAVE, or the
# ``=>`` of ``procedure(step), pointer :: taken => null()``.
_KEPT_POINTER = re.compile(r"(?i)\bsave\b|=>")


def find_reason_against_version(routine: Procedure) -> str | None:
    """
    Find why a copy of a routine would not compute what the routine computes:
    ``walls::weighted has an ENTRY statement``.

    Returns None where the copy would.
    """
    if has_entry_statement(routine.node):
        return f"{routine.qualified} has an ENTRY statement"
    if _keeps_values(routine.node):
        return f"{routine.qualified} keeps values between calls"
    if any(kind_of(item) == "Include_Stmt" for item in walk(routine.node)):
        return f"{routine.qualified} has an INCLUDE line"
    return None


def rename_in_copy(
    copy: Sequence[str], routine: Procedure, name: str
) -> list[str]:
    """
    Write the lines of a copy of a routine with the copy's name ``name``
    where the routine names itself.

    ``copy`` holds the copy's header, which names the copy already, then its
    other lines.
    An END statement that names the routine names the copy, and the result of
    a function that goes by the function's name goes by the copy's, where a
    line names it outside its comment and its character constants:

        function f_fort_1(x)
          real(8), intent(in) :: x
          real(8) :: f
          f = 2 * x
        end function f

    becomes, for the function ``f``,

        function f_fort_1(x)
          real(8), intent(in) :: x
          real(8) :: f_fort_1
          f_fort_1 = 2 * x
        end function f_fort_1

    Raises ``Unchanged`` where the function names itself as a keyword, as in
    ``keep(f=f)``: the copy would name a keyword that ``keep`` does not take.
    """
    header = read_heading(routine.node)
    original = get_routine_name(header)
    ending = re.sub(
        r"(?i)(\bend\s*(?:subroutine|function)\s+)"
        + re.escape(original)
        + r"\b",
        lambda found: found.group(1) + name,
        copy[-1],
    )
    renamed = [*copy[:-1], ending]
    if kind_of(header) != "Function_Stmt" or has_result_clause(header):
        return renamed

    renamed = [renamed[0], *rename_in_lines(renamed[1:], {original: name})]

    # No source has the copy's name: before ``=`` in a list it is a keyword.
    code = Code(renamed[1:]).read_plain()
    if re.search(rf"(?i)[(,]\s*{re.escape(name)}\s*=(?![=>])", code):
        raise Unchanged(f"{routine.qualified} names itself as a keyword")
    return renamed


def _keeps_values(node: Base) -> bool:
    """
    Tell whether a routine keeps values of its own between calls.

    It does where a variable of its, or of a BLOCK of its, has SAVE or a
    declaration that gives it a value, and where it holds a SAVE or a DATA
    statement.
    A pointer at a routine counts as a variable.
    """
    scopes = [node]
    for item in walk(node):
        kind = kind_of(item)
        if kind in {"Save_Stmt", "Data_Stmt"} or (
            kind == "Procedure_Declaration_Stmt"
            and _KEPT_POINTER.search(str(item))
        ):
            return True
        if kind == "Block_Construct":
            scopes.append(item)

    return any(
        re.search(r"\bsave\b", declared.attributes)
        or (declared.initialized and "parameter" not in declared.attributes)
        for scope in scopes
        for declared in read_declarations(scope).values()
    )


def declare_public(
    lines: Sequence[str], callee: Procedure, version: str
) -> Edit:
    """
    Declare a **Version** of a module routine PUBLIC, right before the
    module's CONTAINS: ``public :: weighted_fort_1``.

    ``lines`` are the lines of the routine's source.
    """
    first = read_line_span(
        list_children(find_part(callee.hosts[-1], "Module_Subprogram_Part"))[0]
    )[0]
    return Edit.insert_before(
        first, [f"{read_indent(lines[first - 1])}{INDENT}public :: {version}\n"]
    )


def _names_outside_use_statements(scope: Procedure, name: str) -> bool:
    """
    Tell whether a routine names ``name``, in lower case, anywhere but in its
    USE statements.

    A routine that has a variable ``walls`` cannot use a module ``walls``.
    """
    in_use_statements = {
        id(item)
        for statement in walk(scope.node, Fortran2003.Use_Stmt)
        for item in walk(statement, Fortran2003.Name)
    }
    return any(
        str(item).lower() == name and id(item) not in in_use_statements
        for item in walk(scope.node, Fortran2003.Name)
    )


def add_use(
    used: list[str], scope: Procedure, module: str, version: str
) -> None:
    """
    Add to ``used`` the USE statement that brings ``version`` from ``module``.

    ``used`` holds the USE statements that ``scope`` needs, such as
    ``use walls, only: weighted_fort_1``.
    A scope whose own USE statements bring the version needs none.
    """
    use = f"use {module}, only: {version}"
    if use not in used and not any(
        item.module == module and version in item.names
        for item in read_imports(scope.node)
    ):
        used.append(use)


def check_module_usable(scope: Procedure, module: str) -> None:
    """
    Raise ``Unchanged`` where a routine could not use the module of a version
    it calls: where it names the module otherwise, as a variable ``walls``
    does ``walls``.
    """
    if _names_outside_use_statements(scope, module):
        raise Unchanged(
            f"{scope.qualified} names {module} otherwise, and could not use "
            "the module of a version"
        )
