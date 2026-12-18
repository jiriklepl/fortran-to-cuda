"""
What keeps a **Routine** from getting a **Version** of either kind: a
**Pruned copy** (see ``helpers``), or a version that takes an element's index
(see ``element_versions``).

A version is a copy of the routine's text under a name of its own, which a
call names in place of the routine's.
It computes what the routine computes only where the copy is a routine of its
own that shares nothing with the original:

- the routine has no ENTRY statement, which the copy would define a second
  time;
- it keeps no values between calls, which the original and the copy would
  keep apart;
- a function whose result goes by the function's name names itself as no
  keyword: the copy names itself wherever the function does (see
  ``rename_in_copy``).

And the call calls the routine only where its name means the routine there,
as the resolver finds it (see ``resolver.Resolver.find_meaning``): the
routine that holds the call, and those around it, give the name no meaning of
their own, nor bring another routine of the name by a USE statement.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from fparser.two.utils import Base, walk

from compiler.frontend.resolver import Declared, Resolver
from compiler.frontend.syntax import (
    find_part,
    get_routine_name,
    has_result_clause,
    kind_of,
    list_children,
    read_assignment_target,
    read_reference_name,
)
from compiler.resident.editing import Code, rename_in_lines
from compiler.resident.names import Unchanged
from compiler.resident.procedures import (
    Procedure,
    read_declarations,
    read_heading,
    read_routine_name,
)

# What the declaration of a pointer at a routine keeps it by: SAVE, or the
# ``=>`` of ``procedure(step), pointer :: taken => null()``.
_KEPT_POINTER = re.compile(r"(?i)\bsave\b|=>")


def find_reason_against_copy(routine: Procedure) -> str | None:
    """
    Find why a copy of a routine would not compute what the routine computes:
    ``walls::weighted has an ENTRY statement``.

    Returns None where the routine has no ENTRY statement and keeps no values
    between calls.
    """
    if any(kind_of(item) == "Entry_Stmt" for item in walk(routine.node)):
        return f"{routine.qualified} has an ENTRY statement"

    # A version has variables of its own: what the routine keeps between
    # calls, the two would keep apart.
    if _keeps_values(routine.node):
        return f"{routine.qualified} keeps values between calls"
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

    # No source has the copy's name: it stands where the function names
    # itself, and before ``=`` in a list it is a keyword.
    # Character constants and the ``&`` of continued lines are blanked.
    code = Code(renamed[1:]).masked.replace("&", " ")
    if re.search(rf"(?i)[(,]\s*{re.escape(name)}\s*=(?![=>])", code):
        raise Unchanged(f"{routine.qualified} names itself as a keyword")
    return renamed


def find_reason_in_caller(
    caller: Procedure, name: str, callee: Procedure, resolver: Resolver
) -> str | None:
    """
    Find why a call by the lower-case ``name``, in the routine ``caller``, may
    call another routine than ``callee``: ``walls::sample gives weighted a
    meaning of its own``.

    The name must mean ``callee`` where the call stands, as ``resolver`` finds
    it, and be no generic name, whose routines the arguments of the call
    choose among.
    The resolver does not read statement functions: the parser reads one as
    an assignment to an element.
    Returns None where the call calls ``callee``.
    """
    reason = f"{caller.qualified} gives {name} a meaning of its own"
    if any(
        name in _list_statement_functions(node)
        for node in caller.chain
        if kind_of(node) != "Module"
    ):
        return reason

    # A name that no scope names means a routine written in no module.
    found = resolver.find_meaning(caller.chain, name)
    if found is None:
        return (
            None
            if not callee.hosts
            else f"{caller.qualified} does not see {callee.qualified}"
        )
    if not isinstance(found, Declared):
        return (
            f"the sources do not show what {name} means in {caller.qualified}"
        )
    if not _means(found, callee):
        return reason
    if resolver.is_generic(found):
        return (
            f"{found.name} is a generic name of "
            f"{callee.qualified.rpartition('::')[0]}, which may mean another "
            "routine"
        )
    return None


def _means(found: Declared, routine: Procedure) -> bool:
    """
    Tell whether a name that the resolver found declared means ``routine``:
    the scope that declares it is the one that ``routine`` is written in.
    """
    if found.name != read_routine_name(routine.node) or not routine.hosts:
        return False
    if found.node is not None:
        return found.node is routine.hosts[0]
    return routine.qualified == f"{found.module}::{found.name}"


def _list_statement_functions(node: Base) -> set[str]:
    """
    List the lower-case names that the statements of a routine may define as
    statement functions: ``{"f"}`` for ``f(x) = 2 * x``.

    The parser reads such a statement as an assignment to an element.
    """
    return {
        read_reference_name(target)
        for statement in list_children(find_part(node, "Execution_Part"))
        if kind_of(statement) == "Assignment_Stmt"
        and kind_of(target := read_assignment_target(statement)) == "Part_Ref"
    }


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
