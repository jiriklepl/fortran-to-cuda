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
  keep apart.

And the call calls the routine only where its name means the routine there,
as the resolver finds it (see ``resolver.Resolver.find_meaning``): the
routine that holds the call, and those around it, give the name no meaning of
their own, nor bring another routine of the name by a USE statement.
"""

from __future__ import annotations

import re

from fparser.two.utils import Base, walk

from compiler.frontend.resolver import Declared, Resolver
from compiler.frontend.syntax import (
    find_part,
    kind_of,
    list_children,
    read_assignment_target,
    read_reference_name,
)
from compiler.resident.procedures import (
    Procedure,
    read_declarations,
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
