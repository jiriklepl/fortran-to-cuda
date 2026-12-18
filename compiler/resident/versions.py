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
"""

from __future__ import annotations

import re

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of
from compiler.resident.procedures import Procedure, read_declarations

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
