"""
What the two kinds of **Version** share: a **Pruned copy** (see ``helpers``),
and a version that takes an element's index (see ``element_versions``).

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
  ``find_reason_in_caller``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from fparser.two.Fortran2003 import Association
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
    require_part,
    walk_ancestors,
)
from compiler.resident.editing import Code, rename_in_lines
from compiler.resident.names import Unchanged
from compiler.resident.procedures import (
    Procedure,
    has_entry_statement,
    read_declarations,
    read_heading,
    read_routine_name,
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


def find_reason_in_caller(
    caller: Procedure,
    statement: Base,
    name: str,
    callee: Procedure,
    resolver: Resolver,
) -> str | None:
    """
    Find why a call by the lower-case ``name``, in the statement ``statement``
    of the routine ``caller``, may call another routine than ``callee``:
    ``walls::sample gives weighted a meaning of its own``.

    The name must mean ``callee`` where the call stands, as ``resolver`` finds
    it from the BLOCK constructs around the statement out, and be no generic
    name, whose routines the arguments of the call choose among.
    An ASSOCIATE around the statement, and a statement function, which the
    resolver does not read, give the name a meaning of their own too.
    Returns None where the call calls ``callee``.
    """
    reason = f"{caller.qualified} gives {name} a meaning of its own"
    constructs = _list_constructs_around(statement)
    if any(
        name in list_associate_names(construct)
        for construct in constructs
        if kind_of(construct) == "Associate_Construct"
    ) or any(
        name in _list_statement_functions(node)
        for node in caller.chain
        if kind_of(node) != "Module"
    ):
        return reason

    # A name that no scope names means a routine written in no module.
    blocks = [
        construct
        for construct in constructs
        if kind_of(construct) == "Block_Construct"
    ]
    found = resolver.find_meaning([*blocks, *caller.chain], name)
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

    if resolver.is_generic(found):
        return (
            f"{found.name} is a generic name of "
            f"{_read_declaring_scope(caller, found)}, which may mean another "
            "routine"
        )

    return None if _is_meant(found, callee) else reason


def _list_constructs_around(statement: Base) -> list[Base]:
    """
    List the constructs around a statement of a routine, innermost first.
    """
    constructs: list[Base] = []
    for node in walk_ancestors(statement):
        if kind_of(node) == "Execution_Part":
            break
        constructs.append(node)
    return constructs


def list_associate_names(construct: Base) -> set[str]:
    """
    List the lower-case names that an ASSOCIATE construct associates.

    ``{"q"}`` for ``associate (q => points(i))``.
    """
    names: set[str] = set()
    opening = require_part(construct, "Associate_Stmt")
    for association in walk(opening, Association):
        name, _arrow, _selector = association.items
        names.add(str(name).lower())
    return names


def _read_declaring_scope(caller: Procedure, found: Declared) -> str:
    """
    Read the name of the scope that declares a name that the resolver found
    from ``caller``: its module, ``walls``, or ``caller`` or a routine that
    holds it, ``walls::sample``.
    A BLOCK construct is named by its routine.
    """
    if found.node is None:
        return str(found.module)

    depth = next(
        (
            depth
            for depth, node in enumerate(caller.chain)
            if node is found.node
        ),
        0,
    )
    return caller.qualified.rsplit("::", depth)[0]


def _is_meant(found: Declared, routine: Procedure) -> bool:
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
