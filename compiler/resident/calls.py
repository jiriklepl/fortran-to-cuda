"""Which routine a call names where it stands in the source."""

from __future__ import annotations

from collections.abc import Mapping

from fparser.two.utils import Base

from compiler.frontend.resolver import Declared, Resolver
from compiler.frontend.syntax import (
    find_part,
    get_assignment_target,
    get_reference_name,
    kind_of,
    list_children,
    walk_ancestors,
)
from compiler.resident.associations import list_associate_names
from compiler.resident.procedures import (
    Procedure,
    find_local_candidate,
    read_chain_scope_name,
    read_routine_name,
)


def find_called(
    caller: Procedure,
    call: Base,
    name: str,
    routines: Mapping[str, Procedure],
    resolver: Resolver,
) -> Procedure | None:
    """
    Find the local routine that a call names, or None if it names none.

    Used by passes that follow calls within a module. Passes that record
    refusals ask ``find_reason_in_caller`` for the reason themselves.
    """
    candidate = find_local_candidate(caller, name, routines)
    if (
        candidate is None
        or find_reason_in_caller(caller, call, name, candidate, resolver)
        is not None
    ):
        return None
    return candidate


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
    found = resolver.find_meaning(caller.list_scopes_at(statement), name)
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
    return read_chain_scope_name(caller.chain, caller.qualified, depth)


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
        get_reference_name(target)
        for statement in list_children(find_part(node, "Execution_Part"))
        if kind_of(statement) == "Assignment_Stmt"
        and kind_of(target := get_assignment_target(statement)) == "Part_Ref"
    }
