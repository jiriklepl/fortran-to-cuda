"""
The **Routines** that a call of the sources may run.

``resolve_call`` takes a call of a routine's body to the routines of the
sources that it may run, or gives the reason why it may run another.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.resolver import Declared, Unknown
from compiler.frontend.syntax import (
    find_part,
    get_designator,
    get_generic_name,
    get_routine_name,
    kind_of,
    list_children,
    list_declared_names,
    list_prefix_specs,
    require_part,
    walk_ancestors,
)
from compiler.resident.associations import Scopes
from compiler.resident.names import DEFINED_OPERATIONS, Names, list_subscripts
from compiler.resident.procedures import (
    collapse_blanks,
    list_dummy_names,
    normalize,
    read_routine_name,
)

# The routines of a scope's own.
_ROUTINES = frozenset({"Subroutine_Subprogram", "Function_Subprogram"})


class SourceRoutines(NamedTuple):
    """
    What a call needs to know of the routines of the sources, each by its
    qualified name (see ``change_summaries.ChangeSummaries``).
    """

    # The lower-case names of the **Dummy arguments** of each routine, in
    # order.
    dummy_names: Mapping[str, tuple[str, ...]]

    # The functions whose result is a pointer.
    pointer_results: frozenset[str]

    # Whether a source gives a derived type a routine of defined input or
    # output, which a READ, WRITE or PRINT statement may run.
    defines_io: bool


class Callees(NamedTuple):
    """The routines that a call may run, or why it may run another."""

    # Their qualified names (see ``change_summaries.ChangeSummaries``).
    routines: tuple[str, ...]

    # Why the call may run a routine besides ``routines``, such as ``calls
    # move_alloc, which no source defines``.
    # None where ``routines`` are all.
    reason: str | None = None


def resolve_call(
    call: Base, scopes: Scopes, routines: SourceRoutines
) -> Callees:
    """
    Resolve a call of the body of the routine of ``scopes`` to the routines
    of the sources that it may run.

    The call is a CALL statement, a reference that may call a function (see
    ``associations.calls_function``), or a defined operation.
    It resolves to the routine that the sources define under the name it
    calls: one that a scope writes, or an external routine, where no scope
    names the name or one declares it external.
    A structure constructor of a derived type and a substring run none.
    Any other call gives a reason.
    """
    kind = kind_of(call)
    if kind in DEFINED_OPERATIONS:
        return Callees((), "runs a defined operation: " + collapse_blanks(call))

    designator = call if kind == "Data_Ref" else get_designator(call)
    if kind_of(designator) not in {"Name", "Type_Name", "Intrinsic_Name"}:
        return Callees(
            (),
            "calls through a binding of a type or a pointer: "
            + collapse_blanks(call),
        )

    name = str(designator).lower()
    names = scopes.names
    found = find_meaning_at(name, call, scopes)
    if found is None:
        qualified: str | None = f"$external::{name}"
    elif not isinstance(found, Declared):
        return Callees(
            (), f"calls {name}, whose meaning the sources do not show"
        )
    elif names.resolver.is_generic(found):
        return Callees((), f"calls the generic interface {name}")
    elif _is_derived_type(found, names) or _is_substring(found, names, call):
        return Callees(())
    else:
        qualified = _read_qualified_name(found, names)
        if qualified not in routines.dummy_names and _declares_external(
            found, names
        ):
            qualified = f"$external::{name}"

    if qualified is not None and qualified in routines.dummy_names:
        return Callees((qualified,))
    return Callees((), f"calls {name}, which no source defines")


def _read_qualified_name(found: Declared, names: Names) -> str | None:
    """
    Read the qualified name of the routine that a called name would be.

    The routine is one that the scope that names the name writes, or that
    scope itself, where the name is its own: ``config::step::inner`` for
    ``inner`` that ``config::step`` writes.
    Returns None for a name that a BLOCK construct names.
    """
    if is_block_local(found):
        return None

    scope = names.read_scope_name(found)
    if (
        found.node is not None
        and found.module is None
        and kind_of(found.node) in _ROUTINES
        and read_routine_name(found.node) == found.name
    ):
        return scope
    return f"{scope}::{found.name}"


def _declares_external(found: Declared, names: Names) -> bool:
    """
    Tell whether the scope that names a called name declares it an external
    routine.

    It does by an EXTERNAL statement or attribute, by an interface body, or
    by a type declaration of what is no array.

    A **Dummy argument** of that scope is none: the routine is the caller's.
    """
    node = names.resolver.find_declaring_node(found)
    scope = names.modules.read_declaring(found)
    if found.name in scope.pointers or (
        kind_of(node) in _ROUTINES and found.name in list_dummy_names(node)
    ):
        return False

    declared = scope.variables.get(found.name)
    if declared is not None and declared.bounds is None:
        return True

    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "External_Stmt" and found.name in list_declared_names(
            statement
        ):
            return True
        if kind == "Interface_Block" and _gives_body(statement, found.name):
            return True
    return False


def _gives_body(block: Base, name: str) -> bool:
    """
    Tell whether an interface block gives an external routine ``name`` its
    interface: one that is neither generic nor abstract, by a body that is no
    separate module procedure's.
    """
    opening = require_part(block, "Interface_Stmt")
    return (
        get_generic_name(block) is None
        and not normalize(opening).startswith("abstract")
        and any(
            kind_of(body) in {"Subroutine_Stmt", "Function_Stmt"}
            and get_routine_name(body) == name
            and "module" not in list_prefix_specs(body)
            for body in walk(block)
        )
    )


def _is_derived_type(found: Declared, names: Names) -> bool:
    """
    Tell whether a name found in a routine's scopes is that of a derived type,
    whose structure constructor calls no routine.
    """
    return found.name in names.modules.read_declaring(found).types


def _is_substring(found: Declared, names: Names, call: Base) -> bool:
    """
    Tell whether a reference is a substring: ``text(1:4)`` of a CHARACTER
    variable ``text``.

    ``text(1)`` is none: it calls an external function ``text``.
    """
    declared = names.modules.read_declaring(found).variables.get(found.name)
    if (
        kind_of(call) != "Part_Ref"
        or declared is None
        or not normalize(declared.dtype).startswith("character")
    ):
        return False

    subscripts = list_subscripts(call)
    return (
        len(subscripts) == 1 and kind_of(subscripts[0]) == "Subscript_Triplet"
    )


def list_blocks_around(at: Base, scopes: Scopes) -> Iterator[Base]:
    """
    List the BLOCK constructs of the routine of ``scopes`` around the node
    ``at``, innermost first.
    """
    for node in walk_ancestors(at):
        if node is scopes.routine.node:
            return
        if kind_of(node) == "Block_Construct":
            yield node


def find_meaning_at(
    name: str, at: Base, scopes: Scopes
) -> Declared | Unknown | None:
    """
    Find what ``name`` means at the node ``at`` of a routine: what the BLOCK
    constructs around it make it, else what the routine's scopes make it.
    """
    resolver = scopes.names.resolver
    for block in list_blocks_around(at, scopes):
        found = resolver.find_in_scope(block, name)
        if found is not None:
            return found
    return resolver.find_meaning(scopes.routine.chain, name)


def is_block_local(found: Declared) -> bool:
    """Tell whether a BLOCK construct declares a name that it names."""
    return found.module is None and kind_of(found.node) == "Block_Construct"
