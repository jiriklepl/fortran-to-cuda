"""Where Fortran may run a FINAL binding during a resident epoch."""

from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Routine
from compiler.frontend.syntax import (
    find_part,
    get_assignment_target,
    get_specifier,
    kind_of,
    list_children,
    require_part,
)
from compiler.resident.callees import (
    finalizes_at_call,
    finalizes_locals,
    has_implicit_intrinsic_type,
)
from compiler.scopes.resident_calls import find_declared_type, list_call_sites
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_syntax import LEAVING


def find_fallthrough(node: Base) -> Base:
    """Find the statement before which the routine finishes executing."""
    internal = find_part(node, "Internal_Subprogram_Part")
    if internal is not None:
        return list_children(internal)[0]
    return list_children(node)[-1]


def list_host_nodes(facts: ExportFacts, routine: Routine) -> tuple[Base, ...]:
    """Include fallthrough when it can run a finalizer."""
    nodes = tuple(list_children(routine.execution))
    if facts.finalizations:
        end = find_fallthrough(routine.scope.node)
        if id(end) in facts.finalizations:
            return (*nodes, end)
    return nodes


def _may_exit_block(node: Base) -> bool:
    """Include transfers that can bypass END BLOCK, even on an I/O error."""
    kind = kind_of(node)
    if kind in LEAVING or kind in {"Arithmetic_If_Stmt", "Alt_Return_Spec"}:
        return True
    if kind == "End_Block_Stmt":
        return True

    # Unlike a keyword argument named err, an I/O branch names a label.
    if not kind.endswith("_Spec") or len(list_children(node)) != 2:
        return False

    spec = get_specifier(node)
    return kind_of(spec.value) == "Label" and spec.keyword in (
        "ERR",
        "END",
        "EOR",
    )


def may_finalize(
    facts: ExportFacts, routine: Routine, destination: Base
) -> bool:
    """Can replacing or releasing this object run a FINAL binding?"""
    if find_part(destination, "Substring_Range") is not None:
        return False

    declared = find_declared_type(facts.analysis, routine, destination)
    if declared is None:
        scopes = facts.get_call_model().scopes[routine.qualified]
        return not has_implicit_intrinsic_type(destination, scopes)
    if declared.dtype.startswith("class"):
        return True
    if declared.name is None:
        # Parameterized types can contain finalizable components.
        return declared.dtype.startswith("type")

    # A parent or a component may itself have a FINAL binding.
    schema = facts.analysis.derived_types.resolve(declared.scope, declared.name)
    return (
        schema is None
        or schema.reason is not None
        or schema.parent is not None
        or any(kind_of(item) == "Final_Binding" for item in walk(schema.node))
        or any(
            kind_of(member.dtype) != "Intrinsic_Type_Spec"
            for member in schema.members.values()
        )
    )


def collect_finalizations(facts: ExportFacts) -> set[int]:
    """Find statements that must hand back data before implicit calls."""
    model = facts.get_call_model()
    if not model.routines.defines_final:
        return set()

    sites: set[int] = set()
    for scopes in model.scopes.values():
        routine = scopes.routine.node
        finalizes_on_exit = finalizes_locals(routine, scopes.names)
        if finalizes_on_exit:
            sites.add(id(find_fallthrough(routine)))

        for node in walk(find_part(routine, "Execution_Part")):
            if finalizes_on_exit and kind_of(node) == "Return_Stmt":
                sites.add(id(node))
            if kind_of(node) == "Block_Construct" and finalizes_locals(
                node, scopes.names
            ):
                sites.update(
                    id(item) for item in walk(node) if _may_exit_block(item)
                )

    at_call = {
        name
        for name, scopes in model.scopes.items()
        if finalizes_at_call(
            scopes.routine.node, model.modules, hosts=scopes.routine.chain[1:]
        )
    }

    for body in facts.analysis.routines.values():
        for site in list_call_sites(facts, body):
            found = site.call.callees
            if not at_call.isdisjoint(site.list_source_targets()) or any(
                code.interface is not None
                and finalizes_at_call(code.interface, model.modules)
                for code in found.outside
            ):
                sites.add(id(site.node))
        for node in walk(body.execution):
            if kind_of(node) == "Assignment_Stmt":
                if may_finalize(facts, body, get_assignment_target(node)):
                    sites.add(id(node))
            elif kind_of(node) == "Deallocate_Stmt":
                objects = require_part(node, "Allocate_Object_List")
                if any(
                    may_finalize(facts, body, obj)
                    for obj in list_children(objects)
                ):
                    sites.add(id(node))
    return sites
