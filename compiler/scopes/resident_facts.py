"""
What one export works out once about the sources and then asks for again and
again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple, TypedDict, cast

from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import (
    find_parent_past,
    find_part,
    get_array_specs,
    get_extended_type,
    get_module_name,
    get_parent,
    kind_of,
    list_attributes,
    list_children,
    list_declared_names,
    require_part,
)
from compiler.resident.callees import list_specific_names
from compiler.resident.names import Modules
from compiler.scopes.resident_syntax import DERIVED_TYPE


class BoundProcedures(TypedDict):
    """
    The specific and generic bindings of the derived types by type and name, and
    each type's parents.
    """

    # By type and binding name: the routines bound under the name, each with
    # whether the object is passed as its first argument.
    # None where one of them is not known.
    specific: dict[tuple[str, str], set[tuple[str, bool]] | None]

    # By type and generic name: the names of the specific bindings it stands
    # for.
    generic: dict[tuple[str, str], set[str]]

    # By type: the types it extends directly.
    parents: dict[str, set[str]]


class CallSite(NamedTuple):
    """
    A CALL statement or a reference that may be one of a function, and the
    routines it may reach.
    """

    node: Base
    names: list[str]


class NodeAnswers:
    """
    Answers to questions about nodes of a parse tree, each worked out once.

    The nodes are kept beside the answer about them: an identity is only the
    node's own while the node lives.
    """

    def __init__(self) -> None:
        self._known: dict[
            tuple[str, tuple[int, ...]], tuple[tuple[Base, ...], object]
        ] = {}

    def __call__[T](
        self, question: str, nodes: Sequence[Base], answer: Callable[[], T]
    ) -> T:
        """
        Answer ``question`` about ``nodes``.

        ``answer`` works the answer out and is called the first time only.
        """
        key = question, tuple(id(node) for node in nodes)
        if key not in self._known:
            self._known[key] = (tuple(nodes), answer())
        return cast(T, self._known[key][1])


@dataclass
class ExportFacts:
    """
    The analysis of the sources of one export, with the answers that are kept
    once they are worked out.

    Each answer is filled in by the function that works it out.
    """

    analysis: SourceEffects

    # By call identity, callbacks that Outside code may run.
    callbacks: dict[int, set[str]] = field(default_factory=dict)

    # By routine and dummy procedure: the routines that calls give it
    # (``resident_calls.list_given_routines``).
    given_procedures: dict[tuple[str, str], tuple[str, ...]] = field(
        default_factory=dict
    )

    # By outermost routine: the arrays of which it hands parts on
    # (``resident_parts.find_handed_parts``).
    handed_parts: dict[str, set[str]] = field(default_factory=dict)

    # By routine: its calls and references in the order of its statements
    # (``resident_calls.list_call_sites``).
    call_sites: dict[str, list[CallSite]] = field(default_factory=dict)

    # What a call may reach (``resident_calls.list_callees``), and what a loop
    # is (``resident_loops``).
    answers: NodeAnswers = field(default_factory=NodeAnswers)

    @cached_property
    def modules(self) -> Modules:
        """Read visible definitions of assignment, operators and FINAL."""
        return Modules(self.analysis.resolver)

    @cached_property
    def may_assign_integer(self) -> bool:
        """Tell whether a defined assignment can take INTEGER on its right."""
        # A reference like obj%f(i) can be a function or an array element.
        # Rule out an INTEGER operand only when every assignment in the
        # sources excludes it, across all scopes and USE associations.
        for spec in self.analysis.assignment_specs:
            names = _list_assignment_routines(spec)
            if not names:
                return True

            for name in names:
                routine = self.analysis.routines.get(name)
                if routine is None or len(routine.arguments) != 2:
                    return True

                _, rhs = routine.arguments
                dummy = routine.scope.bindings.get(rhs)
                if dummy is None:
                    return True
                if dummy.dtype in {"real", "complex", "logical", "character"}:
                    continue

                derived = DERIVED_TYPE.fullmatch(dummy.dtype)
                if not derived or not self.analysis.derived_types.resolve(
                    routine.scope, derived[1]
                ):
                    return True
        return not self.analysis.assignment_specs

    @cached_property
    def bound_procedures(self) -> BoundProcedures:
        """
        Collect what the derived types of the sources bind
        (``_collect_bound_procedures``).
        """
        return _collect_bound_procedures(self.analysis)

    @cached_property
    def assigned_pointers(self) -> set[str]:
        """
        List the last names of the pointers that pointer assignments of the
        sources associate (``_collect_assigned_pointers``).
        """
        return _collect_assigned_pointers(self.analysis)

    @cached_property
    def routine_pointers(self) -> set[str]:
        """
        List the names of the pointers at routines of the sources
        (``_collect_routine_pointers``).
        """
        return _collect_routine_pointers(self.analysis)

    @cached_property
    def procedure_names(self) -> set[str]:
        """
        List the last names of all routines of the sources.

        The last name of ``flow::scale`` is ``scale``.
        """
        return {
            key.rsplit("::", 1)[-1]
            for key in (
                *self.analysis.routines,
                *self.analysis.numerical_helpers,
            )
        }


def _collect_assigned_pointers(analysis: SourceEffects) -> set[str]:
    """
    Collect the last names of the pointers that pointer assignments of the
    sources associate: ``a`` for ``hp%a => xis``, ``p`` for ``p => xis``.

    A pointer that no pointer assignment names is associated only by ALLOCATE
    or by ``c_f_pointer``: it points at storage of its own or at C memory, not
    into an array that entries keep.
    """
    return {
        str(
            [
                part
                for part in (
                    statement.items[0].items
                    if kind_of(statement.items[0]) == "Data_Pointer_Object"
                    else (statement.items[0],)
                )
                if kind_of(part) == "Name"
            ][-1]
        ).lower()
        for scope in (
            *analysis.modules.values(),
            *(routine.scope for routine in analysis.routines.values()),
        )
        for statement in walk(scope.node)
        if kind_of(statement) == "Pointer_Assignment_Stmt"
    }


def list_routine_pointers(analysis: SourceEffects, node: Base) -> set[str]:
    """Find names declared both callable and POINTER in one scope."""
    pointers: set[str] = set()
    external: set[str] = set()
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Pointer_Stmt":
            pointers.update(get_array_specs(statement))
        elif kind in {"Procedure_Declaration_Stmt", "Type_Declaration_Stmt"}:
            attributes = {item.lower() for item in list_attributes(statement)}
            if "pointer" in attributes:
                pointers.update(list_declared_names(statement))
            if "external" in attributes:
                external.update(list_declared_names(statement))

    if not pointers:
        return set()

    # The resolver recognizes routines named in separate statements
    # and interface bodies.
    names = analysis.resolver.find_scope_names(node)
    return pointers & (external | names.not_variables)


def _collect_routine_pointers(analysis: SourceEffects) -> set[str]:
    """Collect pointers at routines including those declared inside BLOCKs."""
    return {
        name
        for scope in (
            *analysis.modules.values(),
            *(routine.scope for routine in analysis.routines.values()),
        )
        for part in walk(scope.node)
        if kind_of(part) == "Specification_Part"
        for name in list_routine_pointers(analysis, get_parent(part))
    }


def _list_assignment_routines(spec: Base) -> list[str]:
    """List assignment Routines of one module, or none if unresolved."""
    statement = get_parent(spec)
    if kind_of(statement) != "Interface_Stmt":
        return []

    block = get_parent(statement)
    owner = find_parent_past(block, {"Specification_Part"})
    if owner is None or kind_of(owner) != "Module":
        return []

    # An interface body can name an external Routine or another module's
    # binding, even when the name matches a Routine in this module.
    if any(
        kind_of(item)
        not in {
            "Interface_Stmt",
            "End_Interface_Stmt",
            "Procedure_Stmt",
            "Comment",
        }
        for item in list_children(block)
    ):
        return []

    module = get_module_name(owner)
    return [f"{module}::{name}" for name in list_specific_names(block)]


def _collect_bound_procedures(analysis: SourceEffects) -> BoundProcedures:
    """
    Collect the routines that the derived types of the sources bind.

    They come by type and binding name, with each type's parents (see
    ``BoundProcedures``). A type is known by its name alone: a binding name maps
    to the routines bound under it in all types of that name. A routine is not
    known here where a binding is bound to a routine of another module, or has a
    PASS attribute that names another argument. A generic binding stands for its
    specific ones, which ``find_bound_targets`` resolves.
    """
    found: dict[tuple[str, str], set[tuple[str, bool]] | None] = {}
    generics: dict[tuple[str, str], set[str]] = {}
    parents: dict[str, set[str]] = {}
    for module, scope in analysis.modules.items():
        for definition in walk(scope.node):
            if kind_of(definition) != "Derived_Type_Def":
                continue

            header = require_part(definition, "Derived_Type_Stmt")
            (owner,) = list_declared_names(header)
            extended = get_extended_type(header)
            if extended is not None:
                parents.setdefault(owner, set()).add(extended)
            for binding in walk(definition):
                if kind_of(binding) == "Generic_Binding":
                    names = binding.items[2]
                    generics.setdefault(
                        (owner, str(binding.items[1]).lower()), set()
                    ).update(
                        str(item).lower()
                        for item in (
                            list_children(names)
                            if kind_of(names) != "Name"
                            else (names,)
                        )
                    )
                    continue

                if kind_of(binding) != "Specific_Binding":
                    continue

                key = owner, str(binding.items[3]).lower()
                attributes = {
                    item.split("(")[0].strip()
                    for item in str(binding.items[1] or "").lower().split(",")
                }
                if "deferred" in attributes:
                    # Its implementations are the bindings of the same name in
                    # the extending types.
                    found.setdefault(key, set())
                    continue

                procedure = (
                    module
                    + "::"
                    + str(binding.items[4] or binding.items[3]).lower()
                )
                known = (
                    procedure in analysis.routines
                    or procedure in analysis.numerical_helpers
                )
                implementations = found.get(key, set())
                if not known or "pass" in attributes or implementations is None:
                    found[key] = None
                else:
                    implementations.add((procedure, "nopass" not in attributes))
                    found[key] = implementations
    return {"specific": found, "generic": generics, "parents": parents}
