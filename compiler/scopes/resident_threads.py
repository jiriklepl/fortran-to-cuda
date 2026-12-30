"""
Arrays that a thread may still use while a **Nest** runs beside it.

    call start_thread(c_funloc(save), c_loc(d))

hands ``d`` to a thread, and Host access for its arrays stands at this call
alone (see ``resident_addresses``). FTC trusts the program to join the thread
before it uses them again.

An **Entry** binds each array that its Nests name, and the bound device copy
counts as current from then on. In ``if (flag) a(i) = d%u(i)`` no iteration may
use ``d%u``, so the program need not have joined the thread, which can still
change the host copy. A Nest that may leave such an array alone cannot bind it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Routine, SourceEffects
from compiler.frontend.syntax import (
    find_do_counter,
    get_assignment_target,
    get_assignment_value,
    get_condition,
    get_designator,
    get_reference_name,
    kind_of,
    list_children,
    list_declared_names,
    list_reference_parts,
    require_part,
)
from compiler.resident.associations import Scopes
from compiler.resident.callees import match_arguments
from compiler.resident.names import CALL_REFERENCES, DEFINED_OPERATIONS
from compiler.resident.source_types import SourceType
from compiler.scopes.numerical import find_known_access
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_addresses import get_address_proof
from compiler.scopes.resident_calls import list_sites
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_records import list_field_names
from compiler.scopes.resident_syntax import DO_CONSTRUCT, INQUIRIES
from compiler.scopes.resident_uses import list_fields_reached
from compiler.scopes.segments import IF_PARTS

# The statements after which the rest of their sequence may not run.
_LEAVING = frozenset(
    {
        *("Cycle_Stmt", "Exit_Stmt", "Goto_Stmt", "Return_Stmt"),
        *("Stop_Stmt", "Error_Stop_Stmt"),
    }
)

# The expressions that may leave an operand without evaluating it.
_CHOOSING = (
    CALL_REFERENCES
    | DEFINED_OPERATIONS
    | {"And_Operand", "Or_Operand", "Ac_Implied_Do"}
)


class PlainDummy(NamedTuple):
    """A **Dummy argument** that is a plain array, with its Routine."""

    routine: str
    name: str


# Stands for the arrays themselves, from which the search starts.
_HANDED = PlainDummy("", "%")

# Stands for any Dummy argument, where the sources do not show the callee.
_ANY = PlainDummy("", "")


class ThreadArrays(NamedTuple):
    """The arrays of the objects that calls hand to threads."""

    # The names of the types of these objects, and of those that they extend
    # or hold.
    types: frozenset[str] = frozenset()

    # The Dummy arguments that may be given such an array.
    dummies: frozenset[PlainDummy] = frozenset()

    def may_hold(self, routine: Routine, record: Mapping[str, Any]) -> bool:
        """Tell whether a resource that an Entry binds may be one of them."""
        if not self.types:
            return False

        resource = record["resource"]
        fields = list_field_names(record)
        if fields:
            return any(map(self.has_field, fields))
        if "%" in resource or "pointer" in record["attributes"]:
            return True
        if not resource.startswith("argument::"):
            return False

        # An internal Routine sees those of its host.
        name = resource.removeprefix("argument::")
        return _ANY in self.dummies or any(
            dummy.name == name
            and f"{routine.qualified}::".startswith(f"{dummy.routine}::")
            for dummy in self.dummies
        )

    def has_field(self, field: str) -> bool:
        """
        Tell whether a field such as ``frame%u`` or ``m::frame%u`` is one.

        A longer path such as ``run%last%u`` does not show its last type.
        """
        owner, *path = field.split("%")
        return len(path) > 1 or owner.rsplit("::", 1)[-1] in self.types


def get_thread_arrays(facts: ExportFacts) -> ThreadArrays:
    """Find the arrays that calls hand to threads, once per export."""
    if facts.thread_arrays is None:
        facts.thread_arrays = _find_thread_arrays(facts)
    return facts.thread_arrays


def _find_thread_arrays(facts: ExportFacts) -> ThreadArrays:
    """Collect the types, then follow their arrays through the calls."""
    proof = get_address_proof(facts)
    source_types = facts.get_call_model().routines.types

    def list_held(found: SourceType) -> Iterator[SourceType]:
        """List the types that one extends, and those of its components."""
        yield from found.list_chain()
        for component in found.derived.components.values():
            held = source_types.read_object_type(component.dtype, found.lookup)
            if held is not None:
                yield from held.type.list_family()

    types = frozenset(
        name
        for found in compute_closure(
            (
                pointer.type
                for callee in proof.handed
                for pointer in proof.pointers[callee].values()
            ),
            list_held,
        )
        for name in list_declared_names(
            require_part(found.derived.definition, "Derived_Type_Stmt")
        )
    )
    if not types:
        return ThreadArrays()

    arrays = ThreadArrays(types)
    given: set[PlainDummy] = set()
    passed_on: dict[PlainDummy, set[PlainDummy]] = {}
    model = facts.get_call_model()
    for caller, scopes in model.scopes.items():
        for site in list_sites(facts, caller):
            if site.call.callees.reason:
                for value in site.list_argument_values():
                    source = _find_source(facts, scopes, value, arrays)
                    if source is not None:
                        passed_on.setdefault(source, set()).add(_ANY)

            for target in site.call.callees.routines:
                if target.routine not in model.scopes:
                    continue
                matched = match_arguments(
                    site.call,
                    model.routines.dummy_names[target.routine],
                    target,
                )
                if matched is None:
                    given.add(_ANY)
                    continue
                for dummy, value in matched.items():
                    source = _find_source(facts, scopes, value, arrays)
                    if source is not None:
                        passed_on.setdefault(source, set()).add(
                            PlainDummy(target.routine, dummy)
                        )

    return ThreadArrays(
        types,
        frozenset(
            compute_closure(
                [_HANDED, *given], lambda dummy: passed_on.get(dummy, ())
            )
        ),
    )


def _find_source(
    facts: ExportFacts, scopes: Scopes, value: Base, arrays: ThreadArrays
) -> PlainDummy | None:
    """
    Find what an Actual argument may hand on: a **Dummy argument**, or an array
    of ``arrays`` by its own name or through a pointer.

    None for an expression and for any other variable.
    """
    names = scopes.names
    kind = kind_of(value)
    if kind in CALL_REFERENCES or names.is_call(value):
        # A function can return a pointer.
        return _HANDED
    if kind == "Data_Ref":
        located = names.locate_reference(value)
        routine = facts.analysis.routines.get(scopes.routine.qualified)
        if (
            located is None
            or routine is None
            or "pointer" in located.declaration.attributes
            or any(
                arrays.has_field(field)
                for field, _ in list_fields_reached(
                    facts.analysis, routine, value
                )
            )
        ):
            return _HANDED
        return None

    if kind not in {"Name", "Part_Ref"}:
        return None
    name = str(get_designator(value) if kind == "Part_Ref" else value).lower()
    if scopes.is_associate_name(name, value):
        return _HANDED
    found = names.find_named(name)
    if found is None or not found.is_array:
        return None
    if found.is_pointer:
        return _HANDED
    return (
        PlainDummy(scopes.routine.qualified, name)
        if name in names.dummies
        else None
    )


def find_used_arrays(
    analysis: SourceEffects, routine: Routine, nodes: Iterable[Base]
) -> set[str]:
    """
    Find the arrays whose elements a sequence of statements uses in any case.

    Each loop counts as one with iterations. A use counts where no condition,
    call or statement such as CYCLE may leave it out. Returns the resources.
    """
    used: set[str] = set()
    for node in nodes:
        kind = kind_of(node)
        if kind == "Assignment_Stmt":
            used |= _find_evaluated_arrays(
                analysis,
                routine,
                (get_assignment_target(node), get_assignment_value(node)),
            )
        elif kind == "If_Stmt":
            used |= _find_evaluated_arrays(
                analysis, routine, (get_condition(node),)
            )
        elif kind == "If_Construct":
            used |= _find_arrays_used_by_branches(
                analysis, routine, list_children(node)
            )
        elif kind == DO_CONSTRUCT and find_do_counter(node) is not None:
            used |= find_used_arrays(analysis, routine, list_children(node))

        if any(kind_of(item) in _LEAVING for item in walk(node)):
            break
    return used


def _find_arrays_used_by_branches(
    analysis: SourceEffects, routine: Routine, parts: Sequence[Base]
) -> set[str]:
    """
    Find what the parts of an IF construct use, from one condition on.

    ``if (a(i) > 0) then; b(i) = d%u(i); else; c(i) = d%u(i); end if`` uses
    ``a`` and ``d%u``.
    """
    opening, *rest = parts
    if kind_of(opening) == "End_If_Stmt":
        return set()

    end = next(
        index for index, part in enumerate(rest) if kind_of(part) in IF_PARTS
    )
    branch = find_used_arrays(analysis, routine, rest[:end])
    if kind_of(opening) == "Else_Stmt":
        return branch

    return _find_evaluated_arrays(
        analysis, routine, (get_condition(opening),)
    ) | (branch & _find_arrays_used_by_branches(analysis, routine, rest[end:]))


def _find_evaluated_arrays(
    analysis: SourceEffects, routine: Routine, parts: Iterable[Base]
) -> set[str]:
    """
    Find the arrays of which expressions evaluate or assign elements.

    ``size(d%u)``, ``merge(d%u(i), x, flag)`` and ``flag .and. d%u(i) > 0`` may
    use none.
    """
    used: set[str] = set()
    pending = list(parts)
    while pending:
        node = pending.pop()
        kind = kind_of(node)
        if kind in _CHOOSING or (
            kind == "Intrinsic_Function_Reference"
            and get_reference_name(node) in INQUIRIES | {"merge"}
        ):
            continue

        if kind in {"Name", "Part_Ref", "Data_Ref"}:
            access = find_known_access(analysis, routine.scope, node)
            name = get_designator(node) if kind == "Part_Ref" else node
            binding = (
                access.binding
                if access is not None
                else analysis._find_binding(routine.scope, name)
                if kind != "Data_Ref"
                else None
            )
            if binding is None or (kind == "Part_Ref" and not binding.rank):
                # It may call a function, with its arguments in parentheses.
                continue

            used.add(binding.root)
            pending += [
                list_children(part)[1]
                for part in (
                    list_reference_parts(node) if kind == "Data_Ref" else [node]
                )
                if kind_of(part) == "Part_Ref"
            ]
            continue

        pending += [item for item in list_children(node) if item is not None]
    return used
