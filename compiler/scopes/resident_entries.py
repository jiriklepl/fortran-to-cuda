"""Numerical entries for a caller-owned residency domain.

This producer deliberately has no placement or lifetime policy. It exports
source-backed numerical regions through the same extraction used by checked
source scopes. The owner retains scalar control flow, native effects and
allocation epochs. Every exported entry still goes through ordinary numerical
lowering and dependence analysis before it can execute on a device.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from copy import copy
from dataclasses import replace
from fnmatch import fnmatchcase
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Allocation,
    Assignment_Stmt,
    Call_Stmt,
    Data_Ref,
    Deallocate_Stmt,
    Intrinsic_Function_Reference,
    Name,
    Nonlabel_Do_Stmt,
    Part_Ref,
    Read_Stmt,
    Type_Declaration_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.call_bindings import resolve_original_call
from compiler.frontend.component_bindings import (
    ComponentAccess,
    array_components,
    component_access,
    declaring_type,
    member_of,
)
from compiler.frontend.source_effects import Binding, PartRecord, Routine, Scope, SourceEffects
from compiler.frontend.syntax import children_of, kind_of
from compiler.ir import CompilationError
from compiler.scopes.numerical import NUMERIC_TYPES, Parameter, resource_binding
from compiler.scopes.region_context import Summary, original_region_context
from compiler.scopes.regions import extract_region, host_only
from compiler.scopes.segments import Group, Spans, directive, grouped_nodes, is_residency_directive, statement_span

if TYPE_CHECKING:
    from concurrent.futures import Future, ProcessPoolExecutor

_INQUIRIES = {"lbound", "ubound", "size", "shape", "allocated", "associated", "present", "kind", "rank",
              "storage_size", "is_contiguous"}
_CONSTRUCT_HEADERS = {"If_Then_Stmt", "Else_If_Stmt", "Associate_Stmt", "Select_Case_Stmt"}


def _entry_groups(sequence: Sequence[Base], acknowledged: set[int]) -> Iterator[Group]:
    """Share an entry across adjacent serial nests in one control region.

    Calls, assignments, branch boundaries, OpenMP constructs and residency
    directives end the group; a nest with a directive inside it stays native.
    This only changes the numerical extraction boundary: ordinary dependence
    analysis still schedules every source pass and proves any later fusion.
    ``acknowledged`` collects the identities of the groups that directly follow
    a residency directive.
    """
    pending: list[Base] = []
    follows_directive = False

    def mark(group: Group) -> Group:
        nonlocal follows_directive
        if follows_directive:
            acknowledged.add(id(group[0] if isinstance(group, tuple) else group))
        follows_directive = False
        return group

    for group in grouped_nodes(sequence):
        if not isinstance(group, tuple) and kind_of(group) == "Comment" and directive(group) is None:
            if is_residency_directive(group):
                if pending:
                    yield mark(tuple(pending))
                    pending = []
                follows_directive = True
            continue
        if (not isinstance(group, tuple) and kind_of(group) == "Block_Nonlabel_Do_Construct"
                and not any(directive(node) is not None or is_residency_directive(node)
                            for node in walk(group) if kind_of(node) == "Comment")):
            pending.append(group)
            continue
        if pending:
            yield mark(tuple(pending))
            pending = []
        yield mark(group)
    if pending:
        yield mark(tuple(pending))


def _counted(loop: Base) -> tuple[str | None, tuple[Base, ...]]:
    """The variable and the bounds of a counted DO construct; (None, ()) for any other loop."""
    statement = next((item for item in children_of(loop) if kind_of(item) == "Nonlabel_Do_Stmt"), None)
    control = statement.items[1] if statement is not None else None
    counted = control.items[1] if control is not None and len(control.items) > 1 else None
    if not counted:
        return None, ()
    return str(counted[0]).lower(), tuple(counted[1])


def _carries(loop: Base) -> bool:
    """Whether the iterations of a loop may depend on each other through an array its body assigns.

    A cheap reading of the subscripts, to decide which loops are worth trying
    as loops the host runs around a nest; the dependence analysis has the say
    on whether a nest compiles. The iterations of a loop are apart when every
    assigned array is addressed through the loop's variable (directly or
    through scalars and inner loop bounds computed from it), and wherever the
    body names that array it has the same subscripts in those places. They may
    depend on each other when an assigned array is not addressed through the
    variable at all, as under the steps of an iteration or of time, or when it
    is named with other subscripts there, as in a sweep through planes that
    each use the one before. A body that calls procedures is not looked into.
    """
    variable, _bounds = _counted(loop)
    if variable is None or walk(loop, Call_Stmt):
        return False
    depends, grown = {variable}, True
    assignments = list(walk(loop, Assignment_Stmt))
    inner = [_counted(item) for item in walk(loop) if kind_of(item) == "Block_Nonlabel_Do_Construct" and item is not loop]

    def named(node: Base) -> set[str]:
        return {str(name).lower() for name in walk(node, Name)}

    while grown:
        grown = False
        for statement in assignments:
            target = statement.items[0]
            if kind_of(target) == "Name" and str(target).lower() not in depends and named(statement.items[2]) & depends:
                depends.add(str(target).lower())
                grown = True
        for name, bounds in inner:
            if name is not None and name not in depends and any(named(bound) & depends for bound in bounds):
                depends.add(name)
                grown = True

    def subscripts(reference: Base) -> tuple[Any, ...]:
        listed = reference.items[1]
        return tuple(children_of(listed)) if kind_of(listed) == "Section_Subscript_List" else (listed,)

    uses: dict[str, list[tuple[Any, ...]]] = {}
    for reference in walk(loop, Part_Ref):
        uses.setdefault(str(reference.items[0]).lower(), []).append(subscripts(reference))
    for statement in assignments:
        target = statement.items[0]
        if kind_of(target) != "Part_Ref":
            continue
        written = subscripts(target)
        places = [index for index, item in enumerate(written) if named(item) & depends]
        if not places:
            return True
        for other in uses[str(target.items[0]).lower()]:
            if len(other) != len(written) or any(_text(other[index]) != _text(written[index]) for index in places):
                return True
    return False


def _around_nests(loop: Base, conditional: bool = False) -> bool:
    """Whether a loop may be one that the host runs around nests, and not the outer loop of a nest.

    Either its body is more than one nest (a loop nest beside other statements
    or nests), or its body is one nest and its iterations may depend on each
    other (see ``_carries``). With ``conditional``, a nest also counts where
    it stands under the conditions of the body.
    """
    body = [item for item in children_of(loop) if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}]

    def nests(items: Iterable[Base]) -> bool:
        return any(kind_of(item) == "Block_Nonlabel_Do_Construct"
                   or conditional and kind_of(item) in {"If_Construct", "Block_Construct"} and nests(children_of(item))
                   for item in items)

    if not nests(body):
        return False
    return len(body) > 1 or _carries(loop)


def _host_stated(loop: Base) -> bool:
    """Whether the body of a loop says of itself that it is host code: ``!$fort host`` among its own statements."""
    return any(kind_of(item) == "Comment" and str(item).split() == ["!$fort", "host"] for item in children_of(loop))


def _text(node: Base) -> str:
    return " ".join(str(node).split())


# The inquiry that says whether an array with the attribute exists.
_EXISTS = {"allocatable": "allocated", "pointer": "associated", "optional": "present"}
_LEAVING = {"Return_Stmt", "Goto_Stmt", "Computed_Goto_Stmt", "Stop_Stmt", "Error_Stop_Stmt", "Exit_Stmt",
            "Cycle_Stmt"}


def _runs(analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]) -> str | None:
    """A condition under which any of the given counted loops runs at all, or None.

    Each loop has no stated step. The condition is asked before the first of
    them: a later loop's bounds can only have changed where an earlier loop
    ran. Bounds that read an array's values are not asked that early, since
    the values on the host may not be the newest. The directives of an
    OpenMP construct that holds nothing but such loops run no statement.
    """
    conditions: list[str] = []
    for loop in nodes:
        if kind_of(loop) == "Comment" and directive(loop) is not None:
            continue
        if kind_of(loop) != "Block_Nonlabel_Do_Construct":
            return None
        control = next(item for item in loop.content if kind_of(item) == "Nonlabel_Do_Stmt").items[1]
        counted = control.items[1] if control is not None and kind_of(control) == "Loop_Control" else None
        if not counted or len(counted) != 2 or len(counted[1]) != 2:
            return None
        for bound in counted[1]:
            inquired = {id(reference.items[1].items[0]) for reference in walk(bound, Intrinsic_Function_Reference)
                        if str(reference.items[0]).lower() in _INQUIRIES and reference.items[1] is not None
                        and reference.items[1].items}
            # The list of a table's element that is asked for its size: no value of an array is read for that.
            inquired |= {id(reference.items[0].items[0]) for reference in walk(bound, Data_Ref)
                         if id(reference) in inquired and kind_of(reference.items[0]) == "Part_Ref"
                         and all(kind_of(item) in {"Name", "Int_Literal_Constant"}
                                 for item in children_of(reference.items[0].items[1]))}
            for name in walk(bound, Name):
                binding = analysis._binding(routine.scope, name)
                if binding is not None and binding.rank and id(name) not in inquired:
                    return None
        lower, upper = _text(counted[1][0]), _text(counted[1][1])
        if lower.isdigit() and upper.isdigit() and int(upper) >= int(lower):
            # A loop that always runs: there is nothing to ask.
            return None
        conditions.append(f"({upper}) >= ({lower})")
    return " .or. ".join(dict.fromkeys(conditions)) or None


def _statement_form(nodes: Sequence[Base]) -> dict[str, Any]:
    """What generated host access around host statements has to know about their shape.

    ``kind`` is the kind of a single statement, ``group`` for the statements
    that open the parts of one construct, and ``statements`` for several
    whole statements. A one-line IF comes with its ``condition``, the names
    in it and its ``action``, so that the access can go inside the condition.
    ``leaves`` says that control can leave from inside (RETURN, GOTO, EXIT
    ...), past whatever follows.
    """
    several = "group" if any(kind_of(node) in _CONSTRUCT_HEADERS for node in nodes) else "statements"
    form: dict[str, Any] = {"kind": kind_of(nodes[0]) if len(nodes) == 1 else several,
            "leaves": any(kind_of(item) in _LEAVING for node in nodes for item in walk(node))}
    if form["kind"] == "If_Stmt":
        condition, action = nodes[0].items[0], nodes[0].items[1]
        form.update(condition=_text(condition), action=_text(action),
                    condition_names=sorted({str(name).lower() for name in walk(condition, Name)}))
    return form


def _structure_fields(analysis: SourceEffects, scope: Scope, node: Base | Sequence[Base]) -> dict[str, ComponentAccess]:
    """The element fields of arrays of derived type that ``node`` reads or writes, by resource."""
    fields: dict[str, ComponentAccess] = {}
    for reference in walk(node, Data_Ref):
        try:
            access = component_access(analysis, scope, reference)
        except CompilationError:
            continue
        if access is not None and "element_field" in access.binding.attributes:
            fields[access.binding.root] = access
    return fields


class _ListChosenInside(CompilationError):
    """The statements choose the list they use themselves: a loop of theirs goes from list to list."""


def _lists_as_bound(analysis: SourceEffects, routine: Routine, nodes: Sequence[Base], written: Collection[str]) -> None:
    """Refuse nests that use the list of a table's element in a way one binding of the list does not cover.

    ``table(i, j)%list`` is bound as the array it is when the entry is
    called. The nests must leave ``i`` and ``j`` as they are, or they would go
    on to another list. And the list may be an array that is also known by a
    name of its own, or the list of another element: a field that the nests
    write could be one they also use under another of these names, so where
    they use a field through a list and the same field of the same type in
    another way, they write neither.
    """
    fields = _structure_fields(analysis, routine.scope, nodes)
    lists = {resource: access for resource, access in fields.items() if "list" in access.root_binding.attributes}
    if not lists:
        return
    changed = {str(statement.items[1].items[1][0]).lower() for node in nodes for statement in walk(node, Nonlabel_Do_Stmt)
               if statement.items[1] is not None and statement.items[1].items[1] is not None}
    changed |= {str(statement.items[0]).lower() for node in nodes for statement in walk(node, Assignment_Stmt)
                if kind_of(statement.items[0]) == "Name"}
    changed |= {str(name).lower() for node in nodes for call in walk(node, Call_Stmt) for name in walk(call, Name)}
    for _resource, access in sorted(lists.items()):
        subscripts = {str(name).lower() for name in walk(access.selector.items[0].items[1], Name)}
        if subscripts & changed:
            raise _ListChosenInside("the statements change which list they use: " + access.root_binding.name)
    same: dict[tuple[str, tuple[str, ...]], set[str]] = {}
    for resource, access in fields.items():
        same.setdefault((str(access.root_binding.dtype).replace(" ", ""), access.path), set()).add(resource)
    for group in same.values():
        if len(group) > 1 and group & set(lists) and group & set(written):
            raise CompilationError("a field that the statements write may be one they use through a list: "
                                   + ", ".join(sorted(fields[resource].binding.name for resource in group)))


def _structure_objects(analysis: SourceEffects, scope: Scope, node: Base | Sequence[Base]) -> frozenset[str]:
    return frozenset(access.root_binding.root for access in _structure_fields(analysis, scope, node).values())


class _Accesses(TypedDict):
    """How a nest addresses one array: its name, its references by subscript tuple, and the tuples it assigns."""

    name: str
    tuples: dict[str, Base]
    written: set[str]


def _indirect_writes(analysis: SourceEffects, routine: Routine, loops: Sequence[Base]) -> list[dict[str, Any]]:
    """Arrays written through index values, and what a caller must check before running the nests.

    A nest such as ``a(idx(i)) = a(idx(i)) + v(i)`` is independent across
    iterations when its subscript tuple addresses a different element each
    time. That depends on the index values, so it is left to a check the
    caller makes: each requirement names the array, the DO statements around
    one subscript tuple and its subscripts, all in original source text. The
    caller checks all requirements of an array together: no two tuples, in
    any iterations of any of the nests, may address the same element. Then the
    nests are also independent of each other. An array gets requirements only
    when every nest that writes it is checkable: it is written through each of
    its subscript tuples, all of which go through index values, with no scalar
    the nest itself computes.
    """
    found: dict[str, list[dict[str, Any]]] = {}
    refused: set[str] = set()
    for loop in loops:
        computed = {str(statement.items[0]).lower() for statement in walk(loop, Assignment_Stmt)
                    if kind_of(statement.items[0]) == "Name"}
        forwarded = _forwarded(analysis, routine, loop, computed)
        accesses: dict[str, _Accesses] = {}
        for reference in walk(loop, Part_Ref):
            if kind_of(reference.parent) == "Data_Ref" and reference.parent.items[0] is reference:
                continue  # objects(i)%field: the element, not an access to a numeric array
            binding = analysis._binding(routine.scope, reference.items[0])
            if binding is None or not binding.rank or str(binding.dtype).lower().startswith("type"):
                continue
            item = accesses.setdefault(binding.root, {"name": binding.name, "tuples": {}, "written": set()})
            item["tuples"].setdefault(_text(reference.items[1]).lower(), reference)
        for statement in walk(loop, Assignment_Stmt):
            target = statement.items[0]
            binding = analysis._binding(routine.scope, target.items[0]) if kind_of(target) == "Part_Ref" else None
            if binding is not None and binding.root in accesses:
                accesses[binding.root]["written"].add(_text(target.items[1]).lower())
        for root, item in accesses.items():
            if not item["written"]:
                continue
            uses_computed = False
            by_tuple: list[tuple[Base, dict[str, str]]] = []
            for reference in item["tuples"].values():
                subscripts = children_of(reference.items[1])
                indexed: dict[str, str] = {}
                named = {str(name).lower() for part in subscripts for name in walk(part, Name)} & computed
                # A scalar set from index values at the top of the iteration stands for those values.
                uses_computed |= any(name not in forwarded or not _after(loop, forwarded[name], reference)
                                     for name in named)
                for part in (*subscripts, *(forwarded[name] .items[2] for name in named if name in forwarded)):
                    indexed.update((root_, access.binding.name)
                                   for root_, access in _structure_fields(analysis, routine.scope, part).items())
                    for inner in walk(part, Part_Ref):
                        index = analysis._binding(routine.scope, inner.items[0])
                        if (index is not None and index.rank and not str(index.dtype).lower().startswith("type")
                                and not (kind_of(inner.parent) == "Data_Ref" and inner.parent.items[0] is inner)):
                            indexed[index.root] = index.name
                by_tuple.append((reference, indexed))
            if not any(indexed for _, indexed in by_tuple) and not uses_computed:
                continue  # Subscripts of loop variables only: the ordinary dependence proof decides.
            if uses_computed or not all(indexed for _, indexed in by_tuple) or set(item["tuples"]) != item["written"]:
                # A tuple that is only read names elements the check says nothing about.
                refused.add(root)
                continue
            for reference, indexed in by_tuple:
                enclosing: list[str] = []
                node: Base | None = reference
                while node is not None:
                    if kind_of(node) == "Block_Nonlabel_Do_Construct":
                        enclosing.append(_text(next(part for part in node.content
                                                    if kind_of(part) == "Nonlabel_Do_Stmt")))
                    if node is loop:
                        break
                    node = getattr(node, "parent", None)
                requirement = {"resource": root, "array": item["name"], "loops": enclosing[::-1],
                               "indices": [_substituted(_text(part), forwarded) for part in children_of(reference.items[1])],
                               "index_resources": sorted(indexed)}
                if requirement not in found.setdefault(root, []):
                    found[root].append(requirement)
    return [requirement for root, requirements in sorted(found.items()) if root not in refused
            for requirement in requirements]


def _forwarded(analysis: SourceEffects, routine: Routine, loop: Base, computed: Collection[str]) -> dict[str, Base]:
    """Scalars that the body of ``loop`` sets once, at its top level, from values the loop does not change.

    Each maps to its assignment. The values are those of loop variables,
    constants, scalars the loop does not set and arrays it does not write,
    so the scalar is the same function of the iteration wherever the loop
    reads it after the assignment.
    """
    body = [item for item in loop.content if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}]
    written: set[str] = set()
    for statement in walk(loop, Assignment_Stmt):
        target = statement.items[0]
        while kind_of(target) in {"Part_Ref", "Data_Ref"}:
            target = target.items[0]
        binding = analysis._binding(routine.scope, target) if kind_of(target) == "Name" else None
        if binding is not None and binding.rank:
            written.add(binding.root)
    counts: dict[str, int] = {}
    for statement in walk(loop, Assignment_Stmt):
        if kind_of(statement.items[0]) == "Name":
            counts[str(statement.items[0]).lower()] = counts.get(str(statement.items[0]).lower(), 0) + 1
    found: dict[str, Base] = {}
    for statement in body:
        if kind_of(statement) != "Assignment_Stmt" or kind_of(statement.items[0]) != "Name":
            continue
        name = str(statement.items[0]).lower()
        if counts.get(name) != 1 or any(kind_of(item) in {"Call_Stmt", "Function_Reference"} for item in walk(statement)):
            continue
        others = _other_names(statement.items[2])
        names = [item for item in walk(statement.items[2], Name) if id(item) not in others]
        values = [analysis._binding(routine.scope, item) for item in names]
        if any(str(item).lower() in computed for item in names) or any(
                binding is not None and binding.rank and binding.root in written for binding in values):
            continue
        found[name] = statement
    return found


def _after(loop: Base, assignment: Base, reference: Base) -> bool:
    """Whether ``reference`` stands in a statement of the loop's body after ``assignment``."""
    node = reference
    while node is not None and getattr(node, "parent", None) is not loop:
        node = getattr(node, "parent", None)
    body = list(loop.content)
    return node is not None and any(item is assignment for item in body[:next(
        position for position, item in enumerate(body) if item is node)])


def _substituted(text: str, forwarded: Mapping[str, Base]) -> str:
    """A subscript with each forwarded scalar written as the value it was set to."""
    for name, statement in forwarded.items():
        text = re.sub(rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)", f"({_text(statement.items[2])})", text)
    return text


def _other_names(node: Base) -> set[int]:
    """The ids of the names in ``node`` that are components or argument keywords, not variables of the scope."""
    found: set[int] = set()
    for item in walk(node):
        kind = kind_of(item)
        if kind == "Data_Ref":
            found.update(id(part.items[0] if kind_of(part) == "Part_Ref" else part) for part in item.items[1:])
        elif kind == "Procedure_Designator":
            found.add(id(item.items[2]))
        elif kind in {"Actual_Arg_Spec", "Component_Spec"}:
            found.add(id(item.items[0]))
    return found


class _BoundProcedures(TypedDict):
    """What ``_bound_procedures`` finds: the specific and generic bindings by type and name, and the parents."""

    specific: dict[tuple[str, str], set[tuple[str, bool]] | None]
    generic: dict[tuple[str, str], set[str]]
    parents: dict[str, set[str]]


def _bound(analysis: SourceEffects) -> _BoundProcedures:
    """``_bound_procedures`` of an analysis, worked out once."""
    if not hasattr(analysis, "bound_procedures"):
        analysis.bound_procedures = _bound_procedures(analysis)
    return analysis.bound_procedures


def _bound_procedures(analysis: SourceEffects) -> _BoundProcedures:
    """The procedures the derived types of the sources bind, by type and binding name, and each type's parent.

    A type and a binding name map to the procedures bound under the name in
    types of that name, each with whether the object is passed as its first
    argument, or to None when one of them is not known here (bound to a
    procedure of another module, or with a PASS attribute that names another
    argument). A generic binding stands for its specific ones, which
    ``_reached`` resolves.
    """
    found: dict[tuple[str, str], set[tuple[str, bool]] | None] = {}
    generics: dict[tuple[str, str], set[str]] = {}
    parents: dict[str, set[str]] = {}
    for module, scope in analysis.modules.items():
        for definition in walk(scope.node):
            if kind_of(definition) != "Derived_Type_Def":
                continue
            header = definition.content[0]
            owner = str(header.items[1]).lower()
            extended = re.search(r"\bextends\s*\(\s*(\w+)\s*\)", str(header.items[0] or "").lower())
            if extended:
                parents.setdefault(owner, set()).add(extended[1])
            for binding in walk(definition):
                if kind_of(binding) == "Generic_Binding":
                    names = binding.items[2]
                    generics.setdefault((owner, str(binding.items[1]).lower()), set()).update(
                        str(item).lower() for item in (children_of(names) if kind_of(names) != "Name" else (names,)))
                    continue
                if kind_of(binding) != "Specific_Binding":
                    continue
                key = owner, str(binding.items[3]).lower()
                attributes = {item.split("(")[0].strip() for item in str(binding.items[1] or "").lower().split(",")}
                if "deferred" in attributes:
                    # Its implementations are the bindings of the same name in the extending types.
                    found.setdefault(key, set())
                    continue
                procedure = module + "::" + str(binding.items[4] or binding.items[3]).lower()
                known = procedure in analysis.routines or procedure in analysis.numerical_helpers
                if not known or "pass" in attributes or found.get(key, set()) is None:
                    found[key] = None
                else:
                    found.setdefault(key, set()).add((procedure, "nopass" not in attributes))
    return {"specific": found, "generic": generics, "parents": parents}


def _reached(analysis: SourceEffects, declared: str | None, name: str) -> set[tuple[str, bool]] | None:
    """What a call through the binding ``name`` of an object declared ``declared`` may reach, or None if unknown.

    The object may be of the declared type, where the binding may be inherited
    from any type it extends, or of a type that extends it and binds the name
    anew. With no declared type (the object is a component, say) every type of
    the sources counts. That is more than the call reaches and never less.
    """
    bound = _bound(analysis)
    owners = {owner for owner, _name in (*bound["specific"], *bound["generic"])}
    if declared is not None:
        family: set[str] = set()
        pending = [declared]
        while pending:
            owner = pending.pop()
            if owner not in family:
                family.add(owner)
                pending += bound["parents"].get(owner, ())
        pending = [declared]
        while pending:
            owner = pending.pop()
            children = [child for child, above in bound["parents"].items() if owner in above and child not in family]
            family.update(children)
            pending += children
        owners &= family
    targets: set[tuple[str, bool]] = set()
    names = [name]
    seen: set[str] = set()
    while names:
        current = names.pop()
        if current in seen:
            continue
        seen.add(current)
        for owner in owners:
            names += bound["generic"].get((owner, current), ())
            specific = bound["specific"].get((owner, current), set())
            if specific is None:
                return None
            targets |= specific
    return targets


def _array_uses(analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
                ) -> tuple[dict[str, Binding], set[str], set[str], set[str], set[str]]:
    """The arrays ``nodes`` name, the procedures they call, and the arrays that are used outside a call.

    A whole array that is an actual argument is the called procedure's
    business, and so is a part of one that stands in memory as an array of
    its own (see ``_whole_part``). Any other section or an expression of it is
    evaluated here, so it counts as a use, like any other mention. Asking for an array's bounds or
    allocation, or allocating it, reads none of its values. Also returns the
    arrays the statements may change (an assignment target, input, an argument
    of a procedure that does not take it INTENT(IN)) and those they deallocate.

    ``MOVE_ALLOC(from, to)`` touches no value. The allocation of ``from``
    goes on under the other name, with whatever is kept of it, so ``from``
    is no use at all; what ``to`` held before is deallocated.
    """
    arrays: dict[str, Binding] = {}
    calls: set[str] = set()
    passed: set[int] = set()
    elsewhere: set[str] = set()
    written: set[str] = set()
    released: set[str] = set()
    others: set[int] = set()
    moved: set[int] = set()

    def held_by(name: Base) -> list[Binding]:
        """The arrays that an object of derived type holds, where ``name`` names the object as a whole.

        ``call average%add(current, weight)`` hands every array of
        ``current`` on, and ``current = other`` sets them all. A name that
        only says whose component is meant, as in ``current%energy(k)``,
        names that component.
        """
        binding = analysis._binding(routine.scope, name) if id(name) not in others else None
        parent = getattr(name, "parent", None)
        if binding is None or binding.rank or _TYPE.fullmatch(str(binding.dtype).lower()) is None \
                or kind_of(parent) == "Data_Ref" and parent.items[0] is name \
                or kind_of(parent) == "Procedure_Designator":
            return []
        return array_components(analysis, routine.scope, binding, routine.scope)

    def named(node: Base) -> set[str]:
        found = (analysis._binding(routine.scope, name) for name in walk(node, Name) if id(name) not in others)
        return {binding.root for binding in found if binding is not None and binding.rank} | {
            binding.root for name in walk(node, Name) for binding in held_by(name)}

    def component(reference: Base) -> set[str]:
        """The component array that a reference such as ``flow%u(i)`` names, as a set of at most one root."""
        if kind_of(reference) != "Data_Ref":
            return set()
        try:
            access = component_access(analysis, routine.scope, reference)
        except CompilationError:
            return set()
        return {access.binding.root} if access is not None and access.binding.rank else set()

    def may_write(procedure: str | None, arguments: Base | None, first: int = 0) -> None:
        """The arrays among the actual arguments that the called procedure may change.

        ``first`` is the position of the first actual argument among the dummies: one
        where the object of a type-bound call is passed ahead of them.
        """
        callee = (analysis.routines.get(procedure) or analysis.numerical_helpers.get(procedure)
                  if procedure is not None else None)
        for position, argument in enumerate(children_of(arguments) if arguments is not None else (), first):
            keyword = str(argument.items[0]).lower() if kind_of(argument) == "Actual_Arg_Spec" else None
            value = argument.items[1] if keyword is not None else argument
            formal = None
            if callee is not None:
                formal = keyword if keyword is not None else (
                    callee.arguments[position] if position < len(callee.arguments) else None)
            binding = callee.scope.bindings.get(formal) if callee is not None and formal is not None else None
            if binding is None or binding.intent != "in":
                written.update(named(value) | component(value))

    def whole_arguments(arguments: Base | None) -> None:
        for argument in (children_of(arguments) if arguments is not None else ()):
            value = argument.items[1] if kind_of(argument) == "Actual_Arg_Spec" else argument
            if kind_of(value) == "Name":
                passed.add(id(value))
            elif kind_of(value) == "Part_Ref" and kind_of(value.items[0]) == "Name" and _whole_part(
                    analysis._binding(routine.scope, value.items[0]), value):
                passed.add(id(value.items[0]))

    for node in nodes:
        # A component or a keyword may be spelled like an array of the scope; it is not that array.
        others = _other_names(node)
        for call in walk(node, Call_Stmt):
            if str(call.items[0]).lower() == "move_alloc" and not analysis._candidates(routine.scope, call.items[0]):
                given = {(str(item.items[0]).lower() if kind_of(item) == "Actual_Arg_Spec" else ("from", "to")[place]):
                         (item.items[1] if kind_of(item) == "Actual_Arg_Spec" else item)
                         for place, item in enumerate(children_of(call.items[1])[:2])}
                if kind_of(given.get("from")) == "Name" and kind_of(given.get("to")) == "Name":
                    moved.add(id(given["from"]))
                    released.update(named(given["to"]))
                    continue
            whole_arguments(call.items[1])
            if kind_of(call.items[0]) == "Procedure_Designator":
                # Through a type-bound procedure: every procedure bound under the name, if they are known.
                targets = _reached(analysis, _object_type(analysis, routine, call.items[0].items[0]),
                                   str(call.items[0].items[2]).lower())
                if not targets:
                    calls.update(("$unresolved", "$opaque"))
                    may_write(None, call.items[1])
                for procedure, object_first in targets or ():
                    calls.add(procedure)
                    may_write(procedure, call.items[1], int(object_first))
                continue
            try:
                procedure = resolve_original_call(analysis, routine.scope, call).qualified
                calls.add(procedure)
            except CompilationError:
                procedure = None
                candidates = analysis._candidates(routine.scope, call.items[0])
                given = _given_procedures(analysis, routine, str(call.items[0]).lower())
                if given:
                    # Through a dummy procedure: each procedure that a call of this one gives it.
                    calls.update(given)
                    for item in given:
                        may_write(item, call.items[1])
                    continue
                calls.update(candidates or ("$unresolved",))
                if not candidates and _may_be_ours(analysis, routine, str(call.items[0]).lower()):
                    calls.add("$opaque")
            may_write(procedure, call.items[1])
        for reference in walk(node, Part_Ref):
            candidates = analysis._candidates(routine.scope, reference.items[0]) or ()
            if len(candidates) == 1 and candidates[0] in analysis.functions \
                    and analysis._binding(routine.scope, reference.items[0]) is None:
                calls.add(candidates[0])
                whole_arguments(reference.items[1])
                may_write(candidates[0], reference.items[1])
        for statement in walk(node, Assignment_Stmt):
            target = statement.items[0]
            written.update(component(target))
            while kind_of(target) in {"Part_Ref", "Data_Ref"}:
                target = target.items[0]
            written.update(named(target))
        for statement in walk(node, Read_Stmt):
            written.update(named(statement))
            for reference in walk(statement, Data_Ref):
                written.update(component(reference))
        for statement in walk(node, Deallocate_Stmt):
            released.update(named(statement))
        inquired = {id(reference.items[1].items[0]) for reference in walk(node, Intrinsic_Function_Reference)
                    if str(reference.items[0]).lower() in _INQUIRIES and reference.items[1] is not None
                    and reference.items[1].items}
        inquired |= {id(allocation.items[0]) for allocation in walk(node, Allocation)}
        for ref in walk(node, Data_Ref):
            if id(ref) in inquired:
                continue
            try:
                access = component_access(analysis, routine.scope, ref)
            except CompilationError:
                # ``objects%field``: the field of every element, which is the same array as that of one.
                access = _whole_field(analysis, routine, ref)
                if access is not None:
                    moved.add(id(ref.items[0]))
            if access is not None and access.binding.rank and getattr(access.root_binding, "rank", 0) == 0:
                arrays[access.binding.root] = access.binding
                elsewhere.add(access.binding.root)
            elif access is not None and "element_field" in access.binding.attributes \
                    and "list" in access.root_binding.attributes:
                # Which list it is, the statements decide as they run: see ``_through_tables``.
                continue
            elif access is not None and "element_field" in access.binding.attributes:
                # One field of the elements of an array of derived type: that field, not the whole array.
                arrays[access.binding.root] = access.binding
                elsewhere.add(access.binding.root)
                first = ref.items[0]
                moved.add(id(first.items[0] if kind_of(first) == "Part_Ref" else first))
        for name in walk(node, Name):
            binding = analysis._binding(routine.scope, name)
            if binding is not None and binding.rank and id(name) not in inquired | moved and id(name) not in others:
                arrays[binding.root] = _spelled(binding, name)
                if id(name) not in passed:
                    elsewhere.add(binding.root)
            for held in held_by(name) if id(name) not in inquired | moved else ():
                arrays.setdefault(held.root, held)
                if id(name) not in passed:
                    elsewhere.add(held.root)
        for statement in walk(node, Assignment_Stmt):
            if kind_of(statement.items[0]) == "Name":
                # An object that is assigned whole gets its arrays anew, with whatever shapes the other has.
                released.update(binding.root for binding in held_by(statement.items[0]))
    return arrays, calls, elsewhere, written & set(arrays), released & set(arrays)


def _through_tables(analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
                    ) -> tuple[list[dict[str, Any]], bool, set[int]]:
    """The fields that statements reach through an array component of an element of an array of derived type.

    ``faces(i, j)%points(k)%flux``: each element of ``faces`` has a list of
    points of its own, which a pointer associates with an array or which is
    allocated for it. Such a list is an array of derived type like any
    other, and an entry elsewhere may keep its fields on the device under the
    name of the array it is. Returns one record per such field, with the
    array, its rank, the component and whether that is associated or
    allocated; whether the statements assign one, which no hand-over of
    a single array covers; and the references themselves, by identity.
    """
    found: dict[tuple[str, str, str], dict[str, Any]] = {}
    assigned = False
    references: set[int] = set()
    for node in nodes:
        targets = {id(statement.items[0]) for statement in walk(node, Assignment_Stmt)}
        for reference in walk(node, Data_Ref):
            parts = reference.items
            if len(parts) != 3 or kind_of(parts[0]) != "Part_Ref" or kind_of(parts[0].items[0]) != "Name" \
                    or kind_of(parts[1]) != "Part_Ref" or kind_of(parts[1].items[0]) != "Name" \
                    or kind_of(parts[2]) != "Name":
                continue
            table = analysis._binding(routine.scope, parts[0].items[0])
            if table is None or not table.rank:
                continue
            component = member_of(analysis, table.declaring_scope or routine.scope, table.dtype,
                                  str(parts[1].items[0]).lower())
            if component is None or component[2] != 1 or not component[1] & {"pointer", "allocatable"}:
                continue
            field = member_of(analysis, component[3], component[0], str(parts[2]).lower())
            if field is None or field[2] or not re.match(r"(real|integer|logical|double)", field[0]):
                continue
            key = str(parts[0].items[0]).lower(), str(parts[1].items[0]).lower(), str(parts[2]).lower()
            found[key] = {"table": str(parts[0].items[0]), "rank": table.rank, "component": key[1], "field": key[2],
                          "exists": "associated" if "pointer" in component[1] else "allocated"}
            assigned = assigned or id(reference) in targets
            references.add(id(reference))
    return [found[key] for key in sorted(found)], assigned, references


_TYPE = re.compile(r"(?:type|class)\s*\(\s*(\w+)\s*\)")


def _fields_inside(analysis: SourceEffects, routine: Routine, nodes: Sequence[Base], *, through: bool) -> list[str]:
    """The fields of elements of arrays of derived type that statements reach in a way no array item records.

    ``box%points(k)%flux``, ``grid(i, j)%flux``, ``faces(i)%points(k)%normal(m)``:
    the elements stand in an array that the statements do not name as one, or
    not as a rank-one array of a name of its own. No access to one array
    covers such a reference. Each field comes as ``type%field``, for whoever
    knows which fields entries keep on the device: under whatever name an
    entry binds a field of that type, the statements may reach it. With
    ``through``, the fields reached through the lists of a table count too
    (``_through_tables``): in a procedure whose statements get no access
    generated where they stand.
    """
    found: set[str] = set()
    for node in nodes:
        covered = set[int]() if through else _through_tables(analysis, routine, (node,))[2]
        for reference in walk(node, Data_Ref):
            if id(reference) in covered:
                continue
            try:
                access = component_access(analysis, routine.scope, reference)
            except CompilationError:
                access = _whole_field(analysis, routine, reference)
            if access is not None and "element_field" in access.binding.attributes \
                    and "list" not in access.root_binding.attributes:
                # An array item says it.
                continue
            if access is not None and access.binding.rank and "element_field" not in access.binding.attributes \
                    and "list" not in access.binding.attributes:
                # So it does for an array that is a component of one object.
                continue
            found.update(name for name, _whole in _fields_reached(analysis, routine, reference))
    return sorted(found)


def _fields_reached(analysis: SourceEffects, routine: Routine, reference: Base) -> list[tuple[str, bool]]:
    """The numeric components that a reference goes through or ends in, each as ``type%component``.

    With each comes whether it is an array that one object holds
    (``flow%u``), and not a field of the elements of an array of objects
    (``points(k)%flux``). The type of an array that one object holds is the
    one that declares the component, so that a reference through an object
    of a type that extends it says the same; a field of elements goes by the
    type of the elements.
    """
    found: list[tuple[str, bool]] = []
    parts = [part.items[0] if kind_of(part) == "Part_Ref" else part for part in reference.items]
    owner = analysis._binding(routine.scope, parts[0]) if kind_of(parts[0]) == "Name" else None
    if owner is None:
        return found
    dtype, rank, scope = str(owner.dtype), owner.rank, owner.declaring_scope or routine.scope
    for part in parts[1:]:
        member = member_of(analysis, scope, dtype, str(part).lower()) if kind_of(part) == "Name" else None
        if member is None:
            break
        if (rank or member[2]) and re.match(r"(real|integer|logical|double|complex)", member[0]):
            typename = _TYPE.fullmatch(dtype.lower())
            # A field of elements goes by the type of the elements, as the entries that bind one say it.
            declared = typename[1] if rank and typename else declaring_type(analysis, scope, dtype, str(part).lower())
            if declared is not None and typename:
                found.append((f"{declared}%{str(part).lower()}", not rank))
        dtype, rank, scope = member[0], rank or member[2], member[3]
    return found


def _same_fields(analysis: SourceEffects, access: ComponentAccess) -> list[str]:
    """The fields that the field of a list may be, as the resources an entry or host code names them by.

    A list is an array that a pointer of an element of a table is
    associated with, and that may have a name of its own: any array of the
    list's type, of any procedure or module. What host code does with one of
    them it may do with the list an entry keeps.
    """
    dtype = str(access.root_binding.dtype).replace(" ", "")
    scopes = [*analysis.modules.values(), *(routine.scope for routine in analysis.routines.values()),
              *(routine.scope for routine in analysis.numerical_helpers.values())]
    return sorted({binding.root + "%" + "%".join(access.path) for scope in scopes for binding in scope.bindings.values()
                   if binding.rank and str(binding.dtype).replace(" ", "") == dtype
                   and not hasattr(binding, "component_object")})


def _whole_field(analysis: SourceEffects, routine: Routine, reference: Base) -> ComponentAccess | None:
    """What ``objects%field`` accesses, for a rank-one array of derived type and a field of its elements."""
    if len(reference.items) != 2 or any(kind_of(item) != "Name" for item in reference.items):
        return None
    binding = analysis._binding(routine.scope, reference.items[0])
    if binding is None or binding.rank != 1:
        return None
    try:
        return component_access(analysis, routine.scope, Data_Ref(f"{reference.items[0]}(1) % {reference.items[1]}"))
    except CompilationError:
        return None


def _whole_part(binding: Binding | None, reference: Base) -> bool:
    """Whether a section is a part of an array that stands in memory as an array of its own.

    All of the leading dimensions and one index in each of the others, of an
    array that is contiguous itself: one field of several, or one plane. A
    procedure is handed such a part as it is handed an array, with no copy
    made where the call stands. All of every dimension (``a(:,:,:)``) is the
    array, contiguous or not.
    """
    if binding is None or not binding.rank:
        return False
    subscripts = reference.items[1].items if kind_of(reference.items[1]) == "Section_Subscript_List" \
        else (reference.items[1],)
    whole = [kind_of(item) == "Subscript_Triplet" and all(part is None for part in item.items) for item in subscripts]
    if all(whole):
        return True
    if not binding.attributes & {"allocatable", "contiguous"} and any(
            kind_of(axis) != "Explicit_Shape_Spec" for axis in binding.shape_nodes):
        return False
    leading = whole.index(False) if False in whole else len(whole)
    return leading > 0 and not any(whole[leading:]) and not any(
        kind_of(item) == "Subscript_Triplet" for item in subscripts[leading:])


def _spelled(binding: Binding, name: Base) -> Binding:
    """The binding under the name the source gives the array here: a USE may have renamed it."""
    if binding.name.lower() == str(name).lower() or hasattr(binding, "component_object"):
        return binding
    return replace(binding, name=str(name))


def _may_be_ours(analysis: SourceEffects, routine: Routine, name: str) -> bool:
    """Whether a call that did not resolve may still reach a procedure of the sources.

    A dummy procedure may be any of them. Another name is one of them only if
    the sources define a procedure of that name; else it is an intrinsic or a
    library's, which sees no array it is not handed.
    """
    if not hasattr(analysis, "procedure_names"):
        analysis.procedure_names = {key.rsplit("::", 1)[-1] for key in (*analysis.routines, *analysis.numerical_helpers)}
    return name in routine.scope.procedure_arguments or name in analysis.procedure_names


def _given_procedures(analysis: SourceEffects, routine: Routine, name: str) -> tuple[str, ...]:
    """The procedures a dummy procedure of ``routine`` stands for: what each call of the routine gives it.

    The sources are the whole application, so the calls of a procedure are
    all in them, as long as the procedure is only ever called by its name.
    Empty where a call gives something other than the name of one procedure
    of the sources, where no call is found, or where the routine's own name
    is given to another procedure, which may then call it with anything.
    """
    if name not in routine.arguments or name not in routine.scope.procedure_arguments:
        return ()
    known = getattr(analysis, "given_procedures", None)
    if known is None:
        known = analysis.given_procedures = {}
    key = (routine.qualified, name)
    if key in known:
        return known[key]
    known[key] = ()
    position = routine.arguments.index(name)
    simple = routine.qualified.rsplit("::", 1)[-1]
    found: set[str] = set()
    for caller in {**analysis.routines, **analysis.numerical_helpers}.values():
        for call in walk(caller.execution, Call_Stmt) if caller.execution is not None else ():
            arguments = list(children_of(call.items[1])) if call.items[1] is not None else []
            if kind_of(call.items[0]) != "Name" or str(call.items[0]).lower() != simple:
                if any(kind_of(item) == "Name" and str(item).lower() == simple for item in walk(arguments)):
                    return ()
                continue
            targets = analysis._candidates(caller.scope, call.items[0])
            if routine.qualified not in targets:
                continue
            if len(targets) != 1:
                return ()
            keyword = next((item.items[1] for item in arguments
                            if kind_of(item) == "Actual_Arg_Spec" and str(item.items[0]).lower() == name), None)
            plain = [item for item in arguments if kind_of(item) != "Actual_Arg_Spec"]
            actual = keyword if keyword is not None else plain[position] if position < len(plain) else None
            given = analysis._candidates(caller.scope, actual) if kind_of(actual) == "Name" else []
            if len(given) != 1 or str(actual).lower() in caller.scope.procedure_arguments:
                return ()
            found.add(given[0])
    known[key] = tuple(sorted(found))
    return known[key]


def _table(binding: Binding, dimension: int) -> bool:
    """Whether a dimension of an array has an extent that is a constant of the program.

    Such an array is a table, of coefficients or of the directions, and a
    loop through it runs as often as the program says, not as the problem is
    large.
    """
    if dimension >= len(binding.shape_nodes) or binding.declaring_scope is None:
        return False
    axis = binding.shape_nodes[dimension]
    if kind_of(axis) != "Explicit_Shape_Spec":
        return False
    try:
        for bound in axis.items:
            if bound is not None:
                binding.declaring_scope.constant(bound)
    except CompilationError:
        return False
    return True


def _over_points(analysis: SourceEffects, routine: Routine, loop: Base) -> bool:
    """Whether a loop works on the elements of arrays: its variable is a subscript of one somewhere in it.

    A loop that is none, such as one over the three directions that calls a
    procedure for each, is a loop the host runs around what it calls. So is
    one whose variable only picks from tables (see ``_table``): the stages of
    a time step, each with its coefficients. And so is one whose variable
    picks the section of an array that a procedure is handed, such as one of
    several fields: the points are the called procedure's. A loop that goes
    from part to part of an array (see ``_over_parts``) is the host's
    whatever else its variable picks: a value kept for each part is no point.
    """
    variable = _counted(loop)[0]
    if _over_parts(analysis, routine, loop):
        return False
    for reference in walk(loop, Part_Ref):
        binding = analysis._binding(routine.scope, reference.items[0]) if kind_of(reference.items[0]) == "Name" else None
        if binding is None or not binding.rank:
            continue
        subscripts = reference.items[1].items if kind_of(reference.items[1]) == "Section_Subscript_List" \
            else (reference.items[1],)
        if any(kind_of(item) == "Subscript_Triplet" for item in subscripts) and _handed(analysis, routine, reference):
            continue
        if any(str(name).lower() == variable and not _table(binding, dimension)
               for dimension, subscript in enumerate(subscripts) for name in walk(subscript, Name)):
            return True
    return False


def _handed(analysis: SourceEffects, routine: Routine, reference: Base) -> bool:
    """Whether a reference stands as an actual argument of a CALL statement or of a function."""
    above = reference.parent
    if kind_of(above) == "Actual_Arg_Spec":
        above = above.parent
    if kind_of(above) in {"Actual_Arg_Spec_List", "Call_Stmt"}:
        return True
    if kind_of(above) == "Section_Subscript_List":
        above = above.parent
    # A function of the sources is written like an element of an array.
    return kind_of(above) == "Part_Ref" and above.items[0] is not reference and kind_of(above.items[0]) == "Name" \
        and analysis._binding(routine.scope, above.items[0]) is None


def _over_parts(analysis: SourceEffects, routine: Routine, loop: Base) -> bool:
    """Whether a loop goes from part to part of an array that the program hands on part by part.

    ``do s = 1, count`` around ``call advance(tracer(:, :, s))`` does, and so
    does one around nests that name ``tracer(i, j, s)`` and no other element
    of ``tracer``, in a procedure that hands parts of ``tracer`` on (see
    ``_fixed_sections``). The procedures that are handed a part keep it on
    the device as the array they are given. So the host runs such a loop, and
    what stands in it binds the part of each iteration: a nest that took the
    loop in would bind the whole array, and the domain would forget the
    parts.
    """
    variable = _counted(loop)[0]
    if variable is None:
        return False
    known = getattr(analysis, "loops_over_parts", None)
    if known is None:
        known = analysis.loops_over_parts = {}
    if id(loop) in known:
        return known[id(loop)][1]

    def named(node: Base) -> bool:
        return any(str(name).lower() == variable for name in walk(node, Name))

    found = False
    for reference in walk(loop, Part_Ref):
        binding = analysis._binding(routine.scope, reference.items[0]) if kind_of(reference.items[0]) == "Name" else None
        if binding is None or binding.rank < 2 or kind_of(reference.items[1]) != "Section_Subscript_List":
            continue
        subscripts = children_of(reference.items[1])
        if kind_of(subscripts[0]) == "Subscript_Triplet" and kind_of(subscripts[-1]) != "Subscript_Triplet" \
                and named(subscripts[-1]) and _whole_part(binding, reference) and _handed(analysis, routine, reference):
            found = True
            break
    if not found:
        body = tuple(item for item in children_of(loop) if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt"})
        if any(kind_of(item) == "Block_Nonlabel_Do_Construct" for node in body for item in walk(node)):
            sections = _fixed_sections(analysis, routine, body, _handed_parts(analysis, routine))
            found = any(named(children_of(references[0].items[1])[-1]) for references in sections.values())
    # The loop is kept with the answer: an identity is only its own while the object lives.
    known[id(loop)] = (loop, found)
    return found


def _object_type(analysis: SourceEffects, routine: Routine, designator: Base) -> str | None:
    """The declared type of the object a type-bound procedure is called through, or None where it is not known.

    The object is a variable, an element of one, or a component of either,
    to any depth: ``self%profiles%save`` is called through ``profiles``,
    whose type the type of ``self`` declares.
    """
    parts = list(designator.items) if kind_of(designator) == "Data_Ref" else [designator]
    parts = [part.items[0] if kind_of(part) == "Part_Ref" else part for part in parts]
    if any(kind_of(part) != "Name" for part in parts):
        return None
    declared = analysis._binding(routine.scope, parts[0])
    if declared is None:
        return None
    scope, dtype = declared.declaring_scope or routine.scope, (declared.dtype or "").replace(" ", "")
    for part in parts[1:]:
        found = re.fullmatch(r"(?:type|class)\((\w+)\)", dtype)
        member = member_of(analysis, scope, f"type({found[1]})", str(part).lower()) if found else None
        if member is None:
            return None
        dtype, scope = member[0].replace(" ", ""), member[3]
    found = re.fullmatch(r"(?:type|class)\((\w+)\)", dtype)
    return found[1] if found else None


def _called(analysis: SourceEffects, routine: Routine, call: Base) -> list[str]:
    """The procedures of the sources that a CALL statement or a function reference may reach, where known."""
    designator = call.items[0]
    if kind_of(designator) == "Procedure_Designator":
        return sorted(name for name, _first in _reached(analysis, _object_type(analysis, routine, designator.items[0]),
                                                        str(designator.items[2]).lower()) or ())
    if kind_of(designator) != "Name":
        return []
    if kind_of(call) == "Call_Stmt":
        try:
            return [resolve_original_call(analysis, routine.scope, call).qualified]
        except CompilationError:
            pass
        given = _given_procedures(analysis, routine, str(designator).lower())
        if given:
            return list(given)
    elif analysis._binding(routine.scope, designator) is not None:
        return []  # An element of an array.
    return [name for name in analysis._candidates(routine.scope, designator) if not name.startswith("$")]


def _followable(analysis: SourceEffects, name: str) -> bool:
    """Whether the statements of a procedure that selected code calls can be looked at where they stand.

    They can in a procedure of a module or inside one, with statements, that
    may call the residency domain: one that is neither PURE nor ELEMENTAL.
    """
    routine = analysis.routines.get(name)
    if routine is None or routine.execution is None or routine.source_kind == "external" or name.startswith("$"):
        return False
    heading = next(item for item in children_of(routine.scope.node)
                   if kind_of(item) in {"Subroutine_Stmt", "Function_Stmt"})
    return not re.search(r"(?i)\b(pure|elemental)\b", str(heading.items[0] or ""))


def _launching(analysis: SourceEffects, selected: Collection[str]) -> set[str]:
    """The procedures in whose calls an entry may run.

    Those are the selected procedures that hold a loop, which is what becomes
    an entry, and whatever reaches one of them by calls. Looked at is what
    the selected procedures reach by calls of procedures that could be
    followed (see ``_followable``).
    """
    calls: dict[str, set[str]] = {}
    pending = list(selected)
    while pending:
        current = pending.pop()
        if current in calls:
            continue
        calls[current] = set()
        routine = analysis.routines.get(current)
        if routine is None or routine.execution is None:
            continue
        for call in walk(routine.execution, (Call_Stmt, Part_Ref)):
            calls[current].update(name for name in _called(analysis, routine, call) if _followable(analysis, name))
        pending += calls[current]
    found = {name for name in selected if (routine := analysis.routines.get(name)) is not None
             and routine.execution is not None
             and any(kind_of(item) == "Block_Nonlabel_Do_Construct" for item in walk(routine.execution))}
    grown = True
    while grown:
        grown = False
        for name, called in calls.items():
            if name not in found and called & found:
                found.add(name)
                grown = True
    return found


def _holds_entries(analysis: SourceEffects, routine: Routine, loop: Base, launching: Collection[str],
                   nests: bool) -> bool:
    """Whether a loop is one that the host runs while entries run in it, so that its statements are looked at.

    Such a loop works on no points, and a call in it comes to an entry (see
    ``_launching``). With ``nests``, in a selected procedure, the nests of the
    loop are entries themselves (see ``_around_nests``). Any other loop is one
    piece of host code: it gets its arrays once, around all its iterations,
    and no statement in it, or in what it calls, asks again.
    """
    if _over_points(analysis, routine, loop):
        return False
    return nests and (_around_nests(loop) or _parts_of_nests(analysis, routine, loop)) or any(
        name in launching for call in walk(loop, (Call_Stmt, Part_Ref)) for name in _called(analysis, routine, call))


def _parts_of_nests(analysis: SourceEffects, routine: Routine, loop: Base) -> bool:
    """Whether a loop goes from part to part of an array (see ``_over_parts``) around loops."""
    return _over_parts(analysis, routine, loop) and any(
        kind_of(item) == "Block_Nonlabel_Do_Construct" for item in walk(loop) if item is not loop)


def _threaded(execution: Base) -> tuple[set[int], bool]:
    """The statements of a procedure that stand in its OpenMP parallel constructs, by identity.

    And whether it has an OpenMP directive outside of them: such a procedure
    is made to be called by the threads of a construct elsewhere.
    """
    inside: set[int] = set()
    orphaned = False

    def scan(sequence: Sequence[Base]) -> None:
        nonlocal orphaned
        for group in grouped_nodes(sequence):
            if isinstance(group, tuple):
                inside.update(id(item) for node in group for item in walk(node))
            elif kind_of(group) == "Comment":
                orphaned = orphaned or directive(group) is not None
            elif isinstance(getattr(group, "content", None), list):
                scan(tuple(group.content))

    scan(tuple(children_of(execution)))
    return inside, orphaned


def followed_procedures(analysis: SourceEffects, selected: Collection[str]
                        ) -> tuple[list[str], list[str], set[str]]:
    """The procedures that the selected ones reach by calls and whose statements are looked at like theirs.

    Returns them, those of them in whose calls an entry may run, and all the
    procedures of which that holds (see ``_launching``).

    A call from a selected procedure into host code used to be judged where
    it stands, by everything the called procedure may do. A procedure that
    is followed gets the access its own statements need, where they need it,
    and its calls are followed in turn; its loop nests stay on the host.

    The statements of a followed procedure ask the domain. That is worth
    its cost where the host runs between entries, and nowhere else: not once
    per point, and not in every iteration of a loop that is host code as a
    whole. One thread must run them, too. Not followed, wherever else it is
    called, is therefore what is called in a loop that holds no entries (see
    ``_holds_entries``: a loop over the elements of arrays, or one whose calls
    come to no entry), what an OpenMP parallel construct calls, a procedure
    with OpenMP directives that belong to a construct elsewhere, and whatever
    one of these calls in turn.
    """
    launching = _launching(analysis, selected)
    seen = set(selected)
    pending = list(selected)
    calls: dict[str, set[str]] = {}
    barred: set[str] = set()
    while pending:
        current = pending.pop()
        routine = analysis.routines.get(current)
        if routine is None or routine.execution is None:
            continue
        try:
            threaded, orphaned = _threaded(routine.execution)
        except CompilationError:
            threaded, orphaned = set(), True
        if orphaned:
            barred.add(current)
        entered: dict[int, bool] = {}
        for call in walk(routine.execution, (Call_Stmt, Part_Ref)):
            names = _called(analysis, routine, call)
            if not names:
                continue
            above = call.parent
            inside = id(call) in threaded
            while above is not None and above is not routine.execution and not inside:
                if kind_of(above) == "Block_Nonlabel_Do_Construct":
                    if id(above) not in entered:
                        entered[id(above)] = _holds_entries(analysis, routine, above, launching, current in selected)
                    inside = not entered[id(above)]
                above = getattr(above, "parent", None)
            for name in names:
                if inside:
                    barred.add(name)
                    continue
                calls.setdefault(current, set()).add(name)
                if name not in seen and _followable(analysis, name):
                    seen.add(name)
                    pending.append(name)
    # Of those, the ones that have to do with arrays: they name one that is not a local of their own, or
    # reach a procedure that does or that is selected. A procedure that formats a number is none of them.
    kept = set(selected)
    for name in sorted(seen - kept):
        routine = analysis.routines[name]
        try:
            arrays = _array_uses(analysis, routine, tuple(children_of(routine.execution)))[0]
        except CompilationError:
            # Not understood: the call of it is judged where it stands, as one that may do anything.
            seen.discard(name)
            continue
        if any(not root.startswith(name + "::") for root in arrays):
            kept.add(name)
    # What threads or loops without entries call, with all that this calls in turn, by whatever call.
    pending = sorted(barred)
    while pending:
        routine = analysis.routines.get(pending.pop())
        if routine is None or routine.execution is None:
            continue
        for call in walk(routine.execution, (Call_Stmt, Part_Ref)):
            for name in _called(analysis, routine, call):
                if name not in barred:
                    barred.add(name)
                    pending.append(name)
    seen -= barred - set(selected)
    kept -= barred - set(selected)
    grown = True
    while grown:
        grown = False
        for name in seen - kept:
            if calls.get(name, set()) & kept:
                kept.add(name)
                grown = True
    followed = kept - set(selected)
    return sorted(followed), sorted(followed & launching), launching


class _Outside(TypedDict):
    """An array that a host procedure touches and that is not its own (see ``_host_procedures``)."""

    binding: Binding
    host: str | None
    passed: bool
    written: bool
    released: bool


class _HostRecord(TypedDict):
    """What a procedure outside the selection does with arrays (see ``_host_procedures``)."""

    used: list[str]
    calls: list[str]
    opaque: bool
    outside: dict[str, _Outside]
    inside: list[str]


def _host_procedures(analysis: SourceEffects, selected: Collection[str]
                     ) -> tuple[Callable[[str], _HostRecord | None], dict[str, _HostRecord]]:
    """What procedures outside the selection do with arrays: a function from a name to a record, and all records.

    The function answers None for a selected procedure, which sees to its
    own arrays, and for one that is no procedure of the sources: a library
    procedure sees only what it is handed. A record has the arrays the
    procedure ``used`` other than by passing them whole, by resource; the
    procedures it ``calls``; ``opaque`` where a call of it may reach a
    procedure of the sources that is not known; and under ``outside`` the
    arrays it touches that are not its own dummies or locals, each with
    whether it is only ``passed`` whole to procedures, may be ``written`` or
    ``released``, and the ``host`` procedure it belongs to if it is no module
    array (an internal procedure sees the variables of its host). Under
    ``inside`` stand the fields it reaches in elements of arrays of derived
    type that none of these arrays stands for (``_fields_inside``).
    """
    records: dict[str, _HostRecord] = {}

    def scan(name: str) -> _HostRecord | None:
        if name in records:
            return records[name]
        routine = analysis.routines.get(name) or analysis.numerical_helpers.get(name)
        if name in selected or routine is None or routine.execution is None:
            return None
        arrays: dict[str, Binding]
        calls: set[str]
        elsewhere: set[str]
        written: set[str]
        released: set[str]
        try:
            arrays, calls, elsewhere, written, released = _array_uses(
                analysis, routine, tuple(children_of(routine.execution)))
        except CompilationError:
            arrays, calls, elsewhere, written, released = {}, {"$opaque"}, set(), set(), set()
        outside: dict[str, _Outside] = {}
        for root, binding in arrays.items():
            # An array of an object the procedure is handed is the object's: whoever hands it on names it.
            entity = root.rsplit("::", 1)[-1].split("%", 1)[0]
            own = root.startswith(name + "::") or (root.startswith("argument::") and entity in routine.arguments)
            if own:
                continue
            module = root.split("::", 1)[0]
            host = None if root.count("::") == 1 and module in analysis.modules and "%" not in root \
                else name.rsplit("::", 1)[0]
            outside[root] = {"binding": binding, "host": host, "passed": root not in elsewhere,
                             "written": root in written, "released": root in released}
        try:
            inside = _fields_inside(analysis, routine, tuple(children_of(routine.execution)), through=True)
        except CompilationError:
            inside, calls = [], calls | {"$opaque"}
        records[name] = {"used": sorted(elsewhere), "calls": sorted(calls - {"$opaque"}),
                         "opaque": "$opaque" in calls, "outside": outside, "inside": inside}
        return records[name]

    return scan, records


_CONDITIONAL = {"If_Construct", "If_Stmt", "Case_Construct", "Where_Construct", "Where_Stmt", "Forall_Construct",
                "Forall_Stmt", "Select_Type_Construct"}
_PLAIN = {"Name", "Int_Literal_Constant", "Level_2_Expr", "Level_2_Unary_Expr", "Add_Operand", "Mult_Operand",
          "Parenthesis", "Section_Subscript_List", "str", "NoneType"}


def _fixed_elements(analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]) -> dict[str, list[Base]]:
    """Elements of arrays that nests only read, at subscripts that stay the same while the nests run.

    Such an element is one value for the whole entry: the call can read it on
    the host and pass it, and the array needs no place on the device. That
    holds for an array every reference to which, in ``nodes``, is an element
    whose subscripts are made of integer constants and of scalars the nests
    do not assign, and that the nests neither assign nor pass on. The read
    moves ahead of the nests, so the element must be reached in every
    iteration (it stands under no condition, or the same element also does)
    and the array must always be there (not allocatable, a pointer or
    optional). Returns the references, grouped by array resource.
    """
    try:
        arrays, _calls, _elsewhere, written, released = _array_uses(analysis, routine, nodes)
    except CompilationError:
        return {}
    assigned: set[str | None] = set()
    for node in nodes:
        for statement in walk(node, Assignment_Stmt):
            if kind_of(statement.items[0]) == "Name":
                assigned.add(str(statement.items[0]).lower())
        for loop in walk(node):
            if kind_of(loop) == "Block_Nonlabel_Do_Construct":
                assigned.add(_counted(loop)[0])
    found: dict[str, list[Base]] = {}
    refused: set[str] = set()
    # References under a condition, and the elements that stand under none, by their text.
    guarded: dict[str, list[Base]] = {}
    reached: dict[str, set[str]] = {}
    for node in nodes:
        for reference in walk(node, Part_Ref):
            binding = analysis._binding(routine.scope, reference.items[0]) if kind_of(reference.items[0]) == "Name" else None
            if binding is None or not binding.rank:
                continue
            root = binding.root
            subscripts = reference.items[1]
            parts = list(children_of(subscripts)) if kind_of(subscripts) == "Section_Subscript_List" else [subscripts]
            fixed = len(parts) == binding.rank and all(
                kind_of(item) in _PLAIN and (kind_of(item) != "Name" or (
                    str(item).lower() not in assigned and (scalar := analysis._binding(routine.scope, item)) is not None
                    and not scalar.rank and scalar.dtype == "integer"))
                for part in parts for item in walk(part))
            above, conditional = reference.parent, False
            while above is not None and above not in nodes:
                conditional = conditional or kind_of(above) in _CONDITIONAL
                above = getattr(above, "parent", None)
            if fixed and above is not None and conditional:
                guarded.setdefault(root, []).append(reference)
            elif fixed and above is not None:
                found.setdefault(root, []).append(reference)
                reached.setdefault(root, set()).add(_text(reference).lower().replace(" ", ""))
            else:
                refused.add(root)
    for root, references in guarded.items():
        if all(_text(reference).lower().replace(" ", "") in reached.get(root, ()) for reference in references):
            found[root] += references
        else:
            refused.add(root)
    return {root: references for root, references in found.items()
            if root not in refused and root not in written and root not in released and root in arrays
            and (arrays[root].dtype, arrays[root].kind) in NUMERIC_TYPES
            and not hasattr(arrays[root], "component_object")
            and not arrays[root].attributes & {"allocatable", "pointer", "optional"}
            # Every mention of the array is one of these elements.
            and sum(1 for node in nodes for name in walk(node, Name)
                    if (seen := analysis._binding(routine.scope, name)) is not None and seen.root == root) == len(references)}


def _with(held: Any, old: Base, new: Base) -> Any:
    """What a node holds with ``new`` in place of ``old``; the same object where it does not hold ``old``.

    A node holds its parts in a tuple, and some of them in tuples and lists
    inside it: a DO statement's control holds its bounds in a list.
    """
    if held is old:
        return new
    if isinstance(held, (tuple, list)):
        parts = [_with(part, old, new) for part in held]
        if any(part is not before for part, before in zip(parts, held, strict=True)):
            return type(held)(parts)
    return held


def _as_values(analysis: SourceEffects, routine: Routine, elements: Mapping[str, Sequence[Base]]
               ) -> tuple[Callable[[], None], dict[str, str]]:
    """Put a scalar in place of each of the ``elements`` in the parse tree; returns how to undo it, and the scalars.

    The scalars are local to the procedure for as long as they stand in the
    tree: an entry exported meanwhile takes them as inputs. Each maps, by
    resource, to the element it stands for as the source writes it.
    """
    # Each parent with the attribute changed and what it held: its items, or its content.
    changes: list[tuple[Base, str, Any]] = []
    values: dict[str, str] = {}
    texts: dict[str, str] = {}
    for _root, references in sorted(elements.items()):
        for reference in references:
            text = _text(reference)
            name = texts.setdefault(text.lower().replace(" ", ""), f"fort_fixed_{len(texts) + 1}")
            binding = analysis._binding(routine.scope, reference.items[0])
            routine.scope.bindings[name] = Binding(name, routine.qualified + "::" + name, binding.dtype, binding.kind, 0)
            values[routine.qualified + "::" + name] = text
            parent, new = reference.parent, Name(name)
            new.parent = parent
            items = getattr(parent, "items", None)
            replaced = _with(items, reference, new) if isinstance(items, tuple) else items
            if replaced is not items:
                parent.items = replaced
                changes.append((parent, "items", items))
            else:
                before = list(parent.content)
                parent.content[:] = [new if item is reference else item for item in before]
                changes.append((parent, "content", before))

    def undo() -> None:
        for parent, attribute, before in reversed(changes):
            if attribute == "items":
                parent.items = before
            else:
                parent.content[:] = before
        for name in texts.values():
            routine.scope.bindings.pop(name, None)

    return undo, values


_VARYING = {"Part_Ref", "Data_Ref", "Function_Reference", "Intrinsic_Function_Reference", "Structure_Constructor",
            "Array_Constructor", "Procedure_Designator"}
# How many branches of nests are tried one by one for being what keeps the nests from the device.
_BRANCH_TRIALS = 8


class _Decided:
    """The branches of nests that scalars decide which the nests leave alone, and how to take them out."""

    _HEADERS = frozenset({"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt", "End_If_Stmt"})

    def __init__(self, analysis: SourceEffects, routine: Routine, nodes: Sequence[Base], launching: Collection[str]) -> None:
        self.analysis, self.routine, self.nodes, self.launching = analysis, routine, nodes, launching
        self.assigned: set[str | None] = set()
        for node in nodes:
            for statement in walk(node, Assignment_Stmt):
                if kind_of(statement.items[0]) == "Name":
                    self.assigned.add(str(statement.items[0]).lower())
            for loop in walk(node):
                if kind_of(loop) == "Block_Nonlabel_Do_Construct":
                    self.assigned.add(_counted(loop)[0])
            for call in walk(node, Call_Stmt):
                self.assigned.update(str(name).lower() for name in walk(call.items[1], Name))

    def fixed(self, condition: Base) -> bool:
        if any(kind_of(item) in _VARYING for item in walk(condition)):
            return False
        return all(str(name).lower() not in self.assigned
                   and (binding := self.analysis._binding(self.routine.scope, name)) is not None and not binding.rank
                   for name in walk(condition, Name))

    def branch(self, header: Base) -> tuple[Base, list[Base], str] | None:
        """What a one-line IF, or the statement that opens a part of an IF construct, decides.

        Returns the node that holds the statements, the statements, and the
        condition under which they run: a later part of a construct by its
        own condition alone, the last, without one, by none of the others
        holding. None where the grid has a say in the condition.
        """
        if kind_of(header) == "If_Stmt":
            return (header.parent, [header], _text(header.items[0])) if self.fixed(header.items[0]) else None
        owner = header.parent
        places = [index for index, item in enumerate(owner.content) if kind_of(item) in self._HEADERS]
        start = next(index for index in places if owner.content[index] is header)
        end = min(index for index in places if index > start)
        statements = owner.content[start + 1:end]
        if kind_of(header) != "Else_Stmt":
            return (owner, statements, _text(header.items[0])) if self.fixed(header.items[0]) else None
        earlier = [owner.content[index].items[0] for index in places if index < start]
        if not all(self.fixed(condition) for condition in earlier):
            return None
        return owner, statements, ".not. (" + " .or. ".join("(" + _text(condition) + ")" for condition in earlier) + ")"

    def around(self, statement: Base, top: Base) -> Base | None:
        """The statement that opens the innermost branch around a statement which fixed scalars decide."""
        below, above = statement, getattr(statement, "parent", None)
        while above is not None and below is not top:
            header = None
            if kind_of(above) == "If_Stmt" and below is above.items[1]:
                header = above
            elif kind_of(above) == "If_Construct" and kind_of(below) not in self._HEADERS:
                place = next(index for index, item in enumerate(above.content) if item is below)
                header = next(item for item in reversed(above.content[:place]) if kind_of(item) in self._HEADERS)
            if header is not None and self.branch(header) is not None:
                return header
            below, above = above, getattr(above, "parent", None)
        return None

    def comes_to_entries(self, statements: Iterable[Base]) -> bool:
        return any(name in self.launching for statement in statements for call in walk(statement, (Call_Stmt, Part_Ref))
                   for name in _called(self.analysis, self.routine, call))

    def host_only(self) -> list[Base] | None:
        """The branches around the statements that only the host can run; None where one of them has none."""
        headers: list[Base] = []
        for node in self.nodes:
            for statement in walk(node):
                if kind_of(statement) in {"Call_Stmt", "Stop_Stmt", "Error_Stop_Stmt", "Write_Stmt", "Print_Stmt"} \
                        and host_only(self.analysis, self.routine, statement):
                    header = self.around(statement, node)
                    if header is None:
                        return None
                    if not any(header is one for one in headers):
                        headers.append(header)
        return headers

    def all(self) -> list[Base]:
        """Every branch that fixed scalars decide and that holds a statement, in the order of the source."""
        found: list[Base] = []
        for node in self.nodes:
            for item in walk(node):
                if kind_of(item) == "If_Stmt" or kind_of(item) in self._HEADERS - {"End_If_Stmt"}:
                    taken = self.branch(item)
                    if taken is not None and taken[1]:
                        found.append(item)
        return found

    def take_out(self, headers: Iterable[Base]) -> tuple[Callable[[], None], list[str]]:
        """Take the branches out of the tree; returns how to undo it, and their conditions.

        A branch that calls what may come to an entry stays: the host runs
        the loop around such a call, and the entries in there.
        """
        changes: list[tuple[Base, list[Base]]] = []
        conditions: list[str] = []
        for header in headers:
            taken = self.branch(header)
            if taken is None:
                continue
            owner, statements, condition = taken
            content = getattr(owner, "content", None)
            if not isinstance(content, list) or self.comes_to_entries(statements) or not all(
                    any(item is one for item in content) for one in statements):
                continue
            changes.append((owner, list(content)))
            content[:] = [item for item in content if not any(item is one for one in statements)]
            if condition not in conditions:
                conditions.append(condition)

        def undo() -> None:
            for owner, before in reversed(changes):
                owner.content[:] = before

        return undo, conditions


def _under_conditions(analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]) -> set[str]:
    """The arrays that nests name only where a condition decides whether the statement runs.

    ``if (buoyant) w(i) = w(i) + t(i)`` names ``t`` in a statement that an IF
    guards, and so does any statement in a part of an IF construct; the
    conditions themselves are evaluated either way. Such an array may be one
    that the configuration at hand does not carry, with no element: the
    nests can run without it (see ``entry_call_block``). Returns the
    resources.
    """
    guarded: dict[str, bool] = {}
    for node in nodes:
        others = _other_names(node)
        for name in walk(node, Name):
            binding = analysis._binding(routine.scope, name) if id(name) not in others else None
            if binding is None or not binding.rank:
                continue
            under, below, above = False, name, name.parent
            while above is not None and below is not node:
                kind = kind_of(above)
                if kind == "If_Stmt":
                    under = under or below is not above.items[0]
                elif kind == "If_Construct":
                    under = under or kind_of(below) not in {"If_Then_Stmt", "Else_If_Stmt"}
                below, above = above, getattr(above, "parent", None)
            guarded[binding.root] = guarded.get(binding.root, True) and under
    return {root for root, under in guarded.items() if under}


def _handed_parts(analysis: SourceEffects, routine: Routine) -> set[str]:
    """The arrays of which a procedure, or one that contains it or that it contains, hands parts on as arrays.

    ``call advance(scalar(:, :, :, sc))`` hands one field of several on as an
    array of its own: all of every dimension but the last, and one index
    there. So does a function that is given such a part. Each array comes as
    its resource. Looked at are all the procedures that can name the same
    arrays as ``routine`` does: the module procedure it belongs to and what
    that contains.
    """
    top = routine.qualified
    while top.rsplit("::", 1)[0] in analysis.routines or top.rsplit("::", 1)[0] in analysis.numerical_helpers:
        top = top.rsplit("::", 1)[0]
    known = getattr(analysis, "handed_parts", None)
    if known is None:
        known = analysis.handed_parts = {}
    if top in known:
        return known[top]
    found: set[str] = set()
    for name, owner in {**analysis.numerical_helpers, **analysis.routines}.items():
        if (name != top and not name.startswith(top + "::")) or owner.execution is None:
            continue
        for value in walk(owner.execution, Part_Ref):
            if kind_of(value.items[0]) != "Name" or kind_of(value.items[1]) != "Section_Subscript_List":
                continue
            parts = children_of(value.items[1])
            if kind_of(parts[-1]) == "Subscript_Triplet" or not all(
                    kind_of(part) == "Subscript_Triplet" for part in parts[:-1]):
                continue
            binding = analysis._binding(owner.scope, value.items[0])
            if binding is not None and len(parts) == binding.rank and _whole_part(binding, value) \
                    and _handed(analysis, owner, value):
                found.add(binding.root)
    known[top] = found
    return found


def _stays(analysis: SourceEffects, routine: Routine, node: object, assigned: Collection[str | None]) -> bool:
    """Whether an integer expression has one value for as long as nests run.

    It is made of integer constants, of integer scalars that are none of
    ``assigned``, and of the bounds and sizes of arrays in one dimension.
    """
    kind = kind_of(node)
    if kind == "Name":
        scalar = analysis._binding(routine.scope, node)
        return str(node).lower() not in assigned and scalar is not None and not scalar.rank and scalar.dtype == "integer"
    if kind == "Intrinsic_Function_Reference":
        return _inquired(analysis, routine, node) is not None
    if kind not in _PLAIN:
        return False
    return all(_stays(analysis, routine, item, assigned) for item in getattr(node, "items", ()))


def _inquired(analysis: SourceEffects, routine: Routine, node: Base) -> tuple[Base, int] | None:
    """The array and the dimension of ``lbound(a, n)``, ``ubound(a, n)`` or ``size(a, n)``; None for anything else."""
    arguments = children_of(node.items[1]) if kind_of(node.items[1]) == "Actual_Arg_Spec_List" else ()
    if str(node.items[0]).lower() not in {"lbound", "ubound", "size"} or len(arguments) != 2 \
            or kind_of(arguments[0]) != "Name" or kind_of(arguments[1]) != "Int_Literal_Constant":
        return None
    binding = analysis._binding(routine.scope, arguments[0])
    dimension = int(str(arguments[1].items[0]))
    if binding is None or not 1 <= dimension <= binding.rank:
        return None
    return arguments[0], dimension


def _fixed_sections(analysis: SourceEffects, routine: Routine, nodes: Sequence[Base],
                    handed: Collection[str], taken: Collection[str] = ()) -> dict[str, list[Base]]:
    """References to the arrays of which nests use one part only, where the program hands their parts on as arrays.

    ``scalar_adv(i, j, k, sc)``, in nests that do not change ``sc``, names
    elements of ``scalar_adv(:, :, :, sc)``. Where the procedure, or one that
    contains it or that it contains, passes parts of that form to procedures
    (``handed``), they keep each on the device as the array they are given,
    and an entry that bound all of ``scalar_adv`` would have the domain
    forget what they keep. So the entry binds the part, where every mention
    of the array in ``nodes`` is an element of it: all end in the same last
    subscript, which has one value while the nests run (see ``_stays``,
    without the scalars that the nests assign or pass to a subroutine). The
    nests may also ask for the array's bounds and sizes: those of the part's
    dimensions are the part's, and those of the last dimension only say
    which part it is. The array is one whose parts stand in memory as arrays
    (allocatable, contiguous or of explicit shape), numeric, always there
    when it is named, and none of ``taken``. Returns by array resource the
    references, the elements first and then the names under which the
    bounds of the part are asked for.
    """
    if not handed:
        return {}
    assigned: set[str | None] = set()
    for node in nodes:
        for statement in walk(node, Assignment_Stmt):
            if kind_of(statement.items[0]) == "Name":
                assigned.add(str(statement.items[0]).lower())
        for loop in walk(node):
            if kind_of(loop) == "Block_Nonlabel_Do_Construct":
                assigned.add(_counted(loop)[0])
        for call in walk(node, Call_Stmt):
            assigned.update(str(name).lower() for name in walk(call.items[1], Name))
    found: dict[str, list[Base]] = {}
    # The names in questions about a dimension of the part, and about the last dimension.
    asked: dict[str, list[Base]] = {}
    which: dict[str, list[Base]] = {}
    refused: set[str] = set(taken)
    own = routine.qualified + "::"
    for node in nodes:
        others = _other_names(node)
        for name in walk(node, Name):
            binding = analysis._binding(routine.scope, name) if id(name) not in others else None
            if binding is None or not binding.rank:
                continue
            root, reference = binding.root, name.parent
            if (root not in handed or binding.rank < 2 or len(binding.shape_nodes) != binding.rank
                    or (binding.dtype, binding.kind) not in NUMERIC_TYPES or hasattr(binding, "component_object")
                    or binding.attributes & {"pointer", "optional", "parameter", "volatile", "asynchronous", "value"}
                    or (not binding.attributes & {"allocatable", "contiguous"}
                        and any(kind_of(axis) != "Explicit_Shape_Spec" for axis in binding.shape_nodes))
                    # Working storage of the procedure itself is each call's own.
                    or (root.startswith(own) and not binding.attributes & {"save", "allocatable", "target"})):
                refused.add(root)
                continue
            question = getattr(reference, "parent", None)
            inquired = _inquired(analysis, routine, question) \
                if kind_of(question) == "Intrinsic_Function_Reference" else None
            if inquired is not None and inquired[0] is name:
                (which if inquired[1] == binding.rank else asked).setdefault(root, []).append(name)
                continue
            subscripts = reference.items[1] if kind_of(reference) == "Part_Ref" and reference.items[0] is name else None
            parts = children_of(subscripts) if kind_of(subscripts) == "Section_Subscript_List" else ()
            if len(parts) != binding.rank or not _stays(analysis, routine, parts[-1], assigned):
                refused.add(root)
                continue
            found.setdefault(root, []).append(reference)
    sections: dict[str, list[Base]] = {}
    for root, references in found.items():
        tails = [children_of(reference.items[1])[-1] for reference in references]
        # One part of each array: all its references end in the same subscript, and what the nests ask
        # about the last dimension, they ask there.
        if root in refused or len({_text(tail).lower().replace(" ", "") for tail in tails}) != 1 or not all(
                any(above is tail for tail in tails for above in _above(name)) for name in which.get(root, ())):
            continue
        sections[root] = references + asked.get(root, [])
    return sections


def _above(node: Base) -> Iterator[Base]:
    """The nodes that a node stands in, from the nearest."""
    above = getattr(node, "parent", None)
    while above is not None:
        yield above
        above = getattr(above, "parent", None)


def _as_sections(analysis: SourceEffects, routine: Routine, parts: Mapping[str, Sequence[Base]]
                 ) -> tuple[Callable[[], None], dict[str, PartRecord]]:
    """Name an array of one dimension less in place of each of the ``parts`` in the parse tree.

    ``parts`` holds, by array, the elements and then the names under which
    the nests ask for the bounds of the part (see ``_fixed_sections``).
    Returns how to undo it, and by the resource of each such array what it
    stands for: the ``array`` as the nests name it and its ``resource``, the
    ``subscript`` of the part, and whether the array is ``allocatable``. The
    arrays are the procedure's for as long as they stand in the tree: an
    entry exported meanwhile binds them like any array that outlives a call.
    """
    changes: list[tuple[Base, Any]] = []
    names: list[str] = []
    sections: dict[str, PartRecord] = {}
    # A subscript may ask for the bounds of another of the arrays: each is read as the source writes it.
    subscripts_written = {root: _text(children_of(references[0].items[1])[-1]) for root, references in parts.items()}
    for root, references in sorted(parts.items()):
        name = f"fort_part_{len(names) + 1}"
        names.append(name)
        binding = analysis._binding(routine.scope, references[0].items[0])
        routine.scope.bindings[name] = Binding(
            name, routine.qualified + "::" + name, binding.dtype, binding.kind, binding.rank - 1, binding.intent,
            frozenset({"save"}), binding.lower_bounds[:-1], binding.lower_bound_nodes[:-1], binding.shape_nodes[:-1],
            binding.declaring_scope)
        sections[routine.qualified + "::" + name] = {
            "array": str(references[0].items[0]), "resource": root, "allocatable": "allocatable" in binding.attributes,
            "subscript": subscripts_written[root]}
        for reference in references:
            if kind_of(reference) == "Name":
                # The array in a question about a dimension of the part.
                asking, new = reference.parent, Name(name)
                new.parent = asking
                changes.append((asking, asking.items))
                asking.items = _with(asking.items, reference, new)
                continue
            subscripts = reference.items[1]
            if binding.rank == 2:
                rest = children_of(subscripts)[0]
            else:
                rest = copy(subscripts)
                rest.items = tuple(children_of(subscripts)[:-1])
            new = Name(name)
            new.parent = reference
            changes.append((reference, reference.items))
            reference.items = (new, rest)

    def undo() -> None:
        for reference, items in reversed(changes):
            reference.items = items
        for name in names:
            routine.scope.bindings.pop(name, None)

    return undo, sections


def _readable(analysis: SourceEffects, routine: Routine, parameter: Parameter) -> bool:
    """Whether a scalar input can be read wherever its nest is reached, whatever the nest then does with it.

    A scalar that only a branch of a nest uses may be undefined where no
    iteration takes the branch. Reading an undefined variable early is still
    only a load of a value nothing uses, as long as the variable is there. An
    allocatable scalar may not be; pointers and optional arguments are no
    inputs of a nest at all. A component is not looked into.
    """
    if parameter.rank or parameter.lower_bound_dimension is not None or "%" in parameter.resource:
        return False
    if parameter.resource.endswith(")"):
        # An element of a short local array whose values the entry takes one by one: it is always there.
        return True
    name = parameter.resource.rsplit("::", 1)[-1]
    binding = analysis._binding(routine.scope, name)
    if binding is None or binding.root != parameter.resource:
        try:
            binding = resource_binding(analysis, routine, parameter.resource)
        except CompilationError:
            return False
    return not binding.attributes & {"allocatable", "pointer", "optional"}


# Statements that divide the statements of one construct into branches.
_BRANCHES = frozenset({"Else_If_Stmt", "Else_Stmt", "Case_Stmt", "Type_Guard_Stmt", "Masked_Elsewhere_Stmt",
                       "Elsewhere_Stmt"})


def _leaves(nodes: Iterable[Base]) -> bool:
    """Whether an EXIT or CYCLE in the statements may go on outside them."""
    def left(node: object, loops: int) -> bool:
        kind = kind_of(node)
        if kind in {"Exit_Stmt", "Cycle_Stmt"}:
            return not loops or children_of(node)[1] is not None
        loops += kind == "Block_Nonlabel_Do_Construct" or kind == "Block_Label_Do_Construct"
        return any(left(item, loops) for item in children_of(node) if isinstance(item, Base))
    return any(left(node, 0) for node in nodes)


def _paired(allocations: Sequence[Base], deallocations: Sequence[Base]) -> bool:
    """Whether each ALLOCATE has its DEALLOCATE: later among the same statements, and reached whenever it is.

    The two stand in one list of statements, in one branch where the list
    has branches, and nothing between them leaves it. A pair is through
    before the next one begins.
    """
    if not allocations or len(allocations) != len(deallocations):
        return False
    ordered = sorted([*allocations, *deallocations], key=lambda item: statement_span(item)[0])
    for first, second in zip(ordered[::2], ordered[1::2], strict=True):
        if kind_of(first) != "Allocate_Stmt" or kind_of(second) != "Deallocate_Stmt" or first.parent is not second.parent:
            return False
        siblings = list(children_of(first.parent))
        between = siblings[next(index for index, item in enumerate(siblings) if item is first) + 1:
                           next(index for index, item in enumerate(siblings) if item is second)]
        if any(kind_of(item) in _BRANCHES for item in between) or _leaves(between):
            return False
    return True


def _temporaries(analysis: SourceEffects, routine: Routine, procedure: str) -> list[dict[str, Any]]:
    """The temporary arrays of a procedure: locals that its own statements allocate and deallocate in pairs.

    Between the two statements of a pair such an array belongs to one call,
    and its values are dead before and after. That is all the domain needs to
    know to lend storage that stays from call to call (see
    ``compiler.resident.storage.lend_storage``), which takes a pointer in
    place of the allocatable. The exchange is exact only where the array is
    used like any array: by its elements and sections, by its bounds, or
    passed whole to a procedure that takes an ordinary array. Listed are REAL
    and default INTEGER arrays of rank three, what the domain lends, each with
    the lines of its ALLOCATE and DEALLOCATE statements. A procedure with a RETURN gets
    none, nor does a temporary that an internal procedure names or that is
    used in any other way.
    """
    node = routine.scope.node
    execution = routine.execution
    if any(kind_of(item) in {"Return_Stmt", "Goto_Stmt", "Computed_Goto_Stmt"} for item in walk(execution)):
        return []
    # What the internal procedures name of this one's: not what they declare themselves.
    inner: set[str] = set()
    for part in (item for item in children_of(node) if kind_of(item) == "Internal_Subprogram_Part"):
        for internal in children_of(part):
            own = {str(entity.items[0]).lower() for statement in walk(internal, Type_Declaration_Stmt)
                   for entity in children_of(statement.items[2])}
            inner |= {str(name).lower() for name in walk(internal, Name)} - own
    candidates = {name: binding for name, binding in routine.scope.bindings.items()
                  if binding.rank == 3 and (binding.dtype, binding.kind) in {("real", 4), ("real", 8), ("integer", 4)}
                  and binding.intent is None
                  and "allocatable" in binding.attributes
                  and not binding.attributes & {"save", "pointer", "target", "optional", "parameter"}
                  and name not in routine.arguments and name not in inner}
    if not candidates:
        return []
    statements: dict[str, dict[str, list[Base]]] = {"Allocate_Stmt": {}, "Deallocate_Stmt": {}}
    allowed: set[int] = set()
    refused: set[str] = set()
    for statement in walk(execution, (Allocate_Stmt, Deallocate_Stmt)):
        kind = kind_of(statement)
        if kind == "Allocate_Stmt":
            objects = [item for item in walk(statement, Allocation)]
            named = [str(item.items[0]).lower() for item in objects]
            plain = statement.items[0] is None and statement.items[2] is None and all(
                item.items[1] is not None and len(children_of(item.items[1])) == 3 for item in objects)
        else:
            listed = statement.items[0]
            parts = [listed] if kind_of(listed) == "Name" else list(children_of(listed))
            named = [str(item).lower() for item in parts]
            plain = statement.items[1] is None and all(kind_of(item) == "Name" for item in parts)
        mine = [name for name in named if name in candidates]
        if not mine:
            continue
        # One statement allocates or deallocates temporaries only.
        if not plain or len(mine) != len(named):
            refused.update(mine)
            continue
        for name in mine:
            statements[kind].setdefault(name, []).append(statement)
        allowed.update(id(item) for item in walk(statement, Name))
    for reference in walk(execution, Part_Ref):
        allowed.add(id(reference.items[0]))
    for reference in walk(execution, Intrinsic_Function_Reference):
        if str(reference.items[0]).lower() in {"lbound", "ubound", "size", "shape"} and reference.items[1] is not None:
            allowed.update(id(item) for item in children_of(reference.items[1])[:1])
    for call in walk(execution, Call_Stmt):
        try:
            callee = resolve_original_call(analysis, routine.scope, call)
        except CompilationError:
            callee = None
        for position, argument in enumerate(children_of(call.items[1]) if call.items[1] is not None else ()):
            formal = callee.arguments[position] if callee is not None and position < len(callee.arguments) else None
            binding = callee.scope.bindings.get(formal) if callee is not None and formal is not None else None
            if kind_of(argument) == "Name" and binding is not None and binding.rank \
                    and not binding.attributes & {"allocatable", "pointer"}:
                allowed.add(id(argument))
    for name in walk(execution, Name):
        if str(name).lower() in candidates and id(name) not in allowed:
            refused.add(str(name).lower())
    found: list[dict[str, Any]] = []
    for name, binding in sorted(candidates.items()):
        allocations = statements["Allocate_Stmt"].get(name, [])
        deallocations = statements["Deallocate_Stmt"].get(name, [])
        if name in refused or not _paired(allocations, deallocations):
            continue
        found.append({"procedure": procedure, "source": str(routine.scope.path), "name": binding.name,
                      "resource": binding.root, "kind": binding.kind,
                      "allocate": [list(statement_span(item)) for item in allocations],
                      "deallocate": [list(statement_span(item)) for item in deallocations]})
    # Arrays that share a statement go together or not at all.
    kept = {item["name"].lower() for item in found}
    for kind in statements:
        for name, mine in statements[kind].items():
            partners = {other for other, theirs in statements[kind].items()
                        if any(one is another for one in mine for another in theirs)}
            if name in kept and not partners <= kept:
                kept -= partners
    return [item for item in found if item["name"].lower() in kept]


def host_statement_id(procedure: str, text: str) -> str:
    """The id of statements of a procedure that stay host code: stable while both keep their text."""
    return sha256((procedure + "\n" + text).encode()).hexdigest()[:16]


def _resolve_procedures(analysis: SourceEffects, procedures: Iterable[str] | None) -> list[str]:
    available = sorted(analysis.routines)
    if procedures is None:
        return available
    selected: list[str] = []
    seen: set[str] = set()
    for spec in procedures:
        pattern = spec.lower()
        if any(ch in pattern for ch in "*?["):
            matches = [name for name in available if fnmatchcase(name, pattern)]
            if not matches:
                raise CompilationError("Resident procedure pattern matched no routines: " + spec)
            for name in matches:
                if name not in seen:
                    seen.add(name)
                    selected.append(name)
        else:
            if pattern not in analysis.routines:
                raise CompilationError("Resident procedure is unavailable: " + spec)
            if pattern not in seen:
                seen.add(pattern)
                selected.append(pattern)
    return selected


def _alternative(outer: Sequence[tuple[int, int]]) -> dict[str, list[list[int]]]:
    """Marks what is used only where the loops of the given spans did not compile as entries."""
    return {"alternative_of": [list(span) for span in outer]} if outer else {}


def _touched(arrays: Mapping[str, Binding], written: Collection[str], released: Collection[str],
             elsewhere: Collection[str]) -> list[dict[str, Any]]:
    return [{"name": binding.name, "resource": root, "type": binding.dtype, "kind": binding.kind,
             # A field of the elements of an array of derived type stands strided through that array. An
             # array that is a component of one object stands as any array does.
             "rank": binding.rank, "field": "element_field" in binding.attributes,
             # All the code does with the array is pass it whole to procedures.
             "handed": root not in elsewhere,
             # What must hold for the array to exist when the statements start: for a field of the
             # elements of an array of derived type, of that array.
             **({"object": binding.component_object.name} if "element_field" in binding.attributes else {}),
             "exists": sorted(_EXISTS[name] for name in (
                 binding.component_object if "element_field" in binding.attributes else binding).attributes
                              if name in _EXISTS),
             "access": "release" if root in released else "write" if root in written else "read"}
            for root, binding in sorted(arrays.items())]


# The spans of the loops that exported code stands in for, outermost first (see ``_alternative``).
_Outer = tuple[tuple[int, int], ...]


class _ProcedureExport:
    """What one procedure holds: its entries, rejected nests and host statements.

    With ``splitting``, only the nests of those spans, each on its own (see
    the ``retry`` of an export).
    """

    entries: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    host_statements: list[dict[str, Any]]
    context: dict[int, Summary]

    def __init__(self, analysis: SourceEffects, directory: Path, host_procedure: Callable[[str], _HostRecord | None],
                 procedure: str, splitting: Collection[tuple[int, int]] | None = None, *, follow: bool = False,
                 launching: Collection[str] = (), asking: Collection[str] = ()) -> None:
        self.analysis, self.directory, self.host_procedure = analysis, directory, host_procedure
        self.procedure, self.routine, self.splitting = procedure, analysis.routines[procedure], splitting
        # A procedure that is followed, not selected: its nests are host code, no entries.
        self.follow = follow
        # The procedures in whose calls an entry may run (see ``_launching``).
        self.launching = launching
        # The procedures whose statements ask the domain where they stand: the selected and the followed ones.
        self.asking = asking
        self.entries, self.rejected, self.host_statements = [], [], []
        # The procedure's tree changes only for the while that _as_values passes elements as values and
        # _as_sections names parts of arrays.
        self.spans, self.context = Spans(), {}
        self.handed = _handed_parts(analysis, self.routine)
        self.scan(tuple(children_of(self.routine.execution)))

    def emit(self, nodes: Sequence[Base], sequence: Sequence[Base], outer: _Outer = (), parts: bool = True,
             without: Sequence[Base] = ()) -> None:
        """Export nests as an entry, or record why they stay with the host.

        A branch of the nests that only the host can run, and that scalars
        decide which the nests leave alone, is no part of the entry:
        ``if (viscosity <= 0) call error_stop(...)`` keeps a nest from the
        device for a case that a right run never meets. The entry is made of
        the nests without the branch and called only where its condition
        does not hold (the entry's ``unless``); where it holds, the original
        statements run. ``without`` names further such branches, by the
        statements that open them: where the nests cannot be exported, each
        is tried, since what stands in the way may be in one of them.
        """
        if self.follow:
            # Its nests are host code. Nests next to each other count one by one; an OpenMP construct, with
            # its directives, as a whole. Only a loop in which entries run is entered.
            whole = any(kind_of(node) != "Block_Nonlabel_Do_Construct" for node in nodes)
            for group in ((tuple(nodes),) if whole else tuple((node,) for node in nodes)):
                if len(group) == 1 and _holds_entries(self.analysis, self.routine, group[0], self.launching, False):
                    self.within(group[0], outer)
                else:
                    self.host(group, False, outer)
            return
        if len(nodes) > 1:
            # Nests over different arrays of derived type bind, and are skipped when empty, separately.
            objects = [_structure_objects(self.analysis, self.routine.scope, node) for node in nodes]
            if len(set(objects)) > 1:
                start = 0
                for index in range(1, len(nodes) + 1):
                    if index == len(nodes) or objects[index] != objects[start]:
                        self.emit(nodes[start:index], sequence, outer)
                        start = index
                return
            # A loop from part to part of an array is the host's (below): the nests beside it are entries
            # without it.
            apart = [kind_of(node) == "Block_Nonlabel_Do_Construct" and _parts_of_nests(self.analysis, self.routine, node)
                     for node in nodes]
            if any(apart):
                start = 0
                for index in range(1, len(nodes) + 1):
                    if index == len(nodes) or apart[index] or apart[start]:
                        self.emit(nodes[start:index], sequence, outer)
                        start = index
                return
        first = min(self.spans(node)[0] for node in nodes)
        last = max(self.spans(node)[1] for node in nodes)
        # Grouping can peel directive prefixes. Recover the actual
        # source nodes instead of supplying manufactured syntax.
        selected = tuple(node for node in sequence
                         if first <= self.spans(node)[0] and self.spans(node)[1] <= last)
        loops = [node for node in nodes if kind_of(node) == "Block_Nonlabel_Do_Construct"]
        if self.splitting is not None:
            if (first, last) in self.splitting and len(loops) > 1:
                for node in loops:
                    self.emit((node,), sequence, (*outer, (first, last)))
                return
            if not outer:
                return
        if len(nodes) == 1 and len(loops) == 1 and _parts_of_nests(self.analysis, self.routine, nodes[0]) \
                and self.descend(nodes[0], outer):
            # The host goes from part to part, and what stands in the loop binds the part of each iteration.
            return
        # Elements that are one value for the whole entry are read at the call and passed as scalars.
        fixed = _fixed_elements(self.analysis, self.routine, selected) if len(loops) == len(nodes) else {}
        # A part of an array that the program hands on as an array is bound as that array.
        sectioned = _fixed_sections(self.analysis, self.routine, selected, self.handed, fixed) \
            if parts and len(loops) == len(nodes) else {}
        undo_values, values = _as_values(self.analysis, self.routine, fixed)
        undo_sections, sections = _as_sections(self.analysis, self.routine, sectioned)
        decided = _Decided(self.analysis, self.routine, selected, self.launching)
        undo_branches, unless = decided.take_out([*(decided.host_only() or ()), *without]) \
            if len(loops) == len(nodes) else ((lambda: None), [])

        def undo() -> None:
            undo_branches()
            undo_sections()
            undo_values()

        try:
            surroundings = original_region_context(self.routine, selected, self.context)
            extracted = extract_region(self.analysis, self.routine, selected,
                                       preceding=surroundings.preceding, following=surroundings.following,
                                       cyclic_following=surroundings.cyclic_following, spans=self.spans)
            if any(binding.root in sectioned for binding in extracted.bindings):
                # A procedure that the nests call names the whole array: the entry binds it once, as that.
                undo()
                self.emit(nodes, sequence, outer, False, without)
                return
            path = extracted.write(self.directory)
            public = extracted.public()
            _lists_as_bound(self.analysis, self.routine, selected, public["written_resources"])
            records = {item["resource"]: item for item in public["resources"]}
            for resource, section in sections.items():
                if resource in records:
                    records[resource]["part"] = section
            for resource in _under_conditions(self.analysis, self.routine, selected) if len(loops) == len(nodes) else ():
                if resource in records and "part" not in records[resource]:
                    records[resource]["conditional"] = True
            # An array that one object holds as a component: host code may reach it through any object of
            # the type, by whatever way.
            for reference in (item for node in selected for item in walk(node, Data_Ref)):
                try:
                    access = component_access(self.analysis, self.routine.scope, reference)
                except CompilationError:
                    continue
                if access is not None and access.binding.root in records and access.binding.rank \
                        and "element_field" not in access.binding.attributes:
                    for name, whole in _fields_reached(self.analysis, self.routine, reference):
                        if whole:
                            records[access.binding.root]["of"] = name
            for resource, access in _structure_fields(self.analysis, self.routine.scope, selected).items():
                typename = _TYPE.fullmatch(str(access.root_binding.dtype).lower())
                if resource not in records or typename is None:
                    continue
                # What the field is a field of, for host code that reaches it in ways of its own.
                records[resource]["of"] = typename[1] + "%" + "%".join(access.path)
                if "list" in access.root_binding.attributes:
                    records[resource]["may_be"] = _same_fields(self.analysis, access)
            imports = self.unnamed(public["resources"])
            # A constant evaluated at the call is a value like any other that is always there.
            evaluated = dict(extracted.evaluated)
            readable = sorted(parameter.name for parameter in extracted.parameters
                              if parameter.resource in evaluated or _readable(self.analysis, self.routine, parameter))
        except CompilationError as error:
            undo()
            if sectioned:
                # The nests may be an entry with the arrays whole.
                self.emit(nodes, sequence, outer, False, without)
                return
            if without:
                return
            if len(loops) == len(nodes):
                # What stands in the way may be in a branch that fixed scalars decide: the nests without it.
                marks = len(self.entries), len(self.rejected), len(self.host_statements)
                for header in decided.all()[:_BRANCH_TRIALS]:
                    self.emit(nodes, sequence, outer, parts, (header,))
                    if len(self.entries) > marks[0]:
                        return
                    del self.rejected[marks[1]:]
                    del self.host_statements[marks[2]:]
            # A larger interface can expose an unsupported association
            # even when its individual source nests remain exportable.
            if len(nodes) > 1 and len(loops) == len(nodes):
                for node in nodes:
                    self.emit((node,), sequence, outer)
                return
            if len(nodes) == 1 and (_around_nests(nodes[0]) or isinstance(error, _ListChosenInside) or _holds_entries(
                    self.analysis, self.routine, nodes[0], self.launching, True)) and self.descend(nodes[0], outer):
                # Not a nest but a loop around nests, or around calls that come to entries, such as an
                # iteration, a time loop, a loop over the directions or one from list to list: the host runs
                # it, and what stands in its body is looked at in its own right.
                return
            self.rejected.append({"procedure": self.procedure, "source": str(self.routine.scope.path),
                             "first_line": first, "last_line": last,
                             "reason": str(error), **_alternative(outer), **self.host_code(nodes)})
            return
        undo()
        arrays_named = {root: str(references[0].items[0]) for root, references in fixed.items()}
        structures: list[dict[str, str]] = []
        # Variables that a USE renamed: the call names them as the nests do. An element passed as a
        # value is named as the nests write it.
        spelled = {**values, **evaluated, **{module + "::" + entity: alias for module, entity, alias in imports}}
        for node in nodes:
            for name in walk(node, Name):
                binding = self.analysis._binding(self.routine.scope, name)
                if binding is not None and _spelled(binding, name) is not binding:
                    spelled[binding.root] = str(name)
        objects = {access.root_binding.root: access.root_binding
                   for access in _structure_fields(self.analysis, self.routine.scope, nodes).values()}
        for root, binding in sorted(objects.items()):
            table = root.split("(", 1)[0]
            # A list is named through its table, as the nests write it.
            name = spelled[table] + binding.name[binding.name.index("("):] if "list" in binding.attributes \
                and table in spelled else spelled.get(root, binding.name if "list" in binding.attributes
                                                      else root.rsplit("::", 1)[-1])
            structures.append({"name": name, "resource": root,
                               # A list is there when its pointer is associated or it is allocated, and can be
                               # kept where its elements stand one after the other.
                               **({"exists": next(_EXISTS[flag] for flag in ("pointer", "allocatable")
                                                  if flag in binding.attributes)}
                                  if "list" in binding.attributes else {})})
        runs = _runs(self.analysis, self.routine, nodes)
        # A check of index values names the array and all its subscripts, and stands for the part the entry binds.
        standing = {section["resource"]: resource for resource, section in sections.items()}
        injective = [{**requirement, "resource": standing.get(requirement["resource"], requirement["resource"])}
                     for requirement in _indirect_writes(self.analysis, self.routine, loops)]
        self.entries.append({"procedure": self.procedure, "source": str(self.routine.scope.path),
                        "input_path": str(path.resolve()), **public,
                        "source_loop_spans": [list(statement_span(node)) for node in loops],
                        "structures": structures, "injective": injective,
                        # For the case that the entry does not compile and the nests stay host code.
                        "host_code": self.host_code(nodes),
                        # Where no nest has an iteration, there is nothing to bind and nothing to launch.
                        **({"runs": runs} if runs else {}),
                        # The conditions of the branches that were left to the host: the entry is not for them.
                        **({"unless": unless} if unless else {}),
                        **({"spelled": spelled} if spelled else {}),
                        **({"imports": imports} if imports else {}),
                        # Arrays whose elements the call reads on the host: their values must be there.
                        **({"observed": sorted({*(arrays_named[root] for root in fixed), *extracted.valued})}
                           if fixed or extracted.valued else {}),
                        "readable_scalars": readable,
                        **_alternative(outer)})
        if len(nodes) == 1 and _around_nests(nodes[0]):
            # Whether the loop runs its iterations independently is decided when the entry is
            # compiled. In case it does not, its body is exported as well, to be used then.
            entry = self.entries[-1]
            entry["descends"] = True
            if not self.descend(nodes[0], (*outer, (first, last))):
                del entry["descends"]

    def descend(self, loop: Base, outer: _Outer) -> bool:
        """Look at what stands in a loop in its own right, where that is worth the host's running the loop.

        It is where a nest in the loop becomes an entry, or where the loop
        calls a procedure whose statements ask the domain where they stand
        (a selected or a followed one). A loop with neither would only ask
        the domain for its arrays in every iteration, down to every point:
        it is one piece of host code. Returns False for it, with nothing
        recorded.
        """
        marks = len(self.entries), len(self.rejected), len(self.host_statements)
        self.within(loop, outer)
        if len(self.entries) > marks[0] or any(
                name in self.asking for call in walk(loop, (Call_Stmt, Part_Ref))
                for name in _called(self.analysis, self.routine, call)):
            return True
        del self.rejected[marks[1]:]
        del self.host_statements[marks[2]:]
        return False

    def within(self, loop: Base, outer: _Outer) -> None:
        statement = next(item for item in loop.content if kind_of(item) == "Nonlabel_Do_Stmt")
        self.host((statement,), False, outer)
        self.scan(tuple(item for item in children_of(loop) if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt"}),
             outer)

    def uses(self, nodes: Sequence[Base]) -> dict[str, Any]:
        """The arrays host code touches, its calls, and the arrays the host procedures it calls may reach.

        ``reached`` lists every array that such a procedure, or one it
        calls, touches without being handed it: a module array, or a
        variable of this procedure seen by its internal procedures. Each
        comes with the name it has here, with the USE that gives it a
        name here, or as ``unnameable``. Which of them count is decided
        where the selected and the kept arrays are known.
        """
        arrays, calls, elsewhere, written, released = _array_uses(self.analysis, self.routine, nodes)
        found: dict[str, Binding] = {}
        pending = sorted(calls)
        seen: set[str] = set()
        while pending:
            name = pending.pop()
            record = self.host_procedure(name) if name not in seen else None
            seen.add(name)
            if record is None:
                continue
            pending += record["calls"]
            for root, item in record["outside"].items():
                # A variable of another procedure is that procedure's business.
                if item["host"] is None or (self.procedure + "::").startswith(item["host"] + "::"):
                    found[root] = item["binding"]
        reached: list[dict[str, Any]] = []
        for root, binding in sorted(found.items()):
            entity = root.rsplit("::", 1)[-1]
            module = root.split("::", 1)[0]
            here = self.analysis._binding(self.routine.scope, entity)
            item = {"name": entity, "resource": root, "type": binding.dtype, "kind": binding.kind,
                    "rank": binding.rank, "field": False, "handed": False,
                    "exists": sorted(_EXISTS[name] for name in binding.attributes if name in _EXISTS)}
            if root in arrays:
                item["name"] = arrays[root].name
            elif here is not None and here.root == root:
                pass
            elif module in self.analysis.modules and root.count("::") == 1 and not self.procedure.startswith(module + "::") \
                    and self.analysis._exported(self.analysis.modules[module], entity):
                alias = f"fort_{module}_{entity}"
                item.update(name=alias if len(alias) <= 63 else "fort_" + sha256(root.encode()).hexdigest()[:16],
                            use=[module, entity])
            else:
                # A private array, or one a local name hides: it cannot be named here.
                item["unnameable"] = True
            reached.append(item)
        through, assigned, _references = _through_tables(self.analysis, self.routine, nodes)
        inside = _fields_inside(self.analysis, self.routine, nodes, through=False)
        return {"arrays": _touched(arrays, written, released, elsewhere), "calls": sorted(calls - {"$opaque"}),
                **({"reached": reached} if reached else {}), **({"through": through} if through else {}),
                **({"inside": inside} if inside else {}),
                **({"opaque": True} if "$opaque" in calls or assigned else {})}

    def unnamed(self, resources: Iterable[Mapping[str, Any]]) -> list[list[str]]:
        """The module variables among an entry's resources that have no name in the procedure of its nests.

        A procedure that the nests call names the variables of its own
        module, which the calling procedure need not see. Each comes as
        (module, name, a name for it here) for the USE of the block that
        calls the entry; one that its module keeps private, or that another
        name hides here, cannot be handed to an entry from here.
        """
        found: dict[str, list[str]] = {}
        for resource in resources:
            # An element that comes as a value, or a field of a list, is named through its array.
            root = re.split(r"[%(]", resource["resource"], maxsplit=1)[0]
            module, _, entity = root.partition("::")
            if "::" in entity or module not in self.analysis.modules or root in found:
                continue
            here = self.analysis._binding(self.routine.scope, entity)
            if here is not None and here.root == root or any(
                    binding.root == root for binding in self.routine.scope.bindings.values()):
                continue
            if self.procedure.startswith(module + "::") or not self.analysis._exported(self.analysis.modules[module], entity):
                raise CompilationError("a variable of a procedure the nest calls has no name here: " + root)
            alias = f"fort_{module}_{entity}"
            found[root] = [module, entity, alias if len(alias) <= 63 else "fort_" + sha256(root.encode()).hexdigest()[:16]]
        return [found[root] for root in sorted(found)]

    def host_code(self, nodes: Sequence[Base]) -> dict[str, Any]:
        """How a nest that stays on the host touches arrays, for the access it then needs; {} if unknown."""
        try:
            return {**self.uses(nodes), **_statement_form(nodes),
                    **({"runs": runs} if (runs := _runs(self.analysis, self.routine, nodes)) else {})}
        except CompilationError:
            return {}

    def host(self, nodes: Sequence[Base], acknowledged: bool, outer: _Outer = ()) -> None:
        """Record host code that touches arrays: it runs beside entries that may hold newer values."""
        if self.splitting is not None and not outer:
            return
        used = self.uses(nodes)
        if used["arrays"] or used.get("reached") or used.get("opaque") or used.get("through") or used.get("inside"):
            first = min(statement_span(node)[0] for node in nodes)
            last = max(statement_span(node)[1] for node in nodes)
            text = " ".join(" ".join(str(node).split()) for node in nodes)
            self.host_statements.append({"procedure": self.procedure, "source": str(self.routine.scope.path),
                                    "first_line": first, "last_line": last,
                                    "text": text if len(text) <= 240 else text[:237] + "...",
                                    "id": host_statement_id(self.procedure, text),
                                    **used, **_statement_form(nodes), "acknowledged": acknowledged,
                                    # The statements that open the parts of a construct take their access
                                    # before the first of them: what stands between them is not theirs.
                                    **({"opens": statement_span(nodes[0])[1]} if len(nodes) > 1 and all(
                                        kind_of(node) in _CONSTRUCT_HEADERS for node in nodes) else {}),
                                    # Loops that do not run need nothing.
                                    **({"runs": runs} if (runs := _runs(self.analysis, self.routine, nodes)) else {}),
                                    **_alternative(outer)})

    def scan(self, sequence: Sequence[Base], outer: _Outer = ()) -> None:
        follows: set[int] = set()
        for group in _entry_groups(sequence, follows):
            nodes = tuple(group) if isinstance(group, tuple) else (group,)
            carries = any(is_residency_directive(item) for node in nodes for item in walk(node)
                          if kind_of(item) == "Comment")
            if len(nodes) == 1 and kind_of(nodes[0]) in {"If_Construct", "Associate_Construct", "Block_Construct",
                                                         "Case_Construct"}:
                # The construct's own statements (its conditions, selectors) are host code as well. A
                # directive inside the construct is about what stands there, not about them.
                self.host(tuple(item for item in nodes[0].content if kind_of(item) in _CONSTRUCT_HEADERS),
                     id(nodes[0]) in follows, outer)
                self.scan(tuple(children_of(nodes[0])), outer)
            elif any(kind_of(node) == "Block_Nonlabel_Do_Construct" for node in nodes) and not carries:
                self.emit(nodes, sequence, outer)
            elif len(nodes) == 1 and kind_of(nodes[0]) == "Block_Nonlabel_Do_Construct" \
                    and _around_nests(nodes[0], conditional=True) and not _host_stated(nodes[0]):
                # A loop around nests, with directives between them or around them: the host runs it.
                self.within(nodes[0], outer)
            elif len(nodes) == 1 and kind_of(nodes[0]) in _CONSTRUCT_HEADERS:
                # A statement that opens a part of the construct being looked into: recorded with the others.
                continue
            else:
                # A nest that carries a residency directive is host code that manages its own access.
                self.host(nodes, id(nodes[0]) in follows or carries, outer)


def export_resident_entries(paths: Iterable[Path], procedures: Sequence[str] | None, directory: Path, *,
                            follow: bool = True) -> dict[str, Any]:
    """Export resident numerical entries for explicit procedures or glob patterns.

    With ``follow``, the procedures that the selected ones reach by calls are
    looked at too (see ``followed_procedures``): the result names them under
    ``followed`` (and under ``reaching`` those that reach a selected
    procedure in turn) and lists their host statements with those of the
    selected procedures, their loop nests among them.

    Besides ``entries`` and ``rejected``, the result lists ``host_statements``:
    the statements of the selected procedures that stay host code and name
    arrays, each with its span, the arrays and whether a residency directive
    directly precedes it or sits inside it (``acknowledged``). They run beside
    the entries, so each one that touches an array an entry binds needs the
    host to hold current values.

    A loop whose body holds a loop nest beside other statements, or one nest
    while its iterations may depend on each other (see ``_carries``), may be a
    nest itself, or a loop the host has to run around nests (an iteration, a
    time loop, a sweep). When it cannot be exported, its body is exported in
    its place. When
    it can, its entry is marked ``descends`` and its body is exported too:
    the entries, rejections and host statements of the body carry
    ``alternative_of``, the spans of the loops they replace, outermost first,
    and count only where none of those loops compiled as an entry (see
    ``compile_resident_entries``). An entry that such a loop shares with other
    nests is marked the same way, with each of its nests as the alternative.
    """
    # A selected procedure can be long, the more so with calls replaced by their statements; the
    # default bound on statements per procedure is sized for proofs this export does not ask for.
    # A main program is analysed as a procedure only when it, or a procedure inside it, is asked for by name.
    programs = tuple(sorted({match.group(1) for name in procedures or ()
                             if (match := re.match(r"(\$program::[a-z][a-z0-9_]*)(?:::|$)", name.lower()))}))
    analysis = SourceEffects(paths, program_roots=programs)
    analysis.element_fields = True
    # The body of a module function holds loop nests like any subroutine's.
    for name, routine in analysis.numerical_helpers.items():
        if routine.source_kind == "function" and name not in analysis.routines:
            analysis.routines[name] = routine
    # So does the body of a main program that was asked for. Its variables live as long as the run, like a
    # module's; the analysis keeps a program frame for call ownership only until it is selected here.
    for name in programs:
        routine = analysis.routines.get(name)
        if routine is not None:
            routine.issues[:] = [issue for issue in routine.issues if not issue.startswith("original program frame")]
            # A scalar of the frame is working storage of its nests like a procedure's local: nothing
            # returns to find it changed, and a later read in the frame is seen by the liveness check.
            for binding in routine.scope.bindings.values():
                if not binding.rank:
                    binding.attributes = binding.attributes - {"save"}
    directory.mkdir(parents=True, exist_ok=False)
    resolved_procedures = _resolve_procedures(analysis, procedures)
    followed, reaching, launching = followed_procedures(analysis, resolved_procedures) if follow else ([], [], set())
    temporaries: list[dict[str, Any]] = []
    host_procedure, host_procedures = _host_procedures(analysis, {*resolved_procedures, *followed})
    asking = {*resolved_procedures, *followed}
    exports: list[_ProcedureExport] = []
    for procedure in resolved_procedures:
        exports.append(_ProcedureExport(analysis, directory, host_procedure, procedure, launching=launching,
                                        asking=asking))
        temporaries += _temporaries(analysis, analysis.routines[procedure], procedure)
    exports += [_ProcedureExport(analysis, directory, host_procedure, procedure, follow=True, launching=launching,
                                 asking=asking)
                for procedure in followed]
    entries = [item for export in exports for item in export.entries]
    rejected = [item for export in exports for item in export.rejected]
    host_statements = [item for export in exports for item in export.host_statements]

    def retry(procedure: str, first: int, last: int) -> dict[str, Any]:
        """The nests of a span that was exported as one entry, each as an entry of its own."""
        export = _ProcedureExport(analysis, directory, host_procedure, procedure, splitting={(first, last)},
                                  launching=launching, asking=asking)
        return {"source_inputs": analysis.sources, "entries": export.entries, "rejected": export.rejected,
                "host_statements": export.host_statements}

    return {"version": 2, "kind": "caller_owned_resident_entries", "source_inputs": analysis.sources,
            "entries": entries, "rejected": rejected, "host_statements": host_statements, "temporaries": temporaries, "retry": retry,
            "followed": followed, "reaching": reaching,
            "forwarders": {name: {**record, "outside": {
                root: {key: value for key, value in item.items() if key != "binding"}
                for root, item in record["outside"].items()}} for name, record in sorted(host_procedures.items())}}


def pass_scalars_by_value(extracted: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """Rewrite exported entries so that the scalar inputs that can be read early are passed by VALUE.

    Those are the lower bounds of the bound arrays, which the caller evaluates
    after it binds the reached allocation, and the INTEGER and REAL scalars
    whose storage always exists (``readable_scalars`` of the export). Other
    scalar inputs keep the reference ABI, which reads one only where the
    original statements would; a nest in which only a branch reads such a
    scalar stays on the host. Returns the export with the rewritten paths.
    """
    import re
    from hashlib import sha256

    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    entries: list[dict[str, Any]] = []
    for original in extracted["entries"]:
        bounds = {parameter["name"] for parameter in original["parameters"]
                  if parameter["lower_bound_dimension"] is not None}
        source = Path(original["input_path"])
        text = source.read_text()
        values: list[str] = []
        for name in (*sorted(bounds), *original.get("readable_scalars", ())):
            pattern = (
                r"(?im)^([ \t]*(?:integer(?:\s*\([^)]+\))?|real(?:\s*\([^)]+\))?|double\s+precision"
                r"|logical(?:\s*\([^)]+\))?)"
                r"(?:(?!\bvalue\b)[^\n])*?),\s*intent\s*\(\s*in\s*\)\s*::\s*("
                + re.escape(name)
                + r")\s*$"
            )
            if re.search(rf"(?im)^[ \t]*[^\n]*\bvalue\b[^\n]*::\s*{re.escape(name)}\s*$", text):
                values.append(name)
                continue
            text, count = re.subn(pattern, r"\1, value, intent(in) :: \2", text)
            if count == 1:
                values.append(name)
            elif name in bounds:
                raise CompilationError("Unexpected resident scalar declaration: " + name)
        path = directory / source.name
        path.write_text(text)
        entries.append({**original, "input_path": str(path), "value_inputs": values,
                        "original_numerical_input": {"path": str(source.resolve()),
                                                     "sha256": sha256(source.read_bytes()).hexdigest()}})
    return {**extracted, "entries": entries}


def compile_resident_entry(source: str, entry: str, directory: Path, *, host_threads: int = 4,
                           injective: tuple[str, ...] = ()) -> dict[str, Any]:
    """Compile one entry for forced device placement and write its sources.

    The directory receives the entry's sources, the runtime headers they
    include and ``compiler-report.json``. Returns that report; its ``scoped``
    member is what a caller needs to bind arguments and call the entry.
    """
    import json

    from compiler.driver.kernel_entry import (
        compile_kernel_entry,
        kernel_entry_outputs,
        kernel_entry_report,
        write_kernel_entry,
    )
    from compiler.driver.options import CompilerOptions
    from compiler.offload.config import OffloadConfig

    try:
        config = OffloadConfig(host_threads)
    except ValueError as error:
        raise CompilationError(str(error)) from error
    options = CompilerOptions(opt_level=1, injective_arrays=injective)
    _function, plan, sources = compile_kernel_entry(Path(source).resolve(), entry, options=options,
                                                    offload_config=config, common_header="runtime.hpp")
    outputs = kernel_entry_outputs(sources, common_header="runtime.hpp")
    report = kernel_entry_report(entry, plan, sources, outputs)
    directory = write_kernel_entry(outputs, directory)
    (directory / "compiler-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


# What compiling one entry takes: its source, entry, directory, host threads and injective arrays.
_Job = tuple[str, str, Path, int, tuple[str, ...]]
# What came of it: the report and None, or None and why the entry does not compile.
_Outcome = tuple[dict[str, Any] | None, str | None]


def _attempt(arguments: _Job) -> _Outcome:
    """Compile one entry: its report and None, or None and why it does not compile."""
    source, entry, directory, host_threads, injective = arguments
    try:
        return compile_resident_entry(source, entry, directory, host_threads=host_threads, injective=injective), None
    except CompilationError as error:
        return None, str(error)


def compiling_pool(jobs: int) -> ProcessPoolExecutor | None:
    """A pool of ``jobs`` processes that compile entries, for ``compile_resident_entries``; None for one job."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if jobs <= 1:
        return None
    context = get_context("forkserver")
    context.set_forkserver_preload([__name__])
    return ProcessPoolExecutor(jobs, mp_context=context)


class _Attempts:
    """Entries compiled ahead of the loop that decides which of them are used, by the processes of ``pool``.

    Without a pool an entry is compiled when its result is asked for. With one,
    each entry that may be asked for is compiled as soon as it is known; the
    directories of those that are not asked for in the end are removed, so the
    output is the same either way.
    """

    started: dict[_Job, Future[_Outcome]]
    used: set[Path]

    def __init__(self, pool: ProcessPoolExecutor | None) -> None:
        self.pool = pool
        self.started, self.used = {}, set()

    def start(self, arguments: _Job) -> None:
        # Two attempts that would write one directory are not made at once.
        if self.pool is not None and not any(arguments[2] == other[2] for other in self.started):
            self.started[arguments] = self.pool.submit(_attempt, arguments)

    def result(self, arguments: _Job) -> _Outcome:
        self.used.add(arguments[2])
        future = self.started.get(arguments)
        if future is not None:
            return future.result()
        for other, running in self.started.items():
            if other[2] == arguments[2]:
                running.result()
        return _attempt(arguments)

    def close(self) -> None:
        import shutil

        for arguments, future in self.started.items():
            if arguments[2] not in self.used:
                if not future.cancel():
                    future.exception()
                shutil.rmtree(arguments[2], ignore_errors=True)


def compile_resident_entries(extracted: Mapping[str, Any], directory: Path, *, host_threads: int = 4,
                             expand: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
                             pool: ProcessPoolExecutor | None = None) -> dict[str, Any]:
    """Compile every exported entry; keep those whose regions all run on the device.

    An entry that the compiler rejects, or that would leave a region on the
    host, joins the export's rejections with its source span, so the caller
    keeps that span native. For a span marked ``descends`` (a loop the host
    may run around nests, or nests that share an entry with one) the entries
    exported for what it holds are compiled in its place, and they are kept
    when at least one of them compiles: the span is then listed under
    ``descended``, and the host statements of a loop's body under
    ``host_statements``. When none compiles the span is rejected as a whole,
    which hands its arrays to the host once instead of once per iteration; its
    record says under ``inside`` why what it holds did not compile either.
    Nests that share an entry which does not compile are tried one by one in
    the same way: ``expand(region)`` exports them when that happens (see the
    ``retry`` of an export), and returns their entries, rejections and host
    statements. Writes and returns ``device-entries.json``. With a ``pool``
    (see ``compiling_pool``), its processes compile entries at the same time.
    """
    import json

    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    entries: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    # The spans that did not compile as entries but hold others, with their rejection and host code.
    tried: dict[tuple[str, int, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    pending: list[dict[str, Any]] = list(extracted["entries"])
    expanded: dict[str, list[dict[str, Any]]] = {"rejected": [], "host_statements": []}

    def counts(item: Mapping[str, Any], opened: Collection[tuple[str, int, int]]) -> bool:
        """Not an alternative, or one of spans that all turned out not to be entries."""
        return all((item["procedure"], *span) in opened for span in item.get("alternative_of", ()))

    def attempt(region: Mapping[str, Any]) -> _Job:
        """What compiling a region's entry takes: its source, entry, directory, threads and injective arrays."""
        checked = {requirement["resource"] for requirement in region.get("injective", ())}
        return (region["input_path"], region["entry"], directory / region["source_identity"][:16], host_threads,
                tuple(parameter["name"] for parameter in region["parameters"]
                      if parameter["rank"] and parameter["resource"] in checked))

    attempts = _Attempts(pool)
    try:
        for region in pending:
            attempts.start(attempt(region))
        while pending:
            region = pending.pop(0)
            if not counts(region, tried):
                continue
            arguments = attempt(region)
            target = arguments[2]
            span = {"procedure": region["procedure"], "source": region["source"], "first_line": region["first_line"],
                    "last_line": region["last_line"], **{key: region[key] for key in ("alternative_of",) if key in region}}
            report, reason = attempts.result(arguments)
            failure: dict[str, Any] | None
            if reason is not None:
                failure = {"reason": reason}
            else:
                unavailable = [item for item in report["scoped"]["region_execution"] if not item["gpu_available"]]
                failure = {"reason": "Resident GPU entry contains native-only regions",
                           "regions": unavailable} if unavailable else None
            if failure is None:
                entries.append({"region": region, "directory": str(target), "entry": report["scoped"]})
            elif region.get("descends"):
                # The host may run this loop; what its body holds was exported for this case.
                tried[span["procedure"], span["first_line"], span["last_line"]] = (
                    {**span, **failure}, region.get("host_code", {}))
            elif expand is not None and len(region["source_loop_spans"]) > 1:
                # One nest may be all that stands in the way of the others: each is exported on its own now.
                more = expand(region)
                tried[span["procedure"], span["first_line"], span["last_line"]] = (
                    {**span, **failure}, region.get("host_code", {}))
                pending[:0] = more["entries"]
                for item in more["entries"]:
                    attempts.start(attempt(item))
                for key in expanded:
                    expanded[key] += more[key]
            else:
                rejected.append({**span, **failure, **region.get("host_code", {})})
    finally:
        attempts.close()
    # A span is worth opening when an entry compiled somewhere inside it.
    fruitful = {(item["region"]["procedure"], *span) for item in entries
                for span in item["region"].get("alternative_of", ())}
    opened = {key for key in tried if key in fruitful}
    failed = [*extracted["rejected"], *expanded["rejected"], *rejected]

    def inside(key: tuple[str, int, int]) -> list[str]:
        """Why what a span holds did not compile either, for the report."""
        return sorted({": ".join([item["reason"], *(region["reason"] for region in item.get("regions", ())
                                                    if region.get("reason"))])
                       for item in (*failed, *(record for record, _code in tried.values()))
                       if item["procedure"] == key[0] and list(key[1:]) in item.get("alternative_of", ())})

    rejected = [item for item in failed if counts(item, opened)]
    rejected += [{**record, **code, "inside": inside(key)} for key, (record, code) in tried.items()
                 if key not in opened and counts(record, opened)]
    rejected.sort(key=lambda item: (item["source"], item["first_line"], item["last_line"]))
    descended = [{name: value for name, value in record.items() if name != "alternative_of"}
                 for key, (record, _code) in tried.items() if key in opened]
    record = {"version": 1, "kind": "resident_device_entries", "source_inputs": extracted["source_inputs"],
              "entries": entries, "rejected": rejected, "descended": descended,
              "host_statements": [item for item in (*extracted.get("host_statements", ()), *expanded["host_statements"])
                                  if item.get("alternative_of") and counts(item, opened)]}
    (directory / "device-entries.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
