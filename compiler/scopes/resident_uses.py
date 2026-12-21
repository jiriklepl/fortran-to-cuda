"""
What statements do with arrays: which they name, read, change, release and hand
to routines.

The export asks this of nests, to bind what an entry needs, and of host
statements, to say which arrays the host must hold current values of.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple, TypedDict

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Assignment_Stmt,
    Call_Stmt,
    Data_Ref,
    Deallocate_Stmt,
    Function_Reference,
    Name,
    Part_Ref,
    Read_Stmt,
    Structure_Constructor,
    Type_Declaration_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import pair_actuals
from compiler.frontend.call_bindings import find_called_procedure
from compiler.frontend.component_bindings import (
    ComponentAccess,
    Member,
    find_declaring_type,
    find_member,
    find_source_scope,
    list_array_components,
)
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    find_parent_begun_by,
    find_parent_of_kind,
    find_part,
    get_argument_list,
    get_assignment_target,
    get_designator,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_children,
    list_names_given_values,
    list_reference_parts,
)
from compiler.ir import CompilationError
from compiler.resident.callees import (
    INTRINSIC_ROUTINES,
    names_declared_intrinsic,
)
from compiler.scopes.associate_names import (
    find_leading_name,
    find_stand_in,
)
from compiler.scopes.helper_closure import is_intrinsic_shadowed
from compiler.scopes.numerical import find_known_access
from compiler.scopes.resident_calls import (
    bind_actuals,
    find_bound_targets,
    find_first_dummy,
    find_object_type,
    find_routine,
    list_assigning_routines,
    list_given_routines,
    list_scope_nodes,
    list_writable_actuals,
    may_be_ours,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_parts import is_one_index, is_whole_part
from compiler.scopes.resident_records import (
    ArrayItem,
    StatementForm,
    TableField,
)
from compiler.scopes.resident_syntax import (
    CONSTRUCT_HEADERS,
    DERIVED_TYPE,
    DO_STATEMENT,
    EXISTS,
    FUNCTION_NAMES,
    LEAVING,
    OPAQUE,
    REENTRANT,
    UNRESOLVED,
    collect_allocation_shapes,
    collect_assigned_names,
    collect_inquired_arguments,
    collect_other_names,
    collect_pointer_objects,
    list_allocated_objects,
    list_subscripts_of,
    write_text_of,
)

# The types of a field of elements that statements reach through the lists of a
# table.
_LIST_FIELD = re.compile(r"(real|integer|logical|double)")

# The types of a numeric component.
_NUMERIC_COMPONENT = re.compile(r"(real|integer|logical|double|complex)")


def _takes_sections(dummy: Binding) -> bool:
    """
    Tell whether a dummy argument takes an array section where it stands.

    It does when it is of assumed shape, such as ``real :: a(:, :)``, and need
    not be contiguous: it is not declared CONTIGUOUS, POINTER or ALLOCATABLE.
    """
    return (
        bool(dummy.rank)
        and not dummy.attributes & {"contiguous", "pointer", "allocatable"}
        and all(
            kind_of(axis) == "Assumed_Shape_Spec" for axis in dummy.shape_nodes
        )
    )


def _is_section_in_place(
    analysis: SourceEffects, scope: Scope, reference: Base
) -> bool:
    """
    Tell whether a reference is a section that stands in memory as it is.

    Its subscripts are triplets and single indices only, as in ``a(2:n, k)``. A
    vector subscript, as in ``a(cells, k)``, makes a copy.
    """
    subscripts = list_subscripts_of(reference)
    return any(
        kind_of(item) == "Subscript_Triplet" for item in subscripts
    ) and all(
        kind_of(item) == "Subscript_Triplet"
        or is_one_index(analysis, scope, item)
        for item in subscripts
    )


def build_statement_form(nodes: Sequence[Base]) -> StatementForm:
    """
    Build the record of the shape of host statements.

    Generated host access around the statements has to know it. ``kind`` is the
    kind of a single statement, ``group`` for the statements that open the parts
    of one construct, and ``statements`` for several whole statements. A
    one-line IF comes with its ``condition``, the names in it and its
    ``action``, so that the access can go inside the condition. ``leaves`` says
    that control can leave from inside (RETURN, GOTO, EXIT ...), past whatever
    follows.

    For ``if (n > 0) return``:

        {
            "kind": "If_Stmt",
            "leaves": True,
            "condition": "n > 0",
            "action": "RETURN",
            "condition_names": ["n"],
        }
    """
    several = (
        "group"
        if any(kind_of(node) in CONSTRUCT_HEADERS for node in nodes)
        else "statements"
    )
    form: StatementForm = {
        "kind": kind_of(nodes[0]) if len(nodes) == 1 else several,
        "leaves": any(
            kind_of(item) in LEAVING for node in nodes for item in walk(node)
        ),
    }
    if form["kind"] == "If_Stmt":
        condition, action = nodes[0].items[0], nodes[0].items[1]
        form.update(
            condition=write_text_of(condition),
            action=write_text_of(action),
            condition_names=sorted(
                {str(name).lower() for name in walk(condition, Name)}
            ),
        )
    return form


def collect_structure_fields(
    analysis: SourceEffects, scope: Scope, node: Base | Sequence[Base]
) -> dict[str, ComponentAccess]:
    """
    Collect the element fields that ``node`` reads or writes, by resource.

    An element field is a component of the elements of an array of derived type,
    such as ``flux`` in ``points(k)%flux``.
    """
    fields: dict[str, ComponentAccess] = {}
    for reference in walk(node, Data_Ref):
        access = find_known_access(analysis, scope, reference)
        if access is not None and "element_field" in access.binding.attributes:
            fields[access.binding.root] = access
    return fields


class ListChosenInside(CompilationError):
    """
    The statements choose the list they use themselves: a loop of theirs goes
    from list to list.
    """


def check_lists_as_bound(
    fields: Mapping[str, ComponentAccess],
    nodes: Sequence[Base],
    written: Collection[str],
) -> None:
    """
    Check that one binding covers each list of a table's element the nests use.

    ``fields`` are the element fields that the nests ``nodes`` use
    (``collect_structure_fields``), and ``written`` the resources they write.
    ``table(i, j)%list`` is bound as the array it is when the entry is called.
    The nests must leave ``i`` and ``j`` as they are, or they would go on to
    another list: ``ListChosenInside`` is raised where they do not. And the list
    may be an array that is also known by a name of its own, or the list of
    another element: a field that the nests write could be one they also use
    under another of these names, so where they use a field through a list and
    the same field of the same type in another way, they write neither. A
    ``CompilationError`` is raised where they write one.
    """
    lists = {
        resource: access
        for resource, access in fields.items()
        if "list" in access.root_binding.attributes
    }
    if not lists:
        return

    # What the nests may change: the variables of their loops, the names they
    # assign, and every name in a CALL statement.
    changed = collect_assigned_names(
        nodes,
        loops=DO_STATEMENT,
        passed=lambda call: (str(name).lower() for name in walk(call, Name)),
    )

    for _resource, access in sorted(lists.items()):
        subscripts = {
            str(name).lower()
            for name in walk(access.selector.items[0].items[1], Name)
        }
        if subscripts & changed:
            raise ListChosenInside(
                "the statements change which list they use: "
                + access.root_binding.name
            )

    # The fields that may be one field: those of one type and one path.
    same: dict[tuple[str, tuple[str, ...]], set[str]] = {}
    for resource, access in fields.items():
        same.setdefault(
            (str(access.root_binding.dtype).replace(" ", ""), access.path),
            set(),
        ).add(resource)

    for group in same.values():
        if len(group) > 1 and group & set(lists) and group & set(written):
            raise CompilationError(
                "a field that the statements write may be one they use through a list: "
                + ", ".join(
                    sorted(fields[resource].binding.name for resource in group)
                )
            )


class ArrayUses(NamedTuple):
    """What statements do with arrays (see ``collect_array_uses``)."""

    # The arrays the statements name, by resource, each under the name the
    # source gives it there.
    arrays: dict[str, Binding]

    # The routines they call; ``OPAQUE`` and ``UNRESOLVED`` stand among them for
    # what is not known.
    calls: set[str]

    # The arrays that are used outside a call: other than as a whole array
    # handed to a routine.
    elsewhere: set[str]

    # The arrays the statements may change, and those they deallocate.
    written: set[str]
    released: set[str]

    # The arrays handed to a routine as a section that a dummy of assumed shape
    # takes where it stands: only a routine with entries sees to such a part (a
    # followed one asks for its dummy, which is no array it keeps).
    sections: set[str]

    # The arrays that the statements name by an associate name of the whole
    # array, by resource: the name of the array the associate name stands for,
    # as its selector writes it.
    # Whether the array exists is asked of that name (``ArrayItem.object``):
    # an associate name is no ALLOCATABLE or POINTER array.
    objects: dict[str, str]

    # The pointers that the statements write through, by resource: assignment
    # targets and input items (see ``may_point_at_kept``).
    through: set[str]

    # The pointers that can be asked where they point, by resource (see
    # ``is_askable_pointer``).
    pointers: set[str]


class _ArrayUses:
    """
    The uses of arrays in statements of one routine, gathered statement by
    statement.
    """

    def __init__(self, facts: ExportFacts, routine: Routine) -> None:
        self.facts, self.analysis, self.routine = facts, facts.analysis, routine
        self.arrays: dict[str, Binding] = {}
        self.calls: set[str] = set()
        self.elsewhere: set[str] = set()
        self.written: set[str] = set()
        self.released: set[str] = set()

        # The names that are whole arrays handed to a routine, by identity.
        self.passed: set[int] = set()

        # Of those, the names of arrays handed as sections (see
        # ``note_whole_arguments``).
        self.sectioned: set[int] = set()

        # The resources of the arrays handed as sections.
        self.sections: set[str] = set()

        # See ``ArrayUses``.
        self.objects: dict[str, str] = {}
        self.through: set[str] = set()

        # The names of the statement at hand that are components or keywords: a
        # component or a keyword may be written like an array of the scope; it
        # is not that array.
        self.others: set[int] = set()

        # The names that are no use of the array they name, by identity.
        self.moved: set[int] = set()

    def find_binding(self, name: Base) -> Binding | None:
        """
        Find what a name of the routine stands for.

        An associate name stands for what its selector names, under the name
        the selector gives it (see ``associate_names.find_stand_in``): the array
        of an element or a section, an array component, or an element field.
        It does so also where a variable of the routine has its name. None for
        a name that the routine does not know.
        """
        stand_in = (
            find_stand_in(self.analysis, self.routine, name)
            if kind_of(name) == "Name"
            else None
        )
        if stand_in is None:
            scope = find_source_scope(self.analysis, name, self.routine.scope)
            return self.analysis._find_binding(scope, name)

        reference = stand_in.reference
        if kind_of(reference) == "Data_Ref":
            access = self.find_access(reference)
            return access.binding if access is not None else None

        binding = self.analysis._find_binding(self.routine.scope, reference)
        return (
            rename_binding_as_written(binding, reference)
            if binding is not None
            else None
        )

    def note_hidden_names(self, node: Base) -> None:
        """
        Note the references of ``node`` through associate names whose stand-in
        is hidden (see ``StandIn.hidden``).

        The access cannot name what they reach.
        """
        for reference in walk(node, (Name, Data_Ref)):
            if id(reference) in self.others:
                continue

            stand_in = find_stand_in(self.analysis, self.routine, reference)
            if stand_in is not None and stand_in.hidden:
                self.calls.add(OPAQUE)

    def find_access(self, reference: Base) -> ComponentAccess | None:
        """
        Find what a component reference accesses.

        One that begins with an associate name accesses what its stand-in does
        (see ``associate_names.find_stand_in``). An element field named whole,
        as in
        ``points%left``, counts, under the name its array has where it is
        named. None for any other reference.
        """
        if kind_of(reference) != "Data_Ref":
            return None

        stand_in = find_stand_in(self.analysis, self.routine, reference)
        if stand_in is not None:
            reference = stand_in.reference

        access = find_known_access(
            self.analysis, self.routine.scope, reference
        ) or _find_whole_field(self.analysis, self.routine, reference)
        if access is None or "element_field" not in access.binding.attributes:
            return access

        return replace(
            access,
            binding=rename_field_as_written(
                access.binding, find_leading_name(reference)
            ),
        )

    def list_held_arrays(self, name: Base) -> list[Binding]:
        """
        List the arrays of the object of derived type that ``name`` names whole.

        ``call average%add(current, weight)`` hands every array of ``current``
        on, and ``current = other`` sets them all. A name that only says whose
        component is meant, as in ``current%energy(k)``, names that component:
        the list is empty for it. It is empty too for the object that a
        type-bound procedure is called through, ``average`` above (see
        ``note_handed_object``).
        """
        scope = self.routine.scope
        binding = (
            self.find_binding(name) if id(name) not in self.others else None
        )
        if (
            binding is None
            or binding.rank
            or DERIVED_TYPE.fullmatch(str(binding.dtype).lower()) is None
            or find_parent_begun_by(name, "Data_Ref") is not None
            or find_parent_of_kind(name, "Procedure_Designator") is not None
        ):
            return []
        return list_array_components(self.analysis, scope, binding, scope)

    def collect_named_arrays(self, node: Base) -> set[str]:
        """
        Collect the resources of the arrays that the names in ``node`` name or
        hold, and of the pointers it names.
        """
        found = (
            self.find_binding(name)
            for name in walk(node, Name)
            if id(name) not in self.others
        )
        return {
            binding.root
            for binding in found
            if binding is not None and _is_array_or_pointer(binding)
        } | {
            binding.root
            for name in walk(node, Name)
            for binding in self.list_held_arrays(name)
        }

    def find_component_array(self, reference: Base) -> set[str]:
        """
        Find the component array that a reference such as ``flow%u(i)`` names.

        An element field named whole, as in ``points%left``, counts as one.
        Returns its resource, as a set of at most one.
        """
        access = self.find_access(reference)
        return (
            {access.binding.root}
            if access is not None and access.binding.rank
            else set()
        )

    def note_written_arguments(
        self, procedure: str | None, arguments: Base | None, first: int = 0
    ) -> None:
        """
        Note the arrays among the actual arguments that the callee may change.

        ``first`` is the position of the first actual argument among the
        dummies: one where the object of a type-bound call is passed ahead of
        them.
        """
        for value in list_writable_actuals(
            find_routine(self.analysis, procedure),
            list_children(arguments),
            first,
        ):
            self.written.update(
                self.collect_named_arrays(value)
                | self.find_component_array(value)
            )

    def note_whole_arguments(
        self, arguments: Base | None, procedure: str | None = None
    ) -> None:
        """
        Note the actual arguments that are handed over as they stand in memory.

        Those are whole arrays, parts that stand in memory as arrays, and
        sections that a dummy of assumed shape takes where they stand: with no
        copy made at the call, ``procedure`` sees to them as it sees to an array
        (an entry binds them, or the domain gives them back first). An array
        component of an object (``profiles%flux``) stands in memory as an array
        does, and counts as one.
        """
        analysis = self.analysis
        for value, dummy in bind_actuals(
            find_routine(analysis, procedure), list_children(arguments)
        ):
            if kind_of(value) == "Name":
                # An associate name hands over all of an array only where it
                # stands for all of it.
                stand_in = find_stand_in(self.analysis, self.routine, value)
                if stand_in is None or stand_in.names_whole_variable:
                    self.passed.add(id(value))
                continue

            # The node that names the array, and the part of it the argument is,
            # if it is one.
            if (
                kind_of(value) == "Part_Ref"
                and kind_of(value.items[0]) == "Name"
            ):
                named, part, binding = (
                    value.items[0],
                    value,
                    analysis._find_binding(self.routine.scope, value.items[0]),
                )
            elif (
                kind_of(value) == "Data_Ref"
                and (binding := self._find_held_array(value)) is not None
            ):
                named, part = (
                    value,
                    value.items[-1]
                    if kind_of(value.items[-1]) == "Part_Ref"
                    else None,
                )
            else:
                continue

            if part is None:
                self.passed.add(id(named))
                continue

            if is_whole_part(analysis, self.routine.scope, binding, part):
                self.passed.add(id(named))
            elif (
                binding is not None
                and binding.rank
                and dummy is not None
                and _takes_sections(dummy)
                and _is_section_in_place(analysis, self.routine.scope, part)
            ):
                self.passed.add(id(named))
                self.sectioned.add(id(named))

    def _find_held_array(self, reference: Base) -> Binding | None:
        """
        Find the array component of one object that a reference names.

        ``profiles%flux(2:n)`` names ``flux``. None where the reference names no
        array, or a component of an array of objects.
        """
        access = self.find_access(reference)
        if (
            access is None
            or not access.binding.rank
            or getattr(access.root_binding, "rank", 0)
        ):
            return None
        return access.binding

    def _moves_allocation(self, call: Base) -> bool:
        """Note what MOVE_ALLOC may finalize and which allocation moves."""
        if kind_of(get_designator(call)) == "Procedure_Designator":
            return False

        name = get_reference_name(call)
        scope = find_source_scope(self.analysis, call, self.routine.scope)
        declared = names_declared_intrinsic(
            self.analysis.resolver, list_scope_nodes(scope), name, "move_alloc"
        )
        if not declared and (
            name != "move_alloc"
            or is_intrinsic_shadowed(self.analysis, self.routine, name)
        ):
            return False

        given = {
            name: value
            for value, name in pair_actuals(
                INTRINSIC_ROUTINES["move_alloc"].dummies,
                list_actual_arguments(call),
            )
            if name is not None
        }
        if "to" in given and self._may_finalize(given["to"]):
            # A FINAL binding may launch an Entry and then read its result.
            self.calls.add(REENTRANT)

        if not (
            self._is_whole_array(given.get("from"))
            and self._is_whole_array(given.get("to"))
        ):
            return False

        for name in ("stat", "errmsg"):
            if name in given:
                self.written.update(
                    self.collect_named_arrays(given[name])
                    | self.find_component_array(given[name])
                )

        self.moved.add(id(given["from"]))
        self.released.update(
            self.collect_named_arrays(given["to"])
            | self.find_component_array(given["to"])
        )
        return True

    def _may_finalize(self, destination: Base) -> bool:
        """Only an object of derived type can run a FINAL binding."""
        scope = find_source_scope(
            self.analysis, destination, self.routine.scope
        )
        if kind_of(destination) == "Name":
            binding = self.analysis._find_binding(scope, destination)
        else:
            access = find_known_access(self.analysis, scope, destination)
            binding = access.binding if access is not None else None

        if binding is None or binding.dtype.startswith("class"):
            return True
        if not binding.dtype.startswith("type"):
            return False

        declared = DERIVED_TYPE.fullmatch(binding.dtype)
        if declared is None:
            return True

        # A parent or a component may itself have a FINAL binding.
        schema = self.analysis.derived_types.resolve(
            binding.declaring_scope or scope, declared[1]
        )
        return (
            schema is None
            or schema.reason is not None
            or schema.parent is not None
            or any(
                kind_of(item) == "Final_Binding" for item in walk(schema.node)
            )
            or any(
                kind_of(member.dtype) != "Intrinsic_Type_Spec"
                for member in schema.members.values()
            )
        )

    def _is_whole_array(self, node: Base | None) -> bool:
        """
        Tell whether a node names an array whole.

        It does so by the array's name, or as a component of one object
        (``faces%flux``).
        """
        return kind_of(node) == "Name" or (
            node is not None
            and kind_of(node) == "Data_Ref"
            and kind_of(node.items[-1]) == "Name"
            and self._find_held_array(node) is not None
        )

    def _note_call(self, call: Base) -> None:
        """Note what one CALL statement reaches and may change."""
        analysis, routine = self.analysis, self.routine
        if self._moves_allocation(call):
            return

        designator = get_designator(call)
        arguments = get_argument_list(call)
        if kind_of(designator) == "Procedure_Designator":
            self.note_whole_arguments(arguments)
            self._note_bound_call(designator, arguments)
            return

        try:
            procedure = find_called_procedure(
                analysis, routine.scope, call
            ).qualified
            self.calls.add(procedure)
        except CompilationError:
            procedure = None

        self.note_whole_arguments(arguments, procedure)
        if procedure is None:
            candidates = analysis._list_candidates(routine.scope, designator)
            name = str(designator).lower()
            given = list_given_routines(self.facts, routine, name)
            if given:
                # Through a dummy procedure: each routine that a call of this
                # one gives it.
                self.calls.update(given)
                for item in given:
                    self.note_written_arguments(item, arguments)
                return

            self.calls.update(candidates or (UNRESOLVED,))
            if not candidates and may_be_ours(self.facts, routine, name):
                self.calls.add(OPAQUE)

        self.note_written_arguments(procedure, arguments)

    def _note_bound_call(
        self, designator: Base, arguments: Base | None
    ) -> None:
        """
        Note what a call through a type-bound procedure reaches and may change.

        It may reach every routine bound under the name, if they are known. The
        object is handed to the routine with all the arrays it holds, ahead of
        the actual arguments, unless the binding passes nothing.
        """
        analysis, routine = self.analysis, self.routine
        targets = find_bound_targets(
            self.facts,
            find_object_type(analysis, routine, designator.items[0]),
            str(designator.items[2]).lower(),
        )
        held = self.note_handed_object(designator.items[0])
        if not targets:
            self.calls.update((UNRESOLVED, OPAQUE))
            self.note_written_arguments(None, arguments)
            self.written.update(held)

        for procedure, object_first in targets or ():
            self.calls.add(procedure)
            self.note_written_arguments(procedure, arguments, int(object_first))
            first = find_first_dummy(analysis, procedure)
            if object_first and (first is None or first.intent != "in"):
                self.written.update(held)

    def note_handed_object(self, name: Base) -> set[str]:
        """
        Note the arrays of the object a type-bound procedure is called through.

        The call hands them to the routine. Returns their resources.
        """
        binding = (
            self.analysis._find_binding(self.routine.scope, name)
            if kind_of(name) == "Name"
            else None
        )
        if (
            binding is None
            or binding.rank
            or DERIVED_TYPE.fullmatch(str(binding.dtype).lower()) is None
        ):
            return set()

        held = list_array_components(
            self.analysis, self.routine.scope, binding, self.routine.scope
        )
        for array in held:
            self.arrays.setdefault(array.root, array)
        return {array.root for array in held}

    def note_calls_in(self, node: Base) -> None:
        """
        Note what the CALL statements, function references and defined
        assignments of ``node`` reach.
        """
        analysis, scope = self.analysis, self.routine.scope
        for call in walk(node, Call_Stmt):
            self.calls.update(self.facts.callbacks.get(id(call), ()))
            self._note_call(call)

        for reference in walk(node, Function_Reference):
            if kind_of(reference.items[0]) == "Procedure_Designator":
                self.note_whole_arguments(reference.items[1])
                self._note_bound_call(reference.items[0], reference.items[1])

        # A reference with arguments reads as an element of an array, one
        # without as the constructor of a type.
        for reference in walk(
            node, (Part_Ref, Function_Reference, Structure_Constructor)
        ):
            self.calls.update(self.facts.callbacks.get(id(reference), ()))
            if kind_of(reference.items[0]) not in FUNCTION_NAMES:
                continue

            candidates = (
                analysis._list_candidates(scope, reference.items[0]) or ()
            )
            if (
                len(candidates) == 1
                and candidates[0] in analysis.functions
                and analysis._find_binding(scope, reference.items[0]) is None
            ):
                self.calls.add(candidates[0])
                self.note_whole_arguments(reference.items[1], candidates[0])
                self.note_written_arguments(candidates[0], reference.items[1])
            elif (
                not candidates
                and get_reference_name(reference) in self.facts.routine_pointers
                and analysis._find_binding(scope, get_designator(reference))
                is None
            ):
                # A function that a pointer at a routine points at, which
                # cannot be told.
                self.calls.update((UNRESOLVED, OPAQUE))

        for statement in walk(node, Assignment_Stmt):
            assigning = list_assigning_routines(
                self.facts,
                self.routine,
                self.find_target_binding(get_assignment_target(statement)),
            )
            self.calls.update(
                assigning if assigning is not None else (UNRESOLVED, OPAQUE)
            )

    def find_target_binding(self, target: Base) -> Binding | None:
        """
        Find the variable that an assignment target is, or is part of.

        For ``p%left``, where ``p`` is an associate name of ``points(5)``, it is
        the element field ``points%left``. None where it is not known.
        """
        access = self.find_access(target)
        if access is not None:
            return access.binding

        name = find_leading_name(target)
        return self.find_binding(name) if kind_of(name) == "Name" else None

    def is_through_pointer_component(self, reference: Base) -> bool:
        """
        Tell whether a component reference goes through a pointer component
        that may point at values entries keep, as ``holder%a(5)`` does where
        ``a`` is ``integer, pointer :: a(:)``.

        Host code cannot ask where such a component points.
        """
        if kind_of(reference) != "Data_Ref":
            return False

        first, *rest = list_reference_parts(reference)
        binding = self.find_binding(find_leading_name(first))
        dtype = binding.dtype if binding is not None else None
        scope = binding.declaring_scope if binding is not None else None
        for part in rest:
            member = (
                find_member(
                    self.analysis,
                    scope or self.routine.scope,
                    dtype,
                    str(find_leading_name(part)).lower(),
                )
                if dtype is not None
                else None
            )
            if member is None:
                return False

            name = str(find_leading_name(part))
            if may_point_at_kept(member, name, self.facts.assigned_pointers):
                return True

            dtype, scope = member.dtype, member.scope
        return False

    def note_pointer_written_through(self, name: Base) -> None:
        """
        Note a pointer that a statement writes through where it names it.

        Handing a pointer to a routine, which may associate it anew, is no
        write through it.
        """
        binding = (
            self.find_binding(name)
            if kind_of(name) == "Name" and id(name) not in self.others
            else None
        )
        if binding is not None and may_point_at_kept(
            binding, binding.name, self.facts.assigned_pointers
        ):
            self.through.add(binding.root)

    def note_writes_in(self, node: Base) -> None:
        """
        Note writes, including allocation of components and deallocation.

        What an assignment through a pointer component changes is not known.
        """
        for statement in walk(node, Assignment_Stmt):
            target = statement.items[0]
            if self.is_through_pointer_component(target):
                self.calls.update((UNRESOLVED, OPAQUE))

            self.written.update(self.find_component_array(target))
            while kind_of(target) in {"Part_Ref", "Data_Ref"}:
                target = target.items[0]
            self.written.update(self.collect_named_arrays(target))
            self.note_pointer_written_through(target)

        for statement in walk(node, Read_Stmt):
            self.written.update(self.collect_named_arrays(statement))
            for reference in walk(statement, Data_Ref):
                self.written.update(self.find_component_array(reference))
            for name in walk(statement, Name):
                self.note_pointer_written_through(name)

        for statement in walk(node, Deallocate_Stmt):
            self.released.update(self.collect_named_arrays(statement))

        for statement in walk(node, Allocate_Stmt):
            for target in list_allocated_objects(statement):
                if kind_of(target) == "Data_Ref":
                    root = find_leading_name(target)
                    self.written.update(self.collect_named_arrays(root))

    def note_components_in(self, node: Base, inquired: Collection[int]) -> None:
        """
        Note the arrays that ``node`` names as components, other than to ask
        about them.

        ``inquired`` are the nodes that only ask about an array or allocate it,
        by identity.
        """
        for ref in walk(node, Data_Ref):
            if id(ref) in inquired or id(ref) in self.moved:
                continue

            # A reference through an associate name, as the selector writes it.
            stand_in = find_stand_in(self.analysis, self.routine, ref)
            target = stand_in.reference if stand_in is not None else ref

            access = find_known_access(
                self.analysis, self.routine.scope, target
            )
            if access is None:
                # ``objects%field``: the field of every element, which is the
                # same array as that of one.
                access = _find_whole_field(self.analysis, self.routine, target)
                if access is not None:
                    self.moved.add(id(find_leading_name(ref)))

            if (
                access is not None
                and access.binding.rank
                and getattr(access.root_binding, "rank", 0) == 0
            ):
                self.arrays[access.binding.root] = access.binding
                if id(ref) not in self.passed:
                    self.elsewhere.add(access.binding.root)
                elif id(ref) in self.sectioned:
                    self.sections.add(access.binding.root)
            elif (
                access is not None
                and "element_field" in access.binding.attributes
                and "list" in access.root_binding.attributes
            ):
                # Which list it is, the statements decide as they run: see
                # ``find_table_uses``.
                continue
            elif (
                access is not None
                and "element_field" in access.binding.attributes
            ):
                # One field of the elements of an array of derived type: that
                # field, not the whole array.
                self.arrays[access.binding.root] = rename_field_as_written(
                    access.binding, find_leading_name(target)
                )
                self.elsewhere.add(access.binding.root)
                self.moved.add(id(find_leading_name(ref)))

    def note_name_as_written(self, binding: Binding, name: Base) -> Binding:
        """
        Return the binding of an array that ``name`` names, under the name the
        access to the array writes it with.

        That is the name the source gives the array here, also an associate
        name of the whole array (see ``ArrayUses.objects``). An associate name
        of a part of an array, or of a field, is no array of its own: the
        access names the array or the field as the selector does.
        """
        stand_in = find_stand_in(self.analysis, self.routine, name)
        if stand_in is None:
            return rename_binding_as_written(binding, name)

        if stand_in.names_whole_variable:
            self.objects[binding.root] = str(stand_in.reference)
            return rename_binding_as_written(binding, name)

        return binding

    def note_names_in(self, node: Base, inquired: Collection[int]) -> None:
        """
        Note the arrays and the pointers that ``node`` names, and the arrays of
        the objects it names or assigns whole.

        ``inquired`` is as in ``note_components_in``.
        """
        skipped = {*inquired, *self.moved}
        for name in walk(node, Name):
            binding = (
                self.find_binding(name) if id(name) not in self.others else None
            )
            if (
                binding is not None
                and _is_array_or_pointer(binding)
                and id(name) not in skipped
            ):
                self.arrays[binding.root] = self.note_name_as_written(
                    binding, name
                )
                if id(name) not in self.passed:
                    self.elsewhere.add(binding.root)
                elif id(name) in self.sectioned:
                    self.sections.add(binding.root)
            for held in (
                self.list_held_arrays(name) if id(name) not in skipped else ()
            ):
                self.arrays.setdefault(held.root, held)
                if id(name) not in self.passed:
                    self.elsewhere.add(held.root)

        for statement in walk(node, Assignment_Stmt):
            if kind_of(statement.items[0]) == "Name":
                # An object that is assigned whole gets its arrays anew, with
                # whatever shapes the other has.
                self.released.update(
                    binding.root
                    for binding in self.list_held_arrays(statement.items[0])
                )

    def scan(self, node: Base) -> None:
        """
        Note what one statement, or one construct with all it holds, does with
        arrays.
        """
        self.others = collect_other_names(node)
        self.note_hidden_names(node)
        self.note_calls_in(node)
        self.note_writes_in(node)
        inquired = (
            collect_inquired_arguments(node)
            | collect_allocation_shapes(node)
            | collect_pointer_objects(node)
        )
        self.note_components_in(node, inquired)
        self.note_names_in(node, inquired)

    def build_uses(self) -> ArrayUses:
        named = set(self.arrays)

        # What a write through a pointer that cannot be asked where it points
        # changes is not known.
        unknown = any(
            not is_askable_pointer(
                self.arrays[root], self.facts.assigned_pointers
            )
            for root in self.through & named
        )
        return ArrayUses(
            arrays=self.arrays,
            calls=self.calls | ({OPAQUE} if unknown else set()),
            elsewhere=self.elsewhere,
            written=self.written & named,
            released=self.released & named,
            sections=self.sections & named,
            objects={
                root: name
                for root, name in self.objects.items()
                if root in named
            },
            through=self.through & named,
            pointers={
                root
                for root, binding in self.arrays.items()
                if is_askable_pointer(
                    _find_owner(binding), self.facts.assigned_pointers
                )
            },
        )


def _find_owner(binding: Binding) -> Binding:
    """
    Find the variable whose attributes say whether an array is there: of an
    element field, the array of derived type that has it.
    """
    return (
        binding.component_object
        if "element_field" in binding.attributes
        else binding
    )


def _is_array_or_pointer(binding: Binding) -> bool:
    """
    Tell whether a variable is an array or a pointer.

    A scalar pointer may point at an element of an array, or at one value of
    an element field.
    """
    return bool(binding.rank) or "pointer" in binding.attributes


def may_point_at_kept(
    binding: Binding | Member, name: str, assigned: Collection[str]
) -> bool:
    """
    Tell whether a variable or a component ``name`` is a pointer that may point
    at values that entries keep.

    It is one of any type but CHARACTER that a pointer assignment of the
    sources associates (``ExportFacts.assigned_pointers``), or a dummy
    argument, which the caller associates.
    """
    flags = (
        binding.attributes if isinstance(binding, Binding) else binding.flags
    )
    return (
        "pointer" in flags
        and not binding.dtype.replace(" ", "").lower().startswith("character")
        and (
            name.rsplit("%", 1)[-1].lower() in assigned
            or isinstance(binding, Binding)
            and (
                binding.root.startswith("argument::")
                or binding.root.rsplit("::", 1)[-1].rsplit("%", 1)[-1]
                in assigned
            )
        )
    )


def is_askable_pointer(binding: Binding, assigned: Collection[str]) -> bool:
    """
    Tell whether a pointer may point at values that entries keep, and can be
    asked where it points wherever host code names it.

    It can where it is a dummy argument that is not INTENT(OUT), or where its
    declaration associates it, as ``p => null()`` does. Any other may be
    undefined: ``associated`` cannot be asked of it.
    """
    scope = binding.declaring_scope
    return may_point_at_kept(binding, binding.name, assigned) and (
        (binding.root.startswith("argument::") and binding.intent != "out")
        or (
            scope is not None
            and binding.root.rsplit("::", 1)[-1]
            in {
                name
                for statement in walk(
                    find_part(scope.node, "Specification_Part"),
                    Type_Declaration_Stmt,
                )
                for name in list_names_given_values(statement)
            }
        )
    )


def collect_array_uses(
    facts: ExportFacts, routine: Routine, nodes: Sequence[Base]
) -> ArrayUses:
    """
    Collect what the statements ``nodes`` of a routine do with arrays.

    The result has the arrays they name, the routines they call, and the arrays
    that are used outside a call. A whole array that is an actual argument is
    the called routine's business, and so is a part of one that stands in memory
    as an array of its own (see ``is_whole_part``). Any other section or an
    expression of it is evaluated here, so it counts as a use, like any other
    mention. Asking for an array's bounds or allocation, or allocating it, reads
    none of its values. The arrays the statements may change are an assignment
    target, input, and an argument of a routine that does not take it
    INTENT(IN).

    ``MOVE_ALLOC(from, to)`` transfers the allocation of ``from`` without
    reading its values. What ``to`` held before is deallocated and can run
    a FINAL binding.
    """
    uses = _ArrayUses(facts, routine)
    for node in nodes:
        uses.scan(node)
    return uses.build_uses()


class _TableFieldKey(NamedTuple):
    """The names, in lower case, that tell one field of a table from another."""

    table: str
    component: str
    field: str


class TableUses(NamedTuple):
    """What ``find_table_uses`` finds."""

    # One record per field, in the order of table, component and field.
    fields: list[TableField]

    # Whether the statements assign one of the fields.
    assigned: bool

    # The references themselves, by identity.
    references: set[int]


def find_table_uses(
    analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
) -> TableUses:
    """
    Find the fields that statements reach through the lists of a table.

    A table is an array of derived type, and a list an array component of one of
    its elements. ``faces(i, j)%points(k)%flux``: each element of ``faces`` has
    a list of points of its own, which a pointer associates with an array or
    which is allocated for it. Such a list is an array of derived type like any
    other, and an entry elsewhere may keep its fields on the device under the
    name of the array it is. ``faces(i, j)%points%flux`` reaches the field of
    every point of the list. Each field's record has the array, its rank, the
    component and whether that is associated or allocated:

        {
            "table": "faces",
            "rank": 2,
            "component": "points",
            "field": "flux",
            "exists": "associated",
        }

    No hand-over of a single array covers an assignment to such a field.
    """
    found: dict[_TableFieldKey, TableField] = {}
    assigned = False
    references: set[int] = set()
    for node in nodes:
        targets = {
            id(statement.items[0]) for statement in walk(node, Assignment_Stmt)
        }
        for reference in walk(node, Data_Ref):
            parts = reference.items
            if (
                len(parts) != 3
                or kind_of(parts[0]) != "Part_Ref"
                or kind_of(parts[0].items[0]) != "Name"
                or kind_of(parts[2]) != "Name"
            ):
                continue

            # One point of the list, or all of them.
            listed = (
                parts[1].items[0]
                if kind_of(parts[1]) == "Part_Ref"
                else parts[1]
            )
            if kind_of(listed) != "Name":
                continue

            table = analysis._find_binding(routine.scope, parts[0].items[0])
            if table is None or not table.rank:
                continue

            component = find_member(
                analysis,
                table.declaring_scope or routine.scope,
                table.dtype,
                str(listed).lower(),
            )
            if component is None:
                continue

            list_type, flags, list_rank, defining = component
            if list_rank != 1 or not flags & {"pointer", "allocatable"}:
                continue

            field = find_member(
                analysis, defining, list_type, str(parts[2]).lower()
            )
            if (
                field is None
                or field.rank
                or not _LIST_FIELD.match(field.dtype)
            ):
                continue

            key = _TableFieldKey(
                str(parts[0].items[0]).lower(),
                str(listed).lower(),
                str(parts[2]).lower(),
            )
            found[key] = {
                "table": str(parts[0].items[0]),
                "rank": table.rank,
                "component": key.component,
                "field": key.field,
                "exists": "associated" if "pointer" in flags else "allocated",
            }
            assigned = assigned or id(reference) in targets
            references.add(id(reference))
    return TableUses(
        [found[key] for key in sorted(found)], assigned, references
    )


def list_fields_inside(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    covered: Collection[int] = frozenset(),
) -> list[str]:
    """
    List the fields that statements reach in a way no array item records.

    They are fields of elements of arrays of derived type, as in
    ``box%points(k)%flux``, ``grid(i, j)%flux`` and
    ``faces(i)%points(k)%normal(m)``: the elements stand in an array that the
    statements do not name as one, or not as a rank-one array of a name of its
    own. No access to one array covers such a reference. Each field comes as
    ``type%field``, such as ``point%flux``, for whoever knows which fields
    entries keep on the device: under whatever name an entry binds a field of
    that type, the statements may reach it. The references in ``covered`` do not
    count: those through the lists of a table (``find_table_uses``), where the
    statements get their access to them generated where they stand.
    """
    found: set[str] = set()
    for node in nodes:
        for reference in walk(node, Data_Ref):
            if id(reference) in covered:
                continue

            access = find_known_access(analysis, routine.scope, reference)
            if access is None:
                access = _find_whole_field(analysis, routine, reference)

            if (
                access is not None
                and "element_field" in access.binding.attributes
                and "list" not in access.root_binding.attributes
            ):
                # An array item says it.
                continue
            if (
                access is not None
                and access.binding.rank
                and "element_field" not in access.binding.attributes
                and "list" not in access.binding.attributes
            ):
                # So it does for an array that is a component of one object.
                continue

            found.update(
                name
                for name, _whole in list_fields_reached(
                    analysis, routine, reference
                )
            )
    return sorted(found)


def list_fields_reached(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> list[tuple[str, bool]]:
    """
    List the numeric components that a reference goes through or ends in.

    Each comes as ``type%component``, with whether it is an array that one
    object holds (``flow%u``), and not a field of the elements of an array of
    objects (``points(k)%flux``). The type of an array that one object holds is
    the one that declares the component, so that a reference through an object
    of a type that extends it says the same; a field of elements goes by the
    type of the elements.

    For ``faces(i, j)%points(k)%flux``, where the points are of ``type(point)``:
    ``[("point%flux", False)]``.
    """
    found: list[tuple[str, bool]] = []
    parts = [
        part.items[0] if kind_of(part) == "Part_Ref" else part
        for part in reference.items
    ]
    owner = (
        analysis._find_binding(routine.scope, parts[0])
        if kind_of(parts[0]) == "Name"
        else None
    )
    if owner is None:
        return found

    dtype, rank, scope = (
        str(owner.dtype),
        owner.rank,
        owner.declaring_scope or routine.scope,
    )
    for part in parts[1:]:
        member = (
            find_member(analysis, scope, dtype, str(part).lower())
            if kind_of(part) == "Name"
            else None
        )
        if member is None:
            break

        member_type, _flags, member_rank, member_scope = member
        if (rank or member_rank) and _NUMERIC_COMPONENT.match(member_type):
            typename = DERIVED_TYPE.fullmatch(dtype.lower())

            # A field of elements goes by the type of the elements, as the
            # entries that bind one say it.
            declared = (
                typename[1]
                if rank and typename
                else find_declaring_type(
                    analysis, scope, dtype, str(part).lower()
                )
            )
            if declared is not None and typename:
                found.append((f"{declared}%{str(part).lower()}", not rank))

        dtype, rank, scope = member_type, rank or member_rank, member_scope
    return found


def list_same_fields(
    analysis: SourceEffects, access: ComponentAccess
) -> list[str]:
    """
    List the fields that the field of a list may be.

    They come as the resources an entry or host code names them by. A list is an
    array that a pointer of an element of a table is associated with, and that
    may have a name of its own: any array of the list's type, of any routine or
    module. What host code does with one of them it may do with the list an
    entry keeps.
    """
    dtype = str(access.root_binding.dtype).replace(" ", "")
    scopes = [
        *analysis.modules.values(),
        *(routine.scope for routine in analysis.routines.values()),
        *(routine.scope for routine in analysis.numerical_helpers.values()),
    ]
    return sorted(
        {
            binding.root + "%" + "%".join(access.path)
            for scope in scopes
            for binding in scope.bindings.values()
            if binding.rank
            and str(binding.dtype).replace(" ", "") == dtype
            and not hasattr(binding, "component_object")
        }
    )


def _find_whole_field(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> ComponentAccess | None:
    """
    Find what ``objects%field`` accesses.

    ``objects`` is an array of derived type and ``field`` a field of its
    elements. None for any other reference.
    """
    if kind_of(reference) != "Data_Ref" or [
        kind_of(part) for part in list_reference_parts(reference)
    ] != ["Name", "Name"]:
        return None

    objects, field = list_reference_parts(reference)
    binding = analysis._find_binding(routine.scope, objects)
    if binding is None or binding.rank < 1:
        return None

    subscripts = ",".join("1" * binding.rank)
    return find_known_access(
        analysis,
        routine.scope,
        Data_Ref(f"{objects}({subscripts}) % {field}"),
    )


def rename_binding_as_written(binding: Binding, name: Base) -> Binding:
    """
    Return the binding of an array under the name the source gives it here.

    A USE may have renamed the array: for the binding of ``velocity`` and the
    name ``u``, as after ``use flow, only: u => velocity``, the result is that
    binding named ``u``. The binding of a component is returned as it is.
    """
    if binding.name.lower() == str(name).lower() or hasattr(
        binding, "component_object"
    ):
        return binding
    return replace(binding, name=str(name))


def rename_field_as_written(binding: Binding, owner: Base) -> Binding:
    """
    Return an element field's binding under the name its array has here.

    The field is one of the elements of an array of derived type, and a USE may
    have renamed that array. ``owner`` is what the reference to the field begins
    with.
    """
    array = binding.component_object
    if (
        kind_of(owner) != "Name"
        or "%" in array.name
        or array.name.lower() == str(owner).lower()
    ):
        return binding

    renamed = replace(
        binding, name=str(owner) + binding.name[len(array.name) :]
    )
    renamed.component_object = replace(array, name=str(owner))
    return renamed


class _OptionalArrayKeys(TypedDict, total=False):
    """
    The keys of an ``ArrayItem`` that some arrays have and others do not.

    ``list_touched_arrays`` spreads them between the keys every array has, so
    that each keeps its place in the written records.
    """

    section: bool
    object: str
    object_rank: int
    pointer: bool


def list_touched_arrays(uses: ArrayUses) -> list[ArrayItem]:
    """
    List the records of the arrays that host code touches, sorted by resource.

    For a dummy argument ``real(8) :: a(n)`` that the statements assign:

        {
            "name": "a",
            "resource": "argument::a",
            "type": "real",
            "kind": 8,
            "rank": 1,
            "field": False,
            "handed": False,
            "exists": [],
            "access": "write",
        }
    """
    return [
        {
            "name": binding.name,
            "resource": root,
            "type": binding.dtype,
            "kind": binding.kind,
            # A field of the elements of an array of derived type stands strided
            # through that array.
            # An array that is a component of one object stands as any array
            # does.
            "rank": binding.rank,
            "field": "element_field" in binding.attributes,
            # All the code does with the array is pass it whole to routines.
            "handed": root not in uses.elsewhere,
            # Handed as a section: only a routine with entries sees to it.
            **(
                _OptionalArrayKeys(section=True)
                if root in uses.sections and root not in uses.elsewhere
                else _OptionalArrayKeys()
            ),
            # What must hold for the array to exist when the statements start:
            # for a field of the elements of an array of derived type, of that
            # array, and through an associate name, of the array it stands for.
            **(
                _OptionalArrayKeys(object=binding.component_object.name)
                if "element_field" in binding.attributes
                else _OptionalArrayKeys(object=uses.objects[root])
                if root in uses.objects
                else _OptionalArrayKeys()
            ),
            **(
                _OptionalArrayKeys(object_rank=binding.component_object.rank)
                if "element_field" in binding.attributes
                and binding.component_object.rank > 1
                else _OptionalArrayKeys()
            ),
            "exists": sorted(
                EXISTS[name]
                for name in _find_owner(binding).attributes
                if name in EXISTS
            ),
            **(
                _OptionalArrayKeys(pointer=True)
                if root in uses.pointers
                else _OptionalArrayKeys()
            ),
            "access": "release"
            if root in uses.released
            else "write"
            if root in uses.written
            else "read",
        }
        for root, binding in sorted(uses.arrays.items())
    ]
