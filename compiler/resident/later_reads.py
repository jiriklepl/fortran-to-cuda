"""
Where a **Routine** reads the scalars that its **Nests** set.

A rewritten **Nest** computes ``p`` in copies of its own, so the routine's
``p`` keeps an old value:

    do i = 1, size(x)
      p = abs(x(i))
      s = max(s, p)
    end do
    y(1) = p

``LaterReads`` finds the statement ``y(1) = p`` that needs the new one.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.control_flow import ControlFlow, Effects, FirstRead
from compiler.frontend.resolver import (
    UNKNOWN,
    Declared,
    list_scope_statements,
)
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    find_do_counter,
    get_assignment_target,
    get_assignment_value,
    get_designator,
    get_entry_names,
    kind_of,
    list_associations,
    list_children,
    list_data_objects,
    list_entity_names,
    list_parts,
    list_written_in,
    require_part,
    walk_nodes,
    walk_variable_names,
)
from compiler.resident.associations import Change, Scopes, list_changed_names
from compiler.resident.names import Names, declaration_keeps_value
from compiler.resident.routines import (
    collect_escaping_names,
    list_names_in,
    list_referenced_names,
    read_called_name,
    read_routine_name,
)
from compiler.scopes.reach import compute_closure

# What may stand among the statement functions of a routine.
_DECLARATIVE = frozenset({"Comment", "Data_Stmt", "Entry_Stmt", "Format_Stmt"})


class _Variable(NamedTuple):
    """The variable that a name stands for, by its name in its own scope."""

    name: str

    # Whether the sources show that it is this variable: a module that they do
    # not hold may bring another by its name to a BLOCK.
    certain: bool


class LaterReads:
    """
    What may read the scalars of a **Routine** after a **Nest**.

    ``find_later`` follows the statements, and tells a certain read from one
    that may happen. ``outlives_call`` and ``has_other_name`` tell of scalars
    that may be read in ways which it does not follow.

    The tree must not change while the answers are in use.
    """

    def __init__(self, names: Names) -> None:
        self._names = names
        self._scopes = Scopes(names.scope, names)

        # What each part of the flow does, by its ``id``.
        self._effects: dict[int, Effects[str]] = {}

    @cached_property
    def _statements(self) -> Sequence[Base]:
        return list_children(require_part(self._names.node, "Execution_Part"))

    @cached_property
    def _flow(self) -> ControlFlow:
        return ControlFlow(self._statements)

    @cached_property
    def _internal(self) -> dict[str, Base]:
        """The internal routines by their names."""
        return {
            read_routine_name(node): node
            for node in list_written_in(self._names.node)
        }

    @cached_property
    def _brought(self) -> dict[str, frozenset[str]]:
        """
        What a statement also names where it names an internal routine, a
        statement function or a namelist group, by that name.

        ``call show()`` also names ``p`` where ``show`` does, or another
        internal routine that it calls.
        """
        names = self._names
        named: dict[str, Collection[str]] = {
            **names.resolver.find_scope_names(names.node).namelists,
            **{
                name: names.list_names_inside(node)
                | (self._internal.keys() & set(list_referenced_names(node)))
                for name, node in self._internal.items()
            },
        }
        for statement in self._statements:
            if kind_of(statement) in _DECLARATIVE:
                continue

            # The parser reads a statement function as an assignment.
            # All stand before the first statement that runs.
            if kind_of(statement) != "Assignment_Stmt" or not names.is_call(
                target := get_assignment_target(statement)
            ):
                break

            name, *dummies = list_names_in(target)
            value = get_assignment_value(statement)
            named[name] = set(list_referenced_names(value)).difference(dummies)
        return {
            name: frozenset(
                compute_closure([name], lambda item: named.get(item, ()))
            )
            for name in named
        }

    @cached_property
    def _handed(self) -> set[str]:
        """
        What the internal routines name that may run without a call by their
        own names, as ``show`` does after ``run => show``.
        """
        found: set[str] = set()
        for scope in (self._names.node, *self._internal.values()):
            parts = [
                *list_parts(scope, "Specification_Part"),
                *list_parts(scope, "Execution_Part"),
            ]
            called = {
                id(get_designator(node))
                for node in walk_nodes(parts)
                if read_called_name(node) is not None
            }

            # A function may set its result by its own name.
            found |= {
                str(name).lower()
                for name in walk_variable_names(parts)
                if id(name) not in called
            } - collect_escaping_names(scope)
        return {
            brought
            for name in found & self._internal.keys()
            for brought in self._brought[name]
        }

    def outlives_call(self, name: str) -> bool:
        """
        Tell whether a scalar that the routine declares may be read once the
        routine has returned: by its caller, or by its next call.
        """
        node = self._names.node
        if name in collect_escaping_names(node):
            return True

        # A main program runs once.
        return kind_of(node) != "Main_Program" and (
            declaration_keeps_value(self._names.own[name], query="variable")
            or any(
                _may_keep(statement, name)
                for statement in list_scope_statements(node)
            )
        )

    def has_other_name(self, name: str) -> bool:
        """
        Tell whether a scalar of the routine may be read by a name that the
        answers of ``find_later`` do not follow, such as that of a pointer.
        """
        named = self._names.find_named(name)
        return (
            named is None
            or named.is_pointer
            or named.is_target
            or self._names.find_exposure(name) is not None
            or name in self._handed
        )

    def list_renamed(self, nest: Base) -> set[str]:
        """
        List the scalars that ``nest`` reads or sets by another name, and the
        names in it that stand for no variable of the routine.

        Both ``p`` and ``q`` where it names ``p`` inside
        ``associate (p => q)``, and ``p`` where it calls an internal function
        that reads ``p``.
        """
        found = self._list_brought(nest)
        for item in walk_variable_names(nest):
            own = self._find_own(item)
            name = str(item).lower()
            if own is None:
                found.add(name)
            elif own.name != name:
                found.update((name, own.name))
        return found

    def _list_brought(self, node: Base) -> set[str]:
        """List what the names in ``node`` bring (see ``_brought``)."""
        return {
            brought
            for name in list_referenced_names(node)
            for brought in self._brought.get(name, ())
        }

    def _find_own(self, name: Base) -> _Variable | None:
        """
        Find the variable of the routine that a name stands for where it is
        written.

        None for any other variable, such as one that a BLOCK declares, and for
        the associate name of an expression, which keeps the value that the
        expression had where the construct began.
        """
        reference = self._scopes.find_reference(str(name).lower(), name)
        if not isinstance(reference, Change):
            return None

        found = self._names.look_at(reference.at).find_meaning(reference.name)
        if isinstance(found, Declared) and found.node is not self._names.node:
            return None
        return _Variable(reference.name, found is not UNKNOWN)

    def find_later(
        self, nest: Base, scalars: Collection[str]
    ) -> dict[str, FirstRead]:
        """
        Find the ``scalars`` whose value from ``nest`` a later statement may
        read (see ``ControlFlow.find_later_reads``).
        """
        return self._flow.find_later_reads([nest], scalars, self._describe)

    def reads_certainly(self, nest: Base, scalars: Collection[str]) -> bool:
        """
        Tell whether a later statement is known to read the value that ``nest``
        leaves in one of ``scalars``.

        It is not known for a scalar with another name, by which a statement on
        the way may set it.
        """
        return any(
            read.certain and not self.has_other_name(name)
            for name, read in self.find_later(nest, scalars).items()
        )

    def find_carried(
        self, body: Sequence[Base], scalars: Collection[str]
    ) -> dict[str, FirstRead]:
        """
        Find the ``scalars`` whose value one iteration of a loop in a **Nest**
        may read from an earlier one.

        They may be variables of other scopes: a name means the same throughout
        ``body``.
        """
        return ControlFlow(body).find_first_reads(
            scalars,
            lambda part: self._read_effects(
                part, lambda name: _Variable(str(name).lower(), certain=True)
            ),
        )

    def _describe(self, part: Base) -> Effects[str]:
        """Describe what a part of the flow does with the scalars."""
        effects = self._effects.get(id(part))
        if effects is None:
            effects = self._read_effects(part, self._find_own)
            self._effects[id(part)] = effects
        return effects

    def _read_effects(
        self, part: Base, find_variable: Callable[[Base], _Variable | None]
    ) -> Effects[str]:
        """
        Read what a part of the flow does with the variables that
        ``find_variable`` finds for its names.
        """
        kind = kind_of(part)
        written: Base | None = None
        if kind == "Assignment_Stmt":
            written = get_assignment_target(part)
        elif kind == "Loop_Control":
            counter = find_do_counter(part)
            written = counter.variable if counter is not None else None

        # A construct reads a variable that it gives another name only where its
        # statements do.
        associated = (
            {id(selector) for _, selector in list_associations(part)}
            if kind in ASSOCIATION_HEADERS.values()
            else set()
        )
        changed = {
            id(change.at)
            for change in list_changed_names(part, self._scopes).named
        }
        reads: set[str] = set()
        sets: set[str] = set()
        unsure = self._list_brought(part)
        for name in walk_variable_names(part):
            own = find_variable(name)
            if own is None or id(name) in associated:
                continue

            if not own.certain:
                unsure.add(own.name)
            elif name is written:
                sets.add(own.name)
            elif id(name) in changed:
                unsure.add(own.name)
            else:
                reads.add(own.name)
        return Effects(reads, sets, unsure)


def _may_keep(statement: Base, name: str) -> bool:
    """
    Tell whether a statement lets a variable of its scope outlive a call: a SAVE
    or a DATA statement, or an ENTRY statement with the variable as its **Dummy
    argument** or result.
    """
    kind = kind_of(statement)
    if kind == "Save_Stmt":
        saved = list_entity_names(statement)
        return name in saved or str(statement).upper() == "SAVE"
    if kind == "Data_Stmt":
        return name in list_names_in(list_data_objects(statement))
    if kind == "Entry_Stmt":
        entry = get_entry_names(statement)
        return name in {entry.name, entry.result, *entry.dummy_arguments}
    return False
