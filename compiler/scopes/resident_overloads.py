"""
Which specific routines a call by a shared name may run.

A generic name, an operator and assignment stand for several routines, and the
types and ranks of the arguments select one. ``resident_calls.list_call_sites``
looks at them for CALL statements of analyzed routines. Here every form of a
call counts, in every scope of the sources.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import partial
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.arguments import list_explicit_dummies
from compiler.frontend.resolver import Declared
from compiler.frontend.syntax import (
    INTRINSIC_FUNCTIONS,
    get_keyword,
    get_reference_name,
    get_result_name,
    kind_of,
    list_actual_arguments,
    list_operands,
)
from compiler.resident.array_statements import TYPE_KEEPING
from compiler.resident.associations import Scopes
from compiler.resident.callees import (
    OPERATIONS,
    ActualType,
    Callee,
    Callees,
    MissingBody,
    has_type_mismatch,
    may_run_redefined_operator,
    means_intrinsic,
    pair_call_arguments,
    read_result_type,
    read_value_type,
)
from compiler.resident.names import VisibleNames, read_path
from compiler.resident.routines import (
    list_dummy_names,
    normalize,
    read_header,
)
from compiler.resident.source_types import SourceType, SourceTypes
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_calls import list_direct_sites
from compiler.scopes.resident_facts import CallSite, ExportFacts

# What is of some intrinsic type, though not known of which.
_PLAIN = ActualType(None, None, plain=True)

# The intrinsic functions that can give an object of derived type.
_GIVING_OBJECTS = frozenset(
    {
        "cshift",
        "eoshift",
        "merge",
        "null",
        "pack",
        "reshape",
        "spread",
        "transfer",
        "transpose",
        "unpack",
    }
)

# The intrinsic functions whose result has the type and kind of their first
# argument, if that is not COMPLEX.
_KEEPING_TYPE = TYPE_KEEPING | {
    "adjustl",
    "adjustr",
    "maxval",
    "minval",
    "product",
    "repeat",
    "sum",
    "trim",
}

# How the parser reads a structure constructor.
_CONSTRUCTING = frozenset({"Part_Ref", "Structure_Constructor"})


class _Called(NamedTuple):
    """How a call names what it runs."""

    # Whether the arguments select the routine.
    generic: bool

    # Whether it may run none of the routines: an operation or assignment that
    # keeps its intrinsic meaning, an intrinsic function that a generic
    # interface extends, or a structure constructor.
    optional: bool


class Overloads:
    """The specific routines that the calls of the sources may run."""

    def __init__(self, facts: ExportFacts) -> None:
        self.facts = facts
        self.model = facts.get_call_model()

        # What the calls may run, by the identity of their ``CallSite``, which
        # the facts keep.
        self._selected: dict[int, Callees] = {}

        # The calls of each routine, by the identity of their nodes.
        self._sites: dict[str, dict[int, list[CallSite]]] = {}

        # The names and routines of all specific bindings.
        self._bindings = {
            (binding.syntax.name, callee.routine)
            for binding, found in self.model.routines.bound.items()
            for callee in found.routines
        }

    def list_calls(self, name: str) -> Iterator[tuple[CallSite, Callees]]:
        """List the calls of a routine, each with what it may run."""
        for site in list_direct_sites(self.facts, name):
            yield site, self._select(name, site)

    def _select(self, name: str, site: CallSite) -> Callees:
        """
        Keep the routines that take the arguments of a call of ``name``.

        A routine is left out only where the type or the rank of an argument is
        known to be another than that of its **Dummy argument**. With

            interface norm
              module procedure norm1, norm2
            end interface

        ``norm(q(:,j))`` runs ``norm1``, which takes a vector.
        """
        if id(site) in self._selected:
            return self._selected[id(site)]

        found = site.call.callees
        called = self._read_called(name, site)
        kept = found._replace(
            routines=tuple(
                target
                for target in found.routines
                if not self._is_overloaded(site, target, called)
                or self._may_run(name, site, target)
            ),
            missing=tuple(
                body
                for body in found.missing
                if not called.generic or self._may_run_missing(name, site, body)
            ),
        )
        if not (
            called.optional or kept.routines or kept.missing or kept.outside
        ):
            # The call does run one of them, whatever was read here.
            kept = found
        self._selected[id(site)] = kept
        return kept

    def _read_called(self, name: str, site: CallSite) -> _Called:
        """Read how a call in the routine ``name`` names what it runs."""
        call, node = site.call, site.node
        if call.implicit_binding:
            return _Called(True, optional=call.operation is not None)
        if call.binding is not None or kind_of(node) == "Data_Ref":
            return _Called(False, optional=False)

        # A specific name may stand for a routine that takes an array of
        # another rank, by sequence association.
        shared = get_reference_name(node)
        lookup = self.model.scopes[name].names.look_at(node)
        origins = lookup.find_origins(shared)
        modules = lookup.modules
        if (
            origins is None
            or not origins.declared
            or not all(map(modules.resolver.is_generic, origins.declared))
        ):
            return _Called(False, optional=False)
        return _Called(
            True,
            optional=shared in INTRINSIC_FUNCTIONS
            or any(
                each.name in modules.read_declaring(each).types
                for each in origins.declared
            ),
        )

    def _is_overloaded(
        self, site: CallSite, target: Callee, called: _Called
    ) -> bool:
        """
        Tell whether the arguments select this routine: the call is not by a
        name of its own.
        """
        binding = site.call.binding
        if binding is not None:
            return (binding, target.routine) not in self._bindings
        return called.generic

    def _may_run(self, name: str, site: CallSite, target: Callee) -> bool:
        """Tell whether a call in ``name`` may run a routine of the sources."""
        scopes = self.model.scopes.get(target.routine)

        # An intrinsic routine, or one without an interface that the call sees.
        if scopes is None or target.unknown_interface:
            return True
        return self._takes(
            name,
            site,
            target,
            scopes.names,
            self.model.routines.dummy_names[target.routine],
        ) or self._may_assign_component(name, site, target)

    def _may_run_missing(
        self, name: str, site: CallSite, body: MissingBody
    ) -> bool:
        """Tell whether a call may run what no source defines."""
        lookup = VisibleNames((body.interface,), "", self.model.modules)
        return self._takes(
            name,
            site,
            Callee("", body.passed),
            lookup,
            list_dummy_names(body.interface),
        )

    def _takes(
        self,
        name: str,
        site: CallSite,
        target: Callee,
        lookup: VisibleNames,
        dummies: tuple[str, ...],
    ) -> bool:
        """
        Tell whether a routine may take the written arguments of a call.

        The object of a type-bound call is left out: its declared type gave the
        bindings, and the type it has as the program runs selects among them.
        """
        arguments: dict[str, Base] = {}
        for value, dummy in pair_call_arguments(
            dummies, site.list_written_arguments(), target
        ):
            if dummy is None:
                return False
            arguments[dummy] = value
        return not has_type_mismatch(
            arguments,
            site.node,
            self.model.scopes[name],
            lookup,
            list_explicit_dummies(dummies, target.passed),
            self.model.routines.types,
            read_result=partial(self._read_result, name),
            dispatches=site.call.implicit_binding,
        )

    def _may_assign_component(
        self, name: str, site: CallSite, target: Callee
    ) -> bool:
        """
        Tell whether an assignment may run one that a type binds for a part.

        Intrinsic assignment of an object of ``type(box)`` runs the assignment
        that the type of its component binds for two objects.
        """
        if target.assignment is None or any(
            dummy.argument is not None
            for dummy in self.model.routines.dummy_types[
                target.routine
            ].values()
        ):
            return False

        assigned, given = (
            self._read_type(name, site.node, value)
            for value in list_operands(site.node)
        )
        if any(
            operand is not None and (operand.intrinsic or operand.plain)
            for operand in (assigned, given)
        ):
            return False
        if assigned is None or not assigned.derived or assigned.owner is None:
            return True

        types = self.model.routines.types
        whole = types.find_type(assigned.derived, assigned.owner)
        if whole is None:
            return True
        parts = compute_closure(
            (
                part
                for each in (
                    whole.list_family() if assigned.polymorphic else [whole]
                )
                for part in _list_parts(each, types)
            ),
            lambda part: _list_parts(part, types),
        )
        owner = target.assignment.owner
        return any(
            part is None or id(part.derived.definition) == owner
            for part in parts
        )

    def _read_type(self, name: str, at: Base, value: Base) -> ActualType | None:
        """Read the type of a value in the routine ``name``."""
        return read_value_type(
            value,
            at,
            self.model.scopes[name],
            partial(self._read_result, name),
        )

    def _read_result(self, name: str, value: Base) -> ActualType | None:
        """
        Read the type of what no declaration gives one in the routine ``name``.

        That is a reference to a function, a structure constructor, an
        operation, or the function's own result where its header has the type.
        Returns None where the sources do not tell.
        """
        if name not in self._sites:
            self._sites[name] = {}
            for site in list_direct_sites(self.facts, name):
                self._sites[name].setdefault(id(site.node), []).append(site)
        sites = self._sites[name].get(id(value))
        if sites is not None:
            # ``f(i)%g(j)`` makes two calls.
            (*others, site) = sites
            return None if others else self._read_call_type(name, site)

        scopes = self.model.scopes[name]
        if kind_of(value) in {"Name", "Data_Ref"}:
            return self._read_own_result(scopes, value)

        # A module that no source holds may give these another meaning.
        if may_run_redefined_operator(value, scopes) or (
            kind_of(value) == "Intrinsic_Function_Reference"
            and not means_intrinsic(get_reference_name(value), value, scopes)
        ):
            return None
        return self._read_own_type(name, value)

    def _read_own_result(
        self, scopes: Scopes, value: Base
    ) -> ActualType | None:
        """Read the type of a function's result, or of a part, in its body."""
        header = read_header(scopes.routine.node)
        path = read_path(value)
        if (
            path is None
            or kind_of(header) != "Function_Stmt"
            or path[0] != get_result_name(header)
            or scopes.is_associate_name(path[0], value)
        ):
            return None
        return read_result_type(scopes.names, path[1:])

    def _read_own_type(self, name: str, value: Base) -> ActualType | None:
        """
        Read the type of a value that runs no routine of the sources: of an
        operation, a reference to an intrinsic function or a constructor.
        """
        kind = kind_of(value)
        if kind in OPERATIONS:
            return _PLAIN
        if kind == "Intrinsic_Function_Reference":
            return self._read_intrinsic(name, value)
        if kind not in _CONSTRUCTING:
            return None

        scopes = self.model.scopes[name]
        written = get_reference_name(value)
        lookup = scopes.names.look_at(value)
        found = lookup.find_meaning(written)
        if (
            scopes.is_associate_name(written, value)
            or not isinstance(found, Declared)
            or found.name not in lookup.modules.read_declaring(found).types
        ):
            return None
        return ActualType(0, None, written, lookup)

    def _read_intrinsic(self, name: str, value: Base) -> ActualType | None:
        """Read the type of what an intrinsic function gives."""
        function = get_reference_name(value)
        if function in _GIVING_OBJECTS:
            return None

        first = next(iter(list_actual_arguments(value)), None)
        if (
            function in _KEEPING_TYPE
            and first is not None
            and get_keyword(first) is None
        ):
            given = self._read_type(name, value, first)
            if (
                given is not None
                and given.intrinsic is not None
                and given.intrinsic.base != "complex"
            ):
                return given._replace(rank=None)
        return _PLAIN

    def _read_call_type(self, name: str, site: CallSite) -> ActualType | None:
        """Read the type of what a function or a defined operation gives."""
        found = self._select(name, site)
        if found.reason or found.outside:
            return None

        results = [
            None
            if (function := self.model.scopes.get(target.routine)) is None
            else read_result_type(function.names)
            for target in found.routines
        ]

        # No intrinsic operation or function takes an object, a constructor may.
        if self._read_called(name, site).optional and (
            kind_of(site.node) in _CONSTRUCTING
            or not any(
                given is not None and given.derived
                for given in (
                    self._read_type(name, site.node, value)
                    for value in site.list_argument_values()
                )
            )
        ):
            results.append(self._read_own_type(name, site.node))
        return self._join_types(results)

    def _join_types(
        self, results: Sequence[ActualType | None]
    ) -> ActualType | None:
        """Read what all of these types have in common, None for nothing."""
        known = [result for result in results if result is not None]
        if not known or len(known) < len(results):
            return None
        if len(known) == 1:
            return known[0]
        if all(result.intrinsic or result.plain for result in known):
            return _PLAIN

        types = self.model.routines.types
        objects = {
            types.find_type(result.derived, result.owner)
            if result.derived and result.owner
            else None
            for result in known
        }
        same = len(objects) == 1 and None not in objects
        return known[0]._replace(rank=None) if same else None


def _list_parts(
    whole: SourceType | None, types: SourceTypes
) -> Iterator[SourceType | None]:
    """
    List the types that assigning an object assigns with it: its parent and
    those of its components, None for one that the sources do not show.
    """
    if whole is None:
        return
    if whole.derived.parent is not None:
        yield whole.parent
    for component in whole.derived.components.values():
        dtype = normalize(component.dtype)
        if "pointer" in component.attributes or not dtype.startswith(
            ("type(", "class(")
        ):
            continue
        part = types.read_object_type(dtype, whole.lookup)
        yield from [None] if part is None else part.type.list_family()
