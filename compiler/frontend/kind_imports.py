"""
The INTEGER constants that scopes get from the modules they use, for their kind
selectors.

A scope's ``KindScope`` knows the constants that the scope declares. This
gives it those that it imports: a kind constant of an intrinsic module, or a
PARAMETER of a module among the sources, under the name the scope has for it.
A name that may mean more than one thing gets no value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fparser.two.utils import Base, walk

from compiler.frontend.kinds import INTRINSIC_KINDS
from compiler.frontend.source_scopes import Binding, Scope
from compiler.frontend.syntax import kind_of
from compiler.ir import CompilationError

if TYPE_CHECKING:
    from compiler.frontend.source_effects import SourceEffects


class KindImports:
    """The named constants and kind selectors of one analysis."""

    def __init__(self, analysis: SourceEffects):
        self.analysis = analysis

        # A prefix such as c_ does not by itself hide a host kind.
        self._resolver = analysis.resolver.copy_with_lookup_rules(
            may_bring_intrinsic=lambda module, name: (
                name in INTRINSIC_KINDS.get(module, {})
            )
        )
        self._exports: dict[str, frozenset[str]] = {}
        self._kinds: dict[tuple[int, str], Binding | int | None] = {}
        self._selectors: dict[int, frozenset[str]] = {}
        self._direct: dict[int, frozenset[str]] = {}

        # The kind selectors of each scope, by the identity of the scope.
        # None until the first scope asks for its own.
        self._selector_nodes: dict[int, list[Base]] | None = None

    def collect_selector_names(self, target: Scope) -> frozenset[str]:
        """
        Collect the names that the kind selectors of a scope's declarations
        read.

        For a scope that declares ``real(wp) :: x`` and
        ``integer(kind=2 * ik) :: n``, they are ``wp`` and ``ik``.
        """
        if self._selector_nodes is None:
            self._selector_nodes = {}
            for declared in self.analysis.kind_expressions:
                self._selector_nodes.setdefault(id(declared.scope), []).append(
                    declared.selector
                )

        key = id(target)
        if key not in self._selectors:
            self._selectors[key] = frozenset(
                str(node).lower()
                for selector in self._selector_nodes.get(key, ())
                for node in walk(selector)
                if kind_of(node) == "Name"
            )
        return self._selectors[key]

    def resolve_kind(self, scope: Scope, name: str) -> Binding | int | None:
        """
        Find a binding or an intrinsic kind, stopping at the first scope
        that names it. A name with no binding still hides a host constant.
        """
        key = id(scope), name
        if key not in self._kinds:
            self._kinds[key] = self._find_kind(scope, name)
        return self._kinds[key]

    def _find_kind(self, scope: Scope, name: str) -> Binding | int | None:
        while True:
            if name in scope.bindings:
                return scope.bindings[name]
            if name in scope.ambiguous_imports:
                return None

            origins = self._resolver.find_origins((scope.node,), name)
            if (
                origins is None
                or origins.outside_names
                or origins.cyclic
                or origins.conflicting_lists
            ):
                return None
            if origins.declared:
                if len(origins.declared) != 1 or origins.intrinsic_names:
                    return None

                declared = origins.declared[0]
                if declared.module is None:
                    return None
                return self.analysis.modules[declared.module].bindings.get(
                    declared.name
                )

            if origins.intrinsic_names:
                # A whole USE and an ONLY list may bring the same constant.
                sources = {
                    (item.module, item.original_name)
                    for item in origins.intrinsic_names
                }
                if len(sources) != 1:
                    return None
                ((module, remote),) = sources
                return INTRINSIC_KINDS.get(module, {}).get(remote)

            if scope.parent is None:
                return None
            scope = scope.parent

    def _collect_direct_names(self, scope: Scope) -> frozenset[str]:
        """
        Keep the bindings and direct intrinsic kinds before the import
        adds any more names to the scope.
        """
        key = id(scope)
        if key not in self._direct:
            self._direct[key] = frozenset(scope.kinds.values)
        return self._direct[key]

    def collect_exports(self, module: str) -> frozenset[str]:
        """Collect names a module offers for use as kind constants."""
        if module not in self._exports:
            self._exports[module] = self.analysis.resolver.list_offered(
                module,
                local=lambda name: self._collect_direct_names(
                    self.analysis.modules[name]
                ),
            )
        return self._exports[module]

    def import_into(
        self, scope: Scope, active: frozenset[int] = frozenset()
    ) -> None:
        """
        Give a scope's ``KindScope`` the INTEGER constants that the scope
        imports.

        ``active`` holds the scopes, by identity, that are being imported
        into: importing into one of them again does nothing.
        """
        if id(scope) in active:
            return

        active = active | {id(scope)}
        modules = self.analysis.modules
        resolver = self.analysis.resolver
        names = set(
            self.collect_selector_names(scope)
        ) | self._collect_direct_names(scope)
        for item in resolver.find_scope_names(scope.node).imports:
            if item.module not in modules or resolver.means_intrinsic_module(
                item
            ):
                continue

            names.update(
                local
                for local, remote in item.names.items()
                if resolver.is_exported(item.module, remote)
            )
            if not item.only:
                names.update(self.collect_exports(item.module))

        for local in sorted(names - scope.bindings.keys()):
            binding = self.resolve_kind(scope, local)
            if not isinstance(binding, Binding):
                scope.kinds.values[local] = binding
                continue

            if (
                binding.dtype != "integer"
                or binding.rank
                or "parameter" not in binding.attributes
            ):
                continue

            # The scope that declares the constant: the module, or a host
            # routine that declares its own.
            owner = binding.declaring_scope or modules.get(
                binding.root.split("::", 1)[0]
            )
            if owner is None:
                continue

            self.import_into(owner, active)
            try:
                value = owner.evaluate_constant(binding.name)
            except CompilationError:
                continue

            scope.kinds.values[local] = value
