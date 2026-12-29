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

from compiler.frontend.kinds import (
    INTRINSIC_KINDS,
    KindScope,
    find_imported_kind,
    make_kind_resolver,
)
from compiler.frontend.resolver import (
    UNKNOWN,
    Declared,
    Resolver,
    Unknown,
)
from compiler.frontend.source_scopes import Binding, Scope
from compiler.frontend.syntax import kind_of
from compiler.ir import CompilationError, FileLine, SourceLocation

if TYPE_CHECKING:
    from compiler.frontend.source_effects import SourceEffects


def evaluate_integer_literal_kind(
    resolver: Resolver, scope: Scope, selector: str
) -> int:
    """
    Read an INTEGER literal selector before copying it into an Entry.

    Source analysis omits intrinsic kinds it cannot use for declarations.
    Such an import can still hide a host value during substitution.
    """
    resolver = make_kind_resolver(resolver)

    def read_scope(owner: Scope) -> KindScope:
        if owner.parent is None:
            return owner.kinds
        return owner.kinds.copy_with_literal_imports(
            read_scope(owner.parent), resolver, owner.node
        )

    return read_scope(scope).evaluate_constant(
        selector, SourceLocation(FileLine(str(scope.path)), ())
    )


def make_import_resolver(resolver: Resolver) -> Resolver:
    """
    Let only known kinds of an intrinsic module hide a host's named constant.

    A prefix such as ``c_`` does not by itself hide one.
    """
    return resolver.copy_with_lookup_rules(
        may_bring_intrinsic=lambda module, name: (
            name in INTRINSIC_KINDS.get(module, {})
        )
    )


def find_kind_in_scope(
    resolver: Resolver, node: Base, name: str
) -> Declared | int | Unknown | None:
    """
    Find the declaration or the intrinsic module's kind that ``name`` means in
    the scope ``node`` alone.

    ``resolver`` is one of ``make_import_resolver``. Only None permits lookup
    in the host, as for ``kinds.find_imported_kind``. This is stricter: a name
    is UNKNOWN too where a module outside the sources may bring it, or two USE
    statements list it from different modules or for different names, even if
    these mean one constant.
    """
    origins = resolver.find_origins((node,), name)
    if origins is None or origins.outside_names or origins.conflicting_lists:
        return UNKNOWN
    return find_imported_kind(origins)


class KindImports:
    """The named constants and kind selectors of one analysis."""

    def __init__(self, analysis: SourceEffects):
        self.analysis = analysis
        self._resolver = make_import_resolver(analysis.resolver)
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

            # Source analysis also uses these kinds for Host access.
            # Keep its stricter rules for possible import conflicts.
            found = find_kind_in_scope(self._resolver, scope.node, name)
            if isinstance(found, int):
                return found
            if isinstance(found, Declared) and found.module is not None:
                return self.analysis.modules[found.module].bindings.get(
                    found.name
                )
            if found is not None or scope.parent is None:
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
