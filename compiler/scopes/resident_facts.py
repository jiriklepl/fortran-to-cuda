"""
What one export works out once about the sources and then asks for again and
again.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple, TypedDict, cast

from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import kind_of, list_children


class BoundProcedures(TypedDict):
    """
    The specific and generic bindings of the derived types by type and name, and
    each type's parents.
    """

    # By type and binding name: the procedures bound under the name, each with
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
    procedures it may reach.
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

    # By procedure and dummy procedure: the procedures that calls give it
    # (``resident_calls.list_given_procedures``).
    given_procedures: dict[tuple[str, str], tuple[str, ...]] = field(
        default_factory=dict
    )

    # By outermost procedure: the arrays of which it hands parts on
    # (``resident_parts.find_handed_parts``).
    handed_parts: dict[str, set[str]] = field(default_factory=dict)

    # By procedure: its calls and references in the order of its statements
    # (``resident_calls.list_call_sites``).
    call_sites: dict[str, list[CallSite]] = field(default_factory=dict)

    # What a call may reach (``resident_calls.list_callees``), and what a loop
    # is (``resident_loops``).
    answers: NodeAnswers = field(default_factory=NodeAnswers)

    @cached_property
    def bound_procedures(self) -> BoundProcedures:
        """
        Collect what the derived types of the sources bind
        (``_collect_bound_procedures``).
        """
        return _collect_bound_procedures(self.analysis)

    @cached_property
    def procedure_pointers(self) -> set[str]:
        """
        List the names of the procedure pointers of the sources
        (``_collect_procedure_pointers``).
        """
        return _collect_procedure_pointers(self.analysis)

    @cached_property
    def procedure_names(self) -> set[str]:
        """
        List the last names of all procedures of the sources.

        The last name of ``flow::scale`` is ``scale``.
        """
        return {
            key.rsplit("::", 1)[-1]
            for key in (
                *self.analysis.routines,
                *self.analysis.numerical_helpers,
            )
        }


def _collect_procedure_pointers(analysis: SourceEffects) -> set[str]:
    """
    Collect the names of the procedure pointers that the sources declare.

    ``procedure(step), pointer :: advance => null()`` declares ``advance``.
    """
    return {
        str(
            entity.items[0] if kind_of(entity) == "Proc_Decl" else entity
        ).lower()
        for scope in (
            *analysis.modules.values(),
            *(routine.scope for routine in analysis.routines.values()),
        )
        for declaration in walk(scope.node)
        if kind_of(declaration) == "Procedure_Declaration_Stmt"
        and "pointer"
        in {
            str(attribute).lower()
            for attribute in list_children(declaration.items[1])
        }
        for entity in list_children(declaration.items[2])
    }


def _collect_bound_procedures(analysis: SourceEffects) -> BoundProcedures:
    """
    Collect the procedures that the derived types of the sources bind.

    They come by type and binding name, with each type's parents (see
    ``BoundProcedures``). A type is known by its name alone: a binding name
    maps to the procedures bound under it in all types of that name. A
    procedure is not known here where a binding is bound to a procedure of
    another module, or has a PASS attribute that names another argument. A
    generic binding stands for its specific ones, which ``find_bound_targets``
    resolves.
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
            extended = re.search(
                r"\bextends\s*\(\s*(\w+)\s*\)",
                str(header.items[0] or "").lower(),
            )
            if extended:
                parents.setdefault(owner, set()).add(extended[1])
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
                if (
                    not known
                    or "pass" in attributes
                    or found.get(key, set()) is None
                ):
                    found[key] = None
                else:
                    found.setdefault(key, set()).add(
                        (procedure, "nopass" not in attributes)
                    )
    return {"specific": found, "generic": generics, "parents": parents}
