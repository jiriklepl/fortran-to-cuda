"""
Arrays that nests write through index values, and what a caller must check
before the nests run.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from itertools import chain
from typing import TypedDict

from fparser.two.Fortran2003 import Assignment_Stmt, Name, Part_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Routine, SourceEffects
from compiler.frontend.syntax import ancestors, children_of, index_of, kind_of
from compiler.scopes.resident_records import IndexRequirement
from compiler.scopes.resident_syntax import (
    DO_CONSTRUCT,
    do_statement,
    other_names,
    text_of,
)
from compiler.scopes.resident_uses import structure_fields
from compiler.scopes.segments import loop_body


class _Accesses(TypedDict):
    """
    How a nest addresses one array: its name, its references by subscript tuple,
    and the tuples it assigns.
    """

    name: str
    tuples: dict[str, Base]
    written: set[str]
    references: list[Base]


def indirect_writes(
    analysis: SourceEffects, routine: Routine, loops: Sequence[Base]
) -> list[IndexRequirement]:
    """
    Arrays written through index values, and what a caller must check before
    running the nests.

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

    Where every reference to the array stands under conditions on the fields
    of the element that the loop is at, as in a loop over points of which
    each changes the array of its own ``component``, the requirement says so
    (``where``): only the iterations that reach a reference have to address
    different elements, and the caller checks those.
    """
    found: dict[str, list[IndexRequirement]] = {}
    refused: set[str] = set()
    for loop in loops:
        computed = {
            str(statement.items[0]).lower()
            for statement in walk(loop, Assignment_Stmt)
            if kind_of(statement.items[0]) == "Name"
        }
        forwarded = _forwarded(analysis, routine, loop, computed)
        accesses: dict[str, _Accesses] = {}
        for reference in walk(loop, Part_Ref):
            if (
                kind_of(reference.parent) == "Data_Ref"
                and reference.parent.items[0] is reference
            ):
                # Objects(i)%field: the element, not an access to a numeric
                # array.
                continue
            binding = analysis._binding(routine.scope, reference.items[0])
            if (
                binding is None
                or not binding.rank
                or str(binding.dtype).lower().startswith("type")
            ):
                continue
            item = accesses.setdefault(
                binding.root,
                {
                    "name": binding.name,
                    "tuples": {},
                    "written": set(),
                    "references": [],
                },
            )
            item["tuples"].setdefault(
                text_of(reference.items[1]).lower(), reference
            )
            item["references"].append(reference)
        for statement in walk(loop, Assignment_Stmt):
            target = statement.items[0]
            binding = (
                analysis._binding(routine.scope, target.items[0])
                if kind_of(target) == "Part_Ref"
                else None
            )
            if binding is not None and binding.root in accesses:
                accesses[binding.root]["written"].add(
                    text_of(target.items[1]).lower()
                )
        for root, item in accesses.items():
            if not item["written"]:
                continue
            uses_computed = False
            by_tuple: list[tuple[Base, dict[str, str]]] = []
            for reference in item["tuples"].values():
                subscripts = children_of(reference.items[1])
                indexed: dict[str, str] = {}
                named = {
                    str(name).lower()
                    for part in subscripts
                    for name in walk(part, Name)
                } & computed

                # A scalar set from index values at the top of the iteration
                # stands for those values.
                uses_computed |= any(
                    name not in forwarded
                    or not _after(forwarded[name], reference)
                    for name in named
                )
                for part in (
                    *subscripts,
                    *(
                        forwarded[name].items[2]
                        for name in named
                        if name in forwarded
                    ),
                ):
                    indexed.update(
                        (root_, access.binding.name)
                        for root_, access in structure_fields(
                            analysis, routine.scope, part
                        ).items()
                    )
                    for inner in walk(part, Part_Ref):
                        index = analysis._binding(routine.scope, inner.items[0])
                        if (
                            index is not None
                            and index.rank
                            and not str(index.dtype).lower().startswith("type")
                            and not (
                                kind_of(inner.parent) == "Data_Ref"
                                and inner.parent.items[0] is inner
                            )
                        ):
                            indexed[index.root] = index.name
                by_tuple.append((reference, indexed))
            if (
                not any(indexed for _, indexed in by_tuple)
                and not uses_computed
            ):
                # Subscripts of loop variables only: the ordinary dependence
                # proof decides.
                continue
            if (
                uses_computed
                or not all(indexed for _, indexed in by_tuple)
                or set(item["tuples"]) != item["written"]
            ):
                # A tuple that is only read names elements the check says
                # nothing about.
                refused.add(root)
                continue
            where, fields = _where(analysis, routine, item["references"], loop)
            for reference, indexed in by_tuple:
                enclosing = [
                    do_statement(node)
                    for node in chain((reference,), ancestors(reference))
                    if kind_of(node) == DO_CONSTRUCT and _inside_or(node, loop)
                ][::-1]
                subscripts = children_of(reference.items[1])
                read = (
                    *enclosing,
                    *subscripts,
                    *(
                        forwarded[name].items[2]
                        for name in forwarded
                        if any(
                            str(item).lower() == name
                            for part in subscripts
                            for item in walk(part, Name)
                        )
                    ),
                )
                requirement: IndexRequirement = {
                    "resource": root,
                    "array": item["name"],
                    "loops": [text_of(statement) for statement in enclosing],
                    "indices": [
                        _substituted(text_of(part), forwarded)
                        for part in subscripts
                    ],
                    "index_resources": sorted(
                        {*indexed, *fields} if where else indexed
                    ),
                    "values": [
                        name
                        for name in _integer_scalars(
                            analysis, routine, read, enclosing
                        )
                        if name.lower() not in forwarded
                    ],
                    **({"where": where} if where else {}),
                }
                if requirement not in found.setdefault(root, []):
                    found[root].append(requirement)
    return [
        requirement
        for root, requirements in sorted(found.items())
        if root not in refused
        for requirement in requirements
    ]


def _reached_under(reference: Base, loop: Base) -> list[tuple[Base, bool]]:
    """
    The conditions of the IF statements and constructs of a nest that decide
    whether a reference is reached, each with whether it has to hold or not to.
    """
    found: list[tuple[Base, bool]] = []
    below = reference
    for above in ancestors(reference):
        kind = kind_of(above)
        if kind == "If_Stmt" and below is not above.items[0]:
            found.append((above.items[0], True))
        elif kind == "If_Construct":
            headers = [
                item
                for item in above.content[: index_of(above.content, below) + 1]
                if kind_of(item)
                in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}
            ]

            # A reference in a condition is reached where the conditions before
            # it did not hold.
            own = None if below is headers[-1] else headers[-1]
            found += [(header.items[0], False) for header in headers[:-1]]
            if own is not None and kind_of(own) != "Else_Stmt":
                found.append((own.items[0], True))
        if above is loop:
            break
        below = above
    return found


def _of_the_element(
    analysis: SourceEffects,
    routine: Routine,
    condition: Base,
    variables: Collection[str],
) -> set[str] | None:
    """
    The fields that a condition compares, where it reads nothing but fields of
    the elements at the loop variables and constants; None for any other
    condition.
    """
    fields: set[str] = set()
    inside: set[int] = set()
    for reference in walk(condition):
        if kind_of(reference) != "Data_Ref":
            continue
        element = reference.items[0]
        known = structure_fields(analysis, routine.scope, reference)
        if (
            not known
            or kind_of(element) != "Part_Ref"
            or any(
                kind_of(part) != "Name" or str(part).lower() not in variables
                for part in children_of(element.items[1])
            )
        ):
            return None
        fields.update(known)
        inside.update(id(node) for node in walk(reference))
    for node in walk(condition):
        if id(node) not in inside and (
            kind_of(node) == "Name"
            or "Function" in kind_of(node)
            or kind_of(node) in {"Part_Ref", "Structure_Constructor"}
        ):
            return None
    return fields or None


def _where(
    analysis: SourceEffects,
    routine: Routine,
    references: Sequence[Base],
    loop: Base,
) -> tuple[str | None, set[str]]:
    """
    The condition on the element's fields under which the nest reaches any of
    the references, in source text, and the fields it reads; None where one of
    them is reached whatever the fields are.

    A condition that reads anything else is left out, which leaves more
    iterations to be checked than reach the reference.
    """
    # The check runs the loops around each subscript tuple: the nest's own loop
    # is around all of them.
    variables = {str(do_statement(loop).items[1].items[1][0]).lower()}
    alternatives: list[str] = []
    fields: set[str] = set()
    for reference in references:
        terms: list[str] = []
        for condition, holds in _reached_under(reference, loop):
            read = _of_the_element(analysis, routine, condition, variables)
            if read is not None:
                fields |= read
                terms.append(
                    f"({text_of(condition)})"
                    if holds
                    else f".not. ({text_of(condition)})"
                )
        if not terms:
            return None, set()
        text = " .and. ".join(terms)
        if text not in alternatives:
            alternatives.append(text)
    return " .or. ".join(f"({text})" for text in alternatives), fields


def _inside_or(node: Base, loop: Base) -> bool:
    """Whether ``node`` is ``loop`` or stands inside it."""
    return node is loop or any(above is loop for above in ancestors(node))


def _integer_scalars(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    loops: Sequence[Base],
) -> list[str]:
    """
    The integer scalars of the procedure that ``nodes`` read, other than the
    variables of ``loops``.
    """
    variables = {
        str(statement.items[1].items[1][0]).lower() for statement in loops
    }
    found: set[str] = set()
    for node in nodes:
        for name in walk(node, Name):
            binding = analysis._binding(routine.scope, name)
            if (
                binding is not None
                and not binding.rank
                and binding.dtype == "integer"
                and str(name).lower() not in variables
                and not (
                    kind_of(name.parent) == "Data_Ref"
                    and name.parent.items[0] is not name
                )
            ):
                found.add(binding.name)
    return sorted(found)


def _forwarded(
    analysis: SourceEffects,
    routine: Routine,
    loop: Base,
    computed: Collection[str],
) -> dict[str, Base]:
    """
    Scalars that ``loop`` sets once, at the top level of its body or of the body
    of a loop in it, from values the loop does not change.

    Each maps to its assignment. The values are those of loop variables,
    constants, scalars the loop does not set and arrays it does not write,
    so the scalar is the same function of the iteration wherever the body
    that sets it reads it after the assignment.
    """
    body = [
        statement
        for inner in (
            loop,
            *(
                node
                for node in walk(loop)
                if kind_of(node) == DO_CONSTRUCT and node is not loop
            ),
        )
        for statement in loop_body(inner)
    ]
    written: set[str] = set()
    for statement in walk(loop, Assignment_Stmt):
        target = statement.items[0]
        while kind_of(target) in {"Part_Ref", "Data_Ref"}:
            target = target.items[0]
        binding = (
            analysis._binding(routine.scope, target)
            if kind_of(target) == "Name"
            else None
        )
        if binding is not None and binding.rank:
            written.add(binding.root)
    counts: dict[str, int] = {}
    for statement in walk(loop, Assignment_Stmt):
        if kind_of(statement.items[0]) == "Name":
            counts[str(statement.items[0]).lower()] = (
                counts.get(str(statement.items[0]).lower(), 0) + 1
            )
    found: dict[str, Base] = {}
    for statement in body:
        if (
            kind_of(statement) != "Assignment_Stmt"
            or kind_of(statement.items[0]) != "Name"
        ):
            continue
        name = str(statement.items[0]).lower()
        if counts.get(name) != 1 or any(
            kind_of(item) in {"Call_Stmt", "Function_Reference"}
            for item in walk(statement)
        ):
            continue
        others = other_names(statement.items[2])
        names = [
            item
            for item in walk(statement.items[2], Name)
            if id(item) not in others
        ]
        values = [analysis._binding(routine.scope, item) for item in names]
        if any(str(item).lower() in computed for item in names) or any(
            binding is not None and binding.rank and binding.root in written
            for binding in values
        ):
            continue
        found[name] = statement
    return found


def _after(assignment: Base, reference: Base) -> bool:
    """
    Whether ``reference`` stands in a statement after ``assignment`` in the body
    of the loop that holds it.
    """
    loop = assignment.parent
    node = next(
        (
            item
            for item in chain((reference,), ancestors(reference))
            if getattr(item, "parent", None) is loop
        ),
        None,
    )
    return node is not None and any(
        item is assignment
        for item in loop.content[: index_of(loop.content, node)]
    )


def _substituted(text: str, forwarded: Mapping[str, Base]) -> str:
    """
    A subscript with each forwarded scalar written as the value it was set to.
    """
    for name, statement in forwarded.items():
        text = re.sub(
            rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)",
            f"({text_of(statement.items[2])})",
            text,
        )
    return text
