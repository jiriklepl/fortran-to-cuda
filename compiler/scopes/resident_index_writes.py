"""
Arrays that nests write through index values, and what a caller must check
before the nests run.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from itertools import chain
from typing import NamedTuple, TypedDict

from fparser.two.Fortran2003 import Assignment_Stmt, Call_Stmt, Name, Part_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Routine, SourceEffects
from compiler.frontend.syntax import (
    find_index_of,
    kind_of,
    list_children,
    walk_ancestors,
)
from compiler.scopes.regions import read_promise
from compiler.scopes.resident_records import EntryRegion, IndexRequirement
from compiler.scopes.resident_syntax import (
    DO_CONSTRUCT,
    collect_other_names,
    read_counted_loop,
    read_do_statement,
    write_text_of,
)
from compiler.scopes.resident_uses import collect_structure_fields
from compiler.scopes.segments import list_loop_body, read_loop_iterator


class _Accesses(TypedDict):
    """
    How a nest addresses one array: its name, its references by subscript tuple,
    the tuples it assigns and those it passes to a routine.
    """

    name: str

    # The references with each subscript tuple, by its text (see
    # ``_write_tuple_text``).
    tuples: dict[str, list[Base]]

    # The texts of the subscript tuples that the nest assigns.
    written: set[str]

    # The texts of the subscript tuples of the elements that a CALL statement
    # passes as they are: the **Helper** may change them by **Copy-back**.
    passed: set[str]

    # Every reference to the array.
    references: list[Base]


class _IndexedTuple(NamedTuple):
    """A subscript tuple of an array, and the index values it reads."""

    # The text of the tuple in lower case, as ``_Accesses.tuples`` keys it.
    text: str

    # The references with the tuple.
    references: list[Base]

    # What the subscripts read index values from: the name of each array or
    # field, by its root.
    indexed: dict[str, str]


def list_indirect_writes(
    analysis: SourceEffects, routine: Routine, loops: Sequence[Base]
) -> list[IndexRequirement]:
    """
    List what a caller must check before it runs nests that write arrays through
    index values.

    A nest such as ``a(idx(i)) = a(idx(i)) + v(i)`` is independent across
    iterations when its subscript tuple addresses a different element each
    time. That depends on the index values, so it is left to a check the
    caller makes: each requirement names the array, the DO statements around
    one subscript tuple and its subscripts, all in original source text.

    The caller checks all requirements of an array together: no two tuples that
    write it, in any iterations of any of the nests, may address the same
    element.
    Then the nests are also independent of each other.
    A tuple that a nest only reads the array through is a requirement too,
    marked ``read_only``: it may address no element that another iteration
    writes, as in ``v(points(i)%xi) = v(points(i)%left)``.
    An array that would need requirements of reads is refused where the check
    cannot answer for all of them: where a nest reads it through index values
    without writing it, which gives no requirement, or where the nests change a
    scalar of the DO statements or the subscripts.
    Where an **Entry** changes an array or field that such a check reads, the
    caller refuses the array too (see ``refuse_stale_read_checks``).
    An array gets requirements only when every nest that writes it is checkable:
    each of its subscript tuples goes through index values, with no scalar the
    nest itself computes, and the nest assigns each tuple that it passes to a
    CALL statement: the **Helper** may change the element by **Copy-back**.
    Where the nest's OpenMP directive promised its iterations independent, the
    promise decides, whether or not the proof takes it: an array that the nest
    also only reads through a tuple gets no requirement.
    Where the proof does not take the promise, as for a directive that makes an
    array of the nest PRIVATE, the nest stays on the host.

    Where every reference to the array stands under conditions on the fields
    of the element that the loop is at, as in a loop over points of which
    each changes the array of its own ``component``, the requirement says so
    (``where``): only the iterations that reach a reference have to address
    different elements, and the caller checks those.
    The requirement of a read has the conditions of its own references: in the
    iterations that do not reach it, its index values may name no element.
    """
    found: dict[str, list[IndexRequirement]] = {}
    refused: set[str] = set()

    # The arrays that a nest reads through a tuple of their requirements.
    with_reads: set[str] = set()

    # The arrays and fields that the DO statements of the requirements read
    # index values from, by the statements' texts.
    looped: dict[tuple[str, ...], set[str]] = {}

    # The arrays that a nest reads through index values without writing them.
    unchecked: set[str] = set()

    # The arrays whose check reads a scalar that a nest sets.
    stale: set[str] = set()

    # The variables of the loops that the host runs around the nests: a check
    # that reads one runs again at each of their iterations.
    around = {
        read_counted_loop(node)[0]
        for loop in loops
        for node in walk_ancestors(loop)
        if kind_of(node) == DO_CONSTRUCT
    }

    for loop in loops:
        promised = read_promise(loop) is not None
        computed = {
            str(statement.items[0]).lower()
            for statement in walk(loop, Assignment_Stmt)
            if kind_of(statement.items[0]) == "Name"
        }
        forwarded = _find_forwarded_scalars(analysis, routine, loop, computed)
        set_otherwise = _list_scalars_set_otherwise(loop)

        accesses: dict[str, _Accesses] = {}
        for reference in walk(loop, Part_Ref):
            if (
                kind_of(reference.parent) == "Data_Ref"
                and reference.parent.items[0] is reference
            ):
                # Objects(i)%field: the element, not an access to a numeric
                # array.
                continue

            binding = analysis._find_binding(routine.scope, reference.items[0])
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
                    "passed": set(),
                    "references": [],
                },
            )
            text = _write_tuple_text(reference)
            item["tuples"].setdefault(text, []).append(reference)
            item["references"].append(reference)
            if _is_passed_to_call(reference):
                item["passed"].add(text)

        for statement in walk(loop, Assignment_Stmt):
            target = statement.items[0]
            binding = (
                analysis._find_binding(routine.scope, target.items[0])
                if kind_of(target) == "Part_Ref"
                else None
            )
            if binding is not None and binding.root in accesses:
                accesses[binding.root]["written"].add(_write_tuple_text(target))

        for root, item in accesses.items():
            uses_computed = False
            by_tuple: list[_IndexedTuple] = []
            for text, references in item["tuples"].items():
                reference = references[0]
                subscripts = list_children(reference.items[1])
                named = {
                    str(name).lower()
                    for part in subscripts
                    for name in walk(part, Name)
                } & computed

                # A scalar set from index values at the top of the iteration
                # stands for those values.
                uses_computed |= any(
                    name not in forwarded
                    or not _is_after(forwarded[name], reference)
                    for name in named
                )

                indexed = _collect_index_resources(
                    analysis,
                    routine,
                    (
                        *subscripts,
                        *(
                            forwarded[name].items[2]
                            for name in named
                            if name in forwarded
                        ),
                    ),
                )
                by_tuple.append(_IndexedTuple(text, references, indexed))

            if (
                not any(indexed_tuple.indexed for indexed_tuple in by_tuple)
                and not uses_computed
            ):
                # Subscripts of loop variables only: the ordinary dependence
                # proof decides.
                continue

            if item["passed"] - item["written"]:
                refused.add(root)
                continue

            if not item["written"]:
                unchecked.add(root)
                continue

            if (
                uses_computed
                or not all(indexed_tuple.indexed for indexed_tuple in by_tuple)
                or (promised and set(item["tuples"]) != item["written"])
            ):
                refused.add(root)
                continue

            where, fields = _write_where_condition(
                analysis, routine, item["references"], loop
            )
            for text, references, indexed in by_tuple:
                read_only = text not in item["written"]
                tuple_where, tuple_fields = (
                    _write_where_condition(analysis, routine, references, loop)
                    if read_only
                    else (where, fields)
                )

                reference = references[0]
                enclosing = [
                    read_do_statement(node)
                    for node in chain((reference,), walk_ancestors(reference))
                    if kind_of(node) == DO_CONSTRUCT and _is_inside(node, loop)
                ][::-1]
                subscripts = list_children(reference.items[1])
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
                scalars = _list_integer_scalars(
                    analysis, routine, read, enclosing
                )

                # The nest may set the scalars only by the assignment of a
                # forwarded scalar, which the check writes out in the
                # subscripts but not in the DO statements.
                bounds = _list_integer_scalars(
                    analysis, routine, enclosing, enclosing
                )
                if {name.lower() for name in scalars} & set_otherwise or {
                    name.lower() for name in bounds
                } & computed:
                    stale.add(root)

                loops_text = [
                    write_text_of(statement) for statement in enclosing
                ]
                looped[tuple(loops_text)] = set(
                    _collect_index_resources(analysis, routine, enclosing)
                )
                if read_only:
                    with_reads.add(root)

                requirement: IndexRequirement = {
                    "resource": root,
                    "array": item["name"],
                    "loops": loops_text,
                    "indices": [
                        _substitute_forwarded(write_text_of(part), forwarded)
                        for part in subscripts
                    ],
                    "index_resources": sorted({*indexed, *tuple_fields}),
                    "values": [
                        name
                        for name in scalars
                        if name.lower() not in forwarded
                    ],
                    **({"where": tuple_where} if tuple_where else {}),
                    **({"read_only": True} if read_only else {}),
                }
                if requirement not in found.setdefault(root, []):
                    found[root].append(requirement)

    # The check of an array that is also read reads the loops' bounds as they
    # are, so that what they read matters as the index values do.
    for root in with_reads:
        for requirement in found[root]:
            requirement["index_resources"] = sorted(
                {
                    *requirement["index_resources"],
                    *looped[tuple(requirement["loops"])],
                }
            )

    refused |= {
        root
        for root, requirements in found.items()
        if root in with_reads
        and (
            root in unchecked
            or root in stale
            or any(
                name.lower() in around
                for requirement in requirements
                for name in requirement["values"]
            )
        )
    }
    return [
        requirement
        for root, requirements in sorted(found.items())
        if root not in refused
        for requirement in requirements
    ]


def refuse_stale_read_checks(
    regions: Iterable[EntryRegion], written: Collection[str]
) -> None:
    """
    Refuse the requirements of the arrays that entries also read through index
    values, where their check may keep an answer that no longer holds.

    The check keeps its answer while host code leaves the arrays and fields
    that the entry binds alone, and a write of an **Entry** on the device
    moves nothing that it sees.
    So an entry keeps the requirements of such an array only where it binds
    every array and field that its check reads, and no entry writes one.
    A **Private array** is not bound: the check would read the host's copy,
    not the one that the nest sets.
    ``written`` are the resources that the entries write.
    """
    for region in regions:
        requirements = region["injective"]
        bound = {
            dummy["resource"] for dummy in region["parameters"] if dummy["rank"]
        }
        with_reads = {
            requirement["resource"]
            for requirement in requirements
            if requirement.get("read_only")
        }
        refused = {
            requirement["resource"]
            for requirement in requirements
            if requirement["resource"] in with_reads
            and any(
                resource in written or resource not in bound
                for resource in requirement["index_resources"]
            )
        }
        region["injective"] = [
            requirement
            for requirement in requirements
            if requirement["resource"] not in refused
        ]


def _list_reach_conditions(
    reference: Base, loop: Base
) -> list[tuple[Base, bool]]:
    """
    List the conditions that decide whether a nest reaches a reference.

    They are those of the IF statements and constructs of the nest around the
    reference, each with whether it has to hold or not to. For ``a(i)`` in

        if (mask(i)) then
            b(i) = 0
        else
            a(i) = 0
        end if

    it is ``mask(i)`` with False.
    """
    found: list[tuple[Base, bool]] = []
    below = reference
    for above in walk_ancestors(reference):
        kind = kind_of(above)
        if kind == "If_Stmt" and below is not above.items[0]:
            found.append((above.items[0], True))
        elif kind == "If_Construct":
            headers = [
                item
                for item in above.content[
                    : find_index_of(above.content, below) + 1
                ]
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


def _find_element_fields(
    analysis: SourceEffects,
    routine: Routine,
    condition: Base,
    variables: Collection[str],
) -> set[str] | None:
    """
    Find the fields that a condition on the loops' elements compares.

    The condition reads nothing but literal constants and fields of the
    elements at the loop variables, as ``points(i) % component == 2`` does
    for the variable ``i``. Returns the resources of the fields, and None
    for any other condition.
    """
    fields: set[str] = set()
    inside: set[int] = set()
    for reference in walk(condition):
        if kind_of(reference) != "Data_Ref":
            continue

        element = reference.items[0]
        known = collect_structure_fields(analysis, routine.scope, reference)
        if (
            not known
            or kind_of(element) != "Part_Ref"
            or any(
                kind_of(part) != "Name" or str(part).lower() not in variables
                for part in list_children(element.items[1])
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


def _write_where_condition(
    analysis: SourceEffects,
    routine: Routine,
    references: Sequence[Base],
    loop: Base,
) -> tuple[str | None, set[str]]:
    """
    Write the condition on the element's fields under which the nest reaches any
    of the references.

    Returns the condition in source text and the fields it reads. For
    references that all stand in ``if (points(i) % component == 2) ...``,
    the condition is ``((points(i) % component == 2))``. Returns None and no
    fields where one of the references is reached whatever the fields are.

    A condition that reads anything else is left out, which leaves more
    iterations to be checked than reach the reference.
    """
    # The check runs the loops around each subscript tuple: the nest's own loop
    # is around all of them.
    variables = {str(read_do_statement(loop).items[1].items[1][0]).lower()}
    alternatives: list[str] = []
    fields: set[str] = set()
    for reference in references:
        terms: list[str] = []
        for condition, holds in _list_reach_conditions(reference, loop):
            read = _find_element_fields(analysis, routine, condition, variables)
            if read is not None:
                fields |= read
                terms.append(
                    f"({write_text_of(condition)})"
                    if holds
                    else f".not. ({write_text_of(condition)})"
                )

        if not terms:
            return None, set()

        text = " .and. ".join(terms)
        if text not in alternatives:
            alternatives.append(text)
    return " .or. ".join(f"({text})" for text in alternatives), fields


def _collect_index_resources(
    analysis: SourceEffects, routine: Routine, parts: Iterable[Base]
) -> dict[str, str]:
    """
    Collect the arrays and fields that expressions read index values from: the
    name of each, by its resource.

    For ``points(i) % left + idx(j)`` they are the field ``left`` of ``points``
    and the array ``idx``.
    """
    found: dict[str, str] = {}
    for part in parts:
        found.update(
            (resource, access.binding.name)
            for resource, access in collect_structure_fields(
                analysis, routine.scope, part
            ).items()
        )
        for reference in walk(part, Part_Ref):
            binding = analysis._find_binding(routine.scope, reference.items[0])
            if (
                binding is not None
                and binding.rank
                and not str(binding.dtype).lower().startswith("type")
                and not (
                    kind_of(reference.parent) == "Data_Ref"
                    and reference.parent.items[0] is reference
                )
            ):
                found[binding.root] = binding.name
    return found


def _write_tuple_text(reference: Base) -> str:
    """
    Write the subscript tuple of a reference in lower case, such as ``idx(i)``
    for ``a(idx(i))``.
    """
    return write_text_of(reference.items[1]).lower()


def _is_passed_to_call(reference: Base) -> bool:
    """
    Tell whether a CALL statement passes the element that a reference names as
    it is, as ``call put(v(k))`` and ``call put(x=v(k))`` do.

    ``call put(v(k) + 1)`` passes a value instead.
    """
    argument = reference.parent
    if kind_of(argument) == "Actual_Arg_Spec":
        argument = argument.parent
    return (
        kind_of(argument) == "Actual_Arg_Spec_List"
        and kind_of(argument.parent) == "Call_Stmt"
    )


def _list_scalars_set_otherwise(loop: Base) -> set[str]:
    """
    List the names, in lower case, that a nest may set other than by an
    assignment: the variables of its DO loops, and the variables that its CALL
    statements pass.

    For ``call shift(k, idx(i) + 1)`` in ``do i = 1, n``, they are ``i`` and
    ``k``.
    """
    found = {
        read_loop_iterator(node)[0]
        for node in walk(loop)
        if kind_of(node) == DO_CONSTRUCT
    }
    for call in walk(loop, Call_Stmt):
        for argument in list_children(call.items[1]):
            if kind_of(argument) == "Actual_Arg_Spec":
                argument = argument.items[1]
            if kind_of(argument) == "Name":
                found.add(str(argument).lower())
    return found


def _is_inside(node: Base, loop: Base) -> bool:
    """Tell whether ``node`` is ``loop`` or stands inside it."""
    return node is loop or any(above is loop for above in walk_ancestors(node))


def _list_integer_scalars(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    loops: Sequence[Base],
) -> list[str]:
    """
    List the integer scalars of the procedure that ``nodes`` read.

    The variables of ``loops``, which are DO statements, are left out.
    Returns the names, sorted.
    """
    variables = {
        str(statement.items[1].items[1][0]).lower() for statement in loops
    }
    found: set[str] = set()
    for node in nodes:
        for name in walk(node, Name):
            binding = analysis._find_binding(routine.scope, name)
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


def _find_forwarded_scalars(
    analysis: SourceEffects,
    routine: Routine,
    loop: Base,
    computed: Collection[str],
) -> dict[str, Base]:
    """
    Find the scalars that ``loop`` sets once from values it does not change.

    Such a scalar is ``k`` in:

        do i = 1, n
            k = idx(i)
            a(k) = a(k) + v(i)
        end do

    The assignment stands at the top level of the loop's body or of the body
    of a loop in it, and each scalar maps to its assignment. The values are
    those of loop variables, constants, scalars the loop does not set and
    arrays it does not write, so the scalar is the same function of the
    iteration wherever the body that sets it reads it after the assignment.
    ``computed`` are the scalars that the loop assigns.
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
        for statement in list_loop_body(inner)
    ]

    # The arrays that the loop writes, as resources.
    written: set[str] = set()
    for statement in walk(loop, Assignment_Stmt):
        target = statement.items[0]
        while kind_of(target) in {"Part_Ref", "Data_Ref"}:
            target = target.items[0]

        binding = (
            analysis._find_binding(routine.scope, target)
            if kind_of(target) == "Name"
            else None
        )
        if binding is not None and binding.rank:
            written.add(binding.root)

    # How many assignments of the loop set each scalar.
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

        others = collect_other_names(statement.items[2])
        names = [
            item
            for item in walk(statement.items[2], Name)
            if id(item) not in others
        ]
        values = [analysis._find_binding(routine.scope, item) for item in names]
        if any(str(item).lower() in computed for item in names) or any(
            binding is not None and binding.rank and binding.root in written
            for binding in values
        ):
            continue

        found[name] = statement
    return found


def _is_after(assignment: Base, reference: Base) -> bool:
    """
    Tell whether ``reference`` stands in a statement after ``assignment`` in the
    body of the loop that holds it.
    """
    loop = assignment.parent
    node = next(
        (
            item
            for item in chain((reference,), walk_ancestors(reference))
            if getattr(item, "parent", None) is loop
        ),
        None,
    )
    return node is not None and any(
        item is assignment
        for item in loop.content[: find_index_of(loop.content, node)]
    )


def _substitute_forwarded(text: str, forwarded: Mapping[str, Base]) -> str:
    """
    Write a subscript with each forwarded scalar as the value it was set to.

    Where ``k = idx(i)`` is forwarded, ``k`` becomes ``(idx(i))``.
    """
    for name, statement in forwarded.items():
        text = re.sub(
            rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)",
            f"({write_text_of(statement.items[2])})",
            text,
        )
    return text
