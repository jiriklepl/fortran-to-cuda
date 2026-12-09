"""Calls that would hand a procedure a copy of an array where the procedure sees to the array itself.

A dummy array that is CONTIGUOUS, of explicit shape or of assumed size takes
an actual argument that is not known to be contiguous through a copy: the
caller packs the array into a temporary before the call and unpacks it after.
gfortran 11 does so for a CONTIGUOUS dummy even where the array is contiguous
when the program runs. A procedure that sees to its own arrays (a selected or
a followed one, or a host procedure that only hands its arrays on to them) is
then handed the temporary, of which the domain knows nothing: its statements
take their values from the host, where they may be stale, its entries bind the
temporary, and what they leave of it on the device is lost when the temporary
is unpacked from the host's values, while the domain keeps a registration at
storage that is freed. The audit counts an array handed whole to such a
procedure as the procedure's business, which holds only where no copy is
made.

``copied_calls`` finds such calls, which ``compiler.resident.copies`` writes
anew in the resident sources. Where the arrays turn out contiguous when the
call runs, a CONTIGUOUS pointer hands each over as it stands, and nothing is
copied. Otherwise the call manages a temporary of its own, which the domain
knows of: the call brings the array back from the device, copies it in,
hands the temporary over, brings the temporary back, copies it back to the
array as host code that hands the array to the host, and releases the
temporary from the domain before it is deallocated.

A section that such a dummy takes is a copy too. The audit sees the array
used at the call: the statement brings the array back and, where the callee
may change it and entries run in the call, the stay on the device ends before
it. Only a section that such a callee reads alone leaves the device with a
registration of the freed copy, which a later copy at the same address would
be taken for: its call manages a temporary as well, which it releases. Where
no temporary can stand in (a function reference, an optional dummy, ...), the
stay on the device ends before the statement instead.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.Fortran2003 import Data_Ref
from fparser.two.utils import Base

from compiler.frontend.component_bindings import source_scope_for
from compiler.frontend.source_effects import Binding, Routine, Scope, SourceEffects
from compiler.frontend.syntax import children_of, item_span, kind_of, statement_of
from compiler.scopes.numerical import known_access
from compiler.scopes.reach import closure
from compiler.scopes.resident_calls import bound_targets, call_sites, object_type, procedure_of
from compiler.scopes.resident_export import host_statement_id
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import HostRecord
from compiler.scopes.resident_parts import one_index, whole_part
from compiler.scopes.resident_syntax import spelling_of, subscripts_of, text_of
from compiler.scopes.resident_uses import associated_array

# The types of the arrays a call copies into a temporary of its own, or points at, declared as
# ``type(kind(array))``.
_COPIED_TYPES = frozenset({"real", "integer", "logical", "complex"})
# How an actual argument hands an array over (see ``_Actual``).
_WHOLE, _SECTION, _COMPONENT = "whole", "section", "component"


class CopiedArgument(TypedDict):
    """An actual argument that a call would hand over through a copy (see ``CopiedCall``)."""

    # Its place among the actual arguments, from zero; its text; the name of the array it is or is a part of.
    position: int
    actual: str
    array: str
    type: str
    rank: int
    # Whether the callee may read what it is handed, and may change it: a temporary takes the actual's values
    # before the call and gives them back after.
    copy_in: bool
    copy_back: bool
    # Whether the call brings the array back from the device and hands it to the host itself: it does for an
    # array that it hands whole, which the audit leaves to the callee. A section the audit sees as used at the
    # call, which gets that access there.
    access: bool
    # Whether the actual is a pointer: it may be pointed at, and a temporary holds on to its target, which the
    # callee may point it away from.
    pointer: bool
    # Whether it is handed whole (an array, or an array component of one object), not as a section, and
    # whether it joins the test of contiguity when the call runs: an array handed whole, of a type a pointer is
    # declared with here, that is surely there.
    whole: bool
    tested: bool


class CopiedCall(TypedDict):
    """A statement whose call hands procedures that see to their arrays copies, and what stands in for them."""

    procedure: str
    source: str
    first_line: int
    last_line: int
    callees: list[str]
    # The statement, its id as the audit gives it (see ``host_statement_id``), and the call: its syntax class and
    # its text in lower case without blanks.
    text: str
    id: str
    kind: str
    call: str
    arguments: list[CopiedArgument]
    # Where no temporary can stand in for a copy: why. The stay on the device ends before the statement where
    # the copy is made.
    leave: NotRequired[str]


class _Actual(NamedTuple):
    """The array an actual argument hands over, and how: ``_WHOLE``, as a ``_SECTION`` of it that is copied, or as
    an array ``_COMPONENT`` of one object named whole; with the rank of what it hands over."""

    form: str
    binding: Binding
    # The name of the array as the source writes it (for a component, the whole reference).
    name: str
    rank: int


class _Handed(NamedTuple):
    """An actual argument that a procedure the call may reach takes through a copy."""

    position: int
    actual: _Actual
    value: Base
    # Whether one of the dummies it may be for may read it, may change it, and may be absent.
    copy_in: bool
    copy_back: bool
    optional: bool


class _Site(NamedTuple):
    """A call or a reference, in a procedure, that hands procedures copies, by the place of each actual."""

    routine: Routine
    node: Base
    callees: list[str]
    handed: dict[int, _Handed]


def _takes_copies(dummy: Binding | None) -> bool:
    """Whether a dummy takes an array that is not known to be contiguous through a copy.

    So does one that is CONTIGUOUS and of assumed shape, one of explicit
    shape and one of assumed size; not a pointer or an allocatable array,
    nor one of assumed shape without CONTIGUOUS, which take the actual's
    descriptor.
    """
    return dummy is not None and bool(dummy.rank) and not dummy.attributes & {"pointer", "allocatable"} and (
        "contiguous" in dummy.attributes
        or any(kind_of(axis) in {"Explicit_Shape_Spec", "Assumed_Size_Spec"} for axis in dummy.shape_nodes))


def _contiguous(binding: Binding) -> bool:
    """Whether an array is contiguous by its declaration: one of assumed size is, besides ``Binding.contiguous``."""
    return binding.contiguous or any(kind_of(axis) == "Assumed_Size_Spec" for axis in binding.shape_nodes)


def _array(analysis: SourceEffects, routine: Routine, scope: Scope, name: Base) -> Binding | None:
    """The array a name of a procedure stands for, an associate name for the array it is associated with."""
    binding = analysis._binding(scope, name)
    if binding is None:
        binding = associated_array(analysis, routine, name)
    return binding if binding is not None and binding.rank else None


def _actual(analysis: SourceEffects, routine: Routine, scope: Scope, value: Base) -> _Actual | None:
    """The array an actual argument hands over where a copy of it may be made; None where none is.

    None for anything but an array, for an element (the dummy begins
    there), an expression (whose value stands in storage of its own), and a
    section of a contiguous array that is handed over as it stands (see
    ``_part``). An array component of one object counts whole, its sections
    as sections.
    """
    kind = kind_of(value)
    if kind == "Name":
        binding = _array(analysis, routine, scope, value)
        return _Actual(_WHOLE, binding, str(value), binding.rank) if binding is not None else None
    if kind == "Part_Ref" and kind_of(value.items[0]) == "Name":
        binding = _array(analysis, routine, scope, value.items[0])
        return _part(analysis, scope, binding, value, str(value.items[0]), _WHOLE) if binding is not None else None
    if kind == "Data_Ref" and kind_of(value.items[-1]) in {"Name", "Part_Ref"}:
        last = value.items[-1]
        whole = value if kind_of(last) == "Name" else Data_Ref(" % ".join(
            [*(str(part) for part in value.items[:-1]), str(last.items[0])]))
        access = known_access(analysis, scope, whole)
        if access is None or not access.binding.rank or getattr(access.root_binding, "rank", 0):
            return None
        if kind_of(last) == "Name":
            return _Actual(_COMPONENT, access.binding, text_of(value), access.binding.rank)
        return _part(analysis, scope, access.binding, last, text_of(whole), _COMPONENT)
    return None


def _part(analysis: SourceEffects, scope: Scope, binding: Binding, reference: Base, name: str, whole: str
          ) -> _Actual | None:
    """What a reference with subscripts hands over of an array: all of it (``whole``), a section, or nothing that
    is copied (an element, or a section of a contiguous array that is simply contiguous)."""
    subscripts = subscripts_of(reference)
    if len(subscripts) != binding.rank:
        return None
    rank = sum(not one_index(analysis, scope, item) for item in subscripts)
    if not rank:
        return None
    if all(_colon(item) for item in subscripts):
        return _Actual(whole, binding, name, rank)
    if whole_part(analysis, scope, binding, reference) or _contiguous(binding) and _simply_contiguous(
            analysis, scope, subscripts):
        return None
    return _Actual(_SECTION, binding, name, rank)


def _colon(subscript: Base) -> bool:
    """Whether a subscript is a colon alone: all of its dimension."""
    return kind_of(subscript) == "Subscript_Triplet" and all(part is None for part in subscript.items)


def _simply_contiguous(analysis: SourceEffects, scope: Scope, subscripts: tuple[Base, ...]) -> bool:
    """Whether the subscripts of a section of a contiguous array make it simply contiguous (Fortran 2008, 6.5.4).

    Colons, then a triplet without a stride, then single indices: such a
    section is handed over as it stands, with gfortran 11 as with later ones.
    """
    triplets = [place for place, item in enumerate(subscripts) if kind_of(item) == "Subscript_Triplet"]
    if not triplets:
        return False
    last = triplets[-1]
    return all(_colon(item) for item in subscripts[:last]) and subscripts[last].items[2] is None \
        and all(one_index(analysis, scope, item) for item in subscripts[last + 1:])


def _arguments(node: Base) -> list[tuple[str | None, Base]]:
    """The actual arguments of a call or a reference, each with its keyword in lower case, if it has one."""
    listed = node.items[1]
    found: list[tuple[str | None, Base]] = []
    for item in () if listed is None else children_of(listed) if kind_of(listed).endswith("_List") else (listed,):
        if kind_of(item) in {"Actual_Arg_Spec", "Component_Spec"} and item.items[0] is not None:
            found.append((str(item.items[0]).lower(), item.items[1]))
        else:
            found.append((None, item))
    return found


def _associated(callee: Routine, node: Base, first: int = 0) -> list[tuple[int, Base, Binding | None]] | None:
    """Each actual argument of a call with its place and the callee's dummy it is for; None where they do not fit.

    ``first`` is the place of the first actual argument among the dummies:
    one where the object of a type-bound call is passed ahead of them.
    """
    dummies = callee.arguments[first:]
    found: list[tuple[int, Base, Binding | None]] = []
    for position, (keyword, value) in enumerate(_arguments(node)):
        if keyword is None:
            if position >= len(dummies):
                return None
            keyword = dummies[position]
        elif keyword not in dummies:
            return None
        found.append((position, value, callee.scope.bindings.get(keyword)))
    return found


def _reached(facts: ExportFacts, routine: Routine, node: Base, names: Iterable[str]
             ) -> Iterator[tuple[str, list[tuple[int, Base, Binding | None]]]]:
    """Each procedure a call or a reference may reach, with its actual arguments and the dummies they are for."""
    analysis = facts.analysis
    designator = node.items[0]
    if kind_of(designator) == "Procedure_Designator":
        targets = bound_targets(facts, object_type(analysis, routine, designator.items[0]),
                                str(designator.items[2]).lower()) or set()
        reached = sorted((name, int(first)) for name, first in targets)
    else:
        reached = [(name, 0) for name in sorted(set(names))]
    for name, first in reached:
        callee = procedure_of(analysis, name)
        associated = _associated(callee, node, first) if callee is not None else None
        if associated is not None:
            yield name, associated


def _copy_sites(facts: ExportFacts, callers: Iterable[str], wanted: Collection[str], launching: Collection[str]
                ) -> list[_Site]:
    """The calls and references of the callers that hand a procedure of ``wanted`` a copy that matters.

    That is any array a dummy takes through a copy, where it is not
    contiguous by its declaration, and a section of one that a procedure in
    whose call entries may run (``launching``) only reads: one it may change
    makes the stay on the device end before the call (see ``HostAudit``).
    """
    analysis = facts.analysis
    sites: list[_Site] = []
    for name in callers:
        routine = procedure_of(analysis, name)
        if routine is None or routine.execution is None:
            continue
        for site in call_sites(facts, routine):
            scope = source_scope_for(analysis, site.node, routine.scope)
            reached: list[str] = []
            handed: dict[int, _Handed] = {}
            for callee, associated in _reached(facts, routine, site.node, site.names):
                if callee not in wanted:
                    continue
                for position, value, dummy in associated:
                    if dummy is None or not _takes_copies(dummy):
                        continue
                    actual = _actual(analysis, routine, scope, value)
                    if actual is None or actual.form != _SECTION and _contiguous(actual.binding) \
                            or actual.form == _SECTION and (dummy.intent != "in" or callee not in launching):
                        continue
                    known = handed.get(position)
                    handed[position] = _Handed(
                        position, actual, value, dummy.intent != "out" or bool(known and known.copy_in),
                        dummy.intent != "in" or bool(known and known.copy_back),
                        "optional" in dummy.attributes or bool(known and known.optional))
                    if callee not in reached:
                        reached.append(callee)
            if handed:
                sites.append(_Site(routine, site.node, reached, handed))
    return sites


def copied_calls(facts: ExportFacts, seeing: Collection[str], launching: Collection[str],
                 forwarders: Mapping[str, HostRecord]) -> list[CopiedCall]:
    """The calls that would hand copies to procedures that see to their arrays, one record per call's text.

    ``seeing`` are the procedures that see to their own arrays: the selected
    and the followed ones. A host procedure behind their calls
    (``forwarders``) that hands arrays on to them, in turn, is handed copies
    the same way. Looked at are the calls in all these procedures, which may
    run while values are kept on the device.
    """
    chosen = set(seeing)
    # What each host procedure behind the calls reaches through the host procedures it calls, itself among them.
    reach = {name: set(closure([name], lambda current: forwarders[current]["calls"] if current in forwarders else ()))
             for name in forwarders}
    carriers = {name for name, reached in reach.items() if reached & chosen}
    launched = set(launching) | {name for name, reached in reach.items() if reached & set(launching)}
    calls: list[CopiedCall] = []
    for site in _copy_sites(facts, sorted(chosen | set(forwarders)), chosen | carriers, launched):
        record = _call_record(site, [item for _position, item in sorted(site.handed.items())])
        # Calls of one text in one procedure are written alike: where the first is found, so are the others.
        if not any((known["procedure"], known["call"]) == (record["procedure"], record["call"]) for known in calls):
            calls.append(record)
    return calls


def _call_record(site: _Site, handed: list[_Handed]) -> CopiedCall:
    """The record of a call that hands copies: the temporaries it manages, or why the stay ends before it."""
    statement = statement_of(site.node)
    first, last = item_span(statement)
    arguments: list[CopiedArgument] = []
    leave: list[str] = []
    if kind_of(site.node) != "Call_Stmt":
        leave.append("a function reference hands them")
    if any(kind_of(value) == "Alt_Return_Spec" for _keyword, value in _arguments(site.node)):
        leave.append("the call has alternate returns")
    for item in handed:
        binding = item.actual.binding
        absent = "optional" in binding.attributes or "pointer" in binding.attributes and item.optional
        if item.actual.form == _COMPONENT:
            leave.append(f"{item.actual.name} is an array component that need not be contiguous")
        elif binding.dtype not in _COPIED_TYPES:
            leave.append(f"{item.actual.name} is of type {binding.dtype}")
        elif absent:
            leave.append(f"{item.actual.name} may be absent")
        arguments.append({"position": item.position, "actual": text_of(item.value), "array": item.actual.name,
                          "type": binding.dtype, "rank": item.actual.rank, "copy_in": item.copy_in,
                          "copy_back": item.copy_back, "access": item.actual.form == _WHOLE,
                          "pointer": item.actual.form != _SECTION and "pointer" in binding.attributes,
                          "whole": item.actual.form != _SECTION,
                          "tested": item.actual.form != _SECTION and binding.dtype in _COPIED_TYPES and not absent})
    text = text_of(statement)
    record: CopiedCall = {"procedure": site.routine.qualified, "source": str(site.routine.scope.path),
                          "first_line": first, "last_line": last, "callees": site.callees, "text": text,
                          "id": host_statement_id(site.routine.qualified, text), "kind": kind_of(site.node),
                          "call": spelling_of(site.node), "arguments": arguments}
    if leave:
        record["leave"] = "; ".join(leave)
    return record
