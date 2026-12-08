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

``copied_calls`` finds such calls and one of two ways out for each, which
``compiler.resident.copies`` writes into the resident sources:

- Where the array is a dummy of the caller and every call of the caller hands
  it a contiguous array, the dummy is declared CONTIGUOUS. Then nothing is
  copied anywhere, the call stays as it is, and the audit is right.
- Otherwise the call manages a temporary of its own, which the domain knows
  of: the call brings the array back from the device, copies it in, hands the
  temporary over, brings the temporary back, copies it back to the array as
  host code that hands the array to the host, and releases the temporary from
  the domain before it is deallocated.

A section that such a dummy takes is a copy too. The audit sees the array
used at the call: the statement brings the array back and, where the callee
may change it and entries run in the call, the stay on the device ends before
it. Only a section that such a callee reads alone leaves the device with a
registration of the freed copy, which a later copy at the same address would
be taken for: its call manages a temporary as well, which it releases. Where
no temporary can stand in (a function reference, an optional dummy, ...), the
stay on the device ends before the statement.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.Fortran2003 import Data_Ref, Name
from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import source_scope_for
from compiler.frontend.source_effects import Binding, Routine, Scope, SourceEffects
from compiler.frontend.source_inputs import SourceInputs
from compiler.frontend.syntax import ancestors, children_of, item_span, kind_of, part_of, statement_of
from compiler.ir import CompilationError
from compiler.scopes.numerical import known_access
from compiler.scopes.reach import closure
from compiler.scopes.resident_calls import bound_targets, call_sites, callees, object_type, procedure_of
from compiler.scopes.resident_export import host_statement_id
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import HostRecord
from compiler.scopes.resident_parts import one_index, whole_part
from compiler.scopes.resident_syntax import spelling_of, subscripts_of, text_of
from compiler.scopes.resident_uses import associated_array

# The types of the arrays a call copies into a temporary of its own, declared as ``type(kind(array))``.
_COPIED_TYPES = frozenset({"real", "integer", "logical", "complex"})
# How an actual argument hands an array over (see ``_Actual``).
_WHOLE, _SECTION, _COMPONENT = "whole", "section", "component"
# The statements in which a procedure's name only makes it known under a name, and those that open and close
# a procedure, which name it (see ``_place``); an interface body describes a procedure of its own.
_NAMING = frozenset({"Use_Stmt", "Access_Stmt"})
_HEADINGS = frozenset({"Subroutine_Stmt", "Function_Stmt", "End_Subroutine_Stmt", "End_Function_Stmt"})
_BODIES = frozenset({"Subroutine_Body", "Function_Body"})
# What has statements of its own: a procedure or a main program.
_UNITS = frozenset({"Subroutine_Subprogram", "Function_Subprogram", "Main_Program"})


class ContiguousDummy(TypedDict):
    """A dummy array that the resident sources declare CONTIGUOUS: every call of its procedure hands it one."""

    procedure: str
    dummy: str
    source: str


class CopiedArgument(TypedDict):
    """An actual argument that a call hands over through a temporary of its own (see ``CopiedCall``)."""

    # Its place among the actual arguments, from zero; its text; the name of the array it is or is a part of.
    position: int
    actual: str
    array: str
    type: str
    rank: int
    # Whether the callee may read what it is handed, and may change it: the temporary takes the actual's
    # values before the call and gives them back after.
    copy_in: bool
    copy_back: bool
    # Whether the call brings the array back from the device and hands it to the host itself: it does for an
    # array that it hands whole, which the audit leaves to the callee. A section the audit sees as used at the
    # call, which gets that access there.
    access: bool
    # Whether the actual is a pointer: the call holds on to its target, which the callee may point it away from.
    pointer: bool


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
    # Where no temporary can stand in for a copy: why. The stay on the device ends before the statement.
    leave: NotRequired[str]


class RefusedDummy(TypedDict):
    """A dummy that a call hands on whole to one that takes a copy, and why it cannot be declared CONTIGUOUS."""

    procedure: str
    dummy: str
    source: str
    reason: str


class Copies(TypedDict):
    """What ``copied_calls`` finds."""

    contiguous: list[ContiguousDummy]
    calls: list[CopiedCall]
    refused: list[RefusedDummy]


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


def _loose_dummy(routine: Routine, name: str, binding: Binding) -> bool:
    """Whether a name is a dummy of the procedure of assumed shape, without CONTIGUOUS and no pointer."""
    return name.lower() in routine.arguments and not binding.attributes & {"pointer", "contiguous"} \
        and bool(binding.shape_nodes) and all(kind_of(axis) == "Assumed_Shape_Spec" for axis in binding.shape_nodes)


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
                 forwarders: Mapping[str, HostRecord]) -> Copies:
    """The dummies to declare CONTIGUOUS and the calls to give temporaries, for the copies calls would make.

    ``seeing`` are the procedures that see to their own arrays: the selected
    and the followed ones. A host procedure behind their calls
    (``forwarders``) that hands arrays on to them, in turn, is handed copies
    the same way. Looked at are the calls in all these procedures, which may
    run while values are kept on the device. A dummy that is handed on whole
    is declared CONTIGUOUS where it can be (see ``_contiguous_dummies``);
    each other call gets a record of its own. ``refused`` says why a dummy
    handed on whole cannot be declared CONTIGUOUS.
    """
    analysis = facts.analysis
    chosen = set(seeing)
    # What each host procedure behind the calls reaches through the host procedures it calls, itself among them.
    reach = {name: set(closure([name], lambda current: forwarders[current]["calls"] if current in forwarders else ()))
             for name in forwarders}
    carriers = {name for name, reached in reach.items() if reached & chosen}
    launched = set(launching) | {name for name, reached in reach.items() if reached & set(launching)}
    sites = _copy_sites(facts, sorted(chosen | set(forwarders)), chosen | carriers, launched)
    wanted = {(site.routine.qualified, item.actual.name.lower()) for site in sites for item in site.handed.values()
              if item.actual.form == _WHOLE and _loose_dummy(site.routine, item.actual.name, item.actual.binding)}
    declared, refused = _contiguous_dummies(facts, wanted)
    calls: list[CopiedCall] = []
    for site in sites:
        handed = [item for _position, item in sorted(site.handed.items()) if item.actual.form != _WHOLE
                  or (site.routine.qualified, item.actual.name.lower()) not in declared]
        record = _call_record(site, handed) if handed else None
        # Calls of one text in one procedure are written alike: where the first is found, so are the others.
        if record is not None and not any((known["procedure"], known["call"]) == (record["procedure"], record["call"])
                                          for known in calls):
            calls.append(record)
    contiguous: list[ContiguousDummy] = [
        {"procedure": procedure, "dummy": dummy, "source": str(analysis.routines[procedure].scope.path)}
        for procedure, dummy in sorted(declared)]
    return {"contiguous": contiguous, "calls": calls,
            "refused": [{"procedure": procedure, "dummy": dummy, "reason": reason,
                         "source": str(_path(analysis, procedure))}
                        for (procedure, dummy), reason in sorted(refused.items()) if (procedure, dummy) in wanted]}


def _path(analysis: SourceEffects, procedure: str) -> Path:
    """The source a procedure stands in."""
    routine = procedure_of(analysis, procedure)
    assert routine is not None, procedure
    return routine.scope.path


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
        if item.actual.form == _COMPONENT:
            leave.append(f"{item.actual.name} is an array component that need not be contiguous")
        elif binding.dtype not in _COPIED_TYPES:
            leave.append(f"{item.actual.name} is of type {binding.dtype}")
        elif "optional" in binding.attributes or "pointer" in binding.attributes and item.optional:
            leave.append(f"{item.actual.name} may be absent")
        arguments.append({"position": item.position, "actual": text_of(item.value), "array": item.actual.name,
                          "type": binding.dtype, "rank": item.actual.rank, "copy_in": item.copy_in,
                          "copy_back": item.copy_back, "access": item.actual.form == _WHOLE,
                          "pointer": item.actual.form == _WHOLE and "pointer" in binding.attributes})
    text = text_of(statement)
    record: CopiedCall = {"procedure": site.routine.qualified, "source": str(site.routine.scope.path),
                          "first_line": first, "last_line": last, "callees": site.callees, "text": text,
                          "id": host_statement_id(site.routine.qualified, text), "kind": kind_of(site.node),
                          "call": spelling_of(site.node), "arguments": arguments}
    if leave:
        record["leave"] = "; ".join(leave)
    return record


def _contiguous_dummies(facts: ExportFacts, wanted: Collection[tuple[str, str]]
                        ) -> tuple[set[tuple[str, str]], dict[tuple[str, str], str]]:
    """The dummies, as ``(procedure, dummy)``, that can be declared CONTIGUOUS so that no call copies them.

    Every call of the procedure must hand the dummy a contiguous array: an
    allocatable array, one of explicit or of assumed size (an automatic array
    among them), one that is CONTIGUOUS, a section of such an array that is
    simply contiguous (see ``_part``), or an expression. A dummy of the caller
    that a call hands on whole, of assumed shape, can be declared CONTIGUOUS
    in turn, and must be: each one found so is declared too, and one that
    cannot be keeps those it is handed on to from being declared. All calls
    of the procedure must be known (see ``_calls``). Returns the dummies to
    declare, those of ``wanted`` that can be and all they need, and why each
    other one looked at cannot be.
    """
    analysis = facts.analysis
    # By dummy: the dummies of the callers that its calls hand it, or why it cannot be declared CONTIGUOUS.
    known: dict[tuple[str, str], list[tuple[str, str]] | str] = {}
    pending = sorted(set(wanted))
    while pending:
        calls = _calls(facts, {procedure for procedure, _dummy in pending})
        found: set[tuple[str, str]] = set()
        for key in pending:
            procedure, dummy = key
            listed = calls[procedure]
            reason = _declarable(analysis, procedure, dummy) or (listed if isinstance(listed, str) else None)
            providers: list[tuple[str, str]] = []
            for caller, node in () if reason is not None or isinstance(listed, str) else listed:
                given = _given(analysis, caller, node, procedure, dummy)
                if isinstance(given, str):
                    reason = given
                    break
                providers += given
            known[key] = reason if reason is not None else providers
            found.update(providers)
        pending = sorted(found - set(known))
    refused = {key for key, value in known.items() if isinstance(value, str)}
    changed = True
    while changed:
        changed = False
        for key, value in known.items():
            if key not in refused and not isinstance(value, str) and any(item in refused for item in value):
                refused.add(key)
                changed = True
    declared = set(closure([key for key in sorted(wanted) if key not in refused],
                           lambda key: [] if isinstance(known[key], str) else known[key]))
    reasons = {key: value if isinstance(value, str) else "a call hands it a dummy that cannot be declared CONTIGUOUS"
               for key, value in known.items() if key in refused}
    return declared, reasons


def _declarable(analysis: SourceEffects, procedure: str, dummy: str) -> str | None:
    """Why a dummy cannot be declared CONTIGUOUS where its procedure stands, or None where it can.

    It can be in a subroutine of a module or of another procedure, without
    ENTRY statements, whose type declarations name it.
    """
    routine = analysis.routines.get(procedure)
    if routine is None or routine.source_kind not in {"module", "internal"}:
        return "its procedure is no subroutine of a module or of another procedure"
    if any(kind_of(node) == "Entry_Stmt" for node in walk(routine.scope.node)):
        return "its procedure has ENTRY statements"
    specification = children_of(part_of(routine.scope.node, "Specification_Part"))
    if not any(str(entity.items[0]).lower() == dummy for statement in specification
               if kind_of(statement) == "Type_Declaration_Stmt" for entity in children_of(statement.items[2])):
        return "no type declaration of its procedure names it"
    return None


def _given(analysis: SourceEffects, caller: Routine, node: Base, procedure: str, dummy: str
           ) -> list[tuple[str, str]] | str:
    """What a call hands a dummy: the dummies of the caller that must be CONTIGUOUS for it to be contiguous (none
    where it is so by its declaration), or why it need not be contiguous."""
    associated = _associated(analysis.routines[procedure], node)
    if associated is None:
        return f"a call in {caller.qualified} does not fit its procedure"
    value = next((value for _position, value, binding in associated
                  if binding is not None and binding.name.lower() == dummy), None)
    if value is None:
        return []
    actual = _actual(analysis, caller, source_scope_for(analysis, node, caller.scope), value)
    if actual is None and kind_of(value) == "Data_Ref":
        return f"{caller.qualified} hands it {text_of(value)}, of which it is not known whether it is contiguous"
    if actual is None or actual.form != _SECTION and _contiguous(actual.binding):
        return []
    if actual.form == _WHOLE and _loose_dummy(caller, actual.name, actual.binding):
        return [(caller.qualified, actual.name.lower())]
    return f"{caller.qualified} hands it {text_of(value)}, which need not be contiguous"


def _calls(facts: ExportFacts, procedures: Collection[str]) -> dict[str, list[tuple[Routine, Base]] | str]:
    """Every CALL statement of the sources that calls each of the procedures, or why not all are known.

    The sources are the whole application, so every call of a procedure
    stands in them. Each place where its name stands, or a name that a USE
    or a generic interface gives it, must be a CALL statement that calls it
    and no other procedure, in a procedure the analysis looked at, or a
    statement that only makes the procedure known: its own heading and end, a
    USE, an access statement, a generic interface. Anything else, such as a
    pointer assignment, an actual argument or a type-bound procedure, may
    lead calls to the procedure that are not seen.
    """
    analysis = facts.analysis
    words = _words(analysis, procedures)
    every = {word for found in words.values() for word in found}
    owners = {id(routine.scope.node): routine
              for routine in {**analysis.numerical_helpers, **analysis.routines}.values()}
    calls: dict[str, list[tuple[Routine, Base]]] = {procedure: [] for procedure in procedures}
    reasons: dict[str, str] = {}
    for tree in _trees(analysis, every):
        for name in walk(tree, Name):
            spelled = str(name).lower()
            for procedure, found in words.items():
                if spelled not in found or procedure in reasons:
                    continue
                place = _place(facts, owners, name, procedure)
                if isinstance(place, str):
                    reasons[procedure] = place
                elif place is not None:
                    calls[procedure].append(place)
    return {procedure: reasons.get(procedure, calls[procedure]) for procedure in procedures}


def _place(facts: ExportFacts, owners: Mapping[int, Routine], name: Base, procedure: str
           ) -> tuple[Routine, Base] | str | None:
    """What a name that may stand for the procedure is: one of its calls, why calls may not all be seen, or
    None where it only makes the procedure known or means another one."""
    parent = name.parent
    around = list(ancestors(name))
    kinds = {kind_of(node) for node in around}
    if kinds & _NAMING:
        return None
    if "Interface_Block" in kinds:
        return f"an interface body names {name}" if kinds & _BODIES else None
    if kind_of(parent) in _HEADINGS and parent.items[1] is name:
        return None
    if kind_of(parent) != "Call_Stmt" or parent.items[0] is not name:
        return f"{name} stands where calls may come through it unseen: {text_of(statement_of(name))}"
    unit = next((node for node in around if kind_of(node) in _UNITS), None)
    routine = owners.get(id(unit)) if unit is not None else None
    if routine is None:
        return f"a call by {name} stands where the analysis does not look"
    try:
        reached = callees(facts, routine, parent)
    except CompilationError:
        return f"a call by {name} in {routine.qualified} is not resolved"
    if procedure not in reached:
        return None
    if len(reached) != 1:
        return f"a call by {name} in {routine.qualified} may reach other procedures"
    return routine, parent


def _words(analysis: SourceEffects, procedures: Collection[str]) -> dict[str, set[str]]:
    """The names each procedure may be called by: its own, the generic names that stand for it, and what a USE
    renames one of these to."""
    scopes = [*analysis.modules.values(),
              *(routine.scope for routine in {**analysis.numerical_helpers, **analysis.routines}.values())]
    words: dict[str, set[str]] = {}
    for procedure in procedures:
        found = {procedure.rsplit("::", 1)[-1]}
        while True:
            more = {generic for scope in scopes for generic, specifics in scope.generics.items()
                    if any(f"{module}::{name}" == procedure or name in found for module, name in specifics)}
            more |= {local for scope in scopes for local, (_module, remote) in scope.imports.items()
                     if remote in found}
            if more <= found:
                break
            found |= more
        words[procedure] = found
    return words


def _root(node: Base) -> Base:
    """The tree a node stands in."""
    while getattr(node, "parent", None) is not None:
        node = node.parent
    return node


def _trees(analysis: SourceEffects, words: Collection[str]) -> Iterator[Base]:
    """The trees of the sources whose text holds one of the words, the analysis's own where it holds them."""
    held = {str(scope.path): _root(scope.node)
            for scope in [*analysis.modules.values(), *(routine.scope for routine in analysis.routines.values())]}
    unread = [Path(path) for path in analysis.sources if path not in held]
    inputs = SourceInputs(unread) if unread else None
    for path in analysis.sources:
        text = Path(path).read_text(errors="replace").lower()
        if not any(word in text for word in words):
            continue
        if path in held:
            yield held[path]
        elif inputs is not None:
            yield inputs.parse(Path(path))
