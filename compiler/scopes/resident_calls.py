"""Which procedures of the sources a call may reach.

A call names its procedure, goes through a binding of a derived type, or
through a dummy procedure. Each is resolved as far as the sources say, and
never to less than the call reaches.
"""
from __future__ import annotations

import re

from fparser.two.Fortran2003 import Call_Stmt, Function_Reference, Part_Ref, Structure_Constructor
from fparser.two.utils import Base, walk

from compiler.frontend.call_bindings import resolve_original_call
from compiler.frontend.component_bindings import member_of
from compiler.frontend.source_effects import Routine, SourceEffects
from compiler.frontend.syntax import children_of, kind_of
from compiler.ir import CompilationError
from compiler.scopes.resident_facts import BoundProcedures, CallSite, ExportFacts
from compiler.scopes.resident_syntax import DERIVED_TYPE, FUNCTION_NAMES


def _bound(facts: ExportFacts) -> BoundProcedures:
    """What the derived types of the sources bind (``_bound_procedures``), worked out once."""
    if facts.bound_procedures is None:
        facts.bound_procedures = _bound_procedures(facts.analysis)
    return facts.bound_procedures


def _bound_procedures(analysis: SourceEffects) -> BoundProcedures:
    """The procedures the derived types of the sources bind, by type and binding name, and each type's parent.

    A type and a binding name map to the procedures bound under the name in
    types of that name, each with whether the object is passed as its first
    argument, or to None when one of them is not known here (bound to a
    procedure of another module, or with a PASS attribute that names another
    argument). A generic binding stands for its specific ones, which
    ``bound_targets`` resolves.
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
            extended = re.search(r"\bextends\s*\(\s*(\w+)\s*\)", str(header.items[0] or "").lower())
            if extended:
                parents.setdefault(owner, set()).add(extended[1])
            for binding in walk(definition):
                if kind_of(binding) == "Generic_Binding":
                    names = binding.items[2]
                    generics.setdefault((owner, str(binding.items[1]).lower()), set()).update(
                        str(item).lower() for item in (children_of(names) if kind_of(names) != "Name" else (names,)))
                    continue
                if kind_of(binding) != "Specific_Binding":
                    continue
                key = owner, str(binding.items[3]).lower()
                attributes = {item.split("(")[0].strip() for item in str(binding.items[1] or "").lower().split(",")}
                if "deferred" in attributes:
                    # Its implementations are the bindings of the same name in the extending types.
                    found.setdefault(key, set())
                    continue
                procedure = module + "::" + str(binding.items[4] or binding.items[3]).lower()
                known = procedure in analysis.routines or procedure in analysis.numerical_helpers
                if not known or "pass" in attributes or found.get(key, set()) is None:
                    found[key] = None
                else:
                    found.setdefault(key, set()).add((procedure, "nopass" not in attributes))
    return {"specific": found, "generic": generics, "parents": parents}


def bound_targets(facts: ExportFacts, declared: str | None, name: str) -> set[tuple[str, bool]] | None:
    """What a call through the binding ``name`` of an object declared ``declared`` may reach, or None if unknown.

    The object may be of the declared type, where the binding may be inherited
    from any type it extends, or of a type that extends it and binds the name
    anew. With no declared type (the object is a component, say) every type of
    the sources counts. That is more than the call reaches and never less.
    """
    bound = _bound(facts)
    owners = {owner for owner, _name in (*bound["specific"], *bound["generic"])}
    if declared is not None:
        family: set[str] = set()
        pending = [declared]
        while pending:
            owner = pending.pop()
            if owner not in family:
                family.add(owner)
                pending += bound["parents"].get(owner, ())
        pending = [declared]
        while pending:
            owner = pending.pop()
            children = [child for child, above in bound["parents"].items() if owner in above and child not in family]
            family.update(children)
            pending += children
        owners &= family
    targets: set[tuple[str, bool]] = set()
    names = [name]
    seen: set[str] = set()
    while names:
        current = names.pop()
        if current in seen:
            continue
        seen.add(current)
        for owner in owners:
            names += bound["generic"].get((owner, current), ())
            specific = bound["specific"].get((owner, current), set())
            if specific is None:
                return None
            targets |= specific
    return targets


def may_be_ours(facts: ExportFacts, routine: Routine, name: str) -> bool:
    """Whether a call that did not resolve may still reach a procedure of the sources.

    A dummy procedure may be any of them. Another name is one of them only if
    the sources define a procedure of that name; else it is an intrinsic or a
    library's, which sees no array it is not handed.
    """
    if facts.procedure_names is None:
        analysis = facts.analysis
        facts.procedure_names = {key.rsplit("::", 1)[-1] for key in (*analysis.routines, *analysis.numerical_helpers)}
    return name in routine.scope.procedure_arguments or name in facts.procedure_names


def given_procedures(facts: ExportFacts, routine: Routine, name: str) -> tuple[str, ...]:
    """The procedures a dummy procedure of ``routine`` stands for: what each call of the routine gives it.

    The sources are the whole application, so the calls of a procedure are
    all in them, whatever name a USE or a generic interface calls it by.
    Empty where a call gives something other than the name of one procedure
    of the sources, where no call is found, where a call may reach the
    routine through a binding of a type, or where the routine is given to
    another procedure, which may then call it with anything.
    """
    if name not in routine.arguments or name not in routine.scope.procedure_arguments:
        return ()
    analysis, known = facts.analysis, facts.given_procedures
    key = (routine.qualified, name)
    if key in known:
        return known[key]
    known[key] = ()
    position = routine.arguments.index(name)
    found: set[str] = set()
    for caller in {**analysis.routines, **analysis.numerical_helpers}.values():
        for call in walk(caller.execution, Call_Stmt) if caller.execution is not None else ():
            arguments = list(children_of(call.items[1])) if call.items[1] is not None else []
            if any(kind_of(item) == "Name" and routine.qualified in analysis._candidates(caller.scope, item)
                   for item in walk(arguments)):
                return ()
            if kind_of(call.items[0]) != "Name":
                if routine.qualified in callees(facts, caller, call):
                    return ()
                continue
            targets = analysis._candidates(caller.scope, call.items[0])
            if routine.qualified not in targets:
                continue
            if len(targets) != 1:
                return ()
            keyword = next((item.items[1] for item in arguments
                            if kind_of(item) == "Actual_Arg_Spec" and str(item.items[0]).lower() == name), None)
            plain = [item for item in arguments if kind_of(item) != "Actual_Arg_Spec"]
            actual = keyword if keyword is not None else plain[position] if position < len(plain) else None
            given = analysis._candidates(caller.scope, actual) if kind_of(actual) == "Name" else []
            if len(given) != 1 or str(actual).lower() in caller.scope.procedure_arguments:
                return ()
            found.add(given[0])
    known[key] = tuple(sorted(found))
    return known[key]


def object_type(analysis: SourceEffects, routine: Routine, designator: Base) -> str | None:
    """The declared type of the object a type-bound procedure is called through, or None where it is not known.

    The object is a variable, an element of one, or a component of either,
    to any depth: ``self%profiles%save`` is called through ``profiles``,
    whose type the type of ``self`` declares.
    """
    parts = list(designator.items) if kind_of(designator) == "Data_Ref" else [designator]
    parts = [part.items[0] if kind_of(part) == "Part_Ref" else part for part in parts]
    if any(kind_of(part) != "Name" for part in parts):
        return None
    declared = analysis._binding(routine.scope, parts[0])
    if declared is None:
        return None
    scope, dtype = declared.declaring_scope or routine.scope, (declared.dtype or "").replace(" ", "")
    for part in parts[1:]:
        found = DERIVED_TYPE.fullmatch(dtype)
        member = member_of(analysis, scope, f"type({found[1]})", str(part).lower()) if found else None
        if member is None:
            return None
        dtype, scope = member[0].replace(" ", ""), member[3]
    found = DERIVED_TYPE.fullmatch(dtype)
    return found[1] if found else None


def callees(facts: ExportFacts, routine: Routine, call: Base, *, kept: bool = True) -> list[str]:
    """The procedures of the sources that a CALL statement or a function reference may reach, where known.

    The answer is kept with the node. Where the tree holds stand-ins the
    question is asked without ``kept``: of the node as it stands, and for
    that time only.
    """
    if not kept:
        return _callees(facts, routine, call)
    known = facts.callees.get(id(call))
    if known is None or known.node is not call:
        known = facts.callees[id(call)] = CallSite(call, _callees(facts, routine, call))
    return known.names


def call_sites(facts: ExportFacts, routine: Routine) -> list[CallSite]:
    """The calls and references in the statements of a procedure with what each may reach, in their order."""
    known = facts.call_sites.get(routine.qualified)
    if known is None:
        known = facts.call_sites[routine.qualified] = [
            CallSite(call, callees(facts, routine, call))
            for call in walk(routine.execution, (Call_Stmt, Part_Ref, Function_Reference, Structure_Constructor))
            if kind_of(call) == "Call_Stmt" or kind_of(call.items[0]) in {"Procedure_Designator", *FUNCTION_NAMES}]
    return known


def _callees(facts: ExportFacts, routine: Routine, call: Base) -> list[str]:
    analysis = facts.analysis
    designator = call.items[0]
    if kind_of(designator) == "Procedure_Designator":
        return sorted(name for name, _first in bound_targets(facts, object_type(analysis, routine, designator.items[0]),
                                                             str(designator.items[2]).lower()) or ())
    if kind_of(designator) not in FUNCTION_NAMES:
        return []
    if kind_of(call) == "Call_Stmt":
        try:
            return [resolve_original_call(analysis, routine.scope, call).qualified]
        except CompilationError:
            pass
        given = given_procedures(facts, routine, str(designator).lower())
        if given:
            return list(given)
    elif analysis._binding(routine.scope, designator) is not None:
        return []  # An element of an array.
    return [name for name in analysis._candidates(routine.scope, designator) if not name.startswith("$")]


def followable(analysis: SourceEffects, name: str) -> bool:
    """Whether the statements of a procedure that selected code calls can be looked at where they stand.

    They can in a procedure of a module or inside one, with statements, that
    may call the residency domain: one that is neither PURE nor ELEMENTAL.
    """
    routine = analysis.routines.get(name)
    if routine is None or routine.execution is None or routine.source_kind == "external" or name.startswith("$"):
        return False
    heading = next(item for item in children_of(routine.scope.node)
                   if kind_of(item) in {"Subroutine_Stmt", "Function_Stmt"})
    return not re.search(r"(?i)\b(pure|elemental)\b", str(heading.items[0] or ""))
