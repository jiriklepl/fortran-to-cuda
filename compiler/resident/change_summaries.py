"""
What each **Routine** of the sources may change, following its calls.

A routine's summary names the variables that it may change and that outlive
its call: those of modules, of its hosts, and its own that keep their value.
For::

    module settings
      integer :: mode = 1
    contains
      subroutine set()
        mode = 2
      end subroutine
      subroutine reset()
        call set()
      end subroutine
    end module

the summaries of ``settings::set`` and ``settings::reset`` both name
``Variable("settings", "mode")``.
**Specialization** asks them whether a call may change what its conditions
test.

The summary counts a change wherever the routine's body has it, whichever
branch it is in. Where the routine may change what the summary cannot name,
the summary gives a reason and is unknown.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.arguments import (
    MisplacedArgument,
    match_actuals_to_dummies,
)
from compiler.frontend.resolver import (
    UNKNOWN,
    Declared,
    Resolution,
    Resolver,
    Unknown,
)
from compiler.frontend.syntax import (
    find_part,
    get_designator,
    kind_of,
    list_actual_arguments,
    list_children,
    parse_fortran,
    walk_ancestors,
)
from compiler.resident.associations import (
    Scopes,
    calls_function,
    list_changed_references,
    list_changes,
)
from compiler.resident.names import (
    DEFINED_OPERATIONS,
    Modules,
    Names,
    Variable,
)
from compiler.resident.procedures import (
    Procedure,
    collapse_blanks,
    collect_escaping_names,
    list_dummy_names,
    list_names_in,
    list_procedures,
    normalize,
    read_routine_name,
)

# The statements that the summary recognizes: those whose changes
# ``associations.list_changes`` lists, and those that change nothing.
# The statements that open, divide and close a construct change nothing; the
# statements of its body count for themselves.
# A BLOCK construct's declarations give it variables of its own, which no one
# outside the construct sees.
_KNOWN_STATEMENTS = frozenset(
    {
        # Changing.
        "Allocate_Stmt",
        "Assignment_Stmt",
        "Backspace_Stmt",
        "Call_Stmt",
        "Close_Stmt",
        "Deallocate_Stmt",
        "Endfile_Stmt",
        "Flush_Stmt",
        "Inquire_Stmt",
        "Label_Do_Stmt",
        "Nonlabel_Do_Stmt",
        "Nullify_Stmt",
        "Open_Stmt",
        "Pointer_Assignment_Stmt",
        "Read_Stmt",
        "Rewind_Stmt",
        "Wait_Stmt",
        "Write_Stmt",
        # Changing nothing.
        "Continue_Stmt",
        "Cycle_Stmt",
        "Error_Stop_Stmt",
        "Exit_Stmt",
        "If_Stmt",
        "Print_Stmt",
        "Return_Stmt",
        "Stop_Stmt",
        # Opening, dividing and closing constructs.
        "Associate_Stmt",
        "Block_Stmt",
        "Case_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "Elsewhere_Stmt",
        "End_Associate_Stmt",
        "End_Block_Stmt",
        "End_Do_Stmt",
        "End_Forall_Stmt",
        "End_If_Stmt",
        "End_Select_Stmt",
        "End_Select_Type_Stmt",
        "End_Where_Stmt",
        "Forall_Construct_Stmt",
        "Forall_Stmt",
        "If_Then_Stmt",
        "Masked_Elsewhere_Stmt",
        "Select_Case_Stmt",
        "Select_Type_Stmt",
        "Type_Guard_Stmt",
        "Where_Construct_Stmt",
        "Where_Stmt",
        # The specifications of a BLOCK construct.
        "Type_Declaration_Stmt",
        "Use_Stmt",
    }
)

# The statements that hold another statement, which counts for itself:
# ``if (k > 0) call set()``.
_HOLDING = frozenset({"If_Stmt", "Where_Stmt", "Forall_Stmt"})

# The INTENT that an attribute or an INTENT statement gives, in normalized
# text: ``intent(inout)``.
_INTENT = re.compile(r"intent\((in|out|inout)\)")

_VALUE = re.compile(r"\bvalue\b")


class ChangeSummary(NamedTuple):
    """What a **Routine** may change, following its calls."""

    # The variables that it may change and that outlive its call.
    # Its own one-call locals, its function result and its **Dummy
    # arguments** are not among them.
    variables: frozenset[Variable]

    # The lower-case names of its **Dummy arguments** that it may change:
    # the **Actual arguments** of a call to them change.
    dummies: frozenset[str]

    # Whether it may store through a pointer, which may change any variable
    # with TARGET or POINTER that the pointer reaches.
    # The variables are those that ``Names.read_aliasing`` tells.
    stores_through_pointer: bool

    # Why it may change what the summary cannot name.
    # Each reason starts with the **Routine key** of the routine it is about:
    # ``config::step calls move_alloc, which no source defines``.
    reasons: frozenset[str]

    def is_known(self) -> bool:
        """Tell whether the summary names all that the routine may change."""
        return not self.reasons

    def may_change(self, variable: Variable, aliased: bool) -> bool:
        """
        Tell whether the routine may change ``variable``.

        ``aliased`` tells whether a pointer may reach it: whether it has
        TARGET or POINTER, as ``Names.read_aliasing`` tells.
        """
        return (
            variable in self.variables
            or (aliased and self.stores_through_pointer)
            or not self.is_known()
        )


class Callees(NamedTuple):
    """The routines that a call may run, or why it may run another."""

    # Their **Routine keys**.
    routines: tuple[str, ...]

    # None where ``routines`` are all.
    reason: str | None = None


class _Actual(NamedTuple):
    """What an **Actual argument** of a call designates."""

    # The variable it designates.
    # None for an expression, for a variable that no one outside a BLOCK
    # construct sees, and for one that the sources do not show.
    variable: Variable | None

    through_pointer: bool

    # Why a change of it changes what the summary cannot name: it designates
    # a variable that the sources do not show.
    unknown: str | None = None


class _Call(NamedTuple):
    """A call of a routine's body, by the routine it runs."""

    callee: str

    # Each **Actual argument**, by the **Dummy argument** it is for.
    actuals: Mapping[str, _Actual]


@dataclass
class StatementChanges:
    """What statements may change by themselves, and the calls they make."""

    variables: set[Variable] = field(default_factory=set)
    stores_through_pointer: bool = False
    reasons: set[str] = field(default_factory=set)
    calls: list[_Call] = field(default_factory=list)

    def add(self, other: StatementChanges) -> None:
        """Add what ``other`` changes."""
        self.variables |= other.variables
        self.stores_through_pointer |= other.stores_through_pointer
        self.reasons |= other.reasons
        self.calls += other.calls


class _Passing(NamedTuple):
    """What the **Dummy arguments** of a routine say of their changes."""

    # In order.
    dummies: tuple[str, ...]

    # Those that a call changes whatever its body does: INTENT(OUT) ones, and
    # those whose attributes a statement besides the type declaration gives.
    changed: frozenset[str]

    # Those through which a call never changes its **Actual argument**:
    # VALUE ones, and INTENT(IN) ones that are no pointers.
    kept: frozenset[str]


class _Routine(NamedTuple):
    """A routine of the sources, with what its own body changes."""

    names: Names
    passing: _Passing

    # Its own variables that end with its call: its one-call locals and its
    # function result.
    ending: frozenset[str]

    direct: StatementChanges


class ChangeSummaries(Mapping[str, ChangeSummary]):
    """
    The summary of each routine of the sources, by its **Routine key** as
    ``Procedure.qualified`` writes it.
    """

    def __init__(self, texts: Iterable[str]):
        texts = list(texts)

        # What the modules of the sources declare: what ``Names`` of their
        # routines read.
        self.modules = Modules(Resolver.read(texts))
        procedures = [
            procedure
            for text in texts
            for procedure in list_procedures(parse_fortran(text))
        ]

        # The **Dummy arguments** of each routine, by its key.
        self._dummies = {
            procedure.qualified: list_dummy_names(procedure.node)
            for procedure in procedures
        }

        routines: dict[str, _Routine] = {}
        for procedure in procedures:
            names = Names(procedure, self.modules)
            routines[procedure.qualified] = _Routine(
                names,
                _read_passing(names),
                _list_ending(names),
                _collect_direct(procedure, names, self._dummies),
            )
        self._summaries = _follow_calls(routines)

        # The routines that each routine's body calls, by its key.
        self._callees = {
            key: frozenset(call.callee for call in routine.direct.calls)
            for key, routine in routines.items()
        }

    def __getitem__(self, key: str) -> ChangeSummary:
        return self._summaries[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._summaries)

    def __len__(self) -> int:
        return len(self._summaries)

    def list_callees(self, key: str) -> frozenset[str]:
        """
        List the **Routine keys** of the routines of the sources that the
        body of the routine of ``key`` calls.
        """
        return self._callees[key]

    def list_statement_changes(
        self, statement: Base, procedure: Procedure, names: Names
    ) -> StatementChanges:
        """
        List what a statement of ``procedure`` may change, following its calls
        to the routines of the sources.

        The variables are all that it may change, those of the routine's own
        among them; its calls are followed already.
        A statement that holds another, as ``if (k > 0) call set()`` does,
        counts only its own parts: ask about each statement of a body.
        """
        changes = _read_statement(statement, procedure, names, self._dummies)
        return _apply_calls(changes, self._summaries)


def summarize_changes(texts: Iterable[str]) -> ChangeSummaries:
    """
    Summarize what each routine of the sources ``texts`` may change, following
    its calls (see ``ChangeSummaries``).
    """
    return ChangeSummaries(texts)


def _read_passing(names: Names) -> _Passing:
    """
    Read what a routine's **Dummy arguments** say of their changes (see
    ``_Passing``).
    """
    dummies = list_dummy_names(names.node)
    intents: dict[str, str] = {}
    values: set[str] = set()
    for dummy in dummies:
        declared = names.own.get(dummy)
        attributes = "" if declared is None else normalize(declared.attributes)
        intent = _INTENT.search(attributes)
        if intent is not None:
            intents[dummy] = intent[1]
        if _VALUE.search(attributes):
            values.add(dummy)

    attributed = names.scopes[0].attributed
    pointers = names.scopes[0].pointers
    return _Passing(
        dummies,
        frozenset(
            dummy
            for dummy in dummies
            if intents.get(dummy) == "out" or dummy in attributed
        ),
        frozenset(
            dummy
            for dummy in dummies
            if dummy not in attributed
            and (
                dummy in values
                or (intents.get(dummy) == "in" and dummy not in pointers)
            )
        ),
    )


def _list_ending(names: Names) -> frozenset[str]:
    """
    List a routine's own variables that end with its call: its function
    result, and the variables that its type declarations show and that keep
    no value from one call to the next.
    """
    result = collect_escaping_names(names.node) - names.dummies
    return frozenset(
        result
        | {
            name
            for name, declared in names.own.items()
            if name not in names.dummies
            and name not in names.scopes[0].attributed
            and not names.keeps_value(declared)
        }
    )


def _collect_direct(
    procedure: Procedure,
    names: Names,
    routines: Mapping[str, Sequence[str]],
) -> StatementChanges:
    """
    Collect what a routine's own statements may change, and the calls they
    make.
    """
    direct = StatementChanges()
    if names.modules.may_redefine(procedure):
        direct.reasons.add(
            f"{procedure.qualified} may run a defined assignment, a defined"
            " operator or a FINAL binding"
        )

    execution = find_part(procedure.node, "Execution_Part")
    if execution is None:
        return direct

    for node in walk(execution):
        if kind_of(node).endswith("_Stmt"):
            direct.add(_read_statement(node, procedure, names, routines))
    return direct


def _read_statement(
    statement: Base,
    procedure: Procedure,
    names: Names,
    routines: Mapping[str, Sequence[str]],
) -> StatementChanges:
    """
    Read what a statement may change by itself, and the calls it makes.

    A statement that holds another, as ``if (k > 0) call set()`` does, makes
    only the calls of its own parts: the statement it holds counts for
    itself.
    """
    changes = StatementChanges()
    routine = procedure.qualified
    kind = kind_of(statement)
    if kind not in _KNOWN_STATEMENTS:
        changes.reasons.add(
            f"{routine} has a statement that the summary does not recognize: "
            + collapse_blanks(statement)
        )
        return changes

    scopes = Scopes(procedure, names)
    parts = (
        [
            part
            for part in list_children(statement)
            if isinstance(part, Base) and not kind_of(part).endswith("_Stmt")
        ]
        if kind in _HOLDING
        else [statement]
    )
    for part in parts:
        for node in walk(part):
            if kind_of(node) == "Call_Stmt" or calls_function(
                node, node, scopes
            ):
                _read_call(node, procedure, scopes, routines, changes)
    if kind in _HOLDING:
        return changes

    found = list_changes(statement, procedure, names)
    unknown = found.describe_unknown_groups()
    if unknown is not None:
        changes.reasons.add(f"{routine} {unknown}")

    changed = [
        scopes.find_standing_for(change.name, change.at)
        for change in found.named
        # A call changes what its callee changes.
        if kind_of(change.at) != "Call_Stmt"
    ]
    for change in [
        *changed,
        *(scopes.find_standing_for(name, statement) for name in found.objects),
    ]:
        variable = _find_variable_at(change.name, change.at, procedure, names)
        if variable is UNKNOWN:
            changes.reasons.add(
                f"{routine} changes {change.name}, which the sources do not"
                " show"
            )
        elif variable is not None:
            changes.variables.add(variable)

    if kind != "Call_Stmt" and any(
        scopes.may_designate_pointer(reference.node, reference.node)
        for reference in list_changed_references(statement)
    ):
        changes.stores_through_pointer = True
    return changes


def _read_call(
    call: Base,
    procedure: Procedure,
    scopes: Scopes,
    routines: Mapping[str, Sequence[str]],
    changes: StatementChanges,
) -> None:
    """
    Add a call to what a statement changes: the routines it runs, with what
    their **Actual arguments** designate, or why it may run another.
    """
    callees = resolve_call(call, procedure, scopes.names, routines)
    if callees.reason is not None:
        changes.reasons.add(f"{procedure.qualified} {callees.reason}")

    for callee in callees.routines:
        try:
            matched = match_actuals_to_dummies(
                routines[callee], list_actual_arguments(call)
            )
        except MisplacedArgument:
            changes.reasons.add(
                f"{procedure.qualified} calls {callee} with arguments that"
                " match no dummy argument: " + collapse_blanks(call)
            )
            continue

        changes.calls.append(
            _Call(
                callee,
                {
                    dummy: _read_actual(actual, procedure, scopes)
                    for dummy, actual in matched.items()
                },
            )
        )


def resolve_call(
    call: Base,
    procedure: Procedure,
    names: Names,
    routines: Mapping[str, Sequence[str]],
) -> Callees:
    """
    Resolve a call of a routine's body to the routines of the sources that it
    may run.

    The call is a CALL statement, a reference that may call a function (see
    ``associations.calls_function``), or a defined operation.
    It resolves to the routine that the sources define under the name it
    calls; ``routines`` are their **Dummy arguments**, by **Routine key**.
    A structure constructor of a derived type runs none.
    Any other call gives a reason.
    """
    kind = kind_of(call)
    if kind in DEFINED_OPERATIONS:
        return Callees((), "runs a defined operation: " + collapse_blanks(call))

    designator = get_designator(call) if kind != "Data_Ref" else call
    if kind_of(designator) not in {"Name", "Type_Name", "Intrinsic_Name"}:
        return Callees(
            (),
            "calls through a binding of a type or a pointer: "
            + collapse_blanks(call),
        )

    name = str(designator).lower()
    found = _find_meaning_at(name, call, procedure, names)
    if found is None:
        key = f"$external::{name}"
    elif not isinstance(found, Declared):
        return Callees(
            (), f"calls {name}, whose meaning the sources do not show"
        )
    elif _is_derived_type(found, names) or _is_substring(found, names):
        return Callees(())
    elif names.resolver.is_generic(found):
        return Callees((), f"calls the generic interface {name}")
    else:
        key = _read_routine_key(found, names)
        if key is None:
            return Callees((), f"calls {name}, which no source defines")

    if key in routines:
        return Callees((key,))
    return Callees((), f"calls {name}, which no source defines")


def _read_routine_key(found: Declared, names: Names) -> str | None:
    """
    Read the **Routine key** of the routine that a name found in a routine's
    scopes would be: one that the scope that names it writes, or that scope
    itself, where it is the routine of that name.

    Returns None for a name that a BLOCK construct names.
    """
    node = names.resolver.find_declaring_node(found)
    if found.module is None and kind_of(node) == "Block_Construct":
        return None

    scope = names.read_scope_key(found)
    if (
        found.module is None
        and kind_of(node) in {"Subroutine_Subprogram", "Function_Subprogram"}
        and read_routine_name(node) == found.name
    ):
        return scope
    return f"{scope}::{found.name}"


def _is_derived_type(found: Declared, names: Names) -> bool:
    """
    Tell whether a name found in a routine's scopes is that of a derived type,
    whose structure constructor calls no routine.
    """
    return found.name in names.modules.read_declaring(found).types


def _is_substring(found: Declared, names: Names) -> bool:
    """
    Tell whether a name found in a routine's scopes is a CHARACTER variable,
    whose reference with a range, ``text(1:4)``, is a substring.
    """
    declared = names.modules.read_declaring(found).variables.get(found.name)
    return (
        declared is not None
        and normalize(declared.dtype).startswith("character")
        and "external" not in declared.attributes
    )


# The kinds of an **Actual argument** that may designate a variable.
_DESIGNATING = frozenset(
    {"Name", "Part_Ref", "Data_Ref", "Substring", "Array_Section"}
)


def _read_actual(actual: Base, procedure: Procedure, scopes: Scopes) -> _Actual:
    """
    Read what an **Actual argument** designates: the variable it starts from,
    and whether it may go through a pointer.

    ``a`` for ``a(i)%b``; nothing for ``k + 1`` or ``f(k)``.
    """
    if kind_of(actual) not in _DESIGNATING or calls_function(
        actual, actual, scopes
    ):
        return _Actual(None, False)

    standing = scopes.find_standing_for(list_names_in(actual)[0], actual)
    variable = _find_variable_at(
        standing.name, standing.at, procedure, scopes.names
    )
    through_pointer = scopes.may_designate_pointer(actual, actual)
    if variable is UNKNOWN:
        return _Actual(
            None,
            through_pointer,
            f"{procedure.qualified} passes {collapse_blanks(actual)}, which"
            " the sources do not show, to a dummy argument that may change",
        )
    return _Actual(variable, through_pointer)


def _find_meaning_at(
    name: str, at: Base, procedure: Procedure, names: Names
) -> Resolution:
    """
    Find what ``name`` means at the node ``at`` of a routine: what the BLOCK
    constructs around it make it, else what the routine's scopes make it.
    """
    for node in walk_ancestors(at):
        if node is procedure.node:
            break
        if kind_of(node) == "Block_Construct":
            found = names.resolver.find_in_scope(node, name)
            if found is not None:
                return found
    return names.resolver.find_meaning(procedure.chain, name)


def _find_variable_at(
    name: str, at: Base, procedure: Procedure, names: Names
) -> Variable | Unknown | None:
    """
    Find the variable that ``name`` stands for at the node ``at`` of a
    routine.

    A name that no scope names is an implicit variable of the routine.
    Returns UNKNOWN where the sources do not show what the name means, and
    None for a variable of a BLOCK construct, which no one outside it sees.
    """
    found = _find_meaning_at(name, at, procedure, names)
    if found is None:
        return Variable(procedure.qualified, name)
    if not isinstance(found, Declared):
        return found
    if found.module is None and kind_of(found.node) == "Block_Construct":
        return None
    return Variable(names.read_scope_key(found), found.name)


def _apply_calls(
    changes: StatementChanges, summaries: Mapping[str, ChangeSummary]
) -> StatementChanges:
    """
    Add to what statements change by themselves what their calls change, as
    the summaries of their callees tell.

    A call changes what its callee changes, and each **Actual argument** for
    a **Dummy argument** that the callee changes.
    """
    applied = StatementChanges(
        set(changes.variables),
        changes.stores_through_pointer,
        set(changes.reasons),
    )
    for call in changes.calls:
        summary = summaries[call.callee]
        applied.variables |= summary.variables
        applied.stores_through_pointer |= summary.stores_through_pointer
        applied.reasons |= summary.reasons
        for dummy, actual in call.actuals.items():
            if dummy not in summary.dummies:
                continue

            applied.stores_through_pointer |= actual.through_pointer
            if actual.variable is not None:
                applied.variables.add(actual.variable)
            if actual.unknown is not None:
                applied.reasons.add(actual.unknown)
    return applied


def _summarize(changes: StatementChanges, routine: _Routine) -> ChangeSummary:
    """
    Summarize what a routine changes from what its statements and their calls
    change.

    Its own variables become changed **Dummy arguments**, or are left out
    where they end with its call.
    """
    own = routine.names.qualified
    passing = routine.passing
    variables: set[Variable] = set()
    dummies = set(passing.changed)
    for variable in changes.variables:
        if variable.scope != own:
            variables.add(variable)
        elif variable.name in passing.dummies:
            dummies.add(variable.name)
        elif variable.name not in routine.ending:
            variables.add(variable)
    return ChangeSummary(
        frozenset(variables),
        frozenset(dummies - passing.kept),
        changes.stores_through_pointer,
        frozenset(changes.reasons),
    )


def _follow_calls(routines: Mapping[str, _Routine]) -> dict[str, ChangeSummary]:
    """
    Summarize each routine, following its calls.

    Routines that call each other are summarized together: each summary
    grows from what the routine changes by itself until no summary grows.
    """
    summaries = {
        key: _summarize(StatementChanges(), routine)
        for key, routine in routines.items()
    }
    growing = True
    while growing:
        growing = False
        for key, routine in routines.items():
            summary = _summarize(
                _apply_calls(routine.direct, summaries), routine
            )
            if summary != summaries[key]:
                summaries[key] = summary
                growing = True
    return summaries
