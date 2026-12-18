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
They are meant for **Specialization**, to tell whether a call may change what
its conditions test.

The summary counts a change wherever the routine's body has it.
Where the routine may change what the summary cannot name, the summary gives a
reason and is unknown.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.arguments import (
    MisplacedArgument,
    match_actuals_to_dummies,
)
from compiler.frontend.resolver import Declared, Resolver, Unknown
from compiler.frontend.syntax import (
    find_part,
    get_designator,
    get_generic_name,
    get_result_name,
    get_routine_name,
    kind_of,
    list_actual_arguments,
    list_children,
    list_declared_names,
    list_prefix_specs,
    parse_fortran,
    require_part,
    walk_ancestors,
)
from compiler.resident.associations import (
    Scopes,
    calls_function,
    list_changed_references,
    list_changes,
    list_reassociated_objects,
)
from compiler.resident.element_versions import OPENMP_ONLY_LINE
from compiler.resident.names import (
    DEFINED_OPERATIONS,
    Modules,
    Names,
    Variable,
    list_subscripts,
)
from compiler.resident.procedures import (
    collapse_blanks,
    collect_escaping_names,
    list_dummy_names,
    list_names_in,
    list_procedures,
    normalize,
    read_heading,
    read_routine_name,
)

# The statements that the summary recognizes: those whose changes
# ``associations.list_changes`` lists, and those that change nothing.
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
        "Print_Stmt",
        "Return_Stmt",
        "Stop_Stmt",
        # Holding another statement, which counts for itself (see
        # ``_HOLDING``).
        "Forall_Stmt",
        "If_Stmt",
        "Where_Stmt",
        # Opening, dividing and closing a construct, whose body counts for
        # itself.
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
        "If_Then_Stmt",
        "Masked_Elsewhere_Stmt",
        "Select_Case_Stmt",
        "Select_Type_Stmt",
        "Type_Guard_Stmt",
        "Where_Construct_Stmt",
        # The specifications of a BLOCK construct, whose variables are its own.
        "Type_Declaration_Stmt",
        "Use_Stmt",
    }
)

# The statements that hold another statement, which counts for itself:
# ``if (k > 0) call set()`` makes the calls of ``k > 0`` alone.
_HOLDING = frozenset({"If_Stmt", "Where_Stmt", "Forall_Stmt"})

# The statements that may run a routine of defined input or output.
_TRANSFERRING = frozenset({"Read_Stmt", "Write_Stmt", "Print_Stmt"})

# What gives a derived type a routine of defined input or output:
# ``generic :: write(formatted) => write_point`` or
# ``interface read(unformatted)``.
_DEFINED_IO = re.compile(r"(?i)\b(?:read|write)\s*\(\s*(?:un)?formatted\s*\)")

# The INTENT that an attribute or an INTENT statement gives, in normalized
# text: ``intent(inout)``.
_INTENT = re.compile(r"intent\((in|out|inout)\)")

_VALUE = re.compile(r"\bvalue\b")

# The kinds of an **Actual argument** that may designate a variable.
_DESIGNATING = frozenset(
    {"Name", "Part_Ref", "Data_Ref", "Substring", "Array_Section"}
)

# The routines of a scope's own.
_ROUTINES = frozenset({"Subroutine_Subprogram", "Function_Subprogram"})

# The parts of a scope that hold the routines it writes.
_ROUTINE_PARTS = frozenset(
    {"Internal_Subprogram_Part", "Module_Subprogram_Part"}
)


class ReasonKind(Enum):
    """Why a summary may not name all that its routine may change."""

    # A call that resolves to no routine of the sources by its name, such as
    # one of a generic interface, of an intrinsic subroutine or of outside
    # code.
    UNRESOLVED_CALL = "unresolved call"

    # A statement, or a line that a compiler may read as one, that the summary
    # does not recognize.
    UNRECOGNIZED_STATEMENT = "unrecognized statement"

    # A change of a variable that the sources do not show.
    UNSEEN_VARIABLE = "unseen variable"

    # A call whose **Actual arguments** match no **Dummy arguments**.
    UNMATCHED_ARGUMENTS = "unmatched arguments"


class Reason(NamedTuple):
    """
    Why a summary may not name all that its routine may change.

    ``Reason("config::step", UNRESOLVED_CALL, "calls move_alloc, which no
    source defines")``.
    """

    # The qualified name of the routine whose body has what the reason is
    # about (see ``ChangeSummaries``).
    # A caller's summary keeps the reasons of its callees as they are.
    routine: str

    kind: ReasonKind
    text: str


class ChangeSummary(NamedTuple):
    """
    What a **Routine** may change, following its calls.

    A variable in COMMON or EQUIVALENCE is named only by the name that the
    change uses: another name of its storage is not.
    """

    # The variables that it may change and that outlive its call.
    # Its **Dummy arguments**, its function result and its locals that live
    # for one call are not among them.
    variables: frozenset[Variable]

    # The lower-case names of its **Dummy arguments** through which a call
    # may change its **Actual arguments**: all but those that are VALUE, or
    # INTENT(IN) and no pointer.
    changed_dummies: frozenset[str]

    # Whether it may store into what a pointer may reach: through a pointer,
    # into a variable with TARGET, or by giving a pointer that a path goes
    # through another target.
    # The variables that a pointer may reach are those that
    # ``Names.read_aliasing`` tells.
    stores_aliased: bool

    reasons: frozenset[Reason]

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
            or (aliased and self.stores_aliased)
            or not self.is_known()
        )


class FollowedChanges(NamedTuple):
    """What a statement may change, its calls followed."""

    # Each variable that it may change, those of its routine's own among
    # them.
    variables: frozenset[Variable]

    # As ``ChangeSummary.stores_aliased``.
    stores_aliased: bool

    reasons: frozenset[Reason]


class SourceRoutines(NamedTuple):
    """
    What a call needs to know of the routines of the sources, each by its
    qualified name (see ``ChangeSummaries``).
    """

    # The lower-case names of the **Dummy arguments** of each routine, in
    # order.
    dummy_names: Mapping[str, tuple[str, ...]]

    # The functions whose result is a pointer.
    pointer_results: frozenset[str]

    # Whether a source gives a derived type a routine of defined input or
    # output, which a READ, WRITE or PRINT statement may run.
    defines_io: bool


class Callees(NamedTuple):
    """The routines that a call may run, or why it may run another."""

    # Their qualified names (see ``ChangeSummaries``).
    routines: tuple[str, ...]

    # Why the call may run a routine besides ``routines``, such as ``calls
    # move_alloc, which no source defines``.
    # None where ``routines`` are all.
    reason: str | None = None


class _Actual(NamedTuple):
    """What an **Actual argument** of a call designates."""

    # The variable it designates.
    # None for an expression, for a variable that no one outside a BLOCK
    # construct sees, and for one that the sources do not show.
    variable: Variable | None

    # Whether a change of it may store into what a pointer may reach (see
    # ``ChangeSummary.stores_aliased``).
    aliased: bool

    # Why a change of it changes what the summary cannot name: it designates
    # a variable that the sources do not show.
    unseen: Reason | None = None


class _Call(NamedTuple):
    """A call of a routine's body, by the routine it runs."""

    # The qualified name of the routine (see ``ChangeSummaries``).
    callee: str

    # Each **Actual argument**, by the **Dummy argument** it is for.
    actuals: Mapping[str, _Actual]


@dataclass
class _Changes:
    """What statements may change by themselves, and the calls they make."""

    # Each variable that they may change, those of their routine's own among
    # them.
    variables: set[Variable] = field(default_factory=set)

    # As ``ChangeSummary.stores_aliased``.
    stores_aliased: bool = False

    reasons: set[Reason] = field(default_factory=set)
    calls: list[_Call] = field(default_factory=list)

    def add(self, other: _Changes) -> None:
        """Add what ``other`` changes."""
        self.variables |= other.variables
        self.stores_aliased |= other.stores_aliased
        self.reasons |= other.reasons
        self.calls += other.calls


class _Routine(NamedTuple):
    """A routine of the sources, with what its own body changes."""

    # See ``ChangeSummaries``.
    qualified: str

    # See ``ChangeSummary.changed_dummies``.
    changed_dummies: frozenset[str]

    # Its **Dummy arguments** and its function result, which no caller sees
    # by these names.
    escaping: frozenset[str]

    # Its own variables that may keep their value from one call to the next:
    # by SAVE, an initializer in their declaration, or another statement
    # such as COMMON or DATA.
    outliving: frozenset[str]

    # Whether every variable of its own keeps its value: in a main program,
    # or by a SAVE statement.
    saves_all: bool

    # What its own statements may change, before its calls are followed.
    own_changes: _Changes


class ChangeSummaries(Mapping[str, ChangeSummary]):
    """
    The summary of each routine of the sources, by its qualified name as
    ``Procedure.qualified`` writes it: ``config::step``, ``$external::f``.
    """

    def __init__(self, texts: Iterable[str]):
        texts = list(texts)

        # What the modules of the sources declare: what ``Names`` of their
        # routines read.
        self.modules = Modules(Resolver.read(texts))

        named = [
            (routine, Names(routine, self.modules))
            for text in texts
            for routine in list_procedures(parse_fortran(text))
        ]
        repeated = sorted(
            qualified
            for qualified, count in Counter(
                routine.qualified for routine, _ in named
            ).items()
            if count > 1
        )
        if repeated:
            raise ValueError(
                "Expected one routine of each qualified name, found more of "
                + ", ".join(repeated)
            )
        self.routines = SourceRoutines(
            dummy_names={
                routine.qualified: list_dummy_names(routine.node)
                for routine, _ in named
            },
            pointer_results=frozenset(
                routine.qualified
                for routine, names in named
                if _has_pointer_result(names)
            ),
            defines_io=any(_DEFINED_IO.search(text) for text in texts),
        )

        routines = [
            _read_routine(Scopes(routine, names), self.routines)
            for routine, names in named
        ]
        self._summaries = _follow_calls(routines)
        self._called = {
            routine.qualified: frozenset(
                call.callee for call in routine.own_changes.calls
            )
            for routine in routines
        }

    def __getitem__(self, qualified: str) -> ChangeSummary:
        return self._summaries[qualified]

    def __iter__(self) -> Iterator[str]:
        return iter(self._summaries)

    def __len__(self) -> int:
        return len(self._summaries)

    def list_called_routines(self, qualified: str) -> frozenset[str]:
        """
        List the routines of the sources that a routine's body calls by name.
        """
        return self._called[qualified]

    def list_statement_changes(
        self, statement: Base, scopes: Scopes
    ) -> FollowedChanges:
        """
        List what a statement of the routine of ``scopes`` may change,
        following its calls to the routines of the sources.

        A statement that holds another counts only its own parts (see
        ``_HOLDING``): ask about each statement of a body, and about each
        comment, which may be a line that only OpenMP compiles.
        """
        changes = _apply_calls(
            _read_statement(statement, scopes, self.routines), self._summaries
        )
        return FollowedChanges(
            frozenset(changes.variables),
            changes.stores_aliased,
            frozenset(changes.reasons),
        )


def summarize_changes(texts: Iterable[str]) -> ChangeSummaries:
    """
    Summarize what each routine of the sources ``texts`` may change, following
    its calls (see ``ChangeSummaries``).
    """
    return ChangeSummaries(texts)


def _has_pointer_result(names: Names) -> bool:
    """Tell whether a routine is a function whose result is a pointer."""
    heading = read_heading(names.node)
    return (
        kind_of(heading) == "Function_Stmt"
        and get_result_name(heading) in names.scopes[0].pointers
    )


def _read_routine(scopes: Scopes, routines: SourceRoutines) -> _Routine:
    """Read what a routine's own body changes, and which variables it keeps."""
    names = scopes.names
    escaping = frozenset(collect_escaping_names(names.node))

    # A variable of a BLOCK construct that keeps its value counts as the
    # routine's own (see ``_find_variable_at``).
    blocks = {
        name
        for block in walk(find_part(names.node, "Execution_Part"))
        if kind_of(block) == "Block_Construct"
        for name in names.resolver.find_scope_names(block).named
        if _keeps_block_value(Declared(None, name, block), names)
    }
    return _Routine(
        qualified=scopes.routine.qualified,
        changed_dummies=_list_changed_dummies(names),
        escaping=escaping,
        outliving=frozenset(
            {
                name
                for name, declared in names.own.items()
                if names.keeps_value(declared)
            }
            | names.scopes[0].attributed
            | blocks
        )
        - escaping,
        saves_all=names.program or names.saving,
        own_changes=_collect_own_changes(scopes, routines),
    )


def _list_changed_dummies(names: Names) -> frozenset[str]:
    """
    List a routine's **Dummy arguments** through which a call may change its
    **Actual arguments** (see ``ChangeSummary.changed_dummies``).

    A dummy argument whose attributes a statement besides its type declaration
    gives, such as ``intent(in) :: x``, is among them.
    """
    kept: set[str] = set()
    for dummy in names.dummies:
        declared = names.own.get(dummy)
        if declared is None or dummy in names.scopes[0].attributed:
            continue

        attributes = normalize(declared.attributes)
        intent = _INTENT.search(attributes)
        if _VALUE.search(attributes) or (
            intent is not None
            and intent[1] == "in"
            and dummy not in names.scopes[0].pointers
        ):
            kept.add(dummy)
    return frozenset(names.dummies - kept)


def _collect_own_changes(scopes: Scopes, routines: SourceRoutines) -> _Changes:
    """
    Collect what a routine's own statements may change, and the calls they
    make.
    """
    routine = scopes.routine
    modules = scopes.names.modules
    execution = find_part(routine.node, "Execution_Part")
    direct = _Changes()
    if modules.may_redefine(routine) or any(
        modules.may_redefine_in(block)
        for block in walk(execution)
        if kind_of(block) == "Block_Construct"
    ):
        direct.reasons.add(
            Reason(
                routine.qualified,
                ReasonKind.UNRESOLVED_CALL,
                "may run a defined assignment, a defined operator or a FINAL"
                " binding",
            )
        )

    # The statements of its execution part, and its comments anywhere but in
    # its internal routines.
    # A comment of a host counts too, but in the host's statements and
    # routines: a line that only OpenMP compiles may give a name a meaning.
    for scope in routine.chain:
        for part in list_children(scope):
            kind = kind_of(part)
            if kind in _ROUTINE_PARTS or (
                scope is not routine.node and kind == "Execution_Part"
            ):
                continue

            for node in walk(part):
                if kind_of(node) == "Comment" or (
                    kind == "Execution_Part" and kind_of(node).endswith("_Stmt")
                ):
                    direct.add(_read_statement(node, scopes, routines))
    return direct


def _read_statement(
    statement: Base, scopes: Scopes, routines: SourceRoutines
) -> _Changes:
    """
    Read what a statement, or a comment, may change by itself, and the calls
    it makes.

    A comment changes nothing, unless it is a line that only OpenMP compiles,
    ``!$ n = 1``, which the summary does not recognize.
    """
    changes = _Changes()
    qualified = scopes.routine.qualified
    kind = kind_of(statement)
    if kind == "Comment":
        if OPENMP_ONLY_LINE.match(str(statement)):
            changes.reasons.add(
                Reason(
                    qualified,
                    ReasonKind.UNRECOGNIZED_STATEMENT,
                    "has a line that only OpenMP compiles: "
                    + collapse_blanks(statement),
                )
            )
        return changes

    if kind not in _KNOWN_STATEMENTS:
        changes.reasons.add(
            Reason(
                qualified,
                ReasonKind.UNRECOGNIZED_STATEMENT,
                "has a statement that the summary does not recognize: "
                + collapse_blanks(statement),
            )
        )
        return changes

    if routines.defines_io and kind in _TRANSFERRING:
        changes.reasons.add(
            Reason(
                qualified,
                ReasonKind.UNRESOLVED_CALL,
                "may run a routine of defined input or output: "
                + collapse_blanks(statement),
            )
        )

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
                _read_call(node, scopes, routines, changes)

    if kind in _HOLDING:
        return changes

    found = list_changes(statement, scopes.routine, scopes.names)
    unknown = found.describe_unknown_groups()
    if unknown is not None:
        changes.reasons.add(
            Reason(qualified, ReasonKind.UNSEEN_VARIABLE, unknown)
        )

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
        variable = _find_variable_at(change.name, change.at, scopes)
        if isinstance(variable, Reason):
            changes.reasons.add(variable)
        elif variable is not None:
            changes.variables.add(variable)

    # A call stores into what its callee and its arguments do.
    references = (
        []
        if kind == "Call_Stmt"
        else [
            reference.node for reference in list_changed_references(statement)
        ]
    )
    if any(
        scopes.may_designate_pointer(reference, reference)
        or scopes.may_designate_target(reference, reference)
        for reference in references
    ) or any(
        scopes.may_go_through_pointer_to(item, item)
        for item in list_reassociated_objects(statement)
    ):
        changes.stores_aliased = True
    return changes


def _read_call(
    call: Base,
    scopes: Scopes,
    routines: SourceRoutines,
    changes: _Changes,
) -> None:
    """
    Add a call to what a statement changes: the routines it runs, with what
    their **Actual arguments** designate, or why it may run another.
    """
    qualified = scopes.routine.qualified
    callees = resolve_call(call, scopes, routines)
    if callees.reason is not None:
        changes.reasons.add(
            Reason(qualified, ReasonKind.UNRESOLVED_CALL, callees.reason)
        )

    for callee in callees.routines:
        try:
            matched = match_actuals_to_dummies(
                routines.dummy_names[callee], list_actual_arguments(call)
            )
        except MisplacedArgument:
            changes.reasons.add(
                Reason(
                    qualified,
                    ReasonKind.UNMATCHED_ARGUMENTS,
                    f"calls {callee} with arguments that match no dummy"
                    " argument: " + collapse_blanks(call),
                )
            )
            continue

        changes.calls.append(
            _Call(
                callee,
                {
                    dummy: _read_actual(actual, scopes, routines)
                    for dummy, actual in matched.items()
                },
            )
        )


def resolve_call(
    call: Base, scopes: Scopes, routines: SourceRoutines
) -> Callees:
    """
    Resolve a call of the body of the routine of ``scopes`` to the routines
    of the sources that it may run.

    The call is a CALL statement, a reference that may call a function (see
    ``associations.calls_function``), or a defined operation.
    It resolves to the routine that the sources define under the name it
    calls: one that a scope writes, or an external routine, where no scope
    names the name or one declares it external.
    A structure constructor of a derived type and a substring run none.
    Any other call gives a reason.
    """
    kind = kind_of(call)
    if kind in DEFINED_OPERATIONS:
        return Callees((), "runs a defined operation: " + collapse_blanks(call))

    designator = call if kind == "Data_Ref" else get_designator(call)
    if kind_of(designator) not in {"Name", "Type_Name", "Intrinsic_Name"}:
        return Callees(
            (),
            "calls through a binding of a type or a pointer: "
            + collapse_blanks(call),
        )

    name = str(designator).lower()
    names = scopes.names
    found = _find_meaning_at(name, call, scopes)
    if found is None:
        qualified: str | None = f"$external::{name}"
    elif not isinstance(found, Declared):
        return Callees(
            (), f"calls {name}, whose meaning the sources do not show"
        )
    elif names.resolver.is_generic(found):
        return Callees((), f"calls the generic interface {name}")
    elif _is_derived_type(found, names) or _is_substring(found, names, call):
        return Callees(())
    else:
        qualified = _read_qualified_name(found, names)
        if qualified not in routines.dummy_names and _declares_external(
            found, names
        ):
            qualified = f"$external::{name}"

    if qualified is not None and qualified in routines.dummy_names:
        return Callees((qualified,))
    return Callees((), f"calls {name}, which no source defines")


def _read_qualified_name(found: Declared, names: Names) -> str | None:
    """
    Read the qualified name of the routine that a called name would be.

    The routine is one that the scope that names the name writes, or that
    scope itself, where the name is its own: ``config::step::inner`` for
    ``inner`` that ``config::step`` writes.
    Returns None for a name that a BLOCK construct names.
    """
    if _is_block_local(found):
        return None

    scope = names.read_scope_name(found)
    if (
        found.node is not None
        and found.module is None
        and kind_of(found.node) in _ROUTINES
        and read_routine_name(found.node) == found.name
    ):
        return scope
    return f"{scope}::{found.name}"


def _declares_external(found: Declared, names: Names) -> bool:
    """
    Tell whether the scope that names a called name declares it an external
    routine.

    It does by an EXTERNAL statement or attribute, by an interface body, or
    by a type declaration of what is no array.

    A **Dummy argument** of that scope is none: the routine is the caller's.
    """
    node = names.resolver.find_declaring_node(found)
    scope = names.modules.read_declaring(found)
    if found.name in scope.pointers or (
        kind_of(node) in _ROUTINES and found.name in list_dummy_names(node)
    ):
        return False

    declared = scope.variables.get(found.name)
    if declared is not None and declared.bounds is None:
        return True

    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "External_Stmt" and found.name in list_declared_names(
            statement
        ):
            return True
        if kind == "Interface_Block" and _gives_body(statement, found.name):
            return True
    return False


def _gives_body(block: Base, name: str) -> bool:
    """
    Tell whether an interface block gives an external routine ``name`` its
    interface: one that is neither generic nor abstract, by a body that is no
    separate module procedure's.
    """
    opening = require_part(block, "Interface_Stmt")
    return (
        get_generic_name(block) is None
        and not normalize(opening).startswith("abstract")
        and any(
            kind_of(body) in {"Subroutine_Stmt", "Function_Stmt"}
            and get_routine_name(body) == name
            and "module" not in list_prefix_specs(body)
            for body in walk(block)
        )
    )


def _is_derived_type(found: Declared, names: Names) -> bool:
    """
    Tell whether a name found in a routine's scopes is that of a derived type,
    whose structure constructor calls no routine.
    """
    return found.name in names.modules.read_declaring(found).types


def _is_substring(found: Declared, names: Names, call: Base) -> bool:
    """
    Tell whether a reference is a substring: ``text(1:4)`` of a CHARACTER
    variable ``text``.

    ``text(1)`` is none: it calls an external function ``text``.
    """
    declared = names.modules.read_declaring(found).variables.get(found.name)
    if (
        kind_of(call) != "Part_Ref"
        or declared is None
        or not normalize(declared.dtype).startswith("character")
    ):
        return False

    subscripts = list_subscripts(call)
    return (
        len(subscripts) == 1 and kind_of(subscripts[0]) == "Subscript_Triplet"
    )


def _read_actual(
    actual: Base, scopes: Scopes, routines: SourceRoutines
) -> _Actual:
    """
    Read what an **Actual argument** designates: the variable it starts from,
    and whether it may go through a pointer.

    ``a`` for ``a(i)%b``; nothing for ``k + 1`` or ``f(k)``.
    A reference to a function whose result is a pointer designates its
    target: it goes through a pointer.
    """
    kind = kind_of(actual)
    if calls_function(actual, actual, scopes):
        return _Actual(
            None,
            kind not in DEFINED_OPERATIONS | {"Data_Ref"}
            and any(
                callee in routines.pointer_results
                for callee in resolve_call(actual, scopes, routines).routines
            ),
        )
    if kind not in _DESIGNATING:
        return _Actual(None, False)

    # The variable that the reference starts from comes first:
    # ``a`` of ``a(i)%b``.
    # A literal such as ``'abc'(1:2)`` starts from none.
    named = list_names_in(actual)
    if not named:
        return _Actual(None, False)

    standing = scopes.find_standing_for(named[0], actual)
    variable = _find_variable_at(standing.name, standing.at, scopes)
    aliased = scopes.may_designate_pointer(
        actual, actual
    ) or scopes.may_designate_target(actual, actual)
    if isinstance(variable, Reason):
        return _Actual(None, aliased, variable)
    return _Actual(variable, aliased)


def _list_blocks_around(at: Base, scopes: Scopes) -> Iterator[Base]:
    """
    List the BLOCK constructs of the routine of ``scopes`` around the node
    ``at``, innermost first.
    """
    for node in walk_ancestors(at):
        if node is scopes.routine.node:
            return
        if kind_of(node) == "Block_Construct":
            yield node


def _find_meaning_at(
    name: str, at: Base, scopes: Scopes
) -> Declared | Unknown | None:
    """
    Find what ``name`` means at the node ``at`` of a routine: what the BLOCK
    constructs around it make it, else what the routine's scopes make it.
    """
    resolver = scopes.names.resolver
    for block in _list_blocks_around(at, scopes):
        found = resolver.find_in_scope(block, name)
        if found is not None:
            return found
    return resolver.find_meaning(scopes.routine.chain, name)


def _find_variable_at(
    name: str, at: Base, scopes: Scopes
) -> Variable | Reason | None:
    """
    Find the variable that ``name`` stands for at the node ``at`` of a
    routine.

    A variable of a BLOCK construct that keeps its value counts as one of the
    routine's own.
    A name that no scope names is an implicit variable of the routine.
    Returns a reason where the sources do not show what the name means, and
    where it may be an implicit variable of a host.
    Returns None for a variable of a BLOCK construct that ends with it.
    """
    routine = scopes.routine
    found = _find_meaning_at(name, at, scopes)
    unseen = Reason(
        routine.qualified,
        ReasonKind.UNSEEN_VARIABLE,
        f"changes {name}, which the sources do not show",
    )
    if found is None:
        return (
            unseen
            if routine.is_internal()
            else Variable(routine.qualified, name)
        )
    if not isinstance(found, Declared):
        return unseen
    if _is_block_local(found):
        if _keeps_block_value(found, scopes.names):
            return Variable(routine.qualified, name)
        return None
    return Variable(scopes.names.read_scope_name(found), found.name)


def _is_block_local(found: Declared) -> bool:
    """Tell whether a BLOCK construct declares a name that it names."""
    return found.module is None and kind_of(found.node) == "Block_Construct"


def _keeps_block_value(found: Declared, names: Names) -> bool:
    """
    Tell whether a variable that a BLOCK construct declares keeps its value
    from one run of the construct to the next: by SAVE, an initializer, or
    a statement besides its type declaration.
    """
    scope = names.modules.read_declaring(found)
    declared = scope.variables.get(found.name)
    return (
        declared is None
        or declared.initialized
        or "save" in declared.attributes
        or found.name in scope.attributed
        or any(
            kind_of(statement) == "Save_Stmt"
            for statement in list_children(
                find_part(found.node, "Specification_Part")
            )
        )
    )


def _apply_calls(
    changes: _Changes, summaries: Mapping[str, ChangeSummary]
) -> _Changes:
    """
    Add to what statements change by themselves what their calls change, as
    the summaries of their callees tell.

    A call changes what its callee changes, and each **Actual argument** for
    a **Dummy argument** through which the callee may change it.
    """
    applied = _Changes(
        variables=set(changes.variables),
        stores_aliased=changes.stores_aliased,
        reasons=set(changes.reasons),
    )
    for call in changes.calls:
        summary = summaries[call.callee]
        applied.variables |= summary.variables
        applied.stores_aliased |= summary.stores_aliased
        applied.reasons |= summary.reasons
        for dummy, actual in call.actuals.items():
            if dummy not in summary.changed_dummies:
                continue

            applied.stores_aliased |= actual.aliased
            if actual.variable is not None:
                applied.variables.add(actual.variable)
            if actual.unseen is not None:
                applied.reasons.add(actual.unseen)
    return applied


def _summarize(changes: _Changes, routine: _Routine) -> ChangeSummary:
    """
    Summarize what a routine changes from what its statements and their calls
    change.

    Its own variables are left out but those that outlive its call.
    """
    return ChangeSummary(
        variables=frozenset(
            variable
            for variable in changes.variables
            if variable.scope != routine.qualified
            or (
                variable.name not in routine.escaping
                and (routine.saves_all or variable.name in routine.outliving)
            )
        ),
        changed_dummies=routine.changed_dummies,
        stores_aliased=changes.stores_aliased,
        reasons=frozenset(changes.reasons),
    )


def _follow_calls(routines: Iterable[_Routine]) -> dict[str, ChangeSummary]:
    """
    Summarize each routine, following its calls.

    Routines that call each other are summarized together: each summary
    grows from what the routine changes by itself until no summary grows.
    """
    routines = list(routines)
    summaries = {
        routine.qualified: _summarize(_Changes(), routine)
        for routine in routines
    }
    growing = True
    while growing:
        growing = False
        for routine in routines:
            summary = _summarize(
                _apply_calls(routine.own_changes, summaries), routine
            )
            if summary != summaries[routine.qualified]:
                summaries[routine.qualified] = summary
                growing = True
    return summaries
