"""
Tell whether the functions that a statement calls only compute their results.

A pass that splits a loop nest runs some statements of an iteration after the
other statements of all iterations, and copies others into several nests. A
call in such a statement runs at another time, or more than once. Where the
called function only computes its result, from its arguments and what it
reads, and cannot see the arrays that the other nests write, it gives the same
value at either time and changes nothing:

    pure real(8) function weighted(p, f) result(r)   ! or without PURE
      type(point), intent(in) :: p
      real(8), intent(in) :: f(:)
      r = p%dist * f(p%i)
    end function

A function that assigns anything but its result and its locals (a counted DO
assigns its variable, and a pointer component leads out of a local), whose
locals keep values from call to call (SAVE, an initial value or DATA) or share
storage (COMMON, EQUIVALENCE), whose dummy arguments are not INTENT(IN) or
VALUE, or that holds another kind of statement than assignments, IF, SELECT
CASE and DO, does not only compute its result; neither does one that calls a
function that does not. A function written inside the procedure sees its
variables: it must not name the arrays that the other nests write, nor the
scalars that the nest assigns, which it would read at another time. A function
written elsewhere cannot see them where they are the procedure's own dummy
arguments or locals and no call is handed the arrays.

A name means what the innermost scope that declares it, writes a procedure of
that name or brings it by a USE statement holds under it, as Fortran's rules
of host and use association say: a procedure's USE statement hides a function
of its host, and a function of the project may hide an intrinsic one. A module
that the sources do not hold may bring any name. An operator or an assignment
calls a procedure where a generic interface redefines it, and so do an
assignment and a return where a FINAL binding finalizes an object (see
``ResultFunctions._may_redefine``); where one may, nothing is taken for a
result.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.kinds import INTRINSIC_KINDS
from compiler.frontend.syntax import (
    find_part,
    kind_of,
    list_children,
    read_assignment_target,
    read_reference_name,
)
from compiler.frontend.uses import IEEE_MODULES, read_use_statement
from compiler.resident.names import (
    Import,
    Modules,
    Names,
    read_imports,
    read_path,
)
from compiler.resident.procedures import (
    Procedure,
    find_do_variable,
    list_dummy_names,
    list_names_in,
    list_written_in,
    read_declarations,
    read_heading,
    read_routine_name,
)

# The statements a function that only computes its result may hold.
_STATEMENTS = frozenset(
    {
        "Assignment_Stmt",
        "If_Stmt",
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "Select_Case_Stmt",
        "Case_Stmt",
        "End_Select_Stmt",
        "Nonlabel_Do_Stmt",
        "End_Do_Stmt",
        "Cycle_Stmt",
        "Exit_Stmt",
        "Continue_Stmt",
        "Return_Stmt",
    }
)

# The statements its specification part may hold: none gives a local storage
# that lasts from call to call or that another name shares.
_DECLARATIONS = frozenset(
    {"Use_Stmt", "Implicit_Stmt", "Type_Declaration_Stmt", "Parameter_Stmt"}
)

# The statements of a specification that name what they do not declare: what a
# USE statement brings is the module's, and a PUBLIC or PRIVATE statement or a
# MODULE PROCEDURE line names a procedure written elsewhere.
_NOT_DECLARING = frozenset({"Use_Stmt", "Access_Stmt", "Procedure_Stmt"})

# Defined operations call procedures that no name in the expression shows.
_DEFINED_OPERATIONS = frozenset({"Expr", "Level_1_Expr"})

# A generic interface that may give an intrinsic operator, or assignment, a
# procedure of its own.
_REDEFINING = re.compile(r"(?i)\b(?:operator|assignment)\s*\(")

# The modules of the processor: they bring none of the names of the project's
# sources, and redefine no operation.
_INTRINSIC_MODULES = frozenset(
    {*INTRINSIC_KINDS, *IEEE_MODULES, "ieee_features"}
)

# How deep calls are followed from the statement.
_DEPTH = 4


class _Function(NamedTuple):
    """A function that a call reaches, with the scopes its names come from."""

    procedure: Procedure

    # Whether it is written inside the procedure whose statement calls it,
    # where it sees that procedure's variables.
    inside: bool


class _Held(NamedTuple):
    """
    What a scope holds under a name: a function, or None where it holds
    something else or what it holds cannot be told.
    """

    function: _Function | None


class ResultFunctions:
    """
    The calls of the statements of one procedure, and whether the functions
    they reach only compute their results.
    """

    def __init__(self, scope: Procedure, names: Names, modules: Modules):
        self.scope, self.names, self.modules = scope, names, modules
        self._checked: dict[tuple[int, frozenset[str]], bool] = {}
        self._found: dict[tuple[int, str], _Held | None] = {}
        self._offered: dict[tuple[str, str], _Held | None] = {}
        self._redefining: dict[int, bool] = {}
        self._modules_redefining: dict[tuple[str, bool], bool] = {}

    def calls_only_results(
        self,
        statement: Base,
        hidden: Collection[str],
        unseen: Collection[str] = (),
    ) -> bool:
        """
        Tell whether every function that a statement calls only computes its
        result and cannot see the variables ``hidden`` and ``unseen``, in lower
        case.

        Where the statement calls a function at all, every one of them must be
        a dummy argument or a local of the procedure, and no call is handed a
        hidden one. A call may be handed an unseen one: it reads its value at
        the call.
        """
        if self._may_redefine((self.scope.node, *self.scope.hosts)):
            return False

        calls = self._list_calls(statement, self.names, self.scope)
        if calls is None:
            return False
        if not calls:
            return True

        invisible = set(hidden) | set(unseen)
        if any(
            name not in self.names.own or self.names.locate(name) is None
            for name in invisible
        ):
            return False
        return all(
            not set(list_names_in(call)) & set(hidden)
            and self._check(name, self.scope, invisible, _DEPTH)
            for name, call in calls
        )

    def _check(
        self, name: str, caller: Procedure, hidden: set[str], depth: int
    ) -> bool:
        """
        Tell whether the function ``name``, called in ``caller``, only computes
        its result and cannot see ``hidden``.
        """
        held = self._find(name, caller)
        if held is None or held.function is None or depth == 0:
            return False

        found = held.function
        key = (
            id(found.procedure.node),
            frozenset(hidden if found.inside else ()),
        )
        if key not in self._checked:
            # A recursive function is taken for one that does not compute only
            # its result until its body says otherwise.
            self._checked[key] = False
            self._checked[key] = self._check_body(
                found, hidden if found.inside else set(), depth
            )
        return self._checked[key]

    def _check_body(
        self, found: _Function, hidden: set[str], depth: int
    ) -> bool:
        """Tell whether a function's body only computes its result."""
        node = found.procedure.node
        heading = read_heading(node)
        if (
            kind_of(heading) != "Function_Stmt"
            or hidden & set(list_names_in(node))
            or self._may_redefine((node, *found.procedure.hosts))
        ):
            return False

        # SAVE, DATA, COMMON and EQUIVALENCE statements, among others, give a
        # local storage that lasts or that another name shares.
        specification = find_part(node, "Specification_Part")
        if specification is not None and any(
            kind_of(item) not in _DECLARATIONS
            for item in _list_statements(specification)
        ):
            return False

        declared = read_declarations(node)
        dummies = set(list_dummy_names(node))
        if any(
            name not in declared
            or not (
                "intent(in)" in declared[name].attributes.replace(" ", "")
                or "value" in declared[name].attributes
            )
            for name in dummies
        ):
            return False

        assignable = {_read_result_name(heading)} | {
            name
            for name, declaration in declared.items()
            if name not in dummies
            and "save" not in declaration.attributes
            and not declaration.initialized
        }
        execution = find_part(node, "Execution_Part")
        statements = list(_list_statements(execution)) if execution else []
        if any(kind_of(item) not in _STATEMENTS for item in statements):
            return False

        names = Names(found.procedure, self.modules)
        for item in statements:
            # A counted DO assigns its variable.
            variable = (
                find_do_variable(item)
                if kind_of(item) == "Nonlabel_Do_Stmt"
                else None
            )
            if (variable is not None and variable not in assignable) or (
                kind_of(item) == "Assignment_Stmt"
                and (
                    list_names_in(read_assignment_target(item))[0]
                    not in assignable
                    or _reaches_out(read_assignment_target(item), names)
                )
            ):
                return False

        for statement in statements:
            calls = self._list_calls(statement, names, found.procedure)
            if calls is None or not all(
                self._check(name, found.procedure, hidden, depth - 1)
                for name, _call in calls
            ):
                return False
        return True

    def _list_calls(
        self, node: Base, names: Names, caller: Procedure
    ) -> list[tuple[str, Base]] | None:
        """
        List the calls in a statement or an expression of ``caller``, each with
        the lower-case name of what it calls.

        A reference with subscripts calls a function where its name is no array
        that the procedure sees: ``real :: tick`` may declare the type of an
        external function. A reference that the parser takes for an intrinsic
        one calls what a scope of the caller holds under the name, if any.
        Returns None for a defined operation, and for a reference to a
        component that no type shows to be data, as ``object%next(1)`` is
        where ``next`` is bound to the type: no name shows their procedures.
        """
        calls: list[tuple[str, Base]] = []
        for item in walk(node):
            kind = kind_of(item)
            if kind in _DEFINED_OPERATIONS or (
                kind == "Data_Ref" and names.locate_reference(item) is None
            ):
                return None

            if kind in {
                "Function_Reference",
                "Structure_Constructor",
                "Call_Stmt",
            }:
                calls.append((read_reference_name(item), item))
            elif kind == "Intrinsic_Function_Reference":
                name = read_reference_name(item)
                if self._find(name, caller) is not None:
                    calls.append((name, item))
            elif kind == "Part_Ref" and (
                kind_of(item.parent) != "Data_Ref"
                or list_children(item.parent)[0] is item
            ):
                name = read_reference_name(item)
                located = names.locate(name)
                if located is None or located[1].bounds is None:
                    calls.append((name, item))
        return calls

    def _find(self, name: str, caller: Procedure) -> _Held | None:
        """
        Find what ``caller`` calls by ``name``: what the innermost of its scopes
        that holds the name holds under it.

        Returns None where none does: the name is an intrinsic procedure's, or
        one of no source of the project.
        """
        key = (id(caller.node), name)
        if key not in self._found:
            chain = (caller.node, *caller.hosts)
            held = None
            for index in range(len(chain)):
                # Written in the procedure itself, or in one written inside it.
                inside = any(item is self.scope.node for item in chain[index:])
                held = self._find_held(
                    name, chain[index:], f"{caller.qualified}::{name}", inside
                )
                if held is not None:
                    break
            self._found[key] = held
        return self._found[key]

    def _find_held(
        self, name: str, chain: Sequence[Base], qualified: str, inside: bool
    ) -> _Held | None:
        """
        Find what the scope ``chain[0]``, in the scopes ``chain[1:]``, holds
        under ``name``: a function written in it, something its specification
        declares, or what its USE statements bring.

        Returns None where it holds nothing under the name.
        """
        node = chain[0]
        if _declares(node, name):
            return _Held(None)

        written = [
            item
            for item in list_written_in(node)
            if read_routine_name(item) == name
        ]
        if written:
            return _Held(
                _Function(
                    Procedure(qualified, written[0], tuple(chain)), inside
                )
                if len(written) == 1
                else None
            )
        return self._find_brought(read_imports(node), name)

    def _find_brought(
        self, imports: Iterable[Import], name: str
    ) -> _Held | None:
        """
        Find what USE statements bring under ``name``.

        A statement brings the name where its ONLY list names it, or where it
        has none and does not rename it, and its module offers it. Returns None
        where none brings it.
        """
        found: dict[int, _Function] = {}
        for module, listed, there in _list_offering(imports, name):
            held = self._find_offered(module, there)
            if held is None and not listed:
                continue
            if held is None or held.function is None:
                return _Held(None)
            found[id(held.function.procedure.node)] = held.function
        if not found:
            return None
        return _Held(next(iter(found.values())) if len(found) == 1 else None)

    def _find_offered(self, module: str, name: str) -> _Held | None:
        """
        Find what ``module`` offers under ``name``: what it holds under the name
        where it lets the scopes that use it see it.

        A module of the processor offers none of the project's names, and one
        that the sources do not hold may offer any. Returns None where the
        module offers nothing under the name.
        """
        if module in _INTRINSIC_MODULES:
            return None

        key = (module, name)
        if key not in self._offered:
            # A module that uses itself, on the way, offers what cannot be told.
            self._offered[key] = _Held(None)
            node = self.modules.find_module(module)
            if node is not None:
                self._offered[key] = (
                    self._find_held(name, (node,), f"{module}::{name}", False)
                    if self.modules.shows(module, name)
                    else None
                )
        return self._offered[key]

    def _may_redefine(self, chain: Sequence[Base]) -> bool:
        """
        Tell whether an intrinsic operator or an assignment may call a procedure
        in the scope ``chain[0]``, in the scopes ``chain[1:]``, or the scope
        call one as it returns.

        It may where a generic interface for an operator or for assignment is
        accessible there: one that a scope of the chain defines, or that its
        USE statements bring. A derived type binds such an interface wherever
        its objects are, so a binding in any module used on the way, directly
        or not, counts too, and so does a module that the sources do not hold.
        So does a FINAL binding, whose procedure an assignment calls on the
        object that it replaces and a return on each local object.
        """
        key = id(chain[0])
        if key not in self._redefining:
            self._redefining[key] = any(
                self._redefines(node, True) for node in chain
            )
        return self._redefining[key]

    def _redefines(self, node: Base, accessible: bool) -> bool:
        """
        Tell whether a scope gives an operator, assignment or finalization a
        procedure: a derived type that it defines binds one, it defines a
        generic interface for an operator or assignment, or a module that it
        uses does either.

        Where the scope is not ``accessible`` from the one asked about, only
        what derived types bind counts.
        """
        specification = find_part(node, "Specification_Part")
        for item in walk(specification) if specification is not None else ():
            kind = kind_of(item)
            if kind == "Use_Stmt":
                statement = read_use_statement(item)
                only = statement.only
                if (accessible and only and _REDEFINING.search(str(item))) or (
                    self._module_redefines(
                        statement.module, accessible and not only
                    )
                ):
                    return True
            elif kind == "Final_Binding" or (
                (
                    kind == "Generic_Binding"
                    or (kind == "Interface_Stmt" and accessible)
                )
                and _REDEFINING.search(str(item))
            ):
                return True
        return False

    def _module_redefines(self, module: str, accessible: bool) -> bool:
        """
        Tell whether a module gives an operator, assignment or finalization a
        procedure.
        """
        if module in _INTRINSIC_MODULES:
            return False

        key = (module, accessible)
        if key not in self._modules_redefining:
            # A module that uses itself, on the way, is taken to.
            self._modules_redefining[key] = True
            node = self.modules.find_module(module)
            self._modules_redefining[key] = node is None or self._redefines(
                node, accessible
            )
        return self._modules_redefining[key]


def _read_result_name(heading: Base) -> str:
    """Read the name of a function's result: that of RESULT, or its own."""
    suffix = heading.items[3] if len(heading.items) > 3 else None
    if (
        suffix is not None
        and kind_of(suffix) == "Suffix"
        and suffix.items[0] is not None
    ):
        return str(suffix.items[0]).lower()
    return str(heading.items[1]).lower()


def _list_statements(node: Base) -> Iterable[Base]:
    """List the statements of a part of a scope, those of its constructs too."""
    return (item for item in walk(node) if kind_of(item).endswith("_Stmt"))


def _declares(node: Base, name: str) -> bool:
    """
    Tell whether a scope gives ``name`` a meaning of its own besides a
    procedure written in it: a dummy argument, or what a statement of its
    specification declares (a variable, an interface, an external or
    intrinsic procedure, a derived type).
    """
    if kind_of(node) in {
        "Function_Subprogram",
        "Subroutine_Subprogram",
    } and name in list_dummy_names(node):
        return True

    specification = find_part(node, "Specification_Part")
    return specification is not None and any(
        name in list_names_in(item)
        for item in _list_statements(specification)
        if kind_of(item) not in _NOT_DECLARING
    )


def _list_offering(
    imports: Iterable[Import], name: str
) -> Iterable[tuple[str, bool, str]]:
    """
    List the modules that USE statements may bring ``name`` from: each with
    whether the statement's ONLY list names it, and the name there.
    """
    for module, only, names in imports:
        if name in names:
            yield module, True, names[name]
        elif not only and name not in names.values():
            # Not on the list, or renamed away.
            yield module, False, name


def _reaches_out(target: Base, names: Names) -> bool:
    """
    Tell whether an assignment's target may lie outside the variable that it
    names: a pointer component on its path may point anywhere, as one that the
    type initializes or that a copied object brought does.
    """
    if kind_of(target) != "Data_Ref":
        return False

    path = read_path(target)
    if path is None:
        return True
    for end in range(2, len(path) + 1):
        found = names.locate_component(path[:end])
        if found is None or "pointer" in found[1].attributes:
            return True
    return False
