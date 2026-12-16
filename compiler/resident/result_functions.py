"""
Tell whether the functions that a statement calls only compute their results.

A split runs some statements of an iteration after the other statements of all
iterations, and copies others into several nests.
A call in such a statement runs at another time, or more than once.
That changes nothing where the function only computes its result, from its
arguments and what it reads, and cannot see what the other nests write:

    pure real(8) function weighted(p, f) result(r)   ! or without PURE
      type(point), intent(in) :: p
      real(8), intent(in) :: f(:)
      r = p%dist * f(p%i)
    end function

A function does more where it:
- assigns anything but its result and its locals;
- has a local that keeps its value between calls (SAVE, DATA, an initial value)
  or shares its storage (COMMON, EQUIVALENCE);
- has a dummy argument that is neither INTENT(IN) nor VALUE;
- holds a statement other than an assignment, IF, SELECT CASE or DO;
- calls a function that does more.

A function written inside the routine must not name the arrays that the other
nests write, nor the scalars that the nest computes.
A function written elsewhere cannot see them where they are the routine's own
dummy arguments or locals and no call is handed the arrays.

A name means what Fortran's host and use association make it.
A module that the sources do not hold may bring any name, but an intrinsic one
none of the project's (see ``uses.is_intrinsic_module``).
Where an operator, an assignment or a return may call a routine that no name
shows, nothing is taken for a result (see ``ResultFunctions.may_redefine``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    kind_of,
    read_assignment_target,
    read_reference_name,
    read_result_name,
)
from compiler.frontend.uses import is_intrinsic_module, read_use_statement
from compiler.resident.names import (
    DEFINED_OPERATIONS,
    Brought,
    Import,
    Modules,
    Names,
    list_brought_from,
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
_SPECIFICATIONS = frozenset(
    {"Use_Stmt", "Implicit_Stmt", "Type_Declaration_Stmt", "Parameter_Stmt"}
)

# The statements of a specification that name what they do not declare: what a
# USE statement brings is the module's, and a PUBLIC or PRIVATE statement or a
# MODULE PROCEDURE line names a routine written elsewhere.
_NOT_DECLARING = frozenset({"Use_Stmt", "Access_Stmt", "Procedure_Stmt"})

# A generic interface that may give an intrinsic operator, or assignment, a
# routine of its own.
_REDEFINING = re.compile(r"(?i)\b(?:operator|assignment)\s*\(")

# How deep calls are followed from the statement.
_DEPTH = 4


class _Function(NamedTuple):
    """A function that a call reaches, with the scopes its names come from."""

    routine: Procedure

    # Whether it is written inside the routine whose statement calls it, where
    # it sees that routine's variables.
    inside: bool


class _Held(NamedTuple):
    """
    What a scope holds under a name: a function, or None where it holds
    something else or what it holds cannot be told.
    """

    function: _Function | None


class _Call(NamedTuple):
    """A call: the lower-case name of what it calls, and its node."""

    name: str
    node: Base


class ResultFunctions:
    """
    The calls of the statements of one routine, and whether the functions they
    reach only compute their results.
    """

    def __init__(self, scope: Procedure, modules: Modules):
        self.scope, self.modules = scope, modules
        self.names = Names(scope, modules)
        self._checked: dict[tuple[int, frozenset[str]], bool] = {}
        self._found: dict[tuple[int, str], _Held | None] = {}
        self._offered: dict[tuple[str, str, str], _Held | None] = {}
        self._redefining: dict[int, bool] = {}
        self._modules_redefining: dict[tuple[str, str, bool], bool] = {}

    def calls_only_results(
        self,
        statement: Base,
        hidden: Collection[str],
        unseen: Collection[str],
    ) -> bool:
        """
        Tell whether every function that a statement calls only computes its
        result and cannot see the lower-case names ``hidden`` and ``unseen``.

        Where the statement calls a function, those must be dummy arguments or
        locals of the routine.
        A call may be handed an unseen one, whose value it reads at the call,
        but not a hidden one.
        """
        if self.may_redefine((self.scope.node, *self.scope.hosts)):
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
            not set(list_names_in(call.node)) & set(hidden)
            and self._check(call.name, self.scope, invisible, _DEPTH)
            for call in calls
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
        hidden_in_reach = hidden if found.inside else set()

        # A recursive function is taken for one that does not compute only its
        # result until its body says otherwise.
        return _compute_once(
            self._checked,
            (id(found.routine.node), frozenset(hidden_in_reach)),
            provisional=False,
            compute=lambda: self._check_body(found, hidden_in_reach, depth),
        )

    def _check_body(
        self, found: _Function, hidden: set[str], depth: int
    ) -> bool:
        """Tell whether a function's body only computes its result."""
        node = found.routine.node
        header = read_heading(node)
        if (
            kind_of(header) != "Function_Stmt"
            or hidden & set(list_names_in(node))
            or self.may_redefine((node, *found.routine.hosts))
        ):
            return False

        # SAVE, DATA, COMMON and EQUIVALENCE statements, among others, give a
        # local storage that lasts or that another name shares.
        specification = find_part(node, "Specification_Part")
        if specification is not None and any(
            kind_of(item) not in _SPECIFICATIONS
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

        assignable = {read_result_name(header)} | {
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

        names = Names(found.routine, self.modules)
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
            calls = self._list_calls(statement, names, found.routine)
            if calls is None or not all(
                self._check(call.name, found.routine, hidden, depth - 1)
                for call in calls
            ):
                return False
        return True

    def _list_calls(
        self, node: Base, names: Names, caller: Procedure
    ) -> list[_Call] | None:
        """
        List the calls in a statement or an expression of ``caller``.

        A reference with subscripts is a call where its name is no array (see
        ``Names.is_call``).
        A reference that the parser takes for an intrinsic is a call where a
        scope of the caller holds its name.
        Returns None where a routine that no name shows may be called: by a
        defined operation, or through a component, as ``object%next(1)`` is
        where ``next`` is bound to the type.
        """
        calls: list[_Call] = []
        for item in walk(node):
            kind = kind_of(item)
            if kind in DEFINED_OPERATIONS or (
                kind == "Data_Ref" and names.locate_reference(item) is None
            ):
                return None

            if kind in {
                "Function_Reference",
                "Structure_Constructor",
                "Call_Stmt",
            }:
                calls.append(_Call(read_reference_name(item), item))
            elif kind == "Intrinsic_Function_Reference":
                name = read_reference_name(item)
                if self._find(name, caller) is not None:
                    calls.append(_Call(name, item))
            elif names.is_call(item):
                calls.append(_Call(read_reference_name(item), item))
        return calls

    def _find(self, name: str, caller: Procedure) -> _Held | None:
        """
        Find what ``caller`` calls by ``name``: what the innermost of its scopes
        that holds the name holds under it.

        Returns None where none does: the name is an intrinsic routine's, or one
        of no source of the project.
        """
        key = (id(caller.node), name)
        if key not in self._found:
            chain = (caller.node, *caller.hosts)
            held = None
            for index in range(len(chain)):
                # Written in the routine itself, or in one written inside it.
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
        has none and does not rename it, and its module offers it.
        Returns None where none brings it.
        """
        found: dict[int, _Function] = {}
        for brought in list_brought_from(imports, name):
            held = self._find_offered(brought)
            if held is None and not brought.listed:
                continue
            if held is None or held.function is None:
                return _Held(None)

            found[id(held.function.routine.node)] = held.function

        if not found:
            return None

        return _Held(next(iter(found.values())) if len(found) == 1 else None)

    def _find_offered(self, brought: Brought) -> _Held | None:
        """
        Find what a module offers under the name that a USE statement brings:
        what it holds under the name where it lets the scopes that use it see
        it.

        An intrinsic module offers none of the project's names, and one that the
        sources do not hold may offer any.
        Returns None where the module offers nothing under the name.
        """
        module, name = brought.module, brought.original_name

        def read_offer() -> _Held | None:
            node = (
                None
                if brought.nature == "intrinsic"
                else self.modules.find_module(module)
            )
            if node is None:
                return (
                    None
                    if is_intrinsic_module(module, brought.nature)
                    else _Held(None)
                )
            if not self.modules.shows(module, name):
                return None

            return self._find_held(
                name, (node,), f"{module}::{name}", inside=False
            )

        # A module that uses itself, on the way, offers what cannot be told.
        return _compute_once(
            self._offered,
            (module, brought.nature, name),
            provisional=_Held(None),
            compute=read_offer,
        )

    def may_redefine(self, chain: Sequence[Base]) -> bool:
        """
        Tell whether a routine that no name shows may be called in the scope
        ``chain[0]``, in the scopes ``chain[1:]``.

        An intrinsic operator or an assignment may call one where a generic
        interface for it is accessible: defined in a scope of the chain, or
        brought by its USE statements.
        A derived type binds such an interface wherever its objects are, so a
        binding in any module used on the way counts too, and so does a module
        that the sources do not hold.
        A FINAL binding counts as well: an assignment calls its routine on the
        object it replaces, and a return on each local object.
        """
        key = id(chain[0])
        if key not in self._redefining:
            self._redefining[key] = any(
                self._redefines(node, accessible=True) for node in chain
            )
        return self._redefining[key]

    def _redefines(self, node: Base, accessible: bool) -> bool:
        """
        Tell whether a scope gives an operator, assignment or finalization a
        routine: by a binding of a derived type it defines, by a generic
        interface for an operator or assignment, or through a module it uses.

        Where the scope is not ``accessible`` from the one asked about, only the
        bindings of derived types count.
        """
        specification = find_part(node, "Specification_Part")
        for item in walk(specification) if specification is not None else ():
            kind = kind_of(item)
            if kind == "Use_Stmt":
                statement = read_use_statement(item)
                only = statement.only
                if (accessible and only and _REDEFINING.search(str(item))) or (
                    self._module_redefines(
                        statement.module,
                        statement.nature,
                        accessible and not only,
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

    def _module_redefines(
        self, module: str, nature: str, accessible: bool
    ) -> bool:
        """
        Tell whether a module gives an operator, assignment or finalization a
        routine.

        ``nature`` is that of the USE statement (see ``Import``).
        """

        def read_redefines() -> bool:
            node = (
                None
                if nature == "intrinsic"
                else self.modules.find_module(module)
            )
            if node is None:
                return not is_intrinsic_module(module, nature)

            return self._redefines(node, accessible)

        # A module that uses itself, on the way, is taken to.
        return _compute_once(
            self._modules_redefining,
            (module, nature, accessible),
            provisional=True,
            compute=read_redefines,
        )


def _compute_once[Key, Value](
    cache: dict[Key, Value],
    key: Key,
    *,
    provisional: Value,
    compute: Callable[[], Value],
) -> Value:
    """
    Compute the value of ``key`` once, and keep it in ``cache``.

    While ``compute`` runs, ``key`` holds ``provisional``: what a computation
    that comes back to the same key gets, through a recursive function or a
    module that uses itself.
    """
    if key not in cache:
        cache[key] = provisional
        cache[key] = compute()
    return cache[key]


def _list_statements(node: Base) -> Iterable[Base]:
    """List the statements of a part of a scope, those of its constructs too."""
    return (item for item in walk(node) if kind_of(item).endswith("_Stmt"))


def _declares(node: Base, name: str) -> bool:
    """
    Tell whether a scope gives ``name`` a meaning of its own besides a routine
    written in it: a dummy argument, or what a statement of its specification
    declares (a variable, an interface, an external or intrinsic routine, a
    derived type).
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
        if found is None or "pointer" in found.declaration.attributes:
            return True
    return False
