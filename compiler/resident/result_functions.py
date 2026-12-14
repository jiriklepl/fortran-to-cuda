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
assigns its variable), whose locals keep values from call to call (SAVE, an
initial value or DATA) or share storage (COMMON, EQUIVALENCE), whose dummy
arguments are not INTENT(IN) or VALUE, or that holds another kind of
statement than assignments, IF, SELECT CASE and DO, does not only compute its
result; neither does one that calls a function that does not. A function
written inside the procedure sees its variables: it must not name the arrays
that the other nests write, nor the scalars that the nest assigns, which it
would read at another time. A function written elsewhere cannot see them
where they are the procedure's own dummy arguments or locals and no call is
handed the arrays.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import find_part, kind_of
from compiler.resident.names import (
    Modules,
    Names,
    list_brought_from,
    read_imports,
)
from compiler.resident.procedures import (
    Procedure,
    find_do_variable,
    list_dummy_names,
    list_names_in,
    read_declarations,
    read_heading,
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

# Defined operations call procedures that no name in the expression shows.
_DEFINED_OPERATIONS = frozenset({"Expr", "Level_1_Expr"})

# How deep calls are followed from the statement.
_DEPTH = 4

# The parts of a procedure or a module that hold the procedures written in it.
_SUBPROGRAM_PARTS = ("Internal_Subprogram_Part", "Module_Subprogram_Part")


class _Function(NamedTuple):
    """A function that a call reaches, with the scopes its names come from."""

    procedure: Procedure

    # Whether it is written inside the procedure whose statement calls it,
    # where it sees that procedure's variables.
    inside: bool


class ResultFunctions:
    """
    The calls of the statements of one procedure, and whether the functions
    they reach only compute their results.
    """

    def __init__(self, scope: Procedure, names: Names, modules: Modules):
        self.scope, self.names, self.modules = scope, names, modules
        self._checked: dict[tuple[int, frozenset[str]], bool] = {}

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
        calls = _list_calls(statement, self.names)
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
            and self._check(name, self.scope, self.names, invisible, _DEPTH)
            for name, call in calls
        )

    def _check(
        self,
        name: str,
        caller: Procedure,
        names: Names,
        hidden: set[str],
        depth: int,
    ) -> bool:
        """
        Tell whether the function ``name``, called in ``caller``, only computes
        its result and cannot see ``hidden``.
        """
        found = self._find(name, caller, names)
        if found is None or depth == 0:
            return False

        node = found.procedure.node
        key = (id(node), frozenset(hidden if found.inside else ()))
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
        if kind_of(heading) != "Function_Stmt":
            return False

        if hidden & set(list_names_in(node)):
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
        result = _read_result_name(heading)
        if any(
            name not in declared
            or not (
                "intent(in)" in declared[name].attributes.replace(" ", "")
                or "value" in declared[name].attributes
            )
            for name in dummies
        ):
            return False

        assignable = {result} | {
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

        # A counted DO assigns its variable.
        targets = [
            list_names_in(item.items[0])[0]
            if kind_of(item) == "Assignment_Stmt"
            else find_do_variable(item)
            for item in statements
            if kind_of(item) in {"Assignment_Stmt", "Nonlabel_Do_Stmt"}
        ]
        if any(
            target is not None and target not in assignable
            for target in targets
        ):
            return False

        names = Names(found.procedure, self.modules)
        for statement in statements:
            calls = _list_calls(statement, names)
            if calls is None or not all(
                self._check(name, found.procedure, names, hidden, depth - 1)
                for name, _call in calls
            ):
                return False
        return True

    def _find(
        self, name: str, caller: Procedure, names: Names
    ) -> _Function | None:
        """
        Find the function that ``caller`` calls by ``name``: one written in it
        or in one of its hosts, or one that its USE statements bring.

        Returns None where no source of the project holds exactly one.
        """
        chain = (caller.node, *caller.hosts)
        for index, node in enumerate(chain):
            written = list(_list_written(node, name))
            if len(written) > 1:
                return None
            if written:
                # Written in the procedure itself, or in one written inside it.
                inside = any(item is self.scope.node for item in chain[index:])
                return _Function(
                    Procedure(
                        f"{caller.qualified}::{name}",
                        written[0],
                        chain[index:],
                    ),
                    inside,
                )

        for module, there in list_brought_from(names.imports, name):
            found = self._find_in_module(module, there, ())
            if found is not None:
                return found
        return None

    def _find_in_module(
        self, module: str, name: str, seen: tuple[str, ...]
    ) -> _Function | None:
        """
        Find the function ``name`` that ``module`` holds, or that the module
        passes on from the modules it uses.
        """
        node = None if module in seen else self.modules.find_module(module)
        if node is None or len(seen) >= _DEPTH:
            return None

        written = list(_list_written(node, name))
        if len(written) == 1:
            return _Function(
                Procedure(f"{module}::{name}", written[0], (node,)), False
            )
        if written:
            return None

        for there_module, there in list_brought_from(read_imports(node), name):
            found = self._find_in_module(there_module, there, (*seen, module))
            if found is not None:
                return found
        return None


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


def _list_written(node: Base, name: str) -> Iterator[Base]:
    """
    List the procedures named ``name`` written in a procedure or a module,
    directly.
    """
    for part in _SUBPROGRAM_PARTS:
        found = find_part(node, part)
        if found is None:
            continue
        for item in found.content:
            if (
                kind_of(item)
                in {"Function_Subprogram", "Subroutine_Subprogram"}
                and str(read_heading(item).items[1]).lower() == name
            ):
                yield item


def _list_statements(node: Base) -> Iterator[Base]:
    """List the statements of an execution part, those of its constructs too."""
    for item in walk(node):
        if kind_of(item).endswith("_Stmt"):
            yield item


def _list_calls(node: Base, names: Names) -> list[tuple[str, Base]] | None:
    """
    List the calls in a statement or an expression, each with the lower-case
    name of what it calls.

    A reference with subscripts calls a function where its name is no array
    that the procedure sees: ``real :: tick`` may declare the type of an
    external function. Returns None for a defined operation, whose procedure
    no name shows.
    """
    calls: list[tuple[str, Base]] = []
    for item in walk(node):
        kind = kind_of(item)
        if kind in _DEFINED_OPERATIONS:
            return None
        if kind in {"Function_Reference", "Structure_Constructor", "Call_Stmt"}:
            calls.append((str(item.items[0]).lower(), item))
        elif kind == "Part_Ref" and (
            kind_of(item.parent) != "Data_Ref" or item.parent.items[0] is item
        ):
            name = str(item.items[0]).lower()
            located = names.locate(name)
            if located is None or located[1].bounds is None:
                calls.append((name, item))
    return calls
