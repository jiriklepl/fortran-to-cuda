"""
What the export of resident entries asks of a parse tree, whatever the question
is about.

The kinds of nodes and the sets of them that several modules name, and the
readings of a loop, a reference or a list of statements that they share.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator
from hashlib import sha256

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Intrinsic_Function_Reference,
    Name,
    Nullify_Stmt,
    Pointer_Assignment_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_do_counter,
    find_part,
    get_allocation_object,
    get_argument_list,
    get_assignment_target,
    kind_of,
    list_children,
    require_part,
)

DO_CONSTRUCT = "Block_Nonlabel_Do_Construct"
DO_STATEMENT = "Nonlabel_Do_Stmt"
SUBSCRIPTS = "Section_Subscript_List"

# The intrinsic functions that ask about an array without reading a value of it.
INQUIRIES = frozenset(
    {
        "lbound",
        "ubound",
        "size",
        "shape",
        "allocated",
        "associated",
        "present",
        "kind",
        "rank",
        "storage_size",
        "is_contiguous",
    }
)

# The statements that open the parts of a construct whose own statements are
# host code.
CONSTRUCT_HEADERS = frozenset(
    {"If_Then_Stmt", "Else_If_Stmt", "Associate_Stmt", "Select_Case_Stmt"}
)

# The inquiry that says whether an array with the attribute exists.
EXISTS = {
    "allocatable": "allocated",
    "pointer": "associated",
    "optional": "present",
}

# The attributes of an array that may not be there when it is named.
ABSENT = frozenset(EXISTS)

# The statements through which control leaves the statements around them.
LEAVING = frozenset(
    {
        "Return_Stmt",
        "Goto_Stmt",
        "Computed_Goto_Stmt",
        "Stop_Stmt",
        "Error_Stop_Stmt",
        "Exit_Stmt",
        "Cycle_Stmt",
    }
)

# What names the routine of a function reference: fparser reads one without
# arguments as a constructor of a type.
FUNCTION_NAMES = frozenset({"Name", "Type_Name"})

# A declared derived type, with its name.
DERIVED_TYPE = re.compile(r"(?:type|class)\s*\(\s*(\w+)\s*\)")

# The constructs and statements under which a statement runs only where a
# condition holds.
CONDITIONAL = frozenset(
    {
        "If_Construct",
        "If_Stmt",
        "Case_Construct",
        "Where_Construct",
        "Where_Stmt",
        "Forall_Construct",
        "Forall_Stmt",
        "Select_Type_Construct",
    }
)

# What an expression of integer constants and scalars is made of.
PLAIN = frozenset(
    {
        "Name",
        "Int_Literal_Constant",
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Add_Operand",
        "Mult_Operand",
        "Parenthesis",
        SUBSCRIPTS,
        "str",
        "NoneType",
    }
)

# A call that may reach a routine of the sources that is not known.
OPAQUE = "$opaque"

# A call that names no known routine.
UNRESOLVED = "$unresolved"

# The first part of the names that generated code gives to what it declares.
GENERATED = "fort_"

# The most characters a Fortran name may have.
NAME_LENGTH = 63

# The characters of a hash that stands for a longer name or names a record.
ID_LENGTH = 16


def write_text_of(node: Base) -> str:
    """Write a node as Fortran text on one line, with single spaces."""
    return " ".join(str(node).split())


def normalize_text_of(node: Base) -> str:
    """
    Write a node as text that is the same however an expression is written.

    Neither case nor spaces tell two ways of writing one expression apart:
    ``A(i, J)`` and ``a( I,j )`` both give ``a(i,j)``.
    """
    return write_text_of(node).lower().replace(" ", "")


def make_short_id(text: str) -> str:
    """
    Make an id of a text: the first ``ID_LENGTH`` characters of its SHA-256.

    The id is stable while the text is.
    """
    return sha256(text.encode()).hexdigest()[:ID_LENGTH]


def make_module_alias(module: str, entity: str, resource: str) -> str:
    """
    Make a name under which a block can use a variable of a module that has no
    name where the block stands.

    For the variable ``u`` of the module ``flow`` it is ``fort_flow_u``. Where
    that is longer than a Fortran name may be, it is ``fort_`` and the short
    id of ``resource``.
    """
    alias = f"{GENERATED}{module}_{entity}"
    return (
        alias
        if len(alias) <= NAME_LENGTH
        else GENERATED + make_short_id(resource)
    )


def read_do_statement(loop: Base) -> Base:
    """Read the DO statement of a DO construct."""
    return require_part(loop, DO_STATEMENT)


def read_counted_loop(loop: Base) -> tuple[str | None, tuple[Base, ...]]:
    """
    Read the variable and the bounds of a counted DO construct.

    For ``do I = 1, n`` they are ``i`` and the nodes of ``1`` and ``n``.
    Returns ``(None, ())`` for any other loop.
    """
    statement = find_part(loop, DO_STATEMENT)
    counted = find_do_counter(statement) if statement is not None else None
    if not counted:
        return None, ()
    return str(counted[0]).lower(), tuple(counted[1])


def list_subscripts_of(reference: Base) -> tuple[Base, ...]:
    """
    List the subscripts of a ``Part_Ref``.

    For ``a(i, 1:n)`` they are the nodes of ``i`` and ``1:n``.
    """
    listed = reference.items[1]
    return tuple(listed.items) if kind_of(listed) == SUBSCRIPTS else (listed,)


def collect_other_names(node: Base) -> set[int]:
    """
    Collect the ids of the names in ``node`` that are no variables of the
    scope.

    They are components, such as ``x`` in ``p%x``, the names of type-bound
    procedures and the keywords of arguments.
    """
    found: set[int] = set()
    for item in walk(node):
        kind = kind_of(item)
        if kind == "Data_Ref":
            found.update(
                id(part.items[0] if kind_of(part) == "Part_Ref" else part)
                for part in item.items[1:]
            )
        elif kind == "Procedure_Designator":
            found.add(id(item.items[2]))
        elif kind in {"Actual_Arg_Spec", "Component_Spec"}:
            found.add(id(item.items[0]))
    return found


def find_do_variable(statement: Base) -> str | None:
    """Read the variable of a counted DO, or None for other loops."""
    counter = find_do_counter(statement)
    return str(counter[0]).lower() if counter else None


def _find_scalar(target: Base) -> str | None:
    """Count only assignments to plain names."""
    return str(target).lower() if kind_of(target) == "Name" else None


def find_target_base(target: Base) -> str | None:
    """Read the first name of a target, such as p in p(i)%left."""
    return next((str(name).lower() for name in walk(target, Name)), None)


def list_assigned_names(
    nodes: Iterable[Base],
    *,
    target: Callable[[Base], str | None] | None = _find_scalar,
    loops: str | None = None,
    passed: Callable[[Base], Iterable[str]] | None = None,
) -> Iterator[str | None]:
    """
    Yield one name per assignment, keeping repeats for forwarding checks.

    Choose which targets count and what each CALL may set. With loops,
    include the variable of each matching DO construct, statement or loop
    control, yielding None where the loop does not count.
    """
    for node in nodes:
        for item in walk(node):
            kind = kind_of(item)
            if kind == "Assignment_Stmt" and target is not None:
                if (name := target(get_assignment_target(item))) is not None:
                    yield name
            elif kind == loops:
                if kind == DO_CONSTRUCT:
                    yield read_counted_loop(item)[0]
                else:
                    yield find_do_variable(item)
            elif kind == "Call_Stmt" and passed is not None:
                yield from passed(item)


def collect_assigned_names(
    nodes: Iterable[Base],
    *,
    target: Callable[[Base], str | None] | None = _find_scalar,
    loops: str | None = None,
    passed: Callable[[Base], Iterable[str]] | None = None,
) -> set[str]:
    """Collect assigned names, omitting loops without a variable."""
    assigned = list_assigned_names(
        nodes, target=target, loops=loops, passed=passed
    )
    return {name for name in assigned if name is not None}


def collect_assigned_scalars(
    nodes: Iterable[Base], *, passed: bool = False
) -> set[str | None]:
    """
    Collect scalar targets and DO variables, including None for uncounted
    loops. With passed, include every name in the arguments of a CALL.
    """

    def list_passed(call: Base) -> Iterator[str]:
        for name in walk(get_argument_list(call), Name):
            yield str(name).lower()

    return set(
        list_assigned_names(
            nodes, loops=DO_CONSTRUCT, passed=list_passed if passed else None
        )
    )


def list_allocated_objects(statement: Base) -> list[Base]:
    """List ALLOCATE targets, including those taking their shape from SOURCE."""
    return [
        get_allocation_object(item) if kind_of(item) == "Allocation" else item
        for item in list_children(require_part(statement, "Allocation_List"))
    ]


def collect_allocation_shapes(node: Base) -> set[int]:
    """
    Collect the ids of what the ALLOCATE statements in ``node`` allocate.

    Also those of the arrays whose type and shape they copy (``MOLD=``): no
    value of either is read.
    """
    found: set[int] = set()
    for statement in walk(node, Allocate_Stmt):
        found.update(map(id, list_allocated_objects(statement)))
        options = find_part(statement, "Alloc_Opt_List")
        for option in options.items if options is not None else ():
            if str(option.items[0]).upper() == "MOLD":
                value = option.items[1]
                found.update(
                    {
                        id(value),
                        *(
                            [id(value.items[0])]
                            if kind_of(value) == "Part_Ref"
                            else []
                        ),
                    }
                )
    return found


def collect_pointer_objects(node: Base) -> set[int]:
    """
    Collect the ids of the pointers that the pointer assignments and NULLIFY
    statements in ``node`` associate anew, and of the names that designate
    them.

    No value is read through such a pointer, nor is what it pointed at used:
    ``p`` in ``p => xis`` and in ``nullify(p)``. The subscripts of a part of
    its designator are read: ``va`` in ``hs(va(2))%a => xis``.
    """
    objects = [
        *(
            statement.items[0]
            for statement in walk(node, Pointer_Assignment_Stmt)
        ),
        *(
            item
            for statement in walk(node, Nullify_Stmt)
            for item in statement.items[1].items
        ),
    ]
    return {
        id(node)
        for item in objects
        for part in (
            item.items
            if kind_of(item) in {"Data_Ref", "Data_Pointer_Object"}
            else (item,)
        )
        for node in (
            (item, part, part.items[0])
            if kind_of(part) == "Part_Ref"
            else (item, part)
        )
    }


def collect_inquired_arguments(
    node: Base, inquiries: Collection[str] = INQUIRIES
) -> set[int]:
    """
    Collect the ids of the first arguments of the inquiry functions in
    ``node``, of those named in ``inquiries``.

    They are asked about, not read: ``a`` in ``size(a, 1)``.
    """
    return {
        id(reference.items[1].items[0])
        for reference in walk(node, Intrinsic_Function_Reference)
        if str(reference.items[0]).lower() in inquiries
        and reference.items[1] is not None
        and reference.items[1].items
    }
