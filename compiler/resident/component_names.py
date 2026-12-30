"""
Give the components that an assignment names a name each.

``array_statements.write_nest`` knows arrays and scalars by a name.
It gets ``d%u(:, i) = d%scale * u(:, i)`` as

    fort_cmp1(:, i) = fort_cmp2 * u(:, i)

where a name stands for the object and the component together.
The loops that it writes get ``d % u`` and ``d % scale`` back.
"""

from __future__ import annotations

from collections.abc import Collection, Hashable, Mapping, Sequence
from copy import copy
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    collect_other_names,
    get_argument_list,
    get_assignment_target,
    get_association_header,
    get_designator,
    get_reference_name,
    kind_of,
    list_associations,
    list_reference_parts,
    read_base_name,
    walk_ancestors,
)
from compiler.ir.intrinsics import MODEL_INQUIRIES
from compiler.resident.editing import Numbered, Prefix
from compiler.resident.routines import Declaration, collapse_blanks, normalize

from .names import (
    ALWAYS_CALLING,
    Located,
    Names,
    Unchanged,
    Variable,
    read_path,
)


class ComponentNames(Names):
    """The names of a routine, and those given to parts of one assignment."""

    def __init__(self, names: Names, paths: Mapping[str, Sequence[str]]):
        super().__init__(names.scope, names.modules)

        # The path of the component that each name stands for, such as
        # ``("d", "u")``.
        # Empty for a name of a constant such as ``huge(1.0)``.
        self.paths = paths

    def locate(self, name: str) -> Located | None:
        path = self.paths.get(name.lower())
        if path is None:
            return super().locate(name)

        return (
            self.locate_component(path)
            if path
            else Located(None, Declaration("", "", None, initialized=False))
        )

    def read_rank(self, name: str) -> int:
        """
        Read the rank of a name, as ``Names.read_rank`` does.

        Raises ``Unchanged`` too for a component of an array of objects, for
        one that a pointer component leads to and for one of a derived type.
        A scalar pointer raises it as well: loops would read its target again
        after they have assigned elements.
        """
        path = self.paths.get(name.lower(), ())
        for end in range(1, len(path)):
            holder = self.locate_component(path[:end])
            if holder is None:
                break

            if holder.declaration.bounds is not None:
                raise Unchanged(f"{name} belongs to an array of objects")

            if end > 1 and "pointer" in holder.declaration.attributes:
                raise Unchanged(
                    f"{name} belongs to the target of a pointer and may share storage with another array"
                )

        rank = super().read_rank(name)
        found = self.find(name)
        if path and found is not None:
            if "pointer" in found.attributes:
                raise Unchanged(
                    f"{name} is a pointer and may share storage with another array"
                )
            if normalize(found.dtype).startswith(("type(", "class(")):
                raise Unchanged(f"{name} is of a derived type")
        return rank


class NamedComponents(NamedTuple):
    """An assignment with a name in place of each component."""

    assignment: Base
    names: Names

    # What each name stands for: a component such as ``d % u``, or a constant
    # such as ``HUGE(1.0)``.
    # Empty where the assignment stays as it is.
    components: dict[str, str]


def name_components(assignment: Base, names: Names) -> NamedComponents:
    """
    Write an assignment with a name in place of each component that it names.

    Two references to one component get one name, also where one of them names
    the parent component, as ``d%base%u`` does for ``d%u``.
    An inquiry such as ``huge(1.0)`` gets a name too, as a scalar that depends
    on a type alone.
    The assignment stays as it is where it neither assigns nor combines a
    component: ``u(:, d%k) = 0`` names one in a subscript only.
    """
    if not any(
        all(kind_of(above) != "Part_Ref" for above in walk_ancestors(reference))
        for reference in walk(assignment, Fortran2003.Data_Ref)
    ):
        return NamedComponents(assignment, names, {})

    taken = {str(name).lower() for name in walk(assignment, Fortran2003.Name)}
    numbers = Numbered(Prefix.COMPONENT)
    given: dict[Hashable, str] = {}
    paths: dict[str, Sequence[str]] = {}
    components: dict[str, str] = {}

    def give_name(key: Hashable, path: Sequence[str], text: str) -> Base:
        """Give what ``key`` identifies a name, or repeat the one it has."""
        if key not in given:
            name = ""
            while not name or name in taken:
                # As long as the text at least, so that no wrapped line grows
                # past its width once it gets the text back.
                name = numbers.take_name().ljust(len(text), "_")
            given[key], paths[name], components[name] = name, path, text
        return Fortran2003.Name(given[key])

    def rewrite_component(reference: Base, path: Sequence[str]) -> Base:
        """Write ``d%u(:, i)`` as ``fort_cmp1(:, i)``."""
        *holders, last = list_reference_parts(reference)
        subscripted = kind_of(last) == "Part_Ref"
        component = get_designator(last) if subscripted else last

        # Two names can mean one variable, after USE statements that rename it.
        holder, *selected = names.drop_parent_components(path)
        variable = names.find_variable(holder)
        name = give_name(
            (
                variable if isinstance(variable, Variable) else holder,
                *selected,
            ),
            path,
            " % ".join(map(str, (*holders, component))),
        )
        if not subscripted:
            return name

        rewritten = copy(last)
        name.parent = rewritten
        rewritten.items = (name, rewrite(get_argument_list(last), rewritten))
        return rewritten

    def rewrite(node: object, parent: Base) -> object:
        """Copy a part of the assignment, with names in it, below ``parent``."""
        if not isinstance(node, Base):
            return node

        kind = kind_of(node)
        path = read_path(node) if kind == "Data_Ref" else None
        if path is not None:
            rewritten = rewrite_component(node, path)
        elif (
            kind == "Intrinsic_Function_Reference"
            and get_reference_name(node) in MODEL_INQUIRIES
        ):
            text = collapse_blanks(node)
            rewritten = give_name(text, (), text)
        else:
            rewritten = copy(node)
            if hasattr(node, "items"):
                rewritten.items = tuple(
                    rewrite(item, rewritten) for item in node.items
                )

        rewritten.parent = parent
        return rewritten

    named = copy(assignment)
    named.items = tuple(rewrite(item, named) for item in assignment.items)
    return NamedComponents(named, ComponentNames(names, paths), components)


def check_components(
    statement: Base, named: NamedComponents, scalars: Collection[str]
) -> None:
    """
    Check that loops may stand for an assignment that names components.

    The loops evaluate the value, the subscripts and most bounds again after
    they have assigned elements.
    Raises ``Unchanged`` for a name or a call that may then give another value,
    and where a construct around the statement gives a variable another meaning
    than the names in ``named`` have.
    ``scalars`` are the names of the assignment that stand for values computed
    before the loops.
    """
    names = named.names
    other = collect_other_names(statement)
    variables = [
        str(name).lower()
        for name in walk(statement, Fortran2003.Name)
        if id(name) not in other
    ]
    given = {
        str(name).lower()
        for construct in walk_ancestors(statement)
        if kind_of(construct) in ASSOCIATION_HEADERS
        for name, selector in list_associations(
            get_association_header(construct)
        )
        if str(name).lower() != str(selector).lower()
    }
    blocks = tuple(names.scope.list_blocks_at(statement))
    for name in variables:
        if name in given or any(
            names.find_named_in(block, name) is not None for block in blocks
        ):
            raise Unchanged(
                f"{name} has another meaning in a construct around it"
            )

    for node in walk(named.assignment):
        if kind_of(node) in ALWAYS_CALLING or names.is_call(node):
            raise Unchanged("it may call a function: " + collapse_blanks(node))

    # The storage of each component is now part of its object's own.
    other = collect_other_names(named.assignment)
    for name in walk(named.assignment, Fortran2003.Name):
        if id(name) not in other and str(name).lower() not in scalars:
            names.read_rank(str(name))

    # Two pointers or targets may share their storage, objects included.
    assigned = read_base_name(get_assignment_target(statement))
    if any(names.read_aliasing([[assigned]])):
        for name in variables:
            if name != assigned and any(names.read_aliasing([[name]])):
                raise Unchanged(f"{name} may share storage with {assigned}")
