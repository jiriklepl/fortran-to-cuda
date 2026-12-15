"""
Write the associate names of an ASSOCIATE construct in a loop out as the
variables they stand for.

In a selected procedure,

    do j = 1, size(points)
      associate(p => points(j))
        flux(p%i) = flux(p%i) + p%weight
      end associate
    end do

means what

    do j = 1, size(points)
        flux(points(j)%i) = flux(points(j)%i) + points(j)%weight
    end do

means, and a loop nest of that form can become an entry. A construct in the
body of a loop is written so when each of its selectors is a variable whose
subscripts are scalars (a name, an element, or a path of components through
elements) and nothing in the construct changes which variable a selector
designates: no name in its subscripts is changed, by its own name or by
an associate name that stands for it, and its base is not allocated,
deallocated or pointed elsewhere. The associate name then stands for the
same variable wherever it is used. A name with subscripts in a selector is
an element only where the innermost scope that names it, in this source or
in the project's others, makes it an array (see ``_Scopes``). Any other name
may be a function, which each use of the associate name would call again,
and so may the name of an intrinsic function where a scope names it. A
construct with another selector (a section, an expression, a name that may
be a function) stays as it is, and evaluates its selector once, where it
begins. The routines that the selected ones call get the same rewrite of
every construct, in a loop or not (``write_out_association``, see
``compiler.resident.helpers``).

In the body of an inner ASSOCIATE construct, its associate names hide the
outer ones of the same name: such a name there stands for the inner
construct's variable and stays. A construct stays as it is where another
scope inside it hides one of its associate names: a SELECT TYPE or BLOCK
construct, or an index of a DO CONCURRENT, a FORALL or an implied DO in an
array constructor. It stays too where an inner scope hides a name that a
selector reads, and uses that selector's associate name.

A construct is written out by whole lines. It stays as it is where another
statement shares a line with its ASSOCIATE or END ASSOCIATE statement, or
with those of an ASSOCIATE construct inside it.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple, TypedDict

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Assignment_Stmt,
    Associate_Construct,
    Call_Stmt,
    Deallocate_Stmt,
    Forall_Triplet_Spec,
    Io_Implied_Do_Control,
    Label_Do_Stmt,
    Name,
    Nonlabel_Do_Stmt,
    Nullify_Stmt,
    Pointer_Assignment_Stmt,
    Read_Stmt,
    Section_Subscript_List,
)
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_index_of,
    find_part,
    is_inside,
    kind_of,
    list_children,
    parse_fortran,
    require_part,
    walk_ancestors,
)
from compiler.resident.editing import (
    Edit,
    apply_edits,
    change_outside_literals,
    shares_lines,
)
from compiler.resident.names import (
    MODULE_LINE,
    Import,
    Modules,
    Names,
    read_imports,
)
from compiler.resident.procedures import (
    LOOP,
    Procedure,
    Selected,
    collapse_blanks,
    collect_escaping_names,
    list_names_in,
    list_written_in,
    read_declarations,
    read_line_span,
    read_routine_name,
)

# The statements by which the body of a construct may change a name: what it
# assigns, a loop's variable, what a call may change through its arguments, and
# what an input statement reads into.
# The control of an implied DO in an input or output list changes the
# routine's variable that it counts with.
_CHANGING = (
    Assignment_Stmt,
    Nonlabel_Do_Stmt,
    Label_Do_Stmt,
    Call_Stmt,
    Read_Stmt,
    Io_Implied_Do_Control,
)

# The statements by which it may give a selector's base other storage.
_REASSOCIATING = (
    Pointer_Assignment_Stmt,
    Allocate_Stmt,
    Deallocate_Stmt,
    Nullify_Stmt,
)

# The nodes by which an expression calls a function whatever its names are: a
# reference that cannot be an element, such as ``f()``, ``f(x = 1)`` or
# ``t%f()``, and an operator that the source defines, such as ``.cross.``.
_CALLING = frozenset(
    {"Structure_Constructor", "Function_Reference", "Expr", "Level_1_Expr"}
)

# The statements besides type declarations that may give a name an array spec,
# which only a variable has.
_SHAPING = frozenset(
    {
        "Dimension_Stmt",
        "Allocatable_Stmt",
        "Target_Stmt",
        "Pointer_Stmt",
        "Common_Stmt",
    }
)

# The kinds of an array spec, such as ``(n, :)`` in ``dimension w(n, :)``.
_ARRAY_SPECS = frozenset(
    {
        "Explicit_Shape_Spec_List",
        "Assumed_Shape_Spec_List",
        "Deferred_Shape_Spec_List",
        "Assumed_Size_Spec",
    }
)

# The statements that name routines, each with the part that lists the names:
# ``procedure(shape), pointer :: hook``, ``external :: f`` and
# ``intrinsic :: count``.
_ROUTINE_LISTS = {
    "Procedure_Declaration_Stmt": "Proc_Decl_List",
    "External_Stmt": "External_Name_List",
    "Intrinsic_Stmt": "Intrinsic_Procedure_Name_List",
}

# The constructs that give associate names, each with the statement that gives
# them.
_OPENINGS = {
    "Associate_Construct": "Associate_Stmt",
    "Select_Type_Construct": "Select_Type_Stmt",
}


class AssociationRecord(TypedDict, total=False):
    """
    One ASSOCIATE construct in a loop of a selected procedure: the ``names``
    written out, or the ``reason`` it stays.
    """

    procedure: str
    line: int
    names: list[str]
    reason: str


def expand_associations(
    text: str, procedures: Iterable[str], sources: Sequence[str] = ()
) -> tuple[str, list[AssociationRecord]]:
    """
    Write out the ASSOCIATE constructs in the loops of the selected procedures
    of one source.

    ``procedures`` are ``module::name`` values or globs, as in a selection.
    ``sources`` are the texts of the project's other sources, which a
    selector's names may come from through USE statements.
    Returns the new text and one record per construct looked at, with the
    line it stood at in the text as given. One construct is written out at a
    time, and the text parsed again: a construct inside another is looked at
    with the names of the outer one written out.
    """
    selected = Selected.make(procedures)
    if "associate" not in text.lower() or not selected.may_hold(text):
        return text, []

    records: list[AssociationRecord] = []

    # The constructs that stay, each by its procedure and its line in the text
    # as given.
    kept: set[tuple[str, int]] = set()

    # Writing a construct out changes no declaration: the modules are read from
    # the text as given.
    modules = Modules(text, sources)

    # The line of the text as given that each line of the text stands for.
    given = list(range(1, len(text.splitlines()) + 1))
    while True:
        lines = text.splitlines(keepends=True)
        written = None
        for scope in selected.select_from(parse_fortran(text)):
            for construct, reason in _walk_constructs(
                scope.node, lines, scope, modules, in_loops_only=True
            ):
                line = given[read_line_span(construct)[0] - 1]
                if (scope.qualified, line) in kept:
                    continue

                if reason is not None:
                    kept.add((scope.qualified, line))
                    records.append(
                        {
                            "procedure": scope.qualified,
                            "line": line,
                            "reason": reason,
                        }
                    )
                    continue

                written = construct
                records.append(
                    {
                        "procedure": scope.qualified,
                        "line": line,
                        "names": _list_associate_names(construct),
                    }
                )
                break

            if written is not None:
                break

        if written is None:
            return text, records

        first, last = read_line_span(written)
        text = "".join(
            apply_edits(lines, [Edit(first, last, _write_out(written, lines))])
        )

        # The lines that are left of the construct are those of its body.
        body_first, body_last = _read_body_span(written)
        given = [
            *given[: first - 1],
            *given[body_first - 1 : body_last],
            *given[last:],
        ]


def _walk_constructs(
    top: Base,
    lines: Sequence[str],
    scope: Procedure,
    modules: Modules,
    in_loops_only: bool,
) -> Iterator[tuple[Base, str | None]]:
    """
    Walk the ASSOCIATE constructs in ``top``, the outer first.

    ``top`` is a part of the routine ``scope``, whose source has ``lines``.
    Each construct comes with the reason it stays, which is None where it may
    be written out. Its selectors read the names of the routine it stands in
    (see ``_find_routine``), which may come from ``modules``. With
    ``in_loops_only``, only the constructs in the body of a loop below
    ``top`` are given.
    """
    for construct in walk(top, Associate_Construct):
        if not in_loops_only or is_inside(construct, {LOOP}, top):
            routine = _find_routine(construct, scope)
            scopes = _Scopes(routine, Names(routine, modules))
            yield construct, _find_reason_to_keep(construct, scopes, lines)


def _find_routine(construct: Base, scope: Procedure) -> Procedure:
    """
    Find the routine that a construct of the routine ``scope`` stands in.

    It is ``scope`` itself, or an internal routine of ``scope`` that holds
    the construct: there the names of the internal routine hide those of
    ``scope``.
    """
    for above in walk_ancestors(construct):
        if above is scope.node:
            break

        if kind_of(above) in {"Subroutine_Subprogram", "Function_Subprogram"}:
            return Procedure(
                f"{scope.qualified}::{read_routine_name(above)}",
                above,
                (scope.node, *scope.hosts),
            )
    return scope


def write_out_association(
    top: Base, lines: Sequence[str], scope: Procedure, modules: Modules
) -> Edit | None:
    """
    Make the edit that writes out the first ASSOCIATE construct in ``top`` that
    may be written out.

    ``top`` is a part of the routine ``scope``, whose names may come from
    ``modules``. Returns None where ``top`` holds no such construct.
    """
    construct = next(
        (
            construct
            for construct, reason in _walk_constructs(
                top, lines, scope, modules, in_loops_only=False
            )
            if reason is None
        ),
        None,
    )
    return (
        None
        if construct is None
        else Edit(*read_line_span(construct), _write_out(construct, lines))
    )


def _list_associations(construct: Base) -> list[tuple[Base, Base]]:
    """
    List the ``(associate name, selector)`` pairs of an ASSOCIATE or a SELECT
    TYPE construct.

    For ``associate(p => points(j), w => a(j))`` these are ``(p, points(j))``
    and ``(w, a(j))``. ``select type (shape)`` gives the name of its selector
    anew: its pair is ``(shape, shape)``.
    """
    opening = _read_opening(construct)
    if kind_of(opening) == "Select_Type_Stmt":
        name, selector = opening.items
        return [(selector if name is None else name, selector)]
    return [
        (item.items[0], item.items[2])
        for item in list_children(opening.items[1])
    ]


def _list_associate_names(construct: Base) -> list[str]:
    """
    List the lower-case associate names of a construct: ``p`` and ``w`` for
    ``associate(p => points(j), w => a(j))``.
    """
    return [str(name).lower() for name, _ in _list_associations(construct)]


def _read_opening(construct: Base) -> Base:
    """
    Read the ASSOCIATE or SELECT TYPE statement of a construct.

    It need not be the first node: comments before it belong to the construct
    too.
    """
    return require_part(construct, _OPENINGS[kind_of(construct)])


def _find_reason_to_keep(
    construct: Base, scopes: _Scopes, lines: Sequence[str]
) -> str | None:
    """
    Find the reason a construct stays as it is.

    ``scopes`` are those of the routine the construct stands in, and
    ``lines`` those of its source. Returns None where the construct's
    associate names may be written out.
    """
    subscripted: set[str] = set()
    bases: set[str] = set()
    for name, selector in _list_associations(construct):
        if not _is_variable(selector):
            return f"the selector of {name} is no variable with scalar subscripts: {collapse_blanks(selector)}"

        if _may_call_function(selector, construct, scopes):
            return f"the selector of {name} may call a function: {collapse_blanks(selector)}"

        subscripted.update(
            str(item).lower()
            for subscripts in walk(selector, Section_Subscript_List)
            for item in walk(subscripts, Name)
        )
        bases.add(_read_base(selector))

    # What a statement changes through an associate name, it changes in the
    # variable the selector starts from.
    selected_bases = {
        str(name).lower(): _read_base(selector)
        for name, selector in _list_associations(construct)
    }
    for statement in _list_body(construct):
        changed = {
            _resolve_in_inner_constructs(name, item, construct)
            for item in walk(statement, _CHANGING)
            for name in _collect_changed_names(item)
        }
        changed = (
            changed
            | {
                selected_bases[name]
                for name in changed
                if name in selected_bases
            }
        ) & subscripted
        if changed:
            return f"the construct changes {', '.join(sorted(changed))}, which a selector's subscripts read"

        moved = {
            _read_base(item.items[0])
            if kind_of(item) == "Pointer_Assignment_Stmt"
            else name
            for item in walk(statement, _REASSOCIATING)
            for name in _collect_changed_names(item)
        } & bases
        if moved:
            return (
                f"the construct gives {', '.join(sorted(moved))} other storage"
            )

    # Written where an inner scope gives names anew, a selector would read the
    # names that the scope hides.
    # A use of an associate name that it hides is a use of the inner one.
    for inner in _list_inner_scopes(construct):
        used = {str(item).lower() for item in walk(inner.region, Name)}
        for name, selector in _list_associations(construct):
            hidden = inner.names & set(list_names_in(selector))
            if hidden and str(name).lower() in used - inner.names:
                return f"the selector of {name} reads {', '.join(sorted(hidden))}, which an inner scope hides"

        # Only the names of an inner ASSOCIATE construct stay where the outer
        # ones are written out (see ``_map_inner_names``).
        reused = inner.names & set(_list_associate_names(construct))
        if reused and kind_of(inner.node) != "Associate_Construct":
            return f"an inner scope hides {', '.join(sorted(reused))}"

    if _shares_associate_lines(construct, lines):
        return "another statement shares a line with an ASSOCIATE or END ASSOCIATE statement"

    return None


def _shares_associate_lines(construct: Base, lines: Sequence[str]) -> bool:
    """
    Tell whether another statement shares a line with the ASSOCIATE or END
    ASSOCIATE statement of a construct, or of an ASSOCIATE construct inside
    it.

    The construct is written out by whole lines: ``_write_out`` leaves out
    the lines of its own two statements, and tells the body of an inner
    construct by the lines between the inner one's (see
    ``_map_inner_names``).
    """
    return any(
        shares_lines(lines[first - 1 : last])
        for checked in (
            construct,
            *walk(_list_body(construct), Associate_Construct),
        )
        for first, last in (
            read_line_span(_read_opening(checked)),
            read_line_span(checked.content[-1]),
        )
    )


class _InnerScope(NamedTuple):
    """
    A scope inside a construct's body that gives names anew, which hide the
    names of the routine and of the construct there.
    """

    # An ASSOCIATE, SELECT TYPE or BLOCK construct, a DO CONCURRENT or a
    # FORALL, or an implied DO in an array constructor.
    node: Base

    # The names it gives, in lower case.
    names: set[str]

    # Where they hide the outer ones: the body of an ASSOCIATE or SELECT TYPE
    # construct, else all of ``node``.
    region: Sequence[Base]


def _list_inner_scopes(construct: Base) -> Iterator[_InnerScope]:
    """
    List the scopes inside a construct's body that give names anew: the
    ASSOCIATE and SELECT TYPE constructs, which give associate names, the
    BLOCK constructs, which declare names of their own, and each DO CONCURRENT,
    FORALL and implied DO of an array constructor, whose indices are variables
    of its own: ``k`` in ``[(a(k), k = 1, n)]``.
    """
    for node in walk(_list_body(construct)):
        kind = kind_of(node)
        if kind in _OPENINGS:
            yield _InnerScope(
                node, set(_list_associate_names(node)), _list_body(node)
            )
        elif kind == "Block_Construct":
            named = _read_named(node)
            yield _InnerScope(node, named.arrays | named.others, [node])
        elif kind == "Forall_Header":
            # The indices are variables of the construct, or of the FORALL
            # statement, that the header begins.
            indexed = next(
                above
                for above in walk_ancestors(node)
                if kind_of(above) == "Forall_Stmt"
                or kind_of(above).endswith("_Construct")
            )
            yield _InnerScope(
                indexed,
                {
                    _read_counted_name(index)
                    for index in walk(node, Forall_Triplet_Spec)
                },
                [indexed],
            )
        elif kind == "Ac_Implied_Do":
            control = require_part(node, "Ac_Implied_Do_Control")
            yield _InnerScope(node, {_read_counted_name(control)}, [node])


def _read_counted_name(control: Base) -> str:
    """
    Read the lower-case name that an index of a DO CONCURRENT or a FORALL, or
    the control of an implied DO, counts with: ``m`` for ``m = 1:n`` and for
    ``m = 1, n``.
    """
    return str(control.items[0]).lower()


def _is_variable(selector: Base) -> bool:
    """
    Tell whether a selector is a name, an element, or a path of components
    through elements, all subscripts scalar.

    So ``a``, ``points(j)`` and ``points(j)%x(2)`` are variables, and
    ``a(1:n)`` and ``a + 1`` are none.
    """
    kind = kind_of(selector)
    if kind == "Name":
        return True
    if kind == "Part_Ref":
        return kind_of(selector.items[0]) == "Name" and all(
            kind_of(item) not in {"Subscript_Triplet", "Array_Constructor"}
            for item in list_children(selector.items[1])
        )
    if kind == "Data_Ref":
        return all(_is_variable(part) for part in selector.items)
    return False


def _may_call_function(
    selector: Base, construct: Base, scopes: _Scopes
) -> bool:
    """
    Tell whether a construct's selector may call a function.

    It may where it holds a node of ``_CALLING``, a name with subscripts that
    is no array, or the name of an intrinsic function that a scope gives a
    routine. ``points(idx(j))%x(2)`` calls none where ``points``, ``idx``
    and the component ``x`` of the type of ``points`` are arrays (see
    ``_Scopes.is_array``).
    """
    for node in walk(selector):
        kind = kind_of(node)
        if kind in _CALLING:
            return True

        # The parser takes a reference for one to an intrinsic function by its
        # name alone.
        # A scope that names it makes it a routine of its own, or an array.
        if kind == "Intrinsic_Function_Reference":
            named = scopes.find_meaning(_read_reference_name(node), construct)
            if named is False:
                return True

        # The parts of a path of components are looked at with the path.
        if kind == "Data_Ref" or (
            kind == "Part_Ref" and kind_of(node.parent) != "Data_Ref"
        ):
            path = _read_path(node)
            if path is None or not all(
                scopes.is_array(path[: place + 1], construct)
                for place, part in enumerate(_list_parts(node))
                if kind_of(part) == "Part_Ref"
            ):
                return True
    return False


@dataclass(frozen=True)
class _Scopes:
    """
    The scopes that the names in a construct's selectors come from, from the
    construct outward: the ASSOCIATE and BLOCK constructs around it, the
    routine it stands in and the routine's hosts, and the modules that these
    use.

    The innermost scope that names a name decides what it is. In

        module grid
          real :: v(10)
        contains
          subroutine step()
            use counters, only: v

    ``v`` in ``step`` is what ``counters`` offers, not the array of ``grid``.
    """

    # The routine that the construct stands in (see ``_find_routine``).
    routine: Procedure

    # What the routine's names stand for, which tells the components of a
    # variable's type.
    names: Names

    def is_array(self, path: Sequence[str], construct: Base) -> bool:
        """
        Tell whether what a path of names selects in a selector of
        ``construct`` is an array.

        The path is ``["points"]`` for ``points(j)`` and ``["points", "x"]``
        for ``points(j)%x(2)``.
        """
        found = self._find_scope(path[0], construct)
        if found is None:
            return False

        if kind_of(found.scope) == "Associate_Construct":
            # The components of an associate name are those of what it stands
            # for.
            selected = _read_path(
                {
                    str(name).lower(): selector
                    for name, selector in _list_associations(found.scope)
                }[path[0]]
            )
            return len(path) == 1 or (
                selected is not None
                and self.is_array([*selected, *path[1:]], found.scope)
            )

        if len(path) == 1:
            return found.is_array

        # The types of what a BLOCK construct declares are not looked up.
        located = (
            self.names.locate_component(path)
            if kind_of(found.scope) != "Block_Construct"
            else None
        )
        return located is not None and located[1].bounds is not None

    def find_meaning(self, name: str, construct: Base) -> bool | None:
        """
        Tell whether ``name`` in a selector of ``construct`` is an array.

        Returns True for an array, False for anything else that a scope
        names, such as a routine or a scalar, and None where no scope names
        it.
        """
        found = self._find_scope(name, construct)
        return None if found is None else found.is_array

    def _find_scope(self, name: str, construct: Base) -> _Found | None:
        """
        Find the innermost scope that names ``name`` in a selector of
        ``construct``, and whether it makes the name an array.

        An associate name is a variable: with subscripts, an element. Returns
        None where no scope names the name.
        """
        for scope in self._list_scopes(construct):
            if kind_of(scope) != "Associate_Construct":
                found = _find_in_scope(scope, name, self.names.modules)
            elif name in _list_associate_names(scope):
                found = True
            else:
                found = None
            if found is not None:
                return _Found(scope, found)
        return None

    def _list_scopes(self, construct: Base) -> Iterator[Base]:
        """
        List the scopes around ``construct``, the innermost first, but for the
        modules that they use.
        """
        for outer in walk_ancestors(construct):
            if outer is self.routine.node:
                break

            if kind_of(outer) in {"Associate_Construct", "Block_Construct"}:
                yield outer
        yield self.routine.node
        yield from self.routine.hosts


class _Found(NamedTuple):
    """
    The innermost scope that names a name, and whether it makes the name an
    array.
    """

    scope: Base
    is_array: bool


class _Named(NamedTuple):
    """
    What a module, a routine or a BLOCK construct names itself, without what
    its USE statements bring: the names it makes arrays, and the others, such
    as routines, scalars and dummy arguments without an array spec.
    """

    arrays: set[str]
    others: set[str]


def _find_in_scope(
    scope: Base, name: str, modules: Modules, seen: tuple[str, ...] = ()
) -> bool | None:
    """
    Tell whether a module, a routine or a BLOCK construct makes ``name`` an
    array: by what it names itself, or else by what its USE statements bring.

    Returns True for an array, False for any other name, and None where the
    scope does not name it. ``seen`` are the modules asked on the way.
    """
    named = _read_named(scope)
    if name in named.arrays or name in named.others:
        return name in named.arrays
    return _find_brought(read_imports(scope), name, modules, seen)


def _find_brought(
    imports: Iterable[Import],
    name: str,
    modules: Modules,
    seen: tuple[str, ...],
) -> bool | None:
    """
    Tell whether USE statements bring ``name`` as an array, as
    ``_find_in_scope`` tells.

    One that lists the name decides even where the project's sources do not
    show what the name is there: then it is no known array.
    """
    for imported in imports:
        there = _read_name_there(imported, name)
        if there is None:
            continue

        module = imported.module
        node = _find_module(module, modules) if module not in seen else None
        if node is not None and _is_public(node, there):
            found = _find_in_scope(node, there, modules, (*seen, module))
            if found is not None:
                return found

        if name in imported.names:
            return False
    return None


def _read_name_there(imported: Import, name: str) -> str | None:
    """
    Read the name that a USE statement brings ``name`` by from its module.

    It is ``velocity`` for ``u`` after ``use fields, only: u => velocity``,
    and ``u`` after ``use fields``. Returns None where the statement does not
    bring the name: it lists others alone, or renames the name away.
    """
    if name in imported.names:
        return imported.names[name]
    return None if imported.only or name in imported.names.values() else name


def _find_module(name: str, modules: Modules) -> Base | None:
    """
    Find the module ``name`` in the project's sources: in the source that
    ``modules`` were made for where it holds the module, else in the others.
    """
    for text in (modules.own, *modules.others):
        if name in {found.lower() for found in MODULE_LINE.findall(text)}:
            return next(
                (
                    item
                    for item in parse_fortran(text).content
                    if kind_of(item) == "Module"
                    and _read_module_name(item) == name
                ),
                None,
            )
    return None


def _read_module_name(module: Base) -> str:
    """Read the lower-case name of a module: ``grid`` for ``module grid``."""
    return str(
        next(iter(walk(require_part(module, "Module_Stmt"), Name)))
    ).lower()


def _is_public(module: Base, name: str) -> bool:
    """
    Tell whether a module lets the scopes that use it see ``name``.

    A PUBLIC or PRIVATE statement without names says it for every name that
    nothing else says it for. In a module with ``private`` and
    ``public :: step``, ``step`` is seen, and so is ``dt`` after
    ``real, public :: dt``.
    """
    public = True
    for statement in list_children(find_part(module, "Specification_Part")):
        if kind_of(statement) != "Access_Stmt":
            continue

        says = str(statement).lower().startswith("public")
        listed = find_part(statement, "Access_Id_List")
        if listed is None:
            public = says
        elif name in {str(item).lower() for item in walk(listed, Name)}:
            return says

    declared = read_declarations(module).get(name)
    attribute = (
        re.search(r"\b(public|private)\b", declared.attributes)
        if declared is not None
        else None
    )
    return public if attribute is None else attribute[1] == "public"


def _read_named(scope: Base) -> _Named:
    """
    Read what a module, a routine or a BLOCK construct names itself.

    In

        subroutine step(a, f)
          real :: a(n), b
          dimension b(4)
          external :: f

    ``a`` and ``b`` are arrays, and ``step`` and ``f`` others: a routine
    and a dummy argument that may be one.
    """
    routines = {read_routine_name(item) for item in list_written_in(scope)}
    for statement in list_children(find_part(scope, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Interface_Block":
            routines |= {
                read_routine_name(body)
                for body in statement.content
                if kind_of(body) in {"Function_Body", "Subroutine_Body"}
            }
            listed = [
                item
                for item in statement.content
                if kind_of(item) in {"Interface_Stmt", "Procedure_Stmt"}
            ]
        elif kind in _ROUTINE_LISTS:
            listed = [find_part(statement, _ROUTINE_LISTS[kind])]
        else:
            continue
        routines |= {str(item).lower() for item in walk(listed, Name)}

    declared = read_declarations(scope)
    routines |= {
        name
        for name, declaration in declared.items()
        if re.search(r"\b(external|intrinsic)\b", declaration.attributes)
    }

    # A name that is both is taken for the routine, which may be called.
    arrays = (
        {
            name
            for name, declaration in declared.items()
            if declaration.bounds is not None
        }
        | _collect_shaped(scope)
    ) - routines
    return _Named(
        arrays,
        (routines | set(declared) | _collect_header_names(scope)) - arrays,
    )


def _collect_shaped(scope: Base) -> set[str]:
    """
    Collect the lower-case names that statements of a scope other than its
    type declarations give an array spec: ``w`` and ``c`` for
    ``dimension w(8)`` and ``allocatable :: c(:)``.
    """
    found: set[str] = set()
    pending: list[object] = [
        statement
        for statement in list_children(find_part(scope, "Specification_Part"))
        if kind_of(statement) in _SHAPING
    ]
    while pending:
        node = pending.pop()

        # A DIMENSION or COMMON statement holds a name and its array spec in a
        # tuple, which ``walk`` does not enter.
        items = list(list_children(node))
        found |= {
            str(item).lower()
            for item, after in zip(items, items[1:], strict=False)
            if kind_of(item) == "Name" and kind_of(after) in _ARRAY_SPECS
        }
        pending += [
            item for item in items if isinstance(item, Base | tuple | list)
        ]
    return found


def _collect_header_names(scope: Base) -> set[str]:
    """
    Collect the lower-case names that the header of a routine gives: the
    routine's, its dummy arguments' and its result's.

    A module and a BLOCK construct have none.
    """
    if kind_of(scope) not in {
        "Subroutine_Subprogram",
        "Function_Subprogram",
        "Main_Program",
    }:
        return set()
    return {read_routine_name(scope), *collect_escaping_names(scope)}


def _list_parts(designator: Base) -> tuple[Base, ...]:
    """
    List the parts of a designator: ``points(j)`` and ``x(2)`` for
    ``points(j)%x(2)``.
    """
    return (
        tuple(designator.items)
        if kind_of(designator) == "Data_Ref"
        else (designator,)
    )


def _read_path(designator: Base) -> list[str] | None:
    """
    Read the names that a designator selects by, in lower case.

    They are ``["points", "x"]`` for ``points(j)%x(2)`` and ``["b"]`` for
    ``b(:, j)``. Returns None for an expression, such as ``a + 1``.
    """
    parts = _list_parts(designator)
    if not all(kind_of(part) in {"Name", "Part_Ref"} for part in parts):
        return None
    return [_read_base(part) for part in parts]


def _read_reference_name(reference: Base) -> str:
    """
    Read the lower-case name that a reference with arguments begins with:
    ``count`` for ``count(i)``.
    """
    return str(reference.items[0]).lower()


def _read_base(designator: Base) -> str:
    """
    Read the name of the variable a designator starts from, in lower case.

    For ``points(j)%x(2)`` that is ``points``.
    """
    return (
        str(next(iter(walk(designator, Name)))).lower()
        if kind_of(designator) != "Name"
        else str(designator).lower()
    )


def _collect_changed_names(statement: Base) -> set[str]:
    """
    Collect the names that a statement may change, in lower case.

    An assignment changes the variable its left side starts from, and a loop
    that counts its variable, as does the control of an implied DO in an input
    or output list. Of every other statement, such as a call or an input
    statement, each name counts.
    """
    kind = kind_of(statement)
    if kind in {"Assignment_Stmt", "Pointer_Assignment_Stmt"}:
        return {_read_base(statement.items[0])}
    if kind in {"Nonlabel_Do_Stmt", "Label_Do_Stmt"}:
        # The variable of a loop that counts, and its bounds: no name for a loop
        # without control or a DO WHILE.
        control = statement.items[-1]
        counted = (
            control.items[1] if kind_of(control) == "Loop_Control" else None
        )
        return {str(counted[0]).lower()} if counted else set()
    if kind == "Io_Implied_Do_Control":
        return {_read_counted_name(statement)}
    return {str(item).lower() for item in walk(statement, Name)}


def _resolve_in_inner_constructs(name: str, node: Base, construct: Base) -> str:
    """
    Resolve a name at ``node`` through the ASSOCIATE and SELECT TYPE
    constructs inside ``construct`` that hold ``node``, innermost first.

    Where one of them has ``name`` as an associate name, the name stands for
    the variable that construct's selector starts from. In

        associate(p => a(m))
          associate(c => m)
            c = c + 1

    ``c`` at the assignment resolves to ``m``. A name that no inner construct
    has resolves to itself.
    """
    resolved = name
    for above in walk_ancestors(node):
        if above is construct:
            break

        if kind_of(above) in _OPENINGS:
            resolved = next(
                (
                    _read_base(selector)
                    for associate_name, selector in _list_associations(above)
                    if str(associate_name).lower() == resolved
                ),
                resolved,
            )
    return resolved


def _write_out(construct: Base, lines: Sequence[str]) -> list[str]:
    """
    Write the lines of a construct's body with each associate name replaced by
    its selector.

    The lines of the ASSOCIATE and the END ASSOCIATE statement are left out.
    The selectors of an inner construct are written out too:

        associate(p => points(j))
          associate(p => p%x(m))
            p = 0
          end associate
        end associate

    becomes

          associate(p => points(j)%x(m))
            p = 0
          end associate

    An OpenMP directive is code (see ``editing.split_comment``): a name it
    holds is written out too, as no associate name is left for it to name.
    """
    body_first, body_last = _read_body_span(construct)

    # A selector is a variable and holds no strings.
    # Its components are written without blanks around ``%``.
    replacements = {
        str(name).lower(): re.sub(r"\s*%\s*", "%", collapse_blanks(selector))
        for name, selector in _list_associations(construct)
    }

    inner_names = _map_inner_names(construct)

    # A name of its own: not a component (after ``%``, with blanks or without),
    # nor the associate name in an inner ASSOCIATE statement (``p =>``).
    pattern = re.compile(
        r"(%\s*)?(?<![%\w])("
        + "|".join(map(re.escape, replacements))
        + r")(?!\w)(?!\s*=>)",
        re.IGNORECASE,
    )

    def replace_name(match: re.Match[str], hiding: Collection[str]) -> str:
        name = match.group(2).lower()

        # The keyword of an argument (``f(x, p = 1)``) is no use of the name.
        before, after = (
            match.string[: match.start()].rstrip(),
            match.string[match.end() :].lstrip(),
        )
        keyword = (
            before.endswith(("(", ","))
            and after.startswith("=")
            and not after.startswith("==")
        )
        return (
            match.group(0)
            if match.group(1) or keyword or name in hiding
            else replacements[name]
        )

    def write_line(number: int) -> str:
        replace = partial(replace_name, hiding=inner_names.get(number, set()))
        return change_outside_literals(
            lines[number - 1], lambda code: pattern.sub(replace, code)
        )

    return [write_line(number) for number in range(body_first, body_last + 1)]


def _read_body_span(construct: Base) -> tuple[int, int]:
    """
    Read the first and last line of a construct's body: the lines between its
    ASSOCIATE and its END ASSOCIATE statement.
    """
    return (
        read_line_span(_read_opening(construct))[1] + 1,
        read_line_span(construct.content[-1])[0] - 1,
    )


def _list_body(construct: Base) -> list[Base]:
    """
    List the statements, constructs and comments of a construct's body: those
    between its ASSOCIATE or SELECT TYPE statement and its END statement.
    """
    return construct.content[
        find_index_of(construct.content, _read_opening(construct)) + 1 : -1
    ]


def _map_inner_names(construct: Base) -> dict[int, set[str]]:
    """
    Map each line in the body of a construct inside ``construct`` to the
    associate names of the inner constructs whose bodies hold it.

    In

        associate(p => points(j))
          associate(p => p%x(m), w => a(j))
            p = w
          end associate
        end associate

    the line of ``p = w`` maps to ``{"p", "w"}``, and the line of the inner
    ASSOCIATE statement to nothing: its selectors read the outer ``p``.
    """
    names: dict[int, set[str]] = {}
    for inner in walk(_list_body(construct), Associate_Construct):
        first, last = _read_body_span(inner)
        hiding = _list_associate_names(inner)
        for line in range(first, last + 1):
            names.setdefault(line, set()).update(hiding)
    return names
