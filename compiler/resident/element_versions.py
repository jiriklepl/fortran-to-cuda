"""
Versions of routines for calls that hand an element of an array of derived
type.

On the GPU, an **Entry** has an array of derived type only as its **Element
fields**: the field ``dist`` of all the elements of ``points`` is one array.
A **Routine** whose **Dummy argument** is an object of the type has nothing to
stand for in an entry where the **Actual argument** is an element,
``points(i)``.
Such a call gets a version of the routine that takes the element's index and
names the element wherever the routine names the dummy:

    pure function weighted(p, f) result(r)
      type(point), intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = p%dist * f(p%xi, p%yj, p%zk)
    end function

has the version

    pure function weighted_fort_1(p, f) result(r)
      integer, value, intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = points(p)%dist * f(points(p)%xi, points(p)%yj, points(p)%zk)
    end function

and ``w(i) = weighted(points(i), u)`` becomes ``w(i) = weighted_fort_1(i, u)``.
The index goes by VALUE: the version reads the element of the call, as the
routine does, even where the routine changes the variable of the index.
The fields that the version reads are then element fields, as in a nest that
names ``points(i)%dist`` itself.
A call in the version that hands the dummy on to another routine hands the
element, which gets a version again.

Where the routine's module defines the type but cannot see the caller's
array, a pure routine that reads only public scalar fields can instead take
those fields as arguments. The caller passes ``points(i)%dist``, for example,
for a new dummy ``p_dist`` that the version reads in place of ``p%dist``.

The index version reads the element where the routine reads the dummy.
That is what the routine does where it only reads the dummy and the array is
the one the call names:

- the routine is written in a module or in a routine, where its callers see
  how it takes its arguments;
- the dummy is a scalar of the element's type, whose type declaration says
  INTENT(IN) and no other attribute;
- the routine names it in its statements only, in no other declaration and
  for no other entity of its own, never as a keyword, nor as an argument of a
  statement function;
- a function whose result goes by the function's name names itself as no
  keyword: a version names itself wherever its routine does;
- the routine has no routines written inside it, no ENTRY statement, no
  FORMAT statement, no directive and no line that no check reads (see
  ``_find_unread_line``), and it keeps no values between calls;
- neither the dummy's name nor the routine's stands right before a quote, as
  ``b`` does in ``b'0101'``, and the version parses: the dummy's name may be
  a word that a statement has as no name, as ``then`` is;
- its header, its declarations and its END statement share no line with
  another statement;
- the array is a variable of rank one of a module that the routine sees, by
  any name, and no pointer;
- neither the routine nor the routine that holds the call gives the name it
  sees the array by a meaning of its own: its header does not name it, nor
  does its specification part outside the type declarations and the USE
  statements;
- no statement of the routine may rebind the array's name or the dummy's: an
  association such as ``associate (points => f)``, a pointer assignment, a
  construct named so, or a BLOCK that names it in its specification part or
  uses a module without ONLY;
- no directive of the routine that holds the call, OpenMP's say, names the
  array, by any name it has there, or makes variables private by default;
- neither that routine nor a routine that holds it has a line that no check
  reads;
- they give ``weighted`` no meaning of their own either: no dummy argument,
  interface, declaration or statement function of the name, no other routine
  of the name written inside them, nor a USE statement that brings it where
  ``weighted`` is of their own module;
- where ``weighted`` is of another module, one of them or their module
  brings the name, and the nearest that does brings ``weighted`` with each
  USE statement that brings the name;
- ``weighted`` is no generic name, of its module or of the module of the
  call;
- around the call, each name of the call means what it means in the routine
  that holds it: the constructs there are DO, IF, SELECT CASE, WHERE, FORALL
  and CRITICAL constructs, an ASSOCIATE that associates none of them, and a
  BLOCK that names none of them in its specification part and uses modules
  with ONLY;
- a FORALL or a WHERE that holds the call, a statement or a construct,
  assigns to the array by none of its names and to no ASSOCIATE name, and
  assigns nothing where the array is a TARGET;
- nor does the assignment that holds the call, where the call may give many
  values: ``weighted`` is ELEMENTAL, or its result may be an array;
- an index that goes through ``int`` (see ``_write_calls_of_version``) finds
  the intrinsic function there.

A statement whose calls of one routine hand it different elements keeps
those calls as they are, and so does one that shares a line with another.
So does one whose text shows fewer calls of the routine than it has, or more:
beside a component of the routine's name, ``s%weighted(points(i), u)``, or
where a word of the statement is the routine's name.
The checks read the text of the routine and of the statement: where either
may split a name, a component, an operator or a character constant over
lines, as ``poi&`` and ``&nts`` do, the call stays.
A routine whose header gives it a C name, ``bind(c, name='weighted_c')``, gets
no version: the two would share the name.
For a routine of another module, ``helpers`` keeps more calls (see
``_make_element_versions_elsewhere``).

An index version takes a default INTEGER. Where the index might
exceed that kind, the call stays, even in host code that gets no entry.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.Fortran2003 import Association, Comment, Name
from fparser.two.utils import Base, FortranSyntaxError, walk

from compiler.frontend.resolver import read_imports
from compiler.frontend.syntax import (
    find_part,
    find_statement_of,
    get_result_name,
    is_declared_pure,
    kind_of,
    list_actual_arguments,
    list_children,
    parse_fortran_once,
    read_assignment_target,
    read_generic_name,
    read_literal_kind,
    read_module_name,
    read_reference_name,
    require_part,
    walk_ancestors,
)
from compiler.resident.editing import (
    Code,
    Edit,
    compile_name_pattern,
    find_closing_parenthesis,
    find_top_level_parts,
    read_code,
    read_indent,
    rename_in_lines,
)
from compiler.resident.names import (
    Entity,
    Modules,
    Names,
    Unchanged,
    list_path_parts,
    list_subscripts,
)
from compiler.resident.procedures import (
    Declaration,
    Procedure,
    TypeDeclaration,
    find_line_span,
    is_derived_array_of_rank_one,
    list_dummy_names,
    list_written_in,
    map_actual_arguments,
    normalize,
    read_called_name,
    read_declarations,
    read_heading,
    read_line_span,
    read_routine_name,
    rename_in_copy,
)

# The attributes that keep a dummy argument from standing for an element: the
# version could not read the element where the routine reads the dummy.
_NOT_READ_ONLY = re.compile(
    r"\b(pointer|allocatable|optional|target|value|volatile|asynchronous|save)\b"
)

# The C name that the header of a routine may give it: ``bind(c, name=`` of
# ``bind(c, name='weighted_c')``.
_C_NAME = re.compile(r"(?i)\bbind\s*\(\s*c\s*,\s*name\s*=")

# The keyword that an actual argument may begin with: ``p=`` of ``p=q``.
_KEYWORD = re.compile(r"\s*(\w+)\s*=(?!=)")

# The start of an actual argument that is one element of an array: ``points(``
# of ``points(i)``.
_ELEMENT = re.compile(r"\s*(\w+)\s*\(")

# Where a token may stand on two lines, as ``poi&`` and ``&nts`` make
# ``points``: a line ends with ``&`` right after a character, and the next line
# that holds code goes on with ``&`` right before one.
# A line that ends with the ``%`` before a component parts the two as well.
_SPLIT = re.compile(r"\S&[ \t]*\n(?:[ \t]*\n)*[ \t]*&\S|%[ \t]*&")

# The start of a line of a directive of OpenMP or OpenACC, or of what a
# serialized OpenMP directive leaves: ``!$fort`` of ``!$fort private(t)``.
_DIRECTIVE = re.compile(r"(?i)\s*!\$(?:omp|acc|fort)\b")

# The start of a line that only OpenMP compiles: ``!$`` of ``!$ n = 1``.
_CONDITIONAL = re.compile(r"\s*!\$(?:\s|$)")

# The start of a line of either kind, which a compiler may read as more than a
# comment.
_SENTINEL = re.compile(r"\s*!\$")

# The clause that makes the variables of a construct private by default.
_PRIVATE_DEFAULT = re.compile(r"(?i)\bdefault\s*\(\s*(?:first)?private\b")

# What the declaration of a pointer at a routine keeps it by: SAVE, or the
# ``=>`` of ``procedure(step), pointer :: taken => null()``.
_KEPT_POINTER = re.compile(r"(?i)\bsave\b|=>")

# The intrinsic function that a version's call hands an index through.
_CONVERSION = "int"

# What follows a name that a statement rebinds (see ``_find_rebound_name``).
_REBINDING = r"\s*(?:=>|:(?!:))"

# The constructs that give no name another meaning.
# The index of a FORALL or of a DO CONCURRENT has the type of the routine's
# variable of its name, and is never an array.
_PLAIN_CONSTRUCTS = frozenset(
    {
        "Block_Label_Do_Construct",
        "Block_Nonlabel_Do_Construct",
        "Action_Term_Do_Construct",
        "Outer_Shared_Do_Construct",
        "If_Construct",
        "Case_Construct",
        "Where_Construct",
        "Forall_Construct",
        "Critical_Construct",
    }
)

# The statements and constructs that assign many values wherever they stand
# (see ``_find_reason_in_assignments``).
_MANY_ASSIGNING = frozenset(
    {"Forall_Stmt", "Forall_Construct", "Where_Stmt", "Where_Construct"}
)


class _Field(NamedTuple):
    """One read of ``p%dist`` becomes a scalar dummy ``p_dist``."""

    component: str
    dummy: str
    type_spec: str


class HandedElement(NamedTuple):
    """
    An element that a call hands to a dummy argument: ``points(i)`` to ``p``.
    """

    # The dummy argument, in lower case.
    dummy: str

    # The name the routine sees, absent for a version taking fields.
    array: str | None

    # The array, by the name the call gives it, in lower case.
    given: str

    # Where the routine cannot name the array, the caller names the fields.
    fields: tuple[_Field, ...] = ()


class ElementVersionRecord(TypedDict):
    """
    A call that hands elements of arrays of derived type: the ``version`` it
    calls now, or the ``reason`` it stays.
    """

    caller: str
    callee: str
    line: int

    # The array whose element each dummy argument takes, by the name the call
    # gives it: ``{"p": "points"}``.
    handed: dict[str, str]

    reason: NotRequired[str]
    version: NotRequired[str]


def version_element_calls(
    scope: Procedure,
    lines: Sequence[str],
    find: Callable[[str], Procedure | None],
    read_names: Callable[[Procedure], Names],
    ensure: Callable[[Procedure, Sequence[HandedElement]], str],
    records: list[ElementVersionRecord],
) -> dict[int, Edit]:
    """
    Make the calls of a routine that hand elements of arrays of derived type
    call versions that take their indices or fields.

    ``lines`` are the lines of the routine's source, ``find`` finds a routine
    by the lower-case name a call calls it by, ``read_names`` reads the names
    of a routine, and ``ensure`` finds or makes the version of a routine for
    elements.
    Returns the edits of the statements, by the ``id`` of each statement.
    Each call gets a record in ``records``.

    Where ``weighted`` takes an object of the type of ``points``,
    ``w(i) = weighted(points(i), u)`` becomes ``w(i) = weighted_fort_1(i, u)``,
    and ``ensure`` makes ``weighted_fort_1`` (see the module's description).
    """
    caller = _Caller(scope, read_names(scope))
    edits: dict[int, Edit] = {}
    for statement, calls in _list_handing(caller, find, read_names, records):
        edit = _version_handing(
            statement, calls.values(), lines, caller, ensure, records
        )
        if edit is not None:
            edits[id(statement)] = edit
    return edits


@dataclass
class _Caller:
    """The routine that holds the calls, with what its names mean."""

    routine: Procedure
    names: Names

    @cached_property
    def reason_against_int(self) -> str | None:
        """
        Why ``int`` may not be the intrinsic function in the routine; None
        where it is.

        It may not be where the routine's program unit names ``int``: the
        parser reads a call of the intrinsic function as no name.
        Nor where a USE statement of the routine, or of a scope that holds it,
        may bring the name, where a line of the unit that only OpenMP compiles
        names it or is a USE statement, or where the unit has an INCLUDE line
        or a line of the preprocessor.
        """
        if self.may_shadow(_CONVERSION):
            return (
                "an index would go through int, which may not be the "
                f"intrinsic function in {self.routine.qualified}"
            )
        return None

    def may_shadow(self, name: str) -> bool:
        """Tell whether the caller might give an intrinsic another meaning."""
        hosts = self.routine.hosts
        unit = hosts[-1] if hosts else self.routine.node
        named = any(
            str(item).lower() == name
            if isinstance(item, Name)
            else _CONDITIONAL.match(str(item))
            and re.search(rf"(?i)\b(use|{name})\b", str(item)) is not None
            if isinstance(item, Comment)
            else kind_of(item) == "Include_Stmt"
            or kind_of(item).startswith("Cpp_")
            for item in walk(unit)
        )
        # Multiple modules may each extend a generic intrinsic. An unknown
        # origin cannot prove that the intrinsic will be selected.
        return named or self.names.find_named(name) is not None


def _fits_default_integer(index: Base, caller: _Caller) -> bool:
    """Recognize indices that INT can convert without narrowing."""
    kind = kind_of(index)
    if kind == "Name":
        return _is_default_integer(str(index), caller.names)
    if kind == "Int_Literal_Constant":
        return read_literal_kind(index) is None
    if kind == "Part_Ref":
        name = read_reference_name(index)
        declared = caller.names.find(name)
        return (
            declared is not None
            and declared.bounds is not None
            and normalize(declared.dtype) == "integer"
        )
    if kind == "Intrinsic_Function_Reference":
        name = read_reference_name(index)
        if caller.may_shadow(name):
            return False

        # An explicit KIND can be positional or a keyword, even when DIM
        # is absent from an inquiry.
        if name in {
            "size",
            "lbound",
            "ubound",
            "int",
            "nint",
            "floor",
            "ceiling",
        }:
            dummies = (
                ("array", "dim", "kind")
                if name in {"size", "lbound", "ubound"}
                else ("a", "kind")
            )
            arguments = map_actual_arguments(index, dummies)
            return arguments is not None and "kind" not in arguments

        return name in {"abs", "max", "min", "mod", "modulo", "sign"} and all(
            _fits_default_integer(argument, caller)
            for argument in list_actual_arguments(index)
        )
    if kind in {
        "Parenthesis",
        "Level_2_Unary_Expr",
        "Level_2_Expr",
        "Add_Operand",
        "Mult_Operand",
        "Array_Constructor",
        "Ac_Value_List",
    }:
        return all(
            _fits_default_integer(child, caller)
            for child in list_children(index)
            if isinstance(child, Base)
        )
    return False


class _Handing(NamedTuple):
    """The calls of one routine in one statement that hand it elements."""

    # The name the statement calls the routine by, as written.
    written: str

    callee: Procedure

    # Empty where the statement's calls of the routine hand it different
    # elements: they stay.
    handed: list[HandedElement]

    # How many of the statement's calls of the routine hand it these elements,
    # but for those inside another of them: ``_write_calls_of_version`` must
    # find as many in its text.
    count: int


class _HandingStatement(NamedTuple):
    """A statement whose calls hand elements."""

    statement: Base

    # The calls, by the lower-case name the statement calls each routine by.
    calls: dict[str, _Handing]


def _list_handing(
    caller: _Caller,
    find: Callable[[str], Procedure | None],
    read_names: Callable[[Procedure], Names],
    records: list[ElementVersionRecord],
) -> list[_HandingStatement]:
    """
    List the statements of a routine whose calls hand elements of arrays of
    derived type to the routines that ``find`` finds by name.

    ``read_names`` reads the names of a routine.
    Each call that stays gets a record with the reason in ``records`` (see the
    module's description).
    """
    scope = caller.routine
    execution = find_part(scope.node, "Execution_Part")
    found: dict[int, _HandingStatement] = {}
    for call in walk(execution) if execution is not None else ():
        written = read_called_name(call)
        if written is None:
            continue
        callee = find(written.lower())
        if callee is None:
            continue

        statement = find_statement_of(call)
        first, _last = read_line_span(statement)
        try:
            handed = _list_handed_elements(
                call, callee, caller, read_names(callee)
            )
        except Unchanged as error:
            records.append(_make_record(scope, callee, first, [], str(error)))
            continue
        if not handed:
            continue

        # The name of the routine must mean it where the call stands, and each
        # other name of the call what it means to the routine that holds it.
        reason = (
            _find_reason_in_caller(
                scope, written.lower(), callee, read_names(scope).modules
            )
            or _find_reason_in_interfaces(scope, written.lower(), callee)
            or _find_reason_in_names(scope, [item.given for item in handed])
            or _find_reason_in_directives(
                scope, _list_names_of_arrays(handed, read_names(scope))
            )
            or _find_reason_around(
                statement,
                sorted({str(name).lower() for name in walk(call, Name)}),
            )
            or _find_reason_in_assignments(
                call, callee, handed, read_names(scope), read_names(callee)
            )
        )
        if reason is not None:
            records.append(_make_record(scope, callee, first, handed, reason))
            continue

        calls = found.setdefault(
            id(statement), _HandingStatement(statement, {})
        ).calls
        before = calls.setdefault(
            written.lower(), _Handing(written, callee, handed, 0)
        )
        if before.handed != handed:
            records.append(
                _make_record(
                    scope,
                    callee,
                    first,
                    handed,
                    "one statement hands it different elements",
                )
            )
            calls[written.lower()] = _Handing(written, callee, [], 0)
        elif not _is_inside_call_of(call, written, statement):
            # ``_write_calls_of_version`` rewrites the outer one of two nested
            # calls: the inner one calls the version in the next round.
            calls[written.lower()] = before._replace(count=before.count + 1)
    return list(found.values())


def _find_reason_in_caller(
    scope: Procedure, name: str, callee: Procedure, modules: Modules
) -> str | None:
    """
    Find why the routine ``scope``, or a routine that holds it, may give the
    name of the routine ``callee`` a meaning of its own.

    One may where ``name`` is one of its dummy arguments, where its
    specification part names it (an interface, a PROCEDURE statement, a
    declaration), where its statements define a statement function of the
    name, or where another routine of the name is written inside it.
    A USE statement that brings the name, as ``modules`` show, hides
    ``callee`` where it is of the module of ``scope``.
    Where it is of another module, the nearest scope that brings the name
    must bring ``callee`` with each USE statement that brings the name, and
    some scope must bring it: its module may keep it PRIVATE.
    Returns None where none may.
    """
    reason = f"{scope.qualified} gives {name} a meaning of its own"
    module, _separator, routine = callee.qualified.partition("::")
    own = module == scope.qualified.split("::")[0]
    for node in (scope.node, *scope.hosts):
        imports = read_imports(node)
        brought = any(name in item.names for item in imports) or modules.holds(
            imports, name
        )
        if kind_of(node) != "Module":
            named = {
                str(item).lower()
                for statement in list_children(
                    find_part(node, "Specification_Part")
                )
                if kind_of(statement) != "Use_Stmt"
                for item in walk(statement, Name)
            } | _list_statement_functions(node)
            named |= {
                read_routine_name(written)
                for written in list_written_in(node)
                if written is not callee.node
            }
            if (
                name in named
                or name in list_dummy_names(node)
                or (own and brought)
            ):
                return reason

        if brought and not own:
            origins = {modules.find_origin([item], name) for item in imports}
            return (
                None
                if origins - {None} == {Entity(module, routine)}
                else reason
            )
    return None if own else f"{scope.qualified} does not see {callee.qualified}"


def _list_statement_functions(node: Base) -> set[str]:
    """
    List the lower-case names that the statements of a routine may define as
    statement functions: ``{"f"}`` for ``f(x) = 2 * x``.

    The parser reads such a statement as an assignment to an element.
    """
    return {
        read_reference_name(target)
        for statement in list_children(find_part(node, "Execution_Part"))
        if kind_of(statement) == "Assignment_Stmt"
        and kind_of(target := read_assignment_target(statement)) == "Part_Ref"
    }


def _find_reason_in_interfaces(
    scope: Procedure, name: str, callee: Procedure
) -> str | None:
    """
    Find why a call of the routine ``callee`` by ``name``, in the routine
    ``scope``, may be of another routine.

    It may where the module of ``scope`` gives ``name`` to an interface block,
    or the module of ``callee`` the name of ``callee``: the arguments of the
    call then choose among the routines of the block.
    Returns None where neither does.
    """
    for routine, generic in (
        (scope, name),
        (callee, read_routine_name(callee.node)),
    ):
        for module in routine.hosts[-1:]:
            if kind_of(module) == "Module" and any(
                kind_of(block) == "Interface_Block"
                and read_generic_name(block) == generic
                for block in list_children(
                    find_part(module, "Specification_Part")
                )
            ):
                return (
                    f"{generic} is a generic name of "
                    f"{read_module_name(module)}, which may mean another "
                    "routine"
                )
    return None


def _list_names_of_arrays(
    handed: Iterable[HandedElement], caller_names: Names
) -> list[str]:
    """
    List every name that the calling routine sees the arrays of ``handed`` by.

    ``["points", "pts"]`` after ``use walls, only: points, pts => points``.
    """
    names: set[str] = set()
    for item in handed:
        variable = caller_names.find_module_variable(item.given)
        if variable is not None:
            names.update(caller_names.list_names_of(variable))
    return sorted(names)


def _find_reason_in_directives(
    scope: Procedure, arrays: Sequence[str]
) -> str | None:
    """
    Find why a directive of the routine ``scope`` may give one of ``arrays`` a
    copy for each thread, or why the routine holds code that is not read.

    ``arrays`` are all the names of the arrays there.
    A directive may where it names one of them, as ``firstprivate(points)``
    does, or makes variables private by default.
    The code of the routine, or of a routine that holds it, is not read where
    it has a line that no check reads (see ``_find_unread_line``).
    Returns None where neither is found.
    """
    routines = [
        node for node in (scope.node, *scope.hosts) if kind_of(node) != "Module"
    ]
    unread = _find_unread_line(routines[-1])
    if unread is not None:
        return f"{scope.qualified} has {unread}"

    named = compile_name_pattern(arrays)
    for directive in _list_directives(scope.node):
        found = named.search(directive)
        if found is not None:
            return (
                f"a directive of {scope.qualified} names "
                f"{found.group(0).lower()}"
            )
        if _PRIVATE_DEFAULT.search(directive):
            return (
                f"a directive of {scope.qualified} makes variables private by "
                "default"
            )
    return None


def _find_unread_line(node: Base) -> str | None:
    """
    Find a line of a routine or a module that holds code no check reads, and
    say what it is.

    It is a line that only OpenMP compiles, ``!$ n = 1``, an INCLUDE line, or
    a line of the preprocessor, ``#define n 1``.
    Returns None where there is none.
    """
    for item in walk(node):
        kind = kind_of(item)
        if kind == "Comment" and _CONDITIONAL.match(str(item)):
            return "a line that only OpenMP compiles"
        if kind == "Include_Stmt" or kind.startswith("Cpp_"):
            return "an INCLUDE line or a line of the preprocessor"
    return None


def _list_directives(node: Base) -> list[str]:
    """
    List the directives of a routine, each as one text without its sentinels.

    The lines of a directive that goes on are joined as the compiler joins
    them: ``!$omp parallel do firstprivate(poi&`` and ``!$omp&nts)`` make
    `` parallel do firstprivate(points)``.
    """
    directives: list[str] = []
    continued = False
    for comment in walk(node, Comment):
        sentinel = _DIRECTIVE.match(str(comment))
        if sentinel is None:
            continue

        line = str(comment)[sentinel.end() :]
        if continued:
            directives[-1] += line.lstrip().removeprefix("&")
        else:
            directives.append(line)

        # A comment may follow the ``&`` of a directive that goes on.
        code = directives[-1].split("!")[0].rstrip()
        continued = code.endswith("&")
        if continued:
            directives[-1] = code.removesuffix("&")
    return directives


def _find_reason_around(statement: Base, names: Sequence[str]) -> str | None:
    """
    Find why the constructs around a statement may give one of ``names``
    another meaning than the routine that holds the statement gives it.

    An ASSOCIATE that associates one of them may, a BLOCK may (see
    ``_find_reason_in_block``), and so may any construct but those of
    ``_PLAIN_CONSTRUCTS``.
    ``names`` are in lower case.
    Returns None where none may.
    """
    for construct in walk_ancestors(statement):
        kind = kind_of(construct)
        if kind == "Execution_Part":
            return None

        if kind == "Associate_Construct":
            associated = _list_associate_names(construct)
            rebound = next((name for name in names if name in associated), None)
            if rebound is not None:
                return f"an ASSOCIATE around the call rebinds {rebound}"
        elif kind == "Block_Construct":
            reason = _find_reason_in_block(construct, names, "around the call")
            if reason is not None:
                return reason
        elif kind not in _PLAIN_CONSTRUCTS:
            return "a construct around the call may rebind its names"
    return None


def _list_associate_names(construct: Base) -> set[str]:
    """
    List the lower-case names that an ASSOCIATE construct associates.

    ``{"q"}`` for ``associate (q => points(i))``.
    """
    names: set[str] = set()
    opening = require_part(construct, "Associate_Stmt")
    for association in walk(opening, Association):
        name, _arrow, _selector = association.items
        names.add(str(name).lower())
    return names


def _find_reason_in_block(
    block: Base, names: Iterable[str], place: str
) -> str | None:
    """
    Find why a BLOCK may give one of ``names`` another meaning.

    It may where its specification part names one of them, or uses a module
    without ONLY, which may bring any name.
    ``place`` says where the BLOCK stands: ``of walls::weighted``, or ``around
    the call``.
    Returns None where it gives none of them another meaning.
    """
    part = find_part(block, "Specification_Part")
    named = (
        {str(item).lower() for item in walk(part, Name)}
        if part is not None
        else set()
    )
    found = next((name for name in names if name in named), None)
    if found is not None:
        return f"a BLOCK {place} names {found} in its specification part"
    if any(not item.only for item in read_imports(block)):
        return f"a BLOCK {place} uses a module without ONLY"
    return None


def _find_reason_in_assignments(
    call: Base,
    callee: Procedure,
    handed: Sequence[HandedElement],
    caller_names: Names,
    callee_names: Names,
) -> str | None:
    """
    Find why the statement of a call, or a FORALL or a WHERE around it, may
    assign to an array that the call hands an element of.

    A statement that assigns many values computes every one before it assigns
    one, and the compiler writes it so only where it sees that the values read
    what is assigned: the call of a version names the array no more.
    A FORALL and a WHERE, as statements or constructs, assign many values.
    So may an assignment outside them, but for one whose call of ``callee``
    gives one value (see ``_returns_one_value``).
    One may assign to an array of ``handed`` where it assigns to one of the
    names that ``caller_names`` have for it or to an ASSOCIATE name, and
    through a pointer where the array is a TARGET.
    Returns None where none may.
    """
    holder = assignment = None
    for node in walk_ancestors(call):
        kind = kind_of(node)
        if kind == "Execution_Part":
            break
        if kind in _MANY_ASSIGNING:
            holder = node
        elif kind == "Assignment_Stmt" and assignment is None:
            assignment = node
    place = "a FORALL or WHERE with the call"
    if holder is None:
        if assignment is None or _returns_one_value(callee, callee_names):
            return None

        holder = assignment
        place = "the statement of the call, which may give many values,"

    assigned = {
        str(next(iter(walk(read_assignment_target(statement), Name)))).lower()
        for statement in walk(holder)
        if kind_of(statement) == "Assignment_Stmt"
    }
    if not assigned:
        return None

    # An ASSOCIATE name may be the array too.
    names = [
        *_list_names_of_arrays(handed, caller_names),
        *(
            name
            for construct in walk_ancestors(holder)
            if kind_of(construct) == "Associate_Construct"
            for name in sorted(_list_associate_names(construct))
        ),
    ]
    array = next((name for name in names if name in assigned), None)
    if array is not None:
        return f"{place} assigns to {array}"

    for item in handed:
        declared = caller_names.find(item.given)
        if declared is not None and re.search(
            r"\btarget\b", declared.attributes
        ):
            return (
                f"{place} assigns, and {item.given} is a TARGET that a "
                "pointer may name"
            )
    return None


def _returns_one_value(callee: Procedure, callee_names: Names) -> bool:
    """
    Tell whether a call of a routine surely gives one value, which the routine
    has computed before the statement of the call assigns.

    It does where the routine is a function that is not ELEMENTAL and whose
    result is a scalar: no type declaration gives the result bounds, and no
    other statement of the specification part names it.
    """
    header = read_heading(callee.node)
    if kind_of(header) != "Function_Stmt" or re.search(
        r"(?i)\belemental\b", str(header)
    ):
        return False

    result = get_result_name(header)
    declared = callee_names.own.get(result)
    return (declared is None or declared.bounds is None) and not any(
        str(name).lower() == result
        for statement in list_children(
            find_part(callee.node, "Specification_Part")
        )
        if kind_of(statement) != "Type_Declaration_Stmt"
        for name in walk(statement, Name)
    )


def _is_inside_call_of(call: Base, written: str, statement: Base) -> bool:
    """
    Tell whether a call stands inside another call of the routine it calls,
    by the name ``written``, in ``statement``.

    True for the second call of ``f(points(i), f(points(i), x))``.
    """
    for node in walk_ancestors(call):
        if node is statement:
            return False

        called = read_called_name(node)
        if called is not None and called.lower() == written.lower():
            return True
    return False


def _make_record(
    caller: Procedure,
    callee: Procedure,
    line: int,
    handed: Iterable[HandedElement],
    reason: str | None = None,
) -> ElementVersionRecord:
    """
    Make the record of the calls of ``callee`` on a line of ``caller``.

    It has the ``reason`` that the calls stay, where one is given.
    """
    record: ElementVersionRecord = {
        "caller": caller.qualified,
        "callee": callee.qualified,
        "line": line,
        "handed": {item.dummy: item.given for item in handed},
    }
    if reason is not None:
        record["reason"] = reason
    return record


def _version_handing(
    statement: Base,
    calls: Iterable[_Handing],
    lines: Sequence[str],
    caller: _Caller,
    ensure: Callable[[Procedure, Sequence[HandedElement]], str],
    records: list[ElementVersionRecord],
) -> Edit | None:
    """
    Rewrite calls in one statement to pass indices or fields.

    ``caller`` is the routine that holds the statement.
    ``ensure`` finds or makes the version of a routine for its elements.
    Each call gets a record in ``records``.
    Returns the edit of the statement's lines, None where they stay as they
    are.
    """
    first, last = read_line_span(statement)
    original = list(lines[first - 1 : last])
    changed = original
    for handing in calls:
        if not handing.handed:
            continue

        record = _make_record(
            caller.routine, handing.callee, first, handing.handed
        )
        try:
            # The calls are written once before the version is made: a call
            # that cannot be written leaves no version behind.
            _write_calls_of_version(changed, handing, handing.written, caller)
            version = ensure(handing.callee, handing.handed)
        except Unchanged as error:
            records.append({**record, "reason": str(error)})
            continue

        changed = _write_calls_of_version(changed, handing, version, caller)
        records.append({**record, "version": version})
    return Edit(first, last, changed) if changed != original else None


class _ElementArray(NamedTuple):
    """An array of derived type that an actual argument is one element of."""

    # The array's name, in lower case.
    name: str

    declared: Declaration


def _list_public_fields(
    callee: Procedure, dummy: str, names: Names
) -> tuple[_Field, ...]:
    """
    List the fields a caller can hand a pure routine in place of an object.

    Check visibility against the type definition in the routine's module.
    Only direct reads of public numeric scalars qualify. A whole object,
    even one handed on to another routine, needs the original argument.
    """
    execution = find_part(callee.node, "Execution_Part")
    if (
        execution is None
        or not is_declared_pure(callee.node)
        or not callee.hosts
        or kind_of(callee.hosts[0]) != "Module"
    ):
        return ()

    definition = names.find_module_type(dummy)
    if definition is None:
        return ()

    fields: dict[str, _Field] = {}
    occupied = {str(node).lower() for node in walk(callee.node, Name)}
    for node in walk(execution, Name):
        if str(node).lower() != dummy:
            continue

        if node.parent is None:
            return ()
        match list_path_parts(node.parent):
            case [base, Name() as selected] if base is node:
                component = str(selected).lower()
            case _:
                return ()
        if component in fields:
            continue

        field = definition.components.get(component)
        if (
            field is None
            or field.bounds is not None
            or field.attributes not in {"", "public"}
            or (definition.private_components and field.attributes != "public")
            or not re.fullmatch(
                r"(integer|real)(?:\((?:kind=)?\d+\))?|doubleprecision",
                normalize(field.dtype),
            )
        ):
            return ()

        # An unrestricted USE can bring names absent from the source text.
        name = f"{dummy}_{component}"
        while len(name) <= 63:
            if name not in occupied and names.find_named(name) is None:
                break
            name += "_"
        else:
            return ()
        occupied.add(name)
        fields[component] = _Field(component, name, field.dtype)
    return tuple(fields.values())


def _list_handed_elements(
    call: Base,
    callee: Procedure,
    caller: _Caller,
    callee_names: Names,
) -> list[HandedElement]:
    """
    List the elements of arrays of derived type that a call hands to dummy
    arguments of ``callee``.

    ``caller`` describes the calling routine.
    ``callee_names`` gives names visible in the callee.
    ``[HandedElement("p", "points", "points")]`` for
    ``weighted(points(i), u)``, where ``weighted`` takes ``p`` and ``f``.
    Raises ``Unchanged`` where neither an index nor fields can be passed.
    """
    dummies = list_dummy_names(callee.node)
    actuals = map_actual_arguments(call, dummies)
    if actuals is None:
        return []

    caller_names = caller.names
    handed: list[HandedElement] = []
    for dummy, actual in actuals.items():
        array = _read_element_array(actual, caller_names)
        if array is None:
            continue

        declared = callee_names.own.get(dummy)
        if (
            declared is None
            or declared.bounds is not None
            or normalize(declared.dtype) != normalize(array.declared.dtype)
        ):
            raise Unchanged(
                f"{dummy} of {callee.qualified} is not a scalar of the type of {array.name}"
            )
        if "intent(in)" not in declared.attributes.replace(
            " ", ""
        ) or _NOT_READ_ONLY.search(declared.attributes):
            raise Unchanged(
                f"{dummy} of {callee.qualified} is not only read: its type "
                "declaration does not say INTENT(IN), or says another attribute"
            )

        variable = caller_names.find_module_variable(array.name)
        if variable is None:
            raise Unchanged(f"{array.name} is no variable of a module")

        # A version reads the element that the pointer points at when it reads
        # it, which need not be the one the call handed.
        if re.search(r"\bpointer\b", array.declared.attributes):
            raise Unchanged(
                f"{array.name} is a pointer, which may point elsewhere while "
                "the routine runs"
            )

        seen = callee_names.find_name_of(variable)
        if seen is None:
            # Handing several fields repeats the index.
            # Never repeat a call with possible side effects.
            index = list_subscripts(actual)[0]
            if (
                variable.module != callee.qualified.split("::")[0]
                and kind_of(index) in {"Name", "Int_Literal_Constant"}
                and (fields := _list_public_fields(callee, dummy, callee_names))
            ):
                handed.append(HandedElement(dummy, None, array.name, fields))
                continue

            raise Unchanged(
                f"{callee.qualified} does not see "
                f"{variable.module}::{variable.name}"
            )
        if not callee.hosts:
            raise Unchanged(
                f"{callee.qualified} is written in no module or routine, where "
                "its caller would not see that a version takes an index by value"
            )
        if not _fits_default_integer(list_subscripts(actual)[0], caller):
            raise Unchanged(
                f"the index of {array.name} may not fit the default INTEGER kind"
            )
        handed.append(HandedElement(dummy, seen, array.name))
    if any(item.fields for item in handed) and len(handed) != 1:
        raise Unchanged("a field version requires a single object argument")
    return handed


def _read_element_array(
    actual: Base, caller_names: Names
) -> _ElementArray | None:
    """
    Read the array of derived type that an actual argument is one element of.

    None for an actual argument that is no element of a rank-one array of
    derived type.
    """
    if kind_of(actual) != "Part_Ref":
        return None

    subscripts = list_subscripts(actual)
    if len(subscripts) != 1 or kind_of(subscripts[0]) == "Subscript_Triplet":
        return None

    name = read_reference_name(actual)
    declared = caller_names.find(name)
    if declared is None or not is_derived_array_of_rank_one(declared):
        return None
    return _ElementArray(name, declared)


def write_element_version(
    callee: Procedure,
    lines: Sequence[str],
    name: str,
    handed: Sequence[HandedElement],
) -> list[str]:
    """
    Write version ``name`` taking indices or fields in place of ``handed``.

    ``lines`` are the lines of the routine's source.
    Raises ``Unchanged`` where the version would not read what the routine
    reads, or would share its C name (see the module's description).
    """
    node = callee.node
    reason = _find_reason_in_routine(callee, handed)
    if reason is not None:
        raise Unchanged(reason)

    routine_first, routine_last = read_line_span(node)
    code = Code(lines[routine_first - 1 : routine_last])
    if _may_split_a_token(code):
        raise Unchanged(
            f"{callee.qualified} may split a name, a component, an operator or "
            "a character constant over lines"
        )

    # A version writes its own name for the routine's, and an element for each
    # dummy, wherever the code has the name: there it must be a name.
    original = read_routine_name(node)
    for found in compile_name_pattern(
        [original, *(item.dummy for item in handed)]
    ).finditer(code.masked):
        if code.text[found.end() : found.end() + 1] in {"'", '"'}:
            raise Unchanged(
                f"{callee.qualified} has {found.group(0).lower()} right before "
                "a quote, where it is no name"
            )

    # The header, which names the version.
    header = read_heading(node)
    header_first, header_last = read_line_span(header)
    header_text = "".join(lines[header_first - 1 : header_last])
    renamed = re.sub(
        r"(?is)(\b(?:subroutine|function)\s+)" + re.escape(original) + r"\b",
        lambda found: found.group(1) + name,
        header_text,
        count=1,
    )
    if renamed == header_text:
        raise Unchanged(f"the header of {callee.qualified} is not found")
    if _C_NAME.search(
        _read_plain_code(Code(lines[header_first - 1 : header_last]))
    ):
        raise Unchanged(
            f"the header of {callee.qualified} gives it a C name that a "
            "version would share"
        )

    # Replace object dummies with indices or fields in the header and body.
    arrays = {item.dummy: item.array for item in handed}
    dummies_pattern = compile_name_pattern(sorted(arrays))
    fields = handed[0].fields
    if fields:
        dummy = handed[0].dummy
        if len(compile_name_pattern(dummy).findall(renamed)) != 1:
            raise Unchanged(f"{callee.qualified} repeats {dummy} in its header")
        renamed = compile_name_pattern(dummy).sub(
            ", ".join(field.dummy for field in fields), renamed
        )
    output = [renamed]
    covered = header_last
    for statement in list_children(find_part(node, "Specification_Part")):
        span = (
            find_line_span(statement)
            if kind_of(statement) != "Comment"
            else None
        )
        if span is None:
            continue

        first, last = span
        output += lines[covered : first - 1]
        covered = last
        declaration = (
            TypeDeclaration.read(statement)
            if kind_of(statement) == "Type_Declaration_Stmt"
            else None
        )
        kept, indices = (
            declaration.split(arrays) if declaration is not None else ([], [])
        )
        # A declaration names a dummy otherwise where it declares none, or in
        # the other entities that it declares: ``others(p%xi)``.
        if any(
            dummies_pattern.search(text)
            for text in (
                map(str, kept)
                if indices
                else map(read_code, lines[first - 1 : last])
            )
        ):
            raise Unchanged(
                f"{callee.qualified} names the dummy in its specification part"
            )
        if not indices:
            output += lines[first - 1 : last]
            continue

        indent = read_indent(lines[first - 1])
        if kept:
            output.append(declaration.write_line(indent, kept))
        for entity in indices:
            if fields:
                output.extend(
                    f"{indent}{field.type_spec}, intent(in) :: {field.dummy}\n"
                    for field in fields
                )
            else:
                output.append(
                    f"{indent}integer, value, intent(in) :: {entity}\n"
                )

    # Each line so far was written once, for the statement it was read with,
    # and the version stands after the last line.
    whole = Code([*lines[routine_first - 1 : covered], lines[routine_last - 1]])
    if ";" in whole.masked:
        raise Unchanged(
            f"{callee.qualified} has a header, a declaration or an END "
            "statement that shares a line with another statement"
        )

    # The statements, which name the element where the routine names the dummy.
    execution = find_part(node, "Execution_Part")
    rest = list(lines[covered:routine_last])
    if execution is not None:
        start, stop = read_line_span(execution)
        body = lines[start - 1 : stop]
        statements = _read_plain_code(Code(body))

        # A dummy before ``=``, but for ``==`` and ``=>``, is a keyword or is
        # assigned.
        keyword_pattern = compile_name_pattern(sorted(arrays), r"\s*=(?![=>])")
        if keyword_pattern.search(statements):
            raise Unchanged(
                f"{callee.qualified} names the dummy as a keyword, or assigns it"
            )

        names = [*arrays, *(name for name in arrays.values() if name)]
        rebound = _find_rebound_name(statements, names)
        if rebound is not None:
            raise Unchanged(f"{callee.qualified} rebinds {rebound}")

        _check_blocks(callee, execution, names)

        if fields:
            code = Code(body)
            for field in fields:
                pattern = compile_name_pattern(
                    handed[0].dummy, rf"[ \t]*%[ \t]*{field.component}\b"
                )
                for match in pattern.finditer(code.masked):
                    code.change(match.start(), match.end(), field.dummy)
            rewritten = code.write_lines()
            if dummies_pattern.search(Code(rewritten).masked):
                raise Unchanged(
                    f"{callee.qualified} has a split field reference"
                )
        else:
            rewritten = rename_in_lines(
                body,
                {dummy: f"{array}({dummy})" for dummy, array in arrays.items()},
            )
        rest = [
            *lines[covered : start - 1],
            *rewritten,
            *lines[stop:routine_last],
        ]

    version = rename_in_copy([*output, *rest], node, name)

    # No source has the version's name: it stands where the routine names
    # itself, and before ``=`` in a list it is a keyword.
    if re.search(
        rf"(?i)[(,]\s*{re.escape(name)}\s*=(?![=>])",
        _read_plain_code(Code(version[1:])),
    ):
        raise Unchanged(f"{callee.qualified} names itself as a keyword")

    # A word that the code has as no name, ``then`` or ``do``, may be the
    # dummy's name all the same: the version writes an element there.
    try:
        parse_fortran_once("".join(version))
    except FortranSyntaxError:
        raise Unchanged(
            f"a version of {callee.qualified} would not parse"
        ) from None
    return version


def _find_reason_in_routine(
    callee: Procedure, handed: Sequence[HandedElement]
) -> str | None:
    """
    Find why the routine ``callee`` gets no version for the elements
    ``handed``, before its lines are read.

    Returns None where the tree of the routine shows no reason.
    """
    node = callee.node
    if find_part(node, "Internal_Subprogram_Part") is not None:
        return f"{callee.qualified} has routines written inside it"
    if any(kind_of(item) == "Entry_Stmt" for item in walk(node)):
        return f"{callee.qualified} has an ENTRY statement"

    # The letters of a format are no names: ``p`` of ``1p, e12.4``.
    if any(kind_of(item) == "Format_Stmt" for item in walk(node)):
        return f"{callee.qualified} has a FORMAT statement"

    # A version has variables of its own: what the routine keeps between
    # calls, the two would keep apart.
    if _keeps_values(node):
        return f"{callee.qualified} keeps values between calls"

    # A directive may give each thread a copy of the array, or name the dummy,
    # which is an index in a version.
    if any(_SENTINEL.match(str(comment)) for comment in walk(node, Comment)):
        return (
            f"{callee.qualified} has a directive, or a line that only OpenMP "
            "compiles"
        )

    unread = _find_unread_line(node)
    if unread is not None:
        return f"{callee.qualified} has {unread}"

    # The dummy argument of a statement function is a name of that statement
    # alone.
    names = {
        name for item in handed for name in (item.dummy, item.array) if name
    }
    if any(
        kind_of(argument) == "Name" and str(argument).lower() in names
        for statement in list_children(find_part(node, "Execution_Part"))
        if kind_of(statement) == "Assignment_Stmt"
        and kind_of(target := read_assignment_target(statement)) == "Part_Ref"
        for argument in list_subscripts(target)
    ):
        return (
            f"{callee.qualified} names {' or '.join(sorted(names))} as an "
            "argument of a statement function"
        )

    # A version names the array where the routine names the dummy.
    return _find_reason_in_names(
        callee, [item.array for item in handed if item.array]
    )


def _find_reason_in_names(
    routine: Procedure, arrays: Iterable[str]
) -> str | None:
    """
    Find why one of ``arrays``, names of arrays as ``Names`` reads them in a
    routine, may mean something else there (see ``_list_names_given``).

    Returns None where none may.
    """
    given = _list_names_given(routine)
    array = next((name for name in arrays if name in given), None)
    if array is not None:
        return f"{routine.qualified} gives {array} a meaning of its own"
    return None


def _list_names_given(routine: Procedure) -> set[str]:
    """
    List the lower-case names that a routine, or a routine that holds it, may
    give a meaning that ``Names`` does not read.

    ``Names`` reads what type declarations declare and what USE statements
    bring.
    The names of the header and of every other statement of the specification
    part may be given a meaning too: an undeclared dummy argument, a constant
    of a PARAMETER statement.
    """
    given: set[str] = set()
    for node in (routine.node, *routine.hosts):
        if kind_of(node) == "Module":
            break

        given |= {
            str(name).lower()
            for statement in (
                read_heading(node),
                *list_children(find_part(node, "Specification_Part")),
            )
            if kind_of(statement) not in {"Use_Stmt", "Type_Declaration_Stmt"}
            for name in walk(statement, Name)
        }
    return given


def _keeps_values(node: Base) -> bool:
    """
    Tell whether a routine keeps values of its own between calls.

    It does where a variable of its, or of a BLOCK of its, has SAVE or a
    declaration that gives it a value, and where it holds a SAVE or a DATA
    statement.
    A pointer at a routine counts as a variable.
    """
    scopes = [node]
    for item in walk(node):
        kind = kind_of(item)
        if kind in {"Save_Stmt", "Data_Stmt"} or (
            kind == "Procedure_Declaration_Stmt"
            and _KEPT_POINTER.search(str(item))
        ):
            return True
        if kind == "Block_Construct":
            scopes.append(item)

    return any(
        re.search(r"\bsave\b", declared.attributes)
        or (declared.initialized and "parameter" not in declared.attributes)
        for scope in scopes
        for declared in read_declarations(scope).values()
    )


def _find_rebound_name(statements: str, names: Iterable[str]) -> str | None:
    """
    Find one of ``names`` that a routine's statements rebind.

    A statement rebinds a name in an association such as
    ``associate (points => f)``, in a pointer assignment such as
    ``points => spare``, and as the name of a construct, ``points: do``.
    ``statements`` is their code as one text (see ``_read_plain_code``).
    Returns None where they rebind none of them.
    """
    return next(
        (
            name
            for name in names
            if compile_name_pattern(name, _REBINDING).search(statements)
        ),
        None,
    )


def _check_blocks(
    callee: Procedure, execution: Base, names: Sequence[str]
) -> None:
    """
    Check that no BLOCK in the statements of ``callee`` may rebind ``names``.

    Raises ``Unchanged`` where one may (see ``_find_reason_in_block``).
    """
    for block in walk(execution):
        if kind_of(block) != "Block_Construct":
            continue

        reason = _find_reason_in_block(block, names, f"of {callee.qualified}")
        if reason is not None:
            raise Unchanged(reason)


def _read_plain_code(code: Code) -> str:
    """
    Read the code of some lines as one text, with each character constant and
    each ``&`` blanked.

    Outside character constants, an ``&`` only says that a line goes on: as a
    blank, a statement reads the same on one line as over several, where it
    splits no token over lines (see ``_may_split_a_token``).
    """
    return code.masked.replace("&", " ")


def _may_split_a_token(code: Code) -> bool:
    """
    Tell whether some lines may split a name, a component, an operator or a
    character constant over a line end.

    The parts then stand on two lines, where a check that reads the code line
    by line, or as text, does not see them whole.
    """
    return _SPLIT.search(code.masked) is not None or any(
        # A character constant hides the ``&`` that continues it.
        text.rstrip().endswith("&") and not masked.rstrip().endswith("&")
        for text, masked in zip(
            code.text.split("\n"), code.masked.split("\n"), strict=True
        )
    )


def _write_calls_of_version(
    lines: Sequence[str],
    handing: _Handing,
    version: str,
    caller: _Caller,
) -> list[str]:
    """
    Write the lines of a statement with each of its calls of a routine
    calling ``version`` with indices or fields in place of elements.

    ``handing`` holds the calls, and ``caller`` is the routine that holds the
    statement.
    An index that is no default INTEGER variable goes as ``int(...)``, the kind
    the version takes.
    For the version ``weighted_fort_1`` of ``weighted``,

        w(i) = weighted(points(i), &
                        u) + weighted(points(n + 1 - i), u)

    becomes

        w(i) = weighted_fort_1(i, &
                        u) + weighted_fort_1(int(n + 1 - i), u)

    Raises ``Unchanged`` where the statement may split a token over lines (see
    ``_may_split_a_token``) or shares a line with another statement, whose
    calls would be written too, where a call hands another argument where an
    element goes, where an index would go through an ``int`` that may not be
    the intrinsic function, and where the text of the statement shows fewer
    calls than ``handing`` counts, or more.
    """
    code = Code(lines)
    if _may_split_a_token(code):
        raise Unchanged(
            "the statement may split a name, a component, an operator or a "
            "character constant over lines"
        )
    if ";" in code.masked:
        raise Unchanged("the statement shares a line with another statement")

    written = handing.written
    dummies = list_dummy_names(handing.callee.node)
    arrays = {item.dummy: item.given for item in handing.handed}
    plain = _read_plain_code(code)
    cursor = 0
    rewritten = 0
    for found in compile_name_pattern(written, r"\s*\(").finditer(plain):
        # After ``%``, with blanks between or none, the name is a component.
        if found.start() < cursor or plain[: found.start()].rstrip().endswith(
            "%"
        ):
            continue

        rewritten += 1
        opening = found.end() - 1
        closing = find_closing_parenthesis(plain, opening)
        if closing is None:
            raise Unchanged(
                f"a call of {written} is not closed in its statement"
            )

        code.change(found.start(), found.start() + len(written), version)
        fields = handing.handed[0].fields
        actuals: dict[str, str] = {}
        parts = find_top_level_parts(plain[opening + 1 : closing], ",")
        for position, (begin, end) in enumerate(parts):
            first, last = opening + 1 + begin, opening + 1 + end
            keyword = _KEYWORD.match(plain, first, last)
            dummy = (
                keyword.group(1).lower()
                if keyword is not None
                else dummies[position]
                if position < len(dummies)
                else None
            )
            start = keyword.end() if keyword is not None else first
            if dummy is None:
                raise Unchanged(f"a call of {written} has too many arguments")
            if dummy not in arrays:
                if fields:
                    actuals[dummy] = code.text[start:last].strip()
                continue

            element = _ELEMENT.match(plain, start, last)
            subscript_end = (
                find_closing_parenthesis(plain, element.end() - 1)
                if element is not None
                else None
            )
            if (
                element is None
                or subscript_end is None
                or element.group(1).lower() != arrays[dummy]
                or plain[subscript_end + 1 : last].strip()
            ):
                raise Unchanged(
                    f"a call of {written} hands {dummy} another argument"
                )

            if fields:
                actual = code.text[element.start(1) : subscript_end + 1]
                actuals[dummy] = ", ".join(
                    f"{actual}%{field.component}" for field in fields
                )
                continue

            # The index as written, with the ends of lines in it.
            index = code.text[element.end() : subscript_end].strip(" \t")
            if not _is_default_integer(
                plain[element.end() : subscript_end].strip(), caller.names
            ):
                if caller.reason_against_int is not None:
                    raise Unchanged(caller.reason_against_int)

                index = f"{_CONVERSION}({index})"

            # What stands between the array's name and its parenthesis stays:
            # it may end a line.
            code.change(
                element.start(1),
                subscript_end + 1,
                code.text[element.end(1) : element.end() - 1] + index,
            )
        if fields:
            # Write arguments in dummy order.
            # With keywords fparser reads p=points(i)%dist as a procedure
            # component.
            if "\n" in code.text[opening:closing] or set(actuals) != set(
                dummies
            ):
                raise Unchanged(
                    "field arguments need a complete call on one line"
                )
            code.change(
                opening + 1,
                closing,
                ", ".join(actuals[name] for name in dummies),
            )
        cursor = closing + 1

    if rewritten < handing.count:
        raise Unchanged(
            f"a call of {written} is not found in the text of its statement"
        )

    # A word of the statement may be the routine's name and call nothing, as
    # ``if`` is where a function is named so.
    if rewritten > handing.count:
        raise Unchanged(
            f"the text of the statement shows more calls of {written} than it "
            "has"
        )
    return code.write_lines()


def _is_default_integer(index: str, caller_names: Names) -> bool:
    """Tell whether an index is a variable of the default INTEGER kind."""
    if not re.fullmatch(r"\w+", index):
        return False

    declared = caller_names.find(index)
    return declared is not None and normalize(declared.dtype) == "integer"
