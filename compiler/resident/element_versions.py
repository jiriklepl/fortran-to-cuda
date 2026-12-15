"""
Versions of routines for calls that hand an element of an array of derived
type.

An **Entry** binds an array of derived type only as its **Element fields**:
the field ``dist`` of all the elements of ``points`` is one array.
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
      integer, intent(in) :: p
      real(8), intent(in) :: f(:,:,:)
      real(8) :: r
      r = points(p)%dist * f(points(p)%xi, points(p)%yj, points(p)%zk)
    end function weighted_fort_1

and ``w(i) = weighted(points(i), u)`` becomes ``w(i) = weighted_fort_1(i, u)``.
The fields that the version reads are then element fields, as in a nest that
names ``points(i)%dist`` itself.
A call in the version that hands the dummy on to another routine hands the
element, which gets a version again.

The version reads the element where the routine reads the dummy.
That is what the routine does where it only reads the dummy and the array is
the one the call names:

- the dummy is a scalar of the element's type, INTENT(IN), with no other
  attribute;
- the routine names it in its statements only, never as a keyword, and has no
  routines written inside it;
- the array is a variable of a module that the routine sees, by any name.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    find_statement_of,
    kind_of,
    list_actual_arguments,
    list_children,
    read_designator,
    read_keyword_argument,
    read_reference_name,
)
from compiler.resident.editing import (
    Code,
    Edit,
    compile_name_pattern,
    find_closing_parenthesis,
    find_top_level_parts,
    read_code,
    read_comment,
    read_indent,
    rename_in_lines,
)
from compiler.resident.names import Names, Unchanged, list_subscripts
from compiler.resident.procedures import (
    Declaration,
    Procedure,
    TypeDeclaration,
    find_line_span,
    list_dummy_names,
    normalize,
    read_heading,
    read_line_span,
    read_routine_name,
)

# The attributes that keep a dummy argument from standing for an element: the
# version could not read the element where the routine reads the dummy.
_NOT_READ_ONLY = re.compile(
    r"\b(pointer|allocatable|optional|target|value|volatile|asynchronous|save)\b"
)

# The keyword that an actual argument may begin with: ``p=`` of ``p=q``.
_KEYWORD = re.compile(r"\s*(\w+)\s*=(?!=)")

# The start of an actual argument that is one element of an array: ``points(``
# of ``points(i)``.
_ELEMENT = re.compile(r"\s*(\w+)\s*\(")


class HandedElement(NamedTuple):
    """
    An element that a call hands to a dummy argument: ``points(i)`` to ``p``.
    """

    # The dummy argument, in lower case.
    dummy: str

    # The array, by the name the routine sees it by, in lower case: the
    # version names it so.
    array: str

    # The array, by the name the call gives it, in lower case.
    written: str


class ElementVersionRecord(TypedDict):
    """
    A call that hands elements of arrays of derived type: the ``version`` it
    calls now, or the ``reason`` it stays.
    """

    caller: str
    callee: str
    line: int

    # The array whose element each dummy argument takes: ``{"p": "points"}``.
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
    call the versions that take their indices.

    ``lines`` are the lines of the routine's source, ``find`` finds a routine
    by the lower-case name a call calls it by, ``read_names`` reads the names
    of a routine, and ``ensure`` finds or makes the version of a routine for
    elements.
    Returns the edits of the statements, by the ``id`` of each statement.
    Each call gets a record in ``records``.
    """
    edits: dict[int, Edit] = {}
    for statement, calls in _list_handing(
        scope, find, read_names, records
    ).values():
        edit = _version_handing(
            statement,
            calls.values(),
            lines,
            scope,
            read_names(scope),
            ensure,
            records,
        )
        if edit is not None:
            edits[id(statement)] = edit
    return edits


# The nodes that call a routine: a CALL statement, and the references that may
# be function references.
_CALLING = frozenset(
    {"Call_Stmt", "Part_Ref", "Function_Reference", "Structure_Constructor"}
)


class _Handing(NamedTuple):
    """The calls of one routine in one statement that hand it elements."""

    # The name the statement calls the routine by, as written.
    written: str

    callee: Procedure
    handed: list[HandedElement]


class _HandingStatement(NamedTuple):
    """A statement whose calls hand elements."""

    statement: Base

    # The calls, by the lower-case name the statement calls each routine by.
    calls: dict[str, _Handing]


def _list_handing(
    scope: Procedure,
    find: Callable[[str], Procedure | None],
    read_names: Callable[[Procedure], Names],
    records: list[ElementVersionRecord],
) -> dict[int, _HandingStatement]:
    """
    List the statements of a routine whose calls hand elements of arrays of
    derived type to the routines that ``find`` finds by name, by their ``id``.

    ``read_names`` reads the names of a routine.
    A call that hands an element to a dummy that no version can take, and a
    statement whose calls of one routine hand different elements, get a record
    with the reason in ``records`` (see the module's description).
    """
    execution = find_part(scope.node, "Execution_Part")
    found: dict[int, _HandingStatement] = {}
    for call in walk(execution) if execution is not None else ():
        if kind_of(call) not in _CALLING or kind_of(
            read_designator(call)
        ) not in {"Name", "Type_Name"}:
            continue

        written = str(read_designator(call))
        callee = find(written.lower())
        if callee is None:
            continue

        statement = find_statement_of(call)
        first, _last = read_line_span(statement)
        record: ElementVersionRecord = {
            "caller": scope.qualified,
            "callee": callee.qualified,
            "line": first,
            "handed": {},
        }
        try:
            handed = _list_handed_elements(
                call, callee, read_names(scope), read_names(callee)
            )
        except Unchanged as error:
            records.append({**record, "reason": str(error)})
            continue
        if not handed:
            continue

        calls = found.setdefault(
            id(statement), _HandingStatement(statement, {})
        ).calls
        before = calls.setdefault(
            written.lower(), _Handing(written, callee, handed)
        )
        if before.handed != handed:
            records.append(
                {
                    **record,
                    "handed": {item.dummy: item.written for item in handed},
                    "reason": "one statement hands it different elements",
                }
            )
            calls[written.lower()] = _Handing(written, callee, [])
    return found


def _version_handing(
    statement: Base,
    calls: Iterable[_Handing],
    lines: Sequence[str],
    caller: Procedure,
    names: Names,
    ensure: Callable[[Procedure, Sequence[HandedElement]], str],
    records: list[ElementVersionRecord],
) -> Edit | None:
    """
    Write the lines of a statement with its calls that hand elements calling
    the versions that take their indices.

    ``caller`` is the routine that holds the statement, and ``names`` its names.
    ``ensure`` finds or makes the version of a routine for its elements.
    Each call gets a record in ``records``.
    Returns None where the lines stay as they are.
    """
    first, last = read_line_span(statement)
    changed = list(lines[first - 1 : last])
    for written, callee, handed in calls:
        record: ElementVersionRecord = {
            "caller": caller.qualified,
            "callee": callee.qualified,
            "line": first,
            "handed": {item.dummy: item.written for item in handed},
        }
        if not handed:
            continue

        dummies = list_dummy_names(callee.node)
        try:
            # The calls are written once before the version is made: a call
            # that cannot be written leaves no version behind.
            _write_calls_of_version(
                changed, written, dummies, written, handed, names
            )
            version = ensure(callee, handed)
        except Unchanged as error:
            records.append({**record, "reason": str(error)})
            continue

        changed = _write_calls_of_version(
            changed, written, dummies, version, handed, names
        )
        records.append({**record, "version": version})
    return (
        Edit(first, last, changed)
        if changed != lines[first - 1 : last]
        else None
    )


class _ElementArray(NamedTuple):
    """An array of derived type that an actual argument is one element of."""

    # The array's name, in lower case.
    name: str

    declared: Declaration


def _list_handed_elements(
    call: Base, callee: Procedure, caller: Names, called: Names
) -> list[HandedElement]:
    """
    List the elements of arrays of derived type that a call hands to dummy
    arguments of ``callee``.

    ``caller`` and ``called`` are the names of the calling routine and of
    ``callee``.
    Raises ``Unchanged`` where an element goes to a dummy that a version cannot
    take its index for (see the module's description).
    """
    dummies = list_dummy_names(callee.node)
    actuals = _map_actuals(call, dummies)
    if actuals is None:
        return []

    handed: list[HandedElement] = []
    for dummy, actual in actuals.items():
        array = _read_element_array(actual, caller)
        if array is None:
            continue

        declared = called.own.get(dummy)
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
                f"{dummy} of {callee.qualified} is not only read: it is not "
                "INTENT(IN), or has another attribute"
            )

        variable = caller.find_module_variable(array.name)
        if variable is None:
            raise Unchanged(f"{array.name} is no variable of a module")

        seen = called.find_name_of(variable)
        if seen is None:
            raise Unchanged(
                f"{callee.qualified} does not see "
                f"{variable.module}::{variable.name}"
            )
        handed.append(HandedElement(dummy, seen, array.name))
    return handed


def _map_actuals(call: Base, dummies: Sequence[str]) -> dict[str, Base] | None:
    """
    Map each dummy argument to the actual argument a call gives it, if any.

    ``{"a": x, "c": z}`` for ``call s(x, c=z)`` and the dummies ``a``, ``b``
    and ``c``.
    None for an association that is not plain: an argument without a keyword
    after one with a keyword, more arguments than dummies, or a keyword that is
    no dummy.
    """
    actuals: dict[str, Base] = {}
    keywords = False
    for position, argument in enumerate(list_actual_arguments(call)):
        keyword = read_keyword_argument(argument)
        if keyword is not None:
            keywords = True
            actuals[keyword.name] = keyword.value
        elif keywords or position >= len(dummies):
            return None
        else:
            actuals[dummies[position]] = argument
    return actuals if set(actuals) <= set(dummies) else None


def _read_element_array(actual: Base, caller: Names) -> _ElementArray | None:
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
    declared = caller.find(name)
    if (
        declared is None
        or not normalize(declared.dtype).startswith("type(")
        or declared.bounds is None
        or "," in declared.bounds
    ):
        return None
    return _ElementArray(name, declared)


def write_element_version(
    callee: Procedure,
    lines: Sequence[str],
    name: str,
    handed: Sequence[HandedElement],
) -> list[str]:
    """
    Write the text of a routine as its version ``name``, which takes the index
    of each element in ``handed`` in place of the element.

    ``lines`` are the lines of the routine's source.
    Raises ``Unchanged`` where the version would not read what the routine reads
    (see the module's description).
    """
    node = callee.node
    if find_part(node, "Internal_Subprogram_Part") is not None:
        raise Unchanged(f"{callee.qualified} has routines written inside it")

    arrays = {item.dummy: item.array for item in handed}
    dummies = compile_name_pattern(sorted(arrays))
    _routine_first, routine_last = read_line_span(node)
    header = read_heading(node)
    header_first, header_last = read_line_span(header)
    original = read_routine_name(node)
    header_text = "".join(lines[header_first - 1 : header_last])
    renamed = re.sub(
        r"(?is)(\b(?:subroutine|function)\s+)" + re.escape(original) + r"\b",
        lambda found: found.group(1) + name,
        header_text,
        count=1,
    )
    if renamed == header_text:
        raise Unchanged(f"the header of {callee.qualified} is not found")
    output = [renamed]

    # The declarations, with each dummy that takes an index declared as one.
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
        if not indices:
            if any(
                dummies.search(read_code(line))
                for line in lines[first - 1 : last]
            ):
                raise Unchanged(
                    f"{callee.qualified} names the dummy in its declarations"
                )
            output += lines[first - 1 : last]
            continue

        indent = read_indent(lines[first - 1])
        if kept:
            output.append(declaration.write_line(indent, kept))
        output += [
            f"{indent}integer, intent(in) :: {entity}\n" for entity in indices
        ]

    # The statements, which name the element where the routine names the dummy.
    execution = find_part(node, "Execution_Part")
    rest = list(lines[covered:routine_last])
    if execution is not None:
        start, stop = read_line_span(execution)
        body = lines[start - 1 : stop]
        keyword = compile_name_pattern(sorted(arrays), r"\s*=(?!=)")
        if any(keyword.search(read_code(line)) for line in body):
            raise Unchanged(
                f"{callee.qualified} names the dummy as a keyword, or assigns it"
            )

        rest = [
            *lines[covered : start - 1],
            *rename_in_lines(
                body,
                {dummy: f"{array}({dummy})" for dummy, array in arrays.items()},
            ),
            *lines[stop:routine_last],
        ]

    rest[-1] = re.sub(
        r"(?i)(\bend\s*(?:subroutine|function)\s+)"
        + re.escape(original)
        + r"\b",
        lambda found: found.group(1) + name,
        rest[-1],
    )
    output += rest

    if kind_of(header) == "Function_Stmt" and not re.search(
        r"(?i)\bresult\s*\(", renamed
    ):
        # The result goes by the function's name: in the version, by its own.
        own = compile_name_pattern(original)
        output[1:] = [
            own.sub(name, read_code(line)) + read_comment(line) + "\n"
            for line in output[1:]
        ]
    return output


def _write_calls_of_version(
    lines: Sequence[str],
    callee: str,
    dummies: Sequence[str],
    version: str,
    handed: Sequence[HandedElement],
    caller: Names,
) -> list[str]:
    """
    Write the lines of a statement with each of its calls of ``callee``
    calling ``version``, and handing the index of each element of ``handed``
    in place of the element.

    ``dummies`` are those of ``callee``, in order, and ``caller`` the names of
    the routine that holds the statement.
    An index that is no default INTEGER variable goes as ``int(...)``, the kind
    the version takes.
    Raises ``Unchanged`` where a call hands another argument where an element
    goes.
    """
    arrays = {item.dummy: item.written for item in handed}
    code = Code(lines)

    # Outside character constants, an ``&`` only says that a line goes on: as
    # a blank, a call reads the same on one line as over several.
    plain = code.masked.replace("&", " ")
    cursor = 0
    for found in compile_name_pattern(callee, r"\s*\(").finditer(plain):
        if found.start() < cursor:
            continue

        opening = found.end() - 1
        closing = find_closing_parenthesis(plain, opening)
        if closing is None:
            raise Unchanged(
                f"a call of {callee} is not closed in its statement"
            )

        code.change(found.start(), found.start() + len(callee), version)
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
            if dummy not in arrays:
                continue

            element = _ELEMENT.match(
                plain, keyword.end() if keyword is not None else first, last
            )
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
                    f"a call of {callee} hands {dummy} another argument"
                )

            # The index as written, with the ends of lines in it.
            index = code.text[element.end() : subscript_end].strip(" \t")
            if not _is_default_integer(
                plain[element.end() : subscript_end].strip(), caller
            ):
                index = f"int({index})"

            # What stands between the array's name and its parenthesis stays:
            # it may end a line.
            code.change(
                element.start(1),
                subscript_end + 1,
                code.text[element.end(1) : element.end() - 1] + index,
            )
        cursor = closing + 1
    return code.write_lines()


def _is_default_integer(index: str, caller: Names) -> bool:
    """Tell whether an index is a variable of the default INTEGER kind."""
    if not re.fullmatch(r"\w+", index):
        return False
    declared = caller.find(index)
    return declared is not None and normalize(declared.dtype) == "integer"
