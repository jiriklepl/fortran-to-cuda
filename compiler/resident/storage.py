"""
What the resident build changes in the declarations of an application's sources.

``keep_automatic_arrays`` gives the automatic arrays that loops use a life from
call to call; ``lend_storage`` lets the domain lend the storage of temporary
arrays; ``make_arrays_addressable`` gives the arrays a domain can bind the
TARGET attribute.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from hashlib import sha256
from textwrap import dedent
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    get_routine_name,
    kind_of,
    list_children,
    parse_fortran,
    read_header_prefix,
    read_item_span,
    walk_ancestors,
)
from compiler.resident.editing import Edit, apply_edits, read_indent
from compiler.resident.named_constants import NO_CONSTANTS, IntegerConstants
from compiler.resident.procedures import (
    LOOP,
    Place,
    Rewrite,
    TypeDeclaration,
    collect_escaping_names,
    find_entity_bounds,
    find_entity_initializer,
    find_line_span,
    list_dummy_names,
    list_procedures,
    list_type_declarations,
    read_declarations,
    read_entity_name,
    read_heading,
    read_line_span,
)
from compiler.scopes.segments import read_private_names


class KeptArray(Place):
    """
    An automatic array of a selected procedure that now lives from call to call,
    at the line of its declaration.
    """

    array: str


def write_allocation_lines(name: str, stale: str, shape: str) -> list[str]:
    """
    Write the statements that allocate a kept array with ``shape`` unless it is
    allocated and not ``stale``.

    An array that is stale is released by the domain and deallocated first.
    For ``az``, the condition ``ubound(az, 1) /= n`` and the shape ``1:n``,
    the lines are:

        if (allocated(az)) then
          if (ubound(az, 1) /= n) then
            !$fort release(az)
            deallocate(az)
          end if
        end if
        if (.not. allocated(az)) allocate(az(1:n))
    """
    return [
        f"if (allocated({name})) then",
        f"  if ({stale}) then",
        f"    !$fort release({name})",
        f"    deallocate({name})",
        "  end if",
        "end if",
        f"if (.not. allocated({name})) allocate({name}({shape}))",
    ]


# The last dimension of an array of assumed size: ``*`` or ``lower:*``.
_ASSUMED_SIZE = re.compile(r"\s*(?:[^:]*:)?\s*\*\s*")

# The attributes of a declaration whose arrays are no automatic arrays of their
# own procedure.
_NOT_AUTOMATIC = re.compile(
    r"(?i)(allocatable|pointer|save|parameter|target|intent|optional|value|dimension)\b"
)


def keep_automatic_arrays(
    text: str,
    procedures: Iterable[str],
    constants: IntegerConstants = NO_CONSTANTS,
) -> tuple[str, list[KeptArray]]:
    """
    Keep the automatic arrays that the loops of the selected routines use from
    one call to the next.

    An automatic array, an array that a routine declares for itself with
    bounds known only when the routine is called, lives on the stack for one
    call. An entry binds an array by where it stands, and what it keeps of it
    on the device outlives the call: the next call, or another routine, has
    something else at that place. Such an array becomes an allocatable array
    that the routine saves and allocates with the bounds of the call, anew
    where they differ from those of the call before. The declaration

        real :: az(0:n+1)

    becomes

        REAL, allocatable, save :: az(:)

    and these statements come to stand before the first of the routine:

        if (allocated(az)) then
          if (any(lbound(az) /= [0]) .or. any(ubound(az) /= [n + 1])) then
            !$fort release(az)
            deallocate(az)
          end if
        end if
        if (.not. allocated(az)) allocate(az(0:n + 1))

    An automatic array has no values when a call begins, so keeping some
    changes nothing a program may rely on. Changed are the REAL arrays that a
    loop of the routine names, or a loop of one of its internal routines
    that does not declare the name itself, and that no OpenMP directive made
    private.
    ``constants`` are the integer named constants of the sources (see
    ``named_constants.collect_integer_constants``): an array whose bounds name
    nothing but constants that its routine sees is no automatic array. A
    RECURSIVE, PURE or ELEMENTAL routine keeps its arrays as they are, since
    each of its calls needs its own. Returns the new text and a record per
    array.
    """
    rewrite = Rewrite.begin(text, procedures)
    if rewrite is None:
        return text, []

    lines, changes = rewrite.lines, rewrite.edits
    records: list[KeptArray] = []
    for scope, execution in rewrite.list_procedures():
        heading = read_heading(scope.node)
        if kind_of(heading) == "Program_Stmt" or any(
            str(item).lower() in {"recursive", "pure", "elemental"}
            for item in list_children(read_header_prefix(heading))
        ):
            continue

        # The dummy arguments and the result of a function are the caller's:
        # they stay as they are.
        dummies = collect_escaping_names(scope.node)

        # The named constants that the routine sees.
        known = constants.find_values(scope)

        # The names that an OpenMP directive of the procedure makes private.
        first, last = read_line_span(scope.node)
        private = set().union(
            *(read_private_names(line) for line in lines[first - 1 : last])
        )

        # The names that the loops of the procedure hold.
        in_loops = {
            str(name).lower()
            for loop in walk(execution)
            if kind_of(loop) == LOOP
            for name in walk(loop)
            if kind_of(name) == "Name"
        }

        # A loop of an internal procedure names the arrays of its host that it
        # does not declare itself.
        internal = find_part(scope.node, "Internal_Subprogram_Part")
        for inner in list_children(internal) if internal is not None else ():
            if kind_of(inner) not in {
                "Subroutine_Subprogram",
                "Function_Subprogram",
            }:
                continue

            own = {*read_declarations(inner), *list_dummy_names(inner)}
            in_loops |= {
                str(name).lower()
                for loop in walk(find_part(inner, "Execution_Part") or ())
                if kind_of(loop) == LOOP
                for name in walk(loop)
                if kind_of(name) == "Name"
            } - own

        # The statements that allocate the kept arrays when a call begins.
        opening: list[str] = []
        for declaration in list_type_declarations(scope.node):
            if (
                find_line_span(declaration.statement) is None
                or not re.match(r"(?i)real\b", declaration.dtype)
                or any(
                    _NOT_AUTOMATIC.match(item)
                    for item in declaration.attributes
                )
            ):
                continue

            # What the statement declares that stays as it is.
            kept: list[str] = []

            # The arrays that are kept from call to call, each with the bounds
            # of its dimensions as ``lower:upper``.
            moved: list[tuple[str, list[str]]] = []
            for entity in declaration.entities:
                name = read_entity_name(entity)
                own = find_entity_bounds(entity)
                bounds = (
                    [str(item) for item in own.items] if own is not None else []
                )

                # Bounds that name nothing but constants are known before the
                # procedure is called.
                fixed = all(
                    name_ in known
                    for item in bounds
                    for name_ in re.findall(r"(?i)(?<![\w.])[a-z]\w*", item)
                )
                if (
                    not bounds
                    or fixed
                    or find_entity_initializer(entity) is not None
                    or name in dummies
                    or name in private
                    or name not in in_loops
                    or any(_ASSUMED_SIZE.fullmatch(item) for item in bounds)
                ):
                    kept.append(str(entity))
                else:
                    moved.append(
                        (
                            str(entity.items[0]),
                            [
                                ":".join(
                                    part.strip()
                                    for part in (
                                        item if ":" in item else "1:" + item
                                    ).split(":", 1)
                                )
                                for item in bounds
                            ],
                        )
                    )

            if not moved:
                continue

            start, end = read_line_span(declaration.statement)
            indent = read_indent(lines[start - 1])
            declared = [declaration.write_line(indent, kept)] if kept else []
            for name, bounds in moved:
                declared.append(
                    declaration.write_line(
                        indent,
                        [f"{name}({', '.join(':' * len(bounds))})"],
                        [*declaration.attributes, "allocatable", "save"],
                    )
                )
                lower = ", ".join(item.split(":", 1)[0] for item in bounds)
                upper = ", ".join(item.split(":", 1)[1] for item in bounds)
                stale = f"any(lbound({name}) /= [{lower}]) .or. any(ubound({name}) /= [{upper}])"
                opening += [
                    f"{indent}{line}\n"
                    for line in write_allocation_lines(
                        name, stale, ", ".join(bounds)
                    )
                ]
                records.append(
                    {
                        "procedure": scope.qualified,
                        "array": name.lower(),
                        "line": start,
                    }
                )

            changes.append(Edit(start, end, declared))

        if opening:
            begin = min(
                span[0]
                for item in execution.content
                if (span := find_line_span(item)) is not None
            )
            changes.append(Edit.insert_before(begin, opening))

    return rewrite.write_result(), records


def lend_storage(text: str, temporaries: Mapping[str, Iterable[str]]) -> str:
    """
    Let the domain lend the storage of a procedure's temporary arrays.

    ``temporaries`` maps a procedure (``module::name``, as the export names it)
    to the names of arrays it allocates and deallocates once per call (see
    ``resident_temporaries._list_temporaries``). Allocated anew in each call,
    such an array costs a device allocation and, when it is deallocated, a wait
    for everything queued that still uses it. Lent by the domain it keeps its
    host and device storage from one call to the next while values are kept on
    the device, and is an ordinary allocation otherwise. The array becomes a
    contiguous pointer, its ALLOCATE and DEALLOCATE become calls to the domain.
    In a procedure ``m::step``,

        real, allocatable :: work(:, :)
        allocate(work(n, 0:2))
        deallocate(work)

    becomes

        REAL, POINTER, CONTIGUOUS :: work(:, :)
        block
          use, intrinsic :: iso_c_binding, only: c_int64_t
          use fort_resident_application, only: resident
          call resident%work(2166367872015473488_c_int64_t, &
            [integer :: 1, 0], &
            [integer :: n, 2], work)
        end block
        block
          use, intrinsic :: iso_c_binding, only: c_int64_t
          use fort_resident_application, only: resident
          call resident%work_done(work)
        end block

    Returns the new text. Raises ``ValueError`` where a procedure, or the
    declaration, the ALLOCATE or the DEALLOCATE of one of its arrays, is not
    in the text.
    """
    wanted = {
        procedure.lower(): {name.lower() for name in names}
        for procedure, names in temporaries.items()
    }
    lines = text.splitlines(keepends=True)
    changes: list[Edit] = []
    done: set[str] = set()
    for scope in list_procedures(parse_fortran(text)):
        names = wanted.get(scope.qualified)
        if not names:
            continue

        # The arrays that the statements of each kind handle: each array is
        # declared, allocated and deallocated.
        handled: dict[str, set[str]] = {kind: set() for kind in _LENDERS}
        local: list[Edit] = []

        # The procedure's own declarations and statements: an internal
        # procedure's names are its own.
        own = [
            part
            for part in scope.node.content
            if kind_of(part) in {"Specification_Part", "Execution_Part"}
        ]
        for node in walk(own):
            kind = kind_of(node)
            if kind not in _LENDERS:
                continue

            lent = _LENDERS[kind](node, names, lines, scope.qualified)
            if lent is None:
                continue

            local.append(Edit(*read_item_span(node), [lent.text]))
            handled[kind].update(lent.names)

        if not all(found == names for found in handled.values()):
            raise ValueError(
                "The temporary arrays of "
                + scope.qualified
                + " are not where the export found them"
            )

        # Host code that takes such an array from the device first asks whether
        # it is there.
        # The procedure's own statements do not ask (see
        # ``resident_temporaries._list_temporaries``), so every question is a
        # generated one.
        asked = re.compile(
            r"(?i)\ballocated(\s*\(\s*(?:"
            + "|".join(map(re.escape, sorted(names)))
            + r")\s*\))"
        )

        # The lines that the edits above replace.
        taken = {
            line
            for first, last, _text in local
            for line in range(first, last + 1)
        }
        for part in own:
            first, last = read_line_span(part)
            for line in range(first, last + 1):
                if line not in taken and asked.search(lines[line - 1]):
                    changes.append(
                        Edit(
                            line,
                            line,
                            [asked.sub(r"associated\1", lines[line - 1])],
                        )
                    )

        changes += local
        done.add(scope.qualified)

    if done != {procedure for procedure, names in wanted.items() if names}:
        raise ValueError(
            "A procedure with temporary arrays is not in its source"
        )

    return "".join(apply_edits(lines, changes, ties_by_text=True))


class _Lent(NamedTuple):
    """
    The text that takes the place of a statement which names lent arrays, and
    the lower-case names it handles.
    """

    text: str
    names: set[str]


def _write_domain_block(indent: str, calls: Iterable[str]) -> str:
    """
    Write a BLOCK construct that makes ``calls`` to the residency domain.

    Every line begins with ``indent``; see ``lend_storage`` for an example.
    """
    body = [
        f"{indent}block",
        f"{indent}  use, intrinsic :: iso_c_binding, only: c_int64_t",
        f"{indent}  use fort_resident_application, only: resident",
        *(f"{indent}  {call}" for call in calls),
        f"{indent}end block",
    ]
    return "".join(line + "\n" for line in body)


def _read_statement_indent(node: Base, lines: Sequence[str]) -> str:
    """Read what the first line of a statement is indented by."""
    return read_indent(lines[read_item_span(node)[0] - 1])


def _lend_declaration(
    node: Base, names: Collection[str], lines: Sequence[str], _procedure: str
) -> _Lent | None:
    """
    Write a declaration with the lent arrays of it as contiguous pointers.

    The arrays that are not lent keep a declaration of their own, before that
    of the lent ones. Returns None where the statement declares no lent array.
    """
    declaration = TypeDeclaration.read(node)
    others, mine = declaration.split(names)
    if not mine:
        return None

    lent = [
        item
        for item in declaration.attributes
        if item.lower() not in {"allocatable", "target"}
    ]
    indent = _read_statement_indent(node, lines)
    replacement = [declaration.write_line(indent, others)] if others else []
    replacement.append(
        declaration.write_line(indent, mine, [*lent, "POINTER", "CONTIGUOUS"])
    )
    return _Lent(
        "".join(replacement), {read_entity_name(entity) for entity in mine}
    )


def _lend_allocation(
    node: Base, names: Collection[str], lines: Sequence[str], procedure: str
) -> _Lent | None:
    """
    Write the calls that ask the domain for what an ALLOCATE statement
    allocates.

    ``procedure`` is the qualified name of the procedure that holds the
    statement. Returns None where the statement names no lent array.
    """
    objects = [item for item in walk(node) if kind_of(item) == "Allocation"]
    if not any(str(item.items[0]).lower() in names for item in objects):
        return None

    indent = _read_statement_indent(node, lines)
    calls: list[str] = []
    for item in objects:
        name = str(item.items[0])
        bounds = [
            (
                str(axis.items[0]) if axis.items[0] is not None else "1",
                str(axis.items[1]),
            )
            for axis in item.items[1].items
        ]

        # One place in the source, one piece of storage per shape it is asked
        # for.
        site = int.from_bytes(
            sha256(f"{procedure}::{name.lower()}".encode()).digest()[:8], "big"
        ) & ((1 << 63) - 1)
        lowers = ", ".join(lower for lower, _upper in bounds)
        uppers = ", ".join(upper for _lower, upper in bounds)

        # ``_write_domain_block`` indents the line a call begins on.
        # The lines that continue the call bring their indentation with them.
        calls.append(
            dedent(f"""\
                call resident%work({site}_c_int64_t, &
                {indent}    [integer :: {lowers}], &
                {indent}    [integer :: {uppers}], {name})""")
        )

    return _Lent(
        _write_domain_block(indent, calls),
        {str(item.items[0]).lower() for item in objects},
    )


def _lend_deallocation(
    node: Base, names: Collection[str], lines: Sequence[str], _procedure: str
) -> _Lent | None:
    """
    Write the calls that hand back to the domain what a DEALLOCATE statement
    frees.

    Returns None where the statement names no lent array.
    """
    listed = node.items[0]
    parts = [listed] if kind_of(listed) == "Name" else list(listed.items)
    if not any(str(item).lower() in names for item in parts):
        return None

    return _Lent(
        _write_domain_block(
            _read_statement_indent(node, lines),
            [f"call resident%work_done({item})" for item in parts],
        ),
        {str(item).lower() for item in parts},
    )


# What writes each kind of statement that names a lent array.
_LENDERS: dict[
    str, Callable[[Base, Collection[str], Sequence[str], str], _Lent | None]
] = {
    "Type_Declaration_Stmt": _lend_declaration,
    "Allocate_Stmt": _lend_allocation,
    "Deallocate_Stmt": _lend_deallocation,
}


_PROCEDURES = {"Subroutine_Subprogram", "Function_Subprogram"}

# The description of a procedure in an interface block.
_BODIES = {"Subroutine_Body", "Function_Body"}

# What a declaration's entities belong to.
_OWNERS = {"Module", "Derived_Type_Def", "Main_Program", *_PROCEDURES, *_BODIES}


def _describes_external(body: Base) -> bool:
    """
    Tell whether an interface body describes an external procedure, which is
    defined without its attributes in sight.

    The body of an abstract interface describes dummy procedures, procedure
    pointers and deferred bindings; so does one named like a dummy argument
    of the procedure that the interface block stands in.
    """
    block = body.parent
    if str(block.content[0]).lower().startswith("abstract"):
        return False

    heading = next(
        item
        for item in body.content
        if kind_of(item) in {"Subroutine_Stmt", "Function_Stmt"}
    )
    host = next(
        (
            node
            for node in walk_ancestors(block)
            if kind_of(node) in _PROCEDURES | _BODIES
        ),
        None,
    )
    return host is None or get_routine_name(heading) not in list_dummy_names(
        host
    )


def make_arrays_addressable(text: str, *, own: bool = True) -> str:
    """
    Add TARGET to the arrays a residency domain can bind, so their C addresses
    are stable.

    Covers REAL, INTEGER and LOGICAL arrays and arrays of derived type: dummy
    arrays with INTENT or ALLOCATABLE and, where the source's ``own`` arrays
    are bound, those declared at module or main-program level and the
    allocatable arrays of procedures. A dummy argument's attribute follows
    from its declaration alone, whichever source it stands in: an interface
    and the procedures that conform to it must agree, and they share the
    INTENT. Components of derived types, named constants (PARAMETER) and
    pointers are left alone, and so are the dummy arguments of an external
    procedure, which its callers know without an interface or from a body
    that describes it.

    A changed declaration is written anew, without its indentation:
    ``real, intent(inout) :: u(n)`` becomes
    ``REAL, INTENT(INOUT), TARGET :: u(n)``. Returns the new text.
    """
    tree = parse_fortran(text)
    lines = text.splitlines(keepends=True)
    changes: list[Edit] = []
    for node in walk(tree, Fortran2003.Type_Declaration_Stmt):
        dtype, attributes, entities = node.items
        attrs = str(attributes).lower()
        if not re.match(
            r"(?i)^(real|integer|logical|type\s*\()", str(dtype)
        ) or re.search(r"\b(target|parameter|pointer)\b", attrs):
            continue

        is_array = "dimension" in attrs or any(
            entity.items[1] is not None for entity in entities.items
        )
        parent = next(
            (item for item in walk_ancestors(node) if kind_of(item) in _OWNERS),
            None,
        )
        if (
            not is_array
            or parent is None
            or kind_of(parent) == "Derived_Type_Def"
        ):
            continue

        if kind_of(parent) in {"Module", "Main_Program"}:
            if not own:
                continue
        elif set(list_dummy_names(parent)) & {
            str(entity.items[0]).lower() for entity in entities.items
        }:
            if "intent" not in attrs and "allocatable" not in attrs:
                continue

            if kind_of(parent) in _BODIES and _describes_external(parent):
                continue

            if (
                "allocatable" not in attrs
                and kind_of(getattr(parent, "parent", None)) == "Program"
            ):
                # A dummy argument of an external procedure: with TARGET, every
                # call would need an explicit interface.
                continue
        elif "allocatable" not in attrs or not own:
            continue

        first, last = read_item_span(node)
        before, after = str(node).split("::", 1)
        changes.append(
            Edit(first, last, [before.rstrip() + ", TARGET ::" + after + "\n"])
        )

    return "".join(apply_edits(lines, changes, ties_by_text=True))
