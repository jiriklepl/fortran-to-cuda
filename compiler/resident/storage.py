"""What the resident build changes in the declarations of an application's sources.

``keep_automatic_arrays`` gives the automatic arrays that loops use a life from
call to call; ``lend_storage`` lets the domain lend the storage of temporary
arrays; ``addressable_arrays`` gives the arrays a domain can bind the TARGET
attribute.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from fnmatch import fnmatchcase
from hashlib import sha256
from typing import TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import children_of, item_span, kind_of, parse_fortran, part_of
from compiler.resident.procedures import heading_of, holds_selected, line_span, optional_line_span, procedures_of
from compiler.scopes.segments import private_names

from .anchors import split_top_level_args


class KeptArray(TypedDict):
    """An automatic array of a selected procedure that now lives from call to call."""

    procedure: str
    array: str
    line: int


def keep_automatic_arrays(text: str, procedures: Iterable[str], constants: Collection[str] = ()
                          ) -> tuple[str, list[KeptArray]]:
    """Keep the automatic arrays that the loops of the selected procedures use from one call to the next.

    An automatic array, a local array whose bounds are known only when the
    procedure is called, lives on the stack for one call. An entry binds an
    array by where it stands, and what it keeps of it on the device outlives
    the call: the next call, or another procedure, has something else at
    that place. Such an array becomes an allocatable array that the procedure
    saves and allocates with the bounds of the call, anew where they differ
    from those of the call before:

        real :: az(0:n+1)        real, allocatable, save :: az(:)
                           ->    if (allocated(az)) then ... deallocate(az) ... end if
                                 if (.not. allocated(az)) allocate(az(0:n+1))

    An automatic array has no values when a call begins, so keeping some
    changes nothing a program may rely on. Changed are the REAL arrays that a
    loop of the procedure names and that no OpenMP directive made private.
    ``constants`` are the names of the integer constants of the sources: an
    array whose bounds name nothing else is no automatic array. A RECURSIVE,
    PURE or ELEMENTAL procedure keeps its arrays as they are, since each of
    its calls needs its own. Returns the new text and a record per array.
    """
    patterns = [pattern.lower() for pattern in procedures]
    if not holds_selected(text, patterns):
        return text, []
    known = {name.lower() for name in constants}
    lines = text.splitlines(keepends=True)
    changes: list[tuple[int, int, list[str]]] = []
    records: list[KeptArray] = []
    for scope in procedures_of(parse_fortran(text)):
        if not any(fnmatchcase(scope.qualified, pattern) for pattern in patterns):
            continue
        heading = heading_of(scope.node)
        specification, execution = part_of(scope.node, "Specification_Part"), part_of(scope.node, "Execution_Part")
        if specification is None or execution is None or kind_of(heading) == "Program_Stmt" \
                or re.search(r"(?i)\b(recursive|pure|elemental)\b", str(heading.items[0] or "")):
            continue
        dummies = {str(item).lower() for item in getattr(heading.items[2], "items", ())}
        first, last = line_span(scope.node)
        private = set().union(*(private_names(line) for line in lines[first - 1:last]))
        in_loops = {str(name).lower() for loop in walk(execution) if kind_of(loop) == "Block_Nonlabel_Do_Construct"
                    for name in walk(loop) if kind_of(name) == "Name"}
        opening: list[str] = []
        for statement in specification.content:
            if kind_of(statement) != "Type_Declaration_Stmt" or optional_line_span(statement) is None:
                continue
            dtype, attributes, entities = statement.items
            attrs = [str(item) for item in (attributes.items if attributes is not None else ())]
            if not re.match(r"(?i)real\b", str(dtype)) or any(re.match(
                    r"(?i)(allocatable|pointer|save|parameter|target|intent|optional|value|dimension)\b", item)
                    for item in attrs):
                continue
            kept: list[str] = []
            moved: list[tuple[str, list[str]]] = []
            for entity in entities.items:
                name = str(entity.items[0]).lower()
                bounds = split_top_level_args(str(entity.items[1])) if entity.items[1] is not None else []
                fixed = all(name_ in known for item in bounds for name_ in re.findall(r"(?i)(?<![\w.])[a-z]\w*", item))
                if not bounds or fixed or entity.items[3] is not None or name in dummies or name in private \
                        or name not in in_loops or any(":" not in item and "*" in item for item in bounds):
                    kept.append(str(entity))
                else:
                    moved.append((str(entity.items[0]), [":".join(part.strip() for part in (
                        item if ":" in item else "1:" + item).split(":", 1)) for item in bounds]))
            if not moved:
                continue
            start, end = line_span(statement)
            indent = lines[start - 1][:len(lines[start - 1]) - len(lines[start - 1].lstrip())]
            prefix = indent + str(dtype) + "".join(", " + item for item in attrs)
            declared = [prefix + " :: " + ", ".join(kept) + "\n"] if kept else []
            for name, bounds in moved:
                declared.append(f"{prefix}, allocatable, save :: {name}({', '.join(':' * len(bounds))})\n")
                lower = ", ".join(item.split(":", 1)[0] for item in bounds)
                upper = ", ".join(item.split(":", 1)[1] for item in bounds)
                opening += [f"{indent}if (allocated({name})) then\n",
                            f"{indent}  if (any(lbound({name}) /= [{lower}]) .or. any(ubound({name}) /= [{upper}])) then\n",
                            f"{indent}    !$fort release({name})\n",
                            f"{indent}    deallocate({name})\n",
                            f"{indent}  end if\n",
                            f"{indent}end if\n",
                            f"{indent}if (.not. allocated({name})) allocate({name}({', '.join(bounds)}))\n"]
                records.append({"procedure": scope.qualified, "array": name.lower(), "line": start})
            changes.append((start, end, declared))
        if opening:
            begin = min(span[0] for item in execution.content if (span := optional_line_span(item)) is not None)
            changes.append((begin, begin - 1, opening))
    for start, end, new in sorted(changes, key=lambda change: (change[0], change[1]), reverse=True):
        lines[start - 1:end] = new
    return "".join(lines), records


def lend_storage(text: str, temporaries: Mapping[str, Iterable[str]]) -> str:
    """Let the domain lend the storage of a procedure's temporary arrays.

    ``temporaries`` maps a procedure (``module::name``, as the export names
    it) to the names of arrays it allocates and deallocates once per call (see
    ``resident_entries._temporaries``). Allocated anew in each call, such an
    array costs a device allocation and, when it is deallocated, a wait for
    everything queued that still uses it. Lent by the domain it keeps its host
    and device storage from one call to the next while values are kept on the
    device, and is an ordinary allocation otherwise. The array becomes a
    contiguous pointer, its ALLOCATE and DEALLOCATE become calls to the domain.
    Returns the new text.
    """
    wanted = {procedure.lower(): {name.lower() for name in names} for procedure, names in temporaries.items()}
    lines = text.splitlines(keepends=True)
    changes: list[tuple[int, int, str]] = []
    done: dict[str, list[str]] = {}

    def span(node: Base) -> tuple[int, int]:
        return item_span(node)

    def margin(node: Base) -> str:
        line = lines[span(node)[0] - 1]
        return line[:len(line) - len(line.lstrip())]

    def block(node: Base, calls: Iterable[str]) -> str:
        indent = margin(node)
        body = [f"{indent}block", f"{indent}  use, intrinsic :: iso_c_binding, only: c_int64_t",
                f"{indent}  use fort_resident_application, only: resident",
                *(f"{indent}  {call}" for call in calls), f"{indent}end block"]
        return "".join(line + "\n" for line in body)

    for scope in procedures_of(parse_fortran(text)):
        names = wanted.get(scope.qualified)
        if not names:
            continue
        found: dict[str, set[str]] = {"declared": set(), "allocated": set(), "deallocated": set()}
        local: list[tuple[int, int, str]] = []
        # The procedure's own declarations and statements: an internal procedure's names are its own.
        own = [part for part in scope.node.content
               if kind_of(part) in {"Specification_Part", "Execution_Part"}]
        for node in walk(own):
            kind = type(node).__name__
            if kind == "Type_Declaration_Stmt":
                dtype, attributes, entities = node.items
                mine = [entity for entity in entities.items if str(entity.items[0]).lower() in names]
                if not mine:
                    continue
                attrs = [item.strip() for item in re.split(r",(?![^()]*\))", str(attributes))] if attributes else []
                kept = ", ".join([str(dtype), *attrs])
                lent = ", ".join([str(dtype), *(item for item in attrs if item.lower() not in {"allocatable", "target"}),
                                  "POINTER", "CONTIGUOUS"])
                others = [str(entity) for entity in entities.items if entity not in mine]
                indent = margin(node)
                replacement = [f"{indent}{kept} :: {', '.join(others)}\n"] if others else []
                replacement.append(f"{indent}{lent} :: {', '.join(str(entity) for entity in mine)}\n")
                local.append((*span(node), "".join(replacement)))
                found["declared"].update(str(entity.items[0]).lower() for entity in mine)
            elif kind == "Allocate_Stmt":
                objects = [item for item in walk(node) if type(item).__name__ == "Allocation"]
                if not any(str(item.items[0]).lower() in names for item in objects):
                    continue
                calls: list[str] = []
                for item in objects:
                    name = str(item.items[0])
                    bounds = [(str(axis.items[0]) if axis.items[0] is not None else "1", str(axis.items[1]))
                              for axis in item.items[1].items]
                    # One place in the source, one piece of storage per shape it is asked for.
                    site = int.from_bytes(sha256(f"{scope.qualified}::{name.lower()}".encode()).digest()[:8],
                                          "big") & ((1 << 63) - 1)
                    calls.append(f"call resident%work({site}_c_int64_t, &\n"
                                 f"{margin(node)}    [integer :: {', '.join(lower for lower, _upper in bounds)}], &\n"
                                 f"{margin(node)}    [integer :: {', '.join(upper for _lower, upper in bounds)}], {name})")
                    found["allocated"].add(name.lower())
                local.append((*span(node), block(node, calls)))
            elif kind == "Deallocate_Stmt":
                listed = node.items[0]
                parts = [listed] if type(listed).__name__ == "Name" else list(listed.items)
                if not any(str(item).lower() in names for item in parts):
                    continue
                local.append((*span(node), block(node, [f"call resident%work_done({item})" for item in parts])))
                found["deallocated"].update(str(item).lower() for item in parts)
        if not (found["declared"] == found["allocated"] == found["deallocated"] == names):
            raise ValueError("The temporary arrays of " + scope.qualified + " are not where the export found them")
        # Host code that takes such an array from the device first asks whether it is there. The procedure's
        # own statements do not ask (see ``resident_entries._temporaries``), so every question is a generated one.
        asked = re.compile(r"(?i)\ballocated(\s*\(\s*(?:" + "|".join(map(re.escape, sorted(names))) + r")\s*\))")
        taken = {line for first, last, _text in local for line in range(first, last + 1)}
        for part in own:
            first, last = line_span(part)
            for line in range(first, last + 1):
                if line not in taken and asked.search(lines[line - 1]):
                    changes.append((line, line, asked.sub(r"associated\1", lines[line - 1])))
        changes += local
        done[scope.qualified] = sorted(names)
    if set(done) != {procedure for procedure, names in wanted.items() if names}:
        raise ValueError("A procedure with temporary arrays is not in its source")
    for first, last, replacement in sorted(changes, reverse=True):
        lines[first - 1:last] = [replacement]
    return "".join(lines)


_PROCEDURES = {"Subroutine_Subprogram", "Function_Subprogram"}
# The description of a procedure in an interface block.
_BODIES = {"Subroutine_Body", "Function_Body"}


def _dummies(procedure: Base) -> set[str]:
    """The names of the dummy arguments of a procedure, or of the body that describes one."""
    heading = next(item for item in procedure.content if kind_of(item) in {"Subroutine_Stmt", "Function_Stmt"})
    return {str(name).lower() for name in children_of(heading.items[2])}


def _describes_external(body: Base) -> bool:
    """Whether an interface body describes an external procedure, which is defined without its attributes in sight.

    The body of an abstract interface describes dummy procedures, procedure
    pointers and deferred bindings; so does one named like a dummy argument
    of the procedure that the interface block stands in.
    """
    block = body.parent
    if str(block.content[0]).lower().startswith("abstract"):
        return False
    heading = next(item for item in body.content if kind_of(item) in {"Subroutine_Stmt", "Function_Stmt"})
    host = block.parent
    while host is not None and kind_of(host) not in _PROCEDURES | _BODIES:
        host = getattr(host, "parent", None)
    return host is None or str(heading.items[1]).lower() not in _dummies(host)


def addressable_arrays(text: str, *, own: bool = True) -> str:
    """Add TARGET to the arrays a residency domain can bind, so their C addresses are stable.

    Covers REAL, INTEGER and LOGICAL arrays and arrays of derived type: dummy
    arrays with INTENT or ALLOCATABLE and, where the source's ``own`` arrays
    are bound, those declared at module or main-program level and the
    allocatable arrays of procedures. A dummy's attribute follows from its
    declaration alone, whichever source it stands in: an interface and the
    procedures that conform to it must agree, and they share the INTENT.
    Components of derived types, parameters and pointers are left alone, and
    so are the dummies of an external procedure, which its callers know
    without an interface or from a body that describes it.
    """
    tree = parse_fortran(text)
    lines = text.splitlines(keepends=True)
    changes: list[tuple[int, int, str]] = []
    for node in walk(tree):
        if type(node).__name__ != "Type_Declaration_Stmt":
            continue
        dtype, attributes, entities = node.items
        attrs = str(attributes).lower()
        if (not re.match(r"(?i)^(real|integer|logical|type\s*\()", str(dtype))
                or re.search(r"\b(target|parameter|pointer)\b", attrs)):
            continue
        is_array = "dimension" in attrs or any(entity.items[1] is not None for entity in entities.items)
        parent = node.parent
        while parent is not None and type(parent).__name__ not in {
                "Module", "Derived_Type_Def", "Main_Program", *_PROCEDURES, *_BODIES}:
            parent = getattr(parent, "parent", None)
        if not is_array or parent is None or type(parent).__name__ == "Derived_Type_Def":
            continue
        if type(parent).__name__ in {"Module", "Main_Program"}:
            if not own:
                continue
        elif _dummies(parent) & {str(entity.items[0]).lower() for entity in entities.items}:
            if "intent" not in attrs and "allocatable" not in attrs:
                continue
            if type(parent).__name__ in _BODIES and _describes_external(parent):
                continue
            if "allocatable" not in attrs and type(getattr(parent, "parent", None)).__name__ == "Program":
                # A dummy of an external procedure: with TARGET, every call would need an explicit interface.
                continue
        elif "allocatable" not in attrs or not own:
            continue
        first, last = item_span(node)
        before, after = str(node).split("::", 1)
        changes.append((first, last, before.rstrip() + ", TARGET ::" + after + "\n"))
    for first, last, replacement in sorted(changes, reverse=True):
        lines[first - 1:last] = [replacement]
    return "".join(lines)
