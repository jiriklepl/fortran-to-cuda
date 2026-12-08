"""What stands in the resident sources for the copies that calls would hand procedures that see to their arrays.

``compiler.scopes.resident_copies`` finds the calls whose callee takes an
array through a copy that the callee would then see to as if it were the
array, and settles what stands in for each copy. ``place_copies`` writes it:

    real(knd), intent(inout) :: phi(-1:,-1:,-1:)
        ->  REAL(KIND = knd), INTENT(INOUT), CONTIGUOUS :: phi(- 1 :, - 1 :, - 1 :)

where every call of the procedure hands the dummy a contiguous array, so that
no copy is made at its own calls, and otherwise

    call correct(u, phi)
        ->  block
              use fort_resident_application, only: resident
              real(kind(phi)), allocatable :: fort_copy1(:, :, :)
              if (resident%active) call resident%observe(resident%held(phi))
              allocate(fort_copy1, source=phi)
              call correct(u, fort_copy1)
              if (resident%active) call resident%observe(resident%held(fort_copy1))
              if (resident%active) call resident%host_modify(resident%held(phi))
              phi = fort_copy1
              if (resident%active) call resident%host_done(resident%held(phi))
              if (resident%active) call resident%release(fort_copy1)
              deallocate(fort_copy1)
            end block

The temporary is an array the domain knows by its address while the callee
runs: the call brings the array back from the device first, and what the
callee leaves of the temporary on the device comes back before it is copied
to the array, which the host hands back to the domain as host code does. The
domain forgets the temporary before it is deallocated, so that no storage it
keeps stands at an address that is freed. A dummy that the callee only reads
is not copied back, and one it only defines is not copied in. Where the
audit sees the array used at the call (a section), the call leaves the access
to the array to what the audit generates around it. Where no temporary can
stand in for a copy, the stay on the device ends before the statement.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from fparser.two.Fortran2003 import Call_Stmt, Function_Reference, Part_Ref, Structure_Constructor
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import ancestors, children_of, item_span, kind_of, parse_fortran, part_of, statement_of
from compiler.resident.editing import Edit, apply_edits, indent_of, shares_lines, wrapped
from compiler.resident.procedures import TypeDeclaration, entity_name, line_span, procedures_of, type_declarations
from compiler.scopes.resident_syntax import spelling_of, text_of

# What the names of the temporaries begin with, before their number.
_TEMPORARY = "fort_copy"
# The statements that stand inside a construct after its first: what goes before them goes before the construct.
_INSIDE = frozenset({"Else_If_Stmt", "Else_Stmt", "End_If_Stmt", "Case_Stmt", "End_Select_Stmt", "End_Do_Stmt",
                     "Masked_Elsewhere_Stmt", "Elsewhere_Stmt", "End_Where_Stmt", "Type_Guard_Stmt"})
# What a reference that is not a CALL statement can be.
_REFERENCES = (Part_Ref, Function_Reference, Structure_Constructor)
# The most characters of a statement that a finding of the audit quotes, and what stands for the rest.
_QUOTED_LENGTH = 240
_CUT = "..."


class WrittenCopies(NamedTuple):
    """What ``write_copies`` did: the sources it changed, a record per item, and the audit with what it adds."""

    changed: set[Path]
    records: list[dict[str, Any]]
    audit: list[dict[str, Any]]


def write_copies(texts: dict[Path, str], files: Mapping[Path, Path], copies: Mapping[str, Any],
                 audit: Sequence[Mapping[str, Any]]) -> WrittenCopies:
    """Write into ``texts`` what stands in for the copies the export found (see ``resident_copies.copied_calls``).

    ``texts`` are the sources by original path; ``files`` the file each was
    exported from, which the export's records name. ``audit`` are the
    findings of the audit: a call that brings an array back and hands it to
    the host is one more place where arrays travel, and a statement before
    which the stay on the device ends has access ``leave``. Returns the
    sources changed, a record per dummy and per call, with the procedure
    and source, and the audit with these findings.
    """
    originals = {str(path): original for original, path in files.items()}
    originals.update({str(path.resolve()): original for original, path in files.items()})
    contiguous: dict[Path, list[Mapping[str, Any]]] = {}
    calls: dict[Path, list[Mapping[str, Any]]] = {}
    for item in copies.get("contiguous", ()):
        contiguous.setdefault(originals[item["source"]], []).append(item)
    for item in copies.get("calls", ()):
        calls.setdefault(originals[item["source"]], []).append(item)
    changed: set[Path] = set()
    records: list[dict[str, Any]] = []
    findings = [dict(item) for item in audit]
    # The finding of each statement, by its id: two statements of one text in one procedure share it.
    by_id: dict[str, dict[str, Any]] = {}
    for finding in findings:
        by_id.setdefault(finding["id"], finding)
    for original in sorted({*contiguous, *calls}):
        text, written = place_copies(texts[original], contiguous.get(original, ()), calls.get(original, ()))
        if text != texts[original]:
            texts[original] = text
            changed.add(original)
        records += [{**record, "source": str(original)} for record in written]
        for item in calls.get(original, ()):
            arrays = [argument["actual"] for argument in item["arguments"] if argument["access"]]
            if "leave" not in item and not arrays:
                continue
            finding = by_id.get(item["id"])
            if finding is None:
                finding = by_id[item["id"]] = {
                    "id": item["id"], "procedure": item["procedure"], "source": item["source"],
                    "first_line": item["first_line"], "last_line": item["last_line"], "arrays": [],
                    "calls": item["callees"], "text": item["text"] if len(item["text"]) <= _QUOTED_LENGTH
                    else item["text"][:_QUOTED_LENGTH - len(_CUT)] + _CUT, "access": "arrays"}
                findings.append(finding)
            finding["arrays"] = sorted({*finding["arrays"], *arrays})
            if "leave" in item:
                finding["access"] = "leave"
    # The dummies that are handed on whole and cannot be declared CONTIGUOUS: their calls manage temporaries.
    records += [{"procedure": item["procedure"], "dummy": item["dummy"], "contiguous": False, "reason": item["reason"],
                 "source": str(originals[item["source"]])} for item in copies.get("refused", ())]
    return WrittenCopies(changed, records, findings)


def place_copies(text: str, contiguous: Iterable[Mapping[str, Any]], calls: Iterable[Mapping[str, Any]]
                 ) -> tuple[str, list[dict[str, Any]]]:
    """Write what stands in for the copies of one source's calls: CONTIGUOUS dummies, temporaries, ends of stays.

    ``contiguous`` and ``calls`` are the export's records for the source
    (see ``resident_copies.copied_calls``). A call is found in its procedure
    by its text, wherever the preparation put it: each statement that makes
    it gets what stands in for its copies. Returns the new text and a record
    per item: what was written, or the ``reason`` nothing was.
    """
    contiguous, calls = list(contiguous), list(calls)
    if not contiguous and not calls:
        return text, []
    lines = text.splitlines(keepends=True)
    scopes = {scope.qualified: scope for scope in procedures_of(parse_fortran(text))}
    taken = [int(number) for number in re.findall(rf"(?i)\b{_TEMPORARY}(\d+)\b", text)]
    temporaries = _Temporaries(max(taken, default=0))
    edits: list[Edit] = []
    records: list[dict[str, Any]] = []
    declarations: dict[int, tuple[TypeDeclaration, set[str]]] = {}
    for item in contiguous:
        scope = scopes.get(item["procedure"])
        declaration = None if scope is None else next(
            (found for found in type_declarations(scope.node)
             if item["dummy"] in {entity_name(entity) for entity in found.entities}), None)
        record = {"procedure": item["procedure"], "dummy": item["dummy"]}
        if declaration is None:
            records.append({**record, "reason": "its declaration is not in the resident source"})
            continue
        declarations.setdefault(id(declaration.statement), (declaration, set()))[1].add(item["dummy"])
        records.append({**record, "contiguous": True})
    for declaration, names in declarations.values():
        first, last = item_span(declaration.statement)
        indent = indent_of(lines[first - 1])
        others, mine = declaration.split(names)
        edits.append(Edit(first, last, [*([declaration.written(indent, others)] if others else []),
                                        declaration.written(indent, mine, [*declaration.attributes, "CONTIGUOUS"])]))
    # The statements written already, by their first line: two calls of one text are one record each, and both
    # records find both statements.
    ended: set[int] = set()
    rewritten: set[int] = set()
    for item in calls:
        scope = scopes.get(item["procedure"])
        execution = None if scope is None else part_of(scope.node, "Execution_Part")
        kinds = (Call_Stmt,) if item["kind"] == "Call_Stmt" else _REFERENCES
        found = [node for node in walk(execution, kinds) if spelling_of(node) == item["call"]] \
            if execution is not None else []
        record = {"procedure": item["procedure"], "callees": item["callees"], "text": item["text"],
                  "arrays": [argument["actual"] for argument in item["arguments"]]}
        if not found:
            records.append({**record, "reason": "the call is not in the resident source"})
            continue
        for node in found:
            if "leave" in item:
                edit = _ending_stay(node, lines, scope.node)
                if edit.first not in ended:
                    ended.add(edit.first)
                    edits.append(edit)
            elif item_span(statement_of(node))[0] not in rewritten:
                rewritten.add(item_span(statement_of(node))[0])
                edits.append(_through_temporaries(node, item["arguments"], lines, scope.node, temporaries))
        records.append({**record, **({"leave": item["leave"]} if "leave" in item else {"temporaries": True}),
                        "statements": len(found)})
    return "".join(apply_edits(lines, edits, ties_by_text=True)), records


class _Temporaries:
    """The names of the temporaries of one source: ``fort_copy`` and a number that no name of the text has."""

    def __init__(self, taken: int) -> None:
        self.taken = taken

    def fresh(self) -> str:
        self.taken += 1
        return f"{_TEMPORARY}{self.taken}"


def _label(statement: Base) -> int | None:
    """The label of a statement, if it has one."""
    return getattr(getattr(statement, "item", None), "label", None)


def _unlabelled(statement: Base, lines: Sequence[str], procedure: Base) -> tuple[list[str], str]:
    """The lines that go before a statement that loses its label, and the first line of the statement without it.

    The label goes to a CONTINUE statement of its own, which branches to it
    then reach first. One that ends a DO loop cannot go: the statements put
    in would stand outside the loop's last one.
    """
    first, _last = item_span(statement)
    line = lines[first - 1]
    label = _label(statement)
    if label is None:
        return [], line
    if any(kind_of(node) == "Label_Do_Stmt" and str(node.items[1]) == str(label) for node in walk(procedure)):
        raise ValueError(f"A call that needs a temporary of its own ends the DO loop of label {label}: {line.strip()}")
    statement_text = re.sub(rf"^\s*0*{label}\s+", "", line)
    return [f"{indent_of(line)}{label} continue\n"], " " * (len(line) - len(statement_text)) + statement_text


def _ending_stay(node: Base, lines: Sequence[str], procedure: Base) -> Edit:
    """The edit that ends the stay on the device before the statement that holds a call or a reference.

    A statement that stands inside a construct after its first, an ELSE IF
    say, takes it before the construct, and so does one of a WHERE or a
    FORALL construct, which holds assignments alone.
    """
    statement = statement_of(node)
    while kind_of(statement) in _INSIDE and statement.parent is not None:
        statement = statement.parent
    for above in ancestors(statement):
        if kind_of(above) in {"Where_Construct", "Forall_Construct"}:
            statement = above
    first, last = line_span(statement)
    indent = indent_of(lines[first - 1])
    block = [f"{indent}block\n", f"{indent}  use fort_resident_application, only: resident\n",
             f"{indent}  if (resident%active) call resident%end_epoch()\n", f"{indent}end block\n"]
    head = statement if getattr(statement, "item", None) is not None else statement.content[0]
    before, line = _unlabelled(head, lines, procedure)
    if not before:
        return Edit.before(first, block)
    return Edit(first, first, [*before, *block, line])


def _through_temporaries(node: Base, arguments: Sequence[Mapping[str, Any]], lines: Sequence[str],
                         procedure: Base, temporaries: _Temporaries) -> Edit:
    """The edit that has a CALL statement hand its copies through temporaries of its own.

    The call of a one-line IF becomes an IF construct.
    """
    statement = statement_of(node)
    first, last = item_span(statement)
    if shares_lines(lines[first - 1:last]):
        raise ValueError("A call that needs a temporary of its own shares its lines: " + lines[first - 1].strip())
    before, line = _unlabelled(statement, lines, procedure)
    indent = indent_of(line)
    inner = indent + "  " if kind_of(statement) == "If_Stmt" else indent
    block = _temporary_block(node, arguments, inner, temporaries)
    if kind_of(statement) == "If_Stmt":
        block = [f"{indent}if ({text_of(statement.items[0])}) then\n", *block, f"{indent}end if\n"]
    return Edit(first, last, [*before, *block])


def _temporary_block(node: Base, arguments: Sequence[Mapping[str, Any]], indent: str,
                     temporaries: _Temporaries) -> list[str]:
    """A BLOCK construct in which a call hands temporaries of its own in place of the actual arguments named."""
    declared: list[str] = []
    before: list[str] = []
    after: list[str] = []
    gone: list[str] = []
    replaced: dict[int, str] = {}
    for argument in arguments:
        name = temporaries.fresh()
        replaced[argument["position"]] = name
        actual, shape = argument["actual"], ", ".join(":" * argument["rank"])
        declared.append(f"{argument['type']}(kind({argument['array']})), allocatable :: {name}({shape})")
        if argument.get("pointer"):
            # The target the pointer has when the call begins: the callee may point the pointer elsewhere.
            declared.append(f"{argument['type']}(kind({argument['array']})), pointer :: {name}_target({shape})")
            before.append(f"{name}_target => {actual}")
            actual = f"{name}_target"
        held = f"resident%held({actual})"
        if argument["access"] and argument["copy_in"]:
            before.append(f"if (resident%active) call resident%observe({held})")
        before.append(f"allocate({name}, {'source' if argument['copy_in'] else 'mold'}={actual})")
        if argument["copy_back"]:
            after.append(f"if (resident%active) call resident%observe(resident%held({name}))")
            after += [f"if (resident%active) call resident%host_modify({held})"] if argument["access"] else []
            after.append(f"{actual} = {name}")
            after += [f"if (resident%active) call resident%host_done({held})"] if argument["access"] else []
        gone += [f"if (resident%active) call resident%release({name})", f"deallocate({name})"]
    listed = node.items[1]
    given = () if listed is None else children_of(listed) if kind_of(listed).endswith("_List") else (listed,)
    actuals = [replaced.get(position, str(item)) if kind_of(item) != "Actual_Arg_Spec" or position not in replaced
               else f"{item.items[0]}={replaced[position]}" for position, item in enumerate(given)]
    call = f"call {node.items[0]}({', '.join(actuals)})"
    body = ["use fort_resident_application, only: resident", *declared, *before, call, *after, *gone]
    return [f"{indent}block\n", *(line for statement in body for line in wrapped(statement, indent + "  ")),
            f"{indent}end block\n"]
