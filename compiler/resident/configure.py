"""
Preprocess application sources into the text the compiler analyses and edits.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, TypedDict

from fparser.common.readfortran import FortranStringReader
from fparser.two.Fortran2003 import (
    Block_Nonlabel_Do_Construct,
    Nonlabel_Do_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.openmp import (
    Directive,
    list_directives,
    read_parts,
    skip_comments,
)
from compiler.frontend.syntax import (
    get_item_span,
    parse_alone,
    parse_fortran,
    require_part,
)
from compiler.resident.anchors import strip_inline_comment
from compiler.resident.editing import normalize_line_ends, separate_statements
from compiler.resident.files import Identity, make_distinct_name, read_identity
from compiler.resident.procedures import RoutinePatterns, Selected, read_heading
from compiler.scopes.segments import (
    parse_license,
    read_collapse,
    write_license_line,
    write_private_marker,
)


class ConfiguredSource(TypedDict):
    """
    One preprocessed source: its original, its prepared copy, how it was made
    and what it lost.
    """

    original: Identity
    prepared: Identity
    command: list[str]

    # The ``line``, text (``directive``) and ``procedure`` of each OpenMP
    # directive line blanked.
    serialized_directives: list[dict[str, int | str]]


class Configured(TypedDict):
    """What ``configure_sources`` returns."""

    version: int
    kind: str
    defines: list[str]
    procedures: list[str]
    sources: list[ConfiguredSource]


class _Preprocessed(NamedTuple):
    """A source and what the preprocessor made of it."""

    source: Path

    # The identity of the source before the preprocessor read it.
    before: Identity

    # The command of the preprocessor.
    command: list[str]

    # What the preprocessor printed: the preprocessed source.
    text: str


# The directive that may promise that the iterations of its loops are
# independent of each other, and the clauses with which it still does.
_PARALLEL_DO = re.compile(r"(?i)\s*parallel\s+do\b")
_PROMISING_CLAUSES = frozenset(
    {
        "private",
        "shared",
        "default",
        "schedule",
        "collapse",
        "num_threads",
        "proc_bind",
    }
)

# What in a loop keeps its directive from promising: a line of OpenMP, a
# directive or a line that only an OpenMP build compiles, and a call of a
# routine that may hold one.
_OPENMP_LINE = re.compile(r"(?i)\s*!\$(?:omp\b|\s)")
_CALL = re.compile(r"(?i)(?<![\w%])call\s+(\w+)(\s*%)?")

# The statements that open and close a routine, as far as its lines are told
# from those of the others.
_PROCEDURE = re.compile(
    r"(?i)^[ \t]*(?:(?:[a-z]\w*(?:[ \t]*\([^)]*\))?)[ \t]+)*(?:subroutine|function)[ \t]+(\w+)"
)
_PROCEDURE_END = re.compile(r"(?i)^[ \t]*end[ \t]*(?:subroutine|function)\b")

# The directive that gives each thread its own copy of a variable.
_THREADPRIVATE = re.compile(r"(?i)threadprivate\b")

# The preprocessor's options: those of an optimized OpenMP build, so that a
# source sees the macros it is built with.
PREPROCESSOR_OPTIONS = (
    "-cpp",
    "-E",
    "-P",
    "-O3",
    "-ffree-line-length-none",
    "-fopenmp",
)

# Seconds the preprocessor may take for one source.
PREPROCESSOR_TIMEOUT = 120


def configure_sources(
    paths: Iterable[Path],
    procedures: RoutinePatterns,
    directory: Path,
    *,
    fortran: str,
    defines: Sequence[str] = (),
    include: Iterable[Path] = (),
    jobs: int = 1,
) -> Configured:
    """
    Preprocess each source and serialize the selected routines.

    Writes one preprocessed copy of every file into ``directory``; the originals
    are untouched. Included files are searched for in each source's own
    directory, then in the ``include`` directories. The preprocessor is the
    compiler ``fortran``, and it runs on ``jobs`` sources at a time. Statements
    that share a line are put on lines of their own.

    OpenMP directives are blanked only inside the routines named in
    ``procedures`` (``module::name``, ``module::host::name`` for an internal
    routine, ``$external::name`` for an external routine, ``$program::name`` for
    a main program, or globs): their nests become entries that one serial
    caller dispatches. A directive with a ``reduction`` clause leaves a
    ``!$fort reduction`` line, which keeps what the clause says about the
    accumulation order, and a PARALLEL DO that promises independent iterations
    leaves ``!$fort independent`` at the end of its DO statement (see
    ``serialize_openmp``). Every statement, branch and expression stays.

    Returns the record of originals, prepared copies and removed directives.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    selected = Selected.make(procedures)
    included = ["-I" + str(item.resolve()) for item in include]

    def preprocess(filename: Path) -> _Preprocessed:
        """Run the preprocessor on one source."""
        source = filename.resolve(strict=True)
        before = read_identity(source)
        command = [
            fortran,
            *PREPROCESSOR_OPTIONS,
            *("-D" + value for value in defines),
            "-I" + str(source.parent),
            *included,
            str(source),
        ]
        result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            timeout=PREPROCESSOR_TIMEOUT,
        )
        if result.returncode:
            raise RuntimeError(
                "Preprocessing failed: " + str(source) + "\n" + result.stderr
            )
        return _Preprocessed(source, before, command, result.stdout)

    records: list[ConfiguredSource] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as threads:
        outputs = list(threads.map(preprocess, paths))

    # A THREADPRIVATE variable is a copy for each thread, which no promise of a
    # loop's directive speaks of: where a source declares one, no directive
    # promises that its loop's iterations are independent.
    promising = not any(
        _THREADPRIVATE.match(directive.text)
        for output in outputs
        for directive in list_directives(output.text.splitlines())
    )

    # A loop that calls a routine keeps its promise where neither the routine
    # nor what it calls runs a line of OpenMP, such as a CRITICAL construct,
    # which lets iterations that are not independent take turns.
    free = (
        find_procedures_without_openmp(output.text for output in outputs)
        if promising
        else frozenset()
    )

    for source, before, command, preprocessed_text in outputs:
        # One statement to a line, so that an edit of the lines of a statement
        # changes no other, and lines that end where the parser's do.
        text = separate_statements(normalize_line_ends(preprocessed_text))
        lines = text.splitlines(keepends=True)
        removed: list[dict[str, int | str]] = []
        if selected.may_hold(text):
            for scope in selected.select_from(parse_fortran(text)):
                first, last = (
                    get_item_span(read_heading(scope.node))[0],
                    get_item_span(scope.node.content[-1])[1],
                )
                ends = _find_loop_ends(scope.node) if promising else None
                removed += [
                    {
                        "line": index + 1,
                        "directive": directive,
                        "procedure": scope.qualified,
                    }
                    for index, directive in serialize_openmp(
                        lines, first - 1, last, ends=ends, free=free
                    )
                ]

        target = directory / make_distinct_name(source)
        target.write_text("".join(lines))
        if read_identity(source) != before:
            raise ValueError(
                "Source changed while it was preprocessed: " + str(source)
            )

        records.append(
            {
                "original": before,
                "prepared": read_identity(target),
                "command": command,
                "serialized_directives": removed,
            }
        )
    return {
        "version": 1,
        "kind": "configured_resident_sources",
        "defines": list(defines),
        "procedures": sorted(selected.patterns),
        "sources": records,
    }


def _find_construct_privates(
    lines: Sequence[str], groups: Sequence[Directive]
) -> dict[int, set[str]]:
    """
    Find what a ``parallel`` construct makes private for its loop directives.

    Returns the names, in lower case, by the line of each loop directive
    inside a construct of ``groups``.

    A name that is private to the construct belongs to each thread for the
    whole of it: it may be given a value before a loop and read in the loop.
    Only a name that stands nowhere in the construct but in the loops of its
    loop directives has no value when an iteration of one of them starts. In

        !$omp parallel private(i, t, u)
        u = 0
        !$omp do
        do i = 1, n
          t = a(i)
          b(i) = t + u
        end do
        !$omp end do
        !$omp end parallel

    these are ``i`` and ``t``, for the line of ``!$omp do``.
    """
    directives = [(group.lines[0], group.words) for group in groups]
    found: dict[int, set[str]] = {}
    for place, (opening, text) in enumerate(directives):
        if not re.match(r"(?i)parallel\b(?!\s*do\b)", text):
            continue

        closing = next(
            (
                index
                for index, other in directives[place + 1 :]
                if re.match(r"(?i)end\s+parallel\b", other)
            ),
            None,
        )

        _, private = parse_license(groups[place].text)
        if closing is None or not private:
            continue

        # The loop directives of the construct and the directives that end
        # their loops.
        inside = [
            (index, other)
            for index, other in directives
            if opening < index < closing
        ]
        loops = [
            index for index, other in inside if re.match(r"(?i)do\b", other)
        ]
        ends = [
            index
            for index, other in inside
            if re.match(r"(?i)end\s+do\b", other)
        ]
        if len(loops) != len(ends) or any(
            begin > end for begin, end in zip(loops, ends, strict=True)
        ):
            # A loop directive without its END DO directive: where its loop ends
            # is not said.
            continue

        # The code of the construct that is in none of these loops.
        outside = [
            lines[index]
            for index in range(groups[place].lines[-1] + 1, closing)
            if not any(
                begin <= index <= end
                for begin, end in zip(loops, ends, strict=True)
            )
        ]
        code = "\n".join(
            strip_inline_comment(line.rstrip("\n"))[0] for line in outside
        ).lower()
        kept = {
            name
            for name in private
            if not re.search(rf"(?<![\w%]){re.escape(name)}(?!\w)", code)
        }
        for index in loops:
            found[index] = kept
    return found


def _find_loop_ends(node: Base) -> dict[int, int]:
    """
    Find the line of the END DO statement of each DO construct in ``node``.

    Returns the lines by the last line of the opening DO statement. Both
    are counted from 0, as the lines of the text are.
    """
    ends: dict[int, int] = {}
    for loop in walk(node, Block_Nonlabel_Do_Construct):
        ends[get_item_span(require_part(loop, "Nonlabel_Do_Stmt"))[1] - 1] = (
            get_item_span(require_part(loop, "End_Do_Stmt"))[1] - 1
        )
    return ends


def find_procedures_without_openmp(texts: Iterable[str]) -> frozenset[str]:
    """
    Find the routines of a project that run no line of OpenMP.

    Returns their names in lower case; ``texts`` are the sources of the
    project.

    Those are the routines whose lines hold none (a directive, or a line that
    only an OpenMP build compiles) and whose CALL statements call only such
    routines. A name stands for every routine of the project that has it, and
    the lines of an internal routine count for its host as well; a routine that
    calls one the project does not define, or calls through a component, is not
    one of them. Function references are not looked at.
    """
    # Whether the lines of each routine hold a line of OpenMP, and what its CALL
    # statements call: None for a call through a component.
    holds: dict[str, bool] = {}
    calls: dict[str, set[str | None]] = {}

    for text in texts:
        # The routine of the line and its hosts, the innermost last.
        opened: list[str] = []
        for line in text.splitlines():
            if _PROCEDURE_END.match(line):
                if opened:
                    opened.pop()
                continue

            begun = _PROCEDURE.match(line)
            if begun is not None and not re.match(r"(?i)\s*end\b", line):
                opened.append(begun.group(1).lower())
                holds.setdefault(opened[-1], False)
                calls.setdefault(opened[-1], set())
                continue

            if not opened:
                continue

            openmp = _OPENMP_LINE.match(line) is not None
            called = [
                None if found.group(2) else found.group(1).lower()
                for found in _CALL.finditer(strip_inline_comment(line)[0])
            ]
            for name in opened:
                holds[name] = holds[name] or openmp
                calls[name].update(called)

    # A routine whose lines hold none still runs one where it calls a routine
    # that does: such routines go until none is left.
    free = {name for name, held in holds.items() if not held}
    while True:
        kept = {
            name
            for name in free
            if all(callee in free for callee in calls[name])
        }
        if kept == free:
            return frozenset(free)
        free = kept


def _count_independent_loops(
    directive: str,
    lines: Sequence[str],
    loop: int,
    ends: Mapping[int, int] | None,
    free: Collection[str] = (),
) -> int | None:
    """
    Count the loops whose iterations a PARALLEL DO promises to be independent.

    It is the number that the COLLAPSE of ``directive`` says, or 1: for
    ``parallel do private(t) collapse(2)`` it is 2. Returns None where the
    directive does not promise that for the loop whose DO statement is on
    line ``loop``.

    It promises it where none of its clauses lets an iteration wait for or
    depend on another (ORDERED, REDUCTION, LASTPRIVATE, IF and the like are not
    taken) and nothing in the loop does: an OpenMP line inside it, such as an
    ATOMIC or a CRITICAL construct, or a call of a routine that may hold one.
    ``free`` are the routines that hold none (see
    ``find_procedures_without_openmp``). ``ends`` are the END DO lines of the
    loops by their DO lines, as ``serialize_openmp`` has them.
    """
    start = _PARALLEL_DO.match(directive)
    if ends is None or loop not in ends or start is None:
        return None

    clauses = read_parts(directive[start.end() :])
    if clauses is None or any(
        part.word not in _PROMISING_CLAUSES or not part.arguments
        for part in clauses
    ):
        return None

    for line in lines[loop + 1 : ends[loop]]:
        if _OPENMP_LINE.match(line) or any(
            called.group(2) or called.group(1).lower() not in free
            for called in _CALL.finditer(
                strip_inline_comment(line.rstrip("\n"))[0]
            )
        ):
            return None
    return read_collapse(directive)


def _find_associated_loop(
    lines: Sequence[str], first: int, last: int
) -> int | None:
    """Find the last line of the DO statement following a loop directive."""
    start = skip_comments(lines, first, last)
    if start == last or lines[start].lstrip().startswith("!"):
        return None

    # fparser handles statement labels, construct names and continuations.
    reader = FortranStringReader("".join(lines[start:last]))
    statement = parse_alone(Nonlabel_Do_Stmt, reader)
    if statement is None:
        return None
    return start + get_item_span(statement)[1] - 1


def serialize_openmp(
    lines: list[str],
    first: int,
    last: int,
    *,
    ends: Mapping[int, int] | None = None,
    free: Collection[str] = (),
) -> list[tuple[int, str]]:
    """
    Blank the OpenMP directives in ``lines[first:last]``.

    The nests of a selected routine become entries that one serial caller
    dispatches. The lines of the directives are left empty, and what a directive
    says of its loop stays as a ``!$fort`` line or comment:

        !$omp parallel do reduction(+: total)
        do i = 1, n

        !$omp parallel do private(t) collapse(2)
        do j = 1, n

    becomes:

        !$fort reduction(+: total)
        do i = 1, n

        do j = 1, n  !$fort private(t) collapse(2) !$fort independent(2)

    A directive with a ``reduction`` clause leaves a ``!$fort reduction``
    line: what the clause says about the order of an accumulation outlives
    the directive. A loop directive with a ``private`` clause and no
    reduction leaves ``!$fort private(...)`` at the end of the DO statement:
    the names have no value when an iteration starts. So do the names that a
    ``parallel`` construct around the loop directive makes private, where
    they stand in its loops only (see ``_find_construct_privates``), and a
    ``collapse`` clause stays with them: the iterations of that many loops
    may run in any order. A PARALLEL DO that promises that the iterations of
    its loops are independent of each other leaves ``!$fort independent(n)``
    there as well (see ``_count_independent_loops``).

    ``ends`` are the lines of the END DO statements of the loops, by those of
    their DO statements, without which no directive is taken to promise it;
    ``free`` are the routines that a promising loop may call.

    Returns ``(index, text)`` of each removed line.
    """
    removed: list[tuple[int, str]] = []
    directives = list(list_directives(lines, first, last))
    constructs = _find_construct_privates(lines, directives)
    for directive in directives:
        group, text = directive.lines, directive.text
        index = group[0]
        indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
        for item in group:
            removed.append((item, lines[item].rstrip()))
            lines[item] = "\n"

        words = directive.words.split()
        if not words or words[0] == "end":
            continue

        stated = write_license_line(text)
        if "do" not in words:
            # A region can reduce across several nested loops.
            if stated is not None:
                lines[index] = indent + stated + "\n"
            continue

        loop = _find_associated_loop(lines, group[-1] + 1, last)
        if loop is None:
            continue

        if stated is not None:
            lines[index] = indent + stated + "\n"
            continue

        _, private = parse_license(text)
        private |= constructs.get(index, set())
        if private:
            code, comment = strip_inline_comment(lines[loop].rstrip("\n"))
            marker = write_private_marker(private, read_collapse(text))
            lines[loop] = (
                code.rstrip()
                + "  "
                + marker
                + (" " + comment if comment else "")
                + "\n"
            )
        independent = _count_independent_loops(text, lines, loop, ends, free)
        if independent:
            lines[loop] = (
                lines[loop].rstrip("\n")
                + f" !$fort independent({independent})\n"
            )

    return removed
