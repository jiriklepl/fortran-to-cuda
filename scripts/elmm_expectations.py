"""Check expectations for source Nests against a resident preparation."""

import json
import re
import tomllib
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

from git_tools import SetupError


class Expectation(NamedTuple):
    routine: str
    source: str
    line: int
    update: int
    mapped: tuple[str, ...]
    reduction: str | None


NAME = r"[a-z][a-z0-9_]*"
OWNER = rf"(?:{NAME}(?::{NAME})?|\$(?:external|program))"
ROUTINE = re.compile(rf"{OWNER}::{NAME}(?:::{NAME})?")


def _read_nest(routine: str, source: str, nest: object) -> Expectation:
    if not isinstance(nest, dict) or nest.keys() - {
        "line",
        "update",
        "mapped",
        "reduction",
    }:
        raise ValueError(f"{routine} has an invalid nest: {nest}")

    line, update = nest.get("line"), nest.get("update")
    if (
        type(line) is not int
        or type(update) is not int
        or not 0 < line < update
    ):
        raise ValueError(f"{routine} needs a line and a later update line")

    mapped = nest.get("mapped")
    reduction = nest.get("reduction")
    if (
        not isinstance(mapped, list)
        or not mapped
        or not all(isinstance(n, str) and re.fullmatch(NAME, n) for n in mapped)
        or len(set(mapped)) != len(mapped)
    ):
        raise ValueError(
            f"{routine} line {line} needs distinct mapped loop names"
        )

    if reduction is not None and (
        not isinstance(reduction, str) or not re.fullmatch(NAME, reduction)
    ):
        raise ValueError(f"{routine} line {line} needs a reduction name")

    return Expectation(routine, source, line, update, tuple(mapped), reduction)


def read_expectations(path: Path) -> list[Expectation]:
    """Read the selected Nests before preparing either side."""
    result = []
    seen = set()
    try:
        tables = tomllib.loads(path.read_text())
        for routine, table in tables.items():
            if not ROUTINE.fullmatch(routine):
                raise ValueError(f"expected a Routine key, got {routine!r}")

            if not isinstance(table, dict) or set(table) != {"source", "nests"}:
                raise ValueError(f"{routine} needs source and nests")
            source, nests = table["source"], table["nests"]
            if (
                not isinstance(source, str)
                or not source
                or Path(source).name != source
            ):
                raise ValueError(f"{routine} needs a source file name")
            if not isinstance(nests, list) or not nests:
                raise ValueError(f"{routine} needs a nonempty list of nests")

            for nest in nests:
                item = _read_nest(routine, source, nest)
                if (routine, item.line) in seen:
                    raise ValueError(
                        f"duplicate nest at {routine} line {item.line}"
                    )
                seen.add((routine, item.line))
                result.append(item)

        if not result:
            raise ValueError("no expectations")
    except ValueError as error:
        raise SetupError(f"invalid expectations in {path}: {error}") from None
    return result


DO = re.compile(r"\s*do\s+(\w+)\s*=", re.I)
END_DO = re.compile(r"\s*end\s*do\b", re.I)
ORIGINAL = re.compile(r"\s*! (fort_red\d+)_original\s*")


class Finding(NamedTuple):
    passed: bool
    detail: str


class Nest(NamedTuple):
    """One Nest in an Entry, at its lines in the rewritten source."""

    first: int
    last: int
    mapped: tuple[str, ...] | None

    def read_body(self, lines: list[str]) -> str:
        return "\n".join(lines[self.first - 1 : self.last])


def _read_schedules(entry: dict) -> list[tuple[str, ...] | None]:
    """Pair Nests and Parallel regions only when they correspond one to one."""
    spans = entry["entry_nests"]["source_loop_spans"]
    missing: list[tuple[str, ...] | None] = [None] * len(spans)
    try:
        report = Path(entry["directory"]) / "compiler-report.json"
        plan = json.loads(report.read_text())["execution_plan"]
    except (OSError, KeyError, TypeError, ValueError):
        return missing

    if not isinstance(plan, str) or re.search(
        r"^(?:fusion|distribution) at .*: applied;", plan, re.M
    ):
        return missing

    schedules = re.findall(
        r"^region (\d+): \w+ schedule fastest-first \[([^\]]+)\]", plan, re.M
    )
    if [int(number) for number, _ in schedules] != list(range(len(spans))):
        return missing

    return [tuple(names.lower().split(",")) for _, names in schedules]


def _enclosing_loops(lines: list[str], first: int, update: int) -> list[str]:
    """List the loop variables from the outer DO to the assignment."""
    loops = []
    for line in lines[first - 1 : update - 1]:
        if match := DO.match(line):
            loops.append(match[1].lower())
        elif loops and END_DO.match(line):
            loops.pop()
        if not loops:
            return []
    return loops


class Routine(NamedTuple):
    """The original and rewritten lines, and the Nests the head kept."""

    original: list[str]
    rewritten: list[str]
    nests: list[Nest]

    def find_update(self, want: Expectation) -> Nest | None:
        """Pair repeated assignments only if all survive, including on host."""
        if want.update > len(self.original):
            return None

        statement = self.original[want.update - 1]
        if not re.match(r"\w+\s*(?:\(.*?\))?\s*=(?![=>])", statement):
            return None

        def find_lines(lines: list[str]) -> list[int]:
            return [i for i, line in enumerate(lines, 1) if line == statement]

        old, new = find_lines(self.original), find_lines(self.rewritten)
        if len(old) != len(new):
            return None

        line = new[old.index(want.update)]
        matches = [
            nest for nest in self.nests if nest.first <= line <= nest.last
        ]
        if len(matches) != 1:
            return None

        nest = matches[0]
        loops = _enclosing_loops(self.original, want.line, want.update)
        if not loops or loops != _enclosing_loops(
            self.rewritten, nest.first, line
        ):
            return None
        return nest

    def keeps_body(self, first: int, update: Nest) -> bool:
        """Strip joining changes loop bounds but keeps the statements."""

        def read_statements(lines: list[str]) -> list[str]:
            depth = 0
            result = []
            for line in lines:
                if DO.match(line):
                    depth += 1
                elif END_DO.match(line):
                    depth -= 1
                    if not depth:
                        return result
                elif line and not line.startswith("!"):
                    result.append(line)
            return []

        original = read_statements(self.original[first - 1 :])
        return bool(original) and original == read_statements(
            self.rewritten[update.first - 1 : update.last]
        )

    def find_tag(self, update: Nest) -> str | None:
        """Read the marker inside the host branch just before this update."""
        lines = self.rewritten
        if update.first < 5 or lines[update.first - 2] != "end if":
            return None
        depth = 0
        for i in range(update.first - 3, -1, -1):
            if END_DO.match(lines[i]):
                depth += 1
            elif DO.match(lines[i]):
                depth -= 1
                if depth == 0:
                    match = ORIGINAL.fullmatch(lines[i + 1])
                    return match[1] if match else None
            if depth <= 0:
                return None
        return None


def _read_routine(
    record: dict, packages: list[dict], want: Expectation
) -> Routine:
    """Select one original file and one rewritten file for this Routine."""
    from compiler.resident.files import read_copied_name

    sources = [
        Path(s["original"])
        for s in record["sources"]
        if Path(s["original"]).name == want.source
    ]
    entries = [
        entry
        for package in packages
        for entry in package["entries"]
        if entry["entry_nests"]["routine"] == want.routine
    ]
    paths = {Path(entry["entry_nests"]["source"]) for entry in entries}
    if len(sources) != 1 or len(paths) != 1:
        return Routine([], [], [])

    path = paths.pop()
    if read_copied_name(path.name) != want.source:
        return Routine([], [], [])

    def read_lines(file: Path) -> list[str]:
        return [line.strip().lower() for line in file.read_text().splitlines()]

    try:
        before, after = read_lines(sources[0]), read_lines(path)
    except (OSError, UnicodeError):
        return Routine([], [], [])

    nests = []
    for entry in entries:
        spans = entry["entry_nests"]["source_loop_spans"]
        for (first, last), mapped in zip(
            spans, _read_schedules(entry), strict=True
        ):
            if not 0 < first <= last <= len(after):
                return Routine([], [], [])
            nests.append(Nest(first, last, mapped))

    return Routine(before, after, sorted(nests, key=lambda nest: nest.first))


def _check_records(records: list[dict], want: Expectation) -> Finding:
    """Check split and compilation independently at the Original line."""
    if not isinstance(records, list):
        return Finding(False, "invalid reduction records")

    selected = [
        r
        for r in records
        if r["routine"] == want.routine
        and r.get("line") == want.line
        and Path(r["source"]).name == want.source
    ]
    splits = [r["split"] for r in selected if "split" in r]
    reductions = [r for r in selected if "variables" in r]
    declined = [
        r.get("reason", "unknown record")
        for r in selected
        if "split" not in r and "variables" not in r
    ]
    if declined:
        return Finding(False, "reduction declined: " + ", ".join(declined))
    if not splits and not reductions and not want.reduction:
        return Finding(True, "whole")

    details = []
    if len(splits) == 1:
        details.append(f"split [{','.join(splits[0])}]")
    else:
        details.append("missing split" if not splits else "ambiguous split")

    if len(reductions) != 1:
        details.append(
            "missing reduction" if not reductions else "ambiguous reduction"
        )
        return Finding(False, ", ".join(details))

    reduction = reductions[0]
    compiled = reduction.get("compiled") is True
    if compiled:
        details.append(f"compiled [{','.join(reduction['variables'])}]")
    else:
        details.append(
            "not compiled: " + reduction.get("reason", "unknown reason")
        )
    ok = (
        compiled
        and splits == [[want.reduction]]
        and reduction["variables"] == [want.reduction]
    )
    return Finding(ok, ", ".join(details))


def _format_names(names: tuple[str, ...] | set[str]) -> str:
    return "[" + ",".join(sorted(names)) + "]"


def _read_point_loops(body: str, dimensions: int) -> set[str]:
    """Recover the iterators decoded from the slot's ordinal, inside out."""
    names = set()
    offset = "(t - 1)"
    if dimensions > 1:
        if "\no = t - 1\n" not in body or body.count("\no = ") != dimensions:
            return set()
        offset = "o"

    for axis in range(dimensions, 1, -1):
        # A varying row computes its offset from zero before adding the start.
        match = re.search(
            rf"^v_(\w+) = (?:0|l{axis}) \+ mod\(o, n{axis}\) \* s{axis}\n"
            rf"o = o / n{axis}$",
            body,
            re.M,
        )
        if not match:
            return set()
        names.add(match[1])
        body = body[match.end() :]

    outer = re.search(
        rf"^v_(\w+) = l1 \+ {re.escape(offset)} \* s1$", body, re.M
    )
    if not outer or len(names) != dimensions - 1 or outer[1] in names:
        return set()
    return names | {outer[1]}


def _check_work(
    routine: Routine, update: Nest | None, want: Expectation
) -> Finding:
    """Check both generated paths from mapped slots to source iterations."""
    missing = Finding(False, "missing or ambiguous reduction plan")
    if update is None or not (tag := routine.find_tag(update)):
        return missing

    lines = routine.rewritten
    slot = tag + "_slot"
    slots = [
        nest
        for nest in routine.nests
        if lines[nest.first - 1].startswith(f"do {slot} =")
    ]
    if len(slots) != 3:
        return missing

    direct, partial, combine = slots
    if (
        direct.last >= partial.first
        or partial.last >= combine.first
        or combine.last >= update.first
    ):
        return missing

    # A previous colour with the same tag cannot supply this colour's work.
    markers = [
        m[1]
        for line in lines[direct.first - 1 : update.first - 1]
        if (m := ORIGINAL.fullmatch(line))
    ]
    if markers != [tag]:
        return missing

    # Match each stride to its own slot count, which can vary by revision.
    setup = [
        line.replace(tag + "_", "")
        for line in lines[: partial.first - 1]
        if line.startswith(tag + "_")
    ]
    strides = {}
    for line in setup:
        if limit := re.fullmatch(r"(last|used) = min\((\d+), total\)", line):
            strides[limit[1]] = int(limit[2])

    # The extent product tells how many source dimensions go into each slot.
    counts = [
        match[1]
        for line in setup
        if (
            match := re.fullmatch(
                r"wide = int\(n1, kind\(wide\)\)((?: \* n\d+)*)", line
            )
        )
    ]
    if not counts or "total = int(wide)" not in setup:
        return missing
    dimensions = 1 + counts[-1].count("*")
    if counts[-1] != "".join(f" * n{i}" for i in range(2, dimensions + 1)):
        return missing

    mapped = []
    sequential = set()
    for nest in slots:
        if nest.mapped != (slot,):
            return missing

        # Only the first two paths visit source points.
        body = nest.read_body(lines).replace(tag + "_", "")
        limit = "used" if nest is partial else "last"
        total = "used" if nest is combine else "total"
        stride = strides.get(limit, 0)
        if (
            stride <= 1
            or not body.startswith(f"do slot = 1, {limit}\n")
            or f"do t = slot, {total}, {stride}" not in body.splitlines()
        ):
            return missing

        if nest is not combine:
            sequential.update(re.findall(r"^do v_(\w+) =", body, re.M))
            mapped.append(_read_point_loops(body, dimensions))

    distributed = (mapped[0] & mapped[1]) - sequential
    observed = (
        f"reduction mapped {_format_names(distributed)}, "
        f"sequential source {_format_names(sequential)}, internal loops {len(slots)}"
    )
    ok = mapped[0] == mapped[1] == set(want.mapped) and not sequential
    return Finding(ok, observed)


def _check_update(
    routine: Routine, update: Nest | None, want: Expectation
) -> Finding:
    if update is None or not update.mapped:
        return Finding(False, "missing or ambiguous update plan")

    body = update.read_body(routine.rewritten)
    iterators = {m[1] for line in body.splitlines() if (m := DO.match(line))}
    mapped = set(update.mapped)
    ok = (
        len(mapped) == len(update.mapped)
        and mapped == set(want.mapped)
        and mapped <= iterators
    )
    detail = "update " if want.reduction else ""
    return Finding(
        ok,
        detail
        + f"mapped {_format_names(mapped)}, sequential source {_format_names(iterators - mapped)}",
    )


def _check_nest(record: dict, routine: Routine, want: Expectation) -> bool:
    """Show the evidence for each part even if another part failed."""
    update = routine.find_update(want)
    try:
        records = _check_records(record["reductions"], want)
    except (KeyError, TypeError):
        records = Finding(False, "missing or invalid reduction records")

    checks = [records]
    loops = f"mapped {_format_names(want.mapped)}"
    if want.reduction:
        expected = (
            f"split [{want.reduction}], compiled [{want.reduction}], "
            f"reduction {loops}, update {loops}"
        )
        checks.append(_check_work(routine, update, want))
    else:
        expected = "whole, " + loops
        if update and routine.find_tag(update):
            checks = [Finding(False, "generated reduction before update")]
        elif update and not routine.keeps_body(want.line, update):
            checks.append(Finding(False, "source body changed"))

    checks.append(_check_update(routine, update, want))
    passed = all(check.passed for check in checks)
    status = "PASS" if passed else "FAIL"
    print(f"  {status} {want.routine} ({want.source}:{want.line})")
    print(f"    expected {expected}")
    print("    observed " + ", ".join(check.detail for check in checks))
    return passed


def check_expectations(folder: Path, expectations: list[Expectation]) -> bool:
    """Print the result for every requested Nest in the head preparation."""
    record = json.loads((folder / "resident/prepared.json").read_text())
    packages = json.loads((folder / "packages.json").read_text())
    print("Head expectations:")
    passed = True
    for _, group in groupby(expectations, key=lambda item: item.routine):
        first = next(group)
        try:
            routine = _read_routine(record, packages, first)
        except (KeyError, TypeError, ValueError):
            routine = Routine([], [], [])
        for want in (first, *group):
            passed &= _check_nest(record, routine, want)
    return passed
