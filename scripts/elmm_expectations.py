"""Check expectations for source Nests against a resident preparation."""

import json
import re
import tomllib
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


def read_expectations(path: Path) -> list[Expectation]:
    """Read the selected Nests before preparing either side."""
    result = []
    seen = set()
    try:
        tables = tomllib.loads(path.read_text())
        for routine, table in tables.items():
            if not re.fullmatch(rf"{NAME}(?::{NAME})?(?:::{NAME})+", routine):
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
                    raise ValueError(
                        f"{routine} needs a line and a later update line"
                    )
                if (routine, line) in seen:
                    raise ValueError(f"duplicate nest at {routine} line {line}")
                seen.add((routine, line))
                mapped = nest.get("mapped")
                reduction = nest.get("reduction")
                if (
                    not isinstance(mapped, list)
                    or not mapped
                    or not all(
                        isinstance(n, str) and re.fullmatch(NAME, n)
                        for n in mapped
                    )
                    or len(set(mapped)) != len(mapped)
                ):
                    raise ValueError(
                        f"{routine} line {line} needs distinct mapped loop names"
                    )
                if reduction is not None and (
                    not isinstance(reduction, str)
                    or not re.fullmatch(NAME, reduction)
                ):
                    raise ValueError(
                        f"{routine} line {line} needs a reduction name"
                    )
                result.append(
                    Expectation(
                        routine, source, line, update, tuple(mapped), reduction
                    )
                )
        if not result:
            raise ValueError("no expectations")
    except ValueError as error:
        raise SetupError(f"invalid expectations in {path}: {error}") from None
    return result


def _update_line(
    want: Expectation, original: Path, rewritten: Path
) -> int | None:
    """Follow an unchanged assignment into the rewritten source.

    Match repeated statements in source order only when all copies survive,
    including statements in Nests that stayed on the host.
    """
    before = original.read_text().splitlines()
    if want.update > len(before):
        return None
    depth = 0
    for line in before[want.line - 1 : want.update - 1]:
        if re.match(r"(?i)^\s*do\s+\w+\s*=", line):
            depth += 1
        elif re.match(r"(?i)^\s*end\s*do\b", line):
            depth -= 1
        if depth <= 0:
            return None
    statement = before[want.update - 1].strip()
    if not re.match(r"\w+\s*(?:\(.*?\))?\s*=(?![=>])", statement):
        return None

    def occurrences(lines: list[str]) -> list[int]:
        return [
            i for i, line in enumerate(lines, 1) if line.strip() == statement
        ]

    old = occurrences(before)
    new = occurrences(rewritten.read_text().splitlines())
    if len(old) != len(new):
        return None
    return new[old.index(want.update)]


def _schedule(item: dict, index: int) -> list[str] | None:
    """Read the schedule only where each Nest has its own Parallel region."""
    try:
        report = Path(item["directory"]) / "compiler-report.json"
        plan = json.loads(report.read_text())["execution_plan"]
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if not isinstance(plan, str):
        return None
    schedules = re.findall(
        r"^region (\d+): \w+ schedule fastest-first \[([^\]]+)\]", plan, re.M
    )
    spans = item["entry_nests"]["source_loop_spans"]
    if [int(number) for number, _ in schedules] != list(range(len(spans))):
        return None
    return schedules[index][1].lower().split(",")


def _reduction(records: list[dict], want: Expectation) -> tuple[bool, str]:
    """A split and a compiled reduction are independent evidence."""
    here = [
        r
        for r in records
        if r["routine"] == want.routine
        and r.get("line") == want.line
        and Path(r["source"]).name == want.source
    ]
    splits = [r["split"] for r in here if "split" in r]
    reductions = [r for r in here if "variables" in r]
    if not splits and not reductions and not want.reduction:
        return True, "whole"
    details = []
    if len(splits) == 1:
        details.append(f"split [{','.join(splits[0])}]")
    else:
        details.append("missing split" if not splits else "ambiguous split")
    if len(reductions) != 1:
        details.append(
            "missing reduction" if not reductions else "ambiguous reduction"
        )
        details.extend(r["reason"] for r in here if r.get("reason"))
        return False, ", ".join(details)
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
    return ok, ", ".join(details)


class Nest(NamedTuple):
    item: dict
    position: int
    first: int
    last: int


def _names(names: tuple[str, ...] | set[str]) -> str:
    return "[" + ",".join(sorted(names)) + "]"


def _tag(lines: list[str], first: int) -> str | None:
    """Find the marker in the host branch immediately before this update."""
    if first < 5 or lines[first - 2].strip() != "end if":
        return None
    depth = 0
    for i in range(first - 3, -1, -1):
        if re.match(r"\s*end\s*do\b", lines[i]):
            depth += 1
        elif re.match(r"\s*do\s+\w+\s*=", lines[i]):
            depth -= 1
            if depth == 0:
                match = re.fullmatch(
                    r"\s*! (fort_red\d+)_original", lines[i + 1]
                )
                return match[1] if match else None
        if depth <= 0:
            return None
    return None


def _work(
    nests: list[Nest], lines: list[str], update: Nest, want: Expectation
) -> tuple[bool, str]:
    """Check both generated paths from mapped slots to source iterations."""
    missing = (False, "missing or ambiguous reduction plan")
    tag = _tag(lines, update.first)
    if not tag:
        return missing
    slot = tag + "_slot"
    mapped = []
    sequential = set()
    internal = 0
    for nest in nests:
        body = "\n".join(lines[nest.first - 1 : nest.last])
        if not re.match(rf"\s*do {slot} =", body):
            continue
        if _schedule(nest.item, nest.position) != [slot]:
            return missing
        # Both paths have a strided loop. The third loop only combines
        # partial results and supplies no evidence about source iterations.
        if not re.search(rf"do {tag}_t = {slot}, {tag}_(total|used),", body):
            return missing
        internal += 1
        if f"do {tag}_t = {slot}, {tag}_total," not in body:
            continue
        if f"{tag}_o = {tag}_t - 1" not in body:
            return missing
        sequential.update(re.findall(rf"\bdo {tag}_v_(\w+) =", body))
        mapped.append(
            set(
                re.findall(
                    rf"\b{tag}_v_(\w+) = [^\n]*?\b{tag}_o\b[^\n]*?\* {tag}_s\d+\b",
                    body,
                )
            )
        )
    if len(mapped) != 2 or internal != 3:
        return missing
    distributed = mapped[0] & mapped[1] - sequential
    observed = f"reduction mapped {_names(distributed)}, sequential source {_names(sequential)}, internal loops {internal}"
    return mapped[0] == mapped[1] == set(
        want.mapped
    ) and not sequential, observed


def check_expectations(folder: Path, expectations: list[Expectation]) -> bool:
    """Print the result for every requested Nest in the head preparation."""
    record = json.loads((folder / "resident/prepared.json").read_text())
    packages = json.loads((folder / "packages.json").read_text())
    print("Head expectations:")
    passed = True
    for want in expectations:
        sources = [
            Path(s["original"])
            for s in record["sources"]
            if Path(s["original"]).name == want.source
        ]
        entries = [
            item
            for package in packages
            for item in package["entries"]
            if item["entry_nests"]["routine"] == want.routine
        ]
        paths = {Path(item["entry_nests"]["source"]) for item in entries}
        nests = [
            Nest(item, i, first, last)
            for item in entries
            for i, (first, last) in enumerate(
                item["entry_nests"]["source_loop_spans"]
            )
        ]
        matches = []
        lines = []
        if len(sources) == len(paths) == 1:
            path = paths.pop()
            line = _update_line(want, sources[0], path)
            lines = path.read_text().lower().splitlines()
            if line:
                matches = [
                    nest for nest in nests if nest.first <= line <= nest.last
                ]
        mapped = (
            _schedule(matches[0].item, matches[0].position)
            if len(matches) == 1
            else None
        )
        correct, observed = _reduction(record["reductions"], want)
        ok = correct and mapped is not None and set(mapped) == set(want.mapped)
        loops = f"mapped [{','.join(want.mapped)}]"
        update = (
            "missing or ambiguous update plan"
            if mapped is None
            else f"mapped [{','.join(mapped)}]"
        )
        if mapped is not None:
            nest = matches[0]
            body = "\n".join(lines[nest.first - 1 : nest.last])
            iterators = set(re.findall(r"^\s*do\s+(\w+)\s*=", body, re.M))
            ok &= set(mapped) <= iterators
            update += f", sequential source {_names(iterators - set(mapped))}"
        if want.reduction:
            expected = f"split [{want.reduction}], compiled [{want.reduction}], reduction {loops}, update {loops}"
            distributed, detail = (
                _work(nests, lines, matches[0], want)
                if len(matches) == 1
                else (False, "missing reduction plan")
            )
            ok &= distributed
            observed += ", " + detail
            if mapped is not None:
                update = "update " + update
        else:
            expected = "whole, " + loops
        passed &= ok
        status = "PASS" if ok else "FAIL"
        print(f"  {status} {want.routine} ({want.source}:{want.line})")
        print(f"    expected {expected}")
        print(f"    observed {observed}, {update}")
    return passed
