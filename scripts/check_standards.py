"""Report violations of CODING_STANDARDS.md in staged compiler modules."""

import ast
import io
import json
import os
import subprocess
import sys
import tokenize
from collections import Counter
from collections.abc import Iterator
from typing import NamedTuple


class Finding(NamedTuple):
    line: int
    correction: str


def find_long_lines(source: str, tree: ast.Module) -> set[int]:
    """Run Ruff's W505 and cover trailing comments and its length exceptions."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--select=W505",
            "--output-format=json",
            "--exit-zero",
            "-",
        ],
        input=source,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    reported = {item["location"]["row"] for item in json.loads(result.stdout)}

    # Ruff allows long URLs and single words even in docstrings.
    lines = source.split("\n")
    for node in ast.walk(tree):
        if (
            isinstance(
                node,
                ast.Module
                | ast.ClassDef
                | ast.FunctionDef
                | ast.AsyncFunctionDef,
            )
            and ast.get_docstring(node, clean=False) is not None
        ):
            doc = node.body[0]
            for line in range(doc.lineno, (doc.end_lineno or doc.lineno) + 1):
                if len(lines[line - 1]) > 80:
                    reported.add(line)

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and token.end[1] > 80:
            reported.add(token.start[0])
    return reported


# Only suggest getters that return the field itself.
CALL = {0: "get_designator", 1: "get_argument_list"}
ENTITY = {1: "find_entity_bounds"}
HEADER = {0: "get_header_prefix", 3: "get_header_suffix"}
GETTERS = {
    "Call_Stmt": CALL,
    "Entity_Decl": ENTITY,
    "Subroutine_Stmt": HEADER,
    "Function_Stmt": HEADER,
}


def name_of(node: ast.expr | None) -> str:
    """Read a possibly qualified name such as f2003.Call_Stmt."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def get_fields(argument: ast.arg) -> dict[int, str]:
    """Recognize the compiler's call and entity parameters typed as Base."""
    kind = name_of(argument.annotation)
    if kind == "Base":
        return {"call": CALL, "entity": ENTITY}.get(argument.arg, {})
    return GETTERS.get(kind, {})


def get_loop_fields(values: ast.expr) -> dict[int, str]:
    """Recognize a walk of one node kind or a declaration's entities."""
    if (
        isinstance(values, ast.Call)
        and name_of(values.func) == "walk"
        and len(values.args) == 2
    ):
        return GETTERS.get(name_of(values.args[1]), {})
    if (
        isinstance(values, ast.Attribute)
        and values.attr == "entities"
        and name_of(values.value) == "declaration"
    ):
        return ENTITY
    return {}


def find_reads(
    node: ast.AST, known: dict[str, dict[int, str]], owner: str
) -> Iterator[Finding]:
    """Suggest getters only within the scope that identifies the node."""
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        owner = node.name
        args = node.args
        known = {
            arg.arg: get_fields(arg)
            for arg in args.posonlyargs + args.args + args.kwonlyargs
        }
    elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
        known = known | {node.target.id: get_loop_fields(node.iter)}
    elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        items = node.value
        index = node.slice
        if (
            isinstance(items, ast.Attribute)
            and items.attr == "items"
            and isinstance(items.value, ast.Name)
            and isinstance(index, ast.Constant)
            and type(index.value) is int
        ):
            name = items.value.id
            getter = known.get(name, {}).get(index.value)
            if getter and getter != owner:
                yield Finding(node.lineno, f"use {getter}({name})")
    for child in ast.iter_child_nodes(node):
        yield from find_reads(child, known, owner)


def check_source(source: str) -> Iterator[Finding]:
    tree = ast.parse(source)
    yield from find_reads(tree, {}, "")
    for line in sorted(find_long_lines(source, tree)):
        yield Finding(line, "wrap at 80 columns")


def run_git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True)


def list_changes() -> Iterator[tuple[str, str]]:
    """Pair each staged module with its previous blob, following renames."""
    # Git compares the index to HEAD by default, or the empty tree before
    # the first commit. CI checks the whole change against its base instead.
    base = os.environ.get("STANDARDS_BASE")
    changes = run_git(
        "diff",
        "--cached",
        "--raw",
        "--no-abbrev",
        "-z",
        "--find-renames",
        "--diff-filter=AMR",
        *([base] if base else []),
        "--",
        "compiler/*.py",
    )
    fields = iter(changes.split("\0"))
    for header in fields:
        if not header:
            break
        _, _, before, _, status = header.split()
        if status.startswith("R"):
            next(fields)
        yield next(fields), before


def find_new(source: str, previous: str) -> Iterator[Finding]:
    """Match findings by correction and source line, wherever they moved."""
    old_lines = previous.split("\n")
    existing = (
        Counter(
            (correction, old_lines[line - 1])
            for line, correction in check_source(previous)
        )
        if previous
        else Counter()
    )
    lines = source.split("\n")
    for finding in check_source(source):
        key = finding.correction, lines[finding.line - 1]
        if existing[key]:
            existing[key] -= 1
        else:
            yield finding


def main() -> int:
    status = 0
    for path, before in list_changes():
        previous = (
            run_git("cat-file", "blob", before) if before.strip("0") else ""
        )
        source = run_git("show", f":{path}")
        for line, correction in find_new(source, previous):
            print(f"{path}:{line}: {correction}")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
