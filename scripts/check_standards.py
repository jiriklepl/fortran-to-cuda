"""
Report violations of CODING_STANDARDS.md in compiler modules, scripts and tests.

Without flags, report the new findings of staged modules.
"""

import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import tokenize
import tomllib
import traceback
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial
from pathlib import Path
from typing import NamedTuple

if __package__:
    from . import check_glossary
else:
    import check_glossary

TEST_DIRS = ("compiler/tests/", "scripts/tests/", "containers/tests/")
PROSE_DIRS = ("compiler/", "scripts/")

# Git's `*` also matches `/`, so scripts/*.py covers scripts/tests/.
MODULES = tuple(path + "*.py" for path in (*PROSE_DIRS, "containers/tests/"))

# Git's mode of a symbolic link.
# A link is not a module, as Git stores only its target's path.
LINK = "120000"

# The exit status when the check cannot run or cannot read a module.
FAILURE = 2

# The rules, in the order the summary lists them.
LENGTH = "comment and docstring length"
READS = "positional fparser reads"
DEDENT = "Fortran built without dedent"
GLOSSARY = "glossary terms"
ARTICLES = "articles in test names"
RULES = (LENGTH, READS, DEDENT, GLOSSARY, ARTICLES)


@cache
def read_limit() -> int:
    """Read the length limit of comments and docstrings from Ruff's settings."""
    settings = tomllib.loads(Path("pyproject.toml").read_text())
    return settings["tool"]["ruff"]["lint"]["pycodestyle"]["max-doc-length"]


class Finding(NamedTuple):
    line: int
    correction: str
    # The offending line of prose or the expression without line numbers.
    evidence: str

    # One of RULES.
    rule: str

    def make_key(self) -> tuple[str, str]:
        """Match a finding wherever it moved in the module."""
        return self.correction, self.evidence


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
    reported.update(
        number
        for number, line in enumerate(source.split("\n"), 1)
        if len(line) > read_limit()
    )
    if not reported:
        return set()

    # W505 also reports standalone strings that are not docstrings.
    prose = {
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    }
    for doc in iter_docstrings(tree):
        prose.update(range(doc.lineno, (doc.end_lineno or doc.lineno) + 1))
    return reported & prose


def iter_docstrings(tree: ast.Module) -> Iterator[ast.expr]:
    """Yield the string expressions Python uses as docstrings."""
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
            assert isinstance(doc, ast.Expr)
            yield doc.value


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


def get_fields(argument: ast.arg, base_names: set[str]) -> dict[int, str]:
    """Recognize the compiler's call and entity parameters typed as Base."""
    kind = name_of(argument.annotation)
    if kind in base_names:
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
    node: ast.AST,
    known: dict[str, dict[int, str]],
    owner: str,
    base_names: set[str],
) -> Iterator[Finding]:
    """Suggest getters only within the scope that identifies the node."""
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        owner = node.name
        args = node.args
        known = {
            arg.arg: get_fields(arg, base_names)
            for arg in args.posonlyargs + args.args + args.kwonlyargs
        }
    elif isinstance(
        node,
        ast.For | ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    ):
        loops = [node] if isinstance(node, ast.For) else node.generators
        for loop in loops:
            if isinstance(loop.target, ast.Name):
                known = known | {loop.target.id: get_loop_fields(loop.iter)}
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
                yield Finding(
                    node.lineno,
                    f"use {getter}({name})",
                    ast.dump(node),
                    READS,
                )
    for child in ast.iter_child_nodes(node):
        yield from find_reads(child, known, owner, base_names)


# Require matching statements at the start and end of a unit.
FORTRAN = re.compile(
    r"^[ \t]*(?:(?:pure|recursive|elemental|"
    r"(?:real|integer|logical)(?:\([^()\n]+\))?)[ \t]+)*"
    r"(?P<unit>subroutine|function|program|module)[ \t]+(?P<name>\w+)"
    r"[ \t]*(?:\(|!|$).*?^[ \t]*end[ \t]*(?P=unit)"
    r"(?:[ \t]+(?P<end_name>\w+))?[ \t]*(?:!|$)",
    re.MULTILINE | re.DOTALL,
)


def contains_fortran(text: str) -> bool:
    """Distinguish source from messages such as Program failed / End program."""
    for match in FORTRAN.finditer(text.lower()):
        if match["end_name"]:
            if match["name"] == match["end_name"]:
                return True
        elif match["unit"] in {"subroutine", "function"} or "::" in match[0]:
            return True
    return False


def read_text(node: ast.expr) -> str:
    """Keep literal text and stand in for interpolated names."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(read_text(part) for part in node.values)
    return "_"


def find_fortran(node: ast.AST) -> Iterator[Finding]:
    """Look for complete units in literals, f-strings and newline joins."""
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        # A docstring can show an example of a Fortran routine.
        return
    if isinstance(node, ast.Call) and name_of(node.func) == "dedent":
        return

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and read_text(node.func.value) == "\n"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.List | ast.Tuple)
    ):
        text = "\n".join(read_text(part) for part in node.args[0].elts)
    elif isinstance(node, ast.Constant | ast.JoinedStr):
        text = read_text(node)
    else:
        for child in ast.iter_child_nodes(node):
            yield from find_fortran(child)
        return
    if contains_fortran(text):
        yield Finding(
            node.lineno,
            'use a multiline dedent(f"""...""") string',
            ast.dump(node),
            DEDENT,
        )


class Vocabulary(NamedTuple):
    """Match phrases with their preferred terms, longest first."""

    avoided: re.Pattern[str]
    preferred: re.Pattern[str]
    replacements: dict[str, str]


def read_vocabulary(
    *, whole_folder: bool, commit: str | None
) -> Vocabulary | None:
    """Read the glossary from the same snapshot as the compiler modules."""
    # Older commits checked during a rebase may predate the glossary.
    path = "GLOSSARY.md"
    if whole_folder:
        if not Path(path).exists():
            return None
        source = Path(path).read_text()
    else:
        listed = (
            run_git("ls-tree", commit, "--", path)
            if commit
            else run_git("ls-files", "--", path)
        )
        if not listed:
            return None
        source = read_git("show", f"{commit or ''}:{path}").decode()

    text = check_glossary.blank_code(source)
    entries = check_glossary.read_entries(text)
    replacements = {}
    qualified = set()
    for item in check_glossary.read_avoided_words(text, entries):
        word = item.word.lower()
        for form in (word, check_glossary.pluralize(word)):
            if item.has_note:
                qualified.add(form)
            replacements.setdefault(form, item.term)

    for word in qualified:
        replacements.pop(word, None)

    return Vocabulary(
        compile_phrases(replacements),
        compile_phrases(check_glossary.collect_names(entries)),
        replacements,
    )


def compile_phrases(phrases: dict[str, str]) -> re.Pattern[str]:
    """Match the longest phrase at each word boundary."""
    pattern = "|".join(
        re.escape(phrase).replace(r"\ ", r"\s+")
        for phrase in sorted(phrases, key=len, reverse=True)
    )
    return re.compile(rf"\b(?:{pattern})\b" if pattern else r"(?!)", re.I)


# Match fparser's spelling exactly so procedure_name still gets a finding.
# Fortran examples and prose can use either case.
FORTRAN_PROCEDURE = re.compile(
    r"""
    \bProcedure_(?:Stmt|Designator|(?:Component_|Entity_)?Name(?:_List)?)\b
    | \bType_Bound_Procedure_Part\b
    | (?i:
        \bend\s+procedure\b
        | `procedure\s+\w+(?:\s*,\s*\w+)*`
        | \bprocedure (?:
            -pointers?\b | `*\s+keyword\b
            # procedure(work_i) or procedure(type(vector(3)))
            | \(
            # With a space, distinguish "procedure (caller)" in prose
            # from "procedure (work_i) :: work" and "procedure, pass :: grow".
            | (?:\s+\([^`\n]*?\))? \s*
              (?:,\s*\w+(?:\s*\(\s*\w+\s*\))?\s*)* ::
        )
    )
    """,
    re.VERBOSE,
)


def find_glossary_terms(
    text: str,
    line: int,
    vocabulary: Vocabulary,
    *,
    locations: list[int] | None = None,
) -> Iterator[Finding]:
    """Report each avoided phrase in a name or prose."""
    words = text.replace("_", " ")

    # Keep offsets when a keyword in a preferred term has backticks.
    prose = words.replace("`", " ")

    for match in vocabulary.avoided.finditer(words):
        # "Runtime library" protects "library", but "Embedded helper"
        # does not protect "helper version" in "embedded helper version".
        if any(
            term.start() <= match.start() and match.end() <= term.end()
            for term in vocabulary.preferred.finditer(prose)
        ):
            continue

        phrase = " ".join(match[0].lower().split())

        # re.I also equates dotted İ with i, unlike str.lower.
        term = vocabulary.replacements.get(phrase)
        if term is None:
            continue
        if phrase == "procedure" and any(
            syntax.start() <= match.start() and match.end() <= syntax.end()
            for syntax in FORTRAN_PROCEDURE.finditer(text)
        ):
            continue

        wording = " ".join(text[match.start() : match.end()].split())
        offset = text.count("\n", 0, match.start())
        yield Finding(
            locations[match.start()] if locations else line + offset,
            f'use {term} instead of "{wording}"',
            text.split("\n")[offset],
            GLOSSARY,
        )


def map_literal_lines(token: tokenize.TokenInfo) -> Iterator[int]:
    """Give the source line of each decoded character in a docstring literal."""
    # Split the literal into one literal per physical line before decoding.
    # A backslash can hide a line break, and an escape can introduce one.
    opening = re.match(r"""(?i)[ur]?("{3}|'{3}|'|")""", token.string)
    assert opening is not None
    separate = token.string.replace("\n", f"\n{opening[1]}, {opening[0]}")
    parts = ast.literal_eval(f"({separate},)")
    for line, part in enumerate(parts, token.start[0]):
        yield from [line] * len(part)


def check_vocabulary(
    source: str, tree: ast.Module, vocabulary: Vocabulary
) -> Iterator[Finding]:
    """Check names, consecutive comment lines and docstrings."""
    docs = {(doc.lineno, doc.col_offset): doc for doc in iter_docstrings(tree)}
    doc = None
    locations: list[int] = []
    comments: list[str] = []
    first = 0
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        line, column = token.start
        if comments and (
            line > first + len(comments)
            or token.type
            not in (tokenize.NL, tokenize.COMMENT, tokenize.NEWLINE)
        ):
            yield from find_glossary_terms(
                "\n".join(comments), first, vocabulary
            )
            comments.clear()

        if token.type == tokenize.COMMENT:
            if not comments:
                first = line
            comments.append(token.string[1:])
        elif token.type == tokenize.NAME:
            yield from find_glossary_terms(token.string, line, vocabulary)
        elif token.type == tokenize.STRING:
            # AST columns count UTF-8 bytes, tokenize counts characters.
            if doc is None:
                doc = docs.get((line, len(token.line[:column].encode())))
            if doc is None:
                continue

            # Python joins adjacent literals, even across a comment.
            # Map their decoded characters back to the lines of the literals.
            locations.extend(map_literal_lines(token))
            text = read_text(doc)
            if len(locations) == len(text):
                yield from find_glossary_terms(
                    text, doc.lineno, vocabulary, locations=locations
                )
                doc = None
                locations.clear()


def find_articles(tree: ast.Module) -> Iterator[Finding]:
    """Report each test whose name contains an article as a whole word."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name.startswith("test_")
            and {"a", "an", "the"}.intersection(node.name.split("_"))
        ):
            yield Finding(
                node.lineno, "drop articles from test name", node.name, ARTICLES
            )


def check_source(
    source: str,
    filename: str,
    *,
    path: str | None = None,
    vocabulary: Vocabulary | None = None,
) -> Iterator[Finding]:
    tree = ast.parse(source, filename)
    module = Path(path or filename).as_posix()
    if module.startswith(TEST_DIRS):
        yield from find_articles(tree)

    if module.startswith(PROSE_DIRS):
        lines = source.split("\n")
        for line in sorted(find_long_lines(source, tree)):
            yield Finding(
                line, f"wrap at {read_limit()} columns", lines[line - 1], LENGTH
            )

    if not module.startswith("compiler/"):
        return

    base_names = {
        alias.asname or alias.name
        for statement in tree.body
        if isinstance(statement, ast.ImportFrom)
        and statement.module == "fparser.two.utils"
        for alias in statement.names
        if alias.name == "Base"
    }
    yield from find_reads(tree, {}, "", base_names)
    yield from find_fortran(tree)
    if vocabulary:
        yield from check_vocabulary(source, tree, vocabulary)


def run_git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True)


def read_git(*args: str) -> bytes:
    """Read a file's bytes from Git, to decode as the working folder's are."""
    return subprocess.check_output(["git", *args])


class Change(NamedTuple):
    """A changed module and its blob ids before and after the change."""

    path: str
    before: str
    after: str
    previous_path: str


def list_changes(base: str | None, commit: str | None) -> Iterator[Change]:
    """List each changed module with its before and after blobs."""
    if commit is not None:
        assert base is not None
        revisions = [base, commit]
    else:
        # Git compares the index to HEAD by default, or the empty tree before
        # the first commit.
        # CI checks the whole change against its base instead.
        revisions = ["--cached", *([base] if base else [])]

    changes = run_git(
        "diff",
        "--raw",
        "--no-abbrev",
        "-z",
        "--find-renames",
        "--diff-filter=AMR",
        *revisions,
        "--",
        *MODULES,
    )

    fields = iter(changes.split("\0"))
    for header in fields:
        if not header:
            break
        _, mode, before, after, status = header.split()
        previous_path = next(fields)
        path = next(fields) if status.startswith("R") else previous_path
        if mode != LINK:
            yield Change(path, before, after, previous_path)


class Module(NamedTuple):
    """A module to check, as bytes that may not be UTF-8."""

    path: str
    source: bytes

    # The text whose findings do not count, empty when all findings count.
    previous: bytes
    previous_path: str | None = None


def read_changes(base: str | None, commit: str | None) -> Iterator[Module]:
    """Read each changed module and its previous text from Git."""
    for change in list_changes(base, commit):
        previous = (
            read_git("cat-file", "blob", change.before)
            if change.before.strip("0")
            else b""
        )
        source = read_git("cat-file", "blob", change.after)
        yield Module(change.path, source, previous, change.previous_path)


def read_working_folder() -> Iterator[Module]:
    """Read every module in the working folder that Git does not ignore."""
    listed = run_git(
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        *MODULES,
    )
    for path in sorted(set(listed.split("\0")) - {""}):
        # Git still lists a tracked module deleted from the working folder.
        # It also lists links, see LINK.
        if os.path.isfile(path) and not os.path.islink(path):
            yield Module(path, Path(path).read_bytes(), b"")


def find_new(
    module: Module, vocabulary: Vocabulary | None = None
) -> Iterator[Finding]:
    """Report each finding that has no counterpart in the previous text."""
    current = sorted(
        check_source(module.source.decode(), module.path, vocabulary=vocabulary)
    )
    if not current:
        return

    existing = (
        Counter(
            finding.make_key()
            for finding in check_source(
                module.previous.decode(),
                f"{module.path} (before the change)",
                path=module.previous_path or module.path,
                vocabulary=vocabulary,
            )
        )
        if module.previous
        else Counter()
    )
    for finding in current:
        key = finding.make_key()
        if existing[key]:
            existing[key] -= 1
        else:
            yield finding


def try_find_new(
    module: Module, *, vocabulary: Vocabulary | None
) -> list[Finding] | str:
    """Report new findings, or why a text cannot be read."""
    try:
        return list(find_new(module, vocabulary))
    except SyntaxError as error:
        return f"{error.filename}:{error.lineno}: cannot parse: {error.msg}"
    except UnicodeDecodeError as error:
        return f"{module.path}: not UTF-8: {error.reason}"


def check(
    *,
    whole_folder: bool,
    summary: bool,
    base: str | None = None,
    commit: str | None = None,
) -> int:
    """Report findings and return the exit status."""
    # Git and the settings read paths from the top of the repository.
    os.chdir(run_git("rev-parse", "--show-toplevel").strip())

    modules = list(
        read_working_folder() if whole_folder else read_changes(base, commit)
    )

    vocabulary = read_vocabulary(whole_folder=whole_folder, commit=commit)

    # Threads overlap the Ruff process each module starts.
    with ThreadPoolExecutor() as pool:
        outcomes = list(
            pool.map(partial(try_find_new, vocabulary=vocabulary), modules)
        )

    violations = Counter[str]()
    affected = {rule: set[str]() for rule in RULES}
    scanned = 0
    failed = False
    for module, outcome in zip(modules, outcomes, strict=True):
        if isinstance(outcome, str):
            print(outcome, file=sys.stderr)
            failed = True
            continue

        scanned += 1
        for finding in outcome:
            violations[finding.rule] += 1
            affected[finding.rule].add(module.path)
            if not summary:
                print(f"{module.path}:{finding.line}: {finding.correction}")

    if summary:
        print_summary(violations, affected, scanned)
    if failed:
        return FAILURE
    return 1 if violations else 0


def print_summary(
    violations: Counter[str], affected: dict[str, set[str]], scanned: int
) -> None:
    """Print a table of violations and affected files per rule."""
    width = max(map(len, RULES))
    print(f"{'rule':{width}}  violations  files")
    for rule in RULES:
        print(f"{rule:{width}}  {violations[rule]:10}  {len(affected[rule]):5}")
    total = len(set[str]().union(*affected.values()))
    print(f"{'total':{width}}  {violations.total():10}  {total:5}")
    print(f"files scanned: {scanned}")


def main() -> int:
    """Run the check with the command line's flags."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--all",
        action="store_true",
        help="report every finding in the working folder, not only new ones "
        "in staged changes",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="print the number of violations and files per rule instead of "
        "each finding",
    )
    parser.add_argument(
        "--base",
        metavar="REV",
        help="compare against REV instead of STANDARDS_BASE or HEAD",
    )
    parser.add_argument(
        "--commit",
        metavar="REV",
        help="check committed revision REV instead of staged changes",
    )
    arguments = parser.parse_args()

    if arguments.all and (
        arguments.base is not None or arguments.commit is not None
    ):
        parser.error("--all cannot be used with --base or --commit")
    if arguments.base == "":
        parser.error("--base requires a revision")
    if arguments.commit == "":
        parser.error("--commit requires a revision")

    base = arguments.base or os.environ.get("STANDARDS_BASE") or None
    if arguments.commit is not None and base is None:
        parser.error("--commit requires --base or STANDARDS_BASE")

    try:
        return check(
            whole_folder=arguments.all,
            summary=arguments.summary,
            base=base,
            commit=arguments.commit,
        )
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"check_standards: {error}", file=sys.stderr)
        return FAILURE
    except Exception:
        # A bug in the checker: show where it failed.
        traceback.print_exc()
        return FAILURE


if __name__ == "__main__":
    sys.exit(main())
