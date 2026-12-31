"""
**Saved trees**: a later process loads the tree of an unchanged text instead of
parsing it.
"""

from __future__ import annotations

import copy
import errno
import json
import operator
import os
import pickle
import shutil
import subprocess
import sys
import zlib
from collections.abc import Callable
from pathlib import Path
from textwrap import dedent
from typing import Any, NamedTuple, cast

import pytest
from fparser.common.readfortran import FortranFileReader
from fparser.two.Fortran2003 import Assignment_Stmt
from fparser.two.utils import Base, FortranSyntaxError

from compiler.frontend import saved_trees, syntax
from compiler.frontend.saved_trees import SavedTrees
from compiler.frontend.syntax import (
    list_source_lines,
    parse_fortran,
    parse_fortran_once,
    take_fortran_tree,
    walk_ancestors,
    walk_nodes,
)
from compiler.tests.resident_application_support import require_fortran

ROOT = Path(__file__).resolve().parents[2]

# A text with what a tree keeps beside its statements: a comment, a label, a
# name of a construct, a continued line and a string.
SOURCE = dedent("""\
    module flow
      implicit none
    contains
      ! Halve each value.
      subroutine halve(a, n)
        integer, intent(in) :: n
        real(8), intent(inout) :: a(n)
        integer :: i
        rows: do i = 1, n
          a(i) = a(i) &
            / 2
        end do rows
        print *, 'it''s done'
    10  format (i4)
      end subroutine
    end module
    """)

# Parse the texts given as JSON on standard input, and print as JSON how many
# of them the process parsed and what the trees show.
PARSE = dedent("""\
    import json
    import sys

    from compiler.frontend import syntax

    parsed = []
    run_parser = syntax.run_parser

    def record(*arguments):
        parsed.append(arguments)
        return run_parser(*arguments)

    syntax.run_parser = record
    trees = [syntax.parse_fortran(text) for text in json.load(sys.stdin)]
    shown = [[repr(tree), str(tree)] for tree in trees]
    print(json.dumps({"parsed": len(parsed), "shown": shown}))
    """)


# What turns saved trees off in a process.
OFF = {saved_trees.VARIABLE: "0"}


class Parsed(NamedTuple):
    """What one process did with some texts."""

    # How many texts it parsed itself.
    parsed: int

    # The `repr` and the Fortran text of each tree.
    shown: list[list[str]]


@pytest.fixture(autouse=True, name="cache")
def set_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Save the trees of this test in a folder of its own."""
    monkeypatch.delenv(saved_trees.VARIABLE, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache/ftc/saved-trees"


def parse_in_new_process(
    *texts: str, script: str = PARSE, root: Path = ROOT, off: bool = False
) -> Parsed:
    """Parse texts with the compiler in the folder `root`."""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root), **(OFF if off else {})},
        input=json.dumps(texts),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return Parsed(**json.loads(result.stdout))


def test_second_process_loads_tree_of_unchanged_text():
    first = parse_in_new_process(SOURCE)
    second = parse_in_new_process(SOURCE)
    assert (first.parsed, second.parsed) == (1, 0)
    assert second.shown == first.shown


# What a process runs before it loads the compiler to have another version of
# what the parser runs on.
OTHER_PYTHON = "import platform; platform.python_version = lambda: '3.99.0'\n"
OTHER_FPARSER = dedent("""\
    from importlib import metadata
    read_version = metadata.version
    metadata.version = lambda name: (
        "99.0" if name == "fparser" else read_version(name)
    )
    """)


@pytest.mark.parametrize(
    "change", [OTHER_PYTHON, OTHER_FPARSER], ids=["python", "fparser"]
)
def test_other_version_parses_again(change: str):
    parse_in_new_process(SOURCE)
    assert parse_in_new_process(SOURCE, script=change + PARSE).parsed == 1


def test_other_text_parses_again():
    parse_in_new_process(SOURCE)
    assert parse_in_new_process(SOURCE.replace("/ 2", "/ 3")).parsed == 1


def test_routine_cut_from_module_has_tree_of_its_own():
    # `scale` is the intrinsic in a whole source, and a routine of the module
    # that the routine may be cut from.
    text = dedent("""\
        subroutine step(a)
          real(8), intent(inout) :: a(:)
          a(1) = scale(a(1), 2)
        end subroutine
        """)
    whole, cut = parse_fortran(text), parse_fortran_once(text)

    assert repr(parse_fortran_once(text)) == repr(cut)
    assert repr(take_fortran_tree(text)) == repr(whole)

    # Only a routine of the module can take one argument.
    wrong = text.replace(", 2)", ")")
    parse_fortran_once(wrong)
    with pytest.raises(FortranSyntaxError):
        parse_fortran(wrong)


@pytest.fixture(name="compiler_copy")
def copy_compiler(tmp_path: Path) -> Path:
    """Copy the compiler, so that a test can edit it."""
    root = tmp_path / "copy"
    shutil.copytree(
        ROOT / "compiler",
        root / "compiler",
        ignore=shutil.ignore_patterns("tests", "__pycache__"),
    )
    return root


# Code that an edit adds to the module of the parser.
EDIT = "_EDITED = {'rank', 'block'}\n"


def test_edited_parser_parses_again(compiler_copy: Path):
    parse_in_new_process(SOURCE)

    # A copy of the same parser shares its trees, as another worktree does.
    assert parse_in_new_process(SOURCE, root=compiler_copy).parsed == 0

    with (compiler_copy / "compiler/frontend/syntax.py").open("a") as parser:
        parser.write(EDIT)
    assert parse_in_new_process(SOURCE, root=compiler_copy).parsed == 1


def test_edit_during_process_leaves_its_trees_under_old_parser(
    compiler_copy: Path,
):
    edit = dedent(f"""\
        from compiler.frontend import syntax
        with open({str(compiler_copy / "compiler/frontend/syntax.py")!r}, "a") as parser:
            parser.write({EDIT!r})
        """)
    edited = parse_in_new_process(
        SOURCE, script=edit + PARSE, root=compiler_copy
    )
    assert edited.parsed == 1

    # The process saved the tree of the old parser, which this one is.
    assert parse_in_new_process(SOURCE).parsed == 0
    assert parse_in_new_process(SOURCE, root=compiler_copy).parsed == 1


def test_edit_while_parser_loads_leaves_its_trees_under_old_parser(
    compiler_copy: Path,
):
    # Python has read the module when the module's own imports run.
    edit = dedent(f"""\
        import builtins

        load = builtins.__import__
        parser = {str(compiler_copy / "compiler/frontend/syntax.py")!r}

        def edit_and_load(name, globals=None, *arguments):
            if globals and globals.get("__name__") == "compiler.frontend.syntax":
                builtins.__import__ = load
                with open(parser, "a") as file:
                    file.write({EDIT!r})
            return load(name, globals, *arguments)

        builtins.__import__ = edit_and_load
        """)
    parse_in_new_process(SOURCE, script=edit + PARSE, root=compiler_copy)
    assert parse_in_new_process(SOURCE).parsed == 0
    assert parse_in_new_process(SOURCE, root=compiler_copy).parsed == 1


class Node(NamedTuple):
    """What passes read of a node."""

    kind: type[Base]
    text: str

    # The places in the tree of what the node stands in, from its parent out.
    ancestors: list[int]

    # Its lines in the source, their numbers and its label.
    # None for a construct or a part of a statement.
    lines: list[str] | None
    span: tuple[int, int] | None
    label: int | None


def list_nodes(tree: Base) -> list[Node]:
    """List the nodes of a tree in tree order."""
    nodes = list(walk_nodes(tree))
    places = {id(node): place for place, node in enumerate(nodes)}
    return [
        Node(
            type(node),
            str(node),
            [places[id(ancestor)] for ancestor in walk_ancestors(node)],
            list_source_lines(node) if node.item else None,
            node.item.span if node.item else None,
            getattr(node.item, "label", None),
        )
        for node in nodes
    ]


def test_loaded_tree_equals_parsed_one():
    parsed = parse_fortran_once(SOURCE)
    loaded = parse_fortran_once(SOURCE)
    assert loaded is not parsed
    assert list_nodes(loaded) == list_nodes(parsed)


def test_loaded_tree_leaves_parser_ready_for_nodes():
    # Passes also build nodes without a parse of a source.
    script = PARSE + dedent("""\
        from fparser.two.Fortran2003 import Data_Ref

        assert str(Data_Ref("s%on")) == "s % on"
        """)
    assert parse_in_new_process(SOURCE, script=script).parsed == 1
    assert parse_in_new_process(SOURCE, script=script).parsed == 0


def test_changed_tree_leaves_saved_one():
    tree = take_fortran_tree(SOURCE)
    before = repr(tree)
    tree.content.clear()
    assert repr(take_fortran_tree(SOURCE)) == before


def test_copied_node_shares_parts():
    for tree in (parse_fortran_once(SOURCE), parse_fortran_once(SOURCE)):
        assignment = next(walk_nodes(tree, Assignment_Stmt))
        twin = copy.copy(assignment)
        assert twin is not assignment
        assert vars(twin) == vars(assignment)
        assert all(map(operator.is_, twin.items, assignment.items))


def test_error_of_invalid_text_stays_same(
    cache: Path, monkeypatch: pytest.MonkeyPatch
):
    invalid = "module m\nif if\nend module\n"
    errors = [parse_failing(invalid) for _ in range(2)]
    assert list_files(cache) == []

    monkeypatch.setenv(saved_trees.VARIABLE, "0")
    assert errors == [parse_failing(invalid)] * 2


def parse_failing(text: str) -> str:
    with pytest.raises(FortranSyntaxError) as error:
        parse_fortran_once(text)
    return str(error.value)


def list_files(folder: Path) -> list[Path]:
    """List the files under a folder, by name."""
    return sorted(path for path in folder.rglob("*") if path.is_file())


class Harmful:
    """An object whose pickle runs a function when it is loaded."""

    def __init__(self, function: Callable[..., object], *arguments: object):
        self.call = function, arguments

    def __reduce__(self):
        return self.call


@pytest.mark.parametrize(
    "name", ["os.mkdir", "function of the parser", "file reader"]
)
def test_file_naming_other_function_is_refused(
    name: str, cache: Path, tmp_path: Path
):
    parse_in_new_process(SOURCE)
    made = tmp_path / "made"
    source = tmp_path / "source.f90"
    source.write_text(SOURCE)
    harmful = {
        "os.mkdir": Harmful(os.mkdir, str(made)),
        "function of the parser": Harmful(parse_fortran, SOURCE),
        "file reader": Harmful(FortranFileReader, str(source)),
    }[name]
    (file,) = list_files(cache)
    file.write_bytes(zlib.compress(pickle.dumps(harmful)))

    assert parse_in_new_process(SOURCE).parsed == 1
    assert not made.exists()

    # The parsed tree took the place of the refused file.
    assert parse_in_new_process(SOURCE).parsed == 0


@pytest.mark.parametrize(
    "damaged",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"no tree", id="other"),
        pytest.param(zlib.compress(pickle.dumps(None)), id="no tree"),
        pytest.param(None, id="cut off"),
    ],
)
def test_damaged_file_counts_as_missing(damaged: bytes | None, cache: Path):
    parse_in_new_process(SOURCE)
    (file,) = list_files(cache)
    saved = file.read_bytes()
    file.write_bytes(saved[:-20] if damaged is None else damaged)
    assert parse_in_new_process(SOURCE).parsed == 1
    assert parse_in_new_process(SOURCE).parsed == 0


@pytest.mark.parametrize("mode", [0o777, 0o770])
@pytest.mark.parametrize("inner", [False, True], ids=["outer", "inner"])
def test_folder_others_can_write_is_unused(mode: int, inner: bool, cache: Path):
    parse_in_new_process(SOURCE)
    files = list_files(cache)
    folder = files[0].parent if inner else cache
    folder.chmod(mode)
    assert parse_in_new_process(SOURCE).parsed == 1
    assert list_files(cache) == files

    folder.chmod(0o700)
    assert parse_in_new_process(SOURCE).parsed == 0


def test_folder_of_other_user_is_unused(monkeypatch: pytest.MonkeyPatch):
    first = parse_fortran_once(SOURCE)
    other = os.getuid() + 1
    monkeypatch.setattr(os, "getuid", lambda: other)
    parsed = record_parses(monkeypatch)
    assert repr(parse_fortran_once(SOURCE)) == repr(first)
    assert len(parsed) == 1


def record_parses(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record the parses that this process makes from now on."""
    parsed: list[bool] = []
    run_parser = syntax.run_parser

    def record(open_reader, cut_from_module=False):
        parsed.append(cut_from_module)
        return run_parser(open_reader, cut_from_module)

    monkeypatch.setattr(syntax, "run_parser", record)
    return parsed


@pytest.mark.parametrize("place", ["file", "read-only"])
def test_folder_that_cannot_be_written_never_fails(
    place: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    home = tmp_path / "home"
    if place == "file":
        home.write_text("")
    else:
        home.mkdir(mode=0o500)
    monkeypatch.setenv("XDG_CACHE_HOME", str(home))
    check_every_parse_runs(monkeypatch)


def test_user_without_home_never_fails(monkeypatch: pytest.MonkeyPatch):
    def raise_no_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setattr(Path, "home", raise_no_home)
    check_every_parse_runs(monkeypatch)


def check_every_parse_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed = record_parses(monkeypatch)
    for _ in range(2):
        parse_fortran_once(SOURCE)
    assert len(parsed) == 2


def test_folder_that_cannot_be_changed_still_gives_trees(
    cache: Path, monkeypatch: pytest.MonkeyPatch
):
    parse_fortran_once(SOURCE)
    (file,) = list_files(cache)
    folders = file.parent, cache
    for folder in folders:
        folder.chmod(0o500)

    def refuse(*arguments: object) -> None:
        raise PermissionError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(os, "utime", refuse)
    parsed = record_parses(monkeypatch)
    parse_fortran_once(SOURCE)
    assert parsed == []

    for folder in folders:
        folder.chmod(0o700)


def test_full_disk_never_fails_and_leaves_no_file(cache: Path):
    # The system refuses to make any file longer than this.
    limit = dedent("""\
        import resource
        resource.setrlimit(resource.RLIMIT_FSIZE, (100, 100))
        """)
    limited = parse_in_new_process(SOURCE, script=limit + PARSE)
    assert limited.shown == parse_in_new_process(SOURCE).shown
    assert len(list_files(cache)) == 1


class Deep:
    """An object that nests too deeply to pickle."""

    def __reduce__(self):
        raise RecursionError


def test_tree_that_cannot_be_pickled_is_not_saved(cache: Path):
    tree = parse_fortran_once("end\n")
    files = list_files(cache)
    cast(Any, tree).extra = Deep()
    open_trees().save("end\n", False, tree)
    assert list_files(cache) == files


def open_trees(limit: int = saved_trees.LIMIT) -> SavedTrees:
    """Open the saved trees of a made-up parser."""
    code = compile("", "parser.py", "exec")
    return SavedTrees(syntax.__name__, code, limit)


def test_parsers_differing_in_kind_of_constant_share_no_tree():
    tree = parse_fortran_once("end\n")
    trees = [
        SavedTrees(syntax.__name__, compile(code, "parser.py", "exec"))
        for code in ("x in {1, 2}", "x in (1, 2)")
    ]
    trees[0].save("text", False, tree)
    assert trees[0].load("text", False) is not None
    assert trees[1].load("text", False) is None


def measure(folder: Path) -> int:
    """Measure what the files of a folder take of the disk, as `du` does."""
    return sum(file.stat().st_blocks * 512 for file in list_files(folder))


def test_least_recently_used_trees_leave_when_folder_is_full(cache: Path):
    tree = parse_fortran_once("end\n")
    trees = open_trees()
    texts = [f"text {number}" for number in range(2000)]
    trees.save(texts[0], False, tree)
    size = measure(cache) // 2

    # Each of the folders that share the limit has room for two trees.
    limit = saved_trees.FOLDERS * 2 * size
    small = open_trees(limit)
    for text in texts:
        small.save(text, False, tree)

        # Each use keeps a tree.
        assert small.load(texts[0], False) is not None
    assert limit // 2 < measure(cache) <= limit
    assert small.load(texts[-1], False) is not None
    assert small.load(texts[1], False) is None


def test_tree_larger_than_its_share_is_not_saved(cache: Path):
    tree = parse_fortran_once("end\n")
    files = list_files(cache)
    open_trees(saved_trees.FOLDERS).save("text", False, tree)
    assert list_files(cache) == files


def test_concurrent_writers_stay_within_limit(cache: Path):
    write = dedent("""\
        import sys
        from compiler.frontend.syntax import parse_fortran_once
        from compiler.tests.test_saved_trees import open_trees

        tree = parse_fortran_once("end\\n")
        trees = open_trees(int(sys.argv[1]))
        for number in range(1500):
            # Half of the texts are those of the other writers.
            name = number if number % 2 else f"{sys.argv[2]} {number}"
            trees.save(f"text {name}", False, tree)
            loaded = trees.load(f"text {number - 1}", False)
            assert loaded is None or repr(loaded) == repr(tree)
        """)
    parse_fortran_once("end\n")
    limit = saved_trees.FOLDERS * 3 * measure(cache)
    writers = [
        subprocess.Popen(
            [sys.executable, "-c", write, str(limit), str(writer)],
            env={**os.environ, "PYTHONPATH": str(ROOT)},
        )
        for writer in range(3)
    ]
    assert [writer.wait() for writer in writers] == [0, 0, 0]
    assert 0 < measure(cache) <= limit


def test_preparation_writes_same_files_with_and_without_trees(
    tmp_path: Path, cache: Path
):
    def prepare(**variables: str) -> dict[str, object]:
        # Generated names and texts hold the path of the output.
        output = tmp_path / "output"
        shutil.rmtree(output, ignore_errors=True)
        subprocess.run(
            [
                *(sys.executable, "-m", "compiler.resident"),
                str(ROOT / "benchmarks/cdu/cdu.toml"),
                *("--output", str(output), "--prepare-only"),
                *("--fortran", require_fortran()),
            ],
            cwd=ROOT,
            env={**os.environ, **variables},
            check=True,
        )
        files: dict[str, object] = {
            str(file.relative_to(output)): file.read_bytes()
            for file in list_files(output)
        }

        # The record of the preparation also says how long each step took.
        record = json.loads((output / "resident/prepared.json").read_text())
        del record["seconds"]
        return files | {"resident/prepared.json": record}

    without = prepare(**OFF)
    assert list_files(cache) == []

    new = prepare()
    trees = list_files(cache)
    assert trees

    # The last preparation saves no tree, as it finds all it needs.
    assert prepare() == new == without
    assert list_files(cache) == trees


def test_variable_turns_saved_trees_off(cache: Path):
    assert parse_in_new_process(SOURCE, off=True).parsed == 1
    assert not cache.exists()

    parse_in_new_process(SOURCE)
    assert parse_in_new_process(SOURCE, off=True).parsed == 1
