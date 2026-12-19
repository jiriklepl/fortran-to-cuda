"""Run the pre-commit hook on compiler changes in temporary repositories."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE = "compiler/tests/example.py"


@pytest.fixture
def module_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Set up the hook with the same Python and settings as this suite."""
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("STANDARDS_BASE", raising=False)
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    for name in ("pyproject.toml", "GLOSSARY.md"):
        shutil.copy(ROOT / name, name)
    subprocess.run(["git", "add", "GLOSSARY.md"], check=True)
    Path("scripts").symlink_to(ROOT / "scripts")
    Path(".venv").symlink_to(sys.prefix)
    Path(MODULE).parent.mkdir(parents=True)
    return Path(MODULE)


def run_hook(module: Path, source: str) -> subprocess.CompletedProcess[str]:
    """Stage a compiler module and run the hook."""
    module.write_text(source)
    subprocess.run(["git", "add", module], check=True)
    return subprocess.run(
        ["scripts/pre-commit"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


@pytest.mark.parametrize("length", [80, 81])
def test_comments_and_docstrings_wrap_at_80(module_path: Path, length: int):
    def fill(prefix: str) -> str:
        return prefix.ljust(length, "x") + "\n"

    result = run_hook(
        module_path,
        '"""\n'
        + fill("Words go here ")
        + fill("")
        + '"""\n\n'
        + fill("# ")
        + fill("answer = 42  # ")
        + 'data = """\n'
        + fill("ordinary string data ")
        + '"""\n'
        + '"""\n'
        + fill("standalone string data ")
        + '"""\n',
    )
    if length == 80:
        assert result.returncode == 0, result.stdout
    else:
        assert result.returncode == 1, result.stdout
        for line in (2, 3, 6, 7):
            assert f"{MODULE}:{line}: wrap at 80 columns" in result.stdout
        assert f"{MODULE}:9:" not in result.stdout
        assert f"{MODULE}:12:" not in result.stdout


def commit() -> str:
    """Commit staged changes without the hook, as a contributor might."""
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Tester",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "Change example",
            "--no-verify",
        ],
        check=True,
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def test_only_new_findings_fail_locally_and_in_ci(
    module_path: Path, monkeypatch: pytest.MonkeyPatch
):
    old = "# " + "x" * 79 + "\n"
    module_path.write_text(old)
    subprocess.run(["git", "add", module_path], check=True)
    base = commit()

    moved = "answer = 42\n" + old
    result = run_hook(module_path, moved)
    assert result.returncode == 0, result.stdout

    changed = moved + old

    def assert_only_new_line_fails():
        result = run_hook(module_path, changed)
        assert result.returncode == 1, result.stdout
        assert f"{MODULE}:3: wrap" in result.stdout
        assert f"{MODULE}:2:" not in result.stdout

    assert_only_new_line_fails()

    commit()
    monkeypatch.setenv("STANDARDS_BASE", base)
    assert_only_new_line_fails()


def test_suggest_getters_for_identifiable_node_fields(module_path: Path):
    result = run_hook(
        module_path,
        """\
from fparser.two.Fortran2003 import Call_Stmt, Function_Stmt
from fparser.two.utils import Base, walk


def inspect(call: Base, entity: Base, statement: Function_Stmt):
    name = call.items[0]
    bounds = entity.items[1]
    suffix = statement.items[3]
    return name, bounds, suffix


def visit(tree, declaration):
    for node in walk(tree, Call_Stmt):
        print(node.items[0])
    for entity in declaration.entities:
        print(entity.items[1])
    print([call.items[0] for call in walk(tree, Call_Stmt)])
    print([entity.items[1] for entity in declaration.entities])
""",
    )
    assert result.returncode == 1, result.stdout
    assert f"{MODULE}:6: use get_designator(call)" in result.stdout
    assert f"{MODULE}:7: use find_entity_bounds(entity)" in result.stdout
    assert f"{MODULE}:8: use get_header_suffix(statement)" in result.stdout
    assert f"{MODULE}:14: use get_designator(node)" in result.stdout
    assert f"{MODULE}:16: use find_entity_bounds(entity)" in result.stdout
    assert f"{MODULE}:17: use get_designator(call)" in result.stdout
    assert f"{MODULE}:18: use find_entity_bounds(entity)" in result.stdout


def test_allow_getters_and_unrelated_reads(module_path: Path):
    result = run_hook(
        module_path,
        """\
from fparser.two.utils import Base


def get_designator(call: Base):
    return call.items[0]


def find_entity_bounds(entity: Base):
    return entity.items[1]


def inspect(call: Base, entity: Base, node: Base):
    print(get_designator(call), find_entity_bounds(entity))
    print(node.items[0], entity.items[2], call.items[1:])


def inspect_other(call: object, entity: object):
    print(call.items[0], entity.items[1])
""",
    )
    assert result.returncode == 0, result.stdout


def test_suggest_dedent_for_multiline_fortran(module_path: Path):
    result = run_hook(
        module_path,
        r'''source = "\n".join(["subroutine entry(a)", "real :: a", "end subroutine entry"])
program = "PROGRAM demo\nprint *, 1\nEND PROGRAM demo"
name = "entry"
routine = f"""
    subroutine {name}(a)
    end subroutine {name}
"""
func = "\n".join(["real(8) function f(x)", "real(8) :: x", "end function f"])
''',
    )
    assert result.returncode == 1, result.stdout
    for line in (1, 2, 4, 8):
        assert f"{MODULE}:{line}: use a multiline dedent(" in result.stdout


def test_allow_dedent_and_ordinary_multiline_text(module_path: Path):
    result = run_hook(
        module_path,
        r'''"""
Example:
subroutine entry(a)
end subroutine entry
"""

from textwrap import dedent

name = "entry"
source = dedent(f"""\
    subroutine {name}(a)
    real :: a
    end subroutine {name}
    """)
fixed = dedent(f"""\
    subroutine entry(a)
    real :: a
    end subroutine entry
    ! {name}
    """)
text = """
An ordinary string about a function.
The end of the function.
"""
message = "\n".join(["subroutine entry(a)", "missing end subroutine"])
error = "\n".join(["Program failed", "missing input", "End program"])
''',
    )
    assert result.returncode == 0, result.stdout


def test_local_base_does_not_identify_a_call(module_path: Path):
    result = run_hook(
        module_path,
        """\
class Base:
    items = (1, 2)


def inspect(call: Base):
    return call.items[0]
""",
    )
    assert result.returncode == 0, result.stdout


def test_replacing_one_routine_with_another_is_a_new_finding(module_path: Path):
    old = '''source = """
subroutine first()
end subroutine first
"""
'''
    module_path.write_text(old)
    subprocess.run(["git", "add", module_path], check=True)
    commit()
    result = run_hook(module_path, old.replace("first", "second"))
    assert result.returncode == 1, result.stdout
    assert f"{MODULE}:1: use a multiline dedent(" in result.stdout


def test_glossary_phrases_in_names(module_path: Path):
    allowed = """\
runtime_libraries = []
cuda_kernel = parameter = version = subheading = 1
example = "procedure"
"""
    clean = run_hook(module_path, allowed)
    assert clean.returncode == 0, clean.stdout

    result = run_hook(
        module_path,
        allowed
        + "\n\nclass ModuleDefinition:\n    helper_VERSIONS: list[str]\n",
    )
    assert result.returncode == 1, result.stdout
    assert (
        f'{MODULE}:7: use Pruned copy instead of "helper_VERSIONS"'
        in result.stdout
    )


class GlossaryExample(NamedTuple):
    source: str
    line: int
    word: str
    term: str


@pytest.mark.parametrize(
    "example",
    [
        GlossaryExample('"""Read\nthe Heading.\n"""\n', 2, "Heading", "Header"),
        GlossaryExample("# Read the headings.\n", 1, "headings", "Header"),
        GlossaryExample("def test_heading(): ...\n", 1, "heading", "Header"),
        GlossaryExample(
            "class ModuleDefinition:\n    procedure: str\n",
            2,
            "procedure",
            "Routine",
        ),
        GlossaryExample(
            "helper_versions = []\n", 1, "helper_versions", "Pruned copy"
        ),
    ],
)
def test_glossary_in_staged_changes_and_ci(
    module_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    example: GlossaryExample,
):
    clean = run_hook(
        module_path, '"""Parallel region, CUDA kernel and Runtime library."""\n'
    )
    assert clean.returncode == 0, clean.stdout
    base = commit()

    expected = f'{MODULE}:{example.line}: use {example.term} instead of "{example.word}"'
    staged = run_hook(module_path, example.source)
    assert staged.returncode == 1, staged.stdout
    assert expected in staged.stdout

    commit()
    monkeypatch.setenv("STANDARDS_BASE", base)
    ci = run_hook(module_path, example.source)
    assert ci.returncode == 1, ci.stdout
    assert expected in ci.stdout


def test_glossary_leaves_other_meanings_to_review(module_path: Path):
    result = run_hook(
        module_path,
        '''"""Link the shared library and check the numerical requirements."""

# Find the place to edit each piece of the constant expression.
library = "shared"
''',
    )
    assert result.returncode == 0, result.stdout
