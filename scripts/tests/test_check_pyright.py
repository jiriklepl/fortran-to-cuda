"""
`scripts/check_pyright.py`, run on small temporary repositories.

Each repository has this repository's `pyproject.toml`, so the check runs the
pinned pyright with the tracked settings, from this suite's Python.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = ROOT / "scripts" / "check_pyright.py"

# The tests that compare two revisions run pyright.
needs_pyright = pytest.mark.skipif(
    importlib.util.find_spec("pyright") is None,
    reason="needs pyright, from `pip install --group typing`",
)

# A function whose result is not the type it declares.
WRONG_RESULT = """\
def find_count() -> int:
    return "many"
"""


class Repository:
    """A repository with this repository's settings and one commit."""

    def __init__(self, folder: Path):
        self.folder = folder

    def run_git(self, *arguments: str) -> str:
        """Run git in the repository and return what it printed."""
        return subprocess.run(
            ["git", "-C", str(self.folder), *arguments],
            capture_output=True,
            text=True,
            check=True,
            env=read_environment(),
        ).stdout.strip()

    def write(self, path: str, text: str) -> None:
        """Write `text` to the file at `path` in the repository."""
        file = self.folder / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(dedent(text))

    def commit(self, message: str) -> str:
        """Commit every file and return the commit's id."""
        self.run_git("add", "--all")
        self.run_git("commit", "-q", "-m", message)
        return self.run_git("rev-parse", "HEAD")

    def find_short_id(self, revision: str) -> str:
        """Find the short id of the commit that `revision` names."""
        return self.run_git("rev-parse", "--short", revision)

    def run_check(
        self, *arguments: str, python: str = sys.executable
    ) -> subprocess.CompletedProcess[str]:
        """Run the check with `arguments`, such as a base, using `python`."""
        return subprocess.run(
            [python, str(CHECK_SCRIPT), *arguments],
            cwd=self.folder,
            capture_output=True,
            text=True,
            check=False,
            env=read_environment(),
        )


def read_environment() -> dict[str, str]:
    """
    Read this process's environment without git's variables.

    The suite may run inside the pre-push hook, where GIT_DIR names another
    repository.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_")
    }


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    """A repository whose `compiler/code.py` returns a wrong result."""
    folder = tmp_path / "repository"
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(folder)],
        check=True,
        env=read_environment(),
    )

    repository = Repository(folder)
    repository.run_git("config", "user.name", "Test")
    repository.run_git("config", "user.email", "test@example.com")
    repository.run_git("config", "commit.gpgsign", "false")
    shutil.copy(ROOT / "pyproject.toml", folder / "pyproject.toml")
    shutil.copytree(ROOT / "typings", folder / "typings")
    repository.write("compiler/__init__.py", "")
    repository.write("compiler/code.py", WRONG_RESULT)
    repository.commit("base")
    return repository


@needs_pyright
def test_unchanged_error_passes(repository):
    repository.write(
        "compiler/code.py",
        """\
        def find_count() -> int:
            return "many"


        def find_name() -> str:
            return "name"
        """,
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "compiler/code.py:2:12" in result.stdout
    short_id = repository.find_short_id("HEAD")
    assert (
        f"New errors since merge base with HEAD ({short_id}): 0;"
        in result.stdout
    )


@needs_pyright
def test_moved_error_passes(repository):
    repository.write(
        "compiler/code.py",
        """\
        SIZE = 3


        def find_count() -> int:
            return "many"
        """,
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "compiler/code.py:5:12" in result.stdout


@needs_pyright
def test_fixed_error_passes(repository):
    repository.write(
        "compiler/code.py",
        """\
        def find_count() -> int:
            return 3
        """,
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "existing: 0, fixed: 1," in result.stdout


@needs_pyright
def test_added_error_fails(repository):
    repository.write(
        "compiler/code.py",
        """\
        def find_count() -> int:
            return "many"


        NAME: str = 3
        """,
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.endswith(
        "New errors (1):\n"
        "  compiler/code.py:5:13: "
        'Type "Literal[3]" is not assignable to declared type "str"\n'
        # pyright indents a message's later lines with no-break spaces.
        '    \u00a0\u00a0"Literal[3]" is not assignable to "str" '
        "[reportAssignmentType]\n"
        "\n"
        f"New errors since merge base with HEAD "
        f"({repository.find_short_id('HEAD')}): 1; "
        "existing: 1, fixed: 0, modules checked: 1.\n"
    )


@needs_pyright
def test_error_replacing_fixed_one_fails(repository):
    repository.write(
        "compiler/code.py",
        """\
        def find_count() -> int:
            return 3


        NAME: str = 3
        """,
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "Existing errors" not in result.stdout
    assert "New errors (1):\n  compiler/code.py:5:13:" in result.stdout
    assert "existing: 0, fixed: 1," in result.stdout


@needs_pyright
def test_second_copy_of_error_fails(repository):
    repository.write(
        "compiler/code.py",
        """\
        def find_count() -> int:
            return "many"


        def find_size() -> int:
            return "many"
        """,
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "New errors (1):\n  compiler/code.py:6:12:" in result.stdout


@needs_pyright
def test_error_in_new_module_fails(repository):
    repository.write("compiler/names.py", "NAME: str = 3\n")

    result = repository.run_check("HEAD")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "New errors (1):\n  compiler/names.py:1:13:" in result.stdout


@needs_pyright
def test_renamed_module_keeps_its_errors(repository):
    repository.run_git("mv", "compiler/code.py", "compiler/count.py")

    result = repository.run_check("HEAD")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "compiler/count.py:2:12" in result.stdout


@needs_pyright
def test_unstaged_rename_keeps_its_errors(repository):
    (repository.folder / "compiler/code.py").rename(
        repository.folder / "compiler/count.py"
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "compiler/count.py:2:12" in result.stdout


@needs_pyright
def test_error_in_stub_module_fails(repository):
    repository.write("compiler/shapes.pyi", "SIZE: int\n")
    repository.commit("stub")
    repository.write("compiler/shapes.pyi", 'SIZE: int = "3"\n')

    result = repository.run_check("HEAD")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "New errors (1):\n  compiler/shapes.pyi:1:13:" in result.stdout


@needs_pyright
def test_error_in_importing_module_fails(repository):
    repository.write("compiler/sizes.py", "SIZE: int = 3\n")
    repository.write(
        "compiler/user.py",
        """\
        from compiler.sizes import SIZE

        COUNT: int = SIZE
        """,
    )
    repository.commit("importer")
    repository.write("compiler/sizes.py", 'SIZE: str = "3"\n')

    result = repository.run_check("HEAD")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "New errors (1):\n  compiler/user.py:3:14:" in result.stdout
    assert "modules checked: 2." in result.stdout


@needs_pyright
def test_base_without_settings_reads_same_stubs(repository):
    """
    A base older than the check has no settings and no fparser stubs.

    The stubs type `walk`, and `Name` comes from the installed fparser.
    """
    shutil.rmtree(repository.folder / "typings")
    repository.write("pyproject.toml", '[project]\nname = "old"\n')
    repository.write(
        "compiler/code.py",
        """\
        from fparser.two.Fortran2003 import Name
        from fparser.two.utils import walk


        def find_names() -> int:
            return walk(None, Name)
        """,
    )
    base = repository.commit("before the check")
    shutil.copy(ROOT / "pyproject.toml", repository.folder / "pyproject.toml")
    shutil.copytree(ROOT / "typings", repository.folder / "typings")
    repository.write(
        "compiler/code.py",
        """\
        from fparser.two.Fortran2003 import Name
        from fparser.two.utils import walk

        SIZE = 3


        def find_names() -> int:
            return walk(None, Name)
        """,
    )

    result = repository.run_check(base)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        'compiler/code.py:8:12: Type "list[Name]" is not assignable'
        in result.stdout
    )
    assert "Missing" not in result.stdout


def branch_before_fix(repository: Repository) -> None:
    """
    Branch `feature` off `main`, then fix `main`'s error after it.

    `feature` adds a function to `compiler/code.py` and keeps the error.
    """
    repository.run_git("switch", "-q", "-c", "feature")
    repository.write(
        "compiler/code.py",
        """\
        def find_count() -> int:
            return "many"


        def find_name() -> str:
            return "name"
        """,
    )
    repository.commit("feature")
    repository.run_git("switch", "-q", "main")
    repository.write(
        "compiler/code.py",
        """\
        def find_count() -> int:
            return 3
        """,
    )
    repository.commit("fix")
    repository.run_git("switch", "-q", "feature")


@needs_pyright
def test_fix_on_base_after_branching_is_not_counted(repository):
    branch_before_fix(repository)

    result = repository.run_check("main")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "compiler/code.py:2:12" in result.stdout
    assert "existing: 1, fixed: 0," in result.stdout


@needs_pyright
def test_exact_base_counts_fix_after_branching(repository):
    branch_before_fix(repository)

    result = repository.run_check("--exact", "main")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "New errors (1):\n  compiler/code.py:2:12:" in result.stdout
    assert "New errors since main: 1;" in result.stdout


@needs_pyright
def test_merging_base_moves_merge_base(repository):
    repository.run_git("switch", "-q", "-c", "feature")
    repository.write("compiler/sizes.py", "SIZE: int = 3\n")
    repository.commit("feature")
    repository.run_git("switch", "-q", "main")
    repository.write("compiler/names.py", "NAME: str = 3\n")
    repository.commit("names")
    repository.run_git("switch", "-q", "feature")
    repository.run_git("merge", "-q", "--no-edit", "main")
    repository.write("compiler/names.py", "NAME: str = 3\nSIZE = 3\n")

    result = repository.run_check("main")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "compiler/names.py:1:13" in result.stdout
    assert "existing: 1, fixed: 0," in result.stdout


@needs_pyright
def test_exact_base_needs_no_common_ancestor(repository):
    repository.run_git("switch", "-q", "--orphan", "other")
    shutil.copy(ROOT / "pyproject.toml", repository.folder / "pyproject.toml")
    shutil.copytree(ROOT / "typings", repository.folder / "typings")
    repository.write("compiler/__init__.py", "")
    repository.write("compiler/code.py", WRONG_RESULT)
    repository.commit("other")
    repository.write("compiler/code.py", WRONG_RESULT + "\n\nSIZE = 3\n")

    result = repository.run_check("--exact", "main")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "New errors since main: 0; existing: 1," in result.stdout


@needs_pyright
def test_unchanged_compiler_passes(repository):
    repository.write("README.md", "Words.\n")

    result = repository.run_check("HEAD")

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == (
        "No changed compiler module since merge base with HEAD "
        f"({repository.find_short_id('HEAD')}).\n"
    )


@needs_pyright
def test_exact_base_is_named_as_given(repository):
    repository.write("README.md", "Words.\n")

    result = repository.run_check("--exact", "HEAD")

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == "No changed compiler module since HEAD.\n"


def test_unknown_base_fails_setup(repository):
    result = repository.run_check("no-such-branch")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "this repository has no commit `no-such-branch`" in result.stderr


def test_unborn_head_fails_setup(repository):
    repository.run_git("switch", "-q", "--orphan", "other")

    result = repository.run_check("main")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "HEAD has no commit yet" in result.stderr


def test_unrelated_base_fails_setup(repository):
    repository.run_git("switch", "-q", "--orphan", "other")
    repository.write("README.md", "Words.\n")
    repository.commit("other")

    result = repository.run_check("main")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "`main` and HEAD have no common ancestor" in result.stderr


def test_missing_checker_fails_setup(repository, tmp_path):
    environment = tmp_path / "environment"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(environment)],
        check=True,
    )

    result = repository.run_check(
        "HEAD", python=str(environment / "bin" / "python")
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert "pyright is not installed" in result.stderr
    assert "fparser is not installed" in result.stderr
    assert "--group typing" in result.stderr


def test_missing_dependency_fails_setup(repository):
    pyproject = repository.folder / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text().replace(
            'compiler = ["', 'compiler = ["no-such-package==1.0", "'
        )
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 2
    assert "no-such-package is not installed" in result.stderr


@needs_pyright
def test_other_checker_version_fails_setup(repository):
    pyproject = repository.folder / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text().replace(
            '"pyright[nodejs]==', '"pyright[nodejs]==0.0.1+'
        )
    )

    result = repository.run_check("HEAD")

    assert result.returncode == 2
    assert "but pyproject.toml pins 0.0.1+" in result.stderr
