"""
`scripts/check_standards.py` and its flags, run on temporary repositories.

Each repository has this repository's `pyproject.toml`, so the check uses the
tracked line limit.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = ROOT / "scripts" / "check_standards.py"

# Each source has one violation of one rule.
LONG_COMMENT = "# " + "x" * 79 + "\n"
POSITIONAL_READ = """\
from fparser.two.utils import Base


def inspect(call: Base):
    return call.items[0]
"""
FORTRAN = """\
SOURCE = "\\n".join(["subroutine f(a)", "end subroutine f"])
"""
SUMMARY_HEADER = "rule                          violations  files\n"


class Repository:
    """An empty repository with this repository's settings."""

    def __init__(self, folder: Path):
        self.folder = folder

    def run_git(self, *arguments: str) -> str:
        """Run git in the repository and return what it printed."""
        return subprocess.run(
            ["git", "-C", str(self.folder), *arguments],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def write(self, path: str, text: str | bytes) -> None:
        """Write `text` to the file at `path` in the repository."""
        file = self.folder / path
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            file.write_bytes(text)
        else:
            file.write_text(text)

    def stage(self, path: str, text: str | bytes) -> None:
        """Write `text` to `path` and stage it."""
        self.write(path, text)
        self.run_git("add", path)

    def commit(self) -> str:
        """Commit staged changes and return the commit's id."""
        self.run_git(
            "-c",
            "user.name=Tester",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "Change modules",
        )
        return self.run_git("rev-parse", "HEAD").strip()

    def run_check(
        self, *arguments: str, folder: str = "."
    ) -> subprocess.CompletedProcess[str]:
        """Run the check with `arguments` from `folder` of the repository."""
        return subprocess.run(
            [sys.executable, str(CHECK_SCRIPT), *arguments],
            cwd=self.folder / folder,
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repository:
    """Set up a repository outside any repository this suite runs in."""
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("STANDARDS_BASE", raising=False)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    return Repository(tmp_path)


@pytest.mark.parametrize(
    "arguments",
    [["--bogus"], ["--all", "--bogus"], ["compiler"], ["--su"], ["--al"]],
)
def test_invalid_arguments_exit_2(repository: Repository, arguments: list[str]):
    repository.write("compiler/code.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""


def test_all_reads_working_folder(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/edited.py", "answer = 42\n")
    repository.stage("compiler/deleted.py", "answer = 42\n")
    repository.stage("compiler/tests/old.py", LONG_COMMENT)
    repository.stage(".gitignore", "ignored.py\n")
    base = repository.commit()
    repository.stage("compiler/fixed.py", LONG_COMMENT)
    repository.write("compiler/fixed.py", "answer = 42\n")
    repository.write("compiler/edited.py", "answer = 42\n" + LONG_COMMENT)
    (repository.folder / "compiler/deleted.py").unlink()
    repository.write("compiler/new/untracked.py", LONG_COMMENT)
    repository.write("compiler/ignored.py", LONG_COMMENT)
    repository.write("scripts/outside.py", LONG_COMMENT)
    (repository.folder / "compiler/link.py").symlink_to("../scripts/outside.py")

    # The incremental check reads what is staged, not the working folder.
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/fixed.py:1: wrap at 80 columns\n"

    # `--all` ignores the base of the incremental check.
    monkeypatch.setenv("STANDARDS_BASE", base)
    result = repository.run_check("--all")

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        "compiler/edited.py:2: wrap at 80 columns",
        "compiler/new/untracked.py:1: wrap at 80 columns",
        "compiler/tests/old.py:1: wrap at 80 columns",
    ]


@pytest.mark.parametrize("arguments", [["--summary"], ["--all", "--summary"]])
def test_summary_counts_violations_and_files(
    repository: Repository, arguments: list[str]
):
    repository.stage(
        "compiler/two_rules.py", POSITIONAL_READ + LONG_COMMENT + LONG_COMMENT
    )
    repository.stage("compiler/fortran.py", FORTRAN)
    repository.stage("compiler/tests/long.py", LONG_COMMENT)
    repository.stage("compiler/clean.py", "answer = 42\n")

    result = repository.run_check(*arguments)

    assert result.returncode == 1, result.stderr
    assert result.stdout == (
        SUMMARY_HEADER + "comment and docstring length           3      2\n"
        "positional fparser reads               1      1\n"
        "Fortran built without dedent           1      1\n"
        "total                                  5      3\n"
        "files scanned: 4\n"
    )


FLAGS = [[], ["--summary"], ["--all"], ["--all", "--summary"]]


@pytest.mark.parametrize("arguments", FLAGS)
@pytest.mark.parametrize("modules", [0, 2])
def test_clean_scan_passes(
    repository: Repository, arguments: list[str], modules: int
):
    for number in range(modules):
        repository.stage(f"compiler/clean{number}.py", "answer = 42\n")

    result = repository.run_check(*arguments)

    assert result.returncode == 0, result.stderr
    if "--summary" in arguments:
        assert result.stdout == (
            SUMMARY_HEADER + "comment and docstring length           0      0\n"
            "positional fparser reads               0      0\n"
            "Fortran built without dedent           0      0\n"
            "total                                  0      0\n"
            f"files scanned: {modules}\n"
        )
    else:
        assert result.stdout == ""


@pytest.mark.parametrize("arguments", FLAGS)
def test_unparsable_module_exits_2(
    repository: Repository, arguments: list[str]
):
    repository.stage("compiler/broken.py", "def f(:\n")
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert "compiler/broken.py:1:" in result.stderr
    assert "Traceback" not in result.stderr
    if "--summary" in arguments:
        assert "comment and docstring length           1      1" in (
            result.stdout
        )
    else:
        assert result.stdout == "compiler/long.py:1: wrap at 80 columns\n"


def test_unparsable_previous_text_exits_2(repository: Repository):
    repository.stage("compiler/fixed.py", "def f(:\n")
    repository.commit()
    # The previous text is read only to match findings of the new one.
    repository.stage("compiler/fixed.py", LONG_COMMENT)

    result = repository.run_check()

    assert result.returncode == 2, result.stderr
    assert "compiler/fixed.py" in result.stderr
    assert "Traceback" not in result.stderr


def test_unknown_base_exits_2(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/long.py", LONG_COMMENT)
    monkeypatch.setenv("STANDARDS_BASE", "no-such-revision")

    result = repository.run_check()

    assert result.returncode == 2, result.stderr
    assert "Traceback" not in result.stderr


def test_missing_settings_exit_2(repository: Repository):
    repository.write("compiler/long.py", LONG_COMMENT)
    (repository.folder / "pyproject.toml").unlink()

    result = repository.run_check("--all")

    assert result.returncode == 2, result.stderr
    assert "pyproject.toml" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_check_from_subfolder_reads_whole_repository(
    repository: Repository, arguments: list[str]
):
    repository.stage("compiler/tests/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments, folder="compiler/tests")

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/tests/long.py:1: wrap at 80 columns\n"


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_module_not_utf8_exits_2(repository: Repository, arguments: list[str]):
    repository.stage("compiler/latin.py", "# \xe9\n".encode("latin-1"))
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert "compiler/latin.py" in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == "compiler/long.py:1: wrap at 80 columns\n"


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_links_are_not_modules(repository: Repository, arguments: list[str]):
    repository.write("scripts/outside.py", LONG_COMMENT)
    (repository.folder / "compiler").mkdir()
    (repository.folder / "compiler/link.py").symlink_to("../scripts/outside.py")
    repository.run_git("add", "compiler/link.py")
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments, "--summary")

    assert result.returncode == 1, result.stderr
    assert result.stdout.endswith("files scanned: 1\n")
