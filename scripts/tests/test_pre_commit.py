"""Exercise the actual pre-commit hook in a temporary repository."""

import shutil
import sys
from pathlib import Path

import pytest

from scripts.tests.git_support import (
    COMMENT_WIDTH,
    LONG_COMMENT,
    ROOT,
    WRAP_MESSAGE,
    Repository,
)

MODULE = "compiler/tests/example.py"


@pytest.fixture(name="repository")
def create_repository(tmp_path: Path) -> Repository:
    """Set up the hook with the same Python and settings as this suite."""
    repo = Repository(tmp_path)
    repo.init()
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    repo.stage("GLOSSARY.md", (ROOT / "GLOSSARY.md").read_text())
    (tmp_path / "scripts").symlink_to(ROOT / "scripts")
    (tmp_path / ".venv").symlink_to(sys.prefix)
    return repo


@pytest.mark.parametrize("length", [COMMENT_WIDTH, COMMENT_WIDTH + 1])
def test_comments_and_docstrings_wrap_at_limit(
    repository: Repository, length: int
):
    def fill(prefix: str) -> str:
        return prefix.ljust(length, "x") + "\n"

    repository.stage(
        MODULE,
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
    result = repository.run_script("scripts/pre-commit")
    if length == COMMENT_WIDTH:
        assert result.returncode == 0, result.stdout
    else:
        assert result.returncode == 1, result.stdout
        for line in (2, 3, 6, 7):
            assert f"{MODULE}:{line}: {WRAP_MESSAGE}" in result.stdout
        assert f"{MODULE}:9:" not in result.stdout
        assert f"{MODULE}:12:" not in result.stdout


@pytest.mark.parametrize(
    ("check", "source"),
    [
        ("'ruff check .'", "import os\n"),
        ("'ruff format --check .'", "value=1\n"),
        ("'scripts/check_glossary.py GLOSSARY.md'", "value = 1\n"),
        ("coding standards check", "helper_versions = []\n"),
    ],
)
def test_each_check_can_fail_hook(
    repository: Repository, check: str, source: str
):
    repository.stage(MODULE, source)
    if "check_glossary" in check:
        repository.stage("GLOSSARY.md", "# No entries\n")
    result = repository.run_script("scripts/pre-commit")
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stderr.splitlines() == [f"pre-commit: {check} failed."]


def test_moved_violation_fails_hook_until_fix_is_staged(repository: Repository):
    repository.stage(MODULE, LONG_COMMENT + "answer = 42\n")
    repository.commit()
    repository.stage(MODULE, "answer = 42\n" + LONG_COMMENT)
    repository.write(MODULE, "answer = 42\n")

    result = repository.run_script("scripts/pre-commit")
    assert result.returncode == 1, result.stdout
    assert f"{MODULE}:2: {WRAP_MESSAGE}" in result.stdout

    repository.stage(MODULE, "answer = 42\n")
    repository.write(MODULE, "answer = 42\n" + LONG_COMMENT)
    result = repository.run_script("scripts/pre-commit")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("folder", ["compiler/tests", "containers/tests"])
def test_hook_reports_first_entries_in_staged_listings(
    repository: Repository, folder: str
):
    module = f"{folder}/nested/support.py"
    unsafe = """\
import os


def pick(path):
    next(path.glob("*.f90"))
    os.listdir(path)[0]
    list(path.iterdir())[0]
"""
    safe = """\
def pick(path):
    (only,) = path.glob("*.f90")
    return only, sorted(path.glob("*.f90"))[0]
"""
    repository.stage(module, unsafe)
    repository.write(module, safe)
    result = repository.run_script("scripts/pre-commit")

    assert result.returncode == 1, result.stdout + result.stderr
    correction = "unpack a single match or sort the directory listing"
    for line in (5, 6, 7):
        assert f"{module}:{line}: {correction}" in result.stdout

    repository.stage(module, safe)
    repository.write(module, unsafe)

    # An invalid pytest option would fail the hook if it ran pytest.
    result = repository.run_script(
        "scripts/pre-commit", env={"PYTEST_ADDOPTS": "--unexpected-pytest"}
    )
    assert result.returncode == 0, result.stdout + result.stderr
