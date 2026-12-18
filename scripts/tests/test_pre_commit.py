"""Run the pre-commit hook on compiler changes in temporary repositories."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE = "compiler/tests/example.py"


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Set up the hook with the same Python and settings as this suite."""
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("STANDARDS_BASE", raising=False)
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    for name in ("pyproject.toml", "GLOSSARY.md"):
        shutil.copy(ROOT / name, name)
    Path("scripts").symlink_to(ROOT / "scripts")
    Path(".venv").symlink_to(sys.prefix)
    Path(MODULE).parent.mkdir(parents=True)
    return Path(MODULE)


def run_hook(module: Path, source: str) -> subprocess.CompletedProcess[str]:
    """Stage a compiler module and run the hook."""
    module.write_text(source)
    subprocess.run(["git", "add", MODULE], check=True)
    return subprocess.run(
        ["scripts/pre-commit"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


@pytest.mark.parametrize("length", [80, 81])
def test_comments_and_docstrings_wrap_at_80(repository: Path, length: int):
    def fill(prefix: str) -> str:
        return prefix.ljust(length, "x") + "\n"

    result = run_hook(
        repository,
        '"""\n'
        + fill("Words go here ")
        + fill("")
        + '"""\n\n'
        + fill("# ")
        + fill("answer = 42  # ")
        + 'data = """\n'
        + fill("ordinary string data ")
        + '"""\n',
    )
    if length == 80:
        assert result.returncode == 0, result.stdout
    else:
        assert result.returncode == 1, result.stdout
        for line in (2, 3, 6, 7):
            assert f"{MODULE}:{line}: wrap at 80 columns" in result.stdout
        assert f"{MODULE}:9:" not in result.stdout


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
    repository: Path, monkeypatch: pytest.MonkeyPatch
):
    old = "# " + "x" * 79 + "\n"
    repository.write_text(old)
    subprocess.run(["git", "add", MODULE], check=True)
    base = commit()

    moved = "answer = 42\n" + old
    result = run_hook(repository, moved)
    assert result.returncode == 0, result.stdout

    changed = moved + old
    result = run_hook(repository, changed)
    assert result.returncode == 1, result.stdout
    assert f"{MODULE}:3: wrap" in result.stdout
    assert f"{MODULE}:2:" not in result.stdout

    commit()
    monkeypatch.setenv("STANDARDS_BASE", base)
    result = run_hook(repository, changed)
    assert result.returncode == 1, result.stdout
    assert f"{MODULE}:3: wrap" in result.stdout
    assert f"{MODULE}:2:" not in result.stdout
