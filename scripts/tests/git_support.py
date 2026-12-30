"""Scratch repositories isolated from the Git hook, and files they hold."""

import contextlib
import os
import subprocess
from pathlib import Path

from scripts.check_standards import read_limit

ROOT = Path(__file__).resolve().parents[2]

# The most columns of a comment or docstring, from this repository's settings.
# The checker reads them from the working folder.
with contextlib.chdir(ROOT):
    COMMENT_WIDTH = read_limit()

# What the standards checker says about a longer line.
WRAP_MESSAGE = f"wrap at {COMMENT_WIDTH} columns"


def write_comment(columns: int) -> str:
    """Write a comment line that fills `columns` columns."""
    return "# ".ljust(columns, "x") + "\n"


# A module of one violation: a comment one column too long.
LONG_COMMENT = write_comment(COMMENT_WIDTH + 1)


def read_environment() -> dict[str, str]:
    """Keep the caller's tools, drop its repository and hook settings."""
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_")
        and name not in {"STANDARDS_BASE", "PYTEST_XDIST_AUTO_NUM_WORKERS"}
    }


class Repository:
    def __init__(self, folder: Path):
        self.folder = folder

    def init(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.run_git("init", "-q", "-b", "main")
        self.set_identity()

    def set_identity(self) -> None:
        """Set the author and turn off signing commits and tags."""
        self.run_git("config", "user.name", "Tester")
        self.run_git("config", "user.email", "test@example.com")
        self.run_git("config", "commit.gpgsign", "false")
        self.run_git("config", "tag.gpgsign", "false")

    def run_git(self, *arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments],
            cwd=self.folder,
            capture_output=True,
            text=True,
            check=True,
            env=read_environment(),
        ).stdout.strip()

    def write(self, path: str, text: str | bytes) -> None:
        file = self.folder / path
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            file.write_bytes(text)
        else:
            file.write_text(text)

    def stage(self, path: str, text: str | bytes) -> None:
        self.write(path, text)
        self.run_git("add", path)

    def commit(self, message: str = "Change modules", **files: str) -> str:
        """Commit staged changes and any named files, leaving other edits."""
        for path, text in files.items():
            self.stage(path, text)
        self.run_git("commit", "-qm", message)
        return self.run_git("rev-parse", "HEAD")

    def commit_file(self, path: str, text: str, message: str = "") -> str:
        return self.commit(message or f"Change {path}", **{path: text})

    def commit_all(self, message: str) -> str:
        self.run_git("add", "--all")
        return self.commit(message)

    def run_script(
        self,
        *command: str | Path,
        folder: str = ".",
        env: dict[str, str] | None = None,
        input: str | None = None,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            cwd=self.folder / folder,
            input=input,
            capture_output=True,
            text=True,
            env=read_environment() | (env or {}),
            timeout=timeout,
        )
