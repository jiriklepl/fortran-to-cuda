"""Git operations shared by checks that compare revisions."""

import io
import os
import subprocess
import tarfile
from collections.abc import Callable
from pathlib import Path


class SetupError(Exception):
    """The check cannot run, for the reason the message gives."""


def run_git(
    root: Path,
    *arguments: str,
    index: Path | None = None,
    check: bool = True,
    errors: str = "strict",
) -> str:
    """Run Git in `root`, on a separate index if given, and return stdout."""
    environment = dict(os.environ)
    if index is not None:
        environment["GIT_INDEX_FILE"] = str(index)

    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        env=environment,
        capture_output=True,
        encoding="utf-8",
        errors=errors,
        check=False,
    )
    if check and result.returncode != 0:
        raise SetupError(
            f"`git {' '.join(arguments)}` failed: {result.stderr.strip()}"
        )
    return result.stdout


def find_root() -> Path:
    """Find the top folder of the repository that holds the working folder."""
    try:
        return Path(run_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    except SetupError:
        raise SetupError("run it from inside a repository") from None


def resolve_commit(root: Path, revision: str) -> str:
    """Return the id of the commit that `revision` names."""
    try:
        return run_git(
            root, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"
        ).strip()
    except SetupError:
        raise SetupError(
            f"this repository has no commit `{revision}`; "
            "fetch it from the remote that has it first"
        ) from None


def export_commit(
    root: Path,
    revision: str,
    folder: Path,
    keep: Callable[[str], bool] | None = None,
    *,
    path: str | None = None,
) -> None:
    """Export a commit or one path in it, optionally filtering member names."""
    command = ["git", "-C", str(root), "archive", "--format=tar", revision]
    if path is not None:
        command.extend(["--", path])

    try:
        archive = subprocess.run(command, capture_output=True, check=False)
        if archive.returncode:
            raise ValueError(archive.stderr.decode().strip())

        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            members = [m for m in tar if keep(m.name)] if keep else None
            tar.extractall(folder, members=members, filter="data")
    except (OSError, ValueError, tarfile.TarError) as error:
        raise SetupError(
            f"could not export {revision} to {folder}: {error}"
        ) from None
