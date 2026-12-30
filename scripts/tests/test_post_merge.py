"""Exercise the actual post-merge hook through Git in a scratch repository."""

import subprocess
from pathlib import Path

import pytest

from scripts.tests.git_support import ROOT, Repository, read_environment

HOOK = "post-merge"


@pytest.fixture(name="repository")
def create_repository(tmp_path: Path) -> Repository:
    """Set up a repository that runs only the post-merge hook."""
    repo = Repository(tmp_path / "main")
    repo.init()
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / HOOK).symlink_to(ROOT / "scripts" / HOOK)
    repo.run_git("config", "core.hooksPath", str(hooks))
    repo.commit(file="first\n")
    return repo


def add_worktree(repo: Repository, name: str) -> Repository:
    """Create a worktree on new branch `name`, in a folder with a space."""
    folder = repo.folder.parent / f"{name} folder"
    repo.run_git("worktree", "add", "-q", "-b", name, str(folder))
    return Repository(folder)


def merge(repo: Repository, *arguments: str) -> list[Path]:
    """Merge with Git and return the folders that the hook names."""
    result = subprocess.run(
        ["git", "merge", "-q", *arguments],
        cwd=repo.folder,
        capture_output=True,
        text=True,
        check=True,
        env=read_environment(),
    )
    start = "  git worktree remove '"
    return [
        Path(line.removeprefix(start).removesuffix("'"))
        for line in (result.stdout + result.stderr).splitlines()
        if line.startswith(start)
    ]


@pytest.mark.parametrize("mode", ["--ff-only", "--no-ff"])
def test_names_worktree_of_merged_branch(repository: Repository, mode: str):
    topic = add_worktree(repository, "topic")
    topic.commit(file="second\n")
    assert merge(repository, mode, "topic") == [topic.folder]
    assert topic.folder.is_dir()


def test_names_worktrees_that_merged_branch_contains(repository: Repository):
    part = add_worktree(repository, "part")
    part.commit(part="part\n")
    topic = add_worktree(repository, "topic")
    assert merge(topic, "part") == [part.folder]

    topic.commit(topic="topic\n")
    assert set(merge(repository, "topic")) == {part.folder, topic.folder}


def test_names_detached_worktree(repository: Repository):
    topic = add_worktree(repository, "topic")
    topic.commit(file="second\n")
    topic.run_git("checkout", "-q", "--detach")
    assert merge(repository, "topic") == [topic.folder]


@pytest.mark.parametrize("state", ["changed", "untracked", "locked", "ahead"])
def test_leaves_out_worktree_in_use(repository: Repository, state: str):
    topic = add_worktree(repository, "topic")
    topic.commit(file="second\n")
    repository.run_git("branch", "merged", "topic")
    match state:
        case "changed":
            topic.write("file", "third\n")
        case "untracked":
            topic.write("other", "new\n")
        case "locked":
            repository.run_git("worktree", "lock", str(topic.folder))
        case "ahead":
            topic.commit(file="third\n")

    assert merge(repository, "merged") == []


def test_leaves_out_worktrees_that_merge_did_not_bring(repository: Repository):
    new = add_worktree(repository, "new")
    topic = add_worktree(repository, "topic")
    topic.commit(file="second\n")
    assert new.folder not in merge(repository, "topic")


def test_leaves_out_merging_and_main_worktrees(repository: Repository):
    topic = add_worktree(repository, "topic")
    repository.commit(file="second\n")
    assert merge(topic, "main") == []


def test_squashed_merge_names_nothing(repository: Repository):
    topic = add_worktree(repository, "topic")
    topic.commit(file="second\n")
    assert merge(repository, "--squash", "topic") == []
