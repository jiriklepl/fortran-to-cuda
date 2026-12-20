"""
`scripts/check_rebase.py` and its flags, run on temporary repositories.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_rebase.py"


class Repository:
    """A scratch git repository for exercising `check_rebase.py`."""

    def __init__(self, folder: Path):
        self.folder = folder

    def run_git(self, *arguments: str) -> str:
        """Run git in the repository and return stripped stdout."""
        return subprocess.run(
            ["git", "-C", str(self.folder), *arguments],
            capture_output=True,
            text=True,
            check=True,
            env=read_environment(),
        ).stdout.strip()

    def write(self, path: str, text: str) -> None:
        """Write `text` to `path` inside the repository."""
        file = self.folder / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def commit(self, path: str, text: str, message: str = "Change file") -> str:
        """Write `text` to `path`, commit it, and return commit SHA."""
        self.write(path, text)
        self.run_git("add", path)
        self.run_git("commit", "-q", "-m", message)
        return self.run_git("rev-parse", "HEAD")

    def merge(
        self,
        branch: str,
        *,
        edits: dict[str, str] | None = None,
        message: str | None = None,
    ) -> str:
        """Merge `branch` into current HEAD, optionally applying `edits`."""
        subprocess.run(
            ["git", "-C", str(self.folder), "merge", "--no-commit", branch],
            capture_output=True,
            text=True,
            check=False,
            env=read_environment(),
        )
        for path, text in (edits or {}).items():
            self.write(path, text)
            self.run_git("add", path)
        if message is None:
            self.run_git("commit", "-q", "--no-edit")
        else:
            self.run_git("commit", "-q", "-m", message)
        return self.run_git("rev-parse", "HEAD")

    def run_check(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run `check_rebase.py` with `arguments` in the repository."""
        return subprocess.run(
            [sys.executable, str(SCRIPT), *arguments],
            cwd=self.folder,
            capture_output=True,
            text=True,
            check=False,
            env=read_environment(),
        )


def read_environment() -> dict[str, str]:
    """Return environment without git hook variables or STANDARDS_BASE."""
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_") and name != "STANDARDS_BASE"
    }


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    """Create a repository on `main` with an initial commit."""
    folder = tmp_path / "repo"
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(folder)],
        check=True,
        env=read_environment(),
    )
    repo = Repository(folder)
    repo.run_git("config", "user.name", "Tester")
    repo.run_git("config", "user.email", "test@example.com")
    repo.run_git("config", "commit.gpgsign", "false")
    repo.commit("README.md", "init\n", "Initial commit")
    return repo


@pytest.mark.parametrize(
    "arguments",
    [
        ["--bogus"],
        [],
        ["HEAD", "--ba"],
        ["HEAD", "--ea"],
    ],
)
def test_invalid_arguments_exit_2(repository: Repository, arguments: list[str]):
    result = repository.run_check(*arguments)

    assert result.returncode == 2
    assert result.stderr


def test_unknown_old_tip_exits_2(repository: Repository):
    result = repository.run_check("no-such-ref")

    assert result.returncode == 2
    assert "no-such-ref" in result.stderr


def test_unknown_base_exits_2(repository: Repository):
    head = repository.run_git("rev-parse", "HEAD")

    result = repository.run_check(head, "--base", "no-such-base")

    assert result.returncode == 2
    assert "no-such-base" in result.stderr


def test_unknown_tip_exits_2(repository: Repository):
    head = repository.run_git("rev-parse", "HEAD")

    result = repository.run_check(head, "--tip", "no-such-tip")

    assert result.returncode == 2
    assert "no-such-tip" in result.stderr


def test_unrelated_histories_exit_2(repository: Repository):
    old_tip = repository.run_git("rev-parse", "HEAD")
    repository.run_git("checkout", "-q", "--orphan", "unrelated")
    repository.run_git("rm", "-rfq", ".")
    repository.commit("other.md", "unrelated\n", "Orphan commit")

    result = repository.run_check(old_tip)

    assert result.returncode == 2
    assert "common ancestor" in result.stderr


def build_renamed_key_branch(repo: Repository) -> str:
    """
    Build a branch that merges `main` and renames a key beyond a plain merge.

    Returns the old tip before rebasing.
    """
    repo.commit("compiler/project.py", "def read(entry):\n    return 1\n")
    start = repo.run_git("rev-parse", "HEAD")
    repo.commit(
        "compiler/schema.py", 'KEY = "entry_nests"\n', "Rename schema key"
    )

    repo.run_git("switch", "-q", "-c", "topic", start)
    repo.commit(
        "compiler/project.py",
        'def read(entry):\n    return entry["region"]\n',
        "Read entry region",
    )
    repo.commit("compiler/other.py", "OTHER = 1\n", "Add unrelated file")
    return repo.merge(
        "main",
        edits={
            "compiler/project.py": (
                'def read(entry):\n    return entry["entry_nests"]\n'
            )
        },
        message="Merge main and rename key",
    )


def test_reports_dropped_merge_edit_as_missing(repository: Repository):
    old_tip = build_renamed_key_branch(repository)
    repository.run_git("switch", "-q", "-c", "rebased", "topic")
    repository.run_git("rebase", "-q", "main")
    first_rebased = repository.run_git("rev-parse", "--short", "HEAD~1")

    result = repository.run_check(old_tip)

    assert result.returncode == 1
    assert first_rebased in result.stdout
    assert "Read entry region" in result.stdout
    assert '-    return entry["region"]' in result.stdout
    assert '+    return entry["entry_nests"]' in result.stdout
    assert "missing" in result.stdout.lower()


def test_folded_merge_edit_exits_0_and_names_commit(repository: Repository):
    old_tip = build_renamed_key_branch(repository)
    repository.run_git("switch", "-q", "-c", "rebased", "main")
    first_rebased = repository.commit(
        "compiler/project.py",
        'def read(entry):\n    return entry["entry_nests"]\n',
        "Read entry nests",
    )
    first_short = first_rebased[:7]
    second_rebased = repository.commit(
        "compiler/other.py", "OTHER = 1\n", "Add unrelated file"
    )

    result = repository.run_check(old_tip)

    assert result.returncode == 0, result.stdout
    assert first_short in result.stdout
    assert second_rebased[:7] not in result.stdout
    assert '+    return entry["entry_nests"]' in result.stdout
    assert "missing" not in result.stdout.lower()


def test_hunk_without_matching_commit_belongs_to_tip(repository: Repository):
    repository.commit("app.py", "a = 1\n", "Add app")
    start = repository.run_git("rev-parse", "HEAD")
    repository.commit("main_only.py", "m = 1\n", "Advance main")

    repository.run_git("switch", "-q", "-c", "topic", start)
    repository.commit("topic_only.py", "t = 1\n", "Add topic file")
    old_tip = repository.merge(
        "main",
        edits={"app.py": "a = 1\nextra = 2\n"},
        message="Merge main with extra line",
    )

    repository.run_git("switch", "-q", "-c", "rebased", "main")
    tip = repository.commit("topic_only.py", "t = 1\n", "Add topic file")

    result = repository.run_check(old_tip)

    assert result.returncode == 1
    assert tip[:7] in result.stdout
    assert "+extra = 2" in result.stdout
    assert "missing" in result.stdout.lower()


def test_handles_conflicted_merge(repository: Repository):
    repository.commit("app.py", "value = 0\n", "Add app")
    start = repository.run_git("rev-parse", "HEAD")
    repository.commit("app.py", "value = 10\n", "Change value on main")

    repository.run_git("switch", "-q", "-c", "topic", start)
    repository.commit("app.py", "value = 20\n", "Change value on topic")
    old_tip = repository.merge(
        "main",
        edits={"app.py": "value = 30\n"},
        message="Merge main resolving conflict",
    )

    repository.run_git("switch", "-q", "-c", "rebased", "main")
    missing_tip = repository.commit(
        "app.py", "value = 20\n", "Change value on topic"
    )
    missing_result = repository.run_check(old_tip)

    assert missing_result.returncode == 1
    assert "<<<<<<< " in missing_result.stdout
    assert "+value = 30" in missing_result.stdout
    assert missing_tip[:7] in missing_result.stdout

    repository.run_git("switch", "-q", "-c", "rebased-fixed", "main")
    fixed_tip = repository.commit(
        "app.py", "value = 30\n", "Change value on topic"
    )
    fixed_result = repository.run_check(old_tip)

    assert fixed_result.returncode == 0, fixed_result.stdout
    assert fixed_tip[:7] in fixed_result.stdout
    assert "+value = 30" in fixed_result.stdout
    assert "missing" not in fixed_result.stdout.lower()


def test_checks_non_main_merge_on_stacked_branch(repository: Repository):
    repository.commit("shared.py", "def read(entry):\n    return 0\n")
    start = repository.run_git("rev-parse", "HEAD")

    repository.run_git("switch", "-q", "-c", "parent-branch", start)
    parent_tip = repository.commit("parent.py", "PARENT = 1\n", "Parent work")

    repository.run_git("switch", "-q", "-c", "stacked", start)
    repository.commit(
        "shared.py",
        'def read(entry):\n    return entry["old"]\n',
        "Read old key",
    )
    old_tip = repository.merge(
        "parent-branch",
        edits={"shared.py": 'def read(entry):\n    return entry["new"]\n'},
        message="Merge parent-branch and rename key",
    )

    repository.run_git("switch", "-q", "-c", "rebased", parent_tip)
    first_rebased = repository.commit(
        "shared.py",
        'def read(entry):\n    return entry["old"]\n',
        "Read old key",
    )

    with_base = repository.run_check(old_tip, "--base", "parent-branch")
    with_main = repository.run_check(old_tip)

    for result in (with_base, with_main):
        assert result.returncode == 1
        assert first_rebased[:7] in result.stdout
        assert '-    return entry["old"]' in result.stdout
        assert '+    return entry["new"]' in result.stdout
        assert "missing" in result.stdout.lower()


def test_branch_without_merges_and_matching_tip_prints_nothing(
    repository: Repository,
):
    start = repository.run_git("rev-parse", "HEAD")
    repository.commit("main.py", "MAIN = 1\n", "Advance main")

    repository.run_git("switch", "-q", "-c", "topic", start)
    old_tip = repository.commit("topic.py", "TOPIC = 1\n", "Topic work")
    repository.run_git("rebase", "-q", "main")

    result = repository.run_check(old_tip)

    assert result.returncode == 0
    assert result.stdout == ""


def test_branch_without_merges_reports_only_tip_difference(
    repository: Repository,
):
    start = repository.run_git("rev-parse", "HEAD")
    repository.commit("main.py", "MAIN = 1\n", "Advance main")

    repository.run_git("switch", "-q", "-c", "topic", start)
    old_tip = repository.commit("topic.py", "TOPIC = 1\n", "Topic work")

    repository.run_git("switch", "-q", "-c", "rebased", "main")
    repository.commit("topic.py", "TOPIC = 2\n", "Replayed topic work")

    result = repository.run_check(old_tip)

    assert result.returncode == 0
    assert "Merge " not in result.stdout
    assert "Tip differs" in result.stdout
    assert "-TOPIC = 1" in result.stdout
    assert "+TOPIC = 2" in result.stdout


def test_tip_difference_does_not_fail_when_merge_edits_present(
    repository: Repository,
):
    old_tip = build_renamed_key_branch(repository)
    repository.run_git("switch", "-q", "-c", "rebased", "main")
    repository.commit(
        "compiler/project.py",
        'def read(entry):\n    return entry["entry_nests"]\n',
        "Read entry nests",
    )
    repository.commit("compiler/other.py", "OTHER = 2\n", "Adjusted other file")

    result = repository.run_check(old_tip)

    assert result.returncode == 0, result.stdout
    assert "Tip differs" in result.stdout
    assert "-OTHER = 1" in result.stdout
    assert "+OTHER = 2" in result.stdout
    assert "missing" not in result.stdout.lower()


def seed_settings(repo: Repository) -> None:
    """Include the files that the pre-commit hook reads."""
    for name in ("pyproject.toml", "GLOSSARY.md"):
        shutil.copy(ROOT / name, repo.folder / name)
        repo.run_git("add", name)
    repo.run_git("commit", "-q", "-m", "Add settings and glossary")


def test_each_names_commit_failing_standards_in_export(repository: Repository):
    seed_settings(repository)
    start = repository.run_git("rev-parse", "HEAD")
    repository.commit("README.md", "updated\n", "Advance main")

    repository.run_git("switch", "-q", "-c", "topic", start)
    old_tip = repository.commit("compiler/code.py", "x = 1\n", "Clean commit")

    repository.run_git("switch", "-q", "-c", "rebased", "main")
    long_comment = "# " + "x" * 79 + "\n"
    bad_commit = repository.commit(
        "compiler/code.py", long_comment + "x = 1\n", "Introduce long comment"
    )
    # The new base still lacks this violation, even after the first commit.
    still_bad = repository.commit("README.md", "updated again\n")
    good_tip = repository.commit(
        "compiler/code.py", "x = 1\n", "Fix long comment"
    )
    # Dirty working folder should not hide the committed failure.
    repository.write("compiler/code.py", "x = 2\n")
    repository.run_git("add", "compiler/code.py")
    repository.write("compiler/code.py", "x = 3\n")

    result = repository.run_check(old_tip, "--each")

    assert result.returncode == 1
    assert bad_commit[:7] in result.stdout
    assert "Introduce long comment" in result.stdout
    assert "wrap at 80 columns" in result.stdout
    assert still_bad[:7] in result.stdout
    assert good_tip[:7] not in result.stdout
    assert repository.run_git("show", ":compiler/code.py") == "x = 2"
    assert (repository.folder / "compiler/code.py").read_text() == "x = 3\n"


def test_each_names_all_commits_failing_ruff(repository: Repository):
    seed_settings(repository)
    start = repository.run_git("rev-parse", "HEAD")
    repository.commit("README.md", "updated\n", "Advance main")

    repository.run_git("switch", "-q", "-c", "topic", start)
    old_tip = repository.commit("mod.py", "VALUE = 1\n", "Clean module")

    repository.run_git("switch", "-q", "-c", "rebased", "main")
    lint_bad = repository.commit("mod.py", "import os\nVALUE = 1\n", "Lint bad")
    format_bad = repository.commit("mod.py", "VALUE=1\n", "Format bad")

    result = repository.run_check(old_tip, "--each")

    assert result.returncode == 1
    assert lint_bad[:7] in result.stdout
    assert "ruff check" in result.stdout
    assert format_bad[:7] in result.stdout
    assert "ruff format" in result.stdout


def test_each_runs_only_changed_test_modules(repository: Repository):
    seed_settings(repository)
    repository.commit(
        "compiler/tests/test_untouched.py",
        "def test_always_fails():\n    assert 1 == 2\n",
        "Add failing untouched test",
    )
    repository.commit(
        "compiler/tests/test_touched.py",
        "def test_initial():\n    assert True\n",
        "Add touched test",
    )
    start = repository.run_git("rev-parse", "HEAD")
    repository.commit("README.md", "updated\n", "Advance main")

    repository.run_git("switch", "-q", "-c", "topic", start)
    old_tip = repository.commit(
        "compiler/tests/test_touched.py",
        "def test_pass():\n    assert True\n",
        "Update touched test",
    )

    repository.run_git("switch", "-q", "-c", "rebased-pass", "main")
    repository.commit(
        "compiler/tests/test_touched.py",
        "def test_pass():\n    assert True\n",
        "Update touched test",
    )
    passing = repository.run_check(old_tip, "--each")

    assert passing.returncode == 0, passing.stdout
    assert "test_untouched" not in passing.stdout

    repository.run_git("switch", "-q", "-c", "rebased-fail", "main")
    failing_commit = repository.commit(
        "compiler/tests/test_touched.py",
        "def test_fail():\n    assert 1 == 2\n",
        "Break touched test",
    )
    failing = repository.run_check(old_tip, "--each")

    assert failing.returncode == 1
    assert failing_commit[:7] in failing.stdout
    assert "test_touched" in failing.stdout
    assert "test_untouched" not in failing.stdout


def test_each_requires_glossary_even_when_base_lacks_it(repository: Repository):
    repository.run_git("switch", "-q", "-c", "topic")
    tip = repository.commit("mod.py", "VALUE = 1\n")

    result = repository.run_check(tip, "--each")

    assert result.returncode == 1
    assert tip[:7] in result.stdout
    assert "pre-commit" in result.stdout
    assert "GLOSSARY.md" in result.stdout
