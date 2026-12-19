"""
Compare a rebased branch with the old tip it replaced.

Run it from the repository, with the old tip before the rebase:

python scripts/check_rebase.py <old-tip> [--base <rev>] [--tip <rev>] [--each]

`--base` defaults to `main`, and `--tip` defaults to `HEAD`.
A stacked branch passes its parent branch as `--base`.

It compares two commit ranges:
- old commits: reachable from `<old-tip>` and not from its merge base with
  `--base`;
- rebased commits: reachable from `--tip` and not from its merge base with
  `--base`.

For each merge commit among the old commits (a merge of `main` or any other
branch), it computes the plain merge of its parents with
`git merge-tree --write-tree`, conflict markers included, and diffs that tree
against the merge commit.
Each hunk is matched to the first rebased commit, counting from the base, that
adds any non-marker line the hunk removed in the same file.
If no commit matches a removed line, it matches the first commit that adds all
non-marker lines the hunk added, or else the tip.
A hunk is missing when that file in its target commit lacks the hunk's added
lines.

It also reports any difference between `--tip`'s tree and the plain merge of
`<old-tip>` and the new base.
That comparison is report-only: trees can rightly differ where the base changed
the same lines as the branch.

With `--each`, it exports each rebased commit to a temporary folder and runs
the pre-commit checks with `STANDARDS_BASE` set to the new base, plus pytest on
test modules added or changed by that commit.

When there are no merge hunks, no tip difference, and no failed commit checks,
it prints nothing.
It exits with 0 when the check ran and found no missing edit (and, with
`--each`, no failed commit), with 1 when an edit is missing or a commit fails,
and with 2 when the check cannot run, saying why.
"""

import argparse
import io
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

# The exit status when the check cannot run.
SETUP_FAILURE = 2

SCRIPTS_DIR = Path(__file__).resolve().parent


class SetupError(Exception):
    """The check cannot run, for the reason the message gives."""


class Commit(NamedTuple):
    """A resolved Git commit."""

    sha: str
    short: str
    subject: str


class Hunk(NamedTuple):
    """One unified diff hunk for a file."""

    path: str
    header: str
    lines: tuple[str, ...]
    removed: tuple[str, ...]
    added: tuple[str, ...]


class MergeHunk(NamedTuple):
    """A merge edit hunk matched to its target rebased commit."""

    merge: Commit
    hunk: Hunk
    target: Commit
    missing: bool


class CheckFailure(NamedTuple):
    """One failed check for a rebased commit."""

    name: str
    output: str


class Subcheck(NamedTuple):
    """One command to run on an exported rebased commit."""

    name: str
    command: list[str]
    env: dict[str, str]


class CommitFailure(NamedTuple):
    """A rebased commit and the checks that failed on it."""

    commit: Commit
    failures: tuple[CheckFailure, ...]


def run_git(
    root: Path, *arguments: str, check: bool = True, errors: str = "strict"
) -> str:
    """Run git in `root` and return stdout."""
    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        text=True,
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


def resolve_commit(root: Path, revision: str) -> Commit:
    """Resolve `revision` to a commit SHA, short SHA, and subject."""
    try:
        sha = run_git(
            root, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"
        ).strip()
    except SetupError:
        raise SetupError(f"unknown revision `{revision}`") from None

    short = run_git(root, "rev-parse", "--short", sha).strip()
    subject = run_git(root, "show", "-s", "--format=%s", sha).strip()
    return Commit(sha, short, subject)


def find_merge_base(
    root: Path,
    left: str,
    right: str,
    label_left: str,
    label_right: str,
) -> Commit:
    """Find the merge base of `left` and `right`."""
    try:
        sha = run_git(root, "merge-base", left, right).strip()
    except SetupError:
        raise SetupError(
            f"`{label_left}` and `{label_right}` have no common ancestor"
        ) from None

    return resolve_commit(root, sha)


def list_commits(
    root: Path, revision_range: str, *, merges_only: bool
) -> list[Commit]:
    """List commits in `revision_range`, oldest first."""
    arguments = [
        "rev-list",
        "--reverse",
        "--format=%H%x00%h%x00%s",
        *(["--merges"] if merges_only else []),
        revision_range,
    ]
    commits: list[Commit] = []
    for line in run_git(root, *arguments).splitlines():
        # rev-list --format prints a `commit <sha>` header before each record.
        if "\0" not in line:
            continue

        sha, short, subject = line.split("\0", 2)
        commits.append(Commit(sha, short, subject))
    return commits


def list_parents(root: Path, sha: str) -> list[str]:
    """List parent commit SHAs of `sha`."""
    fields = (
        run_git(root, "rev-list", "--parents", "-n", "1", sha).strip().split()
    )
    return fields[1:]


def compute_merge_tree(
    root: Path, left: str, right: str, *, merge_base: str | None = None
) -> str:
    """Compute plain merge tree of `left` and `right`, conflict markers kept."""
    arguments = [
        "merge-tree",
        "--write-tree",
        "--no-messages",
        *(["--merge-base", merge_base] if merge_base else []),
        left,
        right,
    ]
    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    # Exit code 1 means conflicts, but stdout line 0 still names the tree.
    if result.returncode not in (0, 1) or not result.stdout.strip():
        raise SetupError(
            f"`git {' '.join(arguments)}` failed: {result.stderr.strip()}"
        )

    return result.stdout.splitlines()[0].strip()


def compute_plain_merge(root: Path, parents: list[str]) -> str:
    """Compute plain merge tree across all `parents`."""
    tree = compute_merge_tree(root, parents[0], parents[1])
    for extra_parent in parents[2:]:
        base = run_git(root, "merge-base", parents[0], extra_parent).strip()
        tree = compute_merge_tree(root, tree, extra_parent, merge_base=base)
    return tree


def parse_header_path(prefix: str, line: str) -> str | None:
    """Extract path from a unified diff `--- ` or `+++ ` line."""
    target = line.removeprefix(prefix)
    if target == "/dev/null":
        return None
    if prefix == "--- " and target.startswith("a/"):
        return target[2:]
    if prefix == "+++ " and target.startswith("b/"):
        return target[2:]
    return target


def parse_diff_hunks(diff_text: str) -> list[Hunk]:
    """Parse unified diff text into hunks with removed and added lines."""
    hunks: list[Hunk] = []
    old_path: str | None = None
    new_path: str | None = None
    current_path: str | None = None
    header: str | None = None
    lines: list[str] = []
    removed: list[str] = []
    added: list[str] = []

    def finish_hunk() -> None:
        nonlocal header
        if header is not None and current_path is not None:
            hunks.append(
                Hunk(
                    path=current_path,
                    header=header,
                    lines=tuple(lines),
                    removed=tuple(removed),
                    added=tuple(added),
                )
            )
        header = None
        lines.clear()
        removed.clear()
        added.clear()

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            finish_hunk()
            old_path = None
            new_path = None
            current_path = None
        elif line.startswith("--- ") and header is None:
            old_path = parse_header_path("--- ", line)
        elif line.startswith("+++ ") and header is None:
            new_path = parse_header_path("+++ ", line)
            current_path = new_path or old_path
        elif line.startswith("@@ "):
            finish_hunk()
            header = line
        elif header is not None:
            lines.append(line)
            if line.startswith("-"):
                removed.append(line[1:])
            elif line.startswith("+"):
                added.append(line[1:])

    finish_hunk()
    return hunks


def collect_added_lines(root: Path, commit: Commit) -> dict[str, set[str]]:
    """Collect lines added per file by `commit`."""
    diff_text = run_git(
        root,
        "-c",
        "core.quotepath=false",
        "diff-tree",
        "-p",
        "-m",
        "--first-parent",
        "--root",
        "--no-commit-id",
        "--no-ext-diff",
        "--no-color",
        "--no-renames",
        "-U0",
        commit.sha,
        errors="replace",
    )
    added_by_path: dict[str, set[str]] = {}
    for hunk in parse_diff_hunks(diff_text):
        added_by_path.setdefault(hunk.path, set()).update(hunk.added)
    return added_by_path


def is_conflict_marker(line: str) -> bool:
    """Return True when `line` is a Git conflict marker."""
    return (
        line.startswith(("<<<<<<< ", ">>>>>>> ", "||||||| "))
        or line == "======="
    )


def pick_match_lines(lines: tuple[str, ...]) -> list[str]:
    """Filter conflict markers and prefer non-blank lines for matching."""
    filtered = [line for line in lines if not is_conflict_marker(line)]
    non_blank = [line for line in filtered if line.strip()]
    return non_blank or filtered


def find_target_commit(
    hunk: Hunk,
    rebased_commits: list[Commit],
    tip: Commit,
    commit_added: dict[str, dict[str, set[str]]],
) -> Commit:
    """Match `hunk` to the first rebased commit it belongs to, or to `tip`."""
    removed_keys = pick_match_lines(hunk.removed)
    if removed_keys:
        for commit in rebased_commits:
            added = commit_added[commit.sha].get(hunk.path, set())
            if any(line in added for line in removed_keys):
                return commit

    added_keys = pick_match_lines(hunk.added)
    if added_keys:
        for commit in rebased_commits:
            added = commit_added[commit.sha].get(hunk.path, set())
            if all(line in added for line in added_keys):
                return commit

    return tip


def is_hunk_missing(root: Path, hunk: Hunk, target: Commit) -> bool:
    """Return True when `target`'s file lacks any line added by `hunk`."""
    if not hunk.added:
        return False

    result = subprocess.run(
        ["git", "-C", str(root), "show", f"{target.sha}:{hunk.path}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        return True

    return bool(Counter(hunk.added) - Counter(result.stdout.splitlines()))


def inspect_merges(
    root: Path,
    old_merges: list[Commit],
    rebased_commits: list[Commit],
    tip: Commit,
) -> list[MergeHunk]:
    """Inspect each old merge commit's own edits against rebased commits."""
    if not old_merges:
        return []

    commit_added = {
        commit.sha: collect_added_lines(root, commit)
        for commit in rebased_commits
    }
    merge_hunks: list[MergeHunk] = []
    for merge in old_merges:
        parents = list_parents(root, merge.sha)
        plain_tree = compute_plain_merge(root, parents)
        diff_text = run_git(
            root,
            "-c",
            "core.quotepath=false",
            "diff",
            "--no-ext-diff",
            "--no-color",
            "--no-renames",
            plain_tree,
            merge.sha,
            errors="replace",
        )
        for hunk in parse_diff_hunks(diff_text):
            target = find_target_commit(
                hunk, rebased_commits, tip, commit_added
            )
            missing = is_hunk_missing(root, hunk, target)
            merge_hunks.append(MergeHunk(merge, hunk, target, missing))

    return merge_hunks


def compare_tip(
    root: Path, old_tip: Commit, new_base: Commit, tip: Commit
) -> str:
    """Return diff between plain merge of `old_tip` and `new_base` and `tip`."""
    expected_tree = compute_merge_tree(root, old_tip.sha, new_base.sha)
    return run_git(
        root,
        "-c",
        "core.quotepath=false",
        "diff",
        "--no-ext-diff",
        "--no-color",
        expected_tree,
        tip.sha,
        errors="replace",
    )


def print_merge_report(merge_hunks: list[MergeHunk]) -> None:
    """Print merge hunks with their target commits and any missing edits."""
    for merge, group in groupby(merge_hunks, key=lambda item: item.merge):
        print(f"Merge {merge.short} ({merge.subject}):")
        for item in group:
            status = " [missing]" if item.missing else ""
            target = item.target
            print(
                f"  {item.hunk.path} -> "
                f"{target.short} ({target.subject}){status}"
            )
            print(f"  {item.hunk.header}")
            for line in item.hunk.lines:
                print(f"  {line}")
        print()

    missing_items = [item for item in merge_hunks if item.missing]
    if missing_items:
        print("Missing merge edits:")
        for item in missing_items:
            print(
                f"  {item.hunk.path} in {item.target.short} "
                f"({item.target.subject}), from merge {item.merge.short}"
            )
        print()


def has_file_in_commit(root: Path, sha: str, path: str) -> bool:
    """Return True when `path` exists in commit `sha`."""
    result = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{sha}:{path}"],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def export_commit(root: Path, sha: str, folder: Path) -> None:
    """Export commit `sha` into `folder` using `git archive`."""
    archive = subprocess.run(
        ["git", "-C", str(root), "archive", "--format=tar", sha],
        capture_output=True,
        check=False,
    )
    if archive.returncode != 0:
        raise SetupError(
            f"could not export {sha}: {archive.stderr.decode().strip()}"
        )
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(folder, filter="data")


def list_changed_tests(
    root: Path, commit: Commit, export_dir: Path
) -> list[str]:
    """List test modules added or changed by `commit` that exist in export."""
    output = run_git(
        root,
        "diff-tree",
        "--no-commit-id",
        "--name-only",
        "-r",
        "--root",
        "--diff-filter=AMCR",
        "-z",
        "-m",
        "--first-parent",
        commit.sha,
    )
    tests: list[str] = []
    for path in output.split("\0"):
        if (
            path
            and Path(path).name.startswith("test_")
            and Path(path).suffix == ".py"
            and (export_dir / path).is_file()
        ):
            tests.append(path)
    return sorted(tests)


def run_subcheck(
    name: str,
    command: list[str],
    cwd: Path,
    environment: dict[str, str],
) -> CheckFailure | None:
    """Run one check command and return a failure record if it fails."""
    result = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode == 0:
        return None
    output = (result.stdout + result.stderr).strip()
    return CheckFailure(name, output)


def check_single_commit(
    root: Path,
    git_dir: str,
    new_base: Commit,
    commit: Commit,
    glossary_in_base: bool,
    clean_env: dict[str, str],
) -> CommitFailure | None:
    """Run pre-commit checks and changed tests on an export of `commit`."""
    with tempfile.TemporaryDirectory(prefix="check-rebase.") as temporary:
        export_dir = Path(temporary) / "export"
        index_file = Path(temporary) / "index"
        export_commit(root, commit.sha, export_dir)

        index_env = clean_env | {
            "GIT_DIR": git_dir,
            "GIT_WORK_TREE": str(export_dir),
            "GIT_INDEX_FILE": str(index_file),
        }
        read_tree = subprocess.run(
            ["git", "read-tree", commit.sha],
            env=index_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if read_tree.returncode != 0:
            raise SetupError(
                f"could not read tree for {commit.short}: "
                f"{read_tree.stderr.strip()}"
            )

        standards_env = index_env | {"STANDARDS_BASE": new_base.sha}
        failures: list[CheckFailure] = []

        commands: list[Subcheck] = [
            Subcheck(
                "ruff check .",
                [sys.executable, "-m", "ruff", "check", "."],
                clean_env,
            ),
            Subcheck(
                "ruff format --check .",
                [sys.executable, "-m", "ruff", "format", "--check", "."],
                clean_env,
            ),
        ]

        if (export_dir / "GLOSSARY.md").is_file():
            commands.append(
                Subcheck(
                    "check_glossary.py",
                    [
                        sys.executable,
                        str(SCRIPTS_DIR / "check_glossary.py"),
                        "GLOSSARY.md",
                    ],
                    clean_env,
                )
            )
        elif glossary_in_base:
            failures.append(
                CheckFailure("check_glossary.py", "GLOSSARY.md is missing")
            )

        commands.append(
            Subcheck(
                "check_standards.py",
                [sys.executable, str(SCRIPTS_DIR / "check_standards.py")],
                standards_env,
            )
        )

        changed_tests = list_changed_tests(root, commit, export_dir)
        if changed_tests:
            commands.append(
                Subcheck(
                    "pytest",
                    [sys.executable, "-m", "pytest", "-q", *changed_tests],
                    clean_env,
                )
            )

        for subcheck in commands:
            failure = run_subcheck(
                subcheck.name, subcheck.command, export_dir, subcheck.env
            )
            if failure is not None:
                failures.append(failure)

    if not failures:
        return None
    return CommitFailure(commit, tuple(failures))


def check_each_commit(
    root: Path, new_base: Commit, rebased_commits: list[Commit]
) -> list[CommitFailure]:
    """Run checks on an export of every commit in `rebased_commits`."""
    if not rebased_commits:
        return []

    git_dir = run_git(
        root, "rev-parse", "--path-format=absolute", "--git-dir"
    ).strip()
    glossary_in_base = has_file_in_commit(root, new_base.sha, "GLOSSARY.md")
    clean_env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_") and name != "STANDARDS_BASE"
    }

    failures: list[CommitFailure] = []
    for commit in rebased_commits:
        failure = check_single_commit(
            root, git_dir, new_base, commit, glossary_in_base, clean_env
        )
        if failure is not None:
            failures.append(failure)
    return failures


def print_commit_failures(commit_failures: list[CommitFailure]) -> None:
    """Print each rebased commit whose checks failed and its check output."""
    print("Failed commit checks:")
    for item in commit_failures:
        print(f"  {item.commit.short} ({item.commit.subject}):")
        for failure in item.failures:
            print(f"    {failure.name}:")
            for line in failure.output.splitlines():
                print(f"      {line}")


def check_rebase(
    old_tip_rev: str,
    base_rev: str,
    tip_rev: str,
    *,
    each: bool,
) -> int:
    """Run the rebase check and return the exit status."""
    root = find_root()
    old_tip = resolve_commit(root, old_tip_rev)
    base = resolve_commit(root, base_rev)
    tip = resolve_commit(root, tip_rev)
    old_base = find_merge_base(
        root, old_tip.sha, base.sha, old_tip_rev, base_rev
    )
    new_base = find_merge_base(root, tip.sha, base.sha, tip_rev, base_rev)

    old_merges = list_commits(
        root, f"{old_base.sha}..{old_tip.sha}", merges_only=True
    )
    rebased_commits = list_commits(
        root, f"{new_base.sha}..{tip.sha}", merges_only=False
    )

    merge_hunks = inspect_merges(root, old_merges, rebased_commits, tip)
    if merge_hunks:
        print_merge_report(merge_hunks)

    tip_diff = compare_tip(root, old_tip, new_base, tip)
    if tip_diff:
        print(
            f"Tip differs from plain merge of {old_tip.short} "
            f"and {new_base.short}:"
        )
        print(tip_diff, end="")

    commit_failures = (
        check_each_commit(root, new_base, rebased_commits) if each else []
    )
    if commit_failures:
        if tip_diff:
            print()
        print_commit_failures(commit_failures)

    has_missing = any(item.missing for item in merge_hunks)
    return 1 if has_missing or commit_failures else 0


def main() -> int:
    """Run the check with arguments from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("old_tip", help="branch tip before the rebase")
    parser.add_argument(
        "--base",
        default="main",
        help="base revision to compare against (default: main)",
    )
    parser.add_argument(
        "--tip",
        default="HEAD",
        help="rebased tip revision to check (default: HEAD)",
    )
    parser.add_argument(
        "--each",
        action="store_true",
        help="run pre-commit checks and changed test modules on each commit",
    )
    arguments = parser.parse_args()

    try:
        return check_rebase(
            arguments.old_tip,
            arguments.base,
            arguments.tip,
            each=arguments.each,
        )
    except SetupError as error:
        print(f"check_rebase: {error}", file=sys.stderr)
        return SETUP_FAILURE


if __name__ == "__main__":
    sys.exit(main())
