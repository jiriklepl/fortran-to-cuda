"""
Report open pull requests that share files with the current branch.

Run it from the repository, which needs `gh` and a login:

python scripts/check_open_prs.py
python scripts/check_open_prs.py compiler/lowering.py scripts

The first form compares the branch's commits since it left its base, and tries
a merge with each pull request that shares files.
The second compares files or folders you plan to change, without a merge.

Drafts count, and a rename counts under both its paths.
The current branch's own open pull request is left out. On a detached HEAD, or
when the branch has another name on the remote, pass that name as `--branch`.

The first line gives the result, and the exit status matches it:
- 0, `no overlap`: every pull request was compared, and none shares files;
- 1, `overlap`: every pull request was compared, and some share files;
- 2, `unavailable` or `incomplete`: some or all could not be compared.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

from git_tools import SetupError, find_root, resolve_commit, run_git

NO_OVERLAP = 0
OVERLAP = 1
UNAVAILABLE = 2

# The exit status of `gh` when it needs a login.
GH_NEEDS_LOGIN = 4

# The two forms of an SSH address, such as:
# - ssh://git@github.com:22/owner/project.git
# - git@github.com:owner/project.git
SSH_ADDRESSES = (
    re.compile(r"ssh://([^@/]+@)?(?P<host>[^:/]+)(:\d+)?/(?P<path>.+)"),
    re.compile(r"([^@/]+@)?(?P<host>[^:/]+):(?!//)/?(?P<path>.+)"),
)

# The seconds that all calls to GitHub and the remote may take together.
NETWORK_SECONDS = 60

# The most open pull requests that one run asks for.
PULL_REQUEST_LIMIT = 1000


class SshAddress(NamedTuple):
    """The parts of a remote's SSH address that name a repository."""

    # A server, or an alias for one from the user's SSH settings.
    host: str

    # Such as `owner/project.git`.
    path: str


class PullRequest(NamedTuple):
    """An open pull request, as `gh pr list` describes it."""

    number: int
    title: str
    url: str
    is_draft: bool

    # The branches it would merge into and from, such as `main` and `topic`.
    base: str
    branch: str

    # Whether `branch` is in another repository.
    is_from_fork: bool

    # The commit it would merge.
    head: str

    # GitHub's own count, to notice a file list that it cut short.
    file_count: int


class FileList(NamedTuple):
    """The files of a pull request that GitHub listed."""

    paths: set[str]

    # Less than the number of `paths` when a file was renamed.
    file_count: int


class Merge(NamedTuple):
    """The outcome of a trial merge."""

    is_clean: bool

    # Can be empty for a conflict: Git names no file when it cannot tell which
    # folder a new file belongs in.
    conflicts: list[str]


class Overlap(NamedTuple):
    """A pull request sharing files with the branch."""

    pull_request: PullRequest
    shared: list[str]

    # The merge with the branch, or None when it was not tried.
    merge: Merge | None


class Comparison(NamedTuple):
    """What comparing the pull requests found and what it left open."""

    overlaps: list[Overlap]

    # The numbers of the pull requests not fully compared, by reason.
    unfinished: dict[str, list[int]]


class GitHubRemote:
    """A remote and its GitHub repository, asked within a time limit."""

    def __init__(self, root: Path, remote: str, seconds: float):
        self.root = root
        self.remote = remote
        self.seconds = seconds
        self.deadline = time.monotonic() + seconds

        self.url = run_git(
            root, "remote", "get-url", remote, check=False
        ).strip()

        # The reason leaves out `remote`: a push can name an address there,
        # which can hold a password.
        if not self.url:
            raise SetupError("this repository has no such remote")

        self.url = self.resolve_ssh_alias(self.url)

    def run(
        self, *command: str, seconds: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        """
        Run `command` without prompts.

        It stops at the deadline, or after `seconds` if that is sooner.
        """
        remaining = max(0, self.deadline - time.monotonic())
        if seconds is not None:
            remaining = min(remaining, seconds)

        environment = os.environ | {
            # `gh` reads the repository from the remote's address.
            "GH_REPO": self.url,
            "GH_PROMPT_DISABLED": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "SSH_ASKPASS_REQUIRE": "never",
        }

        try:
            process = subprocess.Popen(
                command,
                cwd=self.root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                # A session of its own has no terminal for `ssh` to ask on.
                # Its process group includes the `ssh` that `git fetch` starts.
                start_new_session=True,
            )
        except FileNotFoundError:
            raise SetupError(f"{command[0]} is not installed") from None
        except PermissionError:
            raise SetupError(f"{command[0]} is not executable") from None

        with process:
            try:
                stdout, stderr = process.communicate(timeout=remaining)
            except BaseException as error:
                os.killpg(process.pid, signal.SIGKILL)
                if isinstance(error, subprocess.TimeoutExpired):
                    raise SetupError(
                        f"no answer within {self.seconds:g} s"
                    ) from None
                raise
        return subprocess.CompletedProcess(
            command, process.returncode, stdout, stderr
        )

    def resolve_ssh_alias(self, address: str) -> str:
        """
        Replace a host alias from the user's SSH settings by the real host.

        `gh` does not know the alias in `git@github-work:owner/project.git`.
        Any other address, or one that `ssh` cannot resolve, stays as it is.
        """
        parts = parse_ssh_address(address)
        if parts is None or parts.host == "github.com":
            return address

        # `ssh -G` prints the settings for a host without connecting to it.
        # A command in those settings can hang, so it gets part of the time.
        try:
            settings = self.run(
                "ssh", "-G", "--", parts.host, seconds=self.seconds / 4
            )
        except SetupError:
            return address

        match = re.search(
            r"^hostname (?P<host>.+)$", settings.stdout, re.MULTILINE
        )
        if settings.returncode != 0 or match is None:
            return address

        # GitHub takes SSH on the HTTPS port under a name of its own.
        host = match["host"]
        if host == "ssh.github.com":
            host = "github.com"
        return f"ssh://{host}/{parts.path}"

    def ask_github(self, *arguments: str) -> Any:
        """
        Run `gh` with `arguments` and return the JSON it prints.

        A failure gives a reason of its own in place of the error output,
        which can also hold hints and upgrade notices.
        """
        result = self.run("gh", *arguments)
        if result.returncode == GH_NEEDS_LOGIN:
            raise SetupError("gh is not logged in; run `gh auth login`")
        if result.returncode != 0:
            answer = re.search(r"HTTP \d{3}", result.stderr)
            if answer:
                raise SetupError(f"GitHub answered with {answer[0]}")
            raise SetupError(
                "gh failed: GitHub is out of reach or gh cannot read "
                "the remote's address"
            )

        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            raise SetupError("gh printed no JSON") from None

    def list_pull_requests(self) -> list[PullRequest]:
        """List the open pull requests into every base."""
        rows = self.ask_github(
            "pr",
            "list",
            "--state",
            "open",
            "--limit",
            str(PULL_REQUEST_LIMIT + 1),
            "--json",
            "number,title,url,isDraft,baseRefName,headRefName,headRefOid,"
            "isCrossRepository,changedFiles",
        )
        if len(rows) > PULL_REQUEST_LIMIT:
            raise SetupError(
                f"more than {PULL_REQUEST_LIMIT} open pull requests"
            )

        return [
            PullRequest(
                number=row["number"],
                title=row["title"],
                url=row["url"],
                is_draft=row["isDraft"],
                base=row["baseRefName"],
                branch=row["headRefName"],
                is_from_fork=row["isCrossRepository"],
                head=row["headRefOid"],
                file_count=row["changedFiles"],
            )
            for row in rows
        ]

    def list_files(self, pull_request: PullRequest) -> FileList:
        """List the files that `pull_request` changes."""
        pages = self.ask_github(
            "api",
            "--paginate",
            "--slurp",
            f"repos/{{owner}}/{{repo}}/pulls/{pull_request.number}/files"
            "?per_page=100",
        )
        files = [file for page in pages for file in page]
        new_paths = {file["filename"] for file in files}
        old_paths = {
            file["previous_filename"]
            for file in files
            if file["status"] == "renamed"
        }
        return FileList(new_paths | old_paths, len(files))

    def fetch(self, refspec: str) -> None:
        """Fetch `refspec`, leaving FETCH_HEAD as it is."""
        result = self.run(
            "git",
            "fetch",
            "--quiet",
            "--no-tags",
            "--no-write-fetch-head",
            self.remote,
            refspec,
        )
        if result.returncode != 0:
            raise SetupError("`git fetch` failed")


def parse_ssh_address(address: str) -> SshAddress | None:
    """Read an SSH address, or return None for any other address."""
    for pattern in SSH_ADDRESSES:
        match = pattern.fullmatch(address)
        if match is not None:
            return SshAddress(match["host"], match["path"])
    return None


def find_default_remote(root: Path) -> str:
    """Find the remote that `gh repo set-default` marked, or else `origin`."""
    marked = run_git(
        root,
        "config",
        "--name-only",
        "--get-regexp",
        r"^remote\..*\.gh-resolved$",
        check=False,
    )
    if not marked:
        return "origin"
    name = marked.splitlines()[0]
    return name.removeprefix("remote.").removesuffix(".gh-resolved")


def resolve_planned_paths(root: Path, paths: list[str]) -> set[str]:
    """Rewrite `paths`, given from the working folder, to start at `root`."""
    planned: set[str] = set()
    for path in paths:
        if not path:
            raise SetupError("a path is empty")
        from_root = os.path.relpath(path, root)
        if from_root.split(os.sep)[0] == os.pardir:
            raise SetupError(f"{path} is outside the repository")
        planned.add(from_root)
    return planned


def list_changed_files(root: Path, base: str, tip: str) -> set[str]:
    """List the paths changed from the merge base of `base` and `tip`."""
    output = run_git(
        root,
        "diff",
        "--no-renames",
        "--name-only",
        "-z",
        f"{base}...{tip}",
        errors="replace",
    )
    return set(output.split("\0")) - {""}


def find_shared(wanted: Collection[str], paths: Collection[str]) -> list[str]:
    """Find the `paths` that are among `wanted` or in a folder among them."""
    return sorted(
        path
        for path in paths
        if path in wanted
        or any(str(folder) in wanted for folder in PurePosixPath(path).parents)
    )


def try_merge(root: Path, head: str, tip: str) -> Merge:
    """Merge `head` and `tip` without touching the working folder."""
    result = subprocess.run(
        [
            "git",
            "merge-tree",
            "--write-tree",
            "--name-only",
            "--no-messages",
            "-z",
            head,
            tip,
        ],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    # 0 is a clean merge, 1 is a conflict and any other status an error.
    if result.returncode not in (0, 1):
        raise SetupError("`git merge-tree` failed")

    _tree, *conflicts = result.stdout.rstrip("\0").split("\0")
    return Merge(result.returncode == 0, conflicts)


def write_overlap(overlap: Overlap) -> str:
    """Write what the report says about one pull request."""
    pull_request = overlap.pull_request
    shares = f"    shares {', '.join(overlap.shared)}"
    if overlap.merge is None:
        shares += "; conflicts not checked"
    elif overlap.merge.is_clean:
        shares += ", merges cleanly"
    elif overlap.merge.conflicts:
        shares += f"\n    conflicts in: {', '.join(overlap.merge.conflicts)}"
    else:
        shares += "\n    conflicts in files that Git does not name"

    draft = " (draft)" if pull_request.is_draft else ""
    return (
        f"#{pull_request.number}{draft} {pull_request.title}\n"
        f"    {pull_request.url}\n"
        f"{shares}"
    )


def compare_pull_requests(
    github: GitHubRemote,
    pull_requests: list[PullRequest],
    wanted: set[str],
    tip: str | None,
) -> Comparison:
    """
    Compare the files of each pull request with the paths `wanted`.

    With the commit `tip`, try its merge with each that shares files.
    """
    overlaps: list[Overlap] = []
    unfinished: defaultdict[str, list[int]] = defaultdict(list)

    for pull_request in pull_requests:
        number = pull_request.number
        try:
            files = github.list_files(pull_request)
        except SetupError as error:
            unfinished[str(error)].append(number)
            continue

        listed, expected = files.file_count, pull_request.file_count
        if listed < expected:
            reason = f"GitHub listed {listed} of {expected} files"
            unfinished[reason].append(number)

        shared = find_shared(wanted, files.paths)
        if not shared:
            continue

        merge = None
        if tip is not None:
            try:
                github.fetch(f"refs/pull/{number}/head")
                merge = try_merge(github.root, pull_request.head, tip)
            except SetupError as error:
                unfinished[str(error)].append(number)
        overlaps.append(Overlap(pull_request, shared, merge))

    return Comparison(overlaps, unfinished)


def write_result(comparison: Comparison, compared: str) -> str:
    """
    Write the first line of the report.

    `compared` names the pull requests, as in `3 open pull requests into main`.
    """
    found = f"{len(comparison.overlaps)} of {compared}"
    if comparison.unfinished:
        reasons = "; ".join(
            f"{', '.join(f'#{number}' for number in numbers)} ({reason})"
            for reason, numbers in comparison.unfinished.items()
        )
        return (
            f"incomplete: found {found} sharing files, "
            f"but could not finish {reasons}"
        )
    if comparison.overlaps:
        return f"overlap: {found} share files"
    return f"no overlap: {found} share files"


def check_open_prs(
    paths: list[str],
    *,
    remote: str | None,
    base: str | None,
    branch: str | None,
    tip: str | None,
    seconds: float,
) -> int:
    """
    Print the report and return the exit status.

    Without `paths`, it compares the changes of the commit `tip` or HEAD.
    """
    root = find_root()
    planned = resolve_planned_paths(root, paths)
    remote = remote or find_default_remote(root)
    if branch is None:
        branch = run_git(root, "branch", "--show-current").strip()

    github = GitHubRemote(root, remote, seconds)
    others: list[PullRequest] = []
    own: list[PullRequest] = []
    for pull_request in github.list_pull_requests():
        is_own = pull_request.branch == branch and not pull_request.is_from_fork
        (own if is_own else others).append(pull_request)

    if base is None:
        base = own[0].base if own else "main"
    pull_requests = [other for other in others if other.base == base]

    if planned:
        comparison = compare_pull_requests(
            github, pull_requests, planned, tip=None
        )
    else:
        tip = resolve_commit(root, tip or "HEAD")
        base_ref = f"refs/remotes/{remote}/{base}"
        github.fetch(f"+refs/heads/{base}:{base_ref}")
        changed = list_changed_files(root, base_ref, tip)
        comparison = compare_pull_requests(github, pull_requests, changed, tip)

    print(
        write_result(
            comparison, f"{len(pull_requests)} open pull requests into {base}"
        )
    )
    for overlap in comparison.overlaps:
        print(write_overlap(overlap))

    if comparison.unfinished:
        return UNAVAILABLE
    return OVERLAP if comparison.overlaps else NO_OVERLAP


def main() -> int:
    """Run the check with arguments from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="files or folders you plan to change "
        "(default: compare the current branch's commits)",
    )
    parser.add_argument(
        "--remote",
        help="remote whose pull requests to read "
        "(default: the one `gh repo set-default` chose, or origin)",
    )
    parser.add_argument(
        "--base",
        help="branch the pull requests merge into "
        "(default: the base of the branch's own pull request, or main)",
    )
    parser.add_argument(
        "--tip",
        help="commit to compare in place of HEAD",
    )
    parser.add_argument(
        "--branch",
        help="branch on the remote whose own pull request is left out "
        "(default: the name of the current branch)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=NETWORK_SECONDS,
        metavar="SECONDS",
        help="time for all network calls together (default: %(default)s)",
    )
    arguments = parser.parse_args()
    if arguments.paths and arguments.tip:
        parser.error("--tip compares a commit, so it takes no paths")

    try:
        return check_open_prs(
            arguments.paths,
            remote=arguments.remote,
            base=arguments.base,
            branch=arguments.branch,
            tip=arguments.tip,
            seconds=arguments.timeout,
        )
    except SetupError as error:
        print(f"unavailable: {error}")
        return UNAVAILABLE


if __name__ == "__main__":
    sys.exit(main())
