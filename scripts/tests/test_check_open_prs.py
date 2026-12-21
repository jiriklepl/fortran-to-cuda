"""
`scripts/check_open_prs.py`, run as a command in a temporary clone.

A stand-in for `gh` answers from a JSON file.
Pull request heads are real commits in a local remote repository.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from scripts.tests.git_support import (
    ROOT,
    Repository,
    read_environment,
    write_pull_request_row,
)

SCRIPT = ROOT / "scripts" / "check_open_prs.py"

NO_OVERLAP = 0
OVERLAP = 1
UNAVAILABLE = 2

# Ten lines, so that edits of the first and last line merge cleanly.
SHARED = "".join(f"line {number}\n" for number in range(10))
FIRST_LINE_CHANGED = SHARED.replace("line 0", "first")
FIRST_LINE_CHANGED_OTHERWISE = SHARED.replace("line 0", "other")
LAST_LINE_CHANGED = SHARED.replace("line 9", "last")

# Answers the two `gh` calls of the script from the JSON file `answers`.
# As `gh` does, it returns only the first page without `--paginate`.
STAND_IN = """\
#!{python}
import json
import os
import re
import sys
from pathlib import Path

answers = json.loads(Path({answers!r}).read_text())
arguments = sys.argv[1:]
request = " ".join(arguments)
print("A new release of gh is available", file=sys.stderr)

for pattern, failure in answers["failures"].items():
    if re.search(pattern, request):
        print(failure["message"], file=sys.stderr)
        sys.exit(failure["status"])

if os.environ.get("GH_REPO") != answers["gh_repo"]:
    sys.exit("unexpected GH_REPO")

if arguments[:2] == ["pr", "list"]:
    fields = arguments[arguments.index("--json") + 1].split(",")
    limit = int(arguments[arguments.index("--limit") + 1])
    rows = [{{name: row[name] for name in fields}} for row in answers["pulls"]]
    print(json.dumps(rows[:limit]))
else:
    number, size = re.search(
        r"/pulls/(\\d+)/files\\?per_page=(\\d+)$", request
    ).groups()
    files, size = answers["files"][number], int(size)
    pages = [files[at : at + size] for at in range(0, len(files), size)]
    if "--paginate" not in arguments:
        pages = pages[:1]
    print(json.dumps(pages))
"""


class Clone(Repository):
    """The clone the script runs in, beside a remote and its pull requests."""

    def __init__(self, folder: Path):
        super().__init__(folder / "clone")
        self.remote = folder / "remote.git"
        self.author = Repository(folder / "author")
        self.tools = folder / "tools"
        self.answers = folder / "answers.json"
        self.pulls: list[dict[str, object]] = []
        self.files: dict[str, list[dict[str, str]]] = {}
        self.failures: dict[str, dict[str, object]] = {}

        # The only GH_REPO that the stand-in for `gh` accepts.
        self.gh_repo = str(self.remote)

    def set_up(self) -> None:
        """Put `shared.txt` and `old.txt` on `main` and switch to `topic`."""
        self.author.init()
        self.author.commit(**{"shared.txt": SHARED, "old.txt": "old\n" * 9})
        for source, target in (
            (self.author.folder, self.remote),
            (self.remote, self.folder),
        ):
            bare = ["--bare"] if target == self.remote else []
            subprocess.run(
                ["git", "clone", "-q", *bare, str(source), str(target)],
                check=True,
                env=read_environment(),
            )
        self.author.run_git("remote", "add", "origin", str(self.remote))
        self.set_identity()
        self.run_git("switch", "-q", "-c", "topic")

        self.tools.mkdir()
        self.write_tool(
            "gh",
            STAND_IN.format(python=sys.executable, answers=str(self.answers)),
        )

    def write_tool(self, name: str, script: str) -> Path:
        """Make `script` stand in for the program `name`."""
        tool = self.tools / name
        tool.write_text(script)
        tool.chmod(0o755)
        return tool

    def link_git(self) -> Path:
        """Make a folder for PATH that holds only `git`."""
        folder = self.tools.parent / "git-only"
        folder.mkdir()
        git = shutil.which("git")
        assert git is not None
        (folder / "git").symlink_to(git)
        return folder

    def open_pull_request(
        self,
        number: int,
        *,
        branch: str = "",
        base: str = "main",
        draft: bool = False,
        **files: str,
    ) -> str:
        """Open a pull request that writes `files`, and return its head."""
        branch = branch or f"branch-{number}"
        self.author.run_git("switch", "-q", "-c", f"pull-{number}", "main")
        head = self.author.commit(**files)
        self.author.run_git(
            "push", "-q", "origin", f"HEAD:refs/pull/{number}/head"
        )
        self.pulls.append(
            write_pull_request_row(number, head, branch, base=base)
            | {"isDraft": draft, "changedFiles": len(files)}
        )
        self.files[str(number)] = [
            {"filename": path, "status": "modified"} for path in files
        ]
        return head

    def fail(self, request: str, message: str, status: int = 1) -> None:
        """Make `gh` fail when its arguments match the pattern `request`."""
        self.failures[request] = {"message": message, "status": status}

    def check(
        self, *arguments: str, folder: str = ".", path: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run the script, with `path` as PATH if given."""
        self.answers.write_text(
            json.dumps(
                {
                    "gh_repo": self.gh_repo,
                    "pulls": self.pulls,
                    "files": self.files,
                    "failures": self.failures,
                }
            )
        )
        path = path or f"{self.tools}{os.pathsep}{os.environ['PATH']}"
        return self.run_script(
            sys.executable,
            SCRIPT,
            *arguments,
            folder=folder,
            env={"PATH": path},
            timeout=60,
        )


@pytest.fixture
def clone(tmp_path: Path) -> Clone:
    clone = Clone(tmp_path)
    clone.set_up()
    return clone


def test_tells_conflicts_from_clean_merges(clone):
    clone.open_pull_request(1, **{"shared.txt": FIRST_LINE_CHANGED_OTHERWISE})
    clone.open_pull_request(2, **{"shared.txt": LAST_LINE_CHANGED})
    clone.open_pull_request(3, **{"unrelated.txt": "new\n"})
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert result.returncode == OVERLAP, result.stderr
    assert result.stdout.splitlines() == [
        "overlap: 2 of 3 open pull requests into main share files",
        "#1 Change 1",
        "    https://github.com/owner/project/pull/1",
        "    shares shared.txt",
        "    conflicts in: shared.txt",
        "#2 Change 2",
        "    https://github.com/owner/project/pull/2",
        "    shares shared.txt, merges cleanly",
    ]


def list_reported(result: subprocess.CompletedProcess[str]) -> list[str]:
    """List the title lines of the reported pull requests."""
    return [line for line in result.stdout.splitlines() if line[0] == "#"]


def test_conflict_without_named_files_is_not_clean(clone):
    """Git cannot tell which new folder `split/new.txt` belongs in."""
    names = ("one", "two")
    clone.author.commit(**{f"split/{name}.txt": name * 9 for name in names})
    clone.author.run_git("push", "-q", "origin", "main")
    clone.run_git("pull", "-q", "origin", "main")
    clone.open_pull_request(
        1, **{"shared.txt": LAST_LINE_CHANGED, "split/new.txt": "new\n"}
    )
    for name in names:
        (clone.folder / name).mkdir()
        clone.run_git("mv", f"split/{name}.txt", f"{name}/{name}.txt")
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert "    shares shared.txt\n" in result.stdout
    assert "    conflicts in files that Git does not name" in result.stdout


def test_disjoint_changes_are_no_overlap(clone):
    clone.open_pull_request(1, **{"unrelated.txt": "new\n"})
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert result.returncode == NO_OVERLAP, result.stderr
    assert result.stdout == (
        "no overlap: 0 of 1 open pull requests into main share files\n"
    )


def test_reports_draft(clone):
    clone.open_pull_request(1, draft=True, **{"shared.txt": LAST_LINE_CHANGED})
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert result.returncode == OVERLAP, result.stderr
    assert list_reported(result) == ["#1 (draft) Change 1"]


def test_leaves_out_own_pull_request(clone):
    clone.open_pull_request(
        1, branch="topic", **{"shared.txt": FIRST_LINE_CHANGED_OTHERWISE}
    )
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert result.returncode == NO_OVERLAP, result.stderr
    assert "0 of 0 open pull requests" in result.stdout


def test_reports_fork_branch_of_same_name(clone):
    clone.open_pull_request(
        1, branch="topic", **{"shared.txt": LAST_LINE_CHANGED}
    )
    clone.pulls[0]["isCrossRepository"] = True
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    assert list_reported(clone.check()) == ["#1 Change 1"]


def test_own_pull_request_sets_base(clone):
    clone.author.run_git("push", "-q", "origin", "main:release")
    clone.open_pull_request(
        1, branch="topic", base="release", **{"shared.txt": FIRST_LINE_CHANGED}
    )
    clone.open_pull_request(
        2, base="release", **{"shared.txt": LAST_LINE_CHANGED}
    )
    clone.open_pull_request(3, **{"shared.txt": LAST_LINE_CHANGED})
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    inferred = clone.check()
    given = clone.check("--base", "main")

    assert "1 of 1 open pull requests into release" in inferred.stdout
    assert list_reported(inferred) == ["#2 Change 2"]
    assert "1 of 1 open pull requests into main" in given.stdout
    assert list_reported(given) == ["#3 Change 3"]


def test_compares_named_commit_and_branch(clone):
    clone.open_pull_request(
        1, branch="other", **{"shared.txt": LAST_LINE_CHANGED}
    )
    clone.open_pull_request(2, **{"shared.txt": LAST_LINE_CHANGED})
    tip = clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})
    clone.run_git("switch", "-q", "main")
    clone.write("shared.txt", "uncommitted\n")

    result = clone.check("--tip", tip, "--branch", "other")

    assert list_reported(result) == ["#2 Change 2"]


def test_leaves_out_changes_merged_from_base(clone):
    """The branch contains a newer `main` than the clone last fetched."""
    clone.open_pull_request(1, **{"shared.txt": LAST_LINE_CHANGED})
    clone.author.run_git("switch", "-q", "main")
    clone.author.commit(**{"shared.txt": FIRST_LINE_CHANGED})
    clone.author.run_git("push", "-q", "origin", "main")
    clone.run_git("fetch", "-q", str(clone.remote), "main")
    clone.run_git("merge", "-q", "FETCH_HEAD")
    clone.run_git("update-ref", "refs/remotes/origin/main", "HEAD^")
    clone.commit(**{"new.txt": "new\n"})

    result = clone.check()

    assert result.returncode == NO_OVERLAP, result.stdout


def test_rename_counts_under_both_paths(clone):
    clone.open_pull_request(1, **{"old.txt": "changed\n"})
    clone.open_pull_request(2, **{"new.txt": "changed\n"})
    clone.open_pull_request(3, **{"moved.txt": "changed\n"})
    clone.files["3"] = [
        {
            "filename": "moved.txt",
            "previous_filename": "old.txt",
            "status": "renamed",
        }
    ]
    clone.run_git("mv", "old.txt", "new.txt")
    clone.commit()

    result = clone.check()

    assert [
        line.split(",")[0]
        for line in result.stdout.splitlines()
        if "shares" in line
    ] == ["    shares old.txt", "    shares new.txt", "    shares old.txt"]


def test_planned_paths_report_without_conflict_check(clone):
    clone.open_pull_request(1, **{"shared.txt": LAST_LINE_CHANGED})
    clone.open_pull_request(2, **{"docs/deep/guide.md": "new\n"})
    clone.open_pull_request(3, **{"unrelated.txt": "new\n"})
    clone.open_pull_request(
        4, branch="topic", **{"shared.txt": LAST_LINE_CHANGED}
    )
    (clone.folder / "docs").mkdir()

    result = clone.check("../shared.txt", ".", folder="docs")

    assert result.returncode == OVERLAP, result.stderr
    assert result.stdout.splitlines() == [
        "overlap: 2 of 3 open pull requests into main share files",
        "#1 Change 1",
        "    https://github.com/owner/project/pull/1",
        "    shares shared.txt; conflicts not checked",
        "#2 Change 2",
        "    https://github.com/owner/project/pull/2",
        "    shares docs/deep/guide.md; conflicts not checked",
    ]


def test_rejects_paths_outside_repository_empty_or_with_tip(clone):
    outside = clone.check("../elsewhere.txt")
    empty = clone.check("")
    with_tip = clone.check("shared.txt", "--tip", "HEAD")

    assert outside.returncode == UNAVAILABLE
    assert "../elsewhere.txt is outside the repository" in outside.stdout
    assert empty.returncode == UNAVAILABLE
    assert empty.stdout == "unavailable: a path is empty\n"
    assert with_tip.returncode == UNAVAILABLE
    assert "--tip" in with_tip.stderr


@pytest.mark.parametrize("choice", ["option", "gh default"])
def test_reads_chosen_remote(clone, choice):
    clone.open_pull_request(1, **{"shared.txt": LAST_LINE_CHANGED})
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})
    clone.run_git("remote", "rename", "origin", "upstream")
    clone.run_git("remote", "add", "origin", "/missing.git")
    options = ["--remote", "upstream"]
    if choice == "gh default":
        # `gh repo set-default` writes this.
        clone.run_git("config", "remote.upstream.gh-resolved", "base")
        options = []

    result = clone.check(*options)

    assert list_reported(result) == ["#1 Change 1"], result.stderr


def test_reads_every_page_of_files(clone):
    others = {f"many/{number}.txt": "new\n" for number in range(250)}
    clone.open_pull_request(1, **others, **{"shared.txt": LAST_LINE_CHANGED})
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert result.returncode == OVERLAP, result.stdout
    assert "    shares shared.txt, merges cleanly" in result.stdout


def test_missing_gh_is_unavailable(clone):
    result = clone.check(path=str(clone.link_git()))

    assert result.returncode == UNAVAILABLE
    assert result.stdout == "unavailable: gh is not installed\n"


class Failure(NamedTuple):
    """A failure of `gh pr list`, and what the script says about it."""

    message: str
    status: int
    reason: str


@pytest.mark.parametrize(
    "failure",
    [
        Failure(
            "To get started with GitHub CLI, please run:  gh auth login",
            4,
            "gh is not logged in; run `gh auth login`",
        ),
        Failure(
            "HTTP 502: Bad Gateway (https://api.github.com/graphql)",
            1,
            "GitHub answered with HTTP 502",
        ),
        Failure(
            "error connecting to api.github.com",
            1,
            "gh failed: GitHub is out of reach or gh cannot read the remote's address",
        ),
    ],
)
def test_failed_pull_request_list_is_unavailable(clone, failure: Failure):
    clone.fail("^pr list", failure.message, failure.status)

    result = clone.check()

    # The stand-in's upgrade notice on stderr stays out of the report.
    assert result.returncode == UNAVAILABLE
    assert result.stdout == f"unavailable: {failure.reason}\n"
    assert result.stderr == ""


def test_unknown_remote_is_unavailable(clone):
    result = clone.check("--remote", "elsewhere")

    assert result.returncode == UNAVAILABLE
    assert result.stdout.startswith("unavailable: ")


def test_unread_file_lists_make_check_incomplete(clone):
    for number in (1, 2, 3):
        clone.open_pull_request(number, **{"shared.txt": LAST_LINE_CHANGED})
    clone.fail("pulls/[13]/files", "gh: Server Error (HTTP 500)")
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert result.returncode == UNAVAILABLE
    assert result.stdout.splitlines()[0] == (
        "incomplete: found 1 of 3 open pull requests into main sharing files, "
        "but could not finish #1, #3 (GitHub answered with HTTP 500)"
    )
    assert list_reported(result) == ["#2 Change 2"]


def test_file_list_cut_short_makes_check_incomplete(clone):
    clone.open_pull_request(1, **{"unrelated.txt": "new\n"})
    clone.pulls[0]["changedFiles"] = 3001
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert result.returncode == UNAVAILABLE
    assert "#1 (GitHub listed 1 of 3001 files)" in result.stdout
    assert "no overlap" not in result.stdout


def test_pull_request_list_cut_short_is_unavailable(clone):
    clone.open_pull_request(1, **{"unrelated.txt": "new\n"})
    clone.pulls *= 1001

    result = clone.check("shared.txt")

    assert result.returncode == UNAVAILABLE
    assert "unavailable: more than 1000 open pull requests" in result.stdout


def test_failed_head_fetch_leaves_conflicts_unchecked(clone):
    clone.open_pull_request(1, **{"shared.txt": LAST_LINE_CHANGED})
    clone.author.run_git("push", "-q", "origin", ":refs/pull/1/head")
    clone.commit(**{"shared.txt": FIRST_LINE_CHANGED})

    result = clone.check()

    assert result.returncode == UNAVAILABLE
    assert "#1 (`git fetch` failed)" in result.stdout.splitlines()[0]
    assert "    shares shared.txt; conflicts not checked" in result.stdout


def test_failed_base_fetch_is_unavailable(clone):
    result = clone.check("--base", "missing")

    assert result.returncode == UNAVAILABLE
    assert result.stdout == "unavailable: `git fetch` failed\n"


def test_stops_waiting_for_network(clone):
    clone.write_tool("gh", "#!/bin/sh\nsleep 50 & wait\n")

    result = clone.check("--timeout", "0.5")

    assert result.returncode == UNAVAILABLE
    assert result.stdout == "unavailable: no answer within 0.5 s\n"


class AddressCase(NamedTuple):
    """The address of a remote, and the GH_REPO that `gh` should get for it."""

    remote: str
    gh_repo: str


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            AddressCase(
                "git@github-work:owner/project.git",
                "ssh://github.com/owner/project.git",
            ),
            id="alias",
        ),
        pytest.param(
            AddressCase(
                "ssh://git@github-work:22/owner/project.git",
                "ssh://github.com/owner/project.git",
            ),
            id="alias in URL",
        ),
        pytest.param(
            AddressCase(
                "git@github-443:owner/project.git",
                "ssh://github.com/owner/project.git",
            ),
            id="GitHub's SSH server on HTTPS port",
        ),
        pytest.param(
            AddressCase(
                "git@unknown:owner/project.git",
                "git@unknown:owner/project.git",
            ),
            id="name ssh fails for",
        ),
        pytest.param(
            AddressCase(
                "git@github.com:owner/project.git",
                "git@github.com:owner/project.git",
            ),
            id="github.com set to IP address",
        ),
        pytest.param(
            AddressCase(
                "https://github-work/owner/project.git",
                "https://github-work/owner/project.git",
            ),
            id="HTTPS",
        ),
    ],
)
def test_resolves_ssh_alias_for_gh(clone, case: AddressCase):
    clone.write_tool(
        "ssh",
        dedent("""\
            #!/bin/sh
            case "$*" in
            "-G -- github-work") echo "hostname github.com" ;;
            "-G -- github-443") echo "hostname ssh.github.com" ;;
            "-G -- github.com") echo "hostname 140.82.121.4" ;;
            *) exit 255 ;;
            esac
            """),
    )
    clone.run_git("remote", "set-url", "origin", case.remote)
    clone.gh_repo = case.gh_repo
    clone.open_pull_request(1, **{"shared.txt": LAST_LINE_CHANGED})

    result = clone.check("shared.txt")

    assert list_reported(result) == ["#1 Change 1"], result.stdout


@pytest.mark.parametrize("problem", ["missing", "not executable", "hanging"])
def test_unusable_ssh_leaves_address_unchanged(clone, problem):
    if problem != "missing":
        ssh = clone.write_tool("ssh", "#!/bin/sh\nsleep 50 & wait\n")
        if problem == "not executable":
            ssh.chmod(0o644)
    clone.gh_repo = "git@github-work:owner/project.git"
    clone.run_git("remote", "set-url", "origin", clone.gh_repo)
    clone.open_pull_request(1, **{"shared.txt": LAST_LINE_CHANGED})

    # The PATH has no other `ssh`, and `sleep` for the hanging one.
    folders = [clone.tools, clone.link_git()]
    sleep = shutil.which("sleep")
    assert sleep is not None
    (folders[1] / "sleep").symlink_to(sleep)
    result = clone.check(
        "shared.txt",
        "--timeout",
        "8",
        path=os.pathsep.join(map(str, folders)),
    )

    assert result.returncode == OVERLAP, result.stdout + result.stderr
    assert list_reported(result) == ["#1 Change 1"]
