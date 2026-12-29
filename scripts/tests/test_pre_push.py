"""
The pre-push hook `scripts/pre-push`, run on pushes from a temporary repository.

A stand-in records how the hook runs pytest and the code it found.
Report tests use real pytest workers on small examples.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from scripts.tests.git_support import (
    LONG_COMMENT,
    ROOT,
    WRAP_MESSAGE,
    read_environment,
    write_pull_request_row,
)
from scripts.tests.git_support import Repository as GitRepository

HOOK = ROOT / "scripts" / "pre-push"

# The object of a ref that the remote does not have, in git's push lines.
ABSENT = "0" * 40

WORKERS_LINE = re.compile(r"pre-push: (\d+) test workers?, set by (.*)")

# Records one run of the tests as a line of JSON, then exits with `status`.
# Passes `check_open_prs.py`, `check_rebase.py`, `check_standards.py`, and
# `select_pre_push_tests.py` invocations through to the real scripts.
STAND_IN = """\
#!{python}
import json
import os
import sys
from pathlib import Path

if len(sys.argv) > 1 and sys.argv[1].endswith(
    (
        "check_open_prs.py",
        "check_rebase.py",
        "check_standards.py",
        "select_pre_push_tests.py",
    )
):
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])

record = {{
    "folder": os.getcwd(),
    "arguments": sys.argv[1:],
    "auto_workers": os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"),
    "code": Path("compiler/code.py").read_text(),
}}
with open({log!r}, "a") as log:
    log.write(json.dumps(record) + "\\n")
print("The stand-in ran the tests.")
sys.exit({status})
"""


class Run(NamedTuple):
    """One run of the tests, as the stand-in recorded it."""

    # The folder the tests ran in.
    folder: str

    # The arguments of `python`, such as `["-m", "pytest", "-n", "auto"]`.
    arguments: list[str]

    # PYTEST_XDIST_AUTO_NUM_WORKERS, or None when it was not set.
    auto_workers: str | None

    # The text of `compiler/code.py` in `folder`.
    code: str


class Repository(GitRepository):
    """A repository whose `.venv/bin/python` stands in for the tests."""

    def __init__(self, folder: Path, log: Path):
        super().__init__(folder)
        self.log = log
        self.tools = log.with_suffix(".tools")

    def write_stand_in(self, status: int) -> None:
        """Make the tests that the stand-in runs exit with `status`."""
        python = self.folder / ".venv/bin/python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text(
            STAND_IN.format(
                python=sys.executable, log=str(self.log), status=status
            )
        )
        python.chmod(0o755)

    def write_gh(self, script: str) -> None:
        """Make the shell `script` stand in for `gh`."""
        self.tools.mkdir(exist_ok=True)
        gh = self.tools / "gh"
        gh.write_text(f"#!/bin/sh\n{script}")
        gh.chmod(0o755)

    def use_real_python(self) -> None:
        """Run pytest with this suite's interpreter in place of the stand-in."""
        python = self.folder / ".venv/bin/python"
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')

    def push(
        self,
        *lines: str,
        remote: str | None = "origin",
        auto_workers: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """
        Run the hook as git does for a push of `lines` to `remote`.

        A line names a ref and its commit here and on the remote:
        `refs/heads/topic 1a2b... refs/heads/topic 0000...`.
        Without `remote`, the hook runs as GitHub's workflow runs it.
        `auto_workers` sets PYTEST_XDIST_AUTO_NUM_WORKERS.
        """
        arguments = [str(HOOK)]
        if remote is not None:
            arguments += [remote, f"https://example.invalid/{remote}.git"]

        env = {"PATH": f"{self.tools}{os.pathsep}{os.environ['PATH']}"}
        if auto_workers is not None:
            env["PYTEST_XDIST_AUTO_NUM_WORKERS"] = auto_workers
        return self.run_script(
            *arguments,
            input="".join(f"{line}\n" for line in lines),
            env=env,
            timeout=60,
        )

    def read_runs(self) -> list[Run]:
        """Read the runs of the tests that the stand-in recorded."""
        if not self.log.exists():
            return []

        return [
            Run(**json.loads(line))
            for line in self.log.read_text().splitlines()
        ]


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    """A repository on `main`, whose tests pass."""
    folder = tmp_path / "repository"
    repository = Repository(folder, tmp_path / "runs.jsonl")
    repository.init()
    repository.write_stand_in(status=0)
    repository.write_gh("exit 1\n")
    shutil.copy(ROOT / "pyproject.toml", folder / "pyproject.toml")
    repository.run_git("add", "pyproject.toml")
    repository.commit_file("compiler/code.py", "first")
    return repository


def test_tests_pushed_commit_not_working_folder(repository):
    repository.run_git("switch", "-q", "-c", "topic")
    pushed = repository.commit_file("compiler/code.py", "pushed")
    repository.run_git("switch", "-q", "main")
    (repository.folder / "compiler/code.py").write_text("uncommitted")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.code == "pushed"


@pytest.mark.parametrize("status", [0, 1])
def test_reports_slowest_phases_and_elapsed_time(repository, status):
    repository.write_stand_in(status)
    pushed = repository.run_git("rev-parse", "HEAD")
    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {ABSENT}"
    )

    assert result.returncode == status
    assert "test counts unavailable" in result.stderr
    (run,) = repository.read_runs()
    assert "--durations=20" in run.arguments
    assert "-rfE" in run.arguments
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    for output in (result.stderr, hook_log):
        assert re.search(rf"pre-push: {pushed} elapsed [0-9]+s\.", output)
    assert hook_log.index("The stand-in ran") < hook_log.index(" elapsed ")


def run_pytest(repository: Repository, source: str, status: int = 0) -> str:
    """Run the hook with two real pytest workers and return its log."""
    repository.use_real_python()
    pushed = repository.commit_file(
        "scripts/tests/test_example.py", dedent(source)
    )
    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {ABSENT}", auto_workers="2"
    )

    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    assert result.returncode == status, hook_log
    assert "2 workers" in hook_log or "bringing up nodes" in hook_log
    for line in hook_log.splitlines():
        if line.startswith("pre-push:"):
            assert line in result.stderr
    return hook_log


def test_reports_passes_and_counts_only_cuda_markers(repository):
    log = run_pytest(
        repository,
        """
        import pytest

        @pytest.mark.cuda
        def test_gpu(): pass

        @pytest.mark.parametrize("name", ["cuda"])
        def test_cpu(name, record_property):
            record_property("ftc_cuda", False)
        """,
    )

    assert "selected: 2 passed, 0 failed, 0 errored, 0 skipped" in log
    assert "cuda: 1 passed, 0 failed, 0 errored, 0 skipped" in log
    assert (
        log.index("2 passed in")
        < log.index("selected:")
        < log.index(" elapsed ")
    )


def test_groups_setup_and_call_skips_without_cuda_selection(repository):
    log = run_pytest(
        repository,
        """
        import pytest

        @pytest.mark.skipif(True, reason="missing compiler")
        def test_setup(): pass

        @pytest.mark.parametrize("name", ["cuda"])
        def test_call(name): pytest.skip("missing compiler")
        """,
    )

    assert "selected: 0 passed, 0 failed, 0 errored, 2 skipped" in log
    assert (
        "cuda: 0 passed, 0 failed, 0 errored, 0 skipped (no CUDA tests selected)"
        in log
    )
    assert "skips: 2 (0 CUDA) missing compiler" in log
    assert log.count("missing compiler") == 1


def test_reports_all_cuda_tests_skipped_once_per_reason(repository):
    log = run_pytest(
        repository,
        """
        import pytest

        pytestmark = pytest.mark.cuda

        @pytest.mark.parametrize("index", range(200))
        def test_cuda(index): pytest.skip("missing nvcc")

        @pytest.mark.skip(reason="missing device")
        def test_device(): pass
        """,
    )

    assert "selected: 0 passed, 0 failed, 0 errored, 201 skipped" in log
    assert (
        "cuda: 0 passed, 0 failed, 0 errored, 201 skipped (all 201 CUDA tests skipped)"
        in log
    )
    assert "skips: 200 (200 CUDA) missing nvcc" in log
    assert "skips: 1 (1 CUDA) missing device" in log
    assert log.count("missing nvcc") == 1


def test_reports_failure_before_refusing_push(repository):
    log = run_pytest(
        repository,
        """
        import pytest

        @pytest.mark.cuda
        def test_difference(): assert 1 == 2
        """,
        status=1,
    )

    assert "assert 1 == 2" in log
    failure = "FAILED scripts/tests/test_example.py::test_difference"
    assert log.index(failure) < log.index(" FAILURES ")
    assert "selected: 0 passed, 1 failed, 0 errored, 0 skipped" in log
    assert "cuda: 0 passed, 1 failed, 0 errored, 0 skipped" in log
    assert (
        log.index("selected:")
        < log.index(" elapsed ")
        < log.index("nothing was pushed")
    )


@pytest.mark.parametrize("phase", ["setup", "teardown", "both"])
def test_counts_error_once_per_test(repository, phase):
    log = run_pytest(
        repository,
        f"""
        import pytest

        @pytest.fixture
        def resource(request):
            if "{phase}" != "setup":
                request.addfinalizer(lambda: pytest.fail("teardown"))
            if "{phase}" != "teardown":
                pytest.fail("setup")

        @pytest.mark.cuda
        def test_error(resource): pass
        """,
        status=1,
    )

    assert "selected: 0 passed, 0 failed, 1 errored, 0 skipped" in log
    assert "cuda: 0 passed, 0 failed, 1 errored, 0 skipped" in log
    error = "ERROR scripts/tests/test_example.py::test_error"
    phases = ("setup", "teardown") if phase == "both" else (phase,)
    for when in phases:
        assert log.index(f"{error} ({when})") < log.index(" ERRORS ")


def test_direct_pytest_names_failure_without_final_summary(
    repository, monkeypatch
):
    monkeypatch.delenv("FTC_PRE_PUSH_REPORT", raising=False)
    repository.write(
        "test_example.py",
        "def test_difference(): assert 1 == 2\n",
    )
    result = repository.run_script(
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "scripts.ftc_pre_push_report",
        "-q",
        "--no-summary",
        "-rN",
        env={"PYTHONPATH": str(ROOT)},
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert not result.stderr
    assert "FAILED test_example.py::test_difference" in result.stdout
    assert "pre-push:" not in result.stdout


def test_counts_subtests_separately_from_failed_parent(repository):
    log = run_pytest(
        repository,
        """
        import pytest

        def test_input(): pytest.skip("missing input")

        @pytest.mark.cuda
        def test_values(subtests):
            with subtests.test(value=1):
                assert True
            with subtests.test(value=2):
                assert False
            with subtests.test(value=3):
                pytest.skip("missing input")
        """,
        status=1,
    )

    assert "selected: 0 passed, 1 failed, 0 errored, 1 skipped" in log
    assert "cuda: 0 passed, 1 failed, 0 errored, 0 skipped" in log
    assert "subtests: 1 passed, 1 failed, 0 errored, 1 skipped" in log
    assert "skips: 1 (0 CUDA), subtest skips: 1 (1 CUDA) missing input" in log
    assert log.count("missing input") == 1


def test_reports_unavailable_counts_after_worker_crash(repository):
    log = run_pytest(
        repository,
        """
        import os

        def test_ok(): pass
        def test_crash(): os._exit(1)
        """,
        status=1,
    )

    assert "test counts unavailable" in log
    assert "pre-push: selected:" not in log


def test_reports_each_export_separately(repository):
    repository.use_real_python()
    path = "scripts/tests/test_example.py"
    first = repository.commit_file(path, "def test_ok(): pass\n")
    second = repository.commit_file(
        path, 'import pytest\ndef test_skip(): pytest.skip("missing tool")\n'
    )

    result = repository.push(
        f"refs/heads/first {first} refs/heads/first {ABSENT}",
        f"refs/heads/second {second} refs/heads/second {ABSENT}",
        auto_workers="2",
    )

    assert result.returncode == 0, result.stderr
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    for output in (result.stderr, hook_log):
        assert len(WORKERS_LINE.findall(output)) == 2
        assert output.count("pre-push: selected:") == 2
        assert output.count("pre-push: cuda:") == 2
        first_run, second_run = output.split(f"pre-push: testing {second}.")
        assert "selected: 1 passed, 0 failed, 0 errored, 0 skipped" in first_run
        assert f"{first} elapsed" in first_run
        assert (
            "selected: 0 passed, 0 failed, 0 errored, 1 skipped" in second_run
        )
        assert f"{second} elapsed" in second_run


def test_writes_output_to_log(repository):
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    assert "The stand-in ran the tests." in result.stdout
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    assert f"pre-push: testing {pushed}." in hook_log
    assert "The stand-in ran the tests." in hook_log


def test_log_holds_last_push(repository):
    remote = repository.run_git("rev-parse", "HEAD")
    first = repository.push(
        f"refs/heads/main {remote} refs/heads/main {ABSENT}"
    )
    assert len(repository.read_runs()) == 1, first.stderr
    pushed = repository.commit_file("README.md", "changed")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    assert "pre-push: refs/heads/main changes none of" in hook_log
    assert "The stand-in ran the tests." not in hook_log


def test_removes_export_after_tests(repository):
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert not Path(run.folder).exists()


def test_failing_tests_stop_push(repository):
    repository.write_stand_in(status=1)
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {ABSENT}"
    )

    assert result.returncode != 0
    assert f"pre-push: the tests of {pushed} failed" in result.stderr
    (run,) = repository.read_runs()
    assert not Path(run.folder).exists()


def test_tests_commit_of_two_refs_once(repository):
    pushed = repository.run_git("rev-parse", "HEAD")
    repository.run_git("tag", "-a", "-m", "Release", "release")
    tag = repository.run_git("rev-parse", "release")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {ABSENT}",
        f"refs/tags/release {tag} refs/tags/release {ABSENT}",
    )

    assert result.returncode == 0, result.stderr
    assert len(repository.read_runs()) == 1


def test_deleting_branch_runs_no_tests(repository):
    deleted = repository.run_git("rev-parse", "HEAD")

    result = repository.push(f"(delete) {ABSENT} refs/heads/topic {deleted}")

    assert result.returncode == 0, result.stderr
    assert repository.read_runs() == []


def test_skips_ref_changing_no_tested_file(repository):
    remote = repository.run_git("rev-parse", "HEAD")
    pushed = repository.commit_file("README.md", "changed")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    assert "pre-push: refs/heads/main changes none of" in result.stderr
    assert repository.read_runs() == []


@pytest.mark.parametrize(
    "path",
    [
        "compiler/other.py",
        "benchmarks/a.toml",
        "containers/runs.py",
        "run_on_node.sh",
        "pyproject.toml",
    ],
)
def test_tests_ref_changing_tested_file(repository, path):
    remote = repository.run_git("rev-parse", "HEAD")
    pushed = repository.commit_file(path, "changed")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert "scripts/tests" not in run.arguments


def test_ref_changing_only_scripts_runs_their_tests(repository):
    remote = repository.run_git("rev-parse", "HEAD")
    repository.commit_file("README.md", "changed")
    pushed = repository.commit_file("scripts/pre-push", "changed")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "scripts/tests"


def test_new_branch_changing_only_scripts_runs_their_tests(repository):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "topic")
    pushed = repository.commit_file("scripts/pre-push", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "scripts/tests"


def test_commit_of_two_refs_runs_every_test_one_needs(repository):
    start = repository.run_git("rev-parse", "HEAD")
    compiler = repository.commit_file("compiler/other.py", "changed")
    pushed = repository.commit_file("scripts/pre-push", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {start}",
        f"refs/heads/main {pushed} refs/heads/main {compiler}",
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert "scripts/tests" not in run.arguments


def test_ref_changing_scripts_and_compiler_runs_every_test(repository):
    remote = repository.run_git("rev-parse", "HEAD")
    repository.commit_file("scripts/pre-push", "changed")
    pushed = repository.commit_file("compiler/other.py", "changed")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert "scripts/tests" not in run.arguments


def test_tests_ref_whose_remote_commit_is_unknown(repository):
    unknown = "1" * 40
    pushed = repository.commit_file("scripts/pre-push", "changed")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {unknown}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert "scripts/tests" not in run.arguments


def test_new_branch_compares_with_merge_base_of_remote_main(repository):
    start = repository.run_git("rev-parse", "HEAD")
    remote_main = repository.commit_file("compiler/code.py", "later on main")
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)
    repository.run_git("switch", "-q", "-c", "topic", start)
    pushed = repository.commit_file("README.md", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    assert "pre-push: refs/heads/topic changes none of" in result.stderr
    assert repository.read_runs() == []


def test_warns_about_branch_behind_remote_main(repository):
    start = repository.run_git("rev-parse", "HEAD")
    remote_main = repository.commit_file("compiler/code.py", "later on main")
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)
    repository.run_git("switch", "-q", "-c", "topic", start)
    pushed = repository.commit_file("compiler/code.py", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    # The warning does not stop the push.
    assert result.returncode == 0, result.stderr
    warning = f"pre-push: refs/heads/topic does not contain origin/main {remote_main[:8]}"
    assert warning in result.stderr
    assert warning in (repository.folder / ".git/pre-push.log").read_text()
    (run,) = repository.read_runs()
    assert run.code == "changed"


def test_does_not_warn_about_branch_containing_remote_main(repository):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "topic")
    pushed = repository.commit_file("compiler/code.py", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    assert "does not contain" not in result.stderr
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    assert "does not contain" not in hook_log


def test_does_not_warn_about_tag_behind_remote_main(repository):
    start = repository.run_git("rev-parse", "HEAD")
    remote_main = repository.commit_file("compiler/code.py", "later on main")
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)
    repository.run_git("tag", "v1", start)

    result = repository.push(f"refs/tags/v1 {start} refs/tags/v1 {ABSENT}")

    assert result.returncode == 0, result.stderr
    assert "does not contain" not in result.stderr


def test_does_not_warn_without_remote(repository):
    start = repository.run_git("rev-parse", "HEAD")
    remote_main = repository.commit_file("compiler/code.py", "later on main")
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)
    repository.run_git("switch", "-q", "-c", "topic", start)
    pushed = repository.commit_file("compiler/code.py", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}", remote=None
    )

    assert result.returncode == 0, result.stderr
    assert "does not contain" not in result.stderr


def test_fetches_main_of_configured_remote(repository, tmp_path):
    # The remote's main moves on in another clone after this one fetched.
    remote = tmp_path / "remote.git"
    subprocess.run(
        ["git", "clone", "-q", "--bare", str(repository.folder), str(remote)],
        check=True,
        env=read_environment(),
    )
    repository.run_git("remote", "add", "origin", str(remote))
    repository.run_git("fetch", "-q", "origin")
    other_clone = Repository(tmp_path / "other", tmp_path / "other-runs.jsonl")
    subprocess.run(
        ["git", "clone", "-q", str(remote), str(other_clone.folder)],
        check=True,
        env=read_environment(),
    )
    other_clone.set_identity()
    moved = other_clone.commit_file("compiler/code.py", "later on main")
    other_clone.run_git("push", "-q", "--no-verify", "origin", "main")

    repository.run_git("switch", "-q", "-c", "topic")
    pushed = repository.commit_file("compiler/code.py", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    assert repository.run_git("rev-parse", "refs/remotes/origin/main") == moved
    assert (
        f"pre-push: refs/heads/topic does not contain origin/main {moved[:8]}"
        in result.stderr
    )


def test_failed_fetch_compares_with_last_fetch(repository, tmp_path):
    repository.run_git("remote", "add", "origin", str(tmp_path / "missing.git"))
    start = repository.run_git("rev-parse", "HEAD")
    remote_main = repository.commit_file("compiler/code.py", "later on main")
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)
    repository.run_git("switch", "-q", "-c", "topic", start)
    pushed = repository.commit_file("compiler/code.py", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    assert "pre-push: could not fetch main of origin." in result.stderr
    assert (
        f"pre-push: refs/heads/topic does not contain origin/main {remote_main[:8]}"
        in result.stderr
    )
    (run,) = repository.read_runs()
    assert run.code == "changed"


@pytest.mark.parametrize("remote_is_parent", [False, True])
def test_tests_every_commit_without_remote(repository, remote_is_parent):
    parent = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", parent)
    pushed = repository.commit_file("README.md", "changed")
    remote = parent if remote_is_parent else ABSENT

    result = repository.push(
        f"refs/heads/ci {pushed} refs/heads/ci {remote}", remote=None
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert "scripts/tests" not in run.arguments


def test_tests_new_branch_when_remote_main_is_unknown(repository):
    pushed = repository.commit_file("scripts/pre-push", "changed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert "scripts/tests" not in run.arguments


class WorkerCase(NamedTuple):
    """Fixed host readings and the worker limit they should give."""

    cpus: int
    # One- and five-minute averages as in /proc/loadavg.
    loads: str | None
    available_mb: int | None
    workers: int
    reason: str


@pytest.mark.parametrize(
    "case",
    [
        WorkerCase(12, "0.00 0.00", 4499, 2, "memory"),
        WorkerCase(4, "0.00 0.00", 14753, 4, "CPU count"),
        WorkerCase(15, "28.70 2.00", 10341, 3, "load"),
        WorkerCase(12, "1.00 4.01", 18000, 7, "load"),
        WorkerCase(12, "4.00 1.00", 18000, 8, "load"),
        WorkerCase(12, None, 4500, 3, "memory"),
        WorkerCase(12, "3.50 1.00", None, 8, "load"),
        WorkerCase(4, None, None, 4, "CPU count"),
        WorkerCase(12, "1.00 1.00", 500, 1, "memory"),
        WorkerCase(2, "3.10 1.00", None, 1, "load"),
    ],
)
def test_limits_workers(repository, tmp_path, monkeypatch, case: WorkerCase):
    nproc = tmp_path / "nproc"
    nproc.write_text(f"#!/bin/sh\necho {case.cpus}\n")
    nproc.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("PRE_PUSH_PROC", str(tmp_path))
    if case.loads is not None:
        (tmp_path / "loadavg").write_text(f"{case.loads} 0.00 1/100 1\n")
    if case.available_mb is not None:
        (tmp_path / "meminfo").write_text(
            f"MemAvailable: {case.available_mb * 1024} kB\n"
        )

    pushed = repository.run_git("rev-parse", "HEAD")
    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {ABSENT}", remote=None
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[:4] == ["-m", "pytest", "-n", "auto"]
    assert f"--maxprocesses={case.workers}" in run.arguments
    assert run.auto_workers == str(case.workers)

    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    for output in (result.stderr, hook_log):
        ((count, details),) = WORKERS_LINE.findall(output)
        assert count == str(case.workers)
        assert details.startswith(f"{case.reason}: {case.cpus} CPUs")
        assert ("load unavailable" in details) == (case.loads is None)
        assert ("memory unavailable" in details) == (case.available_mb is None)


def test_auto_workers_variable_sets_workers(repository):
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {ABSENT}", auto_workers="3"
    )

    assert result.returncode == 0, result.stderr
    for output in (
        result.stderr,
        (repository.folder / ".git/pre-push.log").read_text(),
    ):
        assert WORKERS_LINE.findall(output) == [
            ("3", "PYTEST_XDIST_AUTO_NUM_WORKERS=3.")
        ]
    (run,) = repository.read_runs()
    assert run.auto_workers == "3"
    assert run.arguments[:4] == ["-m", "pytest", "-n", "auto"]
    assert not any(
        argument.startswith("--maxprocesses") for argument in run.arguments
    )


# Run as pytest, it starts a worker of its own, as pytest-xdist does, writes the
# worker's process id, and waits.
WAITING_STAND_IN = """\
#!{python}
import subprocess
import sys
import time
from pathlib import Path

if "pytest" not in sys.argv:
    sys.exit()

worker = subprocess.Popen(["sleep", "60"])
Path({pids!r}).write_text(str(worker.pid))
time.sleep(60)
"""


def is_running(pid: int) -> bool:
    """Tell whether the process `pid` runs, a finished one not reaped aside."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1]
    except FileNotFoundError:
        return False
    return state.split()[0] != "Z"


@pytest.mark.skipif(
    not Path("/proc").is_dir(), reason="reads processes from /proc"
)
def test_stopped_hook_stops_test_workers(repository, tmp_path):
    pids = tmp_path / "worker.pid"
    python = repository.folder / ".venv/bin/python"
    python.write_text(
        WAITING_STAND_IN.format(python=sys.executable, pids=str(pids))
    )
    pushed = repository.run_git("rev-parse", "HEAD")

    hook = subprocess.Popen(
        [str(HOOK), "origin", "https://example.invalid/origin.git"],
        cwd=repository.folder,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        env=read_environment(),
    )
    assert hook.stdin is not None
    hook.stdin.write(f"refs/heads/main {pushed} refs/heads/main {ABSENT}\n")
    hook.stdin.close()
    deadline = time.monotonic() + 30
    while not pids.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    worker = int(pids.read_text())

    hook.terminate()
    assert hook.wait(timeout=30) != 0
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    assert "test counts unavailable" in hook_log

    deadline = time.monotonic() + 10
    while is_running(worker) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not is_running(worker)


class RebasedBranch(NamedTuple):
    """Commits before and after rebasing away a merge edit."""

    old_remote: str
    pushed: str


def rebase_dropped_merge_edit(repository: Repository) -> RebasedBranch:
    """Create a rebased branch whose dropped merge renamed a call."""
    start = repository.run_git("rev-parse", "HEAD")
    remote_main = repository.commit_file("compiler/schema.py", 'KEY = "new"\n')
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)

    repository.run_git("switch", "-q", "-c", "topic", start)
    repository.commit_file("compiler/code.py", 'read("old")\n')
    subprocess.run(
        ["git", "-C", str(repository.folder), "merge", "--no-commit", "main"],
        check=False,
        capture_output=True,
        env=read_environment(),
    )
    (repository.folder / "compiler/code.py").write_text('read("new")\n')
    repository.run_git("add", "compiler/code.py")
    repository.run_git("commit", "-q", "-m", "Merge main and rename key")
    old_remote = repository.run_git("rev-parse", "HEAD")

    repository.run_git("switch", "-q", "-c", "rebased", "topic")
    repository.run_git("rebase", "-q", "main")
    pushed = repository.run_git("rev-parse", "HEAD")
    return RebasedBranch(old_remote, pushed)


def test_warns_about_dropped_merge_edit_on_force_push(repository):
    branch = rebase_dropped_merge_edit(repository)

    result = repository.push(
        f"refs/heads/topic {branch.pushed} refs/heads/topic {branch.old_remote}"
    )

    assert result.returncode == 0, result.stderr
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    for output in (result.stderr, hook_log):
        assert (
            f"pre-push: refs/heads/topic replaces {branch.old_remote[:8]}:"
            in output
        )
        assert '-read("old")' in output
        assert '+read("new")' in output
        assert "Missing merge edits:" in output
        assert "--each" in output
    (run,) = repository.read_runs()
    assert run.code == 'read("old")\n'


def test_replacing_commits_without_findings_skips_each_suggestion(repository):
    start = repository.run_git("rev-parse", "HEAD")
    remote_main = repository.commit_file("compiler/schema.py", "MAIN = 1\n")
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)

    repository.run_git("switch", "-q", "-c", "topic", start)
    old_remote = repository.commit_file("compiler/code.py", "TOPIC = 1\n")
    repository.run_git("rebase", "-q", "main")
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {old_remote}"
    )

    assert result.returncode == 0, result.stderr
    assert "--each" not in result.stderr
    assert "replaces" not in result.stderr


def test_force_push_skips_rebase_check_when_remote_main_unknown(repository):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("switch", "-q", "-c", "topic", start)
    old_remote = repository.commit_file("compiler/code.py", "old")
    repository.run_git("switch", "-q", "-c", "rebased", start)
    pushed = repository.commit_file("compiler/code.py", "new")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {old_remote}"
    )

    assert result.returncode == 0, result.stderr
    skip = "pre-push: origin/main is unknown; skipping rebase check for refs/heads/topic."
    assert skip in result.stderr
    assert skip in (repository.folder / ".git/pre-push.log").read_text()


def test_fast_forward_and_new_branch_and_tag_skip_rebase_check(repository):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "topic", start)
    pushed = repository.commit_file("compiler/code.py", "next")
    repository.run_git("tag", "v2", pushed)

    for line in (
        f"refs/heads/topic {pushed} refs/heads/topic {start}",
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}",
        f"refs/tags/v2 {pushed} refs/tags/v2 {start}",
    ):
        result = repository.push(line)
        assert result.returncode == 0, result.stderr
        assert "replaces" not in result.stderr
        assert "--each" not in result.stderr
        assert "skipping rebase check" not in result.stderr


def test_checks_replaced_non_head_branch(repository):
    branch = rebase_dropped_merge_edit(repository)
    # Switch HEAD away so pre-push must pass --tip to check `branch.pushed`.
    repository.run_git("switch", "-q", "main")

    result = repository.push(
        f"refs/heads/topic {branch.pushed} refs/heads/topic {branch.old_remote}"
    )

    assert result.returncode == 0, result.stderr
    assert (
        f"pre-push: refs/heads/topic replaces {branch.old_remote[:8]}:"
        in result.stderr
    )
    assert "Missing merge edits:" in result.stderr
    assert f"--tip {branch.pushed[:8]} --each" in result.stderr


def test_compiler_test_change_runs_module_and_importers(repository):
    repository.commit_file("compiler/tests/test_a.py", "def helper(): pass\n")
    repository.commit_file(
        "compiler/tests/test_b.py", "from compiler.tests import test_a\n"
    )
    repository.commit_file("compiler/tests/test_c.py", "from . import test_b\n")
    remote = repository.commit_file(
        "compiler/tests/test_unrelated.py", "def test_other(): pass\n"
    )
    repository.commit_file("README.md", "docs update\n")
    pushed = repository.commit_file(
        "compiler/tests/test_a.py", "def helper(): return 1\n"
    )

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    expected = [
        "compiler/tests/test_a.py",
        "compiler/tests/test_b.py",
        "compiler/tests/test_c.py",
    ]
    assert run.arguments[-3:] == expected
    line = f"pre-push: testing {pushed} with {' '.join(expected)} only."
    assert line in result.stderr
    assert line in (repository.folder / ".git/pre-push.log").read_text()


def test_new_branch_changing_compiler_test_narrows(repository):
    repository.commit_file("compiler/tests/test_a.py", "def helper(): pass\n")
    start = repository.commit_file(
        "compiler/tests/test_b.py", "from .test_a import helper\n"
    )
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "topic")
    pushed = repository.commit_file(
        "compiler/tests/test_a.py", "def helper(): return 2\n"
    )

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-2:] == [
        "compiler/tests/test_a.py",
        "compiler/tests/test_b.py",
    ]


@pytest.mark.parametrize(
    "path",
    [
        "compiler/tests/conftest.py",
        "compiler/tests/ir_support.py",
        "compiler/tests/fixtures/data.txt",
        "compiler/tests/apps/test_app.py",
        "compiler/tests/test_sub/test_x.py",
    ],
)
def test_non_narrowable_test_paths_run_full_suite(repository, path):
    remote = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): pass\n"
    )
    pushed = repository.commit_file(path, "changed\n")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "-rfE"


@pytest.mark.parametrize("script", ["scripts/pre-push", "scripts/a b.py"])
def test_scripts_and_compiler_test_run_both_with_importers(repository, script):
    repository.commit_file("compiler/tests/test_a.py", "def helper(): pass\n")
    remote = repository.commit_file(
        "compiler/tests/test_b.py", "from compiler.tests import test_a\n"
    )
    repository.commit_file(script, "changed\n")
    pushed = repository.commit_file(
        "compiler/tests/test_a.py", "def helper(): return 1\n"
    )

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    expected = [
        "compiler/tests/test_a.py",
        "compiler/tests/test_b.py",
        "scripts/tests",
    ]
    assert run.arguments[run.arguments.index("-rfE") + 1 :] == expected
    line = f"pre-push: testing {pushed} with {' '.join(expected)} only."
    assert line in result.stderr
    assert line in (repository.folder / ".git/pre-push.log").read_text()


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("compiler/tests/ir_support.py", "changed\n"),
        ("compiler/tests/test_a b.py", "def test_b(): pass\n"),
        ("compiler/tests/test_b.py", "from compiler.tests import *\n"),
        ("compiler/other.py", "changed\n"),
        ("containers/tests/test_runs.py", "changed\n"),
    ],
)
def test_scripts_and_compiler_test_fall_back_to_full_suite(
    repository, path, content
):
    remote = repository.run_git("rev-parse", "HEAD")
    repository.commit_file("scripts/pre-push", "changed\n")
    repository.commit_file("compiler/tests/test_a.py", "def test_a(): pass\n")
    pushed = repository.commit_file(path, content)

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "-rfE"
    assert f"pre-push: testing {pushed}." in result.stderr


def test_scripts_and_deleted_unimported_test_run_only_scripts(repository):
    remote = repository.commit_file(
        "compiler/tests/test_unused.py", "def test_u(): pass\n"
    )
    repository.run_git("rm", "-q", "compiler/tests/test_unused.py")
    pushed = repository.commit_file("scripts/pre-push", "changed\n")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-2:] == ["-rfE", "scripts/tests"]


def test_mixing_compiler_test_with_compiler_code_runs_full_suite(repository):
    remote = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): pass\n"
    )
    repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): return 1\n"
    )
    pushed = repository.commit_file("compiler/other.py", "changed\n")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "-rfE"


def test_uncommitted_import_edit_does_not_affect_selection(repository):
    repository.commit_file("compiler/tests/test_a.py", "def helper(): pass\n")
    remote = repository.commit_file(
        "compiler/tests/test_b.py", "def test_b(): pass\n"
    )
    pushed = repository.commit_file(
        "compiler/tests/test_a.py", "def helper(): return 1\n"
    )
    (repository.folder / "compiler/tests/test_b.py").write_text(
        "from compiler.tests import test_a\n"
    )

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "compiler/tests/test_a.py"
    assert "compiler/tests/test_b.py" not in run.arguments


def test_deleting_imported_test_module_runs_importer_only(repository):
    repository.commit_file("compiler/tests/test_a.py", "def helper(): pass\n")
    remote = repository.commit_file(
        "compiler/tests/test_b.py", "from compiler.tests import test_a\n"
    )
    repository.run_git("rm", "-q", "compiler/tests/test_a.py")
    repository.run_git("commit", "-q", "-m", "Delete test_a")
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "compiler/tests/test_b.py"
    assert "compiler/tests/test_a.py" not in run.arguments


def test_deleting_unimported_test_module_skips_pytest(repository):
    remote = repository.commit_file(
        "compiler/tests/test_unused.py", "def test_u(): pass\n"
    )
    repository.run_git("rm", "-q", "compiler/tests/test_unused.py")
    repository.run_git("commit", "-q", "-m", "Delete test_unused")
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    assert repository.read_runs() == []
    assert "skipping its tests." in result.stderr
    assert (
        "skipping its tests."
        in (repository.folder / ".git/pre-push.log").read_text()
    )


def test_renaming_test_module_runs_new_and_both_importers(repository):
    repository.commit_file("compiler/tests/test_old.py", "def helper(): pass\n")
    repository.commit_file(
        "compiler/tests/test_old_user.py",
        "from compiler.tests import test_old\n",
    )
    remote = repository.commit_file(
        "compiler/tests/test_new_user.py",
        "from compiler.tests import test_new\n",
    )
    repository.run_git(
        "mv", "compiler/tests/test_old.py", "compiler/tests/test_new.py"
    )
    repository.run_git("commit", "-q", "-m", "Rename test_old to test_new")
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-3:] == [
        "compiler/tests/test_new.py",
        "compiler/tests/test_new_user.py",
        "compiler/tests/test_old_user.py",
    ]


@pytest.mark.parametrize(
    ("file_name", "content"),
    [
        ("test_broken.py", "def broken(:\n"),
        ("conftest.py", "from compiler.tests import test_a\n"),
    ],
)
def test_exported_commit_fallback_runs_full_suite(
    repository, file_name, content
):
    repository.commit_file("compiler/tests/test_a.py", "def helper(): pass\n")
    remote = repository.commit_file(f"compiler/tests/{file_name}", content)
    pushed = repository.commit_file(
        "compiler/tests/test_a.py", "def helper(): return 1\n"
    )

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "-rfE"


def test_two_refs_same_commit_union_narrowed_compiler_tests(repository):
    start = repository.run_git("rev-parse", "HEAD")
    after_a = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): pass\n"
    )
    pushed = repository.commit_file(
        "compiler/tests/test_b.py", "def test_b(): pass\n"
    )

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {start}",
        f"refs/heads/main {pushed} refs/heads/main {after_a}",
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-2:] == [
        "compiler/tests/test_a.py",
        "compiler/tests/test_b.py",
    ]


def test_two_refs_same_commit_union_compiler_test_and_scripts(repository):
    base = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): pass\n"
    )
    repository.run_git("switch", "-q", "-c", "scripts-branch", base)
    scripts_base = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): return 1\n"
    )
    repository.run_git("switch", "-q", "main")
    tests_base = repository.commit_file("scripts/pre-push", "changed\n")
    repository.run_git(
        "merge", "-q", "--no-ff", "-m", "Combine", "scripts-branch"
    )
    pushed = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {scripts_base}",
        f"refs/heads/main {pushed} refs/heads/main {tests_base}",
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-2:] == [
        "compiler/tests/test_a.py",
        "scripts/tests",
    ]


def test_no_remote_and_unknown_base_run_full_suite_for_test_change(repository):
    remote = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): pass\n"
    )
    pushed = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): return 1\n"
    )

    no_remote = repository.push(
        f"refs/heads/ci {pushed} refs/heads/ci {remote}", remote=None
    )
    assert no_remote.returncode == 0, no_remote.stderr
    unknown_base = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {'1' * 40}"
    )
    assert unknown_base.returncode == 0, unknown_base.stderr

    runs = repository.read_runs()
    assert len(runs) == 2
    assert runs[0].arguments[-1] == "-rfE"
    assert runs[1].arguments[-1] == "-rfE"


def test_two_refs_same_commit_ignores_untested_ref(repository):
    repository.commit_file("compiler/tests/test_a.py", "def test_a(): pass\n")
    start = repository.commit_file(
        "compiler/tests/test_b.py", "def test_b(): pass\n"
    )
    after_a = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): return 1\n"
    )
    pushed = repository.commit_file("README.md", "docs update\n")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {start}",
        f"refs/heads/main {pushed} refs/heads/main {after_a}",
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "compiler/tests/test_a.py"
    assert "compiler/tests/test_b.py" not in run.arguments


def test_two_refs_same_commit_runs_full_suite_if_either_ref_needs_it(
    repository,
):
    start = repository.run_git("rev-parse", "HEAD")
    after_src = repository.commit_file("compiler/other.py", "changed\n")
    pushed = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): pass\n"
    )

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {start}",
        f"refs/heads/main {pushed} refs/heads/main {after_src}",
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "-rfE"


def test_narrowed_targets_sorted_by_codepoint(repository):
    repository.commit_file("compiler/tests/test_a.py", "def test_a(): pass\n")
    repository.commit_file("compiler/tests/test_a2.py", "def test_a2(): pass\n")
    remote = repository.commit_file(
        "compiler/tests/test_a_b.py", "def test_ab(): pass\n"
    )
    repository.commit_file(
        "compiler/tests/test_a2.py", "def test_a2(): return 1\n"
    )
    repository.commit_file(
        "compiler/tests/test_a_b.py", "def test_ab(): return 1\n"
    )
    pushed = repository.commit_file(
        "compiler/tests/test_a.py", "def test_a(): return 1\n"
    )

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-3:] == [
        "compiler/tests/test_a.py",
        "compiler/tests/test_a2.py",
        "compiler/tests/test_a_b.py",
    ]


def test_compiler_test_path_with_space_runs_full_suite(repository):
    remote = repository.run_git("rev-parse", "HEAD")
    pushed = repository.commit_file(
        "compiler/tests/test_a b.py", "def test_ab(): pass\n"
    )

    result = repository.push(
        f"refs/heads/main {pushed} refs/heads/main {remote}"
    )

    assert result.returncode == 0, result.stderr
    (run,) = repository.read_runs()
    assert run.arguments[-1] == "-rfE"


def start_topic(repository: Repository) -> None:
    """Branch `topic` off the remote's main."""
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "topic", start)


def test_violation_fixed_at_tip_stops_push_before_tests(repository):
    start_topic(repository)
    bad = repository.commit_file("compiler/bad.py", LONG_COMMENT)
    pushed = repository.commit_file("compiler/bad.py", "answer = 1\n")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode != 0
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    for output in (result.stderr, hook_log):
        assert f"compiler/bad.py:1: {WRAP_MESSAGE}" in output
        assert f"pre-push: coding standards check of {bad} failed" in output
    assert repository.read_runs() == []


def test_moved_violation_from_main_stops_push(repository):
    path = "compiler/example.py"
    repository.commit_file(path, LONG_COMMENT + "answer = 42\n")
    start_topic(repository)
    pushed = repository.commit_file(path, "answer = 42\n" + LONG_COMMENT)

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 1
    assert f"{path}:2: {WRAP_MESSAGE}" in result.stderr
    assert repository.read_runs() == []


def test_fix_of_violation_on_remote_passes(repository):
    start_topic(repository)
    remote = repository.commit_file("compiler/bad.py", LONG_COMMENT)
    pushed = repository.commit_file("compiler/bad.py", "answer = 1\n")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {remote}"
    )

    assert result.returncode == 0, result.stderr
    assert len(repository.read_runs()) == 1


def test_new_branch_checks_commit_of_other_remote_branch(repository):
    start_topic(repository)
    pushed = repository.commit_file("compiler/bad.py", LONG_COMMENT)
    # The remote may have deleted this branch since the last fetch.
    repository.run_git("update-ref", "refs/remotes/origin/old", pushed)

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 1
    assert f"compiler/bad.py:1: {WRAP_MESSAGE}" in result.stderr
    assert repository.read_runs() == []


AVOIDS_TITLE = "**Header**:\n_Avoid_: title\n"
AVOIDS_HEADING = "**Header**:\n_Avoid_: heading\n"
HEADING_FINDING = 'compiler/example.py:1: use Header instead of "heading"'


def test_each_pushed_commit_follows_its_own_glossary(repository):
    repository.commit_file("GLOSSARY.md", AVOIDS_TITLE)
    start_topic(repository)
    repository.commit_file("compiler/example.py", "read_heading = 1\n")
    renamed = repository.commit(
        **{
            "compiler/example.py": "read_header = 1\n",
            "GLOSSARY.md": AVOIDS_HEADING,
        }
    )
    clean = repository.push(
        f"refs/heads/topic {renamed} refs/heads/topic {ABSENT}"
    )
    assert clean.returncode == 0, clean.stderr

    # The first commit leaves the module unchanged, the second one fixes it.
    repository.run_git("switch", "-q", "-c", "split", "HEAD^")
    glossary_only = repository.commit_file("GLOSSARY.md", AVOIDS_HEADING)
    fixed = repository.commit_file("compiler/example.py", "read_header = 1\n")
    result = repository.push(
        f"refs/heads/split {fixed} refs/heads/split {ABSENT}"
    )

    assert result.returncode == 1
    assert HEADING_FINDING in result.stderr
    assert f"check of {glossary_only} failed" in result.stderr


def test_merge_of_main_checks_branch_with_new_glossary(repository):
    repository.commit_file("GLOSSARY.md", AVOIDS_TITLE)
    start_topic(repository)
    repository.commit_file("compiler/example.py", "read_heading = 1\n")
    repository.run_git("switch", "-q", "main")
    remote_main = repository.commit_file("GLOSSARY.md", AVOIDS_HEADING)
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)
    repository.run_git("switch", "-q", "topic")
    repository.run_git("merge", "-q", "--no-edit", "main")
    merge = repository.run_git("rev-parse", "HEAD")

    result = repository.push(
        f"refs/heads/topic {merge} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 1
    assert HEADING_FINDING in result.stderr
    assert f"check of {merge} failed" in result.stderr


def test_standards_check_ignores_and_keeps_index_and_working_folder(repository):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "clean", start)
    clean_pushed = repository.commit_file("compiler/good.py", "answer = 1\n")

    # Clean commit passes despite staged and unstaged violations.
    (repository.folder / "compiler/good.py").write_text(LONG_COMMENT)
    repository.run_git("add", "compiler/good.py")
    (repository.folder / "compiler/good.py").write_text(
        LONG_COMMENT + "bad = (\n"
    )
    cached_before = repository.run_git("diff", "--cached")
    working_before = (repository.folder / "compiler/good.py").read_text()

    clean_result = repository.push(
        f"refs/heads/clean {clean_pushed} refs/heads/clean {ABSENT}"
    )

    assert clean_result.returncode == 0, clean_result.stderr
    assert len(repository.read_runs()) == 1
    assert repository.run_git("diff", "--cached") == cached_before
    assert (repository.folder / "compiler/good.py").read_text() == (
        working_before
    )

    # Violating commit fails despite staged fix and clean working folder.
    repository.run_git("reset", "--hard", "-q", start)
    repository.run_git("switch", "-q", "-c", "bad", start)
    bad_pushed = repository.commit_file("compiler/bad.py", LONG_COMMENT)
    (repository.folder / "compiler/bad.py").write_text("answer = 1\n")
    repository.run_git("add", "compiler/bad.py")
    (repository.folder / "compiler/bad.py").write_text("answer = 2\n")
    cached_before = repository.run_git("diff", "--cached")
    working_before = (repository.folder / "compiler/bad.py").read_text()

    bad_result = repository.push(
        f"refs/heads/bad {bad_pushed} refs/heads/bad {ABSENT}"
    )

    assert bad_result.returncode != 0
    assert f"compiler/bad.py:1: {WRAP_MESSAGE}" in bad_result.stderr
    assert len(repository.read_runs()) == 1
    assert repository.run_git("diff", "--cached") == cached_before
    assert (repository.folder / "compiler/bad.py").read_text() == working_before


def test_behind_main_branch_checks_against_merge_base(repository):
    start = repository.run_git("rev-parse", "HEAD")
    remote_main = repository.commit_file("compiler/on_main.py", LONG_COMMENT)
    repository.run_git("update-ref", "refs/remotes/origin/main", remote_main)
    repository.run_git("switch", "-q", "-c", "topic", start)
    clean_pushed = repository.commit_file("compiler/topic.py", "answer = 1\n")

    clean_result = repository.push(
        f"refs/heads/topic {clean_pushed} refs/heads/topic {ABSENT}"
    )

    assert clean_result.returncode == 0, clean_result.stderr
    assert "compiler/on_main.py" not in clean_result.stderr
    assert "does not contain origin/main" in clean_result.stderr
    assert len(repository.read_runs()) == 1

    bad_pushed = repository.commit_file("compiler/topic.py", LONG_COMMENT)

    bad_result = repository.push(
        f"refs/heads/topic {bad_pushed} refs/heads/topic {clean_pushed}"
    )

    assert bad_result.returncode != 0
    assert f"compiler/topic.py:1: {WRAP_MESSAGE}" in bad_result.stderr
    assert "compiler/on_main.py" not in bad_result.stderr
    assert len(repository.read_runs()) == 1


def test_docs_only_top_commit_still_catches_branch_violation(repository):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "topic", start)
    bad_base = repository.commit_file("compiler/bad.py", LONG_COMMENT)
    bad_docs = repository.commit_file("README.md", "updated\n")

    bad_result = repository.push(
        f"refs/heads/topic {bad_docs} refs/heads/topic {bad_base}"
    )

    assert bad_result.returncode != 0
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    for output in (bad_result.stderr, hook_log):
        assert f"compiler/bad.py:1: {WRAP_MESSAGE}" in output
    assert repository.read_runs() == []

    repository.run_git("switch", "-q", "-c", "clean", start)
    clean_base = repository.commit_file("compiler/good.py", "answer = 1\n")
    clean_docs = repository.commit_file("README.md", "updated\n")

    clean_result = repository.push(
        f"refs/heads/clean {clean_docs} refs/heads/clean {clean_base}"
    )

    assert clean_result.returncode == 0, clean_result.stderr
    assert "pre-push: refs/heads/clean changes none of" in clean_result.stderr
    assert repository.read_runs() == []


def test_skips_standards_check_when_base_or_remote_missing_or_deleting(
    repository,
):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("switch", "-q", "-c", "topic", start)
    bad_pushed = repository.commit_file("compiler/bad.py", LONG_COMMENT)

    # Deleting a ref skips the check even when origin/main is known.
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    deleted = repository.push(f"(delete) {ABSENT} refs/heads/old {bad_pushed}")
    assert deleted.returncode == 0, deleted.stderr
    assert repository.read_runs() == []

    # Without a remote (CI invocation), the check is skipped.
    no_remote = repository.push(
        f"refs/heads/topic {bad_pushed} refs/heads/topic {ABSENT}", remote=None
    )
    assert no_remote.returncode == 0, no_remote.stderr
    assert len(repository.read_runs()) == 1

    # When origin/main is unknown, the check is skipped.
    repository.run_git("update-ref", "-d", "refs/remotes/origin/main")
    unknown_main = repository.push(
        f"refs/heads/topic {bad_pushed} refs/heads/topic {ABSENT}"
    )
    assert unknown_main.returncode == 0, unknown_main.stderr
    assert len(repository.read_runs()) == 2


def test_orphan_branch_checks_all_its_modules(repository):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "--orphan", "orphan")
    orphan = repository.commit_file("compiler/code.py", LONG_COMMENT)
    # The checker reads its settings from the checkout.
    repository.run_git("switch", "-q", "main")

    result = repository.push(
        f"refs/heads/orphan {orphan} refs/heads/orphan {ABSENT}"
    )

    assert result.returncode == 1
    assert f"compiler/code.py:1: {WRAP_MESSAGE}" in result.stderr
    assert repository.read_runs() == []


# Logs each `check_standards.py` invocation before delegating to the real one.
RECORDING_STAND_IN = """\
#!{python}
import os
import sys

if len(sys.argv) > 1 and sys.argv[1].endswith("check_standards.py"):
    with open({checks_log!r}, "a") as log:
        log.write(" ".join(sys.argv[1:]) + "\\n")
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
"""


def test_checks_standards_once_for_commit_of_two_refs(repository, tmp_path):
    checks_log = tmp_path / "checks.log"
    python = repository.folder / ".venv/bin/python"
    python.write_text(
        RECORDING_STAND_IN.format(
            python=sys.executable, checks_log=str(checks_log)
        )
    )
    python.chmod(0o755)

    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "topic", start)
    pushed = repository.commit_file("compiler/good.py", "answer = 1\n")
    repository.run_git("tag", "-a", "-m", "Release", "release")
    tag = repository.run_git("rev-parse", "release")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}",
        f"refs/tags/release {tag} refs/tags/release {ABSENT}",
    )

    assert result.returncode == 0, result.stderr
    assert len(checks_log.read_text().splitlines()) == 1


def test_standards_checker_error_stops_push_before_tests(repository):
    start = repository.run_git("rev-parse", "HEAD")
    repository.run_git("update-ref", "refs/remotes/origin/main", start)
    repository.run_git("switch", "-q", "-c", "topic", start)
    pushed = repository.commit_file("compiler/broken.py", "def f(:\n")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode != 0
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    for output in (result.stderr, hook_log):
        assert "compiler/broken.py:1:" in output
        assert f"pre-push: coding standards check of {pushed} failed" in output
    assert repository.read_runs() == []


def add_remote(repository: Repository, folder: Path) -> None:
    """Make a clone of `repository` its remote `origin`."""
    subprocess.run(
        ["git", "clone", "-q", "--bare", repository.folder, folder],
        check=True,
        env=read_environment(),
    )
    repository.run_git("remote", "add", "origin", str(folder))


# `git push origin HEAD:published` gives `HEAD` as the local ref.
@pytest.mark.parametrize("local_ref", ["refs/heads/topic", "HEAD"])
def test_reports_open_pull_requests_sharing_files(
    repository, tmp_path, local_ref
):
    add_remote(repository, tmp_path / "remote.git")
    repository.run_git("switch", "-q", "-c", "other")
    other = repository.commit_file("compiler/code.py", "other")
    repository.run_git(
        "push", "-q", "--no-verify", "origin", "HEAD:refs/pull/7/head"
    )
    repository.run_git("switch", "-q", "-c", "topic", "main")
    pushed = repository.commit_file("compiler/code.py", "pushed")
    repository.run_git("switch", "-q", "main")

    pulls = [
        write_pull_request_row(7, other, "other") | {"isDraft": True},
        write_pull_request_row(8, other, "published"),
    ]
    files = [[{"filename": "compiler/code.py", "status": "modified"}]]
    repository.write_gh(
        f"[ $1 = pr ] && echo '{json.dumps(pulls)}' || "
        f"echo '{json.dumps(files)}'\n"
    )

    # The remote's name for the branch tells which pull request is its own.
    result = repository.push(
        f"{local_ref} {pushed} refs/heads/published {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    report = dedent("""\
        pre-push: open pull requests for refs/heads/published: overlap: 1 of 1 open pull requests into main share files
        #7 (draft) Change 7
            https://github.com/owner/project/pull/7
            shares compiler/code.py
            conflicts in: compiler/code.py
        """)
    hook_log = (repository.folder / ".git/pre-push.log").read_text()
    for output in (result.stderr, hook_log):
        assert report in output
        assert output.index(report) < output.index("pre-push: testing")
    (run,) = repository.read_runs()
    assert run.code == "pushed"


@pytest.mark.parametrize("remote_exists", [True, False])
def test_unavailable_pull_request_check_does_not_stop_push(
    repository, tmp_path, remote_exists
):
    if remote_exists:
        add_remote(repository, tmp_path / "remote.git")
    else:
        repository.run_git("remote", "add", "origin", str(tmp_path / "missing"))
    pushed = repository.commit_file("compiler/code.py", "pushed")

    result = repository.push(
        f"refs/heads/topic {pushed} refs/heads/topic {ABSENT}"
    )

    assert result.returncode == 0, result.stderr
    lines = [
        line for line in result.stderr.splitlines() if "pull request" in line
    ]
    assert lines == [
        "pre-push: open pull requests for refs/heads/topic: "
        "unavailable: gh failed: GitHub is out of reach or gh cannot read the remote's address"
    ]
    assert len(repository.read_runs()) == 1


def test_skips_pull_request_check_without_remote_or_branch(repository):
    pushed = repository.run_git("rev-parse", "HEAD")

    no_remote = repository.push(
        f"refs/heads/ci {pushed} refs/heads/ci {ABSENT}", remote=None
    )
    tag = repository.push(f"refs/tags/v1 {pushed} refs/tags/v1 {ABSENT}")

    assert no_remote.returncode == 0, no_remote.stderr
    assert no_remote.stderr.count("pull request") == 1
    assert (
        "pre-push: no remote; skipping the check of open pull requests "
        "for refs/heads/ci.\n"
    ) in no_remote.stderr
    assert "pull request" not in tag.stderr
