"""
`scripts/check_elmm.py`: its comparison on records written here, and the whole
command on small temporary repositories that hold the compiler and
`benchmarks/cdu`.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from compiler.resident.yields import compute_yield
from compiler.tests.resident_application_support import find_fortran_compiler
from scripts.check_elmm import (
    CANNOT_COMPARE,
    OTHER_ENTRIES,
    SAME,
    WORSE,
    SetupError,
    Side,
    compare_sides,
    read_preparation,
)

ROOT = Path(__file__).resolve().parents[2]
# The command, relative to a repository.
CHECK_SCRIPT = Path("scripts/check_elmm.py")
CDU = "benchmarks/cdu/cdu.toml"

# The tests that prepare run the compiler's preprocessing.
needs_fortran = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)


def make_entry(procedure, *spans, directory="/out", sequential=0):
    """
    Make an entry of `packages.json` whose **Entry nests** have `spans`.

    Its paths lie in `directory`.
    """
    return {
        "entry_nests": {
            "procedure": procedure,
            "source": f"{directory}/configured/step.f90",
            "source_loop_spans": [list(span) for span in spans],
        },
        "directory": f"{directory}/entries/a1",
        "entry": {"region_execution": [{"sequential_loops": sequential}]},
    }


def write_preparation(folder, entries, rejected=(), audit=(), yields=None):
    """
    Write the records of a preparation of `entries` into `folder`, where
    `rejected` are the procedures of **Nests** that stay on the host.

    Returns the side whose preparation it is.
    """
    side = Side(folder.name, "0" * 40, folder)
    packages = [{"entries": entries}]
    selection = {
        "rejected": [
            {"procedure": procedure, "reason": "Cannot parallelize"}
            for procedure in rejected
        ]
    }
    audit_list = list(audit)
    computed = (
        yields
        if yields is not None
        else compute_yield(packages, selection, audit_list)
    )
    records = {
        "prepared.json": {
            "yields": computed,
            "packages": str(side.preparation / "packages.json"),
        },
        "packages.json": packages,
        "resident/prepared.json": {"selection": selection, "audit": audit_list},
        "host-accesses.json": audit_list,
    }
    for path, record in records.items():
        file = side.preparation / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(record))
    return side


ENTRIES = [
    make_entry("m::step", (10, 20)),
    make_entry("m::walls", (5, 8), (9, 12)),
]


def test_same_entries_and_yield_exit_0(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", ENTRIES)
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::walls", (5, 8), (9, 12), directory="/other"),
            make_entry("m::step", (10, 20), directory="/other"),
        ],
    )

    assert compare_sides(base, head) == SAME
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 2 entries covering 3 nests\n"
        "head yields what base does, with the same entries.\n"
    )


def test_same_counts_in_other_entries_exit_2(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", ENTRIES)
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::step", (10, 20)),
            make_entry("m::walls", (5, 8)),
            make_entry("m::walls", (9, 12)),
        ],
    )

    assert compare_sides(base, head) == OTHER_ENTRIES
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 3 entries covering 3 nests\n"
        "Entries added (2):\n"
        "  m::walls, lines 5-8\n"
        "  m::walls, lines 9-12\n"
        "Entries removed (1):\n"
        "  m::walls, lines 5-8, 9-12\n"
        "head yields no less than base, with other entries.\n"
    )


def test_worse_yield_exits_1_and_lists_entries_too(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", ENTRIES)
    head = write_preparation(
        tmp_path / "head", ENTRIES[1:], rejected=["m::step"]
    )

    assert compare_sides(base, head) == WORSE
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 1 entries covering 2 nests\n"
        "Worse than base:\n"
        "  step: 1 loop nests stay on the host, 0 before (Cannot parallelize)\n"
        "Entries removed (1):\n"
        "  m::step, lines 10-20\n"
        "head yields less than base.\n"
    )

    # The other way round, the yield is better and the entry added.
    assert compare_sides(head, base) == OTHER_ENTRIES
    assert "Better than head:\n  step: 0 loop nests stay on the host" in (
        capsys.readouterr().out
    )


def test_added_entry_with_sequential_loops_and_gather_exits_2(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4))], rejected=["m::ib"]
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::ib", (1, 4)),
            make_entry("m::ib", (10, 14), sequential=1),
            make_entry("m::ib", (20, 24), sequential=2),
        ],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            },
            {
                "procedure": "m::ib::fort_gath1_count",
                "text": "t = size(p(e)%ip)",
                "access": "read",
            },
        ],
    )

    assert compare_sides(base, head) == OTHER_ENTRIES
    out = capsys.readouterr().out
    assert "Worse than base:" not in out
    assert (
        "Better than base:\n  ib: 0 loop nests stay on the host, 1 before\n"
        in out
    )
    assert (
        "Gather cost:\n"
        "  ib: gather runs 2 host statements taking arrays from the device, "
        "0 before\n" in out
    )
    assert (
        "Entries added (2):\n"
        "  m::ib, lines 10-14 (1 sequential loop)\n"
        "  m::ib, lines 20-24 (2 sequential loops)\n" in out
    )
    assert "head yields no less than base, with other entries.\n" in out


def test_older_base_without_gather_accesses_and_with_region_key_exits_2(
    tmp_path, capsys
):
    legacy_entry = {
        "region": {
            "procedure": "m::ib",
            "source_loop_spans": [[1, 4]],
        },
        "entry": {"region_execution": [{"sequential_loops": 0}]},
    }
    older_yield = {
        "compiled": {"ib": 1},
        "host": {},
        "sequential": {},
        "accesses": {"ib::fort_gath1": 1},
        "leaves": [],
        "publishes": [],
    }
    base = write_preparation(
        tmp_path / "base", [legacy_entry], yields=older_yield
    )
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (1, 4)), make_entry("m::ib", (10, 14))],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            },
            {
                "procedure": "m::ib::fort_gath1_count",
                "text": "t = size(p(e)%ip)",
                "access": "read",
            },
        ],
    )

    assert compare_sides(base, head) == OTHER_ENTRIES
    out = capsys.readouterr().out
    assert "Worse than base:" not in out
    assert (
        "Gather cost:\n"
        "  ib: gather runs 2 host statements taking arrays from the device, "
        "1 before\n" in out
    )


def test_matched_entry_sequential_increase_exits_1_beside_added_entry(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4), sequential=0)]
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::ib", (1, 4), sequential=1),
            make_entry("m::ib", (10, 14), sequential=1),
        ],
    )

    assert compare_sides(base, head) == WORSE
    out = capsys.readouterr().out
    assert (
        "Worse than base:\n"
        "  ib: entries run 1 loops one iteration after another, 0 before\n"
        in out
    )


def test_removed_and_added_entry_with_sequential_increase_exits_1(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4), sequential=0)]
    )
    head = write_preparation(
        tmp_path / "head", [make_entry("m::ib", (2, 5), sequential=1)]
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "Worse than base:\n"
        "  ib: entries run 1 loops one iteration after another, 0 before\n"
        in capsys.readouterr().out
    )


def test_gather_increase_without_added_entry_exits_1_with_statements(
    tmp_path, capsys
):
    base = write_preparation(tmp_path / "base", [make_entry("m::ib", (1, 4))])
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (1, 4))],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            }
        ],
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "Worse than base:\n"
        "  ib: gather runs 1 host statements taking arrays from the device, "
        "0 before\n"
        "      c(n) = p(e)%c\n" in capsys.readouterr().out
    )


def test_gather_decrease_reports_as_better(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base",
        [make_entry("m::ib", (1, 4))],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            }
        ],
    )
    head = write_preparation(tmp_path / "head", [make_entry("m::ib", (1, 4))])

    assert compare_sides(base, head) == SAME
    assert (
        "Better than base:\n"
        "  ib: gather runs 0 host statements taking arrays from the device, "
        "1 before\n" in capsys.readouterr().out
    )


def test_leave_in_gather_routine_exits_1(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", [make_entry("m::ib", (1, 4))])
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (1, 4)), make_entry("m::ib", (10, 14))],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "CALL bad(a)",
                "access": "leave",
            }
        ],
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "ib::fort_gath1: 1 host statements end the stay on the device, "
        "0 before" in capsys.readouterr().out
    )


def test_incomplete_preparation_names_revision_and_report(tmp_path):
    base = write_preparation(tmp_path / "base", ENTRIES)
    record = base.preparation / "prepared.json"

    record.write_text(json.dumps({"packages": "packages.json"}))
    with pytest.raises(SetupError) as error:
        read_preparation(base)
    assert str(error.value) == (
        f"the preparation of base ({'0' * 40}) is incomplete: {record} does "
        "not say what the preparation yields, as the record of an older "
        f"compiler does not; its report is in {base.folder}"
    )

    record.unlink()
    with pytest.raises(SetupError, match=f"{record} is missing"):
        read_preparation(base)


def test_entry_without_spans_is_incomplete_preparation(tmp_path):
    base = write_preparation(tmp_path / "base", ENTRIES)
    packages = base.preparation / "packages.json"
    packages.write_text(json.dumps([{"entries": [{"entry_nests": {}}]}]))

    with pytest.raises(
        SetupError, match="is incomplete: a record lacks 'procedure'"
    ):
        read_preparation(base)


def read_environment() -> dict[str, str]:
    """
    Read this process's environment without git's variables.

    The suite may run inside the pre-push hook, where GIT_DIR names another
    repository.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_")
    }


class Repository:
    """A repository with the compiler and the descriptions of benchmarks."""

    def __init__(self, folder: Path):
        self.folder = folder

    def run_git(self, *arguments: str) -> str:
        """Run git in the repository and return what it printed."""
        return subprocess.run(
            ["git", "-C", str(self.folder), *arguments],
            capture_output=True,
            text=True,
            check=True,
            env=read_environment(),
        ).stdout.strip()

    def replace(self, path: str, old: str, new: str) -> None:
        """Replace `old`, which the file at `path` holds, with `new`."""
        file = self.folder / path
        assert old in file.read_text()
        file.write_text(file.read_text().replace(old, new, 1))

    def commit(self, message: str) -> str:
        """Commit every file and return the commit's id."""
        self.run_git("add", "--all")
        self.run_git("commit", "-q", "-m", message)
        return self.run_git("rev-parse", "HEAD")

    def run_check(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run the command in the repository with `arguments`."""
        return subprocess.run(
            [sys.executable, str(self.folder / CHECK_SCRIPT), *arguments],
            cwd=self.folder,
            capture_output=True,
            text=True,
            check=False,
            env=read_environment(),
        )


def make_repository(folder: Path) -> Repository:
    """
    Make a repository whose one commit holds the compiler, the benchmarks and
    the command.
    """
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(folder)],
        check=True,
        env=read_environment(),
    )

    repository = Repository(folder)
    repository.run_git("config", "user.name", "Test")
    repository.run_git("config", "user.email", "test@example.com")
    repository.run_git("config", "commit.gpgsign", "false")
    shutil.copytree(
        ROOT / "compiler",
        folder / "compiler",
        ignore=shutil.ignore_patterns("tests", "_local", "__pycache__"),
    )
    for benchmark in ("cdu", "elmm"):
        shutil.copytree(
            ROOT / "benchmarks" / benchmark, folder / "benchmarks" / benchmark
        )
    (folder / CHECK_SCRIPT).parent.mkdir()
    shutil.copy(ROOT / CHECK_SCRIPT, folder / CHECK_SCRIPT)
    repository.commit("base")
    return repository


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    return make_repository(tmp_path / "repository")


@needs_fortran
def test_commit_with_itself_exits_0_and_working_folder_stays(
    repository, tmp_path
):
    commit = repository.run_git("rev-parse", "HEAD")

    # Changes that are not committed do not count: one that would cost a nest
    # its parallel loop, and one to the compiler's comparison.
    repository.replace(
        "benchmarks/cdu/src/cdu.f90",
        "          arr(i,j,k) = val\n",
        "          arr(i,j,k) = val + 0 * arr(i-1,j,k)\n",
    )
    with (repository.folder / "compiler/resident/yields.py").open("a") as file:
        file.write(
            "\n\n_compare = compare\n\n\n"
            "def compare(*arguments, **keywords):\n"
            "    found = _compare(*arguments, **keywords)\n"
            "    return found._replace(worse=[*found.worse, 'uncommitted'])\n"
        )
    (repository.folder / "notes.txt").write_text("not added\n")
    status = repository.run_git("status", "--porcelain")

    report = tmp_path / "report"
    result = repository.run_check(
        "--base",
        "main",
        "--description",
        CDU,
        "--variant",
        "default",
        "--report",
        str(report),
    )

    assert result.returncode == SAME, result.stdout + result.stderr
    assert result.stdout.startswith(
        f"Base main: {commit}\nHEAD: {commit}\nReport: {report}\n"
    )
    assert "HEAD yields what base main does, with the same entries." in (
        result.stdout
    )
    assert repository.run_git("status", "--porcelain") == status
    for side in ("base", "head"):
        assert (report / side / "preparation" / "prepared.json").is_file()


@needs_fortran
def test_selected_head_with_moved_nests_exits_2_with_entries_listed(
    repository, tmp_path
):
    repository.replace(
        "benchmarks/cdu/src/cdu.f90", "\n", "\n! One line more.\n"
    )
    base = repository.run_git("rev-parse", "HEAD")
    head = repository.commit("Move the nests one line down")

    # Neither the later commit nor local compiler changes may participate.
    repository.replace(
        "compiler/resident/application.py",
        "def load(",
        "raise RuntimeError()\n\ndef load(",
    )
    repository.commit("Break input validation")
    (repository.folder / "compiler/resident/yields.py").write_text(
        "raise RuntimeError()\n"
    )

    result = repository.run_check(
        "--base",
        base,
        "--head",
        head,
        "--description",
        CDU,
        "--variant",
        "default",
        "--report",
        str(tmp_path / "report"),
    )

    assert result.returncode == OTHER_ENTRIES, result.stdout + result.stderr
    assert f"Base {base}: {base}\nHead {head}: {head}\n" in result.stdout
    assert "Entries added (4):\n" in result.stdout
    assert "\n  momentumadvection::set, lines 22-28\n" in result.stdout
    assert "Entries removed (4):\n" in result.stdout
    assert "\n  momentumadvection::set, lines 21-27\n" in result.stdout


@needs_fortran
def test_failed_preparation_exits_3_naming_revision(repository, tmp_path):
    repository.replace(
        "compiler/resident/__main__.py",
        "def main(",
        "raise SystemExit(5)\n\n\ndef main(",
    )
    base = repository.commit("Fail every preparation")
    repository.run_git("revert", "--no-edit", "HEAD")

    report = tmp_path / "report"
    result = repository.run_check(
        "--base",
        base,
        "--description",
        CDU,
        "--variant",
        "default",
        "--report",
        str(report),
    )

    assert result.returncode == CANNOT_COMPARE, result.stdout + result.stderr
    assert result.stderr.startswith(
        f"check_elmm: the preparation of base {base} ({base}) failed with "
        f"exit status 5; its report is in {report / 'base'}"
    )
    assert not (report / "head" / "preparation").exists()


def make_empty_folder(folder: Path) -> Path:
    """Make an empty folder, which is no git checkout."""
    folder.mkdir()
    return folder


def make_other_checkout(folder: Path) -> Path:
    """Make a git checkout that no pinned revision is in."""
    subprocess.run(
        ["git", "init", "-q", str(folder)], check=True, env=read_environment()
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(folder),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "other",
        ],
        check=True,
        env=read_environment(),
    )
    return folder


@pytest.mark.parametrize(
    ("make_input", "message"),
    [
        (None, "Missing --input PoisFFT=PATH, the path of a checkout of "),
        (
            make_empty_folder,
            "Input PoisFFT must be a git checkout",
        ),
        (make_other_checkout, "Input PoisFFT must be based on "),
    ],
    ids=["missing", "no checkout", "other checkout"],
)
def test_wrong_input_exits_3_before_preparing(
    repository, tmp_path, make_input, message
):
    inputs = []
    if make_input is not None:
        path = make_input(tmp_path / "input")
        for name in ("elmm", "PoisFFT", "VkFFT", "solver"):
            inputs += ["--input", f"{name}={path}"]

    report = tmp_path / "report"
    result = repository.run_check(
        "--base", "main", "--report", str(report), *inputs
    )

    assert result.returncode == CANNOT_COMPARE, result.stdout + result.stderr
    assert result.stderr.startswith(f"check_elmm: {message}")
    assert not (report / "base" / "preparation").exists()


def test_wrong_command_line_exits_3(repository):
    result = repository.run_check("--variant", "dp")

    assert result.returncode == CANNOT_COMPARE
    assert "--base" in result.stderr


@pytest.mark.parametrize("option", ["--base", "--head"])
def test_unknown_revision_exits_3_before_preparing(repository, option):
    result = repository.run_check("--base", "main", option, "no-such-branch")
    assert "Preparing" not in result.stdout

    assert result.returncode == CANNOT_COMPARE
    assert "this repository has no commit `no-such-branch`" in result.stderr
