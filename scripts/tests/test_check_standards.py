"""
`scripts/check_standards.py` and its flags, run on temporary repositories.

Each repository has this repository's `pyproject.toml`, so the check uses the
tracked line limit.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = ROOT / "scripts" / "check_standards.py"

# Each source has one violation of one rule.
LONG_COMMENT = "# " + "x" * 79 + "\n"
POSITIONAL_READ = """\
from fparser.two.utils import Base


def inspect(call: Base):
    return call.items[0]
"""
FORTRAN = """\
SOURCE = "\\n".join(["subroutine f(a)", "end subroutine f"])
"""
SUMMARY_HEADER = "rule                          violations  files\n"


class Repository:
    """An empty repository with this repository's settings."""

    def __init__(self, folder: Path):
        self.folder = folder

    def run_git(self, *arguments: str) -> str:
        """Run git in the repository and return what it printed."""
        return subprocess.run(
            ["git", "-C", str(self.folder), *arguments],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def write(self, path: str, text: str | bytes) -> None:
        """Write `text` to the file at `path` in the repository."""
        file = self.folder / path
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            file.write_bytes(text)
        else:
            file.write_text(text)

    def stage(self, path: str, text: str | bytes) -> None:
        """Write `text` to `path` and stage it."""
        self.write(path, text)
        self.run_git("add", path)

    def commit(self) -> str:
        """Commit staged changes and return the commit's id."""
        self.run_git(
            "-c",
            "user.name=Tester",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "Change modules",
        )
        return self.run_git("rev-parse", "HEAD").strip()

    def run_check(
        self, *arguments: str, folder: str = "."
    ) -> subprocess.CompletedProcess[str]:
        """Run the check with `arguments` from `folder` of the repository."""
        return subprocess.run(
            [sys.executable, str(CHECK_SCRIPT), *arguments],
            cwd=self.folder / folder,
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repository:
    """Set up a repository outside any repository this suite runs in."""
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("STANDARDS_BASE", raising=False)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    return Repository(tmp_path)


@pytest.mark.parametrize(
    "arguments",
    [["--bogus"], ["--all", "--bogus"], ["compiler"], ["--su"], ["--al"]],
)
def test_invalid_arguments_exit_2(repository: Repository, arguments: list[str]):
    repository.write("compiler/code.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""


def test_all_reads_working_folder(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/edited.py", "answer = 42\n")
    repository.stage("compiler/deleted.py", "answer = 42\n")
    repository.stage("compiler/tests/old.py", LONG_COMMENT)
    repository.stage(".gitignore", "ignored.py\n")
    base = repository.commit()
    repository.stage("compiler/fixed.py", LONG_COMMENT)
    repository.write("compiler/fixed.py", "answer = 42\n")
    repository.write("compiler/edited.py", "answer = 42\n" + LONG_COMMENT)
    (repository.folder / "compiler/deleted.py").unlink()
    repository.write("compiler/new/untracked.py", LONG_COMMENT)
    repository.write("compiler/ignored.py", LONG_COMMENT)
    repository.write("other/outside.py", LONG_COMMENT)
    (repository.folder / "compiler/link.py").symlink_to("../other/outside.py")

    # The incremental check reads what is staged, not the working folder.
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/fixed.py:1: wrap at 80 columns\n"

    # `--all` ignores the base of the incremental check.
    monkeypatch.setenv("STANDARDS_BASE", base)
    result = repository.run_check("--all")

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        "compiler/edited.py:2: wrap at 80 columns",
        "compiler/new/untracked.py:1: wrap at 80 columns",
        "compiler/tests/old.py:1: wrap at 80 columns",
    ]


@pytest.mark.parametrize("arguments", [["--summary"], ["--all", "--summary"]])
def test_summary_counts_violations_and_files(
    repository: Repository, arguments: list[str]
):
    repository.stage(
        "compiler/two_rules.py", POSITIONAL_READ + LONG_COMMENT + LONG_COMMENT
    )
    repository.stage("compiler/fortran.py", FORTRAN)
    repository.stage("compiler/tests/long.py", LONG_COMMENT)
    repository.stage("compiler/clean.py", "answer = 42\n")

    result = repository.run_check(*arguments)

    assert result.returncode == 1, result.stderr
    assert result.stdout == (
        SUMMARY_HEADER + "comment and docstring length           3      2\n"
        "positional fparser reads               1      1\n"
        "Fortran built without dedent           1      1\n"
        "glossary terms                         0      0\n"
        "articles in test names                 0      0\n"
        "total                                  5      3\n"
        "files scanned: 4\n"
    )


FLAGS = [[], ["--summary"], ["--all"], ["--all", "--summary"]]


@pytest.mark.parametrize("arguments", FLAGS)
@pytest.mark.parametrize("modules", [0, 2])
def test_clean_scan_passes(
    repository: Repository, arguments: list[str], modules: int
):
    for number in range(modules):
        repository.stage(f"compiler/clean{number}.py", "answer = 42\n")

    result = repository.run_check(*arguments)

    assert result.returncode == 0, result.stderr
    if "--summary" in arguments:
        assert result.stdout == (
            SUMMARY_HEADER + "comment and docstring length           0      0\n"
            "positional fparser reads               0      0\n"
            "Fortran built without dedent           0      0\n"
            "glossary terms                         0      0\n"
            "articles in test names                 0      0\n"
            "total                                  0      0\n"
            f"files scanned: {modules}\n"
        )
    else:
        assert result.stdout == ""


@pytest.mark.parametrize("arguments", FLAGS)
def test_unparsable_module_exits_2(
    repository: Repository, arguments: list[str]
):
    repository.stage("compiler/broken.py", "def f(:\n")
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert "compiler/broken.py:1:" in result.stderr
    assert "Traceback" not in result.stderr
    if "--summary" in arguments:
        assert "comment and docstring length           1      1" in (
            result.stdout
        )
    else:
        assert result.stdout == "compiler/long.py:1: wrap at 80 columns\n"


def test_unparsable_previous_text_exits_2(repository: Repository):
    repository.stage("compiler/fixed.py", "def f(:\n")
    repository.commit()
    # The previous text is read only to match findings of the new one.
    repository.stage("compiler/fixed.py", LONG_COMMENT)

    result = repository.run_check()

    assert result.returncode == 2, result.stderr
    assert "compiler/fixed.py" in result.stderr
    assert "Traceback" not in result.stderr


def test_unknown_base_exits_2(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/long.py", LONG_COMMENT)
    monkeypatch.setenv("STANDARDS_BASE", "no-such-revision")

    result = repository.run_check()

    assert result.returncode == 2, result.stderr
    assert "Traceback" not in result.stderr


def test_missing_settings_exit_2(repository: Repository):
    repository.write("compiler/long.py", LONG_COMMENT)
    (repository.folder / "pyproject.toml").unlink()

    result = repository.run_check("--all")

    assert result.returncode == 2, result.stderr
    assert "pyproject.toml" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_check_from_subfolder_reads_whole_repository(
    repository: Repository, arguments: list[str]
):
    repository.stage("compiler/tests/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments, folder="compiler/tests")

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/tests/long.py:1: wrap at 80 columns\n"


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_module_not_utf8_exits_2(repository: Repository, arguments: list[str]):
    repository.stage("compiler/latin.py", "# \xe9\n".encode("latin-1"))
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert "compiler/latin.py" in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == "compiler/long.py:1: wrap at 80 columns\n"


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_links_are_not_modules(repository: Repository, arguments: list[str]):
    repository.write("other/outside.py", LONG_COMMENT)
    (repository.folder / "compiler").mkdir()
    (repository.folder / "compiler/link.py").symlink_to("../other/outside.py")
    repository.run_git("add", "compiler/link.py")
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments, "--summary")

    assert result.returncode == 1, result.stderr
    assert result.stdout.endswith("files scanned: 1\n")


def test_incremental_check_skips_existing_positional_read_in_tests(
    repository: Repository,
):
    repository.stage("compiler/tests/example.py", POSITIONAL_READ)
    repository.commit()
    repository.stage(
        "compiler/tests/example.py", POSITIONAL_READ + LONG_COMMENT
    )

    incremental = repository.run_check()
    assert incremental.returncode == 1, incremental.stderr
    assert (
        incremental.stdout
        == "compiler/tests/example.py:6: wrap at 80 columns\n"
    )

    whole = repository.run_check("--all")
    assert whole.returncode == 1, whole.stderr
    assert whole.stdout.splitlines() == [
        "compiler/tests/example.py:5: use get_designator(call)",
        "compiler/tests/example.py:6: wrap at 80 columns",
    ]


def test_incremental_mode_allows_moved_positional_read_and_flags_new_one(
    repository: Repository,
):
    repository.stage("compiler/example.py", POSITIONAL_READ)
    repository.commit()

    moved = "\n\n" + POSITIONAL_READ
    repository.stage("compiler/example.py", moved)
    result = repository.run_check()
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""

    added = moved + "\n\ndef extra(call: Base):\n    return call.items[0]\n"
    repository.stage("compiler/example.py", added)
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout == (
        "compiler/example.py:11: use get_designator(call)\n"
    )


def test_commit_checks_revision_without_reading_index_or_working_folder(
    repository: Repository,
):
    repository.stage("compiler/code.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/code.py", LONG_COMMENT)
    topic = repository.commit()

    # Stage a clean fix and write another violation to the working folder.
    repository.stage("compiler/code.py", "answer = 2\n")
    repository.write("compiler/code.py", POSITIONAL_READ)
    cached_before = repository.run_git("diff", "--cached")
    working_before = (repository.folder / "compiler/code.py").read_text()

    result = repository.run_check("--base", base, "--commit", topic)

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/code.py:1: wrap at 80 columns\n"
    assert repository.run_git("diff", "--cached") == cached_before
    assert (repository.folder / "compiler/code.py").read_text() == (
        working_before
    )


def test_clean_commit_ignores_staged_and_working_folder_violations(
    repository: Repository,
):
    repository.stage("compiler/code.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/code.py", "answer = 2\n")
    topic = repository.commit()

    repository.stage("compiler/code.py", LONG_COMMENT)
    repository.write("compiler/code.py", POSITIONAL_READ)

    result = repository.run_check("--base", base, "--commit", topic)

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_commit_ignores_moved_and_renamed_existing_findings(
    repository: Repository,
):
    repository.stage("compiler/old.py", LONG_COMMENT + "answer = 1\n")
    base = repository.commit()
    repository.run_git("rm", "-q", "compiler/old.py")
    repository.stage("compiler/new.py", "answer = 1\n" + LONG_COMMENT)
    moved = repository.commit()

    clean = repository.run_check("--base", base, "--commit", moved)
    assert clean.returncode == 0, clean.stderr
    assert clean.stdout == ""

    repository.stage("compiler/new.py", "answer = 1\n" + LONG_COMMENT * 2)
    added = repository.commit()
    failing = repository.run_check("--base", base, "--commit", added)
    assert failing.returncode == 1, failing.stderr
    assert failing.stdout == "compiler/new.py:3: wrap at 80 columns\n"


def test_commit_summarizes_and_skips_links(repository: Repository):
    repository.stage("compiler/base.py", "answer = 1\n")
    base = repository.commit()
    repository.write("other/outside.py", LONG_COMMENT)
    repository.run_git("add", "other/outside.py")
    (repository.folder / "compiler/link.py").symlink_to("../other/outside.py")
    repository.run_git("add", "compiler/link.py")
    repository.stage("compiler/long.py", LONG_COMMENT)
    topic = repository.commit()

    result = repository.run_check(
        "--base", base, "--commit", topic, "--summary"
    )

    assert result.returncode == 1, result.stderr
    assert result.stdout == (
        SUMMARY_HEADER + "comment and docstring length           1      1\n"
        "positional fparser reads               0      0\n"
        "Fortran built without dedent           0      0\n"
        "glossary terms                         0      0\n"
        "articles in test names                 0      0\n"
        "total                                  1      1\n"
        "files scanned: 1\n"
    )


@pytest.mark.parametrize(
    ("base_text", "commit_text"),
    [
        ("answer = 1\n", "def f(:\n"),
        ("def f(:\n", LONG_COMMENT),
        ("answer = 1\n", "# \xe9\n".encode("latin-1")),
    ],
)
def test_commit_errors_exit_2(
    repository: Repository,
    base_text: str | bytes,
    commit_text: str | bytes,
):
    repository.stage("compiler/code.py", base_text)
    base = repository.commit()
    repository.stage("compiler/code.py", commit_text)
    topic = repository.commit()

    result = repository.run_check("--base", base, "--commit", topic)

    assert result.returncode == 2, result.stderr
    assert "compiler/code.py" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("base_arg", "commit_arg"),
    [("no-such-base", "HEAD"), ("HEAD", "no-such-commit")],
)
def test_commit_unknown_revision_exits_2(
    repository: Repository, base_arg: str, commit_arg: str
):
    repository.stage("compiler/code.py", "answer = 1\n")
    repository.commit()

    result = repository.run_check("--base", base_arg, "--commit", commit_arg)

    assert result.returncode == 2, result.stderr
    assert "Traceback" not in result.stderr


def test_base_flag_checks_staged_and_overrides_env(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/code.py", LONG_COMMENT)
    with_violation = repository.commit()
    repository.stage("compiler/code.py", "answer = 1\n")
    clean_base = repository.commit()
    repository.stage("compiler/code.py", LONG_COMMENT)

    # STANDARDS_BASE already contains the violation, --base does not.
    monkeypatch.setenv("STANDARDS_BASE", with_violation)
    result = repository.run_check("--base", clean_base)

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/code.py:1: wrap at 80 columns\n"


def test_commit_uses_standards_base_env(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/code.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/code.py", LONG_COMMENT)
    topic = repository.commit()
    monkeypatch.setenv("STANDARDS_BASE", base)

    result = repository.run_check("--commit", topic)

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/code.py:1: wrap at 80 columns\n"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--commit", "HEAD"],
        ["--all", "--base", "HEAD"],
        ["--all", "--commit", "HEAD"],
        ["--base", ""],
        ["--commit", ""],
        ["--ba", "HEAD"],
        ["--co", "HEAD"],
    ],
)
def test_invalid_revision_arguments_exit_2(
    repository: Repository, arguments: list[str]
):
    repository.stage("compiler/code.py", "answer = 1\n")
    repository.commit()

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""


def test_glossary_controls_avoided_names(repository: Repository):
    repository.stage("compiler/code.py", "read_heading = 1\n")
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")

    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert (
        result.stdout == 'compiler/code.py:1: use Header instead of "heading"\n'
    )

    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: title\n")
    result = repository.run_check()
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_compare_glossary_findings_in_index_and_commits(repository: Repository):
    path = "compiler/code.py"
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    repository.stage(path, "read_heading()\n")
    base = repository.commit()

    moved = "start()\nread_heading()\n"
    repository.stage(path, moved)
    repository.write(path, moved + "read_heading()\n")
    clean = repository.run_check()
    assert clean.returncode == 0, clean.stderr
    tip = repository.commit()
    assert repository.run_check("--base", base, "--commit", tip).returncode == 0

    repository.stage(path, moved + "read_heading()\n")
    repository.write(path, moved)
    staged = repository.run_check()
    expected = 'compiler/code.py:3: use Header instead of "heading"\n'
    assert staged.returncode == 1, staged.stderr
    assert staged.stdout == expected

    tip = repository.commit()
    repository.write("GLOSSARY.md", "**Header**:\n_Avoid_: title\n")
    result = repository.run_check("--base", base, "--commit", tip)
    assert result.returncode == 1, result.stderr
    assert result.stdout == expected


def test_preferred_terms_protect_only_their_own_words(repository: Repository):
    repository.stage(
        "GLOSSARY.md",
        "**Outside code**:\n_Avoid_: library\n\n"
        "**Runtime library**:\n\n"
        "**Embedded helper**:\n\n"
        "**Pruned copy**:\n_Avoid_: helper version\n",
    )
    repository.stage(
        "compiler/code.py",
        '"""Runtime libraries and an embedded helper version."""\n'
        'runtime_library = "library"\n'
        "library = 1\n",
    )

    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        'compiler/code.py:1: use Pruned copy instead of "helper version"',
        'compiler/code.py:3: use Outside code instead of "library"',
    ]


def test_multiline_docstring_keeps_existing_findings(repository: Repository):
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    path = "compiler/code.py"
    repository.stage(path, '"""Read\nthe heading.\n"""\n')
    repository.commit()
    repository.stage(path, '"""Read another line before\nthe heading.\n"""\n')
    result = repository.run_check()
    assert result.returncode == 0, result.stdout


def test_unicode_in_comments_keeps_word_boundaries(repository: Repository):
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    repository.stage("compiler/code.py", "# HEADİNG préheading HEADING\n")

    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert (
        result.stdout == 'compiler/code.py:1: use Header instead of "HEADING"\n'
    )


def test_joined_docstrings_and_comments_keep_source_lines(
    repository: Repository,
):
    repository.stage(
        "GLOSSARY.md",
        "**Pruned copy**:\n_Avoid_: helper version\n\n"
        "**Header**:\n_Avoid_: heading\n",
    )
    repository.stage(
        "compiler/code.py",
        '("Read helper "  # heading\n'
        ' "versions.\\nHeading.")\n'
        "# helper\n"
        "# version\n"
        "data = 'helper version'\n"
        "# helper\n\n"
        "# version\n",
    )
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        'compiler/code.py:1: use Header instead of "heading"',
        'compiler/code.py:1: use Pruned copy instead of "helper versions"',
        'compiler/code.py:2: use Header instead of "Heading"',
        'compiler/code.py:3: use Pruned copy instead of "helper version"',
    ]


def test_docstring_continuation_keeps_physical_line(repository: Repository):
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    repository.stage(
        "compiler/code.py",
        '"""\\\nFirst heading.\nRead\\nthe heading.\n"""\n',
    )
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        'compiler/code.py:2: use Header instead of "heading"',
        'compiler/code.py:3: use Header instead of "heading"',
    ]


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_reports_articles_in_test_names(
    repository: Repository, arguments: list[str]
):
    repository.stage(
        "compiler/tests/test_first.py", "def test_a_loop(): pass\n"
    )
    repository.stage(
        "scripts/tests/test_middle.py",
        LONG_COMMENT + "async def test_reads_an_array(): pass\n",
    )
    repository.stage(
        "containers/tests/test_last.py",
        LONG_COMMENT + "class TestNames:\n"
        "    def test_ends_in_the(self): pass\n"
        "    def test_another_then(self): pass\n"
        "    def read_the_file(self): pass\n",
    )
    repository.stage("compiler/code.py", "def test_the_helper(): pass\n")

    result = repository.run_check(*arguments)

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        "compiler/tests/test_first.py:1: drop articles from test name",
        "containers/tests/test_last.py:3: drop articles from test name",
        "scripts/tests/test_middle.py:1: wrap at 80 columns",
        "scripts/tests/test_middle.py:2: drop articles from test name",
    ]


def test_script_width_checks_only_new_prose(repository: Repository):
    path = "scripts/tools/run.py"
    repository.stage(path, LONG_COMMENT)
    base = repository.commit()

    docstring = '"""' + "x" * 75 + '"""\n'
    repository.stage(path, docstring + LONG_COMMENT + POSITIONAL_READ + FORTRAN)
    staged = repository.run_check()
    topic = repository.commit()
    repository.write(path, "answer = 42\n")
    committed = repository.run_check("--base", base, "--commit", topic)

    for result in (staged, committed):
        assert result.returncode == 1, result.stderr
        assert result.stdout == f"{path}:1: wrap at 80 columns\n"


def test_summary_counts_only_new_test_names_with_articles(
    repository: Repository,
):
    path = "scripts/tests/test_loops.py"
    previous = "def test_a_loop(): pass\n"
    repository.stage(path, previous)
    repository.commit()
    repository.stage(
        path, "def test_the_loop_in_a_routine(): pass\n" + previous
    )

    result = repository.run_check("--summary")

    assert result.returncode == 1, result.stderr
    assert "articles in test names                 1      1\n" in result.stdout


def test_moving_module_into_tests_exposes_articles(repository: Repository):
    repository.stage("compiler/loops.py", "def test_a_loop(): pass\n")
    repository.commit()
    repository.run_git("rm", "compiler/loops.py")
    repository.stage(
        "compiler/tests/test_loops.py", "def test_a_loop(): pass\n"
    )

    result = repository.run_check()

    assert result.returncode == 1, result.stderr
    assert "compiler/tests/test_loops.py:1: drop articles" in result.stdout
