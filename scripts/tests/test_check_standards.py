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
from typing import NamedTuple

import pytest

from scripts import check_standards
from scripts.tests.git_support import (
    COMMENT_WIDTH,
    LONG_COMMENT,
    ROOT,
    WRAP_MESSAGE,
    read_environment,
    write_comment,
)
from scripts.tests.git_support import Repository as GitRepository

CHECK_SCRIPT = ROOT / "scripts" / "check_standards.py"

# Each source has one violation of one rule.
POSITIONAL_READ = """\
from fparser.two.utils import Base


def inspect(call: Base):
    return call.items[0]
"""
FORTRAN = """\
SOURCE = "\\n".join(["subroutine f(a)", "end subroutine f"])
"""
FIRST_LISTED = 'next(path.glob("*.f90"))\n'
TWO_SENTENCES = "# It is local. It hides another.\n"

# What the checker says about a comment line with two sentences.
SPLIT_MESSAGE = "start each sentence on its own comment line"

SUMMARY_HEADER = "rule                          violations  files\n"


class Repository(GitRepository):
    """An empty repository with this repository's settings."""

    def run_check(
        self, *arguments: str, folder: str = ".", base: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run the check with `arguments` from `folder` of the repository."""
        return self.run_script(
            sys.executable,
            CHECK_SCRIPT,
            *arguments,
            folder=folder,
            env={"STANDARDS_BASE": base} if base else None,
        )


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    repository = Repository(tmp_path)
    repository.init()
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    return repository


@pytest.mark.parametrize(
    "arguments",
    [["--bogus"], ["--all", "--bogus"], ["compiler"], ["--su"], ["--al"]],
)
def test_invalid_arguments_exit_2(repository: Repository, arguments: list[str]):
    repository.write("compiler/code.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""


def test_all_reads_working_folder(repository: Repository):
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

    # The staged check reads the index, not the working folder.
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout == f"compiler/fixed.py:1: {WRAP_MESSAGE}\n"

    # `--all` ignores STANDARDS_BASE.
    result = repository.run_check("--all", base=base)

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        f"compiler/edited.py:2: {WRAP_MESSAGE}",
        f"compiler/new/untracked.py:1: {WRAP_MESSAGE}",
        f"compiler/tests/old.py:1: {WRAP_MESSAGE}",
    ]


@pytest.mark.parametrize("limit", [COMMENT_WIDTH, 60, 100])
def test_boundary_and_message_follow_max_doc_length(
    repository: Repository, limit: int
):
    settings = (ROOT / "pyproject.toml").read_text()
    setting = f"max-doc-length = {COMMENT_WIDTH}\n"
    assert settings.count(setting) == 1
    repository.write(
        "pyproject.toml",
        settings.replace(setting, f"max-doc-length = {limit}\n"),
    )

    repository.stage("compiler/code.py", write_comment(limit))
    result = repository.run_check()
    assert (result.returncode, result.stdout) == (0, ""), result.stderr

    repository.stage("compiler/code.py", write_comment(limit + 1))
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout == f"compiler/code.py:1: wrap at {limit} columns\n"


@pytest.mark.parametrize("arguments", [["--summary"], ["--all", "--summary"]])
def test_summary_counts_violations_and_files(
    repository: Repository, arguments: list[str]
):
    repository.stage(
        "compiler/two_rules.py", POSITIONAL_READ + LONG_COMMENT + LONG_COMMENT
    )
    repository.stage("compiler/fortran.py", FORTRAN + TWO_SENTENCES)
    repository.stage("compiler/tests/long.py", LONG_COMMENT + FIRST_LISTED)
    repository.stage("containers/tests/support.py", FIRST_LISTED * 2)
    repository.stage("compiler/clean.py", FIRST_LISTED)
    repository.stage("scripts/tests/support.py", FIRST_LISTED)

    result = repository.run_check(*arguments)

    assert result.returncode == 1, result.stderr
    assert result.stdout == (
        SUMMARY_HEADER + "comment and docstring length           3      2\n"
        "sentences per comment line             1      1\n"
        "positional fparser reads               1      1\n"
        "Fortran built without dedent           1      1\n"
        "glossary terms                         0      0\n"
        "articles in test names                 0      0\n"
        "directory listing order                3      2\n"
        "total                                  9      4\n"
        "files scanned: 6\n"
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
            "sentences per comment line             0      0\n"
            "positional fparser reads               0      0\n"
            "Fortran built without dedent           0      0\n"
            "glossary terms                         0      0\n"
            "articles in test names                 0      0\n"
            "directory listing order                0      0\n"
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
        assert result.stdout == f"compiler/long.py:1: {WRAP_MESSAGE}\n"


def test_repaired_module_reports_its_findings(repository: Repository):
    repository.stage("compiler/fixed.py", "def f(:\n")
    repository.commit()
    repository.stage("compiler/fixed.py", LONG_COMMENT)

    result = repository.run_check()

    assert result.returncode == 1, result.stderr
    assert result.stdout == f"compiler/fixed.py:1: {WRAP_MESSAGE}\n"
    assert result.stderr == ""


def test_unknown_base_exits_2(repository: Repository):
    repository.stage("compiler/long.py", LONG_COMMENT)
    result = repository.run_check(base="no-such-revision")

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
    assert result.stdout == f"compiler/tests/long.py:1: {WRAP_MESSAGE}\n"


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_module_not_utf8_exits_2(repository: Repository, arguments: list[str]):
    repository.stage("compiler/latin.py", "# \xe9\n".encode("latin-1"))
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert "compiler/latin.py" in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == f"compiler/long.py:1: {WRAP_MESSAGE}\n"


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


def test_staged_module_reports_findings_it_already_had(repository: Repository):
    repository.stage("compiler/tests/example.py", POSITIONAL_READ)
    repository.commit()
    repository.stage(
        "compiler/tests/example.py", POSITIONAL_READ + LONG_COMMENT
    )

    for arguments in ([], ["--all"]):
        result = repository.run_check(*arguments)

        assert result.returncode == 1, result.stderr
        assert result.stdout.splitlines() == [
            "compiler/tests/example.py:5: use get_designator(call)",
            f"compiler/tests/example.py:6: {WRAP_MESSAGE}",
        ]


@pytest.mark.parametrize(
    ("copies", "lines"), [(1, [2]), (2, [2, 3])], ids=["moved", "duplicate"]
)
def test_reports_moved_and_duplicate_findings(
    repository: Repository, copies: int, lines: list[int]
):
    path = "compiler/example.py"
    repository.stage(path, LONG_COMMENT + "answer = 42\n")
    base = repository.commit()
    repository.stage(path, "answer = 42\n" + LONG_COMMENT * copies)

    staged = repository.run_check()
    tip = repository.commit()
    ci = repository.run_check(base=base)
    committed = repository.run_check("--base", base, "--commit", tip)

    for result in (staged, ci, committed):
        assert result.returncode == 1, result.stderr
        assert result.stdout.splitlines() == [
            f"{path}:{line}: {WRAP_MESSAGE}" for line in lines
        ]


def test_clean_index_ignores_unstaged_violation(repository: Repository):
    repository.stage("compiler/code.py", "answer = 1\n")
    repository.commit()
    repository.stage("compiler/code.py", "answer = 2\n")
    repository.write("compiler/code.py", LONG_COMMENT)

    result = repository.run_check()

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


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
    assert result.stdout == f"compiler/code.py:1: {WRAP_MESSAGE}\n"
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


def test_renamed_module_reports_its_findings(repository: Repository):
    repository.stage("compiler/old.py", LONG_COMMENT + "answer = 1\n")
    base = repository.commit()
    repository.run_git("mv", "compiler/old.py", "compiler/new.py")

    staged = repository.run_check()
    tip = repository.commit()
    committed = repository.run_check("--base", base, "--commit", tip)

    for result in (staged, committed):
        assert result.returncode == 1, result.stderr
        assert result.stdout == f"compiler/new.py:1: {WRAP_MESSAGE}\n"


def test_commit_summarizes_and_skips_links(repository: Repository):
    repository.stage("compiler/base.py", "answer = 1\n")
    base = repository.commit()
    repository.write("other/outside.py", LONG_COMMENT)
    repository.run_git("add", "other/outside.py")
    (repository.folder / "compiler/link.py").symlink_to("../other/outside.py")
    repository.run_git("add", "compiler/link.py")
    repository.stage("compiler/tests/long.py", LONG_COMMENT + FIRST_LISTED)
    topic = repository.commit()
    repository.write("compiler/tests/long.py", "")

    result = repository.run_check(
        "--base", base, "--commit", topic, "--summary"
    )

    assert result.returncode == 1, result.stderr
    assert result.stdout == (
        SUMMARY_HEADER + "comment and docstring length           1      1\n"
        "sentences per comment line             0      0\n"
        "positional fparser reads               0      0\n"
        "Fortran built without dedent           0      0\n"
        "glossary terms                         0      0\n"
        "articles in test names                 0      0\n"
        "directory listing order                1      1\n"
        "total                                  2      1\n"
        "files scanned: 1\n"
    )


@pytest.mark.parametrize("text", ["def f(:\n", "# \xe9\n".encode("latin-1")])
def test_commit_errors_exit_2(repository: Repository, text: str | bytes):
    repository.stage("compiler/code.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/code.py", text)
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


def test_base_flag_checks_staged_and_overrides_env(repository: Repository):
    repository.stage("compiler/code.py", LONG_COMMENT)
    with_violation = repository.commit()
    repository.stage("compiler/code.py", "answer = 1\n")
    clean_base = repository.commit()
    repository.stage("compiler/code.py", LONG_COMMENT)

    # STANDARDS_BASE already contains the violation, --base does not.
    result = repository.run_check("--base", clean_base, base=with_violation)

    assert result.returncode == 1, result.stderr
    assert result.stdout == f"compiler/code.py:1: {WRAP_MESSAGE}\n"


def test_commit_uses_standards_base_env(repository: Repository):
    repository.stage("compiler/code.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/code.py", LONG_COMMENT)
    topic = repository.commit()
    result = repository.run_check("--commit", topic, base=base)

    assert result.returncode == 1, result.stderr
    assert result.stdout == f"compiler/code.py:1: {WRAP_MESSAGE}\n"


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


def test_all_reports_only_ftc_wording_beside_fortran(repository: Repository):
    repository.write("GLOSSARY.md", (ROOT / "GLOSSARY.md").read_text())
    repository.write(
        "compiler/code.py",
        '''"""Read a PROCEDURE statement from a Procedure_Stmt.

For ``procedure(work_i), pointer :: p``, find the procedure.
"""
# ``procedure, pass(self) :: grow`` binds a procedure.
# ``procedure :: add`` and ``module procedure add``
selected_procedures = []
''',
    )

    result = repository.run_check("--all")

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        'compiler/code.py:3: use Routine instead of "procedure"',
        'compiler/code.py:5: use Routine instead of "procedure"',
        'compiler/code.py:7: use Selected routine instead of "selected_procedures"',
    ]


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


def test_glossary_findings_come_from_checked_snapshot(repository: Repository):
    path = "compiler/code.py"
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    repository.stage(path, "start()\n")
    base = repository.commit()

    repository.stage(path, "start()\nread_heading()\n")
    repository.write(path, "start()\n")
    staged = repository.run_check()
    tip = repository.commit()
    repository.write("GLOSSARY.md", "**Header**:\n_Avoid_: title\n")
    committed = repository.run_check("--base", base, "--commit", tip)

    for result in (staged, committed):
        assert result.returncode == 1, result.stderr
        assert result.stdout == (f'{path}:2: use Header instead of "heading"\n')


class GlossaryChange(NamedTuple):
    before: str
    after: str
    findings: list[str]

    # Modules read, including `compiler/edited.py`.
    scanned: int


HEADER_AVOIDS_TITLE = "**Header**:\n_Avoid_: title\n"
HEADER_AVOIDS_HEADING = "**Header**:\n_Avoid_: heading\n"
HEADING_FINDING = 'compiler/tests/example.py:1: use Header instead of "heading"'


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            GlossaryChange(
                HEADER_AVOIDS_TITLE, HEADER_AVOIDS_HEADING, [HEADING_FINDING], 2
            ),
            id="new_avoided_word",
        ),
        pytest.param(
            GlossaryChange("", HEADER_AVOIDS_HEADING, [HEADING_FINDING], 2),
            id="new_entry",
        ),
        pytest.param(
            GlossaryChange(
                HEADER_AVOIDS_HEADING + "\n**Read heading**:\n",
                HEADER_AVOIDS_HEADING,
                [HEADING_FINDING],
                2,
            ),
            id="removed_preferred_term",
        ),
        pytest.param(
            GlossaryChange(
                HEADER_AVOIDS_TITLE,
                "**Header**:\nFirst line.\n_Avoid_: title\n",
                [],
                1,
            ),
            id="same_words",
        ),
    ],
)
def test_glossary_change_rechecks_unchanged_modules(
    repository: Repository, change: GlossaryChange
):
    repository.stage("GLOSSARY.md", change.before)

    # Only the glossary rule depends on the glossary.
    repository.stage(
        "compiler/tests/example.py",
        "read_heading = 1\n" + LONG_COMMENT + FIRST_LISTED,
    )

    repository.stage("compiler/edited.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/edited.py", "answer = 2\n")
    repository.stage("GLOSSARY.md", change.after)

    # Unstaged edits hide neither the module nor the glossary.
    repository.write("compiler/tests/example.py", "answer = 1\n")
    repository.write("GLOSSARY.md", change.before)
    staged = repository.run_check()
    staged_summary = repository.run_check("--summary")
    tip = repository.commit()
    committed = repository.run_check("--base", base, "--commit", tip)

    for result in (staged, committed):
        assert result.returncode == bool(change.findings), result.stderr
        assert result.stdout.splitlines() == change.findings
    assert staged_summary.stdout.endswith(f"files scanned: {change.scanned}\n")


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
        f"scripts/tests/test_middle.py:1: {WRAP_MESSAGE}",
        "scripts/tests/test_middle.py:2: drop articles from test name",
    ]


def test_scripts_follow_only_comment_rules(repository: Repository):
    path = "scripts/tools/run.py"
    repository.stage(path, "answer = 42\n")
    base = repository.commit()

    docstring = '"""'.ljust(COMMENT_WIDTH - 2, "x") + '"""\n'
    repository.stage(
        path,
        docstring + LONG_COMMENT + TWO_SENTENCES + POSITIONAL_READ + FORTRAN,
    )
    staged = repository.run_check()
    topic = repository.commit()
    repository.write(path, "answer = 42\n")
    committed = repository.run_check("--base", base, "--commit", topic)

    for result in (staged, committed):
        assert result.returncode == 1, result.stderr
        assert result.stdout.splitlines() == [
            f"{path}:1: {WRAP_MESSAGE}",
            f"{path}:2: {WRAP_MESSAGE}",
            f"{path}:3: {SPLIT_MESSAGE}",
        ]


@pytest.mark.parametrize(
    "line",
    [
        "# It is local. It hides another.",
        "# of the module. Another sentence goes on in the next line,",
        "# Is it local? Then skip it.",
        "# It reads `a`. `b` stays.",
        "# It holds a REAL. Others stay.",
        "# It calls f(x). The result is local.",
        "answer = 42  # It is local. It hides another.",
    ],
)
def test_reports_second_sentence_on_comment_line(
    repository: Repository, line: str
):
    repository.stage("compiler/code.py", f"# One.\n{line}\n")

    result = repository.run_check()

    assert result.returncode == 1, result.stderr
    assert result.stdout == f"compiler/code.py:2: {SPLIT_MESSAGE}\n"


@pytest.mark.parametrize(
    "text",
    [
        "# It is local.\n# It hides another.",
        "# Some attributes, e.g. POINTER, or none.",
        "# The case where a .and. B holds.",
        "# 1. Read the name.",
        "# The rest... Nothing follows.",
        '"""It is local. It hides another."""',
        'TEXT = "# It is local. It hides another."',
    ],
)
def test_allows_one_sentence_per_comment_line(
    repository: Repository, text: str
):
    repository.stage("compiler/code.py", f"{text}\n")

    result = repository.run_check()

    assert (result.returncode, result.stdout) == (0, ""), result.stderr


def test_summary_counts_test_names_with_articles(repository: Repository):
    repository.stage(
        "scripts/tests/test_loops.py",
        "def test_the_loop_in_a_routine(): pass\ndef test_a_loop(): pass\n",
    )

    result = repository.run_check("--summary")

    assert result.returncode == 1, result.stderr
    assert "articles in test names                 2      1\n" in result.stdout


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


MODULE = "compiler/tests/example.py"


def collect_corrections(source: str) -> dict[int, str]:
    with pytest.MonkeyPatch.context() as local:
        local.chdir(ROOT)
        vocabulary = check_standards.parse_vocabulary(
            Path("GLOSSARY.md").read_text()
        )
        return {
            f.line: f.correction
            for f in check_standards.check_source(
                source, MODULE, vocabulary=vocabulary
            )
        }


def test_suggest_getters_for_identifiable_node_fields():
    result = collect_corrections(
        """\
from fparser.two.Fortran2003 import Call_Stmt, Function_Stmt
from fparser.two.utils import Base, walk


def inspect(call: Base, entity: Base, statement: Function_Stmt):
    name = call.items[0]
    bounds = entity.items[1]
    suffix = statement.items[3]
    return name, bounds, suffix


def visit(tree, declaration):
    for node in walk(tree, Call_Stmt):
        print(node.items[0])
    for entity in declaration.entities:
        print(entity.items[1])
    print([call.items[0] for call in walk(tree, Call_Stmt)])
    print([entity.items[1] for entity in declaration.entities])
""",
    )
    assert result == {
        6: "use get_designator(call)",
        7: "use find_entity_bounds(entity)",
        8: "use get_header_suffix(statement)",
        14: "use get_designator(node)",
        16: "use find_entity_bounds(entity)",
        17: "use get_designator(call)",
        18: "use find_entity_bounds(entity)",
    }


def test_allow_getters_and_unrelated_reads():
    result = collect_corrections(
        """\
from fparser.two.utils import Base


def get_designator(call: Base):
    return call.items[0]


def find_entity_bounds(entity: Base):
    return entity.items[1]


def inspect(call: Base, entity: Base, node: Base):
    print(get_designator(call), find_entity_bounds(entity))
    print(node.items[0], entity.items[2], call.items[1:])


def inspect_other(call: object, entity: object):
    print(call.items[0], entity.items[1])
""",
    )
    assert not result


def test_suggest_dedent_for_multiline_fortran():
    result = collect_corrections(
        r'''source = "\n".join(["subroutine entry(a)", "real :: a", "end subroutine entry"])
program = "PROGRAM demo\nprint *, 1\nEND PROGRAM demo"
name = "entry"
routine = f"""
    subroutine {name}(a)
    end subroutine {name}
"""
func = "\n".join(["real(8) function f(x)", "real(8) :: x", "end function f"])
''',
    )
    for line in (1, 2, 4, 8):
        assert result[line].startswith("use a multiline dedent(")


def test_allow_dedent_and_ordinary_multiline_text():
    result = collect_corrections(
        r'''"""
Example:
subroutine entry(a)
end subroutine entry
"""

from textwrap import dedent

name = "entry"
source = dedent(f"""\
    subroutine {name}(a)
    real :: a
    end subroutine {name}
    """)
fixed = dedent(f"""\
    subroutine entry(a)
    real :: a
    end subroutine entry
    ! {name}
    """)
text = """
An ordinary string about a function.
The end of the function.
"""
message = "\n".join(["subroutine entry(a)", "missing end subroutine"])
error = "\n".join(["Program failed", "missing input", "End program"])
''',
    )
    assert not result


def test_local_base_does_not_identify_call():
    result = collect_corrections(
        """\
class Base:
    items = (1, 2)


def inspect(call: Base):
    return call.items[0]
""",
    )
    assert not result


def test_glossary_distinguishes_fortran_terms_from_routines():
    result = collect_corrections(
        '''"""Read a separate module procedure and its procedure
pointers. Find the calling procedure.
"""
# A PROCEDURE declaration can name a procedure pointer.
# Select each procedure.
is_separate_module_procedure = False
procedure_names = []
'''
    )
    assert result == {
        2: 'use Routine instead of "procedure"',
        5: 'use Routine instead of "procedure"',
        7: 'use Routine instead of "procedure"',
    }


def test_glossary_matches_procedure_in_prose_beside_syntax():
    result = collect_corrections(
        '''"""Read a procedure-pointer call from a Procedure_Designator."""
# The PROCEDURE keyword in ``end   procedure work``.
# Select a procedure (caller).
# In each procedure, read integer :: i.
# Use the PROCEDURE for this Entry.
# For each procedure, pass its arguments.
# Read Procedure_Name from Type_Bound_Procedure_Part.
procedure_name = None
# ``procedure(type(vector(3))), pointer :: scale``
# ``procedure, pass (self) :: grow``
# ``procedure add_ints, add_reals``
# A Fortran `PROCEDURE` declaration uses the ``PROCEDURE`` keyword.
# Read `procedure (work_i) :: work`.
# Select a procedure (Entry), then inspect its Nests.
'''
    )
    assert result == {
        3: 'use Routine instead of "procedure"',
        4: 'use Routine instead of "procedure"',
        5: 'use Routine instead of "PROCEDURE"',
        6: 'use Routine instead of "procedure"',
        8: 'use Routine instead of "procedure"',
        14: 'use Routine instead of "procedure"',
    }


def test_glossary_phrases_in_names():
    allowed = """\
runtime_libraries = []
cuda_kernel = parameter = version = subheading = 1
example = "procedure"
"""
    assert not collect_corrections(allowed)
    result = collect_corrections(
        allowed
        + "\n\nclass ModuleDefinition:\n    helper_VERSIONS: list[str]\n"
    )
    assert result == {7: 'use Pruned copy instead of "helper_VERSIONS"'}


class GlossaryExample(NamedTuple):
    source: str
    line: int
    word: str
    term: str


@pytest.mark.parametrize(
    "example",
    [
        GlossaryExample('"""Read\nthe Heading.\n"""\n', 2, "Heading", "Header"),
        GlossaryExample("# Read the headings.\n", 1, "headings", "Header"),
        GlossaryExample("def test_heading(): ...\n", 1, "heading", "Header"),
        GlossaryExample(
            "class ModuleDefinition:\n    procedure: str\n",
            2,
            "procedure",
            "Routine",
        ),
        GlossaryExample(
            "helper_versions = []\n", 1, "helper_versions", "Pruned copy"
        ),
    ],
)
def test_glossary_in_staged_changes_and_ci(
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    example: GlossaryExample,
):
    for name in os.environ.keys() - read_environment().keys():
        monkeypatch.delenv(name)
    monkeypatch.chdir(repository.folder)
    clean = '"""Parallel region, CUDA kernel and Runtime library."""\n'
    repository.stage("GLOSSARY.md", (ROOT / "GLOSSARY.md").read_text())
    repository.stage(MODULE, clean)
    assert check_standards.check(whole_folder=False, summary=False) == 0
    base = repository.commit()

    expected = f'{MODULE}:{example.line}: use {example.term} instead of "{example.word}"\n'
    repository.stage(MODULE, example.source)
    repository.write(MODULE, clean)
    repository.write("GLOSSARY.md", "")
    assert check_standards.check(whole_folder=False, summary=False) == 1
    assert capsys.readouterr().out == expected

    tip = repository.commit()
    repository.stage(MODULE, clean)
    repository.stage("GLOSSARY.md", "")
    assert (
        check_standards.check(
            whole_folder=False, summary=False, base=base, commit=tip
        )
        == 1
    )
    assert capsys.readouterr().out == expected


def test_glossary_leaves_other_meanings_to_review():
    result = collect_corrections(
        '''"""Link the shared library and check the numerical requirements."""

# Find the place to edit each piece of the constant expression.
library = "shared"
''',
    )
    assert not result
