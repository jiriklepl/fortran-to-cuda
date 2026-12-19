"""
`scripts/check_glossary.py` as the pre-commit hook runs it: on GLOSSARY.md, and
on small glossaries.
"""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = ROOT / "scripts" / "check_glossary.py"


def run_check(path: Path) -> subprocess.CompletedProcess[str]:
    """Run the check on the glossary at `path`."""
    return subprocess.run(
        [sys.executable, CHECK_SCRIPT, path],
        capture_output=True,
        text=True,
        check=False,
    )


def write_glossary(tmp_path: Path, text: str) -> Path:
    """Write the glossary `text` to a file and return its path."""
    path = tmp_path / "GLOSSARY.md"
    path.write_text(dedent(text))
    return path


def test_repository_glossary_passes():
    result = run_check(ROOT / "GLOSSARY.md")

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""


def test_glossary_without_entries_fails(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        ### Nest
        A loop.
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == (
        f"{glossary}:1: no entry, such as **Term**: at the start of a line\n"
    )


def test_term_defined_twice_fails(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Named constant**:
        A name that the source gives a value that never changes.

        **Named constant**:
        A name with the `parameter` attribute.
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == (
        f"{glossary}:6: **Named constant** is defined again (first at line 3)\n"
    )


def test_definition_on_heading_line_is_read(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Nest**: A loop of an **Entryy**.

        **Nest**:
        A loop with everything inside it.
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == (
        f"{glossary}:3: **Entryy** names no entry\n"
        f"{glossary}:5: **Nest** is defined again (first at line 3)\n"
    )


def test_reference_to_no_entry_fails(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Initializer**:
        The expression that gives a **Constant** its value.
        _Avoid_: initial value (a **Named value** has one)

        **Named constant**:
        A name whose value never changes.
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == (
        f"{glossary}:4: **Constant** names no entry\n"
        f"{glossary}:5: **Named value** names no entry\n"
    )


def test_reference_to_plural_of_term_passes(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Entry**:
        A subroutine that runs its **Nests** and calls **Helpers**.

        **Nest**:
        A loop that **Entries** run.

        **Helper**:
        A routine with **Dummy arguments** that reads **Lists**.

        **Dummy argument**:
        A name in a header.

        **List**:
        An array component.
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 0, result.stdout


def test_avoided_term_without_parenthesis_fails(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Version**:
        A copy of a routine beside it.

        **Pruned copy**:
        A **Version** without some arguments.
        _Avoid_: routine version, version

        **Specialization**:
        A second body of a routine.
        _Avoid_: variant (a build, such as `sp`), version (a **Version** is a
        copy beside the routine), Versions
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == (
        f'{glossary}:8: _Avoid_ word "version" is the term **Version**,'
        " with no parenthesis that says how they differ\n"
        f'{glossary}:13: _Avoid_ word "Versions" is the term **Version**,'
        " with no parenthesis that says how they differ\n"
    )


def test_inline_code_is_no_bold_nor_parenthesis(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Version**:
        A copy of a routine that computes `x**2`, in a **Nestt**.
        _Avoid_: variant, version (as in `f(g(x))`, a copy)
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == f"{glossary}:4: **Nestt** names no entry\n"


def test_stray_backtick_hides_no_mistake(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Nest**:
        A loop, written as do` in Fortran.

        **Nest**:
        A second definition with **Bogus**.

        **Table**:
        An array such as `t`.
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == (
        f"{glossary}:6: **Nest** is defined again (first at line 3)\n"
        f"{glossary}:7: **Bogus** names no entry\n"
    )


def test_inline_code_wrapping_to_next_line_is_code(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Nest**:
        A loop such as `do i = 1,
        n` in a **Bogus** with `x`.
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == f"{glossary}:5: **Bogus** names no entry\n"


def test_line_starting_with_hash_is_no_section(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Nest**:
        A loop that a preprocessor line such as
        #ifdef keeps, in a **Nonterm**.
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 1
    assert result.stdout == f"{glossary}:5: **Nonterm** names no entry\n"


def test_parenthesis_holding_parenthesis_passes(tmp_path):
    glossary = write_glossary(
        tmp_path,
        """\
        # Words

        **Version**:
        A copy of a routine.

        **Nest**:
        A loop.

        **Specialization**:
        A second body of a routine.
        _Avoid_: version (a copy (not a body), nest), kernel
        """,
    )

    result = run_check(glossary)

    assert result.returncode == 0, result.stdout


def test_empty_glossary_reports_missing_entry(tmp_path):
    glossary = write_glossary(tmp_path, "")
    result = run_check(glossary)
    assert result.returncode == 1
    assert "no entry" in result.stdout
