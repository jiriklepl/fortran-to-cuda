"""
Check a glossary in the format of GLOSSARY.md for mistakes an edit can leave.

The pre-commit hook runs it from the repository root:

python scripts/check_glossary.py GLOSSARY.md

It prints one line per mistake, such as `GLOSSARY.md:12: ...`, and exits with 1
when it finds any.
"""

import argparse
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

# The heading of an entry, such as `**Routine**:`, or of a section, such as
# `## Nests`, on a line of its own.
HEADING = re.compile(
    r"^(?:\*\*(?P<term>[^*\n]+)\*\*:|#.*)[ \t]*$", re.MULTILINE
)

# Bold text, such as `**Entry**`, which may continue on the next line.
BOLD = re.compile(r"\*\*(?P<text>.+?)\*\*", re.DOTALL)


class Entry(NamedTuple):
    """A term of the glossary and its definition."""

    term: str

    # The line of the `**Term**:` heading, counted from 1.
    line: int

    # Where the definition starts and ends in the glossary's text:
    # from the end of the heading to the next heading or the end of the text.
    start: int
    end: int


class Mistake(NamedTuple):
    """A mistake in the glossary, and the line where it is."""

    # Counted from 1.
    line: int

    message: str


def count_line(text: str, offset: int) -> int:
    """Count the line of `text` that holds `offset`, from 1."""
    return text.count("\n", 0, offset) + 1


def read_entries(text: str) -> list[Entry]:
    """Read the entries of the glossary `text`, in their order."""
    headings = list(HEADING.finditer(text))
    entries = []
    for heading, following in zip(headings, [*headings[1:], None], strict=True):
        if heading["term"] is not None:
            end = following.start() if following else len(text)
            line = count_line(text, heading.start())
            entries.append(Entry(heading["term"], line, heading.end(), end))

    return entries


def pluralize(name: str) -> str:
    """Write the English plural of `name`, such as `entries` for `entry`."""
    if re.search(r"[^aeiou]y$", name):
        return name[:-1] + "ies"

    if re.search(r"(s|x|z|ch|sh)$", name):
        return name + "es"

    return name + "s"


def collect_names(entries: list[Entry]) -> dict[str, str]:
    """
    Collect the names of the terms, singular and plural, each with its term.

    The names are in lower case: `entry` and `entries` both give `Entry`.
    """
    names = {}
    for entry in entries:
        name = entry.term.lower()
        names[name] = entry.term
        names[pluralize(name)] = entry.term

    return names


def find_repeated_terms(entries: list[Entry]) -> Iterator[Mistake]:
    """Find the entries whose term an earlier entry defines."""
    first_lines: dict[str, int] = {}
    for entry in entries:
        first_line = first_lines.setdefault(entry.term.lower(), entry.line)
        if first_line != entry.line:
            yield Mistake(
                entry.line,
                f"**{entry.term}** is defined again (first at line {first_line})",
            )


def find_unknown_references(
    text: str, entries: list[Entry]
) -> Iterator[Mistake]:
    """Find the bold references in definitions that name no entry."""
    names = collect_names(entries)
    for entry in entries:
        for bold in BOLD.finditer(text, entry.start, entry.end):
            name = " ".join(bold["text"].split())
            if name.lower() not in names:
                line = count_line(text, bold.start())
                yield Mistake(line, f"**{name}** names no entry")


def find_mistakes(text: str) -> list[Mistake]:
    """Find the mistakes in the glossary `text`, ordered by line."""
    entries = read_entries(text)
    return sorted(
        [
            *find_repeated_terms(entries),
            *find_unknown_references(text, entries),
        ]
    )


def main() -> int:
    """Check the glossary named on the command line; return the exit status."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("glossary", type=Path, help="such as GLOSSARY.md")
    glossary: Path = parser.parse_args().glossary

    mistakes = find_mistakes(glossary.read_text())
    for mistake in mistakes:
        print(f"{glossary}:{mistake.line}: {mistake.message}")

    return 1 if mistakes else 0


if __name__ == "__main__":
    sys.exit(main())
