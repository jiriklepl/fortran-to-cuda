"""
Check a glossary in the format of GLOSSARY.md for mistakes an edit can leave.

It finds:
- a term with two entries, such as two `**Named constant**:` headings;
- a bold reference in a definition that names no term, such as `**Constant**`
  with no entry for **Constant**, while a plural such as `**Nests**` names its
  term;
- a word to avoid that is a term, singular or plural, with no parenthesis
  after it that says how the two differ, such as `_Avoid_: version` beside an
  entry for **Version**;
- a glossary with no entry at all.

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

# The heading of an entry, such as `**Routine**:` at the start of a line,
# or the line of a section's heading, such as `## Nests`.
# An entry's definition follows on the same line or the next.
# A line such as `#ifdef`, with no space after the hashes, is no heading.
HEADING = re.compile(r"^(?:\*\*(?P<term>[^*\n]+)\*\*:|#+[ \t].*)", re.MULTILINE)

# Inline code, such as `x**2`, which may hold `**` or parentheses.
# It may continue on the next line, but ends at an empty line as in Markdown,
# so that a stray backtick hides no later entry.
CODE = re.compile(r"`(?:[^`\n]|\n(?![ \t]*\n))*`")

# Bold text, such as `**Entry**`, which may continue on the next line.
BOLD = re.compile(r"\*\*(?P<text>.+?)\*\*", re.DOTALL)

# The words a definition tells to avoid, such as `_Avoid_: procedure, kernel`,
# which may continue on the following lines up to an empty line.
AVOID_LIST = re.compile(
    r"^_Avoid_:(?P<words>.*?)(?=\n[ \t]*\n|\Z)", re.MULTILINE | re.DOTALL
)

# A word to avoid and the parenthesis after it, if any, such as
# `version (a **Version** is a copy beside the routine)`.
# The parenthesis may hold parentheses of its own, one level deep.
AVOIDED_WORD = re.compile(
    r"(?P<word>[^,()\s][^,()]*)(?P<parenthesis>\((?:[^()]|\([^()]*\))*\))?"
)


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


def find_line_number(text: str, offset: int) -> int:
    """Find the number of the line of `text` that holds `offset`, from 1."""
    return text.count("\n", 0, offset) + 1


def blank_code(text: str) -> str:
    """Blank out the inline code of `text`, keeping its offsets and lines."""
    return CODE.sub(lambda code: re.sub(r"[^\n]", " ", code[0]), text)


def read_entries(text: str) -> list[Entry]:
    """Read the entries of the glossary `text`, in their order."""
    headings = list(HEADING.finditer(text))
    if not headings:
        return []

    entries = []
    for heading, following in zip(headings, [*headings[1:], None], strict=True):
        if heading["term"] is not None:
            end = following.start() if following else len(text)
            line = find_line_number(text, heading.start())
            entries.append(Entry(heading["term"], line, heading.end(), end))

    return entries


def pluralize(name: str) -> str:
    """Write the English plural of `name`, such as `copies` for `copy`."""
    if re.search(r"[^aeiou]y$", name):
        return name[:-1] + "ies"

    if re.search(r"(s|x|z|ch|sh)$", name):
        return name + "es"

    return name + "s"


def collect_names(entries: list[Entry]) -> dict[str, str]:
    """
    Collect the names of the terms, singular and plural, each with its term.

    The names are in lower case: `nest` and `nests` both give `Nest`.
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
        name = entry.term.lower()
        if name in first_lines:
            yield Mistake(
                entry.line,
                f"**{entry.term}** is defined again"
                f" (first at line {first_lines[name]})",
            )
        else:
            first_lines[name] = entry.line


def find_unknown_references(
    text: str, entries: list[Entry]
) -> Iterator[Mistake]:
    """Find the bold references in definitions that name no entry."""
    names = collect_names(entries)
    for entry in entries:
        for bold in BOLD.finditer(text, entry.start, entry.end):
            name = " ".join(bold["text"].split())
            if name.lower() not in names:
                line = find_line_number(text, bold.start())
                yield Mistake(line, f"**{name}** names no entry")


class AvoidedWord(NamedTuple):
    """One word or phrase an entry lists under _Avoid_."""

    word: str
    term: str

    # Character offset of the word in the glossary text.
    offset: int

    # Whether a parenthetical note follows the word.
    has_note: bool


def read_avoided_words(
    text: str, entries: list[Entry]
) -> Iterator[AvoidedWord]:
    """Read each _Avoid_ list, keeping which words have a note."""
    for entry in entries:
        for avoid_list in AVOID_LIST.finditer(text, entry.start, entry.end):
            start, end = avoid_list.span("words")
            for avoided in AVOIDED_WORD.finditer(text, start, end):
                yield AvoidedWord(
                    " ".join(avoided["word"].split()),
                    entry.term,
                    avoided.start(),
                    avoided["parenthesis"] is not None,
                )


def find_avoided_terms(text: str, entries: list[Entry]) -> Iterator[Mistake]:
    """Find the avoided words that are terms, with no parenthesis after them."""
    names = collect_names(entries)
    for avoided in read_avoided_words(text, entries):
        term = names.get(avoided.word.lower())
        if term is not None and not avoided.has_note:
            yield Mistake(
                find_line_number(text, avoided.offset),
                f'_Avoid_ word "{avoided.word}" is the term **{term}**,'
                " with no parenthesis that says how they differ",
            )


def find_mistakes(text: str) -> list[Mistake]:
    """Find the mistakes in the glossary `text`, ordered by line."""
    text = blank_code(text)
    entries = read_entries(text)

    # A glossary in another format would otherwise pass unread.
    if not entries:
        return [
            Mistake(1, "no entry, such as **Term**: at the start of a line")
        ]

    return sorted(
        [
            *find_repeated_terms(entries),
            *find_unknown_references(text, entries),
            *find_avoided_terms(text, entries),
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
