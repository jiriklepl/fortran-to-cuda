from typing import IO, Self

class Line:
    """A statement's source line: the text, its 1-based line span, and its label."""

    line: str
    span: tuple[int, int]
    reader: FortranReaderBase
    label: int | None
    name: str | None

class CppDirective(Line):
    """A line of the C preprocessor: ``#ifdef DEBUG``."""

class Comment:
    """A comment line or block."""

    comment: str
    span: tuple[int, int]
    reader: FortranReaderBase

class FortranReaderBase:
    """Reads the statements and comments of a text, one at a time."""

    _ignore_comments: bool
    source_lines: list[str]

    def __iter__(self) -> Self: ...
    def __next__(self) -> Line | Comment: ...
    def next(self, ignore_comments: bool | None = None) -> Line | Comment: ...
    def _next(self, ignore_comments: bool | None = None) -> Line | Comment: ...

class FortranFileReader(FortranReaderBase):
    def __init__(
        self,
        file_candidate: str | IO[str],
        include_dirs: list[str] | None = None,
        source_only: list[str] | None = None,
        ignore_comments: bool = True,
        ignore_encoding: bool = True,
        include_omp_conditional_lines: bool = False,
        process_directives: bool = False,
    ) -> None: ...

class FortranStringReader(FortranReaderBase):
    def __init__(
        self,
        string: str,
        include_dirs: list[str] | None = None,
        source_only: list[str] | None = None,
        ignore_comments: bool = True,
        ignore_encoding: bool = True,
        include_omp_conditional_lines: bool = False,
        process_directives: bool = False,
    ) -> None: ...
