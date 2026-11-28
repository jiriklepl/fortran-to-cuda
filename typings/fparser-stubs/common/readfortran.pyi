from typing import IO

class Line:
    """A statement's source line: the text, its 1-based line span, and its label."""

    line: str
    span: tuple[int, int]
    label: int | None
    name: str | None

class Comment:
    """A comment line or block."""

    comment: str
    span: tuple[int, int]

class FortranReaderBase: ...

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
