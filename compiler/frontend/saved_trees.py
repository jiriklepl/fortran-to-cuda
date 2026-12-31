"""
**Saved trees**: the parse trees that processes share on disk, so that a later
process loads the tree of an unchanged text instead of parsing it.

They only save time, so whatever goes wrong with one counts as no saved tree.
"""

from __future__ import annotations

import hashlib
import io
import os
import pickle
import platform
import stat
import sys
import tempfile
import zlib
from collections import deque
from contextlib import suppress
from pathlib import Path
from types import CodeType
from typing import Any, NamedTuple

import fparser
from fparser.common.readfortran import (
    Comment,
    CppDirective,
    FortranStringReader,
    Line,
)
from fparser.common.sourceinfo import FortranFormat
from fparser.common.splitline import StringReplaceDict
from fparser.two.Fortran2003 import Program
from fparser.two.utils import Base

# Turns saved trees off, for reading and writing, when it is "0".
VARIABLE = "FTC_SAVED_TREES"

# The bytes of the disk that all saved trees may take.
LIMIT = 10**9

# The trees are spread over this many folders, by the first byte of their hash.
# Each keeps to its share of the limit, so that saving a tree looks at few
# files and needs no count that processes share.
FOLDERS = 256


def _create_node(kind: type[Base]) -> Base:
    """Create a node without its parts, which the unpickler then adds."""
    return object.__new__(kind)


# What a file may name beside the classes of nodes and of readers of a text.
_PARTS = {
    (part.__module__, part.__qualname__): part
    for part in (
        _create_node,
        Comment,
        CppDirective,
        FortranFormat,
        Line,
        StringReplaceDict,
        deque,
        io.StringIO,
    )
}


class _Pickler(pickle.Pickler):
    """
    Pickles nodes by their attributes.

    fparser's own way goes through ``Base.__new__`` and fails for a comment.
    ``Base`` stays as it is, since ``copy`` uses the same methods.
    """

    def reducer_override(self, value: object) -> Any:
        if isinstance(value, Base):
            return _create_node, (type(value),), vars(value)
        return NotImplemented


class _Unpickler(pickle.Unpickler):
    """Refuses to load what no tree holds, since loading it could run code."""

    def __init__(self, content: bytes, parser_module: str) -> None:
        super().__init__(io.BytesIO(content))
        self._parser_module = parser_module

    def find_class(self, module: str, name: str) -> Any:
        if part := _PARTS.get((module, name)):
            return part

        if module == self._parser_module or module.startswith("fparser.two."):
            kind = getattr(sys.modules.get(module), name, None)
            if isinstance(kind, type) and issubclass(
                kind, (Base, FortranStringReader)
            ):
                return kind

        raise pickle.UnpicklingError(f"No tree holds {module}.{name}")


def _describe(value: object) -> str:
    """
    Describe the code of a module, or a constant in it, for a key.

    Equal code gives equal text in every process and worktree, wherever its
    file is. A moved class counts as a change, since it holds its line number.
    """
    if isinstance(value, CodeType):
        constants = [_describe(constant) for constant in value.co_consts]
        return repr(
            (
                value.co_qualname,
                value.co_code,
                value.co_exceptiontable,
                value.co_flags,
                value.co_argcount,
                value.co_posonlyargcount,
                value.co_kwonlyargcount,
                value.co_names,
                value.co_varnames,
                value.co_freevars,
                value.co_cellvars,
                constants,
            )
        )

    # The order of a set differs between processes.
    if isinstance(value, frozenset):
        return "set" + repr(sorted(_describe(item) for item in value))
    if isinstance(value, tuple):
        return repr([_describe(item) for item in value])
    return repr(value)


# How a file holds a tree: the code of this module.
_FORMAT = _describe(sys._getframe().f_code)


def _find_folder() -> Path | None:
    """
    Find the folder of saved trees, which all worktrees share.

    None where the environment turns them off.
    """
    if os.environ.get(VARIABLE) == "0":
        return None

    home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return home / "ftc/saved-trees"


def _check_private(file: Path) -> None:
    """Refuse a file that another user could have put in its place."""
    for folder in (file.parent, file.parent.parent):
        status = folder.stat()
        if status.st_uid != os.getuid() or status.st_mode & (
            stat.S_IWGRP | stat.S_IWOTH
        ):
            raise PermissionError(f"Others can write to {folder}")


class _StoredFile(NamedTuple):
    """A file of a folder of saved trees. The one used last sorts last."""

    used_at: int

    # What it takes of the disk, which is more than its bytes for a small file.
    size: int

    path: str


def _make_room(folder: Path, limit: int) -> None:
    """Remove the files used least recently until the rest fit the limit."""
    files: list[_StoredFile] = []
    for entry in os.scandir(folder):
        # Another process may remove or rename a file meanwhile.
        with suppress(FileNotFoundError):
            status = entry.stat()
            size = max(status.st_size, status.st_blocks * 512)
            files.append(_StoredFile(status.st_mtime_ns, size, entry.path))

    total = sum(file.size for file in files)
    for file in sorted(files):
        if total <= limit:
            return

        total -= file.size
        with suppress(FileNotFoundError):
            os.unlink(file.path)


class SavedTrees:
    """
    The saved trees of a parser.

    ``module`` defines the parser, and ``code`` is the code of the module that
    this process runs. Its file may have been edited since.
    """

    def __init__(self, module: str, code: CodeType, limit: int = LIMIT) -> None:
        self._module = module
        self._share = limit // FOLDERS

        # All that a tree depends on beside its text.
        self._key_prefix = "\0".join(
            (
                platform.python_version(),
                fparser.__version__,
                hashlib.sha256(_describe(code).encode()).hexdigest(),
                hashlib.sha256(_FORMAT.encode()).hexdigest(),
            )
        )

    def load(self, text: str, cut_from_module: bool) -> Program | None:
        """Load the tree of a text, or None if there is none to use."""
        # A damaged file can raise nearly anything.
        with suppress(Exception):
            file = self._find_file(text, cut_from_module)
            if file is None:
                return None

            _check_private(file)
            content = zlib.decompress(file.read_bytes())
            tree = _Unpickler(content, self._module).load()

            # The time of the last use decides which trees stay.
            with suppress(OSError):
                os.utime(file)

            if isinstance(tree, Program):
                return tree
        return None

    def save(self, text: str, cut_from_module: bool, tree: Program) -> None:
        """Save the tree of a text for later processes, if that is possible."""
        # The disk can be full, and a deep tree raises ``RecursionError``.
        with suppress(Exception):
            file = self._find_file(text, cut_from_module)
            if file is None:
                return

            for folder in (file.parent.parent, file.parent):
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            _check_private(file)

            stream = io.BytesIO()
            _Pickler(stream, pickle.HIGHEST_PROTOCOL).dump(tree)
            content = zlib.compress(stream.getvalue(), level=1)
            if len(content) > self._share:
                return

            # Other processes see the whole file or none.
            with tempfile.NamedTemporaryFile(
                dir=file.parent, delete_on_close=False
            ) as new:
                new.write(content)
                new.close()
                os.replace(new.name, file)

            # Only now, so that of several writers the last one to get here
            # finds the files of all under their final names.
            _make_room(file.parent, self._share)

    def _find_file(self, text: str, cut_from_module: bool) -> Path | None:
        """
        Find the file for the tree of a text, by all that the tree depends on.

        None where saved trees are off.
        """
        folder = _find_folder()
        if folder is None:
            return None

        key = "\0".join((self._key_prefix, str(cut_from_module), text))
        digest = hashlib.sha256(key.encode(errors="surrogatepass")).hexdigest()
        return folder / digest[:2] / digest[2:]
