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
from typing import Any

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
_FOLDERS = 256

# This module as the process loaded it, which says how a file holds a tree.
_FORMAT = Path(__file__).read_bytes()

# The module that defines the parser and extends fparser's grammar.
_PARSER = "compiler.frontend.syntax"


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

    def find_class(self, module: str, name: str) -> Any:
        if part := _PARTS.get((module, name)):
            return part

        if module == _PARSER or module.startswith("fparser.two."):
            kind = getattr(sys.modules.get(module), name, None)
            if isinstance(kind, type) and issubclass(
                kind, (Base, FortranStringReader)
            ):
                return kind

        raise pickle.UnpicklingError(f"No tree holds {module}.{name}")


def _find_folder() -> Path | None:
    """
    Find the folder of saved trees, which all worktrees share.

    None where the environment turns them off.
    """
    if os.environ.get(VARIABLE) == "0":
        return None

    home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return home / "ftc/saved-trees"


def _check_private(folder: Path) -> None:
    """Refuse a folder that another user owns or can write to."""
    status = folder.stat()
    if status.st_uid != os.getuid() or status.st_mode & (
        stat.S_IWGRP | stat.S_IWOTH
    ):
        raise PermissionError(f"Others can write to {folder}")


def _make_room(folder: Path, limit: int) -> None:
    """Remove the files used least recently until the rest fit the limit."""
    files: list[tuple[int, int, str]] = []
    for file in os.scandir(folder):
        # Another process may remove a file meanwhile.
        with suppress(FileNotFoundError):
            status = file.stat()

            # Small files take more of the disk than their bytes.
            size = max(status.st_size, status.st_blocks * 512)
            files.append((status.st_mtime_ns, size, file.path))

    total = sum(size for _, size, _ in files)
    for _, size, path in sorted(files):
        if total <= limit:
            return

        with suppress(FileNotFoundError):
            os.unlink(path)
        total -= size


class SavedTrees:
    """The saved trees of one parser."""

    def __init__(self, parser: bytes, limit: int = LIMIT) -> None:
        """
        ``parser`` is the source of the module that defines the parser, as the
        process loaded it. Reading it later could give an edited source, which
        would save trees of the old parser as trees of the new one.
        """
        self._share = limit // _FOLDERS
        self._parser = "\0".join(
            (
                platform.python_version(),
                fparser.__version__,
                hashlib.sha256(parser).hexdigest(),
                hashlib.sha256(_FORMAT).hexdigest(),
            )
        )

    def load(self, text: str, cut_from_module: bool) -> Program | None:
        """Load the tree of a text, or None if there is none to use."""
        # A damaged file can raise nearly anything.
        with suppress(Exception):
            folder = _find_folder()
            if folder is None:
                return None

            file = folder / self._name_file(text, cut_from_module)
            _check_private(folder)
            _check_private(file.parent)
            content = zlib.decompress(file.read_bytes())
            tree = _Unpickler(io.BytesIO(content)).load()
            if isinstance(tree, Program):
                # The time of the last use decides which trees stay.
                with suppress(OSError):
                    os.utime(file)
                return tree
        return None

    def save(self, text: str, cut_from_module: bool, tree: Program) -> None:
        """Save the tree of a text for later processes, if that is possible."""
        # The disk can be full, and a deep tree raises ``RecursionError``.
        with suppress(Exception):
            folder = _find_folder()
            if folder is None:
                return

            file = folder / self._name_file(text, cut_from_module)
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            file.parent.mkdir(mode=0o700, exist_ok=True)
            _check_private(folder)
            _check_private(file.parent)

            stream = io.BytesIO()
            _Pickler(stream, pickle.HIGHEST_PROTOCOL).dump(tree)
            content = zlib.compress(stream.getvalue(), level=1)
            if len(content) > self._share:
                return

            # Other processes see the whole file or none.
            # Of those that write at the same time, the last to make room sees
            # the files of all.
            with tempfile.NamedTemporaryFile(
                dir=file.parent, delete_on_close=False
            ) as new:
                new.write(content)
                new.close()
                _make_room(file.parent, self._share)
                os.replace(new.name, file)

    def _name_file(self, text: str, cut_from_module: bool) -> Path:
        """Name the file of a tree after all that the tree depends on."""
        key = "\0".join((self._parser, str(cut_from_module), text))
        digest = hashlib.sha256(key.encode(errors="surrogatepass")).hexdigest()
        return Path(digest[:2], digest[2:])
