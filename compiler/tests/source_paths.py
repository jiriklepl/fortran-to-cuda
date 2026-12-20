"""Checked-in inputs for compiler tests."""

from pathlib import Path

SOURCES = Path(__file__).resolve().parent / "sources"

LANGUAGE = SOURCES / "language"
NATIVE = SOURCES / "native"
RESIDENT = SOURCES / "resident"
SCOPED = SOURCES / "scoped_runtime"
STENCILS = SOURCES / "stencils"
