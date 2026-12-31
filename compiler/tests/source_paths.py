"""Checked-in inputs for compiler tests."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "compiler/runtime"
SOURCES = Path(__file__).resolve().parent / "sources"

LANGUAGE = SOURCES / "language"
NATIVE = SOURCES / "native"
RESIDENT = SOURCES / "resident"
SCOPED = SOURCES / "scoped_runtime"
STENCILS = {
    "CDU": SOURCES / "stencils/cdu/cdu.f90",
    "CDV": SOURCES / "stencils/cvd/cvd.f90",
    "CDW": SOURCES / "stencils/cdw/cdw.f90",
}


def resolve_source(source: Path | str, destination: Path) -> Path:
    """Return a checked-in path or write generated text to a private file."""
    if isinstance(source, Path):
        return source
    destination.write_text(source)
    return destination
