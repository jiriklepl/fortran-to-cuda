"""Prepare calls for inlining and compare the results with GNU Fortran."""

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from compiler.resident.inlining import InlineRecord
from compiler.tests.resident_application_support import (
    prepare_sources,
    run_before_and_after,
)


class PreparedInlining(NamedTuple):
    """The source before adding runtime calls and the inlining decisions."""

    text: str
    records: list[InlineRecord]


def prepare_inlining(
    tmp_path: Path,
    source: str,
    callers: tuple[str, ...] = ("m::step",),
    inline: tuple[str, ...] = ("m::add",),
) -> PreparedInlining:
    """Read the last rewrite, or the configured source if no pass changed it."""
    prepared, _ = prepare_sources(
        tmp_path, {"m.f90": source}, callers, inline=inline
    )
    directory = tmp_path / "prepared"
    (configured,) = (directory / "configured").glob("*m.f90")
    rewritten = directory / "rewritten" / configured.name
    path = rewritten if rewritten.exists() else configured
    return PreparedInlining(path.read_text(), prepared["inlined"])


def check_inlining(
    tmp_path: Path,
    source: str,
    main: str,
    expected: str,
    *,
    callers: tuple[str, ...] = ("m::step",),
    inline: tuple[str, ...] = ("m::add",),
    flags: Sequence[str] = (),
) -> PreparedInlining:
    """Check the words printed for both sources and return the preparation."""
    prepared = prepare_inlining(tmp_path, source, callers, inline)
    outputs = run_before_and_after(tmp_path, source, main, prepared.text, flags)
    assert outputs == [expected.split()] * 2, outputs
    return prepared
