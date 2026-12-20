"""Assemble packaged runtime units into the existing shared-header artifact."""

from __future__ import annotations

from copy import deepcopy
from functools import cache
from hashlib import sha256
from importlib.resources import files
from typing import NamedTuple, NotRequired, TypedDict

from compiler.emission.numerical_contract import (
    NumericalContract,
    make_numerical_build_contract,
    write_numerical_source_prologue,
)

RUNTIME_ABI_VERSION = 2


class RuntimeSource(TypedDict):
    """A source file of the runtime that a consumer compiles."""

    path: str
    language: str
    standard: NotRequired[str]
    host_openmp: NotRequired[bool]
    numerical_contract: NotRequired[NumericalContract]
    module: NotRequired[str]


class RuntimeManifest(TypedDict):
    """The scoped runtime's files and the identity a consumer links once."""

    schema_version: int
    abi_version: int
    runtime_id: str
    link_once: bool
    numerical_contract: NumericalContract
    headers: list[str]
    sources: list[RuntimeSource]
    source_sha256: dict[str, str]
    rectangle_limit: int
    intersection_limit: int


class _RuntimeFile(NamedTuple):
    """A file of the runtime package that a consumer gets."""

    name: str

    # Whether the numerical build contract opens the published file.
    contract: bool = False


# The files of the scoped runtime, by the names they are published under.
_RUNTIME_FILES = {
    "scoped_runtime.h": _RuntimeFile("scoped_runtime.h"),
    "floating_environment.hpp": _RuntimeFile("floating_environment.hpp"),
    "scoped_entry.hpp": _RuntimeFile("scoped_entry.hpp"),
    "section_copy.hpp": _RuntimeFile("section_copy.hpp"),
    "scoped_cuda_resources.hpp": _RuntimeFile("scoped_cuda_resources.hpp"),
    "scoped_faults.hpp": _RuntimeFile("scoped_faults.hpp"),
    "scoped_graphs.hpp": _RuntimeFile("scoped_graphs.hpp"),
    "scoped_regions.hpp": _RuntimeFile("scoped_regions.hpp"),
    "scoped_runtime.cu": _RuntimeFile("scoped_runtime.cu", contract=True),
    "fort_scoped_memory.f90": _RuntimeFile("scoped_memory.f90"),
}

# The most rectangles of one section and the most intersections of two that the
# runtime works out exactly: ``rectangle_limit`` and ``intersection_limit`` of
# ``scoped_regions.hpp``.
_RECTANGLE_LIMIT = 128
_INTERSECTION_LIMIT = 8192


def _read_runtime_file(name: str) -> str:
    return files("compiler.runtime").joinpath(name).read_text(encoding="utf-8")


def read_common_header() -> str:
    """
    Read the common header that generated sources include.

    It stays a single distributable support header, assembled from separately
    maintained units of the runtime.
    """
    base = (
        files(__spec__.parent)
        .joinpath("templates")
        .joinpath("common_functions.cuh")
        .read_text(encoding="utf-8")
    )
    units = _read_runtime_file("numeric.hpp")
    units += "\n" + _read_runtime_file("floating_environment.hpp")
    units += (
        "\n#ifdef FORT_OFFLOAD_ENABLED\n"
        + _read_runtime_file("offload.hpp")
        + "\n#endif\n"
    )
    return write_numerical_source_prologue() + base.replace(
        "// FORT_RUNTIME_UNITS", units
    )


def read_scoped_runtime() -> tuple[dict[str, str], RuntimeManifest]:
    """
    Read the files of the scoped runtime, by name, and its manifest.

    Each is the caller's own copy. The common compiled runtime is published
    independently of numerical entries.
    """
    outputs, manifest = _load_scoped_runtime()
    return dict(outputs), deepcopy(manifest)


@cache
def _load_scoped_runtime() -> tuple[dict[str, str], RuntimeManifest]:
    """
    Read and hash the runtime's files and build its manifest.

    This happens once in a process, since every entry carries them.
    """
    outputs = {
        published: (write_numerical_source_prologue() if file.contract else "")
        + _read_runtime_file(file.name)
        for published, file in _RUNTIME_FILES.items()
    }
    hashes = {
        name: sha256(content.encode()).hexdigest()
        for name, content in outputs.items()
    }
    identity = sha256(
        "\n".join(
            f"{name}:{digest}" for name, digest in sorted(hashes.items())
        ).encode()
    ).hexdigest()
    manifest: RuntimeManifest = {
        "schema_version": 1,
        "abi_version": RUNTIME_ABI_VERSION,
        "runtime_id": identity,
        "link_once": True,
        "numerical_contract": make_numerical_build_contract(),
        "headers": sorted(
            name for name in outputs if name.endswith((".h", ".hpp", ".cuh"))
        ),
        "sources": [
            {
                "path": "scoped_runtime.cu",
                "language": "cuda",
                "standard": "c++17",
                "host_openmp": True,
                "numerical_contract": make_numerical_build_contract(),
            },
            {
                "path": "fort_scoped_memory.f90",
                "language": "fortran",
                "module": "fort_scoped_memory",
            },
        ],
        "source_sha256": hashes,
        "rectangle_limit": _RECTANGLE_LIMIT,
        "intersection_limit": _INTERSECTION_LIMIT,
    }
    return outputs, manifest
