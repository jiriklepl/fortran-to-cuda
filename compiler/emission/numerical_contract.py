"""
Public build semantics shared by generated numerical code and those who build
it.

This is a build requirement, not a numerical equivalence or IEEE-observer
proof. NVCC does not expose all of these options through preprocessor macros;
consumers must validate and record the actual compile command.
"""

from __future__ import annotations

import json
from functools import cache
from hashlib import sha256
from typing import TypedDict

CONTRACT_ID = "separate-arithmetic-v1"
CUDA_OPTIONS = (
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
)
HOST_OPTIONS = ("-ffp-contract=off",)


class _ContractPayload(TypedDict):
    schema_version: int
    id: str
    required_cuda_options: list[str]
    required_host_options: list[str]


class NumericalContract(_ContractPayload):
    """The contract's payload and the digest that identifies it."""

    identity: str


def _build_payload() -> _ContractPayload:
    return {
        "schema_version": 1,
        "id": CONTRACT_ID,
        "required_cuda_options": list(CUDA_OPTIONS),
        "required_host_options": list(HOST_OPTIONS),
    }


@cache
def _compute_identity() -> str:
    """Compute the digest of the contract's canonical text."""
    return sha256(
        json.dumps(
            _build_payload(), sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def make_numerical_build_contract() -> NumericalContract:
    """
    Make the numerical build contract, for consumers independent of each other.

    It is canonical, versioned metadata, and each call returns a fresh copy.
    """
    return {**_build_payload(), "identity": _compute_identity()}


def list_cuda_compile_options() -> tuple[str, ...]:
    """
    List the options that NVCC must get.

    They apply both the device's requirements and those of the generated host
    workers, which NVCC hands to the host compiler.
    """
    return (*CUDA_OPTIONS, *("-Xcompiler=" + option for option in HOST_OPTIONS))


def write_numerical_source_prologue() -> str:
    """
    Write the comment lines that open a generated source and name the contract.

    They bind the requirements into the identity of the source and of its
    artifacts, without a guard that would falsely claim to check them.
    """
    contract = make_numerical_build_contract()
    return (
        "// Compiler numerical build contract: "
        + contract["id"]
        + " "
        + contract["identity"]
        + "\n"
        "// Required NVCC options: "
        + " ".join(list_cuda_compile_options())
        + "\n"
        "// Consumers must enforce the public contract in the actual compile command.\n"
    )
