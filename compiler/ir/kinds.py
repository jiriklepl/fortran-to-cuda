"""The kinds of the scalar types under the supported ABI."""

from __future__ import annotations

from .nodes import ScalarType

# The kind of a default INTEGER, REAL or LOGICAL.
DEFAULT_KIND = 4

# The kind of DOUBLE PRECISION.
DOUBLE_KIND = 8

# The kind of a default CHARACTER.
CHARACTER_KIND = 1

KIND_OF = {
    ScalarType.INTEGER: DEFAULT_KIND,
    ScalarType.REAL32: DEFAULT_KIND,
    ScalarType.REAL: DOUBLE_KIND,
    ScalarType.LOGICAL: DEFAULT_KIND,
}
REAL_TYPES = frozenset({ScalarType.REAL32, ScalarType.REAL})

# A type spec of each scalar type, for error messages.
TYPE_SPEC_OF = {
    ScalarType.INTEGER: "INTEGER",
    ScalarType.REAL32: "REAL(4)",
    ScalarType.REAL: "REAL(8)",
    ScalarType.LOGICAL: "LOGICAL",
}

# The REAL type of each supported REAL kind.
REAL_OF_KIND = {
    KIND_OF[dtype]: dtype for dtype in (ScalarType.REAL32, ScalarType.REAL)
}


def promote(*types: ScalarType) -> ScalarType:
    """
    Promote the types of operands to the type of their arithmetic.

    It is the widest REAL among them, else INTEGER: an INTEGER and a REAL32
    give REAL32.
    """
    if ScalarType.REAL in types:
        return ScalarType.REAL
    return (
        ScalarType.REAL32 if ScalarType.REAL32 in types else ScalarType.INTEGER
    )
