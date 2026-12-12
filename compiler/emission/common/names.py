"""The names that generated code gives what several emitters declare or use."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compiler.ir import ParallelRegion, Symbol


def lower_name(loop: object) -> str:
    """
    The first value of a loop variable; ``loop`` is the loop's number in its
    region, or its own suffix.
    """
    return f"fort_internal_lower{loop}"


def upper_name(loop: object) -> str:
    """The bound of a loop variable."""
    return f"fort_internal_upper{loop}"


def stride_name(loop: object) -> str:
    return f"fort_internal_stride{loop}"


def extent_name(loop: object) -> str:
    """The number of iterations of a loop."""
    return f"fort_internal_extent{loop}"


def ordinal_name(loop: object) -> str:
    """The number of the iteration of a loop that is running, from zero."""
    return f"fort_internal_ordinal{loop}"


def handle_name(array: Symbol) -> str:
    """The parameter of an entry that takes the array's handle."""
    return array.cpp_name + "_handle"


def device_name(array: Symbol) -> str:
    """The pointer to the array on the device."""
    return array.cpp_name + "_device"


def worker_name(region: ParallelRegion) -> str:
    """The host worker of a region."""
    return f"cpu_{region.id}"
