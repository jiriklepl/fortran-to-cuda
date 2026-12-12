"""The names that generated code gives what several emitters declare or use."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compiler.ir import ParallelRegion, Symbol


def name_lower(loop: object) -> str:
    """
    Name the first value of a loop variable.

    ``loop`` is the loop's number in its region, or its own suffix.
    """
    return f"fort_internal_lower{loop}"


def name_upper(loop: object) -> str:
    """Name the bound of a loop variable."""
    return f"fort_internal_upper{loop}"


def name_stride(loop: object) -> str:
    return f"fort_internal_stride{loop}"


def name_extent(loop: object) -> str:
    """Name the number of iterations of a loop."""
    return f"fort_internal_extent{loop}"


def name_ordinal(loop: object) -> str:
    """Name the number of the iteration of a loop that is running, from zero."""
    return f"fort_internal_ordinal{loop}"


def name_handle(array: Symbol) -> str:
    """Name the parameter of an entry that takes the array's handle."""
    return array.cpp_name + "_handle"


def name_device_pointer(array: Symbol) -> str:
    """Name the pointer to the array on the device."""
    return array.cpp_name + "_device"


def name_worker(region: ParallelRegion) -> str:
    """Name the host worker of a region."""
    return f"cpu_{region.id}"
