"""Render size arithmetic and coordinate decoding from explicit schedules."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.ir import CompilationError

if TYPE_CHECKING:
    from compiler.ir import ParallelRegion, RegionSchedule


def read_region_schedule(region: ParallelRegion) -> RegionSchedule:
    """
    Read the schedule of a region.

    Raises CompilationError where the region has none.
    """
    if region.schedule is None:
        raise CompilationError(
            f"region {region.id} has no schedule; pass the plan through "
            "compiler.scheduling.schedule_plan before emission",
            region.loops[0].location,
        )
    return region.schedule


def write_checked_product(name: str, factors: tuple[str, ...]) -> list[str]:
    """
    Write the C++ lines that multiply ``factors`` into ``std::size_t name``.

    The generated code aborts where the product overflows, before a launch
    or the number of a region's points narrows it.

    For the name ``total`` and the one factor ``n``:

    std::size_t total = 0;
    if ((n) != 0) {
        total = 1;
        if (total > static_cast<std::size_t>(-1) / (n)) {
            std::cerr << "Iteration size product overflows size_t" << std::endl;
            std::abort();
        }
        total *= (n);
    }
    """
    # Test zero factors first: an empty domain must not overflow due to other
    # axes.
    active = " && ".join(f"({factor}) != 0" for factor in factors) or "true"
    lines = [
        f"std::size_t {name} = 0;",
        f"if ({active}) {{",
        f"    {name} = 1;",
    ]
    for factor in factors:
        lines.extend(
            [
                f"    if ({name} > static_cast<std::size_t>(-1) / ({factor})) {{",
                '        std::cerr << "Iteration size product overflows size_t" << std::endl;',
                "        std::abort();",
                "    }",
                f"    {name} *= ({factor});",
            ]
        )
    lines.append("}")
    return lines
