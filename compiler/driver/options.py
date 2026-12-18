"""Validated options shared by the public pipeline and command-line driver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from compiler.ir import CompilationError


class IndependentLoop(NamedTuple):
    """
    A loop whose iterations the program promises independent of each other: an
    OpenMP PARALLEL DO stood on it.

    ``first`` and ``last`` are the lines of its DO and END DO statements in the
    source that is compiled. The promise covers ``loops`` loops, this one and
    those directly inside it, as the directive's COLLAPSE says. ``private``
    are the names the directive made private.
    """

    first: int
    last: int
    loops: int
    private: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckedTuples:
    """
    Arrays whose **Checked tuples** the caller's **Index check** covers.

    ``arrays`` names the entry dummy arguments whose written tuples the check
    covers.
    ``reads`` names those of them whose read-only tuples it covers too.
    """

    arrays: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isinstance(name, str) or not name
            for name in (*self.arrays, *self.reads)
        ):
            raise CompilationError(
                "checked arrays are named by their entry arguments"
            )

    def normalize(self) -> CheckedTuples:
        """Return names in lower case, sorted and without duplicates."""
        return CheckedTuples(
            tuple(sorted({name.lower() for name in self.arrays})),
            tuple(sorted({name.lower() for name in self.reads})),
        )


NO_CHECKED_TUPLES = CheckedTuples()


@dataclass(frozen=True)
class CompilerOptions:
    # 0 turns fusion and scalar motion off, and still applies distribution or
    # interchange to a nest where that lets more of it run in parallel.
    # 1 enables checked scalar motion, fusion and addressing.
    opt_level: int = 1

    # The order in which the loops of a region run: "source" or "auto".
    # None means "auto" at level 1 and "source" at level 0.
    schedule: str | None = None

    # How array subscripts are computed: "source" for the INTEGER arithmetic of
    # the source, "auto" for wide indices where their range is proved.
    # None means "auto" at level 1 and "source" at level 0.
    indexing: str | None = None

    # Arrays whose **Checked tuples** the caller's **Index check** covers.
    checked_tuples: CheckedTuples = NO_CHECKED_TUPLES

    # Loops whose iterations the source promises independent: the dependence
    # proof takes the promise for the conflicts its model cannot decide (see
    # ``analysis.dependence.prove_region``).
    independent_loops: tuple[IndependentLoop, ...] = ()

    def __post_init__(self) -> None:
        if self.opt_level not in (0, 1):
            raise CompilationError("optimization level must be 0 or 1")

        if self.schedule not in (None, "source", "auto"):
            raise CompilationError("schedule must be source or auto")

        if self.indexing not in (None, "source", "auto"):
            raise CompilationError("indexing must be source or auto")

        if any(
            loop.loops < 1 or loop.first > loop.last
            for loop in self.independent_loops
        ):
            raise CompilationError(
                "an independent loop covers at least itself and ends after it begins"
            )

    @property
    def resolved_schedule(self) -> str:
        return self.schedule or ("auto" if self.opt_level else "source")

    @property
    def resolved_indexing(self) -> str:
        return self.indexing or ("auto" if self.opt_level else "source")


# What the public functions compile with when their caller gives no options.
DEFAULT_OPTIONS = CompilerOptions()
