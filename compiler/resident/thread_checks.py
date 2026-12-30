"""
The checks that stop a program where several threads call a selected routine.

A selected routine shares the arrays that it keeps, and the domain, with all
its calls. Where threads make an **Opaque call**, nothing tells before the
program runs which routines they reach.
"""

from __future__ import annotations

from collections.abc import Collection

from compiler.frontend.syntax import (
    find_part,
    is_declared_pure,
    kind_of,
    parse_fortran,
)
from compiler.resident.editing import Edit, apply_edits
from compiler.resident.routines import (
    find_execution_start,
    list_routines,
    read_header,
)


def write_thread_checks(text: str, routines: Collection[str]) -> str:
    """
    Let ``routines`` of a source stop the program where several threads call
    them.

    These statements come to stand before the first of ``columns::column``:

        block
          use fort_resident_application, only: resident_require_one_thread
          call resident_require_one_thread('columns::column')
        end block

    A main program needs no check: one thread runs it. Nor does a PURE routine:
    it keeps no array, and OpenMP allows it no directive that threads share.
    """
    edits: list[Edit] = []
    for scope in list_routines(parse_fortran(text)):
        execution = find_part(scope.node, "Execution_Part")
        if (
            scope.qualified in routines
            and execution is not None
            and kind_of(read_header(scope.node)) != "Program_Stmt"
            and not is_declared_pure(scope.node)
        ):
            check = [
                "block\n",
                "  use fort_resident_application, only: resident_require_one_thread\n",
                f"  call resident_require_one_thread('{scope.qualified}')\n",
                "end block\n",
            ]
            edits.append(
                Edit.insert_before(find_execution_start(execution), check)
            )
    return "".join(apply_edits(text.splitlines(keepends=True), edits))
