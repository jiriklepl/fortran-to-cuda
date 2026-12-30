"""
The checks that stop a program where several threads call a selected routine.

A selected routine shares the arrays that it keeps, and the domain, with all
its calls. Where threads make an **Opaque call**, nothing tells before the
program runs which routines they reach.
"""

from __future__ import annotations

from collections.abc import Collection

from compiler.frontend.syntax import find_part, kind_of, parse_fortran
from compiler.resident.editing import Edit, apply_edits
from compiler.resident.routines import (
    find_line_span,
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

    A main program needs no check: one thread runs it.
    """
    edits: list[Edit] = []
    for scope in list_routines(parse_fortran(text)):
        execution = find_part(scope.node, "Execution_Part")
        if (
            scope.qualified in routines
            and execution is not None
            and kind_of(read_header(scope.node)) != "Program_Stmt"
        ):
            begin = min(
                span[0]
                for item in execution.content
                if (span := find_line_span(item)) is not None
            )
            check = [
                "block\n",
                "  use fort_resident_application, only: resident_require_one_thread\n",
                f"  call resident_require_one_thread('{scope.qualified}')\n",
                "end block\n",
            ]
            edits.append(Edit.insert_before(begin, check))
    return "".join(apply_edits(text.splitlines(keepends=True), edits))
