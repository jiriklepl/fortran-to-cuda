"""Write Fortran test inputs without moving diagnostic locations."""

from pathlib import Path
from textwrap import dedent

from compiler.frontend import lower_file
from compiler.ir import FunctionIR


def lower_source(
    directory: Path,
    source: str,
    name: str = "entry",
    *,
    filename: str = "source.f90",
) -> FunctionIR:
    """Lower a complete source, including its own module or program."""
    path = directory / filename
    path.write_text(source)
    return lower_file(path, name)


def write_module(
    directory: Path,
    routines: str,
    *,
    specification: str = "",
    module: str = "example",
    filename: str | None = None,
) -> Path:
    path = directory / (filename or f"{module}.f90")
    path.write_text(
        dedent("""\
            module {module}
            {specification}
            contains
            {routines}
            end module {module}
            """).format(
            module=module, specification=specification, routines=routines
        )
    )
    return path


def write_ordinary_module(
    directory: Path, routines: str, specification: str = ""
) -> Path:
    """Place any USE statements before IMPLICIT NONE."""
    return write_module(
        directory,
        routines,
        specification=dedent("""\
            {specification}
            implicit none""").format(specification=specification),
        module="ordinary",
    )


def write_example(directory: Path, routines: str) -> Path:
    return write_module(
        directory,
        routines,
        filename="kernels.f90",
        specification=dedent("""\
            implicit none
            integer, parameter :: knd = kind(1.0d0)"""),
    )


def write_entry(
    specification: str,
    execution: str,
    arguments: str = "a,n",
    *,
    name: str = "entry",
) -> str:
    return dedent("""\
        subroutine {name}({arguments})
        {specification}
        {execution}
        end subroutine {name}""").format(
        name=name,
        arguments=arguments,
        specification=specification,
        execution=execution,
    )


def lower_entry(
    directory: Path,
    specification: str,
    execution: str,
    *,
    helpers: str = "",
    arguments: str = "a,n",
) -> FunctionIR:
    """Lower an Entry with optional module Helpers and a double kind knd."""
    entry = write_entry(specification, execution, arguments)
    if helpers and not helpers.endswith("\n"):
        helpers += "\n"
    return lower_file(write_example(directory, helpers + entry), "entry")


def lower_language_entry(
    directory: Path, body: str, declarations: str = "", arguments: str = "a,n"
) -> FunctionIR:
    """Keep the Entry header on line six of language.f90."""
    entry = write_entry(
        dedent("""\
            real(knd),intent(inout)::a(:)
            integer,intent(in)::n
            integer::i
            {declarations}""").format(declarations=declarations),
        body,
        arguments,
    )
    source = write_module(
        directory,
        "\n" + entry,
        module="language_case",
        filename="language.f90",
        specification="integer,parameter::knd=kind(1.d0)\n",
    )
    return lower_file(source, "entry")
