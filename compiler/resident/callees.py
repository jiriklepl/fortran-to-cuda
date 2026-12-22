"""
The **Routines** that a call of the sources may run, without matching types.

``resolve_call`` takes a call of a routine's body to every routine that it may
run: each specific routine of a generic interface, each possible binding,
the routines of a defined operation, an intrinsic subroutine, or
**Outside code**.
Where it may run what the sources do not show, it gives the reason.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from enum import Enum
from fnmatch import fnmatchcase
from typing import Literal, NamedTuple

from fparser.two.Fortran2003 import Data_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import (
    Actual,
    list_explicit_dummies,
    pair_actuals,
)
from compiler.frontend.openmp import list_directives
from compiler.frontend.resolver import (
    Declared,
    Resolver,
)
from compiler.frontend.syntax import (
    INTRINSIC_FUNCTIONS,
    declares_routine_pointers,
    find_header,
    find_part,
    get_actual_value,
    get_argument_list,
    get_assignment_target,
    get_assignment_value,
    get_bound_name,
    get_call_receiver,
    get_declared_binding,
    get_designator,
    get_extended_type,
    get_generic_name,
    get_header_binding,
    get_header_prefix,
    get_initial_target,
    get_keyword,
    get_literal_kind,
    get_operator,
    get_result_name,
    get_routine_interface,
    get_routine_name,
    is_header,
    is_separate_module_procedure,
    kind_of,
    list_actual_arguments,
    list_children,
    list_declared_names,
    list_entity_names,
    list_operands,
    list_procedure_statement_names,
    list_reference_parts,
    list_written_in,
    parse_alone,
    read_binding_label,
    read_generic_binding,
    read_label,
    read_specific_binding,
    require_part,
    unwrap_parentheses,
    walk_ancestors,
    walk_nodes,
)
from compiler.frontend.uses import read_use_statement
from compiler.resident.associations import Scopes, calls_function
from compiler.resident.names import (
    DEFINED_OPERATIONS,
    Entity,
    Modules,
    Named,
    Names,
    Redefinitions,
    Variable,
    VisibleNames,
    declaration_keeps_value,
    list_path_parts,
    list_subscripts,
    read_generic_specs,
    read_path,
)
from compiler.resident.openmp_directives import read_directive
from compiler.resident.routines import (
    Declaration,
    collapse_blanks,
    is_unit,
    list_dummy_names,
    list_interface_bodies,
    list_names_in,
    list_unit_chain,
    normalize,
    read_declarations,
    read_header,
    read_routine_name,
    read_unit_name,
)

# The qualified name that stands for all **Outside code**.
# It calls each routine of the sources that the sources hand it.
OUTSIDE = "$outside"

# The one that stands for the routines that the description names **Outside
# code** (see ``SourceRoutines.outside_code``).
# It calls each routine of the sources that the sources hand to them.
DESCRIBED_OUTSIDE = "$outside::described"

# The prefix of the qualified names that stand for intrinsic routines:
# ``$intrinsic::move_alloc``.
INTRINSIC = "$intrinsic::"

# The routines that a scope writes.
_ROUTINES = frozenset({"Subroutine_Subprogram", "Function_Subprogram"})

# The INTENT that an attribute or an INTENT statement gives, in normalized
# text: ``intent(inout)``.
_INTENT = re.compile(r"intent\((in|out|inout)\)")

_VALUE = re.compile(r"\bvalue\b")
_POINTER = re.compile(r"\bpointer\b")

# An intrinsic type spec, in normalized text: ``real(8)``, ``character(*)``.
_INTRINSIC_TYPE = re.compile(
    r"(?:integer|real|doubleprecision|complex|doublecomplex|logical"
    r"|character)(?![a-z0-9_])"
)

# An IMPLICIT statement, in normalized text, that may give a name a derived
# type: ``implicittype(grid)(g)``.
_IMPLICIT_DERIVED = re.compile(r"(?:type|class)\(")

# A line that includes a file: ``include 'grid.inc'``.
_INCLUDE = re.compile(r"""(?im)^[ \t]*include[ \t]*['"]""")

# The operations of intrinsic operators, which a generic interface may give
# a routine of its own.
_INTRINSIC_OPERATIONS = frozenset(
    {
        "Add_Operand",
        "And_Operand",
        "Equiv_Operand",
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Level_3_Expr",
        "Level_4_Expr",
        "Level_5_Expr",
        "Mult_Operand",
        "Or_Operand",
    }
)


# Operations whose operands a Routine can receive as Actual arguments.
OPERATIONS = DEFINED_OPERATIONS | _INTRINSIC_OPERATIONS | {"Assignment_Stmt"}


class _Category(Enum):
    """The intrinsic types, by the intrinsic operations that they take."""

    NUMERIC = "numeric"

    # Numeric, but with no ordering: ``<`` of two COMPLEX values is no
    # intrinsic operation.
    COMPLEX = "complex"

    LOGICAL = "logical"

    # Of the default kind: CHARACTER values of two kinds take no intrinsic
    # operation together.
    CHARACTER = "character"


# Each intrinsic type spec, in normalized text, by its category.
_CATEGORIES = (
    (re.compile(r"(?:complex|doublecomplex)(?![a-z0-9_])"), _Category.COMPLEX),
    (
        re.compile(r"(?:integer|real|doubleprecision)(?![a-z0-9_])"),
        _Category.NUMERIC,
    ),
    (re.compile(r"logical(?![a-z0-9_])"), _Category.LOGICAL),
    (re.compile(r"character(?![a-z0-9_])(?!.*kind)"), _Category.CHARACTER),
)

# The category of each kind of literal constant.
_LITERAL_CATEGORIES = {
    "Int_Literal_Constant": _Category.NUMERIC,
    "Real_Literal_Constant": _Category.NUMERIC,
    "Complex_Literal_Constant": _Category.COMPLEX,
    "Logical_Literal_Constant": _Category.LOGICAL,
    "Char_Literal_Constant": _Category.CHARACTER,
}

# The intrinsic functions whose result is a scalar of one category, by
# their names: ``size(a, 2)`` is a scalar INTEGER.
_SCALAR_RESULTS = {
    "allocated": _Category.LOGICAL,
    "associated": _Category.LOGICAL,
    "extends_type_of": _Category.LOGICAL,
    "is_contiguous": _Category.LOGICAL,
    "kind": _Category.NUMERIC,
    "len": _Category.NUMERIC,
    "present": _Category.LOGICAL,
    "rank": _Category.NUMERIC,
    "same_type_as": _Category.LOGICAL,
    "size": _Category.NUMERIC,
    "storage_size": _Category.NUMERIC,
}

# Those whose result is a scalar where only their mask is given, no DIM:
# ``any(a > 0)``.
_REDUCED_RESULTS = {
    "all": _Category.LOGICAL,
    "any": _Category.LOGICAL,
    "count": _Category.NUMERIC,
}

# The intrinsic operators, in lower case, by the operands they take.
_ARITHMETIC = frozenset({"+", "-", "*", "/", "**"})
_EQUALITY = frozenset({"==", "/=", ".eq.", ".ne."})
_ORDERING = frozenset({"<", "<=", ">", ">=", ".lt.", ".le.", ".gt.", ".ge."})
_LOGICAL_OPERATORS = frozenset({".not.", ".and.", ".or.", ".eqv.", ".neqv."})

# An intrinsic type spec, in normalized text, with its kind: ``real(kind=rp)``.
_TYPE_AND_KIND = re.compile(
    r"(integer|real|complex|logical|doubleprecision)(?:\((?:kind=)?(\w+)\))?"
)

_OPTIONAL = re.compile(r"\boptional\b")

# The attributes that make two **Dummy arguments** of one type, kind and rank
# distinguishable.
_POINTER_OR_ALLOCATABLE = re.compile(r"\b(?:pointer|allocatable)\b")

# The type spec of an object of a derived type, in normalized text, with the
# name of the type: ``class(grid)``.
_DERIVED = re.compile(r"(?:type|class)\((\w+)\)")

# The statements that may run a routine of defined input or output.
TRANSFERRING = frozenset({"Read_Stmt", "Write_Stmt", "Print_Stmt"})

# What gives a derived type a routine of defined input or output:
# ``generic :: write(formatted) => write_point`` or
# ``interface read(unformatted)``.
_DEFINED_IO = re.compile(r"(?i)\b(?:read|write)\s*\(\s*(?:un)?formatted\s*\)")


def _declares_reduction(text: str) -> bool:
    """Tell whether a directive may give a reduction its own combiner."""
    try:
        return any(
            re.match(r"(?i)declare\s*reduction\b", directive.text)
            for directive in list_directives(text.splitlines())
        )
    except ValueError:
        # The statement analysis reports the unreadable directive.
        return True


class IntrinsicRoutine(NamedTuple):
    """An intrinsic subroutine, or a function of an intrinsic module."""

    # The names of its **Dummy arguments**, in order.
    dummies: tuple[str, ...]

    # Those through which it may change its **Actual arguments**: those that
    # the standard gives INTENT(OUT) or INTENT(INOUT).
    changed: frozenset[str]

    # Those whose **Actual arguments** it hands to **Outside code**:
    # ``c_loc(x)`` hands it ``x``.
    handed: frozenset[str] = frozenset()

    # Set False only when all effects are confined to the arguments.
    # A collective, for example, synchronizes even with a local result.
    external_state: bool = True


def _declare_intrinsic(
    dummies: str,
    changed: str,
    handed: str = "",
    *,
    external_state: bool = True,
) -> IntrinsicRoutine:
    """
    Declare an intrinsic routine by its dummy arguments, each list in one
    string: ``_declare_intrinsic("cptr fptr", "fptr")`` for
    ``c_f_procpointer``.
    """
    return IntrinsicRoutine(
        tuple(dummies.split()),
        frozenset(changed.split()),
        frozenset(handed.split()),
        external_state,
    )


_ATOMIC = _declare_intrinsic("atom value stat", "atom stat")
_FETCHING = _declare_intrinsic("atom value old stat", "atom old stat")
_COLLECTIVE = _declare_intrinsic("a result_image stat errmsg", "a stat errmsg")

# The intrinsic subroutines of the standard (Fortran 2023, 16.9).
_STANDARD_SUBROUTINES = {
    "atomic_add": _ATOMIC,
    "atomic_and": _ATOMIC,
    "atomic_cas": _declare_intrinsic(
        "atom old compare new stat", "atom old stat"
    ),
    "atomic_define": _ATOMIC,
    "atomic_fetch_add": _FETCHING,
    "atomic_fetch_and": _FETCHING,
    "atomic_fetch_or": _FETCHING,
    "atomic_fetch_xor": _FETCHING,
    "atomic_or": _ATOMIC,
    "atomic_ref": _declare_intrinsic("value atom stat", "value stat"),
    "atomic_xor": _ATOMIC,
    "co_broadcast": _declare_intrinsic(
        "a source_image stat errmsg", "a stat errmsg"
    ),
    "co_max": _COLLECTIVE,
    "co_min": _COLLECTIVE,
    "co_reduce": _declare_intrinsic(
        "a operation result_image stat errmsg", "a stat errmsg"
    ),
    "co_sum": _COLLECTIVE,
    "cpu_time": _declare_intrinsic("time", "time"),
    "date_and_time": _declare_intrinsic(
        "date time zone values", "date time zone values"
    ),
    "event_query": _declare_intrinsic("event count stat", "count stat"),
    "execute_command_line": _declare_intrinsic(
        "command wait exitstat cmdstat cmdmsg",
        "exitstat cmdstat cmdmsg",
    ),
    "fail_image": _declare_intrinsic("", ""),
    "get_command": _declare_intrinsic(
        "command length status errmsg", "command length status errmsg"
    ),
    "get_command_argument": _declare_intrinsic(
        "number value length status errmsg", "value length status errmsg"
    ),
    "get_environment_variable": _declare_intrinsic(
        "name value length status trim_name errmsg",
        "value length status errmsg",
    ),
    "move_alloc": _declare_intrinsic(
        "from to stat errmsg", "from to stat errmsg"
    ),
    "mvbits": _declare_intrinsic(
        "from frompos len to topos", "to", external_state=False
    ),
    "random_init": _declare_intrinsic("repeatable image_distinct", ""),
    "random_number": _declare_intrinsic("harvest", "harvest"),
    "random_seed": _declare_intrinsic("size put get", "size get"),
    "split": _declare_intrinsic(
        "string set pos back", "pos", external_state=False
    ),
    "system_clock": _declare_intrinsic(
        "count count_rate count_max",
        "count count_rate count_max",
    ),
    # Both forms: ``tokens`` and ``separator``, or ``first`` and ``last``.
    "tokenize": _declare_intrinsic(
        "string set tokens separator first last",
        "tokens separator first last",
        external_state=False,
    ),
}

# The routines of ``iso_c_binding`` that change their arguments or hand them
# to **Outside code**.
_ISO_C_BINDING_ROUTINES = {
    "c_f_pointer": _declare_intrinsic("cptr fptr shape lower", "fptr"),
    "c_f_procpointer": _declare_intrinsic("cptr fptr", "fptr"),
    "c_f_strpointer": _declare_intrinsic("cstrarray fstrptr nchars", "fstrptr"),
    "c_funloc": _declare_intrinsic("x", "", "x", external_state=False),
    "c_loc": _declare_intrinsic("x", "", "x"),
}

# The subroutines of ``ieee_arithmetic`` and ``ieee_exceptions``.
_IEEE_SUBROUTINES = {
    "ieee_get_flag": _declare_intrinsic("flag flag_value", "flag_value"),
    "ieee_get_halting_mode": _declare_intrinsic("flag halting", "halting"),
    "ieee_get_modes": _declare_intrinsic("modes", "modes"),
    "ieee_get_rounding_mode": _declare_intrinsic(
        "round_value radix", "round_value"
    ),
    "ieee_get_status": _declare_intrinsic("status_value", "status_value"),
    "ieee_get_underflow_mode": _declare_intrinsic("gradual", "gradual"),
    "ieee_set_flag": _declare_intrinsic("flag flag_value", ""),
    "ieee_set_halting_mode": _declare_intrinsic("flag halting", ""),
    "ieee_set_modes": _declare_intrinsic("modes", ""),
    "ieee_set_rounding_mode": _declare_intrinsic("round_value radix", ""),
    "ieee_set_status": _declare_intrinsic("status_value", ""),
    "ieee_set_underflow_mode": _declare_intrinsic("gradual", ""),
}

# The intrinsic routines that change their arguments or hand them to
# **Outside code**, and the other intrinsic subroutines.
INTRINSIC_ROUTINES: Mapping[str, IntrinsicRoutine] = {
    **_STANDARD_SUBROUTINES,
    **_ISO_C_BINDING_ROUTINES,
    **_IEEE_SUBROUTINES,
}


# The intrinsic functions of the standard that the parser does not know
# (Fortran 2023, 16.7).
_LATER_INTRINSIC_FUNCTIONS = frozenset(
    {
        "acosd",
        "acospi",
        "asind",
        "asinpi",
        "atan2d",
        "atan2pi",
        "atand",
        "atanpi",
        "cosd",
        "coshape",
        "cospi",
        "failed_images",
        "get_team",
        "image_index",
        "image_status",
        "is_contiguous",
        "lcobound",
        "num_images",
        "out_of_range",
        "rank",
        "reduce",
        "selected_logical_kind",
        "sind",
        "sinpi",
        "stopped_images",
        "tand",
        "tanpi",
        "team_number",
        "this_image",
        "ucobound",
    }
)


class Callee(NamedTuple):
    """A routine that a call may run."""

    # Its qualified name (see ``routines.Routine``), or one that
    # ``INTRINSIC`` starts.
    routine: str

    # The **Dummy argument** that the object of a type-bound call is for:
    # ``self`` for ``obj%grow(n)`` of ``procedure, pass(self) :: grow``.
    # None where the call passes no object.
    passed: str | None = None

    # A caller uses the names of the interface body.
    # Associate those with the implementation by position.
    interface_dummies: tuple[str, ...] | None = None

    # A declaration names an interface the sources do not show.
    # The implementation alone cannot tell which keywords are valid.
    unknown_interface: bool = False


def pair_call_arguments(
    dummies: Sequence[str], actuals: Iterable[Base], target: Callee | None
) -> Iterator[Actual[str]]:
    """Associate written arguments through PASS and interface keywords."""
    if target is None:
        yield from pair_actuals(dummies, actuals)
        return
    if target.interface_dummies is None:
        yield from pair_actuals(
            list_explicit_dummies(dummies, target.passed), actuals
        )
        return
    mapped = dict(zip(target.interface_dummies, dummies, strict=False))
    written = [key for key, name in mapped.items() if name != target.passed]
    for value, name in pair_actuals(written, actuals):
        yield Actual(value, mapped.get(name) if name else None)


class ArgumentType(NamedTuple):
    """
    The intrinsic type, kind and rank of an argument, by which a reference
    of a generic interface takes a routine of it.

    ``ArgumentType("real(kinds::rp)", 1)`` for ``real(rp) :: to(:)``, where
    ``rp`` is the constant of the module ``kinds``.
    """

    # The type with its kind, a named kind as ``module::name``.
    type_and_kind: str

    rank: int


class DummyType(NamedTuple):
    """What a **Dummy argument** takes of an **Actual argument**."""

    # None where the sources do not show it, for a type other than an
    # intrinsic one, and for a POINTER or ALLOCATABLE one, which another
    # routine of one generic interface may differ from by that alone.
    argument: ArgumentType | None

    optional: bool


class OutsideCode(NamedTuple):
    """**Outside code** that a call may run."""

    # Its interface body in the sources, which may give its **Dummy
    # arguments** INTENT or VALUE.
    # None where no interface of the sources tells them.
    interface: Base | None = None

    # Whether the description names it (see ``SourceRoutines.outside_code``).
    described: bool = False

    # Whether it is the routine of a defined operation or assignment, which
    # the operation runs with no interface that the sources show.
    # It changes none of its operands, and keeps one only through a pointer
    # (see ``change_summaries``).
    # Other outside code changes its **Actual arguments** where no interface
    # tells.
    defines_operation: bool = False

    # The passed object in the visible interface of a binding.
    passed: str | None = None

    def list_written_dummies(self) -> list[str] | None:
        """List dummy arguments the caller can supply, if known."""
        if self.interface is None:
            return None
        return list_explicit_dummies(
            list_dummy_names(self.interface), self.passed
        )


class OutsideCall(NamedTuple):
    """What remains known about a call of Outside code after rewriting."""

    described: bool
    dummies: tuple[str, ...]
    c_funptrs: frozenset[str]


def may_mean_intrinsic(
    resolver: Resolver, chain: Iterable[Base], name: str, intrinsic: str
) -> bool:
    """Follow USE renames and re-exports of an intrinsic module name."""
    origins = resolver.find_origins(chain, name)
    return (
        name == intrinsic if origins is None else intrinsic in origins.intrinsic
    )


def _list_interface_scopes(node: Base, name: str) -> Iterator[Base]:
    """Look in the interface body, then in its hosts where IMPORT allows."""
    yield node
    for statement in _list_specification_statements(node):
        if kind_of(statement) != "Import_Stmt":
            continue
        names = list_names_in(statement)
        if not names or name in names:
            yield from (
                host
                for host in walk_ancestors(node)
                if is_unit(host)
                or kind_of(host)
                in {*_ROUTINES, "Main_Program", "Block_Construct"}
            )
            return


def read_outside_call(code: OutsideCode, modules: Modules) -> OutsideCall:
    """Keep the dummy arguments that accept a C function pointer."""
    node = code.interface
    if node is None:
        return OutsideCall(code.described, (), frozenset())

    dummies = list_dummy_names(node)
    pointers: set[str] = set()
    for name, declaration in read_declarations(node).items():
        derived = _DERIVED.fullmatch(normalize(declaration.dtype))
        if derived is None or name not in dummies:
            continue
        chain = _list_interface_scopes(node, derived[1])
        if may_mean_intrinsic(modules.resolver, chain, derived[1], "c_funptr"):
            pointers.add(name)
    return OutsideCall(code.described, dummies, frozenset(pointers))


class DummyRoutine(NamedTuple):
    """The routine and dummy name that identify a callback argument."""

    routine: str
    name: str


class MissingBody(NamedTuple):
    """A visible interface whose implementation the sources do not show."""

    reason: str
    dummies: Sequence[str]


class Callees(NamedTuple):
    """The routines that a call may run, or why it may run another."""

    routines: tuple[Callee, ...] = ()
    outside: tuple[OutsideCode, ...] = ()

    # Why the call may run a routine besides these, such as ``calls
    # configure, which no source defines``.
    # Reasons with known interfaces are kept separately in missing.
    unresolved: str | None = None

    # An intrinsic can depend on external state even when its arguments
    # never change, as IMAGE_STATUS does.
    external_state: bool = False

    # A known caller can supply a target without proving completeness.
    dummies: tuple[DummyRoutine, ...] = ()

    # Keep these reasons separate until the call supplies its keywords.
    missing: tuple[MissingBody, ...] = ()

    @property
    def reason(self) -> str | None:
        """Explain why the possible targets are incomplete."""
        if not self.missing:
            return self.unresolved
        reasons = [self.unresolved] if self.unresolved else []
        reasons.extend(item.reason for item in self.missing)
        return "; ".join(dict.fromkeys(reasons))


def join_callees(found: Iterable[Callees]) -> Callees:
    """Join the routines that one call may run by each of several meanings."""
    found = list(found)
    reasons = [item.unresolved for item in found if item.unresolved]
    return Callees(
        tuple(
            dict.fromkeys(
                callee for callees in found for callee in callees.routines
            )
        ),
        # Bindings of one interface can pass the object differently.
        # Use identity because parser nodes are unhashable.
        tuple(
            {
                (id(code.interface), code.passed): code
                for callees in found
                for code in callees.outside
            }.values()
        ),
        "; ".join(dict.fromkeys(reasons)) if reasons else None,
        external_state=any(callees.external_state for callees in found),
        dummies=tuple(dummy for callees in found for dummy in callees.dummies),
        missing=tuple(body for callees in found for body in callees.missing),
    )


class SourceRoutines(NamedTuple):
    """
    What a call needs to know of the routines of the sources, each by its
    qualified name (see ``routines.Routine``).
    """

    # The lower-case names of the **Dummy arguments** of each routine, in
    # order, and of each of ``INTRINSIC_ROUTINES`` by its ``INTRINSIC`` name.
    dummy_names: Mapping[str, tuple[str, ...]]

    # The functions whose result is a pointer.
    pointer_results: frozenset[str]

    # Whether a source gives a derived type a routine of defined input or
    # output, which a READ, WRITE or PRINT statement may run.
    defines_io: bool

    # The type of each **Dummy argument** of each routine of the sources, by
    # its name.
    dummy_types: Mapping[str, Mapping[str, DummyType]] = {}

    # Whether a source may declare a reduction for OpenMP, whose combiner a
    # reduction clause may run (see ``_declares_reduction``).
    declares_reductions: bool = False

    # The routines with BIND(C), which **Outside code** may call.
    bound_to_c: frozenset[str] = frozenset()

    # The variables of modules with BIND(C), which **Outside code** may
    # change by their names.
    bound_variables: frozenset[Variable] = frozenset()

    # Those whose binding labels a literal gives, by their labels:
    # ``{"step": ("config::step",)}`` for ``subroutine step() bind(c)``.
    labels: Mapping[str, tuple[str, ...]] = {}

    # The routines that a procedure pointer points to as its declaration
    # makes it, ``procedure(f), pointer :: pp => f``.
    # **Outside code** that is handed the pointer may call them.
    pointer_targets: frozenset[str] = frozenset()

    # Candidates by binding name, before checking a call's keywords.
    bindings: Mapping[str, Callees] = {}

    # The names of the procedure pointer components of those types.
    pointer_components: frozenset[str] = frozenset()

    # Whether a module that no source holds may define derived types, whose
    # bindings are **Outside code**.
    outside_types: bool = False

    # The derived types of the sources that extend none that no source
    # defines, by their lower-case names.
    closed_types: frozenset[str] = frozenset()

    # The routines that the bindings of the types of the sources run, where
    # the type extends one that no source defines: **Outside code** may call
    # them on such an object.
    outside_overrides: frozenset[str] = frozenset()

    # Whether a source includes a file, which may define derived types.
    includes: bool = False

    # The routines that an application's description names **Outside code**,
    # by lower-case names or patterns such as ``mpi_*``.
    # One that the sources give no body follows the rule of outside code,
    # also where an interface without BIND(C) declares it.
    outside_code: tuple[str, ...] = ()

    # What each operator and assignment runs, by its generic spec (see
    # ``names.read_generic_specs``): the routines of all its interfaces and
    # generic bindings in the sources.
    operators: Mapping[str, Callees] = {}

    # Whether a polymorphic object may have a type with a FINAL binding that
    # no scope around it shows: one that extends another, or any where a
    # source declares ``class(*)``.
    finalizes_unseen: bool = False

    defines_final: bool = False


def read_source_routines(
    texts: Sequence[str],
    trees: Sequence[Base],
    units: Mapping[str, Base],
    routines: Sequence[Scopes],
    modules: Modules,
    outside_code: Iterable[str] = (),
) -> SourceRoutines:
    """
    Read what calls need to know of the routines ``routines`` of the sources
    ``texts`` (see ``SourceRoutines``).

    ``units`` maps the modules and submodules of the sources by name (see
    ``routines.map_units``).
    ``outside_code`` names routines that are **Outside code** (see
    ``SourceRoutines.outside_code``).
    """
    known = SourceRoutines(
        dummy_names={
            **{
                INTRINSIC + name: routine.dummies
                for name, routine in INTRINSIC_ROUTINES.items()
            },
            **{
                scopes.routine.qualified: list_dummy_names(scopes.routine.node)
                for scopes in routines
            },
        },
        pointer_results=frozenset(
            scopes.routine.qualified
            for scopes in routines
            if _has_pointer_result(scopes.names)
        ),
        dummy_types={
            scopes.routine.qualified: {
                dummy: _read_dummy_type(dummy, scopes.names)
                for dummy in list_dummy_names(scopes.routine.node)
            }
            for scopes in routines
        },
        defines_io=any(_DEFINED_IO.search(text) for text in texts),
        declares_reductions=any(_declares_reduction(text) for text in texts),
        bound_to_c=frozenset(
            scopes.routine.qualified
            for scopes in routines
            if _binds_to_c(read_header(scopes.routine.node))
        ),
        labels=_collect_labels(routines),
        bound_variables=frozenset(
            variable
            for unit in units.values()
            for variable in _list_bound_variables(unit)
        ),
        outside_types=any(
            modules.resolver.may_bring_any_name(read_use_statement(statement))
            for tree in trees
            for statement in walk(tree)
            if kind_of(statement) == "Use_Stmt"
        ),
        includes=any(_INCLUDE.search(text) for text in texts),
        outside_code=tuple(pattern.lower() for pattern in outside_code),
    )
    return _read_derived_types(
        known,
        [
            *(
                Names.look_in_unit(chain, modules)
                for unit in units.values()
                if (chain := list_unit_chain(unit, units)) is not None
            ),
            *(scopes.names for scopes in routines),
            *(
                scopes.names.look_at(part)
                for scopes in routines
                for block in walk(
                    find_part(scopes.routine.node, "Execution_Part")
                )
                if kind_of(block) == "Block_Construct"
                if (part := find_part(block, "Specification_Part")) is not None
            ),
        ],
        "class(*)" in "".join(normalize(text) for text in texts),
    )


def _read_derived_types(
    known: SourceRoutines, lookups: Sequence[VisibleNames], unlimited: bool
) -> SourceRoutines:
    """
    Read what the derived types, the interfaces of operators and assignment,
    and the procedure pointers that the scopes of ``lookups`` declare run.

    ``unlimited`` tells whether a source declares ``class(*)``.
    """
    bound: dict[str, list[Callees]] = {}
    generic: dict[str, set[str]] = {}
    operators: dict[str, list[Callees]] = {}
    pointer_components: set[str] = set()
    pointer_targets: set[str] = set()

    # Each derived type by its name: the type it extends, and the routines
    # that its bindings run.
    parents: dict[str, str | None] = {}
    overrides: dict[str, set[str]] = {}
    finalizes = False

    for lookup in lookups:
        part = find_part(lookup.list_scopes()[0], "Specification_Part")
        for item in walk(part) if part is not None else ():
            kind = kind_of(item)
            if kind == "Derived_Type_Def":
                header = require_part(item, "Derived_Type_Stmt")
                (name,) = list_declared_names(header)
                parents[name] = get_extended_type(header)
                for binding in walk(item):
                    if kind_of(binding) == "Final_Binding":
                        finalizes = True
                    elif kind_of(binding) == "Specific_Binding":
                        specific = read_specific_binding(binding)
                        if "deferred" in specific.attributes:
                            continue

                        found = _bind(
                            _resolve_name(
                                specific.routine, lookup, known, specific=True
                            ),
                            specific.attributes,
                            known,
                        )
                        bound.setdefault(specific.name, []).append(found)
                        overrides.setdefault(name, set()).update(
                            callee.routine for callee in found.routines
                        )
                    elif kind_of(binding) == "Generic_Binding":
                        listed = read_generic_binding(binding)
                        for spec in read_generic_specs(listed.spec) or {
                            listed.spec.lower()
                        }:
                            generic.setdefault(spec, set()).update(
                                listed.bindings
                            )
                    elif kind_of(binding) == "Proc_Component_Def_Stmt":
                        pointer_components.update(list_declared_names(binding))
            elif kind == "Proc_Decl":
                target = get_initial_target(item)
                if kind_of(target) == "Name":
                    pointer_targets.update(
                        callee.routine
                        for callee in _resolve_name(
                            str(target).lower(), lookup, known
                        ).routines
                        if not callee.routine.startswith(INTRINSIC)
                    )
            elif kind == "Interface_Block":
                for spec in read_generic_specs(
                    str(require_part(item, "Interface_Stmt"))
                ):
                    operators.setdefault(spec, []).append(
                        join_callees(
                            _resolve_name(name, lookup, known, specific=True)
                            for name in list_specific_names(item)
                        )
                    )

    bindings = {name: join_callees(found) for name, found in bound.items()}
    for name, listed in generic.items():
        found = [bindings[each] for each in listed if each in bindings]
        if read_generic_specs(name):
            # The operands of an operation go to the routine by position.
            operators.setdefault(name, []).extend(
                callees._replace(
                    routines=tuple(
                        Callee(callee.routine) for callee in callees.routines
                    )
                )
                for callees in found
            )
        else:
            bindings[name] = join_callees(
                [bindings.get(name, Callees()), *found]
            )
    return known._replace(
        pointer_targets=frozenset(pointer_targets),
        bindings=bindings,
        pointer_components=frozenset(pointer_components),
        closed_types=frozenset(
            name for name in parents if not _extends_outside(name, parents)
        ),
        outside_overrides=frozenset(
            routine
            for name, routines in overrides.items()
            if _extends_outside(name, parents)
            for routine in routines
        ),
        operators={
            spec: join_callees(found) for spec, found in operators.items()
        },
        defines_final=finalizes,
        # A polymorphic object of a type without FINAL may be of an
        # extension with FINAL, or with a component of one.
        finalizes_unseen=finalizes
        and (unlimited or any(parent for parent in parents.values())),
    )


def _extends_outside(name: str, parents: Mapping[str, str | None]) -> bool:
    """
    Tell whether a derived type extends, at some step, one that no source
    defines.
    """
    seen: set[str] = set()
    parent = parents.get(name)
    while parent is not None and parent not in seen:
        if parent not in parents:
            return True
        seen.add(parent)
        parent = parents[parent]
    return False


def _list_bound_variables(unit: Base) -> Iterator[Variable]:
    """
    List the variables of a module or a submodule that BIND(C) gives a
    binding label, by an attribute or by a BIND statement.
    """
    name = read_unit_name(unit)
    for variable, declared in read_declarations(unit).items():
        if "bind(" in normalize(declared.attributes):
            yield Variable(name, variable)
    for statement in _list_specification_statements(unit):
        if kind_of(statement) == "Bind_Stmt":
            for variable in list_entity_names(statement):
                if not variable.startswith("/"):
                    yield Variable(name, variable)


def _binds_to_c(header: Base) -> bool:
    """Tell whether a **Header** has a BIND clause; a main program's none."""
    return is_header(header) and get_header_binding(header) is not None


def _has_pointer_result(names: Names) -> bool:
    """Tell whether a routine is a function whose result is a pointer."""
    header = read_header(names.node)
    return (
        kind_of(header) == "Function_Stmt"
        and get_result_name(header) in names.scopes[0].pointers
    )


def _collect_labels(
    routines: Sequence[Scopes],
) -> dict[str, tuple[str, ...]]:
    """
    Collect the routines with BIND(C) whose binding labels a literal gives,
    by their labels.
    """
    labels: dict[str, tuple[str, ...]] = {}
    for scopes in routines:
        routine = scopes.routine
        label = read_label(read_header(routine.node))
        if label is not None:
            labels[label] = (*labels.get(label, ()), routine.qualified)
    return labels


def _bind(
    callees: Callees, attributes: Sequence[str], routines: SourceRoutines
) -> Callees:
    """
    Give the routines of a binding the **Dummy argument** that the object of
    a type-bound call is for: the one that PASS names, else the first.
    """
    if "nopass" in attributes:
        return callees

    named = next(
        (
            attribute.removeprefix("pass(").removesuffix(")")
            for attribute in attributes
            if attribute.startswith("pass(")
        ),
        None,
    )

    def find_passed(dummies: Sequence[str]) -> str | None:
        return named or next(iter(dummies), None)

    def bind_object(callee: Callee) -> Callee:
        dummies = routines.dummy_names[callee.routine]
        written = callee.interface_dummies or dummies
        passed = find_passed(written)
        if passed is not None and callee.interface_dummies is not None:
            passed = dict(zip(written, dummies, strict=False)).get(passed)
        return callee._replace(passed=passed)

    return callees._replace(
        routines=tuple(bind_object(callee) for callee in callees.routines),
        outside=tuple(
            code._replace(passed=find_passed(list_dummy_names(code.interface)))
            if code.interface is not None
            else code
            for code in callees.outside
        ),
        missing=tuple(
            body._replace(
                dummies=list_explicit_dummies(
                    body.dummies, find_passed(body.dummies)
                )
            )
            for body in callees.missing
        ),
    )


def list_specific_names(block: Base) -> Iterator[str]:
    """
    List the names of the routines of an interface block: those that its
    PROCEDURE statements list, and those of its interface bodies.
    """
    for item in list_children(block):
        if kind_of(item) == "Procedure_Stmt":
            yield from list_procedure_statement_names(item)
        elif (header := find_header(item)) is not None:
            yield get_routine_name(header)


class Call(NamedTuple):
    """One call that a node of a routine's body makes."""

    callees: Callees

    # Its **Actual arguments**: none for an operation, whose operands go to
    # its routines by position.
    actuals: Sequence[Base]

    # The object that a type-bound call passes (see ``Callee.passed``).
    receiver: Base | None = None
    binding: str | None = None

    # An operation, assignment or finalization may run a binding
    # without identifying its receiver.
    implicit_binding: bool = False

    # For copy protection the exporter needs each operation's own operands.
    operation: Base | None = None


def list_calls(
    node: Base, scopes: Scopes, routines: SourceRoutines
) -> list[Call]:
    """
    List the calls that a node of the body of the routine of ``scopes``
    makes, each with the routines that it may run.

    The node is a CALL statement, a reference that may call a function (see
    ``associations.calls_function``), or a defined operation.
    A name resolves to the routine that the sources define under it, to each
    specific routine of a generic interface, to an intrinsic routine, or to
    **Outside code**.
    A type-bound call keeps every binding its keywords allow.
    A defined operation runs every routine of its interfaces.
    A structure constructor of a derived type and a substring run none.
    ``f(i)%g(j)`` makes two calls where neither ``f`` nor ``g`` is an array.
    """
    kind = kind_of(node)
    if kind in DEFINED_OPERATIONS:
        operator = get_operator(node)
        (spec,) = read_generic_specs(f"operator({operator})")
        found = routines.operators.get(spec) or Callees(
            unresolved=f"runs the operator {operator.lower()}, which no source"
            " defines"
        )
        return [Call(found, [], implicit_binding=True)]
    if kind == "Data_Ref":
        return _list_part_calls(node, scopes, routines)

    actuals = list_actual_arguments(node)
    designator = get_designator(node)
    if kind_of(designator) == "Procedure_Designator":
        receiver = get_call_receiver(designator)
        binding = get_bound_name(designator)
        return [
            _read_bound_call(binding, receiver, actuals, node, scopes, routines)
        ]
    if kind_of(designator) not in {"Name", "Type_Name", "Intrinsic_Name"}:
        found = Callees(
            unresolved="calls what the sources do not show: "
            + collapse_blanks(node)
        )
        return [Call(found, actuals)]

    found = _resolve_name(
        str(designator).lower(),
        scopes.names.look_at(node),
        routines,
        call=node,
    )
    return [Call(found, actuals)]


def _list_part_calls(
    reference: Base, scopes: Scopes, routines: SourceRoutines
) -> list[Call]:
    """
    List the calls that the parts of a reference to a component make: a
    function of its first part, and a type-bound function of a later one,
    where no array has the name (see ``list_calls``).
    """
    path = read_path(reference)
    if path is None:
        found = Callees(
            unresolved="calls what the sources do not show: "
            + collapse_blanks(reference)
        )
        return [Call(found, [])]

    calls: list[Call] = []
    parts = list_reference_parts(reference)
    for place, part in enumerate(parts):
        if kind_of(part) != "Part_Ref" or scopes.is_array(
            path[: place + 1], reference
        ):
            continue
        if place == 0:
            calls += list_calls(part, scopes, routines)
            continue

        before = parts[:place]
        receiver = (
            before[0]
            if len(before) == 1
            else parse_alone(Data_Ref, "%".join(map(str, before)))
        )
        calls.append(
            _read_bound_call(
                path[place],
                receiver,
                list_actual_arguments(part),
                reference,
                scopes,
                routines,
            )
        )
    return calls


def resolve_call(
    call: Base, scopes: Scopes, routines: SourceRoutines
) -> Callees:
    """
    Resolve all calls that a node of a routine's body makes (see
    ``list_calls``).
    """
    return join_callees(
        found.callees for found in list_calls(call, scopes, routines)
    )


def resolve_name_at(
    name: str, at: Base, scopes: Scopes, routines: SourceRoutines
) -> Callees | None:
    """
    Resolve the name of a routine at the node ``at`` of a routine, as an
    **Actual argument** names one: ``f`` of ``call apply(f)``.

    Where a module that no source holds may bring the name too, it is the
    routine, or outside code's: both count.
    Returns None where the name is no routine's, such as a variable's.
    """
    lookup = scopes.names.look_at(at)
    found = lookup.find_meaning(name)
    if isinstance(found, Declared):
        meanings: Sequence[Declared] = [found]
    else:
        origins = lookup.find_origins(name) if found is not None else None
        meanings = () if origins is None else origins.declared

    for meaning in meanings:
        scope = scopes.names.modules.read_declaring(meaning)
        declared = scope.declarations.get(meaning.name)
        if meaning.name in scope.not_variables or (
            declared is not None
            and re.search(r"\bexternal\b", declared.attributes)
        ):
            return _resolve_name(name, lookup, routines)
    return None


def read_redefinitions(
    scopes: Scopes, blocks: Iterable[Base], routines: SourceRoutines
) -> Redefinitions:
    """
    Read what may run, in the routine of ``scopes`` and in its BLOCK
    constructs ``blocks``, a routine that no name shows (see
    ``names.Redefinitions``).

    A FINAL binding that no scope shows counts (see
    ``SourceRoutines.finalizes_unseen``).
    """
    modules = scopes.names.modules
    redefinitions = modules.read_redefinitions(scopes.routine)
    for block in blocks:
        redefinitions = redefinitions.join(modules.read_redefinitions_in(block))
    return redefinitions.join(
        Redefinitions(finalizes=routines.finalizes_unseen)
    )


def resolve_end(scopes: Scopes, routines: SourceRoutines) -> Call:
    """
    Resolve what the ends of the routine of ``scopes`` and of its BLOCK
    constructs may run: the FINAL bindings of the objects that they finalize
    (see ``read_redefinitions``).

    Only an object that may be of a derived type is finalized there: not a
    dummy argument without INTENT(OUT), nor a SAVE variable.
    ``integer :: k`` finalizes nothing; ``type(handle) :: h`` may.
    """
    routine = scopes.routine
    blocks = [
        block
        for block in walk(find_part(routine.node, "Execution_Part"))
        if kind_of(block) == "Block_Construct"
    ]

    implicit = _may_have_implicit_objects((*blocks, *routine.chain))
    finalizing = [
        block
        for block in blocks
        if implicit or any(_list_finalized(block, scopes.names.modules))
    ]
    objects = list(_list_finalized(routine.node, scopes.names.modules))
    known = (
        resolve_redefinitions(read_redefinitions(scopes, finalizing, routines))
        if implicit or finalizing or objects
        else Callees()
    )

    # Repeating the call also requires ruling out unseen FINAL bindings.
    # A BLOCK can give a type name a different meaning.
    # A function result declared in the header may be finalized by the caller.
    uncertain = (
        implicit
        or bool(finalizing)
        or _find_derived_result(routine.node) is not None
        or any(
            not scopes.names.has_trivial_finalization(item) for item in objects
        )
    )
    return Call(known, [], implicit_binding=uncertain)


def _may_have_implicit_objects(chain: Iterable[Base]) -> bool:
    """An IMPLICIT statement may give an undeclared local a derived type."""
    return any(
        kind_of(statement) == "Implicit_Stmt"
        and _IMPLICIT_DERIVED.search(normalize(statement))
        for node in chain
        for statement in walk(_list_specification_statements(node))
    )


def _find_derived_result(node: Base) -> Base | None:
    """Find the **Type spec** of a derived function result in the Header."""
    header = find_part(node, "Function_Stmt")
    if header is None:
        return None
    return next(
        (
            spec
            for spec in list_children(get_header_prefix(header))
            if kind_of(spec) == "Declaration_Type_Spec"
        ),
        None,
    )


def _list_finalized(
    scope: Base,
    modules: Modules,
    *,
    where: Literal["call", "exit", "summary"] = "summary",
) -> Iterator[Declaration]:
    """
    List declarations that may run FINAL bindings.

    Export separates arguments and results at the call from locals at exit.
    Change summaries include both and also account for pointer targets.

    A variable that a statement besides its type declaration gives
    attributes, such as ``intent(out) :: h``, may be one.
    """
    dummies = (
        set(list_dummy_names(scope))
        if find_header(scope) is not None
        else set()
    )
    header = find_part(scope, "Function_Stmt")
    result = get_result_name(header) if header is not None else None
    own = modules.read_scope(scope)
    for name, declared in own.declarations.items():
        if where != "summary" and (
            (name in dummies or name == result) != (where == "call")
            or name in own.pointers
        ):
            continue
        attributes = normalize(declared.attributes)
        if _INTRINSIC_TYPE.match(normalize(declared.dtype)) or (
            "parameter" in attributes
        ):
            continue
        if name in own.attributed:
            yield declared
            continue

        intent = _INTENT.search(attributes)
        if name in dummies:
            if intent is not None and intent[1] == "out":
                yield declared
        elif not declaration_keeps_value(declared, query="finalization"):
            yield declared


def has_implicit_intrinsic_type(name: Base, scopes: Scopes) -> bool:
    """An undeclared name has intrinsic type unless IMPLICIT says otherwise."""
    if kind_of(name) != "Name":
        return False

    key = str(name).lower()
    lookup = scopes.names.look_at(name)
    return (
        scopes.find(key, name) is None
        and lookup.find_meaning(key) is None
        and not _may_have_implicit_objects(lookup.list_scopes())
    )


def finalizes_locals(
    scope: Base, names: Names, finalizable: Callable[[Declaration], bool]
) -> bool:
    """
    Can leaving this scope finalize an unsaved local?

    ``finalizable`` tells whether finalizing a declared local of the scope
    can run a FINAL binding.
    """
    return _may_have_implicit_objects((scope, *names.chain)) or any(
        map(
            finalizable,
            _list_finalized(scope, names.modules, where="exit"),
        )
    )


def finalizes_at_call(
    node: Base,
    modules: Modules,
    *,
    hosts: Sequence[Base] = (),
    finalizable: Callable[[Declaration], bool],
) -> bool:
    """
    Check INTENT(OUT) before the body and temporary results after it.

    ``finalizable`` tells whether finalizing a declared dummy argument or
    result can run a FINAL binding.
    """
    result_type = _find_derived_result(node)
    if result_type is not None:
        result = get_result_name(read_header(node))
        if result not in modules.read_scope(node).pointers and finalizable(
            Declaration(str(result_type), "", None, initialized=False)
        ):
            return True

    # An IMPLICIT statement can also type a dummy with a separate INTENT.
    if _may_have_implicit_objects((node, *hosts)):
        header = find_header(node)
        if header is not None:
            own = modules.read_scope(node)
            if set(list_dummy_names(node)) - own.declarations.keys():
                return True
            if (
                kind_of(header) == "Function_Stmt"
                and get_result_name(header) not in own.declarations
            ):
                return True

    return any(map(finalizable, _list_finalized(node, modules, where="call")))


def list_lifetime_and_io_sites(
    scopes: Scopes, routines: SourceRoutines
) -> Iterator[Base]:
    """Yield potential finalization and defined I/O sites for Lent storage."""
    routine = scopes.routine
    part = find_part(routine.node, "Execution_Part")
    blocks = (node for node in walk(part) if kind_of(node) == "Block_Construct")
    visible = read_redefinitions(scopes, blocks, routines)
    if visible.finalizes:
        yield read_header(routine.node)
    for node in walk(part):
        if (visible.finalizes and getattr(node, "item", None) is not None) or (
            routines.defines_io and kind_of(node) in TRANSFERRING
        ):
            yield node


def list_hidden_calls(
    statement: Base,
    parts: Iterable[Base],
    scopes: Scopes,
    routines: SourceRoutines,
    *,
    operations_only: bool = False,
) -> list[Call]:
    """
    List the calls of a statement that no name shows: of the routines of the
    generic interfaces of assignment and of intrinsic operators, of FINAL
    bindings and of **Outside code** (see ``read_redefinitions``).

    The operations of ``parts`` count: all of the statement but a statement
    that it holds.
    Under ``interface assignment(=)``, ``a = b + c`` calls its routines.
    """
    redefinitions = read_redefinitions(
        scopes, scopes.routine.list_blocks_at(statement), routines
    )

    if operations_only:
        # Export handles lifetime changes at the object being finalized.
        redefinitions = Redefinitions(specs=redefinitions.specs)
    if not redefinitions.may_run():
        return []

    # Only an operation that the standard gives no meaning for the types of
    # its operands may be a defined one: one with an operand of a derived
    # type, or with operands such as two LOGICAL ones for ``+``
    # (Fortran 2018, 15.4.3.4.2); so for assignment (15.4.3.4.3).
    defined = [
        node
        for part in parts
        for node in walk_nodes(part)
        if kind_of(node) in _INTRINSIC_OPERATIONS
        and _read_operation_type(node, statement, scopes) is None
    ]
    operations = [
        (node, read_generic_specs(f"operator({get_operator(node)})"))
        for node in defined
    ]
    if kind_of(statement) == "Assignment_Stmt":
        target = get_assignment_target(statement)
        value = get_assignment_value(statement)
        if not _is_intrinsic_assignment(target, value, statement, scopes):
            operations.append((statement, frozenset({"assignment(=)"})))

    def resolve_operations(specs: Iterable[str]) -> Callees:
        return join_callees(
            routines.operators[spec]
            for spec in sorted(specs)
            if spec in routines.operators
        )

    if operations_only:
        return [
            Call(
                resolve_operations(applicable),
                [],
                implicit_binding=True,
                operation=node,
            )
            for node, specs in operations
            if (applicable := specs & redefinitions.specs)
        ]

    operands = [
        value for node, _ in operations for value in list_operands(node)
    ]
    possible = {
        spec for _, specs in operations for spec in specs
    } & redefinitions.specs
    found = join_callees(
        [
            resolve_operations(possible),
            resolve_redefinitions(redefinitions)._replace(outside=()),
        ]
    )
    call = Call(found, [], implicit_binding=bool(possible))
    if not redefinitions.outside or not _may_redefine_or_finalize(
        statement, parts, operands, scopes
    ):
        return [call]

    # **Outside code** that the operations may run may keep their operands,
    # through pointers.
    outside = Callees(outside=(OutsideCode(defines_operation=True),))
    return [call, Call(outside, operands)]


def _may_redefine_or_finalize(
    statement: Base,
    parts: Iterable[Base],
    operands: Sequence[Base],
    scopes: Scopes,
) -> bool:
    """
    Tell whether a statement may run a routine of **Outside code** that no
    name shows, where ``operands`` are those of its operations that may be
    defined ones (see ``list_hidden_calls``).

    One may run where an operation or the assignment may be a defined one,
    where a DEALLOCATE statement or the result of a function reference may
    be finalized: not one of an intrinsic type, as of ``any(a > 0)``.
    ``mode = 0`` and ``if (mode <= 0) k = 1`` of INTEGER variables run none.
    """
    return (
        bool(operands)
        or kind_of(statement) == "Deallocate_Stmt"
        or any(
            calls_function(node, node, scopes)
            and _read_operand_type(node, statement, scopes) is None
            for part in parts
            for node in walk_nodes(part)
        )
    )


def _is_intrinsic_assignment(
    target: Base, value: Base, at: Base, scopes: Scopes
) -> bool:
    """
    Tell whether the standard gives the assignment of ``value`` to
    ``target`` at ``at`` its meaning by their types and ranks.

    It does for numeric to numeric, LOGICAL to LOGICAL and CHARACTER of the
    default kind to the same, of a scalar or of a value of the target's
    rank.
    """
    assigned = _read_operand_type(target, at, scopes)
    given = _read_operand_type(value, at, scopes)
    if (
        assigned is None
        or given is None
        or given.rank not in {0, assigned.rank}
    ):
        return False

    categories = {assigned.category, given.category}
    return (
        categories <= {_Category.NUMERIC, _Category.COMPLEX}
        or categories == {_Category.LOGICAL}
        or categories == {_Category.CHARACTER}
    )


class _OperandType(NamedTuple):
    """
    The intrinsic type and rank of an operand: ``_OperandType(NUMERIC, 1)``
    for ``k(:)`` of an INTEGER array ``k``.
    """

    category: _Category
    rank: int


def _read_operation_type(
    operation: Base, at: Base, scopes: Scopes
) -> _OperandType | None:
    """
    Read the type of the result of an operation at ``at`` that the standard
    gives its meaning by the types and ranks of its operands.

    Returns None where it does not, or where those are not known: the
    operation may then be a defined one.
    Operands of two ranks have no intrinsic meaning unless one is a scalar.
    """
    operands = [
        _read_operand_type(operand, at, scopes)
        for operand in list_operands(operation)
    ]
    if None in operands:
        return None

    ranks = {operand.rank for operand in operands if operand} - {0}
    if len(ranks) > 1:
        return None

    category = _read_result_category(
        get_operator(operation).lower(),
        {operand.category for operand in operands if operand},
    )
    return (
        None
        if category is None
        else _OperandType(category, max(ranks, default=0))
    )


def _read_result_category(
    operator: str, categories: set[_Category]
) -> _Category | None:
    """
    Read the category of the result of the intrinsic ``operator`` on
    operands of ``categories``: LOGICAL for ``<`` of numeric operands.

    Returns None where the operator is no intrinsic one of them.
    """
    numeric = {_Category.NUMERIC, _Category.COMPLEX}
    if operator in _ARITHMETIC and categories <= numeric:
        return (
            _Category.COMPLEX
            if _Category.COMPLEX in categories
            else _Category.NUMERIC
        )
    if operator == "//" and categories == {_Category.CHARACTER}:
        return _Category.CHARACTER
    if operator in _EQUALITY and (
        categories <= numeric or categories == {_Category.CHARACTER}
    ):
        return _Category.LOGICAL
    if operator in _ORDERING and categories in (
        {_Category.NUMERIC},
        {_Category.CHARACTER},
    ):
        return _Category.LOGICAL
    if operator in _LOGICAL_OPERATORS and categories == {_Category.LOGICAL}:
        return _Category.LOGICAL
    return None


def _read_operand_type(
    operand: Base, at: Base, scopes: Scopes
) -> _OperandType | None:
    """
    Read the intrinsic type and rank of an operand at ``at``: a literal, an
    intrinsic operation, or a variable, its element, its section by
    triplets, or its component.

    Returns None for a derived type, a CHARACTER of another kind than the
    default, and where the sources do not show the type or the rank.
    """
    operand = unwrap_parentheses(operand)
    kind = kind_of(operand)
    if kind in _INTRINSIC_OPERATIONS:
        return _read_operation_type(operand, at, scopes)
    if kind == "Intrinsic_Function_Reference":
        return _read_intrinsic_result(operand, at, scopes)
    if kind in _LITERAL_CATEGORIES:
        if kind == "Char_Literal_Constant" and get_literal_kind(operand):
            return None
        return _OperandType(_LITERAL_CATEGORIES[kind], 0)

    path = read_path(operand)
    if path is None or kind not in {"Name", "Part_Ref", "Data_Ref"}:
        return None

    found = _find_declaration(path[0], at, scopes)
    if found is None:
        return None

    declared = found.declaration
    rank = _read_rank(declared)
    if kind == "Part_Ref":
        rank = _read_selected_rank(operand, rank, at, scopes)
    elif kind == "Data_Ref":
        *parents, last = list_path_parts(operand)
        if any(kind_of(part) != "Name" for part in parents):
            return None
        for place in range(2, len(path) + 1):
            component = scopes.find_selected_declaration(path[:place], at)
            if component is None or rank is None:
                return None
            declared = component
            component_rank = _read_rank(component)
            if place == len(path) and kind_of(last) == "Part_Ref":
                component_rank = _read_selected_rank(
                    last, component_rank, at, scopes
                )
            if component_rank is None:
                return None
            rank += component_rank
    category = _categorize(declared.dtype)
    if category is None or rank is None:
        return None
    return _OperandType(category, rank)


def _read_intrinsic_result(
    reference: Base, at: Base, scopes: Scopes
) -> _OperandType | None:
    """
    Read the type and rank of the result of a reference at ``at`` to an
    intrinsic function whose result has a fixed type: LOGICAL for
    ``any(a > 0)``.

    Returns None for another function, and where a scope of the sources, or
    a module that no source holds, may give the name another meaning.
    """
    name = str(get_designator(reference)).lower()
    category = _SCALAR_RESULTS.get(name)
    if category is None and len(list_actual_arguments(reference)) == 1:
        category = _REDUCED_RESULTS.get(name)
    if category is None or not _means_intrinsic(name, at, scopes):
        return None
    return _OperandType(category, 0)


def _means_intrinsic(name: str, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether ``name`` at ``at`` can only mean the intrinsic routine of
    the name: where no scope names it but by an INTRINSIC statement, and no
    module that no source holds may bring it.
    """
    lookup = scopes.names.look_at(at)
    found = lookup.find_meaning(name)
    if found is None:
        return True
    if isinstance(found, Declared):
        node = scopes.names.modules.resolver.find_declaring_node(found)
        return found.name == name and _declares_intrinsic(found, node)

    origins = lookup.find_origins(name)
    return origins is not None and origins.is_empty()


def _read_selected_rank(
    reference: Base, rank: int | None, at: Base, scopes: Scopes
) -> int | None:
    """
    Read the rank of what subscripts select of an array of ``rank``: 0 for
    ``a(i, j)``, 1 for ``a(1:n, j)`` and for ``a(v, j)`` with an array
    ``v``.

    Returns None where the rank is not known, as for a function reference.
    """
    subscripts = get_argument_list(reference)
    if not rank or subscripts is None:
        return None

    parts = list_children(subscripts)
    if len(parts) != rank:
        return None

    selected = 0
    for part in parts:
        if kind_of(part) == "Subscript_Triplet":
            selected += 1
            continue

        found = _read_operand_type(part, at, scopes)
        if found is None or found.rank > 1:
            return None
        selected += found.rank
    return selected


def _categorize(type_spec: str) -> _Category | None:
    """
    Read the category of a **Type spec**: NUMERIC for ``real(8)``, None for
    ``type(grid)`` and for ``character(kind=ucs4)``.
    """
    normalized = normalize(type_spec)
    for pattern, category in _CATEGORIES:
        if pattern.match(normalized):
            return category
    return None


class _FoundDeclaration(NamedTuple):
    """A variable and its declaration in the scope that defines it."""

    origin: Declared
    declaration: Declaration


def _find_declaration(
    name: str, at: Base, scopes: Scopes
) -> _FoundDeclaration | None:
    """Read the visible declaration of a variable, retaining its scope."""
    origin = scopes.find_declaration(name, at)
    if origin is None:
        return None

    scope = scopes.names.modules.read_declaring(origin)
    declared = scope.variables.get(origin.name)
    return None if declared is None else _FoundDeclaration(origin, declared)


def takes_arguments(
    routine: str,
    matched: Mapping[str, Base],
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
) -> bool:
    """
    Tell whether a routine of the sources takes the **Actual arguments**
    ``matched`` of a call at ``at``, by its **Dummy arguments**.

    It does where each has the type, kind and rank of its dummy argument,
    and each dummy argument that none is for is OPTIONAL.
    The routines of one generic interface must differ so that no call may
    take two: a call that a routine of the sources takes runs it, and no
    routine that a module that no source holds adds to the interface.
    Tells False where the sources do not show a type, kind or rank, and
    where such a module may bring the called name in a scope inside the one
    that declares it.
    """
    types = routines.dummy_types.get(routine)
    called = next(iter(list_names_in(at)), None)
    if types is None or called is None or not matched.keys() <= types.keys():
        return False

    origins = scopes.names.look_at(at).find_origins(called)
    if origins is not None and origins.hidden:
        return False

    for dummy, wanted in types.items():
        actual = matched.get(dummy)
        if actual is None:
            if not wanted.optional:
                return False
            continue

        if (
            wanted.argument is None
            or _read_argument_type(actual, at, scopes) != wanted.argument
        ):
            return False
    return True


def _read_rank(declared: Declaration) -> int | None:
    """Treat bounds containing ``..`` as unknown for calls and operations."""
    if declared.bounds is not None and ".." in declared.bounds:
        return None
    return declared.rank


def _read_dummy_type(dummy: str, names: Names) -> DummyType:
    """Read what a **Dummy argument** of a routine takes (see ``DummyType``)."""
    declared = names.own.get(dummy)
    if declared is None:
        return DummyType(None, optional=False)

    optional = _OPTIONAL.search(declared.attributes) is not None
    if _POINTER_OR_ALLOCATABLE.search(declared.attributes):
        return DummyType(None, optional)

    type_and_kind = _read_type_and_kind(
        declared.dtype, names.find_module_variable
    )
    rank = _read_rank(declared)
    if type_and_kind is None or rank is None:
        return DummyType(None, optional)
    return DummyType(ArgumentType(type_and_kind, rank), optional)


def _read_argument_type(
    actual: Base, at: Base, scopes: Scopes
) -> ArgumentType | None:
    """
    Read the type, kind and rank of an **Actual argument** at ``at`` that
    names a whole variable (see ``ArgumentType``).

    Returns None for any other actual argument, and where the sources do
    not show the variable's declaration or its kind.
    """
    value = get_actual_value(actual)
    if kind_of(value) != "Name":
        return None

    name = str(value).lower()
    found = _find_declaration(name, at, scopes)
    if found is None:
        return None

    lookup = scopes.names.look_at(at)
    declaring = lookup.enter_declaring(found.origin)
    type_and_kind = _read_type_and_kind(
        found.declaration.dtype, declaring.find_visible_module_variable
    )
    rank = _read_rank(found.declaration)
    if type_and_kind is None or rank is None:
        return None
    return ArgumentType(type_and_kind, rank)


def _read_type_and_kind(
    type_spec: str, resolve: Callable[[str], Entity | None]
) -> str | None:
    """
    Read the intrinsic type and kind of a **Type spec**, a named kind by the
    module constant that ``resolve`` finds for it: ``real(kinds::rp)`` for
    ``real(rp)``, ``integer(8)`` for ``integer(kind=8)``.

    Returns None for another type, and for a kind that ``resolve`` does not
    find.
    """
    found = _TYPE_AND_KIND.fullmatch(normalize(type_spec))
    if found is None:
        return None

    base, kind = found[1], found[2]
    if kind is None or kind.isdigit():
        return base if kind is None else f"{base}({kind})"

    entity = resolve(kind)
    if entity is None or entity.module is None:
        return None
    return f"{base}({entity.module}::{entity.name})"


def resolve_redefinitions(redefinitions: Redefinitions) -> Callees:
    """
    Resolve what any statement may run by finalization and by **Outside
    code** that no name shows (see ``read_redefinitions``).
    """
    return Callees(
        outside=(OutsideCode(),) if redefinitions.outside else (),
        unresolved="may run a FINAL binding"
        if redefinitions.finalizes
        else None,
    )


def _accepts_keywords(
    actuals: Sequence[Base],
    dummies: Sequence[str],
    target: Callee | None = None,
) -> bool:
    """Reject only a written keyword with no matching dummy argument."""
    pairs = pair_call_arguments(dummies, actuals, target)
    return all(
        pair.dummy is not None or get_keyword(actual) is None
        for actual, pair in zip(actuals, pairs, strict=True)
    )


def _read_bound_call(
    name: str,
    receiver: Base | None,
    actuals: Sequence[Base],
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
) -> Call:
    """Keep bindings whose visible interfaces allow the written keywords."""
    found = _resolve_binding(name, receiver, at, scopes, routines)
    if any(get_keyword(arg) for arg in actuals):
        found = found._replace(
            routines=tuple(
                target
                for target in found.routines
                if target.unknown_interface
                or _accepts_keywords(
                    actuals, routines.dummy_names[target.routine], target
                )
            ),
            missing=tuple(
                body
                for body in found.missing
                if _accepts_keywords(actuals, body.dummies)
            ),
            outside=tuple(
                code
                for code in found.outside
                if (dummies := code.list_written_dummies()) is None
                or _accepts_keywords(actuals, dummies)
            ),
        )
        if any(target.unknown_interface for target in found.routines):
            found = found._replace(
                unresolved=found.unresolved
                or f"calls {name} through an unknown interface"
            )

    return Call(found, actuals, receiver, name)


def _resolve_binding(
    name: str,
    receiver: Base | None,
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
) -> Callees:
    """
    Resolve a type-bound call of an object ``receiver`` at ``at`` to every
    binding of its name in the sources.

    A binding of a type that no source defines is **Outside code**: where
    no type of the sources has the name, and where a module that no source
    holds may define such types, unless the object's declaration gives it a
    type of the sources that extends none of those.
    """
    found = routines.bindings.get(name)
    if name in routines.pointer_components:
        found = join_callees(
            [
                found or Callees(),
                Callees(
                    unresolved=f"calls the procedure pointer component {name}"
                ),
            ]
        )

    if (
        receiver is not None
        and _read_type_name(receiver, at, scopes) in routines.closed_types
    ):
        # A type of the sources without the binding has a component of the
        # name.
        return found or Callees()
    if found is None and routines.includes:
        return Callees(
            unresolved=f"calls the binding {name}, which no source shows"
        )
    if found is None or routines.outside_types:
        return join_callees(
            [found or Callees(), Callees(outside=(OutsideCode(),))]
        )
    return found


def _read_type_name(reference: Base, at: Base, scopes: Scopes) -> str | None:
    """
    Read the lower-case name of the derived type that the declaration of what
    a reference at ``at`` designates gives it: ``grid`` for ``class(grid)``.

    Returns None where no declaration tells, and for ``class(*)``.
    """
    path = read_path(reference)
    if path is None:
        return None
    if len(path) > 1:
        declared = scopes.find_selected_declaration(path, at)
        type_spec = None if declared is None else declared.dtype
    else:
        found = scopes.find(path[0], at)
        type_spec = found.type_spec if isinstance(found, Named) else None
    typed = (
        None if type_spec is None else _DERIVED.fullmatch(normalize(type_spec))
    )
    return None if typed is None else typed[1]


def _resolve_name(
    name: str,
    lookup: VisibleNames,
    routines: SourceRoutines,
    *,
    call: Base | None = None,
    specific: bool = False,
) -> Callees:
    """
    Resolve a called name, looked up in ``lookup``, to the routines that it
    may run.

    A ``specific`` name is one that a generic interface lists, which a
    generic name may share.
    """
    found = lookup.find_meaning(name)
    if found is None:
        return _resolve_undeclared(name, routines, call)
    if isinstance(found, Declared):
        return _resolve_declared(found, lookup, routines, call, specific)

    origins = lookup.find_origins(name)
    if origins is None:
        return Callees(
            unresolved=f"calls {name}, whose meaning the sources do not show"
        )
    return join_callees(
        [
            *(
                _resolve_declared(each, lookup, routines, call, specific)
                for each in origins.declared
            ),
            *(
                _resolve_intrinsic(original, call, of_module=True)
                for original in origins.intrinsic
            ),
            Callees(outside=(OutsideCode(),)) if origins.outside else Callees(),
            # Where no scope names it, those modules may bring no such name:
            # it is an intrinsic or an external routine.
            # Where none of them may bring it, it is one of those alone.
            Callees()
            if origins.declared
            else _resolve_undeclared(name, routines, call)._replace(
                unresolved=None
            )
            if origins.outside or origins.intrinsic
            else _resolve_undeclared(name, routines, call),
        ]
    )


def _resolve_undeclared(
    name: str, routines: SourceRoutines, call: Base | None
) -> Callees:
    """
    Resolve a called name that no scope names: an intrinsic routine, an
    external routine of the sources, or both.

    A compiler that does not know an intrinsic of the name calls the
    external routine.
    A CALL statement calls no intrinsic function: ``call scale(x)`` calls an
    external subroutine ``scale``.
    """
    found: list[Callees] = []
    if name in INTRINSIC_ROUTINES or (
        not _is_subroutine_call(call) and _is_intrinsic_function(name)
    ):
        found.append(_resolve_intrinsic(name, call))

    external = _resolve_external(name, routines)
    if external is not None:
        found.append(external)
    elif _is_listed_outside(name, routines):
        found.append(Callees(outside=(OutsideCode(described=True),)))
    if not found:
        return Callees(unresolved=f"calls {name}, which no source defines")
    return join_callees(found)


def _is_listed_outside(name: str, routines: SourceRoutines) -> bool:
    """
    Tell whether the description names a routine **Outside code** (see
    ``SourceRoutines.outside_code``).
    """
    return any(fnmatchcase(name, pattern) for pattern in routines.outside_code)


def _resolve_external(name: str, routines: SourceRoutines) -> Callees | None:
    """
    Resolve the name of an external routine of the sources; None where no
    source defines one.
    """
    external = f"$external::{name}"
    if external in routines.dummy_names:
        return Callees((Callee(external, unknown_interface=True),))
    return None


def _is_subroutine_call(call: Base | None) -> bool:
    """Tell whether a call is a CALL statement."""
    return call is not None and kind_of(call) == "Call_Stmt"


def _is_intrinsic_function(name: str) -> bool:
    """Tell whether the standard defines an intrinsic function ``name``."""
    return name in INTRINSIC_FUNCTIONS or name in _LATER_INTRINSIC_FUNCTIONS


def _resolve_intrinsic(
    name: str, call: Base | None, *, of_module: bool = False
) -> Callees:
    """
    Resolve the name of an intrinsic routine: one of ``INTRINSIC_ROUTINES``,
    or a function of the standard, which changes nothing.

    A function of an intrinsic module, ``of_module``, changes nothing too.
    Any other gives a reason.
    """
    if name in INTRINSIC_ROUTINES:
        return Callees(
            (Callee(INTRINSIC + name),),
            external_state=INTRINSIC_ROUTINES[name].external_state,
        )
    if not _is_subroutine_call(call) and (
        of_module or _is_intrinsic_function(name)
    ):
        # A pure function may still read changing state.
        # Keep image inquiries, REDUCE (which calls its operation) and
        # functions of intrinsic modules without a model in place.
        stateful = {"failed_images", "image_status", "stopped_images", "reduce"}
        return Callees(external_state=of_module or name in stateful)
    return Callees(
        unresolved=f"calls the intrinsic {name}, which the summary does not know"
    )


def _resolve_declared(
    found: Declared,
    lookup: VisibleNames,
    routines: SourceRoutines,
    call: Base | None,
    specific: bool,
) -> Callees:
    """Resolve a called name that a scope names (see ``_resolve_name``)."""
    modules = lookup.modules
    name = found.name
    node = modules.resolver.find_declaring_node(found)
    scope = modules.read_declaring(found)
    if _declares_intrinsic(found, node):
        return _resolve_intrinsic(name, call)
    if not specific and modules.resolver.is_generic(found):
        return _resolve_generic(found, lookup.enter(node), routines, ())
    if name in scope.types or (
        call is not None and _is_substring(found, modules, call)
    ):
        return Callees()
    if name in scope.pointers:
        return Callees(unresolved=f"calls the procedure pointer {name}")
    if kind_of(node) in _ROUTINES and name in list_dummy_names(node):
        return Callees(
            unresolved=f"calls the dummy routine {name}",
            dummies=(DummyRoutine(lookup.read_scope_name(found), name),),
        )

    qualified = _read_qualified_name(found, lookup)
    if qualified is not None and qualified in routines.dummy_names:
        return Callees((Callee(qualified),))

    declaration = _find_routine_declaration(node, name)
    if declaration is not None:
        return _resolve_declared_routine(
            name, declaration, lookup.enter(node), routines
        )

    body = _find_interface_body(node, name)
    if body is None and not _declares_external(
        found, node, scope.variables.get(name)
    ):
        return Callees(unresolved=f"calls {name}, which no source defines")

    resolved = _resolve_external(name, routines) or _resolve_interface(
        name, body, routines
    )
    return _with_interface(name, body, resolved, routines)


def _with_interface(
    name: str, body: Base | None, resolved: Callees, routines: SourceRoutines
) -> Callees:
    """Preserve the visible keywords and any interface redirection."""
    if resolved.routines:
        names = list_dummy_names(body) if body is not None else None
        resolved = resolved._replace(
            routines=tuple(
                target._replace(
                    interface_dummies=(
                        names
                        if names != routines.dummy_names[target.routine]
                        else None
                    ),
                    unknown_interface=names is None,
                )
                for target in resolved.routines
            )
        )
    if (
        resolved.reason is None
        and body is not None
        and _may_redirect_call(body)
    ):
        return resolved._replace(
            unresolved=f"calls {name}, whose interface may select another routine"
            " with OpenMP"
        )
    return resolved


def _may_redirect_call(body: Base) -> bool:
    """An imported interface can redirect a call unseen by either routine."""
    for node in walk(body):
        if kind_of(node) != "Comment":
            continue

        directive = read_directive(node)
        if directive is None or re.match(r"(?i)declare\s*variant\b", directive):
            return True
    return False


def _find_routine_declaration(node: Base, name: str) -> Base | None:
    """
    Find the PROCEDURE declaration of the external routine ``name``.

    For example, ``procedure(work_i) :: work`` declares an external routine.
    Adding POINTER would declare a procedure pointer.
    """
    return next(
        (
            statement
            for statement in _list_specification_statements(node)
            if kind_of(statement) == "Procedure_Declaration_Stmt"
            and name in list_declared_names(statement)
            and not declares_routine_pointers(statement)
        ),
        None,
    )


def _resolve_declared_routine(
    name: str, declaration: Base, lookup: VisibleNames, routines: SourceRoutines
) -> Callees:
    """
    Resolve the external routine that ``declaration`` declares in ``lookup``.

    Where the description names it **Outside code**, the interface that the
    statement names tells its **Dummy arguments** (see
    ``_resolve_interface``).
    No binding label of that interface is the routine's.
    """
    body = find_declared_interface(declaration, lookup)
    binding = get_declared_binding(declaration)
    if binding is not None:
        label = read_binding_label(binding, name)
        if label is not None and label in routines.labels:
            resolved = Callees(
                tuple(Callee(each) for each in routines.labels[label])
            )
            return _with_interface(name, body, resolved, routines)
        if label is not None and len(routines.bound_to_c) == sum(
            map(len, routines.labels.values())
        ):
            return Callees(
                outside=(
                    OutsideCode(
                        body, described=_is_listed_outside(name, routines)
                    ),
                )
            )
    elif resolved := _resolve_external(name, routines):
        return _with_interface(name, body, resolved, routines)

    if body is not None and not _is_listed_outside(name, routines):
        return _note_missing_body(
            body, f"calls {name}, which no source defines"
        )
    return _resolve_interface(name, body, routines)


def find_declared_interface(
    declaration: Base, lookup: VisibleNames
) -> Base | None:
    """
    Find the interface that a PROCEDURE declaration names, as ``lookup`` sees
    it: an interface body, also an abstract one, or a routine of the sources.

    None for ``procedure() :: work`` and where the sources do not show it.
    """
    interface = get_routine_interface(declaration)
    found = None if interface is None else lookup.find_meaning(interface)
    if not isinstance(found, Declared):
        return None
    return _find_interface_named(
        lookup.modules.resolver.find_declaring_node(found), found.name
    )


def _find_interface_named(node: Base, name: str) -> Base | None:
    """
    Find the interface ``name`` that a scope declares: an interface body, also
    an abstract one, or a routine that the scope writes.
    """
    written = (
        (routine, read_header(routine)) for routine in list_written_in(node)
    )
    return next(
        (
            body
            for body, header in (*list_interface_bodies(node), *written)
            if get_routine_name(header) == name
        ),
        None,
    )


def _note_missing_body(body: Base, reason: str) -> Callees:
    """Keep the interface for calls that can rule out this routine."""
    return Callees(missing=(MissingBody(reason, list_dummy_names(body)),))


def _resolve_interface(
    name: str, body: Base | None, routines: SourceRoutines
) -> Callees:
    """
    Resolve the name of an external routine that no source defines, by the
    interface body ``body`` that a scope gives it.

    An interface with BIND(C) is that of a routine of the sources with its
    binding label, or of **Outside code**.
    """
    header = None if body is None else find_header(body)
    if _is_listed_outside(name, routines):
        return Callees(
            outside=(OutsideCode(body if header else None, described=True),)
        )
    if header is None or body is None:
        return Callees(unresolved=f"calls {name}, which no source defines")
    if get_header_binding(header) is None:
        return _note_missing_body(
            body,
            f"calls {name}, which has an interface but no body in the sources",
        )

    label = read_label(header)
    if label is None:
        return _note_missing_body(
            body,
            f"calls {name}, whose binding label the sources do not show",
        )
    if label in routines.labels:
        return Callees(tuple(Callee(each) for each in routines.labels[label]))
    return Callees(outside=(OutsideCode(body),))


def _resolve_generic(
    found: Declared,
    lookup: VisibleNames,
    routines: SourceRoutines,
    seen: tuple[Declared, ...],
) -> Callees:
    """
    Resolve a generic name to each of its specific routines: those that the
    interfaces of the scope that names it list, and those of the generic
    interfaces of the same name that its USE statements bring.

    ``lookup`` looks names up in that scope.
    """
    resolver = lookup.modules.resolver
    node = lookup.list_scopes()[0]
    found_here = [
        _resolve_name(name, lookup, routines, specific=True)
        for block in _list_specification_statements(node)
        if kind_of(block) == "Interface_Block"
        and get_generic_name(block) == found.name
        for name in list_specific_names(block)
    ]

    origins = resolver.find_brought_origins(
        resolver.find_scope_names(node).imports, found.name
    )
    if origins is None:
        return Callees(
            unresolved=f"calls the generic interface {found.name}, whose meaning"
            " the sources do not show"
        )
    for brought in origins.declared:
        if brought in seen:
            continue
        inner = lookup.enter_declaring(brought)
        found_here.append(
            _resolve_generic(brought, inner, routines, (*seen, found))
            if resolver.is_generic(brought)
            else _resolve_declared(brought, inner, routines, None, True)
        )
    if origins.outside:
        found_here.append(Callees(outside=(OutsideCode(),)))

    # A generic interface of a host's, or an intrinsic routine of the name,
    # stays a candidate (Fortran 2018, 15.5.5.2).
    outer = resolver.find_origins(lookup.list_scopes()[1:], found.name)
    for around in () if outer is None else outer.declared:
        if around not in seen and resolver.is_generic(around):
            inner = lookup.enter_declaring(around)
            found_here.append(
                _resolve_generic(around, inner, routines, (*seen, found))
            )
    if found.name in INTRINSIC_ROUTINES:
        found_here.append(_resolve_intrinsic(found.name, None))
    return join_callees(found_here)


def _list_specification_statements(node: Base) -> Sequence[Base]:
    """List the statements of a scope's specification part."""
    return list_children(find_part(node, "Specification_Part"))


def _declares_intrinsic(found: Declared, node: Base) -> bool:
    """Tell whether an INTRINSIC statement of a scope names a name."""
    return any(
        kind_of(statement) == "Intrinsic_Stmt"
        and found.name in list_declared_names(statement)
        for statement in _list_specification_statements(node)
    )


def _read_qualified_name(found: Declared, lookup: VisibleNames) -> str | None:
    """
    Read the qualified name of the routine that a called name would be.

    The routine is one that the scope that names the name writes, or that
    scope itself, where the name is its own: ``config::step::inner`` for
    ``inner`` that ``config::step`` writes.
    Returns None for a name that a BLOCK construct names.
    """
    if is_block_local(found):
        return None

    scope = lookup.read_scope_name(found)
    if (
        found.node is not None
        and found.module is None
        and kind_of(found.node) in _ROUTINES
        and read_routine_name(found.node) == found.name
    ):
        return scope
    return f"{scope}::{found.name}"


def _declares_external(
    found: Declared, node: Base, declared: Declaration | None
) -> bool:
    """
    Tell whether the scope ``node`` that names a called name declares it an
    external routine.

    Without an interface body, it does by an EXTERNAL statement or
    attribute, or by a type declaration ``declared`` of what is no array.
    """
    if declared is not None and declared.bounds is None:
        return True

    return any(
        kind_of(statement) == "External_Stmt"
        and found.name in list_declared_names(statement)
        for statement in _list_specification_statements(node)
    )


def _find_interface_body(node: Base, name: str) -> Base | None:
    """
    Find the interface body that a scope gives an external routine ``name``:
    one of an interface block that is not abstract, which is no separate
    module procedure's.
    """
    return next(
        (
            body
            for body, header in list_interface_bodies(node, abstract=False)
            if get_routine_name(header) == name
            and not is_separate_module_procedure(header)
        ),
        None,
    )


def _is_substring(found: Declared, modules: Modules, call: Base) -> bool:
    """
    Tell whether a reference is a substring: ``text(1:4)`` of a CHARACTER
    variable ``text``.

    ``text(1)`` is none: it calls an external function ``text``.
    The type declaration tells, also of a variable in EQUIVALENCE.
    """
    type_spec = modules.read_declaring(found).type_specs.get(found.name)
    if (
        kind_of(call) != "Part_Ref"
        or type_spec is None
        or not normalize(type_spec).startswith("character")
    ):
        return False

    subscripts = list_subscripts(call)
    return (
        len(subscripts) == 1 and kind_of(subscripts[0]) == "Subscript_Triplet"
    )


def list_changed_dummies(node: Base, modules: Modules) -> frozenset[str]:
    """
    List the **Dummy arguments** of a routine or an interface body through
    which a call may change its **Actual arguments**: all but those that are
    VALUE, or INTENT(IN) and no pointer.

    A dummy argument whose attributes a statement besides its type declaration
    gives, such as ``intent(in) :: x``, is among them.
    """
    dummies = list_dummy_names(node)
    own = read_declarations(node)
    attributed = modules.resolver.find_scope_names(node).attributed
    kept: set[str] = set()
    for dummy in dummies:
        declared = own.get(dummy)
        if declared is None or dummy in attributed:
            continue

        attributes = normalize(declared.attributes)
        intent = _INTENT.search(attributes)
        if _VALUE.search(attributes) or (
            intent is not None
            and intent[1] == "in"
            and not _POINTER.search(attributes)
        ):
            kept.add(dummy)
    return frozenset(dummies) - kept


def list_value_dummies(node: Base) -> frozenset[str]:
    """
    List the **Dummy arguments** of a routine or an interface body that
    their type declarations give VALUE: a call passes them a copy.
    """
    own = read_declarations(node)
    return frozenset(
        dummy
        for dummy in list_dummy_names(node)
        if dummy in own and _VALUE.search(normalize(own[dummy].attributes))
    )


def is_block_local(found: Declared) -> bool:
    """Tell whether a BLOCK construct declares a name that it names."""
    return found.module is None and kind_of(found.node) == "Block_Construct"
