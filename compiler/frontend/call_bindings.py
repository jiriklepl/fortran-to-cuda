"""
Source-backed call bindings without evaluating actual arguments or rebasing
sections.

Resolved objects borrow the original syntax during analysis. Public records are
plain values suitable for summary caches; they never contain parser objects or
claim physical transfer coordinates without a runtime descriptor proof.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard

from fparser.two.utils import Base

from compiler.frontend.arguments import (
    AssignmentReceiver,
    MisplacedArgument,
    map_actual_arguments,
    match_actuals_to_dummies,
)
from compiler.frontend.component_bindings import (
    _read_classname,
    _read_typename,
    find_declaring_schema,
    find_source_scope,
    list_type_hierarchy,
)
from compiler.frontend.kinds import PLAIN_TYPES, is_double_literal
from compiler.frontend.source_scopes import (
    Binding,
    ComponentSchema,
    Routine,
    Scope,
    make_schema_lookup,
)
from compiler.frontend.syntax import (
    ARRAY_ATTRIBUTES,
    find_part,
    get_array_specs,
    get_header_binding,
    get_intrinsic_type_spec,
    get_keyword,
    get_reference_name,
    kind_of,
    list_children,
    list_prefix_specs,
    list_shape_axes,
    require_header,
    require_part,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.kinds import DEFAULT_KIND, DOUBLE_KIND

if TYPE_CHECKING:
    from compiler.frontend.source_effects import SourceEffects


class _Signature(NamedTuple):
    """The type, kind and rank of a value, such as ``("real", 8, 0)``."""

    dtype: str

    # None where the kind is not known.
    kind: int | None

    rank: int


class _SupportedSignature(NamedTuple):
    """A signature of the supported target ABI, whose kind is always known."""

    dtype: str
    kind: int
    rank: int


# The kinds of the numbers that an expression of an actual argument may be of.
_NUMBER_KINDS = frozenset({DEFAULT_KIND, DOUBLE_KIND})

# The kinds of the elements of an array constructor.
_ELEMENT_KINDS = _NUMBER_KINDS | {1}

# The attributes of a dummy argument with which a call needs an explicit
# interface.
_DESCRIPTOR_ATTRIBUTES = frozenset(
    {
        "optional",
        "allocatable",
        "pointer",
        "value",
        "contiguous",
        "asynchronous",
    }
)


def _arrange(
    callee: Routine, original: Sequence[Any]
) -> tuple[Base | None, ...]:
    """
    Arrange the actual arguments of a CALL in the order of the callee's dummy
    arguments.

    For ``subroutine scale(arr, val, n)`` and ``call scale(a, n=m, val=half)``
    they are ``a``, ``half`` and ``m``. An absent optional one is ``None``.

    ``original`` holds the actual arguments as the CALL writes them. Raises
    ``CompilationError`` where one is not in its place or a required one is
    missing.
    """
    try:
        values = match_actuals_to_dummies(callee.arguments, original)
    except MisplacedArgument as error:
        raise CompilationError(error.describe(callee.qualified)) from error

    for dummy in callee.arguments:
        binding = callee.scope.bindings.get(dummy)
        if binding is None:
            raise CompilationError(
                "source-call formal declaration is unavailable: " + dummy
            )

        if dummy not in values and "optional" not in binding.attributes:
            raise CompilationError(
                "required source-call argument is missing: " + dummy
            )
    return tuple(values.get(dummy) for dummy in callee.arguments)


_SUPPORTED: frozenset[_SupportedSignature] = frozenset(
    _SupportedSignature(dtype, kind, 0)
    for dtype in ("integer", "real")
    for kind in _NUMBER_KINDS
)


def _is_supported(signature: _Signature) -> TypeGuard[_SupportedSignature]:
    """Tell whether a signature is one of the supported target ABI's."""
    return signature in _SUPPORTED


def find_scalar_numeric_result(
    operator: str, left: _Signature, right: _Signature
) -> _Signature | None:
    """
    Find the signature that ``left operator right`` has in the supported target
    ABI.

    For a REAL of kind 4 to the power of an INTEGER of kind 8 it is
    ``("real", 4, 0)``, and for the sum of INTEGERs of kinds 4 and 8 it is
    ``("integer", 8, 0)``. Returns None, which declines the operation, for any
    other operator or operand.

    Fortran 2023 10.1.5.1 and 10.1.9.3 determine type and kind independently
    of evaluation. In particular REAL ** INTEGER keeps the REAL kind, while
    two INTEGER kinds use the greater exponent range, including for **.
    This service never folds, rewrites or authorizes evaluating an expression.
    """
    if (
        operator not in {"+", "-", "*", "/", "**"}
        or not _is_supported(left)
        or not _is_supported(right)
    ):
        return None

    reals = [value.kind for value in (left, right) if value.dtype == "real"]
    return (
        _Signature("real", max(reals), 0)
        if reals
        else _Signature("integer", max(left.kind, right.kind), 0)
    )


def _match_signature(
    declaration: Binding, signature: _Signature | None
) -> None:
    """
    Check that an actual argument has the type, kind and rank that the
    declaration of its dummy argument has.

    Raises ``CompilationError`` where they differ, and where the signature or
    one of the two kinds is not known.
    """
    if (
        signature is None
        or None in (declaration.kind, signature.kind)
        or declaration.make_signature() != signature
    ):
        raise CompilationError(
            "source-call type, kind or rank mismatch: " + declaration.name
        )


def _find_external_interface_reason(routine: Routine) -> str | None:
    """
    Find why an external routine's implicit interface is not known well enough
    to call.

    Returns None where it is known well enough.

    Available implementation source is not itself an explicit caller
    interface. Descriptor dummy arguments, keyword calls and changed calling
    conventions must wait for a proof of that original interface.
    """
    statement = require_part(routine.scope.node, "Subroutine_Stmt")
    reason: str | None = None
    if get_header_binding(
        statement
    ) is not None or "elemental" in list_prefix_specs(statement):
        reason = (
            "external calling convention requires a proven explicit interface"
        )

    for name in routine.arguments:
        binding = routine.scope.bindings.get(name)
        if (
            binding is None
            or binding.dtype not in PLAIN_TYPES
            or binding.kind is None
        ):
            reason = (
                reason
                or "external formal type requires a proven explicit interface"
            )
        elif binding.attributes & _DESCRIPTOR_ATTRIBUTES or any(
            kind_of(axis) != "Explicit_Shape_Spec"
            and not (
                kind_of(axis) == "Assumed_Size_Spec"
                and index == binding.rank - 1
            )
            for index, axis in enumerate(binding.shape_nodes)
        ):
            reason = (
                reason
                or "external descriptor or shape requires a proven explicit interface"
            )
    return reason


def _read_literal_signature(scope: Scope, node: Base) -> _Signature:
    """
    Read the type, kind and rank of a literal constant.

    For ``1.0d0`` they are ``("real", 8, 0)``. The kind is None where the
    literal names a kind, as in ``1.0_wp``, that cannot be evaluated.
    """
    dtype = {
        "Int_Literal_Constant": "integer",
        "Real_Literal_Constant": "real",
        "Logical_Literal_Constant": "logical",
    }[kind_of(node)]
    width = (
        DOUBLE_KIND
        if dtype == "real" and is_double_literal(node.items[0])
        else DEFAULT_KIND
    )
    if node.items[1] is not None:
        try:
            width = scope.evaluate_constant(node.items[1])
        except CompilationError:
            width = None
    return _Signature(dtype, width, 0)


def _resolve_candidates(
    analysis: SourceEffects,
    scope: Scope,
    call_node: Base,
    associate: Callable[[Routine, tuple[Base | None, ...]], None],
) -> Routine:
    """
    Resolve a CALL to the one routine it can mean whose dummy arguments its
    actual arguments associate with.

    ``associate`` checks one candidate with the actual arguments in the order
    of its dummy arguments, and raises ``CompilationError`` where they do not
    associate. Raises ``CompilationError`` where no candidate or more than one
    is left, and where the source of a candidate is not there.
    """
    target, arguments = call_node.items
    if kind_of(target) != "Name":
        raise CompilationError("indirect calls are scope boundaries")

    original = tuple(list_children(arguments))
    matches: list[Routine]
    errors: list[CompilationError]
    matches, errors = [], []
    candidates = analysis._list_candidates(scope, target)
    unavailable = [
        routine for routine in candidates if routine not in analysis.routines
    ]
    if unavailable:
        raise CompilationError(
            "source call interface closure unavailable: "
            + ", ".join(unavailable)
        )

    for routine in candidates:
        callee = analysis.routines[routine]
        try:
            if callee.source_kind == "external":
                reason = _find_external_interface_reason(callee)
                if reason is not None:
                    raise CompilationError(reason + ": " + routine)

                if any(get_keyword(item) is not None for item in original):
                    raise CompilationError(
                        "external keyword arguments require a proven explicit interface: "
                        + routine
                    )

            associate(callee, _arrange(callee, original))
            matches.append(callee)
        except OriginalCallBudgetExceeded:
            raise
        except CompilationError as error:
            errors.append(error)

    if len(matches) != 1:
        if (
            not matches
            and errors
            and len({str(error) for error in errors}) == 1
        ):
            raise errors[0]
        raise CompilationError(
            "source call is unresolved or ambiguous: " + str(target)
        )
    return matches[0]


# This association layer retains original source semantics only.
# In particular, its storage reference is not a rectangle, a capture, or a
# no-alias proof.


class OriginalCallBudgetExceeded(CompilationError):
    """Original association inspection exceeded a bounded source scan."""


@dataclass(frozen=True)
class OriginalActualType:
    """
    The type, kind and rank of an actual argument or of a declared variable.
    """

    dtype: str

    # None where the kind is not known.
    kind: int | None

    rank: int

    # The variable that the value is or is a part of.
    # None for an expression that is no variable.
    binding: Binding | None = field(default=None, compare=False, repr=False)

    # The derived type of the value.
    # None for a number or a truth value.
    schema: ComponentSchema | None = field(
        default=None, compare=False, repr=False
    )


class _OriginalTypes:
    """
    Bounded declaration/type inspection; no layout, payload or index evaluation.
    """

    # Storage association requires scalar indices, but operand typing can
    # count a vector subscript without claiming the section is contiguous.
    accepts_vectors = False

    def __init__(self, analysis: SourceEffects, caller_scope: Scope):
        self.analysis, self.caller_scope = analysis, caller_scope
        self.visits = self.type_lookups = 0

        # The derived type that a name means in a scope, through USE and host
        # association.
        self.resolve = make_schema_lookup(
            analysis.resolver, analysis.modules, visit=self.count_lookup
        ).resolve

    def count_lookup(self, depth: int) -> None:
        """
        Count one lookup of a type's name, which the budget of the analysis has
        to allow.
        """
        self.type_lookups += 1
        if (
            self.type_lookups > self.analysis.routine_limit
            or depth >= self.analysis.depth_limit
        ):
            raise CompilationError(
                "source object type resolution budget exhausted"
            )

    def find_schema(
        self, scope: Scope | None, dtype: str, *, polymorphic: bool = False
    ) -> ComponentSchema | None:
        """
        Find the derived type that a declared type names, such as ``type(t)``.

        With ``polymorphic``, also the declared type of a polymorphic one,
        ``class(t)``. Returns None for a number or a truth value, and raises
        ``CompilationError`` for any other type and for a derived type that is
        unknown or unsupported.
        """
        name = _read_typename(dtype) or (
            _read_classname(dtype) if polymorphic else None
        )
        if name is None:
            if dtype not in PLAIN_TYPES:
                raise CompilationError(
                    "original call requires a known nonpolymorphic declared type"
                )
            return None

        schema = self.resolve(scope, name)
        if schema is None or schema.reason:
            raise CompilationError(
                "original call declaring type is unavailable or unsupported"
            )
        return schema

    def read_declared_type(
        self, binding: Binding, *, components: bool = False
    ) -> OriginalActualType:
        """
        Read what a declared binding is; with ``components``, as the object
        whose components a reference names.

        A component that an object of ``CLASS(t)`` holds is declared in ``t``
        or in a parent of it, whatever type the object has as it runs.
        """
        # A binding that no scope declares, such as an ASSOCIATE alias of a
        # component, is no declared binding.
        scope = binding.declaring_scope
        if scope is None or scope.bindings.get(binding.name) is not binding:
            raise CompilationError(
                "original call requires an exact declared binding"
            )
        return OriginalActualType(
            binding.dtype,
            binding.kind,
            binding.rank,
            binding,
            self.find_schema(scope, binding.dtype, polymorphic=components),
        )

    def count_selected_axes(
        self, scope: Scope, part: Base, rank: int, depth: int
    ) -> int:
        """
        Count the axes that one part of a reference keeps of an array of
        ``rank`` axes.

        For an array ``a`` of rank 2, ``a`` keeps 2, the section ``a(i, :)``
        keeps 1 and the element ``a(i, j)`` keeps none.

        Raises ``CompilationError`` where the number of subscripts is not
        ``rank``, or where a subscript, or a bound or the stride of a section,
        is no INTEGER scalar.
        Operand typing also accepts INTEGER vector subscripts.
        """
        if kind_of(part) != "Part_Ref":
            return rank

        indices = tuple(list_children(part.items[1]))
        if len(indices) != rank:
            raise CompilationError(
                "original call array subscripts do not match declared rank"
            )

        logical_rank = 0
        for index in indices:
            values = (
                index.items
                if kind_of(index) == "Subscript_Triplet"
                else (index,)
            )
            logical_rank += kind_of(index) == "Subscript_Triplet"
            for value in values:
                if value is not None:
                    typed = self.read_actual_type(scope, value, depth + 1)
                    if (
                        self.accepts_vectors
                        and value is index
                        and typed.dtype == "integer"
                        and typed.rank == 1
                    ):
                        logical_rank += 1
                    elif typed.dtype != "integer" or typed.rank:
                        raise CompilationError(
                            "original call requires scalar INTEGER section indices"
                        )
        return logical_rank

    def find_storage(
        self, scope: Scope, node: Base, depth: int
    ) -> OriginalActualType | None:
        """
        Find the type, kind and rank of the storage that a reference names.

        The reference is a variable, an element or a section of an array, or a
        component, such as ``a``, ``a(i, :)`` or ``object%field``. Returns None
        where it does not start with a variable that is known.
        """
        parts = tuple(node.items) if kind_of(node) == "Data_Ref" else (node,)
        base = (
            parts[0].items[0] if kind_of(parts[0]) == "Part_Ref" else parts[0]
        )
        if kind_of(base) != "Name":
            return None

        binding = self.analysis._find_binding(scope, base)
        if binding is None:
            return None

        typed = self.read_declared_type(binding, components=len(parts) > 1)
        rank = self.count_selected_axes(scope, parts[0], typed.rank, depth)
        dtype, width, schema = typed.dtype, typed.kind, typed.schema
        for part in parts[1:]:
            self.count_visit(depth)
            if schema is None:
                raise CompilationError(
                    "original call component requires a declared source type"
                )

            name = str(
                part.items[0] if kind_of(part) == "Part_Ref" else part
            ).lower()
            found = find_declaring_schema(schema, name, self.resolve)
            if found is None or (
                found.component is None and kind_of(part) != "Name"
            ):
                raise CompilationError(
                    "original call component declaration unavailable: " + name
                )

            schema, component = found
            if component is None:
                dtype, width = found.read_dtype(), None
                continue
            if schema.hides(component, scope):
                raise CompilationError(
                    "original call component is inaccessible: " + name
                )

            spec, field_rank = component.dtype, len(component.axes)
            if rank and field_rank:
                raise CompilationError(
                    "original call requires at most one array part in a component reference"
                )

            if kind_of(spec) == "Intrinsic_Type_Spec":
                dtype, width = get_intrinsic_type_spec(
                    spec,
                    schema.scope.kinds,
                    SourceLocation(FileLine(str(scope.path)), ()),
                )
            else:
                dtype, width = str(spec).lower(), None
            owner = schema.scope
            schema = self.find_schema(owner, dtype)
            rank += self.count_selected_axes(scope, part, field_rank, depth)
        return OriginalActualType(dtype, width, rank, binding, schema)

    def count_visit(self, depth: int) -> None:
        """
        Count one inspection of an expression, which the budget of the analysis
        has to allow.
        """
        self.visits += 1
        if (
            depth > self.analysis.depth_limit
            or self.visits > self.analysis.operation_limit
        ):
            raise OriginalCallBudgetExceeded(
                "original call type inspection budget exhausted"
            )

    def read_actual_type(
        self, scope: Scope, node: Base, depth: int = 0
    ) -> OriginalActualType:
        """
        Read the type, kind and rank of an actual argument without evaluating
        it.

        For ``2 * x`` with a REAL ``x`` of kind 8 they are ``real``, 8 and 0.

        Raises ``CompilationError`` for an expression whose type this
        inspection cannot tell, such as a reference to a function.
        """
        self.count_visit(depth)
        if kind_of(node) in {"Name", "Part_Ref", "Data_Ref"}:
            storage = self.find_storage(scope, node, depth)
            if storage is not None:
                return storage

        items = list_children(node)
        if (
            kind_of(node) == "Array_Constructor"
            and kind_of(node.items[1]) == "Ac_Value_List"
        ):
            # Type association only: retain the original vector expression and
            # its evaluation point.
            # Implied DOs, explicit type specifications, nested arrays and mixed
            # kinds require separate expression proof.
            values = tuple(list_children(node.items[1]))
            if values:
                typed = tuple(
                    self.read_actual_type(scope, value, depth + 1)
                    for value in values
                )
                first = typed[0]
                if (
                    first.dtype in PLAIN_TYPES
                    and first.kind in _ELEMENT_KINDS
                    and not first.rank
                    and all(
                        (value.dtype, value.kind, value.rank)
                        == (first.dtype, first.kind, 0)
                        for value in typed
                    )
                ):
                    return OriginalActualType(first.dtype, first.kind, 1)

        if kind_of(node) == "Parenthesis":
            typed = self.read_actual_type(scope, items[1], depth + 1)
            return OriginalActualType(
                typed.dtype, typed.kind, typed.rank, schema=typed.schema
            )

        if len(items) == 2 and str(items[0]) in {"+", "-"}:
            typed = self.read_actual_type(scope, items[1], depth + 1)
            if (
                typed.dtype in {"integer", "real"}
                and typed.kind in _NUMBER_KINDS
                and not typed.rank
            ):
                return OriginalActualType(typed.dtype, typed.kind, 0)

        if len(items) == 3 and str(items[1]) in {"+", "-", "*", "/", "**"}:
            left, right = (
                self.read_actual_type(scope, child, depth + 1)
                for child in (items[0], items[2])
            )
            signature = find_scalar_numeric_result(
                str(items[1]),
                _Signature(left.dtype, left.kind, left.rank),
                _Signature(right.dtype, right.kind, right.rank),
            )
            if signature is not None:
                return OriginalActualType(*signature)

        if kind_of(node) in {
            "Int_Literal_Constant",
            "Real_Literal_Constant",
            "Logical_Literal_Constant",
        }:
            signature = _read_literal_signature(scope, node)
            if signature.kind is not None:
                return OriginalActualType(*signature)
        raise CompilationError(
            "original call actual type requires separate source expression authority: "
            + str(node)
        )

    def associate(
        self,
        callee: Routine,
        actuals: Sequence[Base | None],
    ) -> None:
        """
        Check that each actual argument associates with its dummy argument:
        type, kind, rank and, where written, storage.
        """
        for dummy, actual in zip(callee.arguments, actuals, strict=True):
            declaration = callee.scope.bindings[dummy]
            expected = self.read_declared_type(declaration)
            if actual is None:
                continue

            typed = self.read_actual_type(self.caller_scope, actual)
            if expected.schema is not None:
                if (
                    expected.schema is not typed.schema
                    or expected.rank != typed.rank
                ):
                    raise CompilationError(
                        "source-call canonical declaring type or rank mismatch: "
                        + dummy
                    )
            else:
                _match_signature(
                    declaration,
                    _Signature(typed.dtype, typed.kind, typed.rank),
                )

            if typed.binding is None and (
                declaration.intent in {"out", "inout"}
                or declaration.attributes & {"pointer", "allocatable"}
            ):
                raise CompilationError(
                    "source-call writable or descriptor actual requires original storage: "
                    + dummy
                )


def _read_operand_rank(binding: Binding) -> int:
    """Include bounds outside the type declaration, even in an expression."""
    scope = binding.declaring_scope
    if scope is not None and not binding.rank:
        shape = _find_separate_shape(scope, binding.name)
        if shape is not None:
            return len(list_shape_axes(shape))
    return binding.rank


class _OperandTypes(_OriginalTypes):
    """Use all declared dimensions before typing an operation like +values."""

    accepts_vectors = True

    def read_declared_type(
        self, binding: Binding, *, components: bool = False
    ) -> OriginalActualType:
        typed = super().read_declared_type(binding, components=components)
        return replace(typed, rank=_read_operand_rank(binding))


def find_operand_type(
    analysis: SourceEffects, scope: Scope, operand: Base | Binding
) -> OriginalActualType | None:
    """
    Find the type and rank of an operand of a defined operation.

    A known function result comes as its binding. A structure constructor
    makes a scalar of the named type. Return None for an unknown expression.
    """
    types = _OperandTypes(analysis, scope)
    try:
        if not isinstance(operand, Binding) and kind_of(operand) in {
            "Part_Ref",
            "Structure_Constructor",
        }:
            name = get_reference_name(operand)
            if analysis._find_binding(scope, name) is None:
                schema = types.resolve(scope, name)
                if schema is not None:
                    return OriginalActualType(
                        f"type({name})", None, 0, schema=schema
                    )
        return (
            types.read_declared_type(operand, components=True)
            if isinstance(operand, Binding)
            else types.read_actual_type(scope, operand)
        )
    except CompilationError:
        return None


def matches_assignment(
    analysis: SourceEffects,
    callee: Routine | None,
    operands: Sequence[OriginalActualType | None],
    receiver: AssignmentReceiver | None,
) -> bool | None:
    """Match both operands, leaving uncertain overloads undecided."""
    if callee is None or len(callee.arguments) != 2:
        return None

    for actual, name in zip(operands, callee.arguments, strict=True):
        dummy = callee.scope.bindings.get(name)
        if dummy is None or actual is None:
            return None
        if dummy.dtype == "class(*)":
            if actual.rank != _read_operand_rank(dummy):
                return False
            continue

        expected = find_operand_type(analysis, callee.scope, dummy)
        if expected is None:
            return None
        if actual.rank != expected.rank:
            return False
        if actual.schema is not None and expected.schema is not None:
            # A child can introduce an assignment generic for a Routine
            # inherited from its parent.
            # The parent's objects still lack that generic.
            owners = {
                id(parent.node)
                for parent in list_type_hierarchy(
                    actual.schema, analysis.derived_types.resolve
                )
            }
            if (
                receiver is not None
                and receiver.dummy == name
                and receiver.owner not in owners
            ):
                return False
            if actual.schema.node is expected.schema.node:
                continue
            if not dummy.dtype.startswith("class"):
                return False
            if id(expected.schema.node) not in owners:
                return None
        elif actual.dtype != expected.dtype:
            return False
        elif actual.kind is None or expected.kind is None:
            return None
        elif actual.kind != expected.kind:
            return False
    return True


def _find_separate_shape(scope: Scope, name: str) -> Base | None:
    """Find bounds supplied outside the type declaration."""
    spec = find_part(scope.node, "Specification_Part")
    for statement in list_children(spec):
        if kind_of(statement) in ARRAY_ATTRIBUTES:
            shape = get_array_specs(statement).get(name)
            if shape is not None:
                return shape
    return None


def has_separate_shape(scope: Scope, name: str) -> bool:
    """Tell whether a separate statement supplies array bounds."""
    return _find_separate_shape(scope, name) is not None


def matches_generic_arguments(
    analysis: SourceEffects,
    scope: Scope,
    callee: Routine,
    actuals: Sequence[Base],
) -> bool:
    """Exclude a generic specific only on a known type, kind or rank mismatch.

    A component's rank can decide the call even when another argument's
    type is unknown. An ELEMENTAL routine may also take arrays.
    """
    given = map_actual_arguments(callee.arguments, actuals)
    if given is None:
        # Keywords in an external interface can differ from the definition.
        return callee.source_kind == "external"

    types = _OriginalTypes(analysis, scope)
    elemental = "elemental" in list_prefix_specs(
        require_header(callee.scope.node)
    )
    for name, actual in given.items():
        dummy = callee.scope.bindings.get(name)
        if dummy is None or dummy.dtype not in PLAIN_TYPES:
            continue
        try:
            typed = types.read_actual_type(scope, actual)
        except CompilationError:
            continue
        if typed.dtype not in PLAIN_TYPES:
            continue
        if (
            dummy.dtype != typed.dtype
            or (
                not elemental
                and dummy.rank != typed.rank
                and not has_separate_shape(callee.scope, name)
                and typed.binding is not None
                and typed.binding.declaring_scope is not None
                and not has_separate_shape(
                    typed.binding.declaring_scope, typed.binding.name
                )
            )
            or (
                None not in (dummy.kind, typed.kind)
                and dummy.kind != typed.kind
            )
        ):
            return False
    return True


def resolve_original_call(
    analysis: SourceEffects, scope: Scope, call_node: Base
) -> Routine:
    """
    Resolve a CALL statement of a routine to the routine it calls, a ``Routine``
    of the analysis.

    ``scope`` is the scope the statement stands in. The answer is kept per
    statement. Raises ``CompilationError`` where no one routine fits the actual
    arguments.
    """
    if kind_of(call_node) != "Call_Stmt":
        raise CompilationError(
            "original association requires the corresponding CALL syntax"
        )

    if find_source_scope(analysis, call_node) is not scope:
        raise CompilationError(
            "original call requires its exact original statement and lexical scope"
        )

    callee = analysis.resolved_calls.get(id(call_node))
    if callee is None:
        callee = analysis.resolved_calls[id(call_node)] = _resolve_candidates(
            analysis,
            scope,
            call_node,
            _OriginalTypes(analysis, scope).associate,
        )
    return callee
