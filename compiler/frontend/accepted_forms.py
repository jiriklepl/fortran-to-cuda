"""
The Fortran that a resident preparation accepts.

``find_refusals`` checks a parsed source against one list, before the first
rewrite. A form that is not on the list is refused, also one that nobody
thought of. ``docs/adr/0001-supported-fortran.md`` gives the reasons.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_statement_of,
    get_item_span,
    kind_of,
    list_children,
)

# The kinds of nodes that accepted sources hold.
# A kind that only lists nodes of another, such as ``Entity_Decl_List``, goes
# by the kind it lists.
ACCEPTED = frozenset(
    [
        "Ac_Implied_Do",
        "Ac_Implied_Do_Control",
        "Ac_Spec",
        "Ac_Value",
        "Access_Id",
        "Access_Spec",
        "Access_Stmt",
        "Action_Term_Do_Construct",
        "Actual_Arg_Spec",
        "Add_Operand",
        "Alloc_Opt",
        "Allocatable_Stmt",
        "Allocate_Object",
        "Allocate_Shape_Spec",
        "Allocate_Stmt",
        "Allocation",
        "And_Operand",
        "Array_Constructor",
        "Array_Section",
        "Assignment_Stmt",
        "Associate_Construct",
        "Associate_Stmt",
        "Association",
        "Assumed_Shape_Spec",
        "Assumed_Size_Spec",
        "Asynchronous_Stmt",
        "Attr_Spec",
        "Backspace_Stmt",
        "Binary_Constant",
        "Bind_Entity",
        "Bind_Stmt",
        "Binding_Attr",
        "Binding_Name",
        "Binding_PASS_Arg_Name",
        "Binding_Private_Stmt",
        "Block_Construct",
        "Block_Data",
        "Block_Label_Do_Construct",
        "Block_Nonlabel_Do_Construct",
        "Block_Stmt",
        "Bounds_Remapping",
        "Bounds_Spec",
        "Call_Stmt",
        "Case_Construct",
        "Case_Selector",
        "Case_Stmt",
        "Case_Value_Range",
        "Char_Length",
        "Char_Literal_Constant",
        "Char_Selector",
        "Close_Spec",
        "Close_Stmt",
        "Complex_Literal_Constant",
        "Component_Array_Spec",
        "Component_Attr_Spec",
        "Component_Decl",
        "Component_Initialization",
        "Component_Part",
        "Component_Spec",
        "Connect_Spec",
        "Contains_Stmt",
        "Contiguous_Stmt",
        "Continue_Stmt",
        "Control_Edit_Desc",
        "Cycle_Stmt",
        "Data_Component_Def_Stmt",
        "Data_Edit_Desc",
        "Data_Edit_Desc_C1002",
        "Data_I_Do_Object",
        "Data_Implied_Do",
        "Data_Pointer_Object",
        "Data_Ref",
        "Data_Stmt",
        "Data_Stmt_Object",
        "Data_Stmt_Set",
        "Data_Stmt_Value",
        "Dealloc_Opt",
        "Deallocate_Stmt",
        "Declaration_Type_Spec",
        "Deferred_Shape_Spec",
        "Defined_Op",
        "Defined_Operator",
        "Derived_Type_Def",
        "Derived_Type_Spec",
        "Derived_Type_Stmt",
        "Digit_String",
        "Dimension_Attr_Spec",
        "Dimension_Component_Attr_Spec",
        "Dimension_Stmt",
        "Dummy_Arg",
        "Dummy_Arg_Name",
        "Else_If_Stmt",
        "Else_Stmt",
        "Elsewhere_Stmt",
        "End_Associate_Stmt",
        "End_Block_Stmt",
        "End_Do_Stmt",
        "End_Enum_Stmt",
        "End_Forall_Stmt",
        "End_Function_Stmt",
        "End_If_Stmt",
        "End_Interface_Stmt",
        "End_Module_Stmt",
        "End_Program_Stmt",
        "End_Select_Stmt",
        "End_Select_Type_Stmt",
        "End_Subroutine_Stmt",
        "End_Type_Stmt",
        "End_Where_Stmt",
        "Endfile_Stmt",
        "Entity_Decl",
        "Enum_Def",
        "Enum_Def_Stmt",
        "Enumerator",
        "Enumerator_Def_Stmt",
        "Equiv_Operand",
        "Equivalence_Object",
        "Equivalence_Set",
        "Equivalence_Stmt",
        "Errmsg_Variable",
        "Error_Stop_Stmt",
        "Execution_Part",
        "Exit_Stmt",
        "Explicit_Shape_Spec",
        "Extended_Intrinsic_Op",
        "External_Name",
        "External_Stmt",
        "Flush_Spec",
        "Flush_Stmt",
        "Forall_Assignment_Stmt",
        "Forall_Construct",
        "Forall_Construct_Stmt",
        "Forall_Header",
        "Forall_Stmt",
        "Forall_Triplet_Spec",
        "Format",
        "Format_Item",
        "Format_Item_C1002",
        "Format_Specification",
        "Format_Stmt",
        "Function_Body",
        "Function_Reference",
        "Function_Stmt",
        "Function_Subprogram",
        "Generic_Binding",
        "Generic_Name",
        "Generic_Spec",
        "Hex_Constant",
        "Hollerith_Item",
        "If_Construct",
        "If_Stmt",
        "If_Then_Stmt",
        "Imag_Part",
        "Implicit_Part",
        "Implicit_Spec",
        "Implicit_Stmt",
        "Import_Name",
        "Import_Stmt",
        "Include_Filename",
        "Include_Stmt",
        "Initialization",
        "Inner_Shared_Do_Construct",
        "Input_Item",
        "Inquire_Spec",
        "Inquire_Stmt",
        "Int_Literal_Constant",
        "Intent_Attr_Spec",
        "Intent_Spec",
        "Intent_Stmt",
        "Interface_Block",
        "Interface_Stmt",
        "Internal_Subprogram_Part",
        "Intrinsic_Function_Reference",
        "Intrinsic_Name",
        "Intrinsic_Procedure_Name",
        "Intrinsic_Stmt",
        "Intrinsic_Type_Spec",
        "Io_Control_Spec",
        "Io_Implied_Do",
        "Io_Implied_Do_Control",
        "Io_Implied_Do_Object",
        "Io_Unit",
        "Kind_Selector",
        "Label",
        "Label_Do_Stmt",
        "Language_Binding_Spec",
        "Length_Selector",
        "Letter_Spec",
        "Level_1_Expr",
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Level_3_Expr",
        "Level_4_Expr",
        "Level_5_Expr",
        "Logical_Literal_Constant",
        "Loop_Control",
        "Main_Program",
        "Masked_Elsewhere_Stmt",
        "Module",
        "Module_Nature",
        "Module_Stmt",
        "Module_Subprogram_Part",
        "Mult_Operand",
        "Name",
        "Named_Constant_Def",
        "Namelist_Group_Object",
        "Namelist_Stmt",
        "Nonblock_Do_Construct",
        "Nonlabel_Do_Stmt",
        "Null_Init",
        "Nullify_Stmt",
        "Object_Name",
        "Object_Name_Deferred_Shape_Spec_List_Item",
        "Octal_Constant",
        "Only",
        "Open_Stmt",
        "Optional_Stmt",
        "Or_Operand",
        "Outer_Shared_Do_Construct",
        "Output_Item",
        "Parameter_Stmt",
        "Parent_String",
        "Parenthesis",
        "Part_Ref",
        "Pointer_Assignment_Stmt",
        "Pointer_Decl",
        "Pointer_Object",
        "Pointer_Stmt",
        "Position_Edit_Desc",
        "Position_Spec",
        "Prefix",
        "Prefix_Spec",
        "Print_Stmt",
        "Private_Components_Stmt",
        "Proc_Attr_Spec",
        "Proc_Binding_Stmt",
        "Proc_Component_Attr_Spec",
        "Proc_Component_Def_Stmt",
        "Proc_Component_Ref",
        "Proc_Decl",
        "Proc_Language_Binding_Spec",
        "Procedure_Declaration_Stmt",
        "Procedure_Designator",
        "Procedure_Name",
        "Procedure_Stmt",
        "Program",
        "Program_Stmt",
        "Protected_Stmt",
        "Read_Stmt",
        "Real_Literal_Constant",
        "Real_Part",
        "Rename",
        "Return_Stmt",
        "Rewind_Stmt",
        "Round_Edit_Desc",
        "Save_Stmt",
        "Saved_Entity",
        "Section_Subscript",
        "Select_Case_Stmt",
        "Select_Type_Construct",
        "Select_Type_Stmt",
        "Sequence_Stmt",
        "Sign_Edit_Desc",
        "Signed_Int_Literal_Constant",
        "Signed_Real_Literal_Constant",
        "Specific_Binding",
        "Specification_Part",
        "Stmt_Function_Stmt",
        "Stop_Code",
        "Stop_Stmt",
        "Structure_Component",
        "Structure_Constructor",
        "Subroutine_Body",
        "Subroutine_Stmt",
        "Subroutine_Subprogram",
        "Subscript_Triplet",
        "Substring",
        "Substring_Range",
        "Suffix",
        "Target_Entity_Decl",
        "Target_Stmt",
        "Type_Attr_Spec",
        "Type_Bound_Procedure_Part",
        "Type_Declaration_Stmt",
        "Type_Guard_Stmt",
        "Type_Name",
        "Type_Param_Value",
        "Use_Stmt",
        "Value_Stmt",
        "Where_Assignment_Stmt",
        "Where_Construct",
        "Where_Construct_Stmt",
        "Where_Stmt",
        "Write_Stmt",
    ]
)

# Comments hold directives, which have checks of their own.
# A BLOCK DATA unit only gives a COMMON block values.
_UNREAD = frozenset({"Comment", "Directive", "Block_Data"})

_ROUTINES = frozenset(
    {"Subroutine_Subprogram", "Function_Subprogram", "Main_Program"}
)

# What the report calls each refused kind that has a name of its own.
_BRANCH = "a branch to a label"
_COARRAY = "a coarray"
_SEPARATE = "a separate module procedure"
_VOLATILE = "VOLATILE"
_NAMES = {
    "Alt_Return_Spec": _BRANCH,
    "Arithmetic_If_Stmt": _BRANCH,
    "Assumed_Rank_Spec": "assumed rank",
    "Coarray_Bracket_Spec": _COARRAY,
    "Codimension_Attr_Spec": _COARRAY,
    "Common_Stmt": "COMMON",
    "Computed_Goto_Stmt": _BRANCH,
    "Critical_Construct": _COARRAY,
    "Entry_Stmt": "an ENTRY statement",
    "Final_Binding": "a FINAL binding",
    "Goto_Stmt": _BRANCH,
    "Main_Program0": "a main program without a PROGRAM statement",
    "Select_Rank_Construct": "assumed rank",
    "Separate_Module_Subprogram": _SEPARATE,
    "Submodule": "a submodule",
    "Volatile_Stmt": _VOLATILE,
}

# These concern the whole source, also inside a **Routine**.
_SOURCE_KINDS = frozenset({"Final_Binding", "Main_Program0", "Submodule"})


class Refusal(NamedTuple):
    """A form that is not accepted, and its first line in the text."""

    # As a message names it: ``a branch to a label``.
    form: str

    line: int


class Refusals(NamedTuple):
    """What a source holds that is not accepted."""

    # Forms that stop a preparation, by line.
    source: tuple[Refusal, ...]

    # The first form of each refused **Routine**, by the identity of its node.
    # A routine inside a refused one is refused too.
    routines: Mapping[int, Refusal]


# The refusals of each tree read so far, by its identity.
_READ: dict[int, tuple[weakref.ref[Base], Refusals]] = {}


def find_refusals(tree: Base) -> Refusals:
    """
    Find the forms of a parsed source that are not accepted.

    A form outside every **Routine** stops the preparation, as nothing tells
    which routines it affects: ``common /shared/ c`` in a module changes what
    each routine that uses ``c`` may do.
    """
    known = _READ.get(id(tree))
    if known is not None and known[0]() is tree:
        return known[1]

    found = _read_refusals(tree)
    identity = id(tree)
    _READ[identity] = (
        weakref.ref(tree, lambda _: _READ.pop(identity, None)),
        found,
    )
    return found


def _read_refusals(tree: Base) -> Refusals:
    """Read all of a tree once (see ``find_refusals``)."""
    source: list[Refusal] = []
    routines: dict[int, Refusal] = {}

    # Each routine after the one it stands in, or None.
    hosts: list[tuple[Base, Base | None]] = []

    pending: list[tuple[object, Base | None]] = [(tree, None)]
    while pending:
        node, routine = pending.pop()
        if isinstance(node, (tuple, list)):
            pending.extend((item, routine) for item in node)
            continue
        if not isinstance(node, Base):
            continue

        kind = kind_of(node)
        if kind in _UNREAD:
            continue

        if kind == "Interface_Block":
            # An interface body describes a **Routine** that is checked where
            # the sources define it.
            # A submodule defines that of a separate module procedure.
            source.extend(
                Refusal(_SEPARATE, _read_first_line(prefix))
                for prefix in walk(node)
                if _is_module_prefix(prefix)
            )
            continue

        if kind in _ROUTINES:
            hosts.append((node, routine))
            routine = node

        form = _name_refused_form(node, kind)
        if form is None and kind == "Equivalence_Stmt" and routine is None:
            form = "EQUIVALENCE outside a routine"
        if form is None:
            pending.extend((item, routine) for item in list_children(node))
            continue

        refusal = Refusal(form, _read_first_line(node))
        if routine is None or kind in _SOURCE_KINDS or form == _SEPARATE:
            source.append(refusal)
        elif (
            id(routine) not in routines
            or refusal.line < routines[id(routine)].line
        ):
            routines[id(routine)] = refusal

    for node, host in hosts:
        if host is not None and id(host) in routines:
            routines[id(node)] = routines[id(host)]
    return Refusals(
        tuple(sorted(source, key=lambda refusal: refusal.line)), routines
    )


def _name_refused_form(node: Base, kind: str) -> str | None:
    """Name the form that a node is, or None where it is accepted."""
    if kind in _NAMES:
        return _NAMES[kind]
    if _is_module_prefix(node):
        return _SEPARATE
    if kind == "Attr_Spec" and str(node).upper() == _VOLATILE:
        return _VOLATILE
    if kind == "Return_Stmt" and list_children(node)[0] is not None:
        return _BRANCH
    if kind.endswith("_Spec") and _is_branching_specifier(node):
        return _BRANCH
    if kind.removesuffix("_List") not in ACCEPTED:
        return f"{kind}, a form it does not know"
    return None


def _is_module_prefix(node: object) -> bool:
    """Find the prefix of ``module subroutine set()``."""
    return kind_of(node) == "Prefix_Spec" and str(node).upper() == "MODULE"


def _is_branching_specifier(node: Base) -> bool:
    """
    Tell whether a specifier of an input or output statement names a label to
    go to: ``err=10``, but not the format ``fmt=10`` or ``10``.
    """
    children = list_children(node)
    return (
        len(children) == 2
        and kind_of(children[1]) == "Label"
        and children[0] is not None
        and str(children[0]).upper() != "FMT"
    )


def _read_first_line(node: Base) -> int:
    """Read the first line of a construct, or of the statement around a node."""
    for item in walk(node):
        if (
            getattr(item, "item", None) is not None
            and kind_of(item) != "Comment"
        ):
            return get_item_span(item)[0]
    return get_item_span(find_statement_of(node))[0]
