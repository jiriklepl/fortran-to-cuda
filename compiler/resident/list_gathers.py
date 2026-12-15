"""
Gather the lists that the elements of an array hold, for a nest that goes from
element to element.

An element of an array of derived type may hold a list: an allocatable or
pointer component that is an array of derived type, allocated for that element
alone.
A nest of a selected routine that reads a list where its own loop chooses the
element,

    do i = 1, size(points)
      s = 0
      do j = 1, points(i)%n
        s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
      end do
      w(i) = s
    end do

reads another allocation in every iteration, which no binding of an entry
covers.
It reads gathered copies instead.
Right before the nest, routines written inside the selected one count the
elements of the lists, and copy each field that the nest reads of the lists of
all the elements into an array, one list after the other, and where each
element's list starts, less its lower bound, into another.
The selected routine allocates the copies in between, where their shapes no
longer fit, as an entry asks of its arrays:

    call fort_gath1_count(fort_gath1_1_n)
    if (allocated(points)) then
      ...  ! fort_gath1_1_start, fort_gath1_1_coef and fort_gath1_1_xi
    end if
    call fort_gath1()
    do i = 1, size(points)
      s = 0
      do j = 1, points(i)%n
        s = s + fort_gath1_1_coef(fort_gath1_1_start(i) + (j)) * &
            u(fort_gath1_1_xi(fort_gath1_1_start(i) + (j)))
      end do
      w(i) = s
    end do

The copies are made anew whenever the nest runs, so they hold what the lists
hold then, on the host as on the device.
They are SAVE allocatable variables of the selected routine, which an entry
binds like any array of its own.

That is exact where the nest only reads the lists while it runs:

- it assigns nothing of the array, and allocates, frees and points nothing;
- it calls no subroutine, and no function but a PURE or ELEMENTAL one of its
  source;
- it names a list only to read a field of one of its elements on one line,
  ``points(i)%ip(j)%coef``.

The array is a rank-one array of derived type, the list a rank-one allocatable
or pointer component of derived type, and the field a REAL or INTEGER scalar
whose kind has a name in the selected routine.
That routine is not PURE: a PURE routine could hold no SAVE variable.
A list whose element the nest does not choose itself is bound as it is
(``component_bindings._bind_list``), and is left alone here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    kind_of,
    list_children,
    parse_fortran,
    read_assignment_target,
    read_designator,
    read_reference_name,
    walk_ancestors,
)
from compiler.resident.editing import (
    Edit,
    Numbered,
    Prefix,
    apply_edits,
    compile_name_pattern,
    find_closing_parenthesis,
    read_code,
    read_comment,
    read_indent,
)
from compiler.resident.names import Modules, Names, Unchanged, list_subscripts
from compiler.resident.procedures import (
    LOOP,
    Procedure,
    Selected,
    find_called,
    find_do_variable,
    list_names_in,
    list_procedures,
    normalize,
    read_heading,
    read_line_span,
    read_routine_prefix,
)


class GatherRecord(TypedDict):
    """
    A nest that reads lists of the elements of an array where it chooses the
    element: the ``lists`` it reads gathered copies of now, or the ``reason``
    it reads them as it did.
    """

    procedure: str
    line: int
    lists: NotRequired[list[str]]
    reason: NotRequired[str]


class _List(NamedTuple):
    """A list of the elements of an array: ``points%ip``."""

    # The array and the component, in lower case.
    array: str
    component: str

    # Whether the component is a pointer rather than allocatable.
    pointer: bool

    # Whether the array is allocatable.
    allocatable: bool


class _Read(NamedTuple):
    """A field that a nest reads of the elements of a list, with its type."""

    list: _List
    field: str
    dtype: str


class _FieldCopy(NamedTuple):
    """The copy of one field of a list, and the field's type."""

    copy: str
    dtype: str


class _Copies(NamedTuple):
    """
    The copies of one list: where each element's list starts, and each field,
    by name, with its copy and its type.
    """

    start: str
    fields: dict[str, _FieldCopy]


class _Gathering(NamedTuple):
    """A routine that gathers lists, and the copies it gathers them into."""

    routine: str
    copies: dict[_List, _Copies]


class _Allocation(NamedTuple):
    """A copy, and when and how a nest's preparation allocates it."""

    copy: str

    # The test that the copy's shape no longer fits: ``size(c) /= max(n, 1)``.
    differs: str

    # The extent the copy is allocated with.
    extent: str


# The statements that may change what an array or its lists hold, besides an
# assignment: a nest with one of them reads the lists as they are.
_CHANGING = frozenset(
    {
        "Call_Stmt",
        "Allocate_Stmt",
        "Deallocate_Stmt",
        "Nullify_Stmt",
        "Pointer_Assignment_Stmt",
    }
)

# The types of the fields that are gathered.
_GATHERED = re.compile(r"(?i)(real|integer)\b")

# The words of a type spec that are no names.
_TYPE_WORDS = frozenset({"real", "integer", "kind"})

# A line of directives that stands before a loop and goes with it.
_DIRECTIVE = re.compile(r"(?i)^\s*!\$(fort|omp)\b")


def gather_lists(
    text: str, procedures: Iterable[str], others: Sequence[str] = ()
) -> tuple[str, list[GatherRecord]]:
    """
    Make the nests of the selected routines of a text that read lists where
    they choose the element read gathered copies of them (see the module's
    description).

    ``procedures`` are the selected ``module::name`` patterns, ``others`` the
    other sources of the project, where the modules that the routines use are
    found.
    Returns the new text and one record per nest that reads such lists.
    """
    selected = Selected.make(procedures)
    if not selected.may_hold(text):
        return text, []

    tree = parse_fortran(text)
    scopes = {scope.qualified: scope for scope in list_procedures(tree)}
    modules = Modules(text, others)
    lines = text.splitlines(keepends=True)
    numbers = Numbered(Prefix.GATHER)
    edits: list[Edit] = []
    records: list[GatherRecord] = []
    for qualified, scope in scopes.items():
        if qualified not in selected:
            continue

        names = Names(scope, modules)
        made: list[_Gathering] = []
        for nest in _list_outer_loops(scope.node):
            reads = _find_list_reads(nest, names)
            if not reads:
                continue

            first, last = read_line_span(nest)
            record: GatherRecord = {"procedure": qualified, "line": first}
            try:
                _check_only_reads(nest, reads, scope, scopes, names)
                routine = f"{Prefix.GATHER}{numbers.next}"
                copies = _name_copies(routine, reads.values())
                changed = _write_reads(
                    lines[first - 1 : last], nest, reads, copies
                )
            except Unchanged as error:
                records.append({**record, "reason": str(error)})
                continue

            numbers.take()
            indent = read_indent(lines[first - 1])
            edits += [
                Edit.insert_before(
                    _find_directives_start(lines, first),
                    [
                        indent + line
                        for line in _write_preparation(routine, copies)
                    ],
                ),
                Edit(first, last, changed),
            ]
            made.append(_Gathering(routine, copies))
            records.append(
                {
                    **record,
                    "lists": sorted(
                        f"{item.array}%{item.component}" for item in copies
                    ),
                }
            )

        if made:
            edits += _write_gatherers(scope, lines, made)
    return "".join(apply_edits(lines, edits)), records


def _list_outer_loops(node: Base) -> Iterator[Base]:
    """List the loops of a routine's statements that no loop stands in."""
    execution = find_part(node, "Execution_Part")
    for item in walk(execution) if execution is not None else ():
        if kind_of(item) == LOOP and not any(
            kind_of(outer) == LOOP for outer in walk_ancestors(item)
        ):
            yield item


def _find_list_reads(nest: Base, names: Names) -> dict[str, _Read]:
    """
    Find the fields of elements of lists that a nest reads where it chooses the
    element, by the text that names them: ``points(i)%ip(j)%coef``.

    The element is chosen where its subscript names a variable of the nest's
    loops or one that the nest assigns.
    """
    changed = {
        variable
        for item in walk(nest)
        if kind_of(item) == "Nonlabel_Do_Stmt"
        and (variable := find_do_variable(item)) is not None
    } | {
        list_names_in(read_assignment_target(item))[0]
        for item in walk(nest)
        if kind_of(item) == "Assignment_Stmt"
        and kind_of(read_assignment_target(item)) == "Name"
    }

    reads: dict[str, _Read] = {}
    for item in walk(nest):
        if kind_of(item) != "Data_Ref" or len(list_children(item)) != 3:
            continue

        element, member, field = list_children(item)
        if (
            kind_of(element) != "Part_Ref"
            or kind_of(member) != "Part_Ref"
            or kind_of(field) != "Name"
            or len(list_subscripts(element)) != 1
            or not set(list_names_in(list_subscripts(element)[0])) & changed
        ):
            continue

        array = read_reference_name(element)
        component = read_reference_name(member)
        whole = names.find(array)
        declared = names.locate_component([array, component])
        typed = names.locate_component([array, component, str(field).lower()])
        if (
            whole is None
            or "pointer" in whole.attributes
            or declared is None
            or typed is None
            or declared[1].bounds is None
            or "," in declared[1].bounds
            or not normalize(declared[1].dtype).startswith("type(")
        ):
            continue

        reads[normalize(item)] = _Read(
            _List(
                array,
                component,
                "pointer" in declared[1].attributes,
                "allocatable" in whole.attributes,
            ),
            str(field).lower(),
            typed[1].dtype if typed[1].bounds is None else "",
        )
    return reads


def _check_only_reads(
    nest: Base,
    reads: Mapping[str, _Read],
    scope: Procedure,
    scopes: Mapping[str, Procedure],
    names: Names,
) -> None:
    """
    Check that a nest only reads the lists while it runs, reads them only as
    fields of their elements, and that the selected routine can hold the
    copies.

    Raises ``Unchanged`` with the reason where it cannot.
    """
    if re.search(r"(?i)\b(pure|elemental)\b", read_routine_prefix(scope.node)):
        raise Unchanged(f"{scope.qualified} is PURE: it can keep no copies")

    arrays = {read.list.array for read in reads.values()}
    lists = {(read.list.array, read.list.component) for read in reads.values()}
    for item in walk(nest):
        kind = kind_of(item)
        if kind in _CHANGING:
            raise Unchanged(
                "the nest may change what the lists hold: "
                + str(item).split("\n", 1)[0].strip()
            )

        if kind == "Assignment_Stmt" and (
            list_names_in(read_assignment_target(item))[0] in arrays
        ):
            raise Unchanged(
                "the nest assigns the array of the lists: "
                + list_names_in(read_assignment_target(item))[0]
            )

        if kind in {"Function_Reference", "Structure_Constructor"} or (
            kind == "Part_Ref"
            and kind_of(item.parent) != "Data_Ref"
            and not names.is_array(read_reference_name(item))
        ):
            called = find_called(scope, read_reference_name(item), scopes)
            prefix = (
                read_routine_prefix(called.node) if called is not None else ""
            )
            if not re.search(r"(?i)\b(pure|elemental)\b", prefix):
                raise Unchanged(
                    "the nest calls a function that may change what the "
                    "lists hold: " + str(read_designator(item))
                )

        # A list is named only to read a field of one of its elements.
        parts = list_children(item) if kind == "Data_Ref" else ()
        if (
            len(parts) > 1
            and kind_of(parts[0]) == "Part_Ref"
            and (
                read_reference_name(parts[0]),
                normalize(parts[1]).split("(", 1)[0],
            )
            in lists
            and normalize(item) not in reads
        ):
            raise Unchanged(f"the nest names a list in another way: {item}")

    for read in reads.values():
        if not _GATHERED.match(read.dtype):
            raise Unchanged(
                f"the field {read.field} of {read.list.array}%"
                f"{read.list.component} is no REAL or INTEGER scalar"
            )
        for word in re.findall(r"[a-z_]\w*", read.dtype.lower()):
            if word not in _TYPE_WORDS and names.find(word) is None:
                raise Unchanged(
                    f"the kind {word} of the field {read.field} has no name "
                    "here"
                )


def _name_copies(routine: str, reads: Iterable[_Read]) -> dict[_List, _Copies]:
    """
    Name the copies that the gathering routine ``routine`` makes: for the
    ``n``-th list, ``fort_gath1_n_start`` and ``fort_gath1_n_`` and each field.
    """
    copies: dict[_List, _Copies] = {}
    for read in reads:
        if read.list not in copies:
            copies[read.list] = _Copies(
                f"{routine}_{len(copies) + 1}_start", {}
            )
        named = copies[read.list]
        named.fields.setdefault(
            read.field,
            _FieldCopy(
                named.start.removesuffix("start") + read.field, read.dtype
            ),
        )
    return copies


def _write_reads(
    lines: Sequence[str],
    nest: Base,
    reads: Mapping[str, _Read],
    copies: Mapping[_List, _Copies],
) -> list[str]:
    """
    Write the lines of a nest with each read of a field of an element of a
    list reading its copy.

    Raises ``Unchanged`` where such a read does not stand on one line.
    """
    expected = sum(
        1
        for item in walk(nest)
        if kind_of(item) == "Data_Ref" and normalize(item) in reads
    )
    fields = {
        (read.list.array, read.list.component, read.field): read
        for read in reads.values()
    }
    changed: list[str] = []
    written = 0
    for line in lines:
        code, made = _write_line_reads(read_code(line), fields, copies)
        changed.append(code + read_comment(line) + "\n")
        written += made
    if written != expected:
        raise Unchanged("a read of a list does not stand on one line")
    return changed


def _write_line_reads(
    code: str,
    fields: Mapping[tuple[str, str, str], _Read],
    copies: Mapping[_List, _Copies],
) -> tuple[str, int]:
    """
    Write one line's reads of fields of elements of lists, and count them.

    ``fields`` are the reads by array, list and field.
    """
    arrays = sorted({array for array, _list, _field in fields})
    pattern = compile_name_pattern(arrays, r"\s*\(")
    written: list[str] = []
    cursor = made = 0
    for match in pattern.finditer(code):
        if match.start() < cursor:
            continue

        opening = match.end() - 1
        closing = find_closing_parenthesis(code, opening)
        member = (
            re.match(r"\s*%\s*(\w+)\s*\(", code[closing + 1 :])
            if closing is not None
            else None
        )
        inner = closing + member.end() if member is not None else None
        inner_closing = (
            find_closing_parenthesis(code, inner) if inner is not None else None
        )
        field = (
            re.match(r"\s*%\s*(\w+)\b(?!\s*[(%])", code[inner_closing + 1 :])
            if inner_closing is not None
            else None
        )
        key = (
            (
                match.group(0).split("(", 1)[0].strip().lower(),
                member.group(1).lower(),
                field.group(1).lower(),
            )
            if field is not None and member is not None
            else None
        )
        if key not in fields:
            continue

        named = copies[fields[key].list]
        element = code[opening + 1 : closing].strip()
        index = code[inner + 1 : inner_closing].strip()
        written += [
            code[cursor : match.start()],
            f"{named.fields[fields[key].field].copy}({named.start}({element}) + ({index}))",
        ]
        cursor = inner_closing + 1 + field.end()
        made += 1
    return "".join(written) + code[cursor:], made


def _find_directives_start(lines: Sequence[str], first: int) -> int:
    """
    Find the line where the directives that go with the loop at line
    ``first`` begin: the loop itself where none stands before it.
    """
    start = first
    while start > 1 and _DIRECTIVE.match(lines[start - 2]):
        start -= 1
    return start


def _write_preparation(
    routine: str, copies: Mapping[_List, _Copies]
) -> list[str]:
    """
    Write what stands before a nest: the count of the elements of the lists,
    the allocation of the copies where their shapes no longer fit, so that an
    entry keeps finding them where they were, and the gathering.
    """
    lines = [
        f"call {routine}_count("
        + ", ".join(_name_count(named) for named in copies.values())
        + ")\n"
    ]
    for item, named in copies.items():
        fits = [
            _Allocation(
                named.start,
                f"lbound({named.start}, 1) /= lbound({item.array}, 1) .or. "
                f"ubound({named.start}, 1) /= ubound({item.array}, 1)",
                f"lbound({item.array}, 1):ubound({item.array}, 1)",
            ),
            *(
                _Allocation(
                    copy,
                    f"size({copy}) /= max({_name_count(named)}, 1)",
                    f"max({_name_count(named)}, 1)",
                )
                for copy, _dtype in named.fields.values()
            ),
        ]
        allocations = [
            line
            for copy, differs, extent in fits
            for line in (
                f"if (allocated({copy})) then\n",
                f"  if ({differs}) deallocate({copy})\n",
                "end if\n",
                f"if (.not. allocated({copy})) allocate({copy}({extent}))\n",
            )
        ]
        lines += (
            [
                f"if (allocated({item.array})) then\n",
                *("  " + line for line in allocations),
                "end if\n",
            ]
            if item.allocatable
            else allocations
        )
    return [*lines, f"call {routine}()\n"]


def _name_count(named: _Copies) -> str:
    """Name the count of the elements of one list's lists."""
    return named.start.removesuffix("start") + "n"


def _write_gatherers(
    scope: Procedure,
    lines: Sequence[str],
    made: Sequence[_Gathering],
) -> list[Edit]:
    """
    Write the copies that a selected routine gathers its lists into, as SAVE
    allocatable variables of its own with the counts of their elements, and
    the routines that count and gather, as routines written inside it.
    """
    declarations: list[str] = []
    routines: list[str] = []
    for routine, copies in made:
        for named in copies.values():
            declarations += [
                f"integer :: {_name_count(named)}\n",
                f"integer, allocatable, save :: {named.start}(:)\n",
                *(
                    f"{dtype}, allocatable, save :: {copy}(:)\n"
                    for copy, dtype in named.fields.values()
                ),
            ]
        routines += _write_counter(routine, copies)
        routines += _write_gatherer(routine, copies)

    node = scope.node
    specification = find_part(node, "Specification_Part")
    after = read_line_span(
        specification if specification is not None else read_heading(node)
    )[1]
    indent = read_indent(lines[after - 1])
    return [
        Edit.insert_after(after, [indent + line for line in declarations]),
        Edit.insert_before(
            read_line_span(node)[1],
            [
                *(
                    []
                    if find_part(node, "Internal_Subprogram_Part") is not None
                    else ["contains\n"]
                ),
                *routines,
            ],
        ),
    ]


def _write_counter(routine: str, copies: Mapping[_List, _Copies]) -> list[str]:
    """
    Write the routine that counts the elements of the lists of the elements of
    each array.

    For the list ``points%ip``:

        subroutine fort_gath1_count(n1)
          integer, intent(out) :: n1
          integer :: e
          n1 = 0
          if (allocated(points)) then
            do e = lbound(points, 1), ubound(points, 1)
              if (allocated(points(e)%ip)) n1 = n1 + size(points(e)%ip)
            end do
          end if
        end subroutine fort_gath1_count
    """
    counts = [f"n{place}" for place in range(1, len(copies) + 1)]
    body = [
        f"subroutine {routine}_count({', '.join(counts)})\n",
        f"  integer, intent(out) :: {', '.join(counts)}\n",
        "  integer :: e\n",
    ]
    for count, item in zip(counts, copies, strict=True):
        has = "associated" if item.pointer else "allocated"
        each = f"{item.array}(e)%{item.component}"
        loop = [
            f"do e = lbound({item.array}, 1), ubound({item.array}, 1)\n",
            f"  if ({has}({each})) {count} = {count} + size({each})\n",
            "end do\n",
        ]
        body += [
            f"  {count} = 0\n",
            *(
                [
                    f"  if (allocated({item.array})) then\n",
                    *(f"    {line}" for line in loop),
                    "  end if\n",
                ]
                if item.allocatable
                else [f"  {line}" for line in loop]
            ),
        ]
    return [*body, f"end subroutine {routine}_count\n"]


def _write_gatherer(routine: str, copies: Mapping[_List, _Copies]) -> list[str]:
    """
    Write the routine that gathers the fields of the lists of the elements of
    arrays into their copies, which the selected routine has allocated.

    For the list ``points%ip`` and its field ``coef``:

        subroutine fort_gath1()
          integer :: e, k, n
          if (allocated(points)) then
            n = 0
            do e = lbound(points, 1), ubound(points, 1)
              if (allocated(points(e)%ip)) then
                fort_gath1_1_start(e) = n + 1 - lbound(points(e)%ip, 1)
                do k = lbound(points(e)%ip, 1), ubound(points(e)%ip, 1)
                  n = n + 1
                  fort_gath1_1_coef(n) = points(e)%ip(k)%coef
                end do
              else
                fort_gath1_1_start(e) = 0
              end if
            end do
          end if
        end subroutine fort_gath1
    """
    body = [f"subroutine {routine}()\n", "  integer :: e, k, n\n"]
    for item, named in copies.items():
        has = "associated" if item.pointer else "allocated"
        each = f"{item.array}(e)%{item.component}"
        lines = [
            "n = 0\n",
            f"do e = lbound({item.array}, 1), ubound({item.array}, 1)\n",
            f"  if ({has}({each})) then\n",
            f"    {named.start}(e) = n + 1 - lbound({each}, 1)\n",
            f"    do k = lbound({each}, 1), ubound({each}, 1)\n",
            "      n = n + 1\n",
            *(
                f"      {copy}(n) = {each}(k)%{field}\n"
                for field, (copy, _dtype) in named.fields.items()
            ),
            "    end do\n",
            "  else\n",
            f"    {named.start}(e) = 0\n",
            "  end if\n",
            "end do\n",
        ]
        body += (
            [
                f"  if (allocated({item.array})) then\n",
                *(f"    {line}" for line in lines),
                "  end if\n",
            ]
            if item.allocatable
            else [f"  {line}" for line in lines]
        )
    return [*body, f"end subroutine {routine}\n"]
