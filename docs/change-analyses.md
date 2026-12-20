# What code may change

Choose the analysis by the decision you need to make. An unresolved call has a different
meaning for each analysis. For example, an empty list of known callees cannot establish purity.

For a single Entry, [`compiler.frontend.lower_file`](../compiler/frontend/lowering.py) returns the IR.
Use [`compiler.analysis.build_execution_plan`](../compiler/analysis/planning.py) for analysis or
[`prepare_function`](../compiler/driver/pipeline.py) for the optimized IR and checked plan
that [`compiler.emission.generate_sources`](../compiler/emission/driver.py) needs.

## Name and statement queries

| Question | API | Scope and limitations |
| --- | --- | --- |
| What does a name denote? | `frontend.source_effects.SourceEffects` | Binds names across all sources for selection before edits and export after rewrites. Unresolved names have no binding. |
| Which variable is this? | `resident.names.Names` | A Routine and its hosts. `find_entity` groups aliases but uses `module=None` for local and host variables. `find_variable` preserves the declaring scope. |
| What can a statement change? | `resident.associations.list_changes` and `list_changed_references` | Names as written, including objects in a namelist READ. An unresolved call may change every name in its arguments. |
| What can a call reach? | `scopes.resident_calls.list_callees` | Returns known source Routines for one call. Omits unresolved targets. |

For exposure and aliasing use `Names.find_reach`, `read_aliasing`, `may_redefine`,
`find_exposure` and `find_include`. `find_reach` can answer `CALLS` or `ANYTHING` without following calls.
Specialization also uses `associations.calls_function` and `list_given_names`.

## Decisions during preparation

### Can an Entry inline a Helper?

`scopes.helper_closure.is_pure` and `collect_helper_closure` inspect transitive calls.
Only locals and `INTENT(OUT/INOUT)` Dummy arguments may change.
An unresolved call prevents the purity proof.

### Can a Nest invalidate its Index check?

`scopes.resident_index_writes.list_indirect_writes` uses `_list_names_set_otherwise` and
`_find_forwarded_scalars`. These track lowercase names, DO variables and plain names passed to
dummies without `INTENT(IN)`. Every name passed to an unresolved call counts as set.
The analysis relies on Helper purity and reads dummy intents without walking Helper bodies.

### Can a function read Lists during gathering?

`resident.list_gathers._check_called` and `_may_read_lists` follow functions visible locally,
through hosts or modules and via USE across sources. Require declared PURE functions.
A component path through a List or an undeclared path may read one.
Unresolved calls and CALL statements in the Nest prevent gathering.

### Which arrays can host code change?

`scopes.resident_uses.collect_array_uses` and `resident.project.HostAudit.collect_reached`
follow calls after export. They track arrays and pointers by declaring scope, omit scalars
and flag calls that might reach unknown code.

## Changes across Routines

[Specialization and private array expansion](resident-rewrites.md) use
`resident.change_summaries.summarize_changes` once per preparation.
A `ChangeSummary` tracks `names.Variable` by declaring scope and name, lists a Routine's own dummies
by name and excludes locals that live for one call.

| Task | API |
| --- | --- |
| Query a statement or trace the route to a change | `ChangeSummaries.list_statement_changes` or `trace_statement_changes` |
| Account for Actual arguments passed on | `ChangeSummaries.handed` |
| Check repeated bound evaluation | `list_functions` and `may_stop_or_do_io` |

`resident.callees.resolve_call` considers generic specifics, type bindings, defined operators,
assignments, intrinsics and Outside code. It can include multiple possible callees.
A matching source Routine or intrinsic operation can rule out an outside candidate unless an
inner import may hide it. Defined operations can retain an operand through a pointer.

- `outside_code` patterns describe names brought in by missing modules. Outside code can
  change Actual arguments and invoke Routines passed to it. An unmatched external call
  without a source definition makes the summary unknown.
- OpenMP clauses such as `linear(k)` and `reduction(+: s)` can change listed items.
  With `default(private)`, account for referenced variables unless a clause preserves them.
- Unknown summaries include a reason. Check for missing bodies, dummy Routines, procedure pointers,
  FINAL bindings, unsupported intrinsics, unknown or call-capable OpenMP directives,
  unmatched constructs and INCLUDE lines in a Routine's specification part.
