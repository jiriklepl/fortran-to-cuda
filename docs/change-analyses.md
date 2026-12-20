# What code may change

Choose the analysis by the decision you need to make. An unresolved call has a different
meaning for each analysis. For example, an empty list of known callees cannot establish purity.

| API | Task for a single Entry |
| --- | --- |
| [`compiler.frontend.lower_file`](../compiler/frontend/lowering.py) | Lower source to IR |
| [`compiler.analysis.build_execution_plan`](../compiler/analysis/planning.py) | Analyze the IR |
| [`prepare_function`](../compiler/driver/pipeline.py) | Get optimized IR and a checked plan |
| [`compiler.emission.generate_sources`](../compiler/emission/driver.py) | Emit sources from both |

## Name and statement queries

| Question | API | Scope |
| --- | --- | --- |
| What does a name denote? | `frontend.source_effects.SourceEffects` | All sources at selection and export. Unresolved names have no binding. |
| Which names alias? | `resident.names.Names.find_entity` | A Routine and its hosts. Local and host variables share `module=None`. |
| Where was a variable declared? | `Names.find_variable` | Preserves the declaring scope |
| Which names can change? | `resident.associations.list_changes` | Names as written, including namelist READ objects |
| Which references can change? | `list_changed_references` | An unresolved call may change every name in its arguments. |
| What can a call reach? | `scopes.resident_calls.list_callees` | Known source Routines only |

- **Reach** — `Names.find_reach` may return `CALLS` or `ANYTHING` without following calls.
- **Exposure and aliasing** — `find_exposure`, `find_include`, `read_aliasing` and `may_redefine`.
- **Specialization** — `associations.calls_function` and `list_given_names`.

## Decisions during preparation

### Can an Entry inline a Helper?

`scopes.helper_closure.is_pure` and `collect_helper_closure` inspect transitive calls.
Only locals and `INTENT(OUT/INOUT)` Dummy arguments may change.
An unresolved call prevents the purity proof.

### Can a Nest invalidate its Index check?

`scopes.resident_syntax.list_assigned_names` yields lowercase names with repeats.
`collect_assigned_names` keeps each name once and skips loops without a variable.
Callers choose which targets, DO variables and CALL arguments count.
`collect_assigned_scalars` keeps the uncounted-loop marker and can include all argument names.

`scopes.resident_index_writes.list_indirect_writes` counts assignments to plain names
for forwarding. A DO variable or an Actual argument such as `k` or `cfg%limit` can
invalidate forwarding of `k` or `cfg`. Only known `INTENT(IN)` dummies exempt those
arguments. The analysis relies on Helper purity and reads dummy intents without walking Helper bodies.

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
`resident.change_summaries.summarize_changes` after inlining.
Scattered-sum and reduction splits share `FunctionSummaries` over the sources with Versions.
They resolve calls against all sources and summarize only the bodies those calls reach.
A `ChangeSummary` tracks `names.Variable` by declaring scope and name, lists a Routine's own dummies
by name and excludes locals that live for one call.

| API | Task |
| --- | --- |
| `ChangeSummaries.list_statement_changes` or `trace_statement_changes` | Query a statement or trace the route to a change |
| `ChangeSummaries.handed` | Account for Actual arguments passed on |
| `list_repeatable_functions` | Check copied loop bounds and expressions moved or repeated by a split |

An unknown target, an observable write, I/O, a stop or access to external state such as a
clock or random number generator blocks repetition. Splits also check that no function can
see the other Nest’s writes, including through internal calls. Private array expansion
keeps its extra checks on module and COMMON variables and internal functions.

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
