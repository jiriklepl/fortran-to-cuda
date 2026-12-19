# What code may change

Several analyses tell whether code may change a variable.
They differ in how much code they look at, whether they follow calls, and what
they do with a call they cannot resolve.
Pick one by the question it answers.

| Question | Where | Looks at | Variables as | A call it cannot resolve | Runs |
| --- | --- | --- | --- | --- | --- |
| What may this statement change? | `resident.associations`: `list_changes`, `list_changed_references`, `calls_function`, `list_given_names` | one statement | names as spelled, with the objects of a namelist that a READ fills | every name in its arguments counts as changed | in the rewrites: **Specialization**, writing out ASSOCIATE constructs |
| Which variable does this name stand for, and what besides the routine may change it? | `resident.names.Names`: `find_entity`, `find_variable`, `find_reach`, `read_aliasing`, `may_redefine` | one **Routine** and its hosts | `Entity`, where two names of one variable give one, but every variable of a routine or its hosts has `module=None`; `Variable` (`find_variable`), which keys a variable by the scope that declares it | not followed: `find_reach` answers `CALLS` or `ANYTHING` | in the rewrites |
| Does this **Helper** change only its own variables? | `scopes.helper_closure`: `is_pure`, `collect_helper_closure` | the helper and what it calls | its locals and its INTENT(OUT) or INTENT(INOUT) **Dummy arguments**; any other change makes it not pure | makes it not pure | where an **Entry**'s loops call helpers |
| Which routines may this call reach? | `scopes.resident_calls.list_callees` | one call | routines of the sources | left out of the answer | export |
| Which arrays may the host routines behind these calls change? | `scopes.resident_uses.collect_array_uses`, `HostAudit.collect_reached` in `resident.project` | the routines the calls reach, and what they call | arrays and pointers, by their declaring scope; scalars are not recorded | sets the flag that the call may reach unknown code | after export |
| What may this **Routine** change, following its calls? | `resident.change_summaries`: `summarize_changes`, `ChangeSummary` | every routine of the sources, and the routines of the sources that each calls by name | `names.Variable`: the scope that declares it and its name there; its own **Dummy arguments** listed by name; its locals that live for one call left out | gives a reason, which makes the summary unknown | not yet in the passes; meant for **Specialization** |
| What do the names of the whole program stand for? | `frontend.source_effects.SourceEffects` | all sources, read from disk | bindings such as `module::name` and `module::routine::name` | no binding | in the selection of reached routines, before the edits, and in export, after the rewrites |
