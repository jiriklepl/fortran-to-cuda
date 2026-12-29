# Issue tracker

Use `gh` on **mntjams/ftc** only. This repository is a fork.

| Command | When |
| --- | --- |
| `gh repo set-default mntjams/ftc` | Before issue work in a new checkout |
| `gh repo view --json nameWithOwner` | After setup and before creating the first issue each session |

If the target differs, confirm it with the user before proceeding.

## Scope

1. Identify the rule behind the example.
2. Check equivalent inputs, other paths that make the same decision and code that uses the result.
3. Look for a nearby case the change should leave alone.
4. Choose the smallest scope that satisfies the rule.

In the **triage recommendations**, summarize the results of these four checks alongside the category and state.
If the issue or PR already has an agent brief, flag any gaps in its
acceptance criteria.

> **Example — Adding `TARGET` to arrays**
>
> Suppose preparation adds `TARGET` to both arrays below. The second line makes `p` a pointer,
> and Fortran forbids combining `POINTER` and `TARGET`.
>
> ```fortran
> integer, intent(in) :: p(:), q(:)
> pointer :: p
> ```
>
> - (DON'T) **Fix the reported error only.** Skip the whole declaration. The error disappears,
>   but `q` loses the `TARGET` it needs.
> - (DO) **Apply the rule.** Decide for each variable using all its declarations in the same scope.
>   Only `q` gains `TARGET`, just as it would if the arrays were declared separately.

- **Issues, specs and agent briefs** — Describe the rule and its limits. For bugs, reproduce representative
  cases and distinguish confirmed failures from suspected ones.
- **Tickets** — Give each ticket independently testable acceptance criteria. When splitting work,
  check that the tickets together cover the rule and its limits.
- **Findings** — Prefer one issue per rule. If an open issue covers the rule, add the case
  to its body, and to its agent brief if it has one.
- **PRs** — Check the diff and tests against the agreed scope. Flag missing cases and unrelated changes.

## Writing issues, agent briefs and PR descriptions

Follow the [Markdown guidance](../../CODING_STANDARDS.md#markdown).

When a comparison helps, lead with one concrete example. Reuse it across the issue, brief and PR.
Give the input or setup once, then compare the results in a table.

| Document | Table columns | Example |
| --- | --- | --- |
| Bug | Current / Expected | If `maxval([-5, -2, -8])` fails, show `0` and `-2`. |
| Enhancement | Current / Proposed | Find a Nest's rejection reason in JSON or see it directly in the CLI. |
| PR | Before / After | For that fix, show `0` on the base revision and `-2` on the PR. |

In PRs, summarize checks, results and gaps. Link each known limit or gap to its open issue,
or say that it has none. Search for these issues right before opening the PR, since others may have filed one meanwhile.
For refactors, explain what became simpler and how you verified unchanged behavior.
Refresh the description when the diff or results change.

Check claims against the code and latest decisions. Remove stale details, repetition and irrelevant history.
Keep what helps reproduce, scope, implement, review or verify the change.

## Read and update tickets

**The `## Agent Brief` comment takes precedence over the issue body.**

| Command | Task |
| --- | --- |
| `gh issue view 42 --json number,title,body,labels,comments` | Read body and brief |
| `gh issue list --state open --label needs-triage --json number,title,body,labels,comments` | Find candidates |
| `gh issue create --title "..." --body-file -` | Create from a heredoc |
| `gh issue edit 42 --remove-label needs-triage --add-label needs-info` | Update [labels](triage-labels.md) |
| `gh issue comment 42 --body "..."` then `gh issue close 42` | Explain, then close |

Outside a terminal, `--comments` alone omits the body.
On a closed issue, `close --comment` silently drops the comment.

**PRs as a request surface: no.** Resolve a bare number as a PR first.

1. `gh pr view 42` — If it is an issue, use the issue commands above.
2. `gh pr view 42 --comments` — Read the discussion.
3. `gh pr diff 42` — Inspect the change.

## Parents and blockers

Use native GitHub relationships. With `gh` 2.94+, make #42 a child of #10 that waits for #11.

| Relationship | On creation | Existing issue |
| --- | --- | --- |
| Parent | `gh issue create --parent 10` | `gh issue edit 10 --add-sub-issue 42` |
| Blocker | `gh issue create --blocked-by 11` | `gh issue edit 42 --add-blocked-by 11` |

Count **open** blockers. Zero means unblocked. The `blockedBy` list includes closed issues too.

```bash
gh api repos/mntjams/ftc/issues/42 --jq .issue_dependencies_summary.blocked_by
```

For older clients, use the numeric database ID in each form field.

```bash
child=$(gh api repos/mntjams/ftc/issues/42 --jq .id)
blocker=$(gh api repos/mntjams/ftc/issues/11 --jq .id)
gh api --method POST repos/mntjams/ftc/issues/10/sub_issues -F sub_issue_id="$child"
gh api --method POST repos/mntjams/ftc/issues/42/dependencies/blocked_by -F issue_id="$blocker"
```

If GitHub lacks the relationship, start the child body with `Part of #10` or `Blocked by: #11` as applicable.

## Wayfinding

1. Keep Notes, Decisions-so-far and Fog in one `wayfinder:map` issue.
2. Link children as sub-issues or use a task list on the map with the fallback above.
   Label each `wayfinder:research`, `wayfinder:prototype`, `wayfinder:grilling` or `wayfinder:task`.
3. Pick the first open, unassigned child in map order with no open blockers, including any listed in its body.
4. Claim it with `gh issue edit 42 --add-assignee @me` as the session's first write.
5. Comment with the answer, close the ticket and add a summary and link to Decisions-so-far.
