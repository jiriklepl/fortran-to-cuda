# Review rounds

## Before asking for another review

When two findings point to the same decision, name the rule and list the input families it
must handle. Include equivalent forms, a nearby case that should behave differently
and any case where the answer is unknown. Check the callers that rely on the decision.

Test the shared rule across those families before the next review. Use existing coverage
where it applies. For example, when a reduction's second argument could be a dimension
or a mask, check both rows with a rank-two integer array `a`.

| Argument | Positional | Keyword | Expected result |
| --- | --- | --- | --- |
| Dimension | `sum(a, 1)` | `sum(a, dim=1)` | Vector |
| Mask | `sum(a, a > 0)` | `sum(a, mask=a > 0)` | Scalar |

If a decision keeps missing forms, prefer an allowlist: accept the forms it recognizes and take the
safe path for the rest.

## Decide what blocks

Fix what the branch caused and any acceptance criterion it misses. Pre-existing faults usually don't
block unless a benchmark hits them. [Add them to the issue for their rule](issue-tracker.md#scope) instead.
In later rounds, focus on what changed since the last one.

## Carry decisions between rounds

Keep a short record for this change in a temporary file outside the repository. Start with
the review base and agreed scope. Update it after each round and give every new reviewer
the record or its contents alongside the current diff and the original request.

| Decision | Evidence to keep |
| --- | --- |
| Confirmed | Reproducer, fix commit and test result, or what remains open |
| Rejected | Reason and a check the reviewer can repeat |
| Pre-existing | Same input and observed behavior on the base and the branch |
| Scope | The request or decision that sets the boundary and any deferred work |

Review the current change independently. Recheck decisions affected by new changes
and reopen any finding when new evidence warrants it. Discard the temporary record
when the review is complete.
