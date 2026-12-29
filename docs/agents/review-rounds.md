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

Once a decision has missed two forms, prefer an allowlist: accept the forms it recognizes. For the
rest, keep the Nest on the host or publish the arrays.

## Decide what blocks

Run a failing input on the base too. A finding blocks if the base handles the input correctly, if the
branch misses an acceptance criterion, or if code that a description in `benchmarks/` selects hits it.
[Add other faults to the issue for their rule](issue-tracker.md#scope).

From the third round on, focus on the diff since the previous round and the callers that rely on it.
The review is done when a round finds nothing that blocks.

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
