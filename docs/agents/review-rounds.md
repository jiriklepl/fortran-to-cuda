# Review rounds

## Handle each finding

Run the failing input on the base too. Then do the first of these that applies.

| Finding | Action | Blocks |
| --- | --- | --- |
| The PR causes it or misses an acceptance criterion, or code that a description in `benchmarks/` selects reaches it | Fix it in the one place that makes the decision. | Yes |
| It depends on a Fortran form that no benchmark description needs | [Refuse the form](../adr/0001-supported-fortran.md). | No |
| Any other, such as a fault that the base has too | Note it in the PR description with its reproducer. | No |

If two findings concern the same decision, that decision probably excludes known forms.
Make it accept known forms instead. For the rest, keep the Nest on the host or publish the arrays.

**The review is done when a round finds nothing that blocks.** From the third round on, review only
the diff since the previous round and the callers that rely on it.

## Carry decisions between rounds

Keep a short record in a temporary file outside the repository, and give it to every new reviewer with
the diff and the original request. Start with the review base and the agreed scope.

| Decision | Evidence to keep |
| --- | --- |
| Confirmed | Reproducer, fix commit and test result, or what remains open |
| Rejected | Reason and a check the reviewer can repeat |
| Noted or refused | Same input and observed behavior on the base and the branch |

Reopen a decision when new evidence warrants it. Discard the record when the review is complete.
