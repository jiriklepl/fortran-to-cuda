# Labels

## State

Use the state name as the GitHub label.

| State | Meaning |
| --- | --- |
| `needs-triage` | Awaiting maintainer evaluation |
| `needs-info` | Awaiting reporter details |
| `ready-for-agent` | Specified for autonomous implementation |
| `ready-for-human` | Requires human implementation |
| `wontfix` | No further work planned |

## Origin

Give each issue about a fault or a missing case the label for how it was found.

| Label | Found by |
| --- | --- |
| `found:application` | A real program failing or running slowly |
| `found:review` | Work on or review of another issue or PR |
| `found:audit` | A survey of the code |

Count the issues of a label since a date, for example to see whether fewer come from reviews.

```bash
gh issue list --state all --label found:review --search "created:>=2026-12-30" --limit 1000 --json number --jq length
```
