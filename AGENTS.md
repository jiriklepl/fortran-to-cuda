## Commits

Prefer small commits with a short subject, e.g. `Refactor type spec lowering test`.

- **Body** — Usually empty. Keep summaries or decisions brief. Include `Part of #12` for issue work.
- **Finishing PR** — Include `Closes #12` in the description.

## Guides

- For documentation, see [Markdown guidance](CODING_STANDARDS.md#markdown).
- For checks and prerequisites, follow [local verification](docs/verification.md#local-verification).
  Its test selection overrides a skill's default full-suite step.
- For test runs, keep to one at a time per session, subagents included, and
  [limit its workers](docs/verification.md#worker-limits). `pytest -n auto` alone starts one per CPU.
- For reviews and their findings, see [review rounds](docs/agents/review-rounds.md).

## Agent skills

### Issue tracker

Use `gh` only on `mntjams/ftc` for this project's issues.
When triaging, scoping, writing or reviewing issues, specs, tickets, agent briefs or PRs,
follow the [tracker guide](docs/agents/issue-tracker.md).

### Triage labels

Give each issue a state label, and each fault or missing case an origin label,
from the [label mapping](docs/agents/triage-labels.md).

### Domain docs

This single-context repo uses `GLOSSARY.md` and `docs/adr/`.
Before exploring code, read the [domain guide](docs/agents/domain.md).
