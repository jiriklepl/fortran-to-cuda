## Commits

Prefer multiple shorter commits.
A short subject naming what changed, like `Refactor type spec lowering test`.
The body of a commit that belongs to an issue must reference it, as `Part of #12`.
The pull request that finishes the issue says `Closes #12` in its description.
Only a short summary or clarification of a decision is allowed in the body.
It is recommended that the body stays empty for most commits.

## Verification

Which checks fit which change: `docs/verification.md`.

## Agent skills

### Issue tracker

For issues, agent briefs and PR descriptions, follow `docs/agents/issue-tracker.md`. Track issues via `gh` on `mntjams/ftc` only.

### Triage labels

Default five labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.
