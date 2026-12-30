# ELMM master with all its options is the protected run

A simplification needs a limit on what it may cost. Every failure of a real application so far came from ELMM, so
[master.toml](../../benchmarks/elmm/master.toml) must keep its GPU coverage and gain no transfers in the time step.
This covers all options of ELMM master (profiles, frames, scalars and solid bodies), not only the
simple channel that the description runs.

- **Before a merge** — Compare the preparation of `master.toml` in `dp`. `sp` runs on a schedule, since
  both had the same Entries and refusals.
- **Not protected** — The `dev` and `cut-cells` descriptions must still be accepted and give correct results,
  but may lose some coverage. Protecting them would keep passes that master doesn't use.
