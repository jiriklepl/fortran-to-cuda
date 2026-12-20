# Flow past a sphere

Run with `--elmm cut-cells` on a [GPU node](../../README.md).
[cmd.conf](cmd.conf) enables momentum cut cells, line integration and fractional apertures.
The [description](../../../benchmarks/elmm/cut-cells.toml) defines `CUSTOMSB` so ELMM uses
[the custom body](../../../benchmarks/elmm/sources/sphere.f90) to read [sphere.conf](sphere.conf).

## Case settings

| Setting | Value |
| --- | --- |
| Sphere | Diameter 1 at (2, 2, 2) in an 8 × 4 × 4 box |
| Grid | 64 × 32 × 32, eight cells per diameter |
| Boundaries | Periodic in x, free slip on the sides |
| Flow | Uniform initial speed 1, diameter Reynolds number 10,000, pressure gradient −0.0012 |
| Model | Sigma, no filter, second-order advection |
| Time | CFL 0.4 to t = 20 (about 800 steps), averages over t = 10–20 |

`--grid` changes the resolution. `--domain-size` leaves the sphere's size and position fixed.
The boundary, filter and advection choices reflect restrictions of momentum cut cells.

At t = 20 the reference case shows recirculation and a bulk speed of 0.99–1.01.
Local speed can exceed 1. `U_max = 10` sets the minimum time step used to detect divergence.

## Basis for the case

The ELMM branch `momentum-cut-cells` describes a custom sphere in its commit messages.
The settings above are local choices. The following details come from that branch.

| ELMM commit | Evidence |
| --- | --- |
| `79bdd66`, `052513a` | Symmetry in y and z, line integration with `cut_cell_lines` |
| `e6cba55` | Default wall law |
| `4abe5cc` | Fractional flux apertures (`momentum_cut_cell_apertures`), flow beyond t = 22 |
| `d42530d` | Masked projection tolerance `1e-2` |
