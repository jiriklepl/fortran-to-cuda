# The sphere case

The case of `benchmarks/elmm/cut-cells.toml` (`--elmm cut-cells`): the flow past a sphere, with ELMM's
momentum cut cells. These exist only at the head of ELMM's branch `momentum-cut-cells`. ELMM's repository
has no example of them, and ELMM reads no sphere from its configuration. The branch's author ran a sphere
example built with a custom body (`scons customSB=yes SB=<file>`), and this case follows it as far as the
branch's commit messages describe it.

From the messages:

- A sphere centred in the box (the asymmetries chased in 79bdd66 and 052513a were "equal in y and z").
- The default wall law at the sphere (e6cba55: "The wall law is unchanged (sphere example equal to round-off)").
- The fractions and apertures integrated along lines, `cut_cell_lines` (052513a).
- Fractional flux apertures, `momentum_cut_cell_apertures` (4abe5cc: "a tiny-aperture point").
- The masked projection at a tolerance of `1e-2` (d42530d: "sphere at tolerance 1e-2: mean 1.00").
- The flow runs past t = 22 (4abe5cc).

Chosen here:

- The sphere: diameter 1, centred in a box of 8 x 4 x 4 at (2, 2, 2), `sphere.conf`.
- The box: periodic ends in x and free-slip sides, because the momentum cut cells accept no other domain
  boundaries.
- The grid: 64 x 32 x 32, so 8 cells to the diameter. `--grid` refines it around the same sphere;
  `--domain-size` neither moves nor scales the sphere.
- Re = 10000, the Reynolds number of the diameter at a bulk velocity of 1.
- The sigma subgrid model, no filter (the momentum cut cells allow none) and 2nd-order advection (the only
  order they allow).
- The flow: uniform, U = 1, at the start, and kept near that bulk velocity by a pressure gradient of -0.0012.
  At t = 20 the bulk velocity is 0.99 to 1.01, with a recirculation behind the sphere.
- The run: to t = 20, about 800 steps at CFL 0.4, with averages over t = 10 to 20. `U_max` (10) only sets
  the smallest time step below which ELMM reports divergence. The flow past the sphere exceeds the bulk
  velocity, so it must be well above 1.

The body comes from `benchmarks/elmm/sources/sphere.f90`, which reads `sphere.conf`. The description builds
it in by defining `CUSTOMSB`, as ELMM's own build does.
