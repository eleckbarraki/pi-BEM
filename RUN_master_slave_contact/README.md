# Master slave contact: phi = 1 on one body only

Frictionless contact between a rigid sphere and an elastic block, compared
with Hertz's solution. The distance between the bodies is computed with the
screened Poisson equation solved on the block alone; the sphere takes no part
in the boundary element problem.

## Geometry

The grid is `grids/sphere_block.inp`
([`parameters_bem_3.prm`, line 152](parameters_bem_3.prm#L152)):

- material 1 is a sphere of radius R = 1, the rigid body;
- material 2 is the block, the elastic body;
- in the grid file the gap between them is 0.02.

In the code for master slave contact the rigid body is called **body** and the elastic body is called **obstacle**.

The domain is the unbounded region outside both bodies with `Unbounded domain = true` ([`parameters_bem_3.prm`, line 153](parameters_bem_3.prm#L153)), and the normals of the grid point into the bodies.

## What the run does

1. **Screened problem on the block.** The sphere is removed from the boundary
   element problem (`Body material ids = 1`, [line 180](parameters_bem_3.prm#L180)). On the block the code solves the screened Poisson equation with kappa = 12 ([line 20](parameters_bem_3.prm#L20)) and phi = 1. The solution decays away from the block, about as `exp(-kappa d)`.

2. **Distance at the points of the sphere.** The sphere is refined 3 times
   (7362 vertices, [line 181](parameters_bem_3.prm#L181)). At each vertex x, `phi(x)` is evaluated through the representation formula of the boundary element solution, and the distance from the block follows as

       d_kappa(x) = -ln(phi(x)) / kappa,

   this is the Approximate Distance Function (ADF). The sphere is moved along -z by the `Displacements` ([line 188](parameters_bem_3.prm#L188)).

3. **Contact.** Near the contact point the block is taken as an elastic
   half-space (Boussinesq, [line 191](parameters_bem_3.prm#L191)), with E = 1 and nu = 0.3 ([lines 193-194](parameters_bem_3.prm#L193-L194)), so E* = E / (1 - nu^2) = 1.0989. The contact plane is covered by a grid of 64 x 64 cells of uniform pressure ([line 195](parameters_bem_3.prm#L195)). For each indentation `delta` (0.0025 to 0.025, [line 192](parameters_bem_3.prm#L192)), the gap of every cell is the distance of the sphere minus (0.01 + delta), and the Signorini conditions (gap >= 0, pressure >= 0, gap x pressure = 0) are solved by an active set method ([`solve_signorini`](../source/half_space_contact.cc#L98), called by [`HalfSpaceContact::solve`](../source/half_space_contact.cc#L84)). Each indentation is solved twice: with
   the exact distance of the sphere and with d_kappa.

## Comparison with Hertz

For a rigid sphere of radius R on an elastic half-space, with indentation
delta:

    force           F  = 4/3 E* sqrt(R) delta^(3/2)
    contact radius  a  = sqrt(R delta)
    peak pressure   p0 = 2 E* a / (pi R)

`plot_hertz.py` reads `result_contact.txt` and writes `hertz_comparison.png`
with the three quantities against Hertz, and prints the relative errors.

Results with the parameters of this folder:

- error of d_kappa at the contact point: about 2e-7; largest relative error
  of d_kappa within 0.5 of the block (`Contact band`, [line 182](parameters_bem_3.prm#L182)): 7e-5;
- force within 0.25 %, contact radius within 1.5 %, peak pressure within
  0.3 % of Hertz, for both the exact gap and the screened gap. The two gaps
  give almost the same results.

`plot_pressure_profile.py` reads `result_contact_pressure_<k>.csv` for the
indentations 0.0025, 0.0125 and 0.025 and writes `pressure_profile.png`: the
pressure along the x axis through the centre of the contact area (the row of
cells of the contact grid nearest to it), with the exact gap and with the
screened gap, against Hertz's profile p0 sqrt(1 - r^2 / a^2) along the same
line.

## How to run

    bash script.txt

The script compiles the code, copies the executable here, runs it on 8
processes (about 40 s), writes the output to `log.txt` and draws the
figure.

## Output files

- `log.txt`: the log of the run.
- `result_obstacle.vtu`: phi and dphi_dn on the block.
- `result_obstacle_distance.txt`: for each position, the error of d_kappa at
  the contact point and in the contact band.
- `result_obstacle_distance_pos<k>.vtu` and `.csv`: exact distance, d_kappa,
  its error and phi at the vertices of the sphere, at position k.
- `result_obstacle_probe.txt`: d_kappa on the line from the block to the
  centre of the sphere, at heights from 1e-4 to 1 (`Probe points`, [line 183](parameters_bem_3.prm#L183)).
- `result_contact.txt`: for each indentation and each gap (exact, screened),
  force, contact radius and peak pressure, with Hertz's values.
- `result_contact_pressure.csv`: the pressure on the contact grid at the
  largest indentation, with Hertz's profile p0 sqrt(1 - r^2 / a^2).
- `result_contact_pressure_<k>.csv`: the same at the indentation k (k = 0
  for the first indentation of the list), with the exact gap and with the
  screened gap.
- `hertz_comparison.png`: the figure of `plot_hertz.py`.
- `pressure_profile.png`: the figure of `plot_pressure_profile.py`.
