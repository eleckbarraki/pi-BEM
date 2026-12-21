# Unbiased contact: phi = 1 on both bodies

Frictionless contact between an elastic block and a rigid sphere. The gap between the bodies is estimated from the normal derivative `dphi_dn` of the solution of the screened Poisson equation on the two surfaces.

The screened Poisson equation is solved only once, with the bodies at their initial position. For every imposed indentation, the gaps used for contact detection are the estimated gaps of this solve, less the approach of the sphere. This is the same test as [`RUN_master_slave_contact`](../RUN_master_slave_contact), so that the two ways of computing the gap can be compared. The block can also be deformed and the problem solved again for every indentation, with `Deformed configuration = true` ([`parameters_bem_3.prm`, line 197](parameters_bem_3.prm#L197)).

The elastic deformation of the block is computed with the Boussinesq solution of an elastic half-space.

The results of the simulation are compared with Hertz's analytic solution of the contact between a rigid sphere and an elastic half-space.

## Geometry

The grid is `grids/sphere_block_gap0.01.inp`
([`parameters_bem_3.prm`, line 152](parameters_bem_3.prm#L152)):
- material 1 is a sphere of radius R = 1, the rigid body;
- material 2 is the block, the elastic body;
- in the grid file the gap between them is 0.01.

The domain in which we compute the solution is the unbounded region outside both bodies. This is set in the parameter file with `Unbounded domain = true`
([`parameters_bem_3.prm`, line 153](parameters_bem_3.prm#L153)).

## Boundary element settings

- Kernel: screened Poisson with kappa = 12
  ([lines 19-20](parameters_bem_3.prm#L19-L20)).
- phi = 1 on both bodies: both are Dirichlet boundaries
  ([line 165](parameters_bem_3.prm#L165)).

## Estimated distance

From the normal derivative dphi_dn we compute on every node of the mesh an estimate of the distance from that node to the closest obstacle in the direction normal to the surface. The method is chosen with `Gap estimate`
([`parameters_bem_3.prm`, line 193](parameters_bem_3.prm#L193)); this test uses `1d_approximation`. Between two parallel walls at distance g, with phi = 1 on both, `dphi_dn = kappa tanh(kappa g / 2)`, so

    g_est = (2 / kappa) artanh(dphi_dn / kappa).

The other methods are:
- `linear_extrapolation`: a second solve with the sphere moved back by 0.1 / kappa; the line through the two values of `dphi_dn` is extrapolated to zero. This is the distance along the motion, and costs one more solve.
- `curvature_correction`: the same formula corrected for the curvature of the cell (`GapModel`, [`gap_model.h`](../include/gap_model.h)):

      g_est = g_0 - cell_curv * ( cosh(kappa g_0)
          - kappa g_0 / sinh(kappa g_0) )
          / (2 kappa^2) ,
  where `g_0` is the 1d distance approximation and `cell_curv` is the curvature of the cell considered.

## What the run does

0. **Initial position.**
  The screened Poisson equation is solved with the bodies at their initial distance, 0.01. The mesh is refined on both bodies where the cells are larger than 1.5 times the local estimated gap, down to a cell diameter of 0.002, and the solve is repeated until no cell is refined ([lines 183-187](parameters_bem_3.prm#L183-L187)). The final mesh has 2708 cells. The smallest estimated gap of the vertices of the block gives the **first contact**: 0.0100333, where the exact gap is 0.0100153.

1. **Loop over the indentations**
  ([line 191](parameters_bem_3.prm#L191)). The sphere is pushed towards the block by the approach `delta` = first contact + indentation. With `Deformed configuration = false` ([line 197](parameters_bem_3.prm#L197)) nothing is solved again: the mesh, and the estimated gaps of step 0, stay the same for all the indentations ([`driver.cc`, line 2800](../source/driver.cc#L2800)).

  1. **Contact.**
    On the vertices of the block where

          g_est < delta

    the pressure solves the Signorini conditions ([`solve_contact_on_vertices`](../source/driver.cc#L1556)) with the gap `g_est - delta` and the Boussinesq compliance of an elastic half-space (E = 1, nu = 0.3, [lines 202-203](parameters_bem_3.prm#L202-L203)). The pressure is bilinear on every cell. The force and the contact radius follow from the pressure.
  2. **Comparison with Hertz** (next section).

## Comparison with Hertz

For a rigid sphere of radius R on an elastic half-space, with indentation d_i:

    force           F  = 4/3 E* sqrt(R) d_i^(3/2)
    contact radius  a  = sqrt(R d_i)
    peak pressure   p0 = 2 E* a / (pi R)

`plot_hertz.py` reads `result_contact_detection.txt` and writes `hertz_comparison.png` with the three quantities against Hertz, and prints the relative errors.

Results with the parameters of this folder (errors against Hertz):

| delta | indentation | cells | force | contact radius | peak pressure |
|---|---|---|---|---|---|
| 0.0125 | 0.0025 | 2708 | -0.0 % | +0.1 % | +0.7 % |
| 0.0150 | 0.005 | 2708 | -0.3 % | -0.9 % | +0.6 % |
| 0.0175 | 0.0075 | 2708 | -0.3 % | -0.1 % | +0.5 % |
| 0.0200 | 0.01 | 2708 | +0.0 % | +0.5 % | +0.4 % |
| 0.0225 | 0.0125 | 2708 | -0.1 % | -1.2 % | +0.4 % |
| 0.0250 | 0.015 | 2708 | -0.1 % | -2.1 % | +0.4 % |
| 0.0275 | 0.0175 | 2708 | -0.2 % | -0.9 % | +0.4 % |
| 0.0300 | 0.02 | 2708 | -0.4 % | -3.2 % | +0.4 % |
| 0.0325 | 0.0225 | 2708 | -0.4 % | -0.8 % | +0.5 % |
| 0.0350 | 0.025 | 2708 | -0.6 % | -2.0 % | +0.5 % |

The contact radius is computed from the area of the cells with a positive pressure, so it grows by one ring of cells at a time: this is why its error jumps from one indentation to the next.

`plot_pressure_profile.py` reads `result_contact_detection_<k>.csv` for the indentations 0.0025, 0.0125 and 0.025, and `meshResult.inp` for the size of the cells, and writes `pressure_profile.png`: the pressure along the x axis through the centre of the contact area, against Hertz's profile p0 sqrt(1 - r^2 / a^2) along the same line. The profile is made of the cells of the top face of the block crossed by this line, each drawn at the x of its centre; the pressure of a cell is the mean of the pressures of its vertices.

## How to run

    bash script.txt

The script compiles the code, copies the executable here, runs it on 8 processors (about 8 minutes), writes the output to `log.txt` and draws the figure. Almost all the time is spent in the solves of step 0; the Signorini problems of the indentations take a few seconds.

## Output files

- `log.txt`: the log of the run.
- `result_rigid_motion.txt`: the solution at each position of step 0.
- `result_contact_detection.txt`: for each case, approach, indentation, force, contact radius and peak pressure, with Hertz's values, and the number of cells of the mesh.
- `result_contact_detection_<k>.vtu`, collected in `result_contact_detection.pvd`: on the undeformed geometry, the displacement and the contact force at the vertices, and `dphi_dn`, the estimated distance, the pressure, the contact flag and the material_id on the cells. In ParaView, Warp By Vector with the displacement shows the deformed configuration.
- `result_contact_detection_<k>.csv`: the cells of both bodies near the contact.
- `hertz_comparison.png`: the figure of `plot_hertz.py`.
- `pressure_profile.png`: the figure of `plot_pressure_profile.py`.

## Other possible tests

- **Deformed configuration = true**
  ([line 197](parameters_bem_3.prm#L197)): for every indentation the mesh is refined with the gaps of the previous solve, the block is deformed by the Boussinesq displacement of the current pressure, the sphere is placed at the approach less the `Deformed safety gap` ([line 199](parameters_bem_3.prm#L199)), the problem is solved again, and Signorini is solved on the new estimated gaps. The mesh grows with the indentations, and the run takes about 20 minutes.
- **Gap refinement ratio**
  ([line 185](parameters_bem_3.prm#L185)): a smaller ratio gives smaller cells and a better estimate of the gaps, but a larger mesh. With ratio 3 the mesh has 977 cells and the run takes about 3 minutes; the errors are up to +1.6 % on the force and +1.7 to +2.8 % on the peak pressure, and the contact radius jumps between -5.4 % and +8.0 %.
- **Gap estimate**
  ([line 193](parameters_bem_3.prm#L193)): one of the three methods described in [Estimated distance](#estimated-distance).
- **Screened Kappa**
  ([line 20](parameters_bem_3.prm#L20)): the screening parameter sets the length scale 1 / kappa of the gap estimate. A larger kappa makes `dphi_dn` change more with small gaps, so the estimate is more sensitive to them; but cells farther than 1 / kappa are taken never to touch, so the gaps are seen over a shorter range.
- **Forces**
  ([line 192](parameters_bem_3.prm#L192)): it's possible to impose forces instead of indentations; the approach related to the imposed force is found by bisection.
- **Quasi-singular quadrature**
  ([lines 35-46](parameters_bem_3.prm#L35-L46)): the integrals over cells close to the collocation node can be computed with different rules. For collocation, `Quasi singular quadrature type` is `telles`, `sinh` or
  `subdivision`. For Galerkin there are `pair_subdivision`, `telles_telles` and `sinh_sinh`, with their own distance ratio, depth and order.
- **Collocation or Galerkin**
  ([line 21](parameters_bem_3.prm#L21)): `Boundary integral formulation` chooses the collocation or the Galerkin formulation of the boundary integral equation.
- **Solver settings**:
  `Solution method` ([line 22](parameters_bem_3.prm#L22)) assembles the dense matrices (`Direct`) or uses the fast multipole method (`FMA`, with the parameters of `subsection BEMFMA<3>`, [lines 3-14](parameters_bem_3.prm#L3-L14));

  `Linear solver` and `Preconditioner` ([lines 23-24](parameters_bem_3.prm#L23-L24)) choose the iterative or direct solver and its preconditioner;

  `subsection Solver` ([lines 58-64](parameters_bem_3.prm#L58-L64)) sets the tolerance and the maximum number of iterations.
