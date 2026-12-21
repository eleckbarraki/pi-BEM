# contact-BEM: Boundary Element Methods for Contact Problems

<!-- TODO: build badge of the new repository, for example
[![Build Status](https://github.com/eleckbarraki/contact-BEM/actions/workflows/tests.yml/badge.svg)](https://github.com/eleckbarraki/contact-BEM/actions/workflows/tests.yml)
-->

<!-- Copyright (C) 2025 -- 2026 by TODO: authors, for example Irene Nesi and Gabriel Cassese -->

contact-BEM is based on [pi-BEM](https://github.com/mathLab/pi-BEM),
Copyright (C) 2015 -- 2019 by Nicola Giuliani, Andrea Mola and Luca Heltai
(Scuola Internazionale Superiore di Studi Avanzati).

contact-BEM is a parallel solver for contact problems between elastic and rigid
bodies through Boundary Element Methods. It extends pi-BEM, a parallel BEM
solver for the Laplace equation, with Galerkin and collocation formulations, a
fast multipole method for the Laplace, screened Poisson (Yukawa) and Helmholtz
kernels, and the tools needed to detect and resolve the contact between
surfaces. The software is written in C++ on top of the
[deal.II](https://github.com/dealii/dealii) library for finite element
handling, the [METIS](http://glaros.dtc.umn.edu/gkhome/metis/metis/download)
project and the [Trilinos](https://trilinos.org/) library for automatic
workload balance, and [OpenCASCADE](https://www.opencascade.com/) for CAD
integration.

## Provided features

### Contact

- Distance between a body and an obstacle, computed with the BEM potential and with the closest point on the obstacle's cells.
- Contact detection: estimate of the gap from the normal derivative of the potential, with a choice of gap estimate (`linear_extrapolation`, `1d_approximation`, `curvature_correction`).
- Contact between an elastic half space and a rigid body, with Signorini conditions and the Boussinesq solution.
- Kelvin solution of linear elasticity in collocation.
- Refinement of the mesh where the gap between the bodies is small.
- Rigid motion of one body towards the other, and comparison with the Hertz solution.
- Output for ParaView: displacements and contact forces as vector fields on the nodes, so that the deformed configuration can be shown with Warp By Vector.

### Boundary element methods

- Collocation and Galerkin formulations, for Dirichlet, Neumann, mixed and Robin boundary conditions.
- Laplace, screened Poisson (Yukawa) and Helmholtz kernels, with real and complex potentials.
- Fast multipole method for all three kernels, with an adaptive octree and MPI parallelisation.
- Free coefficient of the collocation method from the geometric solid angle (Mantic's formula) or from the row sums of the double layer matrix, in 2D and 3D.
- Quadrature of singular and nearly singular integrals (Telles and adaptive near-field quadrature).
- Lagrangian finite elements of arbitrary order, continuous or discontinuous.
- Integration of CAD geometries through OpenCASCADE.
- Distributed (MPI) and shared memory (Intel Threading Building Blocks) parallelisation.
- Recovery of the potential, of its normal derivative and of the full gradient of the potential.
- Extensive tuning through a parameter file.

## Code structure

The classes inherited from pi-BEM handle a complete BEM simulation:

- **Driver** organises the simulation. It calls the other classes and runs the contact studies (gap refinement, contact detection, rigid motion).
- **ComputationalDomain** reads the geometry from a file, handles the domain decomposition with METIS and the CAD description of the surfaces.
- **BoundaryConditions** reads the boundary conditions for the potential and its normal derivative, fills the vectors of the unknowns and computes the errors against the exact solutions.
- **BEMProblem** is the core of the BEM simulation. It builds the boundary element space, assembles the system in collocation or Galerkin form, computes the free coefficients and solves the system with a preconditioned parallel GMRES solver.
- **BEMFMA** and the FMM operators perform the matrix-vector products with the fast multipole method.

The contact is handled by:

- **ObstacleDistance** and the closest point on a cell, for the distance between the bodies;
- **HalfSpaceContact**, for the contact with an elastic half space;
- **KelvinCollocation**, for linear elasticity with the Kelvin solution;
- **SurfacePotentialEvaluator** and the gap model, for the estimate of the gap from the BEM solution.

<!-- TODO: check this list against the final layout of source/ and include/. -->

## Install procedure

contact-BEM needs the same libraries as pi-BEM: deal.II, compiled with MPI,
TBB, METIS, Trilinos and OpenCASCADE. The
[pi-BEM README](https://github.com/mathLab/pi-BEM#readme) describes in detail
how to install them from scratch; here we summarise the options.

### Using CANDI

[CANDI](https://github.com/koecher/candi), developed by Uwe Köcher, installs
deal.II and all the needed libraries automatically.

### Using spack

Follow the [instructions](https://github.com/dealii/dealii/wiki/deal.II-in-Spack)
to install `dealii@develop` with spack.

### Using Docker

Install Docker following its [instructions](https://docs.docker.com/engine/installation/),
then run

```
docker run -v `pwd`:/pwd_to_your_own_directory/ -i -t dealii/dealii:v9.8.0-resolute-r1-arm64 bash
```

to obtain a shell with deal.II and all its dependencies, where you can compile
contact-BEM as described below.

### From scratch

Install MPI, TBB, METIS, Trilinos and OpenCASCADE, then deal.II with all of
them enabled, following the deal.II
[instructions](https://www.dealii.org/developer/readme.html). The
[pi-BEM README](https://github.com/mathLab/pi-BEM#readme) gives an example of
configuration for Trilinos.

### Compiling contact-BEM

Clone the repository and compile it:

```
git clone https://github.com/eleckbarraki/contact-BEM.git
cd contact-BEM
mkdir build
cd build
cmake ../
make -j4
```

This builds the executables `bem_fma_2d` and `bem_fma_3d`, for two and three
dimensional problems, and their debug versions `bem_fma_2d.g` and
`bem_fma_3d.g`. If deal.II is not found automatically, pass its path to cmake
with `-DDEAL_II_DIR=/path/to/deal.II`.

## Running a simulation

Each simulation reads its settings from a parameter file,
`parameters_bem_2.prm` in 2D and `parameters_bem_3.prm` in 3D, in the folder
where the executable is launched. If the file does not exist, a first run
writes one with the default values:

```
mpirun -np 1 bem_fma_3d
```

The `RUN*` folders contain the parameter files and the plotting scripts of the
studies done with the code:

<!-- TODO: one line for each folder, to be checked. -->
- `RUN`: contact detection between a sphere and a block.
- `RUN_contact_detection`: contact detection study and comparison with Hertz.
- `RUN_sphere`: studies on a single sphere.
- `RUN_sphere_block_gap`: refinement of the gap between a sphere and a block.
- `RUN_REGRESSION`: the regression test suite.

The outputs of the simulations (`.vtu`, `.csv` and the other generated files)
are not tracked by git.

The documentation in [docs](docs) describes the parameters in more detail:

- [docs/settings.md](docs/settings.md): the main settings of the parameter file;
- [docs/complex-robin.md](docs/complex-robin.md): multiple and complex potentials, Robin conditions and the screened and Helmholtz kernels.

## Regression tests

The folder `RUN_REGRESSION` contains a suite of short simulations (collocation,
Galerkin, FMM and contact) and the reference values of their results, in
`reference.json`. To run the suite, after compiling the code:

```
cd RUN_REGRESSION
python3 run_regression.py
```

The script compares the right-hand sides with a tolerance of 1e-12 and the
errors with a tolerance of 1e-5. To update the reference values of some cases
after an intended change of the results, use `--update` with the names of the
cases.

<!-- TODO: check the exact options of run_regression.py. -->

The tests inherited from pi-BEM can still be run from the build folder with
`ctest`.

# Notice to developers

Before making a pull request, please run the script

```
./scripts/indent
```

from the base directory of the project, so that no random white space changes
are added to the repository. The script requires `clang-format` version 16.0.6.

# Cite this work

contact-BEM is based on pi-BEM. If you use this software, please cite:

```
@article{GiulianiMolaHeltai2018,
  doi = {10.1016/j.advengsoft.2018.03.008},
  url = {https://doi.org/10.1016/j.advengsoft.2018.03.008},
  year  = {2018},
  month = {jul},
  publisher = {Elsevier {BV}},
  volume = {121},
  pages = {39--58},
  author = {Nicola Giuliani and Andrea Mola and Luca Heltai},
  title = {$\uppi$ - {BEM} : A flexible parallel implementation for adaptive,  geometry aware,  and high order boundary element methods},
  journal = {Advances in Engineering Software}
  }
```

<!-- TODO: add the reference of the contact-BEM work when it is published. -->

# Licence

contact-BEM, like pi-BEM, is distributed under the GNU Lesser General Public
License, version 2.1. Please see the file [LICENSE](LICENSE) for details.
