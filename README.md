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

## Install Procedure using CANDI

To install from scratch all the needed library you can look to the automatic installation procedure provided by [CANDI](https://github.com/koecher/candi) developed Uwe Köcher.

## Install Procedure using spack

Just follow the [instructions](https://github.com/dealii/dealii/wiki/deal.II-in-Spack) to install dealii@develop using spack.

## Install Procedure using Docker

We provide the possibility of using Docker as a tool to provide a fully operational environment for our library. To use such tool you need to install Docker following the [instructions](https://docs.docker.com/engine/installation/) provided by its authors. Then you can execute the following command line instruction

```
docker run -v `pwd`:/pwd_to_your_own_directory/ -i -t dealii/dealii:v9.8.0-resolute-r1-arm64 bash
```

to retrieve the environment. In such a shell you can easily compile the contact-BEM library following its own instructions.

## Install Procedure from scratch

In order to successfully compile the code you need

- to install the Trilinos and Metis wrappers of the library, see the official [instructions](https://www.dealii.org/developer/readme.html)
- to install the [deal.II](https://github.com/dealii/dealii) library allowing both for multiprocessors and multithreaded environment.

### deal.II Installation procedure

Follow the detailed [instruction](https://www.dealii.org/developer/readme.html) to install deal with METIS and Trilinos wrappers. We highlight that in order to fully exploit contact-BEM you need to properly install the following additional packages: MPI, TBB, METIS, TRILINOS ans OPENCASCADE. For more detailed instruction you can look to the the deal.ii install procedures. In the following we provide an example of the installation of all the proper packages.

### OpenCASCADE Installation procedure

- Download the latest version at [OpenCASCADE](https://github.com/tpaviot/oce)
- Follow the instructions

### METIS-PARMETIS Installation procedure

- Download the latest version at [METIS](http://glaros.dtc.umn.edu/gkhome/metis/metis/download)
- Follow the [instructions](http://glaros.dtc.umn.edu/gkhome/metis/metis/download) for the correct installation of the package

### Trilinos Installation procedure

- Download the latest version at [Trilinos](https://trilinos.github.io/download.html)
- This is a possible configuration file

   ```
  cmake -D Trilinos_ENABLE_OPTIONAL_PACKAGES:BOOL=ON \
  -D Trilinos_ENABLE_ALL_PACKAGES:BOOL=ON \
  -D CMAKE_CXX_FLAGS:STRING="-O3" \
  -D CMAKE_C_FLAGS:STRING="-O3" \
  -D CMAKE_VERBOSE_MAKEFILE:BOOL=FALSE \
  -D Trilinos_VERBOSE_CONFIGURE:BOOL=FALSE \
  -D TPL_ENABLE_MPI:BOOL=ON \
  -D CMAKE_BUILD_TYPE:STRING=RELEASE \
  -D Trilinos_ENABLE_Fortran:BOOL=ON \
  -D BLAS_LIBRARY_NAMES:STRING="blas" \
  -D BLAS_LIBRARY_DIRS:PATH=/usr/lib/libblas/ \
  -D TPL_BLAS_LIBRARIES:PATH=/usr/lib/libblas/ \
  -D Trilinos_WARNINGS_AS_ERRORS_FLAGS:STRING="" \
  -D CMAKE_INSTALL_PREFIX:PATH=/usr/local/ \
  -D BUILD_SHARED_LIBS:BOOL=ON ../
  
  make install
   ```

- If some packages create conflicts, they can be disabled as seen on the Trilinos webpage.

### contact-BEM Installation procedure

Then you can clone the repository and compile it

```
git clone https://github.com/eleckbarraki/contact-BEM.git
cd contact-BEM
mkdir build
cd build
cmake ../
make -j4
```

After you have compiled your application, you can run

```
make test
```

or

```
ctest
```

to start the testsuite.

Take a look at
<https://www.dealii.org/developer/developers/testsuite.html> for more
information on how to create tests and add categories of tests.

If you want you can run a preliminary execution in the build library typing

```
mpirun -np 1 bem_fma_2d
```

this will automatically generate the parameter file for the bi-dimensional run while

```
mpirun -np 1 bem_fma_3d
```

will create a proper parameter file for a 3 dimensional simulation.

## Running a simulation

Each simulation reads its settings from a parameter file,
`parameters_bem_2.prm` in 2D and `parameters_bem_3.prm` in 3D, in the folder
where the executable is launched. If the file does not exist, a first run
writes one with the default values:

```
mpirun -np 1 bem_fma_3d
```

The `RUN*` folders contain the parameter files and the scripts of the
studies done with the code. Git keeps four of them:

- [`RUN`](RUN): contact detection between a sphere and a block, with the
  parameter file and the script that runs it.
- [`RUN_master_slave_contact`](RUN_master_slave_contact): frictionless
  contact between a rigid sphere and an elastic block, compared with Hertz.
  The screened Poisson equation is solved once on the block alone, and the
  gap is the distance d_kappa = -ln(phi) / kappa at the points of the sphere.
- [`RUN_unbiased_contact`](RUN_unbiased_contact): the same test, with
  phi = 1 on both bodies. The screened Poisson equation is solved once, the
  gap of every node is estimated from dphi_dn, and the Signorini problem is
  solved on the vertices of the block.
- [`RUN_REGRESSION`](RUN_REGRESSION): the regression test suite.

In `RUN` git keeps only the parameter file, the scripts and a CAD file. In
`RUN_master_slave_contact` and `RUN_unbiased_contact` it also keeps the README
and the results of the run (logs, tables, `.csv` files and figures), so that
the plots can be drawn again without running the simulations; the `.vtu`
files and the executables are not kept. Each of these two folders has a
README that describes the test, its parameters and its results.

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
