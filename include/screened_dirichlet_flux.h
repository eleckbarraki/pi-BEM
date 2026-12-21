#ifndef SCREENED_DIRICHLET_FLUX_H
#define SCREENED_DIRICHLET_FLUX_H

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/lac/vector.h>

using namespace dealii;

/**
 * The flux dphi/dn on a closed surface of the solution of
 * (-Delta + kappa^2) phi = 0 with phi = trace on the surface, in the region
 * it encloses or, exterior, in the unbounded one outside, where phi decays:
 * the datum that ObstacleDistance needs besides the trace, with n the
 * normals of the mesh, whatever their orientation.
 *
 * The flux q solves the Galerkin form of the boundary integral equation
 *
 *   V q = (K + sigma / 2) phi,
 *
 * V and K the single and double layer of the screened kernel and sigma = +1
 * when the normals point out of the region of phi, -1 otherwise
 * (ObstacleDistance::orientation). V is symmetric and positive definite for
 * every kappa > 0, in the exterior as well, where no resonance exists. The
 * flux jumps at the edges of a polyhedron, so dof_handler should be
 * discontinuous (FE_DGQ); with a continuous one, it must have no hanging
 * nodes.
 *
 * The matrix is dense: n_dofs^2 doubles, and an assembly that grows with
 * the square of the cells. It is meant for the few thousand cells of a body
 * in contact, outside of the solver of BEMProblem. The assembly and the
 * products are split over the processes, each of which holds the matrix and
 * gets the whole flux. Collective.
 */
Vector<double>
screened_dirichlet_flux(const Mapping<2, 3>    &mapping,
                        const DoFHandler<2, 3> &dof_handler,
                        const Function<3>      &trace,
                        const double            kappa,
                        const bool              exterior         = false,
                        const unsigned int      quadrature_order = 4,
                        const MPI_Comm          comm = MPI_COMM_WORLD);

#endif
