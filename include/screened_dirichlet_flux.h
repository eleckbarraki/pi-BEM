#ifndef SCREENED_DIRICHLET_FLUX_H
#define SCREENED_DIRICHLET_FLUX_H

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/lac/vector.h>

#include "laplace_fmm.h"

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
 * Without fmm the matrix is dense: n_dofs^2 doubles on every process, and an
 * assembly that grows with the square of the cells, for a few thousand cells.
 * With fmm, the parameters of the expansions but for kappa, it is a
 * GalerkinFMMOperator: the same integrals on the near pairs, the same rule
 * by the fast multipole method on the others, and its overlapping patches as
 * the preconditioner; memory and work grow with the cells. The work is split
 * over the processes, each of which gets the whole flux. The subdomains of
 * the cells are changed and put back. Collective.
 *
 * relevant, if given, marks the cells near to where the field is wanted: the
 * integrals between large others are less accurate.
 *
 * iterations, if given, receives those of the conjugate gradients.
 */
Vector<double>
screened_dirichlet_flux(const Mapping<2, 3>    &mapping,
                        const DoFHandler<2, 3> &dof_handler,
                        const Function<3>      &trace,
                        const double            kappa,
                        const bool              exterior         = false,
                        const unsigned int      quadrature_order = 4,
                        const MPI_Comm          comm = MPI_COMM_WORLD,
                        const LaplaceFMM::AdditionalData *fmm = nullptr,
                        unsigned int *iterations              = nullptr,
                        const std::vector<bool> &relevant     = {});

#endif
