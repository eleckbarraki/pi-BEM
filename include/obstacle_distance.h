#ifndef OBSTACLE_DISTANCE_H
#define OBSTACLE_DISTANCE_H

#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/lac/vector.h>

#include <mpi.h>

#include <memory>
#include <vector>

#include "surface_potential_evaluator.h"

using namespace dealii;

/**
 * The distance to a rigid obstacle through the screened Poisson equation.
 *
 * With phi the solution of (-Delta + kappa^2) phi = 0 in the region bounded
 * by the obstacle mesh and phi = 1 on the mesh, the approximate distance is
 *
 *   d_kappa(x) = -log(phi(x)) / kappa,
 *
 * exact for a half-space, tending to the distance as kappa grows, and
 * otherwise biased by curvature and by the other parts of the boundary on
 * the scale 1/kappa (Cassese, Screened-Poisson distance approximation and
 * elastic contact, 2026, sections 2 and 5).
 *
 * phi is evaluated through the representation formula of the boundary
 * element solution, the trace phi and the flux q = dphi/dn on the mesh:
 *
 *   phi(x) = sigma (V q (x) - D phi (x)),
 *
 * V and D the single and double layer of the screened kernel and sigma the
 * orientation of the mesh normals, +1 when they point out of the region
 * they enclose. The points must lie in that region (inside the box of the
 * sphere-box grids). The layers come from SurfacePotentialEvaluator: tensor
 * Gauss rules on far panels, and on near panels Duffy rules about the
 * closest point with a sinh map in the distance, so points much closer to
 * the mesh than a cell are evaluated as accurately as far ones.
 *
 * The evaluator is built once from a solution and queried at any points:
 * moving the other body rigidly needs no new solve.
 */
class ObstacleDistance
{
public:
  /// The trace and the flux are coefficients on dof_handler, every entry
  /// present on every process. Collective.
  ObstacleDistance(const Mapping<2, 3>    &mapping,
                   const DoFHandler<2, 3> &dof_handler,
                   const unsigned int      geometry_degree,
                   const Vector<double>   &trace,
                   const Vector<double>   &flux,
                   const double            kappa,
                   const MPI_Comm          comm,
                   const unsigned int      duffy_order = 12,
                   const double            near_ratio  = 0.5);

  struct Value
  {
    /// phi(x)
    double potential = 0;
    /// -log(phi(x)) / kappa, infinite where phi <= 0
    double distance = 0;
  };

  /// phi and d_kappa at the points, the points dealt out to the processes;
  /// every process gets all values. Collective.
  std::vector<Value>
  evaluate(const std::vector<Point<3>> &points) const;

  /// The orientation sigma of the mesh normals.
  double
  orientation() const
  {
    return sigma;
  }

private:
  const Vector<double>                       trace;
  const Vector<double>                       flux;
  const double                               kappa;
  const MPI_Comm                             comm;
  double                                     sigma = 1;
  std::unique_ptr<SurfacePotentialEvaluator> evaluator;
};

#endif
