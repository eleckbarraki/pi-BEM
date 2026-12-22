#ifndef SCREENED_GAP_H
#define SCREENED_GAP_H

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/tria.h>

#include <deal.II/numerics/rtree.h>

#include <memory>
#include <vector>

#include "deformed_surface.h"
#include "laplace_fmm.h"
#include "obstacle_distance.h"

using namespace dealii;

/**
 * The gap to a body from the screened field around it, without searching its
 * mesh: phi, the solution of (-Delta + kappa^2) phi = 0 outside of the body
 * with phi = 1 on it, and d = -log(phi) / kappa.
 *
 * The body is the level set d = 0. From a point x the Newton step
 * y - d(y) grad d / |grad d|^2 leads near to it, and is repeated from a point
 * y a tenth of the way from there to x: with y on the segment, a fixed point
 * z of the step is the foot of the normal of the level set through x, so
 * that |x - z| is the distance and (x - z) / |x - z| the normal. The error of
 * the linearisation falls with the square of the distance of y from the
 * body, whatever kappa. The points y stay outside, where phi is smooth.
 *
 * The quotient d / a with the slope a = q / kappa of the field on the body
 * (ObstacleDistance::boundary_slopes) is the first order of the same gap: it
 * is as good where the body is smooth, but at a sharp edge the flux q is
 * singular, like r^(-1/3) for a right angle, and the quotient wrong by tens
 * of percent up to a distance from the edge comparable with the gap or with
 * 1 / kappa.
 *
 * There the discrete flux has to resolve the singularity, or phi = 1 is not
 * met: the field has its own copy of the mesh of the body, whose cells along
 * the sharp edges are refined edge_refinements times, only within reach of
 * the points where the gap is wanted. The mesh of the body itself is as it
 * was.
 */
class ScreenedGap
{
public:
  struct AdditionalData
  {
    /// Levels of the cells along the sharp edges below those of the body.
    unsigned int edge_refinements = 3;
    /// The Newton steps, from the second one a tenth of the gap away.
    unsigned int steps = 2;
    /// The multipole method for the flux and the field, or neither.
    bool                       use_fmm = true;
    LaplaceFMM::AdditionalData fmm;

    AdditionalData()
    {
      fmm.order = 12;
    }
  };

  /// The field around the closed surface body, the gaps wanted within reach
  /// of it from points like the given ones. The mapping is of the degree
  /// mapping_degree on the manifolds of the mesh. With deformed, built on
  /// body, the field is that around the deformed surface: the refined mesh
  /// is moved. Collective, as all here.
  ScreenedGap(const Triangulation<2, 3>   &body,
              const unsigned int           mapping_degree,
              const double                 kappa,
              const std::vector<Point<3>> &points,
              const double                 reach,
              const MPI_Comm               comm = MPI_COMM_WORLD,
              const AdditionalData        &data = AdditionalData(),
              const DeformedSurface       *deformed = nullptr);

  struct Gap
  {
    /// Infinite beyond reach, and inside of the body.
    double       distance;
    Point<3>     foot;
    Tensor<1, 3> normal;
  };

  /// The gaps from the points, on every process.
  std::vector<Gap>
  evaluate(const std::vector<Point<3>> &points) const;

  const ObstacleDistance &
  field() const
  {
    return *distance;
  }

  /// The cells of the mesh of the field, and the iterations for its flux.
  unsigned int
  n_cells() const
  {
    return triangulation.n_active_cells();
  }

  unsigned int
  flux_iterations() const
  {
    return iterations;
  }

private:
  /// The boxes of the cells, widened by the bulge of curved ones.
  using Tree = decltype(pack_rtree(std::vector<BoundingBox<3>>()));

  const double       kappa, reach;
  const unsigned int steps;
  Tree               tree;
  Triangulation<2, 3>               triangulation;
  std::unique_ptr<MappingQ<2, 3>>   mapping;
  const FE_DGQ<2, 3>                fe;
  DoFHandler<2, 3>                  dof_handler;
  std::unique_ptr<ObstacleDistance> distance;
  unsigned int                      iterations = 0;
};

#endif
