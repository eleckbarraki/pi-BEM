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
 * The body is the level set d = 0, and the gap of x the smallest distance
 * |x - z| from its points z. From x the Newton step
 * y - d(y) grad d / |grad d|^2 leads near to the body, and is repeated from
 * a tenth of the height above the foot found, down to a thousandth of the
 * gap, until the foot stays. There grad d is the normal n of the body, and
 * the foot moves by the part of x - z along the surface, is brought back to
 * it by the same steps, and is kept if it is closer to x: otherwise a quarter
 * of the way. On a smooth face one move is enough. The points y stay outside,
 * where phi is smooth; in the body the integrals give zero but for their
 * error, and a reading that is larger than the height allows is taken as one
 * from there.
 *
 * Close to a sharp edge this fails: the level sets are round at the height of
 * the distance from the edge, d grows beyond it like r^(2/3) for a right
 * angle, and the discrete field does not resolve the last cells. The level
 * set d = 0 itself is good, to some thousandths of a cell, from a few cells
 * on. There the faces around the foot are measured, on two ways on each that
 * lead away from the others: three feet, at three, six and nine cells, and
 * the parabola through them, give the tangent plane of the face at the edge.
 * The closest point is that of the intersection of the half-spaces behind
 * these planes, and lies on a face, on the edge or at the corner. A first
 * pass, over four ways around the foot, finds the faces; the next ones start
 * from the foot of the one before until it stays. A last reading over it
 * confirms it, and on a face, two cells or more from the edge, gives the foot
 * itself. Where this fails the search above is left: along an edge into the
 * body, that is never closest, and on faces narrower than some ten cells of
 * the field.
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
 * was. The gaps close to the edge are wrong by some hundredths of the size of
 * those cells, whatever the gap: a gap smaller than a cell has a normal as
 * wrong as that error is large against it.
 */
class ScreenedGap
{
public:
  struct AdditionalData
  {
    /// Levels of the cells along the sharp edges below those of the body.
    unsigned int edge_refinements = 3;
    /// At most so many readings of the field for a point.
    unsigned int steps = 32;
    /// The field in the region enclosed by the surface, a cavity, and not
    /// outside of it.
    bool interior = false;
    /// The multipole method for the flux and the field, or neither; fmm for
    /// the flux.
    bool                       use_fmm = true;
    LaplaceFMM::AdditionalData fmm;
    /// The order of the expansions for the field. Their truncation goes into
    /// the gaps as it is, at a few points ten times the mean, and there small
    /// cells turn it into pressures; that of the flux is smoothed. Every two
    /// orders gain a factor of four or more.
    unsigned int evaluation_order = 16;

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

  /// The gaps from the points, on every process. With the normals facing of
  /// the surface on which the points lie, infinite where it does not face the
  /// body, which saves the search beyond the edges.
  std::vector<Gap>
  evaluate(const std::vector<Point<3>>     &points,
           const std::vector<Tensor<1, 3>> &facing = {}) const;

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

  /// The values at the points, by the cheaper of the two ways.
  std::vector<ObstacleDistance::Value>
  read(const std::vector<Point<3>> &x) const;

  /// The gaps of the points close to a sharp edge, from the tangent planes
  /// of the faces around it; given their first feet, and with whether each
  /// was found.
  void
  search_edges(const std::vector<Point<3>> &points,
               std::vector<Gap>            &gaps,
               std::vector<bool>           &found) const;

  const double       kappa, reach;
  const unsigned int steps;
  const MPI_Comm     comm;
  Tree               tree;
  /// The boxes of the cells at the sharp edges, with their sizes.
  using EdgeTree = decltype(
    pack_rtree(std::vector<std::pair<BoundingBox<3>, double>>()));
  EdgeTree edge_tree;
  Triangulation<2, 3>               triangulation;
  std::unique_ptr<MappingQ<2, 3>>   mapping;
  const FE_DGQ<2, 3>                fe;
  DoFHandler<2, 3>                  dof_handler;
  /// The field by the multipole method, and by sums over all cells.
  std::unique_ptr<ObstacleDistance> distance, direct;
  unsigned int                      iterations = 0;
};

#endif
