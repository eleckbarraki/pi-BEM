#ifndef OBSTACLE_DISTANCE_H
#define OBSTACLE_DISTANCE_H

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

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
 * by the obstacle mesh, or in the one outside of it, and phi = 1 on the
 * mesh, the approximate distance is
 *
 *   d_kappa(x) = -log(phi(x)) / kappa,
 *
 * exact for a half-space, tending to the distance as kappa grows, and
 * otherwise biased by curvature and by the other parts of the boundary on
 * the scale 1/kappa (Cassese, Screened-Poisson distance approximation and
 * elastic contact, 2026, sections 2 and 5). Its gradient,
 * grad d_kappa = -grad phi / (kappa phi), has unit length up to the same
 * bias (the eikonal identity, eq. 2.5) and points away from the obstacle:
 * the contact normal of Strategy B (section 16.2).
 *
 * phi is evaluated through the representation formula of the boundary
 * element solution, the trace phi and the flux q = dphi/dn on the mesh:
 *
 *   phi(x) = sigma (V q (x) - D phi (x)),
 *
 * V and D the single and double layer of the screened kernel and sigma the
 * orientation of the mesh normals, +1 when they point out of the region of
 * phi. That region is the one the mesh encloses (the inside of the box of
 * the sphere-box grids), or with AdditionalData::exterior the unbounded one
 * around it (the obstacle is the enclosed body); the points must lie in it.
 * The flux is that of the same region (BEMProblem, or
 * screened_dirichlet_flux()). The layers are integrated either
 *
 * - directly, every cell for every point, by SurfacePotentialEvaluator:
 *   tensor Gauss rules on far panels, and on near panels Duffy rules about
 *   the closest point with a sinh map in the distance, so points much
 *   closer to the mesh than a cell are as accurate as far ones; or
 * - by the fast multipole method (LaplaceFMM, screened kernel) on six by
 *   six Gauss points of every cell, the points to evaluate added to its
 *   tree as targets; for each point, the cells within two diameters, where
 *   six points no longer suffice, are taken out of the sum and integrated
 *   as in the direct way.
 *
 * The gradient of phi is integrated with it in both ways: in the direct
 * one from the gradients of the kernels, in the multipole one from the
 * gradients of the local expansions (LaplaceFMM::evaluate_with_gradient)
 * and, on the near cells, of the kernels.
 *
 * The evaluator is built once from a solution and queried at any points:
 * moving the other body rigidly needs no new solve.
 */
class ObstacleDistance
{
public:
  struct AdditionalData
  {
    /// Gauss points in each direction of the Duffy rules near a point; 0:
    /// adaptive, by panel (SurfacePotentialEvaluator::near_quadrature_order).
    unsigned int duffy_order = 0;
    /// Panels closer than this many diameters use the near rules.
    double near_ratio = 0.5;
    /// Integrate the far field by the fast multipole method.
    bool use_fmm = false;
    /// Truncation order of the multipole expansions.
    unsigned int fmm_order = 10;
    /// phi lives outside of the closed mesh instead of inside.
    bool exterior = false;
  };

  /// The trace and the flux are coefficients on dof_handler, every entry
  /// present on every process. Collective.
  ObstacleDistance(const Mapping<2, 3>    &mapping,
                   const DoFHandler<2, 3> &dof_handler,
                   const unsigned int      geometry_degree,
                   const Vector<double>   &trace,
                   const Vector<double>   &flux,
                   const double            kappa,
                   const MPI_Comm          comm,
                   const AdditionalData   &data);

  struct Value
  {
    /// phi(x)
    double potential = 0;
    /// -log(phi(x)) / kappa, infinite where phi <= 0
    double distance = 0;
    /// grad d_kappa, with gradients only; zero where phi <= 0
    Tensor<1, 3> distance_gradient;
  };

  /// phi and d_kappa at the points, and with_gradient grad d_kappa, the
  /// points dealt out to the processes; every process gets all values.
  /// Collective.
  std::vector<Value>
  evaluate(const std::vector<Point<3>> &points,
           const bool                   with_gradient = false) const;

  /// The boundary slope a(y) = q(y) / kappa of the field at points y of the
  /// obstacle, q the computed flux out of the region: the factor of the
  /// matched gap d_kappa(x) / a(pi(x)) of the report (proposition 11.11),
  /// pi(x) the closest point. Not collective: every process holds the flux.
  std::vector<double>
  boundary_slopes(const std::vector<Point<3>> &points) const;

  /// The point of the obstacle mesh closest to x, with the normal of the
  /// mesh turned into the region of phi, away from the obstacle. Not
  /// collective; from several threads at once.
  SurfacePotentialEvaluator::ClosestPoint
  closest_point(const Point<3> &x) const;

  /// The same on one cell of the mesh, given by its active index.
  SurfacePotentialEvaluator::ClosestPoint
  closest_point(const Point<3> &x, const unsigned int cell) const;

  /// The number of cells of the obstacle mesh.
  unsigned int
  n_cells() const
  {
    return cell_iterators.size();
  }

  /// The orientation sigma of the mesh normals: +1 out of the region of phi.
  double
  orientation() const
  {
    return sigma;
  }

private:
  /// phi at the points, directly or by the multipole method.
  std::vector<double>
  potentials(const std::vector<Point<3>> &points,
             std::vector<Tensor<1, 3>>   *gradients = nullptr) const;

  /// The cells within two diameters of x (the near list of the multipole
  /// way), from the buckets of their centres.
  std::vector<unsigned int>
  near_cells(const Point<3> &x) const;

  const Mapping<2, 3>                                &mapping;
  std::vector<DoFHandler<2, 3>::active_cell_iterator> cell_iterators;
  const Vector<double>                                trace;
  const Vector<double>                                flux;
  const double                                        kappa;
  const MPI_Comm                                      comm;
  const AdditionalData                                data;
  double                                              sigma = 1;
  std::unique_ptr<SurfacePotentialEvaluator>          evaluator;

  /// The multipole way: the Gauss points of the cells with their charges
  /// w q / 4 pi and dipoles -w phi n / 4 pi, the first source of each cell,
  /// and the centres, radii and diameters of the cells in buckets.
  std::vector<Point<3>>                  sources;
  std::vector<double>                    charges;
  std::vector<Tensor<1, 3>>              dipoles;
  std::vector<unsigned int>              first_source;
  std::vector<Point<3>>                  centres;
  std::vector<double>                    radii, diameters;
  double                                 bucket_size = 0;
  Point<3>                               bucket_origin;
  std::array<int, 3>                     n_buckets{{1, 1, 1}};
  std::vector<std::vector<unsigned int>> buckets;
};

#endif
