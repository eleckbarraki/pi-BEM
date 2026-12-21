#ifndef SURFACE_POTENTIAL_EVALUATOR_H
#define SURFACE_POTENTIAL_EVALUATOR_H

#include <deal.II/base/function.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/thread_local_storage.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/lac/vector.h>

#include <deal.II/numerics/rtree.h>

#include <array>
#include <atomic>
#include <limits>
#include <memory>
#include <vector>

#include "projected_mapping.h"

using namespace dealii;

/**
 * Layer potentials evaluated at points of the boundary itself.
 *
 * The Galerkin form of the gradient representation needs, at quadrature
 * points in the interior and on the edges of every cell, the values
 *
 *   V lambda (x)   = int G(x,y) lambda(y)
 *   R phi (x)      = int dG0/dn_y (x,y) (E(r) phi(y) - phi(x))
 *   K' lambda (x)  = int dG/dn_x (x,y) lambda(y)
 *   V a (x)        = int G(x,y) a(y),        a = n x grad phi,
 *   V (n phi) (x)  = int G(x,y) n_y phi(y),
 *
 * with G = exp(-kappa r) / (4 pi r) the kernel of -Delta + kappa^2, G0 the
 * Laplace kernel and E(r) = (1 + kappa r) exp(-kappa r). For kappa = 0 all
 * of them are the Laplace potentials; R phi is (1/2 I + K) phi at smooth
 * points in either case.
 *
 * all of them weakly singular on a piecewise smooth surface. Panels far from
 * the point use a tensor Gauss rule whose order follows the separation.
 * Panels that contain the point, or come close to it, use a Duffy rule on a
 * box around the closest point of the panel: the box is cut into triangles
 * with their apex there, the collapsing map cancels the 1/r singularity, and
 * when the point is off the panel a sinh map in the radial variable resolves
 * the near singularity. The rest of the panel is subdivided until every
 * piece is well separated.
 *
 * Near and singular panels need the geometry at arbitrary reference points.
 * Rather than building an FEValues object for each of them, the map of every
 * cell is recovered once as the tensor Lagrange polynomial through the
 * mapping evaluated at Gauss-Lobatto nodes. For a polynomial mapping of the
 * given degree this reproduces the map exactly; the reproduction is checked
 * against FEValues at the far-field points.
 *
 * evaluate() and geometry() may be called from several threads at once:
 * each thread works in scratch space of its own. set_gradients() may not be
 * called while they run.
 */
class SurfacePotentialEvaluator
{
public:
  using CellIterator = typename DoFHandler<2, 3>::active_cell_iterator;

  struct Densities
  {
    /// Flux as finite element coefficients on the scalar dof handler...
    const Vector<double> *flux_coefficients = nullptr;
    /// ... or as the normal component of an exact gradient (self-check).
    const Function<3> *flux_gradient = nullptr;
    /// Trace as an analytical function...
    const Function<3> *trace_function = nullptr;
    /// ... or as finite element coefficients.
    const Vector<double> *trace_coefficients = nullptr;
    /// Gradient of the trace, for a = n x grad phi. Optional.
    const Function<3> *trace_gradient = nullptr;
  };

  struct Values
  {
    double       single_layer         = 0.0;
    double       double_layer         = 0.0;
    double       adjoint_double_layer = 0.0;
    Tensor<1, 3> curl_single_layer;
    /// V (n phi): only with a trace gradient and kappa > 0, for the term
    /// kappa^2 (n_x . n_y) of the screened hypersingular operator.
    Tensor<1, 3> normal_single_layer;
    /// With set_gradients(true), for x off the surface: grad_x V q (x) and
    /// grad_x of int dG/dn_y (x, y) phi(y) dy, the double layer without
    /// the subtraction of the trace at x.
    Tensor<1, 3> single_layer_gradient;
    Tensor<1, 3> double_layer_gradient;
  };

  struct Geometry
  {
    Point<3>     point;
    Tensor<1, 3> normal;
    double       jacobian = 0.0;
    /// Columns of the Jacobian of the map, d x / d xi_a.
    std::array<Tensor<1, 3>, 2> tangents;
    /// Total curvature div_S n, from the second fundamental form.
    double curvature = 0.0;
  };

  /// duffy_order: the Gauss points in each direction of the Duffy rules of
  /// the panels near a point; 0: adaptive, chosen for each panel by the
  /// ratio of its distance from the point to its diameter, from 48 points
  /// below 0.1 down to 24 from 0.3 (near_quadrature_order).
  /// far_rules_on_demand: the quadrature points of the far field, some
  /// 26 kB per cell, are computed by prepare() alone, for the cells asked
  /// there; closest_point() does without.
  SurfacePotentialEvaluator(const Mapping<2, 3>    &mapping,
                            const DoFHandler<2, 3> &dof_handler,
                            const unsigned int      geometry_degree,
                            const Densities        &densities,
                            const unsigned int      duffy_order   = 10,
                            const double            near_ratio    = 0.5,
                            const unsigned int      maximum_depth = 10,
                            const double            screening     = 0.0,
                            const bool far_rules_on_demand        = false);

  /// With far_rules_on_demand, before evaluate(): compute the quadrature
  /// points of these cells, where still missing. Not from several threads.
  void
  prepare(const std::vector<unsigned int> &cell_indices);

  /// Potentials at x on the surface, with n_x its normal and phi_x the trace
  /// used by the regularisation of the double layer.
  Values
  evaluate(const Point<3>     &x,
           const Tensor<1, 3> &normal,
           const double        trace_at_x) const;

  /// The same, from the listed cells only (indices in the order of the
  /// active cells of the dof handler).
  Values
  evaluate(const Point<3>                  &x,
           const Tensor<1, 3>              &normal,
           const double                     trace_at_x,
           const std::vector<unsigned int> &cell_indices) const;

  unsigned int
  n_cells() const
  {
    return cells.size();
  }

  /// Also compute the gradients with respect to x of the single and double
  /// layers, at points off the surface.
  void
  set_gradients(const bool flag)
  {
    wants_gradient = flag;
  }

  /// Geometry of a cell at a reference point.
  Geometry
  geometry(const CellIterator &cell, const Point<2> &reference) const;

  /// The point of the surface closest to x: its cell (in the order of the
  /// active cells of the dof handler), its reference coordinates there, the
  /// mesh normal and the distance from x.
  struct ClosestPoint
  {
    unsigned int cell = numbers::invalid_unsigned_int;
    Point<2>     reference;
    Point<3>     point;
    Tensor<1, 3> normal;
    double       distance = std::numeric_limits<double>::max();
  };
  ClosestPoint
  closest_point(const Point<3> &x) const;

  /// The same on one cell, given by its active index.
  ClosestPoint
  closest_point(const Point<3> &x, const unsigned int cell) const;

  /// Largest distance between the reconstructed map and FEValues at the
  /// far-field points, relative to the cell diameter.
  double
  geometry_deviation() const
  {
    return maximum_geometry_deviation;
  }

  /// Counts of panel treatments since construction: far panels, leaves of
  /// the subdivision, near or singular panels (Duffy).
  std::array<unsigned long long, 3>
  counts() const
  {
    return {{n_far.load(), n_leaves.load(), n_singular.load()}};
  }

  /// Number of source points evaluated off the precomputed far-field rules.
  unsigned long long
  source_evaluations() const
  {
    return n_sources.load();
  }

private:
  struct Source
  {
    Point<3>     point;
    Tensor<1, 3> normal;
    double       weight = 0.0;
    double       flux   = 0.0;
    double       trace  = 0.0;
    Tensor<1, 3> curl_density;
  };

  /// Scratch space of one thread: the batched sources, the buffer of the
  /// function densities, the evaluator of the exact geometry, and the
  /// counts of the current evaluation, added to the totals at its end.
  struct Scratch
  {
    /// Declared, not defaulted: with member initialisers the type would not
    /// count as default constructible inside this class, which
    /// ThreadLocalStorage asserts.
    Scratch();

    Vector<double>        gradient_buffer;
    std::vector<Point<2>> batch_points;
    std::vector<double>   batch_weights;
    std::vector<Source>   batch_sources;
    std::unique_ptr<dealii::ExactGeometry::ProjectedMapping<2, 3>::Evaluator>
                       exact_evaluator;
    unsigned long long n_far;
    unsigned long long n_leaves;
    unsigned long long n_singular;
    unsigned long long n_sources;
  };

  /// The scratch space of the calling thread.
  Scratch &
  thread_scratch() const;

  /// Add the counts of a scratch space to the totals, and reset them.
  void
  add_counts(Scratch &scratch) const;

  struct CellData
  {
    CellIterator          cell;
    std::vector<Point<3>> nodes;
    /// The nodes in structure-of-arrays form, for TensorMapKernel.
    std::vector<double>                soa_nodes;
    double                             orientation = 1.0;
    Point<3>                           centre;
    double                             radius   = 0.0;
    double                             diameter = 0.0;
    std::vector<double>                flux_local;
    std::vector<double>                trace_local;
    std::array<std::vector<Source>, 5> far_rules;
  };

  /// The sources of the far rule r of a cell, values on its quadrature.
  void
  compute_far_rule(Scratch           &scratch,
                   CellData          &data,
                   FEValues<2, 3>    &values,
                   const unsigned int r) const;

  Source
  source(Scratch        &scratch,
         const CellData &data,
         const Point<2> &reference,
         const double    weight) const;

  /// The densities of a source whose point and normal are set.
  void
  complete_source(Scratch        &scratch,
                  const CellData &data,
                  const Point<2> &reference,
                  Source         &s) const;

  /// The sources at many points of a cell, the geometry of the polynomial
  /// map evaluated by TensorMapKernel.
  void
  sources(Scratch                     &scratch,
          const CellData              &data,
          const std::vector<Point<2>> &references,
          const std::vector<double>   &weights,
          std::vector<Source>         &out) const;

  Geometry
  geometry(Scratch        &scratch,
           const CellData &data,
           const Point<2> &reference,
           const bool      with_curvature = false) const;

  /// The polynomial geometry of the nodes, point and tangents only.
  Geometry
  geometry_of_nodes(const CellData &data, const Point<2> &reference) const;

  /// The contribution of one cell, by the rule its distance asks for.
  void
  add_cell(Scratch            &scratch,
           const CellData     &data,
           const Point<3>     &x,
           const Tensor<1, 3> &normal,
           const double        trace_at_x,
           Values             &values) const;

  void
  add(const Point<3>     &x,
      const Tensor<1, 3> &normal,
      const double        trace_at_x,
      const Source       &y,
      Values             &values) const;

  /// Closest point of the cell to x, by projected Gauss-Newton.
  std::pair<Point<2>, double>
  closest_point(Scratch        &scratch,
                const CellData &data,
                const Point<3> &x) const;

  /// Panel containing x (distance zero) or close to it: Duffy rule on a
  /// box around the closest point, with a sinh map in the radial variable
  /// when the distance is positive; subdivision on the rest of the panel.
  void
  integrate_near(Scratch            &scratch,
                 const CellData     &data,
                 const Point<2>     &apex,
                 const double        distance,
                 const Point<3>     &x,
                 const Tensor<1, 3> &normal,
                 const double        trace_at_x,
                 Values             &values) const;

  void
  integrate_patch(Scratch            &scratch,
                  const CellData     &data,
                  const Point<2>     &lower,
                  const Point<2>     &upper,
                  const unsigned int  depth,
                  const Point<3>     &x,
                  const Tensor<1, 3> &normal,
                  const double        trace_at_x,
                  Values             &values) const;

  const Mapping<2, 3>    &mapping;
  const DoFHandler<2, 3> &dof_handler;
  const unsigned int      geometry_degree;
  const Densities         densities;
  const unsigned int      duffy_order;
  const double            near_ratio;
  const unsigned int      maximum_depth;
  const double            screening;
  const bool              wants_curl;
  bool                    wants_gradient = false;
  /// The Gauss rules of the Duffy triangles and of the leaves of the
  /// subdivision, of eight points, or twelve at the maximum depth.
  const QGauss<1> duffy_rule;
  const QGauss<1> leaf_rule;
  const QGauss<1> deep_leaf_rule;
  /// With an adaptive order, the rules of the panels farther from the point
  /// than the bounds of near_quadrature_order(), duffy_rule the closest.
  std::vector<QGauss<1>> adaptive_rules;

public:
  /// The orders of the adaptive Duffy rules: order k from the ratio
  /// distance / diameter bound k on, the last bound zero. On one panel
  /// (benchmarks/near_quadrature: flat panels of diameter 0.03, curved ones
  /// of 0.53 on a sphere of radius 2, kappa 5 and 20, the point above the
  /// centre, an edge, a vertex and near them, on both sides), keeping
  /// V q - D phi within kappa 1e-13 and its gradient within kappa 1e-10 of
  /// order 128 (d_kappa within 1e-12, its gradient within 1e-9, tenfold for
  /// the several panels near a point) takes 20 points from a ratio of 0.3,
  /// 24 from 0.2, 28 from 0.1, 40 from 1e-2 and 48 below, where the
  /// gradient reaches the floor of rounding. On the panels of the corner of
  /// the box and of the cavity (Obstacle distance/Near quadrature study)
  /// these orders erred threefold beyond the bounds at 0.03 and 0.3; one
  /// step more on each, and 48 below 0.1, agree with order 48 at the
  /// points of that study to 1e-13 in d_kappa and 2e-10 in its gradient,
  /// at 0.6 of its cost.
  static constexpr std::array<std::pair<double, unsigned int>, 4>
    near_quadrature_order{{{0.3, 24}, {0.2, 28}, {0.1, 32}, {0., 48}}};

private:
  /// The Duffy rule of a panel at the ratio distance / diameter from the
  /// point.
  const QGauss<1> &
  near_rule(const double ratio) const;

  std::vector<double> lagrange_nodes;
  /// The Lagrange bases through lagrange_nodes and shape_nodes in monomial
  /// form, for Horner evaluation: values, first and second derivatives.
  std::vector<double> lagrange_coefficients;
  std::vector<double> shape_coefficients;
  /// One-dimensional nodes of the scalar element, when its basis is the
  /// tensor Lagrange basis on them in lexicographic order (checked); empty
  /// otherwise, and the element is asked directly.
  std::vector<double> shape_nodes;
  /// Position (a, b) of the support point of each basis function in the
  /// tensor grid of shape_nodes: the function is L_a(x) L_b(y).
  std::vector<std::array<unsigned int, 2>> shape_tensor_index;
  std::vector<CellData>                    cells;
  std::vector<unsigned int>                cell_position;
  /// The centres of the cells and the boxes about their balls, with their
  /// positions in cells, for closest_point().
  RTree<std::pair<Point<3>, unsigned int>>       centre_tree;
  RTree<std::pair<BoundingBox<3>, unsigned int>> box_tree;

  double maximum_geometry_deviation = 0.0;

  /// On a mapping onto the exact geometry, the nodes are those of the mesh
  /// mapping and geometry() projects the points it reconstructs.
  const dealii::ExactGeometry::ProjectedMapping<2, 3> *projected_mapping =
    nullptr;
  mutable Threads::ThreadLocalStorage<Scratch> scratches;
  mutable std::atomic<unsigned long long>      n_far{0};
  mutable std::atomic<unsigned long long>      n_leaves{0};
  mutable std::atomic<unsigned long long>      n_singular{0};
  mutable std::atomic<unsigned long long>      n_sources{0};
};

#endif
