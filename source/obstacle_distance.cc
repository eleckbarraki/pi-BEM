#include "../include/obstacle_distance.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_values.h>

#include <cmath>
#include <limits>
#include <numeric>

#include "../include/laplace_fmm.h"

ObstacleDistance::ObstacleDistance(const Mapping<2, 3>    &mapping,
                                   const DoFHandler<2, 3> &dof_handler,
                                   const unsigned int      geometry_degree,
                                   const Vector<double>   &trace,
                                   const Vector<double>   &flux,
                                   const double            kappa,
                                   const MPI_Comm          comm,
                                   const AdditionalData   &data)
  : mapping(mapping)
  , trace(trace)
  , flux(flux)
  , kappa(kappa)
  , comm(comm)
  , data(data)
{
  AssertThrow(kappa > 0,
              ExcMessage("The distance needs the screened kernel, kappa > 0."));
  AssertThrow(trace.size() == dof_handler.n_dofs() &&
                flux.size() == dof_handler.n_dofs(),
              ExcMessage("The trace and the flux must be coefficients on the "
                         "dof handler."));

  // int_Gamma n . x = 3 |Omega| for the normals out of the enclosed region:
  // its sign is the orientation of the mesh, opposite with respect to the
  // region outside. Every process holds all cells.
  // The same pass collects the sources of the multipole way.
  // Beyond two diameters of a cell, where they serve, four points in each
  // direction integrate 1 / r to some 1e-8.
  const QGauss<2>     rule(4);
  FEValues<2, 3>      values(mapping,
                        dof_handler.get_fe(),
                        rule,
                        update_values | update_normal_vectors |
                          update_quadrature_points | update_JxW_values);
  std::vector<double> trace_values(rule.size()), flux_values(rule.size());
  double              position_flux = 0;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      values.reinit(cell);
      values.get_function_values(this->trace, trace_values);
      values.get_function_values(this->flux, flux_values);
      first_source.push_back(sources.size());
      for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
        {
          const Point<3>     &y = values.quadrature_point(q);
          const Tensor<1, 3> &n = values.normal_vector(q);
          const double        w = values.JxW(q) / (4 * numbers::PI);
          position_flux += (n * y) * values.JxW(q);
          if (data.use_fmm)
            {
              sources.push_back(y);
              charges.push_back(w * flux_values[q]);
              dipoles.push_back(-w * trace_values[q] * n);
            }
        }
      cell_iterators.push_back(cell);
      centres.push_back(cell->center());
      diameters.push_back(cell->diameter());
      double radius = 0;
      for (const unsigned int v : cell->vertex_indices())
        radius = std::max(radius, cell->center().distance(cell->vertex(v)));
      radii.push_back(radius);
    }
  first_source.push_back(sources.size());
  sigma = (position_flux > 0) == data.exterior ? -1. : 1.;

  SurfacePotentialEvaluator::Densities densities;
  densities.flux_coefficients  = &this->flux;
  densities.trace_coefficients = &this->trace;
  evaluator = std::make_unique<SurfacePotentialEvaluator>(mapping,
                                                          dof_handler,
                                                          geometry_degree,
                                                          densities,
                                                          data.duffy_order,
                                                          data.near_ratio,
                                                          16,
                                                          kappa,
                                                          true);

  // Buckets of the cell centres, as wide as the farthest reach of a near
  // list: a near cell of x has its centre in a bucket next to that of x.
  Point<3> lower, upper;
  for (unsigned int d = 0; d < 3; ++d)
    {
      lower[d] = std::numeric_limits<double>::max();
      upper[d] = -std::numeric_limits<double>::max();
    }
  for (unsigned int c = 0; c < centres.size(); ++c)
    {
      bucket_size = std::max(bucket_size, radii[c] + 2 * diameters[c]);
      for (unsigned int d = 0; d < 3; ++d)
        {
          lower[d] = std::min(lower[d], centres[c][d]);
          upper[d] = std::max(upper[d], centres[c][d]);
        }
    }
  bucket_origin = lower;
  for (unsigned int d = 0; d < 3; ++d)
    n_buckets[d] = 1 + int((upper[d] - lower[d]) / bucket_size);
  buckets.resize(n_buckets[0] * n_buckets[1] * n_buckets[2]);
  for (unsigned int c = 0; c < centres.size(); ++c)
    {
      std::array<int, 3> b;
      for (unsigned int d = 0; d < 3; ++d)
        b[d] = std::min(n_buckets[d] - 1,
                        int((centres[c][d] - lower[d]) / bucket_size));
      buckets[b[0] + n_buckets[0] * (b[1] + n_buckets[1] * b[2])].push_back(c);
    }
}


std::vector<unsigned int>
ObstacleDistance::near_cells(const Point<3> &x) const
{
  std::array<int, 3> b;
  for (unsigned int d = 0; d < 3; ++d)
    b[d] = int(std::floor((x[d] - bucket_origin[d]) / bucket_size));
  std::vector<unsigned int> near;
  for (int k = b[2] - 1; k <= b[2] + 1; ++k)
    for (int j = b[1] - 1; j <= b[1] + 1; ++j)
      for (int i = b[0] - 1; i <= b[0] + 1; ++i)
        {
          if (i < 0 || j < 0 || k < 0 || i >= n_buckets[0] ||
              j >= n_buckets[1] || k >= n_buckets[2])
            continue;
          for (const unsigned int c :
               buckets[i + n_buckets[0] * (j + n_buckets[1] * k)])
            if (x.distance(centres[c]) - radii[c] < 2 * diameters[c])
              near.push_back(c);
        }
  return near;
}


std::vector<double>
ObstacleDistance::potentials(const std::vector<Point<3>> &points,
                             std::vector<Tensor<1, 3>>   *gradients) const
{
  const unsigned int  rank    = Utilities::MPI::this_mpi_process(comm);
  const unsigned int  n_ranks = Utilities::MPI::n_mpi_processes(comm);
  const unsigned int  n       = points.size();
  std::vector<double> potential(n, 0.);

  if (!data.use_fmm)
    {
      // The point is off the surface: the double layer is taken without
      // the subtraction of the trace at x (trace_at_x = 0), which is
      // D phi (x) of the screened kernel.
      // The points of this process, i = rank + k n_ranks, in threads: each
      // point is integrated on its own, so the result does not depend on
      // the threads.
      std::vector<unsigned int> all_cells(cell_iterators.size());
      std::iota(all_cells.begin(), all_cells.end(), 0u);
      evaluator->prepare(all_cells);
      evaluator->set_gradients(gradients != nullptr);
      std::vector<double> gradient(gradients != nullptr ? 3 * n : 0, 0.);
      const unsigned int  n_mine = rank < n ? (n - rank - 1) / n_ranks + 1 : 0;
      parallel::apply_to_subranges(
        0u,
        n_mine,
        [&](const unsigned int begin, const unsigned int end) {
          for (unsigned int k = begin; k < end; ++k)
            {
              const unsigned int i = rank + k * n_ranks;
              const auto         values =
                evaluator->evaluate(points[i], Tensor<1, 3>(), 0.);
              potential[i] =
                sigma * (values.single_layer - values.double_layer);
              if (gradients != nullptr)
                for (unsigned int d = 0; d < 3; ++d)
                  gradient[3 * i + d] =
                    sigma * (values.single_layer_gradient[d] -
                             values.double_layer_gradient[d]);
            }
        },
        1);
      evaluator->set_gradients(false);
      MPI_Allreduce(
        MPI_IN_PLACE, potential.data(), n, MPI_DOUBLE, MPI_SUM, comm);
      if (gradients != nullptr)
        {
          MPI_Allreduce(
            MPI_IN_PLACE, gradient.data(), 3 * n, MPI_DOUBLE, MPI_SUM, comm);
          gradients->resize(n);
          for (unsigned int i = 0; i < n; ++i)
            for (unsigned int d = 0; d < 3; ++d)
              (*gradients)[i][d] = gradient[3 * i + d];
        }
      return potential;
    }

  // The sources, then the points as targets without charge.
  const unsigned int    m = sources.size();
  std::vector<Point<3>> all(sources);
  all.insert(all.end(), points.begin(), points.end());
  std::vector<bool>         targets(m + n, false);
  std::vector<double>       q(charges);
  std::vector<Tensor<1, 3>> d(dipoles);
  q.resize(m + n, 0.);
  d.resize(m + n, Tensor<1, 3>());
  for (unsigned int i = 0; i < n; ++i)
    targets[m + i] = true;
  LaplaceFMM                 fmm(comm);
  LaplaceFMM::AdditionalData fmm_data;
  fmm_data.order = data.fmm_order;
  fmm_data.kappa = kappa;
  fmm.reinit(all, fmm_data, targets);
  std::vector<double>       far;
  std::vector<Tensor<1, 3>> far_gradient;
  if (gradients != nullptr)
    fmm.evaluate_with_gradient(q, d, far, far_gradient);
  else
    fmm.evaluate(q, d, far);
  std::vector<double> gradient(gradients != nullptr ? 3 * n : 0, 0.);
  evaluator->set_gradients(gradients != nullptr);

  // The near cells: out the point sums, in the accurate integrals. The
  // points of this process in threads, as in the direct way.
  // Consecutive points, which mostly lie together: each process prepares the
  // quadrature of the cells near its own alone.
  const unsigned int first  = std::size_t(n) * rank / n_ranks;
  const unsigned int n_mine = std::size_t(n) * (rank + 1) / n_ranks - first;
  std::vector<std::vector<unsigned int>> near_of(n_mine);
  parallel::apply_to_subranges(
    0u,
    n_mine,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int k = begin; k < end; ++k)
        near_of[k] = near_cells(points[first + k]);
    },
    16);
  for (const auto &near : near_of)
    evaluator->prepare(near);
  parallel::apply_to_subranges(
    0u,
    n_mine,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int k = begin; k < end; ++k)
        {
          const unsigned int               i    = first + k;
          const Point<3>                  &x    = points[i];
          const std::vector<unsigned int> &near = near_of[k];
          double                          sum  = 0;
          Tensor<1, 3>                    sum_gradient;
          for (const unsigned int c : near)
            for (unsigned int s = first_source[c]; s < first_source[c + 1];
                 ++s)
              {
                const Tensor<1, 3> r      = x - sources[s];
                const double       length = r.norm();
                const double       kr     = kappa * length;
                const double       decay  = std::exp(-kr);
                const double       inv3 = 1. / (length * length * length);
                const double       h    = (1 + kr) * decay * inv3;
                const double       dot  = dipoles[s] * r;
                sum += charges[s] * decay / length + dot * h;
                // The gradients of the point sums: -q h r for the charge,
                // h d - (d . r) (kr^2 + 3 kr + 3) e^{-kr} r / r^5 for the
                // dipole.
                if (gradients != nullptr)
                  sum_gradient += -charges[s] * h * r + h * dipoles[s] -
                                  dot * (kr * kr + 3 * kr + 3) * decay * inv3 /
                                    (length * length) * r;
              }
          const auto values =
            evaluator->evaluate(x, Tensor<1, 3>(), 0., near);
          potential[i] = sigma * (far[m + i] - sum + values.single_layer -
                                  values.double_layer);
          if (gradients != nullptr)
            for (unsigned int c = 0; c < 3; ++c)
              gradient[3 * i + c] =
                sigma * (far_gradient[m + i][c] - sum_gradient[c] +
                         values.single_layer_gradient[c] -
                         values.double_layer_gradient[c]);
        }
    },
    1);
  evaluator->set_gradients(false);
  MPI_Allreduce(MPI_IN_PLACE, potential.data(), n, MPI_DOUBLE, MPI_SUM, comm);
  if (gradients != nullptr)
    {
      MPI_Allreduce(
        MPI_IN_PLACE, gradient.data(), 3 * n, MPI_DOUBLE, MPI_SUM, comm);
      gradients->resize(n);
      for (unsigned int i = 0; i < n; ++i)
        for (unsigned int c = 0; c < 3; ++c)
          (*gradients)[i][c] = gradient[3 * i + c];
    }
  return potential;
}


std::vector<ObstacleDistance::Value>
ObstacleDistance::evaluate(const std::vector<Point<3>> &points,
                           const bool                   with_gradient) const
{
  const unsigned int n = points.size();
  // Both ways give the gradient of phi with phi: the direct one from the
  // gradients of the kernels, the multipole one from the gradients of the
  // local expansions and of the kernels.
  std::vector<Tensor<1, 3>> potential_gradients;
  const std::vector<double> potential =
    potentials(points, with_gradient ? &potential_gradients : nullptr);
  std::vector<Value> result(n);
  for (unsigned int i = 0; i < n; ++i)
    {
      result[i].potential = potential[i];
      result[i].distance  = potential[i] > 0 ?
                              -std::log(potential[i]) / kappa :
                              std::numeric_limits<double>::infinity();
    }
  if (with_gradient)
    for (unsigned int i = 0; i < n; ++i)
      if (potential[i] > 0)
        result[i].distance_gradient =
          -potential_gradients[i] / (kappa * potential[i]);
  return result;
}


std::vector<double>
ObstacleDistance::boundary_slopes(const std::vector<Point<3>> &points) const
{
  std::vector<double> slopes(points.size());
  for (unsigned int i = 0; i < points.size(); ++i)
    {
      // The cell whose image passes closest to the point, among the near
      // ones, and the point's reference coordinates there.
      double best = std::numeric_limits<double>::max();
      double flux = 0;
      for (const unsigned int c : near_cells(points[i]))
        {
          const auto &cell = cell_iterators[c];
          Point<2>    reference;
          try
            {
              reference = mapping.transform_real_to_unit_cell(cell, points[i]);
            }
          catch (...)
            {
              continue;
            }
          for (unsigned int d = 0; d < 2; ++d)
            reference[d] = std::min(1., std::max(0., reference[d]));
          const double miss = points[i].distance(
            mapping.transform_unit_to_real_cell(cell, reference));
          if (miss < best)
            {
              best = miss;
              std::vector<types::global_dof_index> dofs(
                cell->get_fe().n_dofs_per_cell());
              cell->get_dof_indices(dofs);
              flux = 0;
              for (unsigned int k = 0; k < dofs.size(); ++k)
                flux += this->flux[dofs[k]] *
                        cell->get_fe().shape_value(k, reference);
            }
        }
      AssertThrow(best < std::numeric_limits<double>::max(),
                  ExcMessage("No obstacle cell near a boundary point."));
      slopes[i] = sigma * flux / kappa;
    }
  return slopes;
}


SurfacePotentialEvaluator::ClosestPoint
ObstacleDistance::closest_point(const Point<3> &x) const
{
  auto result = evaluator->closest_point(x);
  result.normal *= -sigma;
  return result;
}


SurfacePotentialEvaluator::ClosestPoint
ObstacleDistance::closest_point(const Point<3> &x, const unsigned int cell) const
{
  auto result = evaluator->closest_point(x, cell);
  result.normal *= -sigma;
  return result;
}
