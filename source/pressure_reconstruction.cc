#include "pressure_reconstruction.h"

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/parallel.h>

#include <deal.II/numerics/rtree.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "flat_polygon.h"

namespace
{
  // In sizes of the cell: the centres that take part in its polynomial, the
  // length of their weights, and how far from a centre in contact a cell may
  // still be reached by it.
  constexpr double reach = 4.3, weight_length = 3., border = 1.5;

  // Below this part of the largest pressure its derivative to the square is
  // that at it.
  constexpr double smallest_pressure = 0.03;

  std::array<double, 6>
  monomials(const double x, const double y)
  {
    return {{1., x, y, x * x, x * y, y * y}};
  }

  // The least squares solution for m points and n unknowns by Householder's
  // reflections: the pseudoinverse of the matrix a, m n numbers by columns,
  // to n m numbers by columns. False if the matrix is close to a smaller
  // rank.
  bool
  pseudoinverse(std::vector<double>  a,
                const unsigned int   m,
                const unsigned int   n,
                std::vector<double> &inverse)
  {
    if (m < n)
      return false;
    std::vector<double> q(m * m, 0.);
    for (unsigned int i = 0; i < m; ++i)
      q[i * m + i] = 1;
    double smallest = std::numeric_limits<double>::max(), largest = 0;
    for (unsigned int c = 0; c < n; ++c)
      {
        double norm = 0;
        for (unsigned int i = c; i < m; ++i)
          norm += a[c * m + i] * a[c * m + i];
        norm     = std::sqrt(norm);
        smallest = std::min(smallest, norm);
        largest  = std::max(largest, norm);
        if (smallest <= 1e-2 * largest)
          return false;
        std::vector<double> v(a.begin() + c * m + c, a.begin() + (c + 1) * m);
        v[0] += v[0] > 0 ? norm : -norm;
        double square = 0;
        for (const double x : v)
          square += x * x;
        const auto reflect = [&](double *column) {
          double product = 0;
          for (unsigned int i = c; i < m; ++i)
            product += v[i - c] * column[i];
          product *= 2 / square;
          for (unsigned int i = c; i < m; ++i)
            column[i] -= product * v[i - c];
        };
        for (unsigned int d = c; d < n; ++d)
          reflect(&a[d * m]);
        for (unsigned int d = 0; d < m; ++d)
          reflect(&q[d * m]);
      }
    // q is Q^T, by columns: solve R x = Q^T e_d.
    inverse.assign(n * m, 0.);
    for (unsigned int d = 0; d < m; ++d)
      for (int r = n - 1; r >= 0; --r)
        {
          double x = q[d * m + r];
          for (unsigned int c = r + 1; c < n; ++c)
            x -= a[c * m + r] * inverse[d * n + c];
          inverse[d * n + r] = x / a[r * m + r];
        }
    return true;
  }
} // namespace


PressureReconstruction::PressureReconstruction(
  const Triangulation<2, 3>       &triangulation,
  const KelvinCollocation         &kelvin,
  const std::vector<unsigned int> &cells,
  const unsigned int               subdivisions)
  : parts(subdivisions * subdivisions)
{
  using namespace FlatPolygon;
  AssertThrow(subdivisions > 0, ExcMessage("A cell has at least one part."));
  const unsigned int   N = cells.size();
  std::vector<Polygon> polygons;
  for (const auto &cell : triangulation.active_cell_iterators())
    {
      const unsigned int i = centres.size();
      if (i == N)
        break;
      if (cell->active_cell_index() != cells[i])
        continue;
      centres.push_back(kelvin.centre(cells[i]));
      normals.push_back(kelvin.normal(cells[i]));
      sizes.push_back(std::sqrt(kelvin.area(cells[i])));
      axes.push_back(tangent_axes(cell, normals[i]));
      const Polygon quad  = project(corners(cell), centres[i], axes[i]);
      const auto    image = [&](const unsigned int a, const unsigned int b) {
        const double x = double(a) / subdivisions, y = double(b) / subdivisions;
        return quad[0] + x * (quad[1] - quad[0]) + y * (quad[3] - quad[0]) +
               x * y * ((quad[2] - quad[1]) - (quad[3] - quad[0]));
      };
      const double scale =
        kelvin.area(cells[i]) / std::abs(signed_area(quad));
      for (unsigned int b = 0; b < subdivisions; ++b)
        for (unsigned int a = 0; a < subdivisions; ++a)
          {
            polygons.push_back({image(a, b),
                                image(a + 1, b),
                                image(a + 1, b + 1),
                                image(a, b + 1)});
            Point<2> middle;
            for (const auto &x : polygons.back())
              middle += 0.25 * Tensor<1, 2>(x);
            part_centres.push_back(middle);
            part_areas.push_back(scale *
                                 std::abs(signed_area(polygons.back())));
          }
    }
  AssertThrow(centres.size() == N,
              ExcMessage("The cells must be in the order of the mesh."));

  std::vector<std::pair<Point<3>, unsigned int>> points;
  for (unsigned int i = 0; i < N; ++i)
    points.emplace_back(centres[i], i);
  const auto tree   = pack_rtree(points);
  const auto within = [&](const unsigned int i, const double distance) {
    BoundingBox<3> box({centres[i], centres[i]});
    box.extend(distance);
    std::vector<std::pair<Point<3>, unsigned int>> hits;
    tree.query(boost::geometry::index::intersects(box),
               std::back_inserter(hits));
    std::vector<std::pair<double, unsigned int>> found;
    for (const auto &hit : hits)
      if (const double d = hit.first.distance(centres[i]); d <= distance)
        found.emplace_back(d, hit.second);
    std::sort(found.begin(), found.end());
    return found;
  };
  neighbours.resize(N);
  parallel::apply_to_subranges(
    0u,
    N,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int i = begin; i < end; ++i)
        for (const auto &[d, j] : within(i, reach * sizes[i]))
          if (normals[i] * normals[j] > 0.5)
            neighbours[i].push_back(j);
    },
    64);

  // The near cells: further away, the pressure of a cell acts as its load
  // and first moment.
  const std::size_t  rank  = Utilities::MPI::this_mpi_process(
                      kelvin.communicator()),
                    ranks = Utilities::MPI::n_mpi_processes(
                      kelvin.communicator());
  const unsigned int end_row = N * (rank + 1) / ranks;
  first_row                  = N * rank / ranks;
  const double largest = *std::max_element(sizes.begin(), sizes.end());
  near_start.assign(1, 0);
  for (unsigned int i = first_row; i < end_row; ++i)
    {
      for (const auto &[d, j] : within(i, 1.5 * (sizes[i] + largest)))
        if (d <= 1.5 * (sizes[i] + sizes[j]))
          near_cells.push_back(j);
      near_start.push_back(near_cells.size());
    }
  near_integrals.resize(near_cells.size() * parts);
  parallel::apply_to_subranges(
    first_row,
    end_row,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int i = begin; i < end; ++i)
        for (std::size_t k = near_start[i - first_row];
             k < near_start[i - first_row + 1];
             ++k)
          {
            const unsigned int j = near_cells[k];
            const Tensor<1, 3> r = centres[i] - centres[j];
            const Point<2>     x(axes[j][0] * r, axes[j][1] * r);
            for (unsigned int s = 0; s < parts; ++s)
              near_integrals[k * parts + s] =
                inverse_distance_integral(polygons[j * parts + s], x);
          }
    },
    4);
}


void
PressureReconstruction::set_contact(const std::vector<bool> &in_contact)
{
  AssertThrow(in_contact.size() == n_cells(), ExcMessage("One per cell."));
  active = in_contact;
  fits.assign(n_cells(), Fit());
  parallel::apply_to_subranges(
    0u,
    n_cells(),
    [&](const unsigned int begin, const unsigned int end) {
      std::vector<std::array<double, 6>> rows;
      std::vector<double>                weights, matrix, inverse;
      for (unsigned int i = begin; i < end; ++i)
        {
          Fit &fit = fits[i];
          for (const unsigned int j : neighbours[i])
            if (active[j])
              fit.cells.push_back(j);
          if (fit.cells.empty() ||
              (!active[i] && centres[fit.cells[0]].distance(centres[i]) >
                               border * sizes[i]))
            {
              fit.cells.clear();
              continue;
            }
          const unsigned int m = fit.cells.size();
          rows.clear();
          weights.clear();
          for (const unsigned int j : fit.cells)
            {
              const Tensor<1, 3> r = (centres[j] - centres[i]) / sizes[i];
              rows.push_back(monomials(axes[i][0] * r / weight_length,
                                       axes[i][1] * r / weight_length));
              weights.push_back(std::exp(
                -0.5 * r.norm_square() / (weight_length * weight_length)));
            }
          fit.coefficients.assign(6 * m, 0.);
          for (const unsigned int n : {6u, 3u, 1u})
            {
              matrix.resize(n * m);
              for (unsigned int c = 0; c < n; ++c)
                for (unsigned int k = 0; k < m; ++k)
                  matrix[c * m + k] = weights[k] * rows[k][c];
              if (!pseudoinverse(matrix, m, n, inverse))
                continue;
              for (unsigned int k = 0; k < m; ++k)
                for (unsigned int c = 0; c < n; ++c)
                  fit.coefficients[6 * k + c] =
                    inverse[k * n + c] * weights[k] /
                    std::pow(weight_length, c == 0 ? 0 : c < 3 ? 1 : 2);
              break;
            }
        }
    },
    16);
}


std::array<double, 6>
PressureReconstruction::polynomial(const Fit                 &fit,
                                   const std::vector<double> &z) const
{
  std::array<double, 6> result{};
  for (unsigned int k = 0; k < fit.cells.size(); ++k)
    for (unsigned int c = 0; c < 6; ++c)
      result[c] += fit.coefficients[6 * k + c] * z[fit.cells[k]];
  return result;
}


void
PressureReconstruction::evaluate(const std::vector<double> &z,
                                 std::vector<double>       &samples) const
{
  samples.assign(n_cells() * parts, 0.);
  for (unsigned int j = 0; j < n_cells(); ++j)
    if (!fits[j].cells.empty())
      {
        auto p = polynomial(fits[j], z);
        if (active[j])
          p[0] = z[j];
        for (unsigned int s = 0; s < parts; ++s)
          {
            const Point<2> y = part_centres[j * parts + s] / sizes[j];
            const auto     b = monomials(y[0], y[1]);
            double         value = 0;
            for (unsigned int c = 0; c < 6; ++c)
              value += p[c] * b[c];
            samples[j * parts + s] = std::sqrt(std::max(0., value));
          }
      }
}


void
PressureReconstruction::differentiate(const std::vector<double> &z,
                                      const std::vector<double> &dz,
                                      std::vector<double>       &samples) const
{
  samples.assign(n_cells() * parts, 0.);
  double largest = 0;
  for (unsigned int j = 0; j < n_cells(); ++j)
    if (active[j])
      largest = std::max(largest, z[j]);
  const double smallest = smallest_pressure * std::sqrt(largest);
  for (unsigned int j = 0; j < n_cells(); ++j)
    if (!fits[j].cells.empty())
      {
        auto p = polynomial(fits[j], z), dp = polynomial(fits[j], dz);
        if (active[j])
          {
            p[0]  = z[j];
            dp[0] = dz[j];
          }
        for (unsigned int s = 0; s < parts; ++s)
          {
            const Point<2> y = part_centres[j * parts + s] / sizes[j];
            const auto     b = monomials(y[0], y[1]);
            double         value = 0, change = 0;
            for (unsigned int c = 0; c < 6; ++c)
              {
                value += p[c] * b[c];
                change += dp[c] * b[c];
              }
            if (value > 0)
              samples[j * parts + s] =
                0.5 * change / std::max(smallest, std::sqrt(value));
          }
      }
}


std::pair<double, double>
PressureReconstruction::around(const std::vector<double> &z,
                               const unsigned int         cell) const
{
  if (fits[cell].cells.empty())
    return {-std::numeric_limits<double>::infinity(), 0.};
  const auto p = polynomial(fits[cell], z);
  return {p[0], std::hypot(p[1], p[2])};
}


void
PressureReconstruction::integrate(const std::vector<double> &samples,
                                  std::vector<double>       &means,
                                  std::vector<Tensor<1, 3>> &moments) const
{
  means.assign(n_cells(), 0.);
  moments.assign(n_cells(), Tensor<1, 3>());
  for (unsigned int j = 0; j < n_cells(); ++j)
    {
      if (fits[j].cells.empty())
        continue;
      double       load = 0;
      Tensor<1, 2> moment;
      for (unsigned int s = j * parts; s < (j + 1) * parts; ++s)
        {
          load += part_areas[s] * samples[s];
          moment += part_areas[s] * samples[s] * Tensor<1, 2>(part_centres[s]);
        }
      means[j]   = load / (sizes[j] * sizes[j]);
      moments[j] = moment[0] * axes[j][0] + moment[1] * axes[j][1];
    }
}


void
PressureReconstruction::near_field(const std::vector<double> &samples,
                                   const std::vector<double> &means,
                                   const std::vector<Tensor<1, 3>> &moments,
                                   std::vector<double> &potential) const
{
  potential.assign(n_cells(), 0.);
  parallel::apply_to_subranges(
    first_row,
    static_cast<unsigned int>(first_row + near_start.size() - 1),
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int i = begin; i < end; ++i)
        for (std::size_t k = near_start[i - first_row];
             k < near_start[i - first_row + 1];
             ++k)
          {
            const unsigned int j = near_cells[k];
            if (fits[j].cells.empty())
              continue;
            const double *integral = &near_integrals[k * parts],
                         *sample   = &samples[j * parts];
            double sum = 0;
            for (unsigned int s = 0; s < parts; ++s)
              sum += integral[s] * (sample[s] - means[j]);
            if (i != j)
              {
                const Tensor<1, 3> r = centres[i] - centres[j];
                sum -= moments[j] * r / std::pow(r.norm(), 3);
              }
            potential[i] += sum;
          }
    },
    64);
}
