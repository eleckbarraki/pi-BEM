#include "two_body_contact.h"

#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>

#include <algorithm>
#include <array>

namespace
{
  // The displacements of the cells under unit tractions along the axes:
  // [axis][source][target].
  std::array<std::vector<std::vector<Tensor<1, 3>>>, 3>
  axis_responses(const KelvinCollocation         &kelvin,
                 const std::vector<unsigned int> &cells)
  {
    std::array<std::vector<std::vector<Tensor<1, 3>>>, 3> result;
    for (unsigned int a = 0; a < 3; ++a)
      {
        Tensor<1, 3> axis;
        axis[a]   = 1;
        result[a] = kelvin.responses(
          cells, std::vector<Tensor<1, 3>>(cells.size(), axis), cells);
      }
    return result;
  }
} // namespace


TwoBodyContact::TwoBodyContact(const Body             &A,
                               const Body             &B,
                               const ObstacleDistance &distance_to_B,
                               const double            band,
                               const AdditionalData   &data)
  : band(band)
{
  AssertThrow(A.triangulation.n_active_cells() == A.kelvin.n_cells() &&
                B.triangulation.n_active_cells() == B.kelvin.n_cells() &&
                distance_to_B.n_cells() == B.kelvin.n_cells(),
              ExcMessage("The collocation of a body and the distance to B "
                         "must be built on the mesh of the body."));
  find_candidates(A, distance_to_B, data.screened_gap);
  assemble_transfer(A, B, distance_to_B, data.transfer_points);
  assemble_compliances(A, B);
}


void
TwoBodyContact::find_candidates(const Body             &A,
                                const ObstacleDistance &distance_to_B,
                                const bool              screened_gap)
{
  std::vector<Point<3>>     points;
  std::vector<unsigned int> cells;
  for (unsigned int i = 0; i < A.kelvin.n_cells(); ++i)
    if (!A.kelvin.is_dirichlet(i))
      {
        cells.push_back(i);
        points.push_back(A.kelvin.centre(i));
      }

  std::vector<double>       gap(points.size());
  std::vector<Tensor<1, 3>> normal(points.size());
  std::vector<Point<3>>     feet(points.size());
  parallel::apply_to_subranges(
    0u,
    static_cast<unsigned int>(points.size()),
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int i = begin; i < end; ++i)
        {
          const auto closest = distance_to_B.closest_point(points[i]);
          // Beyond an edge of B the closest direction is not a normal of the
          // mesh; at contact it is not defined and the normal is.
          const Tensor<1, 3> r    = points[i] - closest.point;
          const double       side = r * closest.normal < 0 ? -1. : 1.;
          feet[i]                 = closest.point;
          gap[i]                  = side * closest.distance;
          normal[i] =
            closest.distance > 1e-10 * std::sqrt(A.kelvin.area(cells[i])) ?
              side / closest.distance * r :
              closest.normal;
        }
    },
    8);

  if (screened_gap)
    {
      // Only where the closest point is near: far away phi underflows. The
      // field is that of the region outside of B.
      std::vector<Point<3>>     near, near_feet;
      std::vector<unsigned int> index;
      for (unsigned int i = 0; i < points.size(); ++i)
        if (gap[i] < 2 * band)
          {
            AssertThrow(gap[i] > 0,
                        ExcMessage("The screened field needs the undeformed "
                                   "bodies apart: start from a gap and add "
                                   "it to the approach."));
            index.push_back(i);
            near.push_back(points[i]);
            near_feet.push_back(feet[i]);
          }
      const auto values = distance_to_B.evaluate(near, true);
      const auto slopes = distance_to_B.boundary_slopes(near_feet);
      for (unsigned int k = 0; k < index.size(); ++k)
        {
          gap[index[k]]         = values[k].distance / slopes[k];
          const Tensor<1, 3> &g = values[k].distance_gradient;
          normal[index[k]]      = g / g.norm();
        }
    }

  for (unsigned int i = 0; i < points.size(); ++i)
    if (gap[i] < band)
      {
        cells_A.push_back(cells[i]);
        area.push_back(A.kelvin.area(cells[i]));
        h.push_back(gap[i]);
        n.push_back(normal[i]);
      }
  AssertThrow(!cells_A.empty(),
              ExcMessage("No cell of A is closer to B than the band."));
}


void
TwoBodyContact::assemble_transfer(const Body             &A,
                                  const Body             &B,
                                  const ObstacleDistance &distance_to_B,
                                  const unsigned int      transfer_points)
{
  // The points of the candidate cells and their closest points on B.
  const FE_DGQ<2, 3> fe(0);
  FEValues<2, 3>     values(A.mapping,
                        fe,
                        QGauss<2>(transfer_points),
                        update_quadrature_points | update_JxW_values);
  const unsigned int n_q = values.n_quadrature_points;
  std::vector<Point<3>> points;
  std::vector<double>   weights, diameters_A;
  unsigned int          index = 0;
  for (const auto &cell : A.triangulation.active_cell_iterators())
    {
      if (diameters_A.size() < cells_A.size() &&
          cells_A[diameters_A.size()] == index)
        {
          values.reinit(cell);
          for (unsigned int q = 0; q < n_q; ++q)
            {
              points.push_back(values.quadrature_point(q));
              weights.push_back(values.JxW(q));
            }
          diameters_A.push_back(cell->diameter());
        }
      ++index;
    }
  std::vector<double> diameters_B;
  for (const auto &cell : B.triangulation.active_cell_iterators())
    diameters_B.push_back(cell->diameter());

  std::vector<SurfacePotentialEvaluator::ClosestPoint> closest(points.size());
  parallel::apply_to_subranges(
    0u,
    static_cast<unsigned int>(points.size()),
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int k = begin; k < end; ++k)
        closest[k] = distance_to_B.closest_point(points[k]);
    },
    64);

  // The cells of B with a load, and those of their stencils.
  const auto        stencils = B.kelvin.gradient_stencils();
  std::vector<bool> takes_part(B.kelvin.n_cells(), false);
  for (const auto &y : closest)
    {
      takes_part[y.cell] = true;
      for (const unsigned int l : stencils[y.cell].cells)
        takes_part[l] = true;
    }
  std::vector<unsigned int> position(B.kelvin.n_cells(),
                                     numbers::invalid_unsigned_int);
  for (unsigned int l = 0; l < takes_part.size(); ++l)
    // The held cells of a stencil do not move and need no row.
    if (takes_part[l] && !B.kelvin.is_dirichlet(l))
      {
        position[l] = cells_B.size();
        cells_B.push_back(l);
      }

  W.reinit(cells_A.size(), cells_B.size());
  P.reinit(cells_A.size(), cells_B.size());
  for (unsigned int k = 0; k < points.size(); ++k)
    {
      const unsigned int i     = k / n_q;
      const unsigned int owner = closest[k].cell;
      const unsigned int l     = position[owner];
      AssertThrow(l != numbers::invalid_unsigned_int,
                  ExcMessage("The contact reaches the held part of B."));
      cell_ratio = std::max(cell_ratio, diameters_B[owner] / diameters_A[i]);
      W(i, l) += weights[k];
      P(i, l) += weights[k];
      const Tensor<1, 3> offset  = closest[k].point - B.kelvin.centre(owner);
      const auto        &stencil = stencils[owner];
      for (unsigned int s = 0; s < stencil.cells.size(); ++s)
        {
          const double w = weights[k] * (offset * stencil.weights[s]);
          P(i, l) -= w;
          if (position[stencil.cells[s]] != numbers::invalid_unsigned_int)
            P(i, position[stencil.cells[s]]) += w;
        }
    }
}


void
TwoBodyContact::assemble_compliances(const Body &A, const Body &B)
{
  const unsigned int N = cells_A.size(), M = cells_B.size();
  C_A.reinit(N, N);
  C_B.reinit(N, N);
  const auto response_A = axis_responses(A.kelvin, cells_A);
  const auto response_B = axis_responses(B.kelvin, cells_B);
  for (unsigned int j = 0; j < N; ++j)
    {
      for (unsigned int i = 0; i < N; ++i)
        for (unsigned int a = 0; a < 3; ++a)
          C_A(i, j) += n[j][a] * (n[i] * response_A[a][j][i]);

      // The displacements of B under the pressure of cell j.
      std::vector<Tensor<1, 3>> u(M);
      for (unsigned int m = 0; m < M; ++m)
        if (W(j, m) != 0)
          {
            const double p = W(j, m) / B.kelvin.area(cells_B[m]);
            for (unsigned int l = 0; l < M; ++l)
              for (unsigned int a = 0; a < 3; ++a)
                u[l] += p * n[j][a] * response_B[a][m][l];
          }
      for (unsigned int i = 0; i < N; ++i)
        for (unsigned int l = 0; l < M; ++l)
          C_B(i, j) += P(i, l) / area[i] * (n[i] * u[l]);
    }
}


TwoBodyContact::Solution
TwoBodyContact::solve(const Tensor<1, 3> &approach) const
{
  std::vector<double> gap0(h);
  for (unsigned int i = 0; i < gap0.size(); ++i)
    gap0[i] += approach * n[i];
  Solution solution;
  static_cast<HalfSpaceContact::Solution &>(solution) = solve_signorini(
    [&](const unsigned int i, const unsigned int j) {
      return C_A(i, j) + C_B(i, j);
    },
    gap0,
    area,
    false);
  AssertThrow(solution.converged, ExcMessage("No active set found."));
  // A contact that ends where the candidates do is cut by the band; the gap
  // the bodies start from does not count.
  const double smallest = *std::min_element(h.begin(), h.end());
  for (unsigned int i = 0; i < gap0.size(); ++i)
    if (solution.pressure[i] > 0)
      {
        AssertThrow(h[i] - smallest < 0.95 * (band - smallest),
                    ExcMessage("The contact reaches the end of the band."));
        solution.resultant += solution.pressure[i] * area[i] * n[i];
      }
  return solution;
}
