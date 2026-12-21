#include "two_body_contact.h"

#include <deal.II/base/mpi.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>

#include <algorithm>
#include <array>
#include <numeric>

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


  // The part of n items of this process.
  std::pair<unsigned int, unsigned int>
  my_range(const unsigned int n, const MPI_Comm comm)
  {
    const std::size_t rank  = Utilities::MPI::this_mpi_process(comm),
                      ranks = Utilities::MPI::n_mpi_processes(comm);
    return {n * rank / ranks, n * (rank + 1) / ranks};
  }

  // Sparse rows, each filled on one process, on all of them.
  void
  share_rows(std::vector<std::vector<std::pair<unsigned int, double>>> &rows,
             const MPI_Comm                                             comm)
  {
    std::vector<unsigned int> lengths;
    for (const auto &row : rows)
      lengths.push_back(row.size());
    Utilities::MPI::sum(lengths, comm, lengths);
    std::size_t total = 0;
    for (const unsigned int length : lengths)
      total += length;
    std::vector<double> all(2 * total, 0.);
    std::size_t         start = 0;
    for (unsigned int i = 0; i < rows.size(); ++i)
      {
        for (std::size_t k = 0; k < rows[i].size(); ++k)
          {
            all[2 * (start + k)]     = rows[i][k].first;
            all[2 * (start + k) + 1] = rows[i][k].second;
          }
        start += lengths[i];
      }
    Utilities::MPI::sum(all, comm, all);
    start = 0;
    for (unsigned int i = 0; i < rows.size(); ++i)
      {
        rows[i].clear();
        for (std::size_t k = start; k < start + lengths[i]; ++k)
          rows[i].emplace_back(static_cast<unsigned int>(all[2 * k]),
                               all[2 * k + 1]);
        start += lengths[i];
      }
  }


  using Polygon = std::vector<Point<2>>;

  double
  cross(const Tensor<1, 2> &a, const Tensor<1, 2> &b)
  {
    return a[0] * b[1] - a[1] * b[0];
  }

  double
  signed_area(const Polygon &polygon)
  {
    double sum = 0;
    for (unsigned int i = 1; i + 1 < polygon.size(); ++i)
      sum += cross(polygon[i] - polygon[0], polygon[i + 1] - polygon[0]) / 2;
    return sum;
  }

  // The part of a polygon inside a convex, counterclockwise one
  // (Sutherland and Hodgman).
  Polygon
  intersection(Polygon polygon, const Polygon &convex)
  {
    for (unsigned int e = 0; e < convex.size() && !polygon.empty(); ++e)
      {
        const Point<2>     a    = convex[e];
        const Tensor<1, 2> edge = convex[(e + 1) % convex.size()] - a;
        Polygon            inside;
        for (unsigned int i = 0; i < polygon.size(); ++i)
          {
            const Point<2> &x = polygon[i], &y = polygon[(i + 1) % polygon.size()];
            const double    s = cross(edge, x - a), t = cross(edge, y - a);
            if (s >= 0)
              inside.push_back(x);
            if ((s > 0 && t < 0) || (s < 0 && t > 0))
              inside.push_back(x + s / (s - t) * (y - x));
          }
        polygon = inside;
      }
    return polygon;
  }

  bool
  contains(const Polygon &convex, const Point<2> &x)
  {
    for (unsigned int e = 0; e < convex.size(); ++e)
      if (cross(convex[(e + 1) % convex.size()] - convex[e], x - convex[e]) < 0)
        return false;
    return true;
  }

  // The corners of a cell, in the order of a polygon.
  std::array<Point<3>, 4>
  corners(const Triangulation<2, 3>::active_cell_iterator &cell)
  {
    return {{cell->vertex(0), cell->vertex(1), cell->vertex(3),
             cell->vertex(2)}};
  }

  // Points projected on the plane through origin of the given axes.
  Polygon
  project(const std::array<Point<3>, 4>     &x,
          const Point<3>                    &origin,
          const std::array<Tensor<1, 3>, 2> &axes)
  {
    Polygon polygon;
    for (const auto &y : x)
      polygon.emplace_back(axes[0] * (y - origin), axes[1] * (y - origin));
    return polygon;
  }

  // The unit coordinates of a point of a quadrilateral, the corners in the
  // order of project(), and the determinant of its bilinear map there.
  std::pair<Point<2>, double>
  unit_coordinates(const Polygon &quad, const Point<2> &x)
  {
    const Tensor<1, 2> u = quad[1] - quad[0], v = quad[3] - quad[0],
                       uv = quad[2] - quad[1] - v;
    Point<2>           xi(0.5, 0.5);
    double             determinant = 0;
    for (unsigned int step = 0; step < 20; ++step)
      {
        const Tensor<1, 2> r = quad[0] + xi[0] * u + xi[1] * v +
                               xi[0] * xi[1] * uv - x,
                           du = u + xi[1] * uv, dv = v + xi[0] * uv;
        determinant = cross(du, dv);
        const Tensor<1, 2> change(
          {cross(r, dv) / determinant, cross(du, r) / determinant});
        xi -= change;
        if (change.norm() < 1e-13)
          break;
      }
    return {xi, determinant};
  }


  // The integral of 1 / |x - y| over a flat polygon, y in its plane: for each
  // side, h its distance from x and t the coordinates of its ends along it,
  // h (asinh(t2 / |h|) - asinh(t1 / |h|)).
  double
  inverse_distance_integral(const Polygon &polygon, const Point<2> &x)
  {
    double sum = 0;
    for (unsigned int e = 0; e < polygon.size(); ++e)
      {
        const Tensor<1, 2> a    = polygon[e] - x,
                           b    = polygon[(e + 1) % polygon.size()] - x;
        const double length = (b - a).norm();
        if (length == 0)
          continue;
        const Tensor<1, 2> t = (b - a) / length;
        const double       h = cross(a, t);
        if (std::abs(h) > 1e-12 * length)
          sum += h * (std::asinh((b * t) / std::abs(h)) -
                      std::asinh((a * t) / std::abs(h)));
      }
    return std::abs(sum);
  }


  // For each cell the number of cells between it and the sharp edges of the
  // surface, counted across vertices, up to a maximum. An edge is sharp
  // where the normals of the cells at a vertex differ by over 30 degrees.
  std::vector<unsigned int>
  layers_from_edges(const TwoBodyContact::Body &body, const unsigned int most)
  {
    const auto        &tria = body.triangulation;
    const FE_DGQ<2, 3> fe(0);
    FEValues<2, 3>     values(body.mapping,
                          fe,
                          Quadrature<2>(std::vector<Point<2>>{
                            {0., 0.}, {1., 0.}, {0., 1.}, {1., 1.}}),
                          update_normal_vectors);
    std::vector<std::vector<Tensor<1, 3>>> normals(tria.n_vertices());
    unsigned int                           index = 0;
    for (const auto &cell : tria.active_cell_iterators())
      {
        values.reinit(cell);
        for (unsigned int v = 0; v < 4; ++v)
          {
            const Tensor<1, 3> normal = values.normal_vector(v);
            normals[cell->vertex_index(v)].push_back(
              normal * body.kelvin.normal(index) < 0 ? -normal : normal);
          }
        ++index;
      }
    std::vector<bool> reached(tria.n_vertices(), false);
    for (unsigned int v = 0; v < normals.size(); ++v)
      for (const auto &a : normals[v])
        for (const auto &b : normals[v])
          if (a * b < std::sqrt(0.75))
            reached[v] = true;

    std::vector<unsigned int> layers(tria.n_active_cells(), most);
    for (unsigned int layer = 0; layer < most; ++layer)
      {
        std::vector<bool> next = reached;
        index                  = 0;
        for (const auto &cell : tria.active_cell_iterators())
          {
            bool touched = false;
            for (unsigned int v = 0; v < 4; ++v)
              touched = touched || reached[cell->vertex_index(v)];
            if (touched)
              {
                layers[index] = std::min(layers[index], layer);
                for (unsigned int v = 0; v < 4; ++v)
                  next[cell->vertex_index(v)] = true;
              }
            ++index;
          }
        reached = next;
      }
    return layers;
  }
} // namespace


TwoBodyContact::TwoBodyContact(const Body             &A,
                               const Body             &B,
                               const ObstacleDistance &distance_to_B,
                               const double            band,
                               const AdditionalData   &data)
  : kelvin_A(A.kelvin)
  , kelvin_B(B.kelvin)
  , comm(A.kelvin.communicator())
  , tolerance(data.tolerance)
  , band(band)
  , iterative(data.iterative || A.kelvin.is_multipole() ||
              B.kelvin.is_multipole())
{
  AssertThrow(A.triangulation.n_active_cells() == A.kelvin.n_cells() &&
                B.triangulation.n_active_cells() == B.kelvin.n_cells() &&
                distance_to_B.n_cells() == B.kelvin.n_cells(),
              ExcMessage("The collocation of a body and the distance to B "
                         "must be built on the mesh of the body."));
  find_candidates(A, B, distance_to_B, data);
  assemble_transfer(A, B, distance_to_B, data.transfer_points);
  if (iterative)
    assemble_half_space_compliance(A, B);
  else
    assemble_compliances(A, B);
}


void
TwoBodyContact::find_candidates(const Body             &A,
                                const Body             &B,
                                const ObstacleDistance &distance_to_B,
                                const AdditionalData   &data)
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
  std::vector<unsigned int> owners(points.size());
  const auto mine = my_range(points.size(), comm);
  parallel::apply_to_subranges(
    mine.first,
    mine.second,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int i = begin; i < end; ++i)
        {
          const auto closest = distance_to_B.closest_point(points[i]);
          // Beyond an edge of B the closest direction is not a normal of the
          // mesh; at contact it is not defined and the normal is.
          const Tensor<1, 3> r    = points[i] - closest.point;
          const double       side = r * closest.normal < 0 ? -1. : 1.;
          feet[i]                 = closest.point;
          owners[i]               = closest.cell;
          gap[i]                  = side * closest.distance;
          normal[i] =
            closest.distance > 1e-10 * std::sqrt(A.kelvin.area(cells[i])) ?
              side / closest.distance * r :
              closest.normal;
        }
    },
    8);
  std::vector<double> all(8 * points.size(), 0.);
  for (unsigned int i = mine.first; i < mine.second; ++i)
    {
      double *entry = &all[8 * i];
      entry[0]      = gap[i];
      entry[1]      = owners[i];
      for (unsigned int c = 0; c < 3; ++c)
        {
          entry[2 + c] = normal[i][c];
          entry[5 + c] = feet[i][c];
        }
    }
  Utilities::MPI::sum(all, comm, all);
  for (unsigned int i = 0; i < points.size(); ++i)
    {
      const double *entry = &all[8 * i];
      gap[i]              = entry[0];
      owners[i]           = static_cast<unsigned int>(entry[1]);
      for (unsigned int c = 0; c < 3; ++c)
        {
          normal[i][c] = entry[2 + c];
          feet[i][c]   = entry[5 + c];
        }
    }

  if (data.screened_gap)
    {
      // Only where the closest point is near: far away phi underflows. The
      // field is that of the region outside of B. Beside the sharp edges of
      // B its flux is singular and the closest point stays.
      const auto layers = layers_from_edges(B, data.edge_layers);
      std::vector<Point<3>>     near, near_feet;
      std::vector<unsigned int> index;
      for (unsigned int i = 0; i < points.size(); ++i)
        if (gap[i] < 2 * band)
          {
            AssertThrow(gap[i] > 0,
                        ExcMessage("The screened field needs the undeformed "
                                   "bodies apart: start from a gap and add "
                                   "it to the approach."));
            if (layers[owners[i]] < data.edge_layers)
              continue;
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
  // The corners of the candidate cells move to B along its normals, as the
  // closest points do, and the cells are cut along those of B in its
  // tangent plane, so that a uniform pressure loads B uniformly. Points: on the triangles of the parts, each with its cell of
  // B; beyond the edges of B Gauss points, whose load goes to the cell of
  // their closest point.
  const FE_DGQ<2, 3>   fe(0);
  const QGauss<2>      gauss(transfer_points);
  const QGauss<1>      line(3);
  constexpr auto        unknown = numbers::invalid_unsigned_int;
  std::vector<Point<3>> points;
  std::vector<double>   weights, diameters_A, diameters_B;
  std::vector<unsigned int> cell_of_A, cell_of_B;
  std::vector<Triangulation<2, 3>::active_cell_iterator> iterators_B;
  for (const auto &cell : B.triangulation.active_cell_iterators())
    {
      iterators_B.push_back(cell);
      diameters_B.push_back(cell->diameter());
    }

  std::vector<Triangulation<2, 3>::active_cell_iterator> iterators_A;
  for (const auto &cell : A.triangulation.active_cell_iterators())
    if (iterators_A.size() < cells_A.size() &&
        cells_A[iterators_A.size()] == cell->active_cell_index())
      {
        iterators_A.push_back(cell);
        diameters_A.push_back(cell->diameter());
      }

  const auto mine = my_range(cells_A.size(), comm);
  for (unsigned int i = mine.first; i < mine.second; ++i)
    {
      const auto         cell       = iterators_A[i];
      const unsigned int cell_index = cells_A[i];
      const double       size       = diameters_A[i];
      const Point<3>     centre  = A.kelvin.centre(cell_index);
      const auto         closest = distance_to_B.closest_point(centre);
      const Tensor<1, 3> normal_A = A.kelvin.normal(cell_index);
      // Beyond an edge of B the closest point may be on another face.
      const Tensor<1, 3> normal =
        closest.normal * normal_A < -0.5 ? closest.normal : -normal_A;
      auto feet_of_corners = corners(cell);
      for (auto &x : feet_of_corners)
        {
          const auto         foot = distance_to_B.closest_point(x);
          const Tensor<1, 3> n =
            foot.normal * normal > 0.9 ? foot.normal : normal;
          x -= ((x - foot.point) * n) * n;
        }
      std::array<Tensor<1, 3>, 2> axes;
      axes[0] = cell->vertex(1) - cell->vertex(0);
      axes[0] -= (axes[0] * normal) * normal;
      axes[0] /= axes[0].norm();
      axes[1]      = cross_product_3d(normal, axes[0]);
      Polygon quad = project(feet_of_corners, closest.point, axes);
      // Counterclockwise.
      if (signed_area(quad) < 0)
        {
          axes[1] *= -1;
          quad = project(feet_of_corners, closest.point, axes);
        }

      std::vector<Polygon>      covered;
      std::vector<Point<2>>     unit;
      std::vector<double>       factors;
      std::vector<unsigned int> owners;
      for (unsigned int l = 0; l < iterators_B.size(); ++l)
        {
          if (B.kelvin.centre(l).distance(closest.point) >
                2 * size + diameters_B[l] ||
              B.kelvin.normal(l) * normal < 1e-3)
            continue;
          Polygon opposite = project(corners(iterators_B[l]), closest.point, axes);
          if (signed_area(opposite) < 0)
            std::reverse(opposite.begin(), opposite.end());
          const Polygon part = intersection(opposite, quad);
          if (signed_area(part) < 1e-12 * signed_area(quad))
            continue;
          covered.push_back(opposite);
          for (unsigned int t = 1; t + 1 < part.size(); ++t)
            {
              const Tensor<1, 2> u = part[t] - part[0],
                                 v = part[t + 1] - part[t];
              // Gauss points of the square collapsed on the first corner.
              for (unsigned int a = 0; a < line.size(); ++a)
                for (unsigned int b = 0; b < line.size(); ++b)
                  {
                    const double s = line.point(a)[0], z = line.point(b)[0];
                    const auto [xi, determinant] =
                      unit_coordinates(quad, part[0] + s * u + s * z * v);
                    unit.push_back(xi);
                    factors.push_back(line.weight(a) * line.weight(b) * s *
                                      cross(u, v) / determinant);
                    owners.push_back(l);
                  }
            }
        }

      // What the cells of B leave uncovered.
      const double share = std::accumulate(factors.begin(), factors.end(), 0.);
      std::vector<unsigned int> beyond;
      if (share < 1 - 1e-6)
        for (unsigned int q = 0; q < gauss.size(); ++q)
          {
            const double   x = gauss.point(q)[0], y = gauss.point(q)[1];
            const Point<2> image =
              quad[0] + x * (quad[1] - quad[0]) + y * (quad[3] - quad[0]) +
              x * y * ((quad[2] - quad[1]) - (quad[3] - quad[0]));
            if (std::none_of(covered.begin(),
                             covered.end(),
                             [&](const Polygon &p) {
                               return contains(p, image);
                             }))
              beyond.push_back(q);
          }
      double sum = 0;
      for (const unsigned int q : beyond)
        sum += gauss.weight(q);
      for (const unsigned int q : beyond)
        {
          unit.push_back(gauss.point(q));
          factors.push_back(gauss.weight(q) * (1 - share) / sum);
          owners.push_back(unknown);
        }

      // The weights add up to the area, which keeps the force.
      FEValues<2, 3> cell_values(A.mapping,
                                 fe,
                                 Quadrature<2>(unit, factors),
                                 update_quadrature_points | update_JxW_values);
      cell_values.reinit(cell);
      double total = 0;
      for (unsigned int q = 0; q < unit.size(); ++q)
        total += cell_values.JxW(q);
      for (unsigned int q = 0; q < unit.size(); ++q)
        {
          points.push_back(cell_values.quadrature_point(q));
          weights.push_back(cell_values.JxW(q) * area[i] / total);
          cell_of_A.push_back(i);
          cell_of_B.push_back(owners[q]);
        }
    }

  std::vector<Point<3>> feet(points.size());
  parallel::apply_to_subranges(
    0u,
    static_cast<unsigned int>(points.size()),
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int k = begin; k < end; ++k)
        {
          const auto closest = distance_to_B.closest_point(points[k]);
          feet[k]            = closest.point;
          if (cell_of_B[k] == unknown)
            cell_of_B[k] = closest.cell;
        }
    },
    64);

  // The rows, one entry per cell of B.
  const auto stencils = B.kelvin.gradient_stencils();
  W.assign(cells_A.size(), {});
  P.assign(cells_A.size(), {});
  for (unsigned int k = 0; k < points.size(); ++k)
    {
      const unsigned int i = cell_of_A[k], l = cell_of_B[k];
      W[i].emplace_back(l, weights[k]);
      const Tensor<1, 3> offset  = feet[k] - B.kelvin.centre(l);
      const auto        &stencil = stencils[l];
      double             own     = weights[k];
      for (unsigned int s = 0; s < stencil.cells.size(); ++s)
        {
          const double w = weights[k] * (offset * stencil.weights[s]);
          own -= w;
          P[i].emplace_back(stencil.cells[s], w);
        }
      P[i].emplace_back(l, own);
    }
  const auto compress = [](std::vector<std::pair<unsigned int, double>> &row) {
    std::sort(row.begin(), row.end());
    unsigned int n = 0;
    for (const auto &entry : row)
      if (n > 0 && row[n - 1].first == entry.first)
        row[n - 1].second += entry.second;
      else
        row[n++] = entry;
    row.resize(n);
  };
  for (unsigned int i = mine.first; i < mine.second; ++i)
    {
      compress(W[i]);
      compress(P[i]);
    }
  share_rows(W, comm);
  share_rows(P, comm);

  // The cells of B with a load, and those of their stencils; the held ones
  // of a stencil do not move and need no row.
  std::vector<bool> takes_part(B.kelvin.n_cells(), false);
  for (unsigned int i = 0; i < cells_A.size(); ++i)
    {
      for (const auto &[l, w] : W[i])
        {
          AssertThrow(!B.kelvin.is_dirichlet(l),
                      ExcMessage("The contact reaches the held part of B."));
          takes_part[l] = true;
          cell_ratio =
            std::max(cell_ratio, diameters_B[l] / diameters_A[i]);
        }
      P[i].erase(std::remove_if(P[i].begin(),
                                P[i].end(),
                                [&](const auto &entry) {
                                  return B.kelvin.is_dirichlet(entry.first);
                                }),
                 P[i].end());
      for (const auto &entry : P[i])
        takes_part[entry.first] = true;
    }
  for (unsigned int l = 0; l < takes_part.size(); ++l)
    if (takes_part[l])
      cells_B.push_back(l);
}


void
TwoBodyContact::assemble_compliances(const Body &A, const Body &B)
{
  const unsigned int N = cells_A.size(), M = cells_B.size();
  C_A.reinit(N, N);
  C_B.reinit(N, N);
  std::vector<unsigned int> position(B.kelvin.n_cells(),
                                     numbers::invalid_unsigned_int);
  for (unsigned int l = 0; l < M; ++l)
    position[cells_B[l]] = l;
  const auto response_A = axis_responses(A.kelvin, cells_A);
  const auto response_B = axis_responses(B.kelvin, cells_B);
  const auto mine       = my_range(N, comm);
  for (unsigned int j = mine.first; j < mine.second; ++j)
    {
      for (unsigned int i = 0; i < N; ++i)
        for (unsigned int a = 0; a < 3; ++a)
          C_A(i, j) += n[j][a] * (n[i] * response_A[a][j][i]);

      // The displacements of B under the pressure of cell j.
      std::vector<Tensor<1, 3>> u(M);
      for (const auto &[m, w] : W[j])
        for (unsigned int l = 0; l < M; ++l)
          for (unsigned int a = 0; a < 3; ++a)
            u[l] += w / B.kelvin.area(m) * n[j][a] *
                    response_B[a][position[m]][l];
      for (unsigned int i = 0; i < N; ++i)
        for (const auto &[l, w] : P[i])
          C_B(i, j) += w / area[i] * (n[i] * u[position[l]]);
    }
  if (Utilities::MPI::n_mpi_processes(comm) > 1)
    {
      Utilities::MPI::sum(C_A, comm, C_A);
      Utilities::MPI::sum(C_B, comm, C_B);
    }
}


void
TwoBodyContact::assemble_half_space_compliance(const Body &A, const Body &B)
{
  // The integral of 1 / |x - y| over a cell, as if flat, from the
  // projection of x on its plane if near.
  const auto integrals = [](const Body &body) {
    std::vector<Triangulation<2, 3>::active_cell_iterator> cells;
    std::vector<double>                                    diameters;
    for (const auto &cell : body.triangulation.active_cell_iterators())
      {
        cells.push_back(cell);
        diameters.push_back(cell->diameter());
      }
    return [&body, cells, diameters](const Point<3>    &x,
                                     const unsigned int m) {
      const double distance = x.distance(body.kelvin.centre(m));
      if (distance > 3 * diameters[m])
        return body.kelvin.area(m) / distance;
      const Tensor<1, 3>         &normal = body.kelvin.normal(m);
      std::array<Tensor<1, 3>, 2> axes;
      axes[0] = cells[m]->vertex(1) - cells[m]->vertex(0);
      axes[0] -= (axes[0] * normal) * normal;
      axes[0] /= axes[0].norm();
      axes[1]              = cross_product_3d(normal, axes[0]);
      const Tensor<1, 3> r = x - body.kelvin.centre(m);
      return inverse_distance_integral(
        project(corners(cells[m]), body.kelvin.centre(m), axes),
        Point<2>(axes[0] * r, axes[1] * r));
    };
  };
  const auto   integral_A = integrals(A), integral_B = integrals(B);
  const double c_A = A.kelvin.half_space_compliance(),
               c_B = B.kelvin.half_space_compliance();

  const unsigned int  N    = cells_A.size();
  const auto          mine = my_range(N, comm);
  std::vector<double> rows(std::size_t(mine.second - mine.first) * N);
  parallel::apply_to_subranges(
    mine.first,
    mine.second,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int i = begin; i < end; ++i)
        for (unsigned int j = 0; j < N; ++j)
          {
            const Point<3> &x        = A.kelvin.centre(cells_A[i]),
                           &y        = A.kelvin.centre(cells_A[j]);
            double          c        = c_A * integral_A(x, cells_A[j]);
            const double    distance = x.distance(y);
            if (distance > 4 * (std::sqrt(area[i]) + std::sqrt(area[j])))
              c += c_B * area[j] / distance;
            else
              for (const auto &[l, w] : P[i])
                for (const auto &[m, v] : W[j])
                  c += c_B * w / area[i] * v / B.kelvin.area(m) *
                       integral_B(B.kelvin.centre(l), m);
            rows[std::size_t(i - mine.first) * N + j] = c;
          }
    },
    4);

  // By rows on process 0.
  const unsigned int rank  = Utilities::MPI::this_mpi_process(comm),
                     ranks = Utilities::MPI::n_mpi_processes(comm);
  const std::vector<unsigned int> first =
    Utilities::MPI::all_gather(comm, mine.first);
  if (rank == 0)
    {
      C_0.reinit(N, N);
      for (unsigned int sender = 0; sender < ranks; ++sender)
        {
          const unsigned int begin = first[sender],
                             end = sender + 1 < ranks ? first[sender + 1] : N;
          if (begin == end)
            continue;
          if (sender > 0)
            {
              rows.resize(std::size_t(end - begin) * N);
              const int ierr = MPI_Recv(rows.data(),
                                        rows.size(),
                                        MPI_DOUBLE,
                                        sender,
                                        0,
                                        comm,
                                        MPI_STATUS_IGNORE);
              AssertThrowMPI(ierr);
            }
          std::copy(rows.begin(), rows.end(), &C_0(begin, 0));
        }
    }
  else if (!rows.empty())
    {
      const int ierr =
        MPI_Send(rows.data(), rows.size(), MPI_DOUBLE, 0, 0, comm);
      AssertThrowMPI(ierr);
    }
}


TwoBodyContact::Solution
TwoBodyContact::solve_iteratively(const std::vector<double> &gap0) const
{
  const unsigned int        N = cells_A.size();
  const bool                root = Utilities::MPI::this_mpi_process(comm) == 0;
  Solution                  solution;
  std::vector<Tensor<1, 3>> u_A(kelvin_A.n_cells()), u_B(kelvin_B.n_cells());
  std::vector<double>       pressure(N, 0.), exact(N, 0.), result(2 * N + 7);
  std::vector<bool>         start;
  for (unsigned int step = 1; step <= 50; ++step)
    {
      // The contact with C_0; the exact part C p of the last pressures.
      std::fill(result.begin(), result.end(), 0.);
      if (root)
        {
          std::vector<double> gap = gap0;
          for (unsigned int i = 0; i < N; ++i)
            {
              gap[i] += exact[i];
              for (unsigned int j = 0; j < N; ++j)
                gap[i] -= C_0(i, j) * pressure[j];
            }
          const auto s = solve_signorini(
            [&](const unsigned int i, const unsigned int j) {
              return C_0(i, j);
            },
            gap,
            area,
            false,
            start);
          std::copy(s.pressure.begin(), s.pressure.end(), result.begin());
          std::copy(s.gap.begin(), s.gap.end(), result.begin() + N);
          result[2 * N]     = s.force;
          result[2 * N + 1] = s.contact_area;
          result[2 * N + 2] = s.peak_pressure;
          result[2 * N + 3] = s.active_cells;
          result[2 * N + 4] = s.converged;
        }
      Utilities::MPI::sum(result, comm, result);
      AssertThrow(result[2 * N + 4] == 1, ExcMessage("No active set found."));
      solution.pressure.assign(result.begin(), result.begin() + N);
      solution.gap.assign(result.begin() + N, result.begin() + 2 * N);
      solution.force         = result[2 * N];
      solution.contact_area  = result[2 * N + 1];
      solution.peak_pressure = result[2 * N + 2];
      solution.active_cells  = static_cast<unsigned int>(result[2 * N + 3]);
      solution.iterations    = step;

      double change = 0, norm = 0;
      start.assign(N, false);
      for (unsigned int i = 0; i < N; ++i)
        {
          change += area[i] * std::pow(solution.pressure[i] - pressure[i], 2);
          norm += area[i] * std::pow(solution.pressure[i], 2);
          start[i] = solution.pressure[i] > 0;
        }
      pressure = solution.pressure;
      if (std::sqrt(change) <= tolerance * std::sqrt(norm))
        {
          solution.converged = true;
          return solution;
        }

      // The displacements of the two bodies under these pressures.
      std::vector<Tensor<1, 3>> t_A(kelvin_A.n_cells()),
        t_B(kelvin_B.n_cells());
      for (unsigned int j = 0; j < N; ++j)
        {
          t_A[cells_A[j]] = pressure[j] * n[j];
          for (const auto &[m, w] : W[j])
            t_B[m] += pressure[j] * w / kelvin_B.area(m) * n[j];
        }
      u_A = kelvin_A.solve(t_A, u_A);
      u_B = kelvin_B.solve(t_B, u_B);
      for (unsigned int i = 0; i < N; ++i)
        {
          exact[i] = n[i] * u_A[cells_A[i]];
          for (const auto &[l, w] : P[i])
            exact[i] += w / area[i] * (n[i] * u_B[l]);
        }
    }
  return solution;
}


TwoBodyContact::Solution
TwoBodyContact::solve(const Tensor<1, 3> &approach) const
{
  std::vector<double> gap0(h);
  for (unsigned int i = 0; i < gap0.size(); ++i)
    gap0[i] += approach * n[i];
  Solution solution;
  if (iterative)
    solution = solve_iteratively(gap0);
  else
    static_cast<HalfSpaceContact::Solution &>(solution) = solve_signorini(
      [&](const unsigned int i, const unsigned int j) {
        return C_A(i, j) + C_B(i, j);
      },
      gap0,
      area,
      false);
  AssertThrow(solution.converged,
              ExcMessage("The iterations of the contact did not converge."));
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
