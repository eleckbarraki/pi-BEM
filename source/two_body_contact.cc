#include "two_body_contact.h"

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/rtree.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>

#include "flat_polygon.h"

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


  // The surface of a body, moved if it is deformed.
  const Triangulation<2, 3> &
  mesh_of(const TwoBodyContact::Body &body)
  {
    return body.deformed != nullptr ? body.deformed->triangulation() :
                                      body.triangulation;
  }

  const Mapping<2, 3> &
  mapping_of(const TwoBodyContact::Body &body)
  {
    if (body.deformed != nullptr)
      return body.deformed->mapping();
    return body.mapping;
  }

  Point<3>
  centre_of(const TwoBodyContact::Body &body, const unsigned int i)
  {
    if (body.deformed != nullptr)
      return body.kelvin.centre(i) + body.deformed->displacement(i);
    return body.kelvin.centre(i);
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


  using namespace FlatPolygon;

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


} // namespace


TwoBodyContact::TwoBodyContact(const Body           &A,
                               const Body           &B,
                               const double          kappa,
                               const double          band,
                               const AdditionalData &data)
  : kelvin_A(A.kelvin)
  , kelvin_B(B.kelvin)
  , comm(A.kelvin.communicator())
  , tolerance(data.tolerance)
  , band(band)
  , iterative(data.iterative || A.kelvin.is_multipole() ||
              B.kelvin.is_multipole())
{
  AssertThrow(A.triangulation.n_active_cells() == A.kelvin.n_cells() &&
                B.triangulation.n_active_cells() == B.kelvin.n_cells(),
              ExcMessage("The collocation of a body must be built on its "
                         "mesh."));
  // The closest points of B; the densities of its field are not used.
  const FE_DGQ<2, 3> constants(0);
  DoFHandler<2, 3>   dof_handler(mesh_of(B));
  dof_handler.distribute_dofs(constants);
  const Vector<double>             none(dof_handler.n_dofs());
  ObstacleDistance::AdditionalData geometry;
  geometry.exterior = !B.kelvin.is_exterior();
  const ObstacleDistance distance_to_B(
    mapping_of(B), dof_handler, 2, none, none, 1., comm, geometry);
  find_candidates(A, B, distance_to_B, kappa, data);
  assemble_transfer(A, B, distance_to_B, data.transfer_points);
  // The gaps linearised about the displacements, at zero displacements.
  if (B.deformed != nullptr)
    for (unsigned int i = 0; i < cells_A.size(); ++i)
      for (const auto &[l, w] : P[i])
        h[i] += w / area[i] * (n[i] * B.deformed->displacement(l));
  if (data.reconstruct_pressures)
    varying = std::make_unique<PressureReconstruction>(
      A.triangulation, A.kelvin, cells_A, data.pressure_subdivisions);
  if (iterative || varying != nullptr)
    assemble_half_space_compliance(A, B);
  if (!iterative)
    assemble_compliances(A, B);
}


void
TwoBodyContact::find_candidates(const Body             &A,
                                const Body             &B,
                                const ObstacleDistance &distance_to_B,
                                const double            kappa,
                                const AdditionalData   &data)
{
  std::vector<Point<3>>     points;
  std::vector<unsigned int> cells;
  // Deformed surfaces touch, or cross by the error of the last step, where
  // the field does not tell the gap. Read first a little inside of A, it
  // tells the normal of the face of B before A, not of one round the edge;
  // then along this normal, on which it does not change, the gap plus the
  // way there.
  const bool          deformed = A.deformed != nullptr || B.deformed != nullptr;
  std::vector<double> back;
  double              farthest = 0;
  for (const auto &cell : A.triangulation.active_cell_iterators())
    if (const unsigned int i = cell->active_cell_index();
        !A.kelvin.is_dirichlet(i))
      {
        cells.push_back(i);
        back.push_back(deformed ? 0.25 * cell->diameter() : 0.);
        points.push_back(centre_of(A, i) - back.back() * A.kelvin.normal(i));
        farthest = std::max(farthest, back.back());
      }

  // Surfaces that touch have opposite normals, unlike the sides of A.
  const auto opposite = [](const Tensor<1, 3> &a, const Tensor<1, 3> &b) {
    return a * b < -0.5;
  };

  // The closest points, on this process its part of them.
  std::vector<double>       gap(points.size(), 0.);
  std::vector<Tensor<1, 3>> normal(points.size());
  const auto                mine = my_range(points.size(), comm);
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
          gap[i]                  = side * closest.distance;
          normal[i] =
            closest.distance > 1e-10 * std::sqrt(A.kelvin.area(cells[i])) ?
              side / closest.distance * r :
              closest.normal;
        }
    },
    8);
  const auto from_all = [&]() {
    std::vector<double> all(4 * points.size(), 0.);
    for (unsigned int i = mine.first; i < mine.second; ++i)
      {
        all[4 * i] = gap[i];
        for (unsigned int c = 0; c < 3; ++c)
          all[4 * i + 1 + c] = normal[i][c];
      }
    Utilities::MPI::sum(all, comm, all);
    for (unsigned int i = 0; i < points.size(); ++i)
      {
        gap[i] = all[4 * i];
        for (unsigned int c = 0; c < 3; ++c)
          normal[i][c] = all[4 * i + 1 + c];
      }
  };

  if (kappa > 0)
    {
      from_all();
      // The field knows nothing of the inside of B. The sides of A may end
      // up there, behind an edge of B, but nothing that touches it.
      std::vector<bool> outside(points.size());
      for (unsigned int i = 0; i < points.size(); ++i)
        {
          outside[i] = gap[i] > 0;
          AssertThrow(outside[i] ||
                        (deformed &&
                         !opposite(normal[i], A.kelvin.normal(cells[i]))),
                      ExcMessage(deformed ?
                                   "The deformed bodies overlap by more than "
                                   "a quarter of a cell: reach the approach "
                                   "in smaller steps." :
                                   "The screened field needs the undeformed "
                                   "bodies apart: start from a gap and add "
                                   "it to the approach."));
        }
      const auto *mapping =
        dynamic_cast<const MappingQ<2, 3> *>(&B.mapping);
      AssertThrow(mapping != nullptr,
                  ExcMessage("The screened field needs a MappingQ on B."));
      auto field     = data.field;
      field.interior = B.kelvin.is_exterior();
      screened_gap         = std::make_unique<ScreenedGap>(B.triangulation,
                                                   mapping->get_degree(),
                                                   kappa,
                                                   points,
                                                   band + farthest,
                                                   comm,
                                                   field,
                                                   B.deformed);
      const auto read = [&](const std::vector<Point<3>> &x) {
        std::vector<Point<3>>     inquired;
        std::vector<Tensor<1, 3>> facing;
        std::vector<unsigned int> index;
        for (unsigned int i = 0; i < x.size(); ++i)
          if (outside[i])
            {
              inquired.push_back(x[i]);
              facing.push_back(A.kelvin.normal(cells[i]));
              index.push_back(i);
            }
        const auto from_field = screened_gap->evaluate(inquired, facing);
        std::fill(gap.begin(),
                  gap.end(),
                  std::numeric_limits<double>::infinity());
        for (unsigned int k = 0; k < index.size(); ++k)
          {
            gap[index[k]]    = from_field[k].distance;
            normal[index[k]] = from_field[k].normal;
          }
      };
      read(points);
      if (deformed)
        {
          for (unsigned int i = 0; i < points.size(); ++i)
            {
              outside[i] = std::isfinite(gap[i]) &&
                           opposite(normal[i], A.kelvin.normal(cells[i]));
              points[i] +=
                back[i] * (A.kelvin.normal(cells[i]) + normal[i]);
            }
          const auto way = normal;
          read(points);
          for (unsigned int i = 0; i < points.size(); ++i)
            gap[i] -= back[i] * (normal[i] * way[i]);
        }
    }
  else
    from_all();

  for (unsigned int i = 0; i < points.size(); ++i)
    if (std::isfinite(gap[i]))
      {
        if (!opposite(normal[i], A.kelvin.normal(cells[i])))
          continue;
        if (A.deformed != nullptr)
          gap[i] -= normal[i] * A.deformed->displacement(cells[i]);
        if (!(gap[i] < band))
          continue;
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
  // tangent plane, so that a uniform pressure loads B uniformly. Points: on
  // the triangles of the parts, each with its cell of B; beyond the edges of
  // B Gauss points, whose load goes to the cell of their closest point.
  const FE_DGQ<2, 3>   fe(0);
  const QGauss<2>      gauss(transfer_points);
  const QGauss<1>      line(3);
  constexpr auto        unknown = numbers::invalid_unsigned_int;
  std::vector<Point<3>> points;
  std::vector<double>   weights, diameters_A, diameters_B;
  std::vector<unsigned int> cell_of_A, cell_of_B;
  std::vector<Triangulation<2, 3>::active_cell_iterator> iterators_B;
  for (const auto &cell : mesh_of(B).active_cell_iterators())
    {
      iterators_B.push_back(cell);
      diameters_B.push_back(cell->diameter());
    }

  std::vector<std::pair<BoundingBox<3>, unsigned int>> boxes_B;
  for (unsigned int l = 0; l < iterators_B.size(); ++l)
    {
      const Point<3> centre = centre_of(B, l);
      Tensor<1, 3>   half;
      for (unsigned int c = 0; c < 3; ++c)
        half[c] = diameters_B[l];
      boxes_B.emplace_back(BoundingBox<3>({centre - half, centre + half}), l);
    }
  const auto tree_B = pack_rtree(boxes_B);

  std::vector<Triangulation<2, 3>::active_cell_iterator> iterators_A;
  for (const auto &cell : mesh_of(A).active_cell_iterators())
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
      const Point<3>     centre  = centre_of(A, cell_index);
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
      auto axes = tangent_axes(cell, normal);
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
      BoundingBox<3>            around({closest.point, closest.point});
      around.extend(2 * size);
      std::vector<std::pair<BoundingBox<3>, unsigned int>> hits;
      tree_B.query(boost::geometry::index::intersects(around),
                   std::back_inserter(hits));
      std::vector<unsigned int> near;
      for (const auto &hit : hits)
        near.push_back(hit.second);
      std::sort(near.begin(), near.end());
      for (const unsigned int l : near)
        {
          if (centre_of(B, l).distance(closest.point) >
                2 * size + diameters_B[l] ||
              B.kelvin.normal(l) * normal < 1e-3)
            continue;
          Polygon opposite =
            project(corners(iterators_B[l]), closest.point, axes);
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
      FEValues<2, 3> cell_values(mapping_of(A),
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
          const auto closest =
            cell_of_B[k] == unknown ?
              distance_to_B.closest_point(points[k]) :
              distance_to_B.closest_point(points[k], cell_of_B[k]);
          feet[k] = closest.point;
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
      const Tensor<1, 3> offset  = feet[k] - centre_of(B, l);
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
      const auto axes = tangent_axes(cells[m], body.kelvin.normal(m));
      const Tensor<1, 3> r = x - body.kelvin.centre(m);
      return inverse_distance_integral(
        project(corners(cells[m]), body.kelvin.centre(m), axes),
        Point<2>(axes[0] * r, axes[1] * r));
    };
  };
  const auto   integral_A = integrals(A), integral_B = integrals(B);
  const double c_A = A.kelvin.half_space_compliance(),
               c_B = B.kelvin.half_space_compliance();
  half_spaces = c_A + c_B;

  // Far cells are point loads, for both bodies.
  const unsigned int    N = cells_A.size();
  std::vector<Point<3>> centres;
  point_loads.clear();
  for (unsigned int i = 0; i < N; ++i)
    {
      centres.push_back(A.kelvin.centre(cells_A[i]));
      point_loads.push_back((c_A + c_B) * area[i]);
    }
  fmm = std::make_unique<LaplaceFMM>(comm);
  fmm->reinit(centres, LaplaceFMM::AdditionalData());

  near_rows.assign(N, {});
  uniform_rows.assign(varying != nullptr ? N : 0, {});
  diagonal.assign(N, 0.);
  const auto mine = my_range(N, comm);
  parallel::apply_to_subranges(
    mine.first,
    mine.second,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int i = begin; i < end; ++i)
        for (unsigned int j = 0; j < N; ++j)
          {
            const double distance = centres[i].distance(centres[j]);
            if (distance > 4 * (std::sqrt(area[i]) + std::sqrt(area[j])))
              continue;
            const double own = integral_A(centres[i], cells_A[j]);
            double       c   = c_A * own;
            for (const auto &[l, w] : P[i])
              for (const auto &[m, v] : W[j])
                c += c_B * w / area[i] * v / B.kelvin.area(m) *
                     integral_B(B.kelvin.centre(l), m);
            if (varying != nullptr)
              uniform_rows[i].emplace_back(j, (c_A + c_B) * own - c);
            if (i == j)
              diagonal[i] = c;
            else
              c -= point_loads[j] / distance;
            near_rows[i].emplace_back(j, c);
          }
    },
    4);
  Utilities::MPI::sum(diagonal, comm, diagonal);
}


void
TwoBodyContact::apply_half_space_compliance(
  std::vector<double>             &gap,
  const std::vector<double>       &pressure,
  const std::vector<Tensor<1, 3>> &dipoles) const
{
  const unsigned int  N = cells_A.size();
  std::vector<double> loads(N), near(N, 0.);
  for (unsigned int j = 0; j < N; ++j)
    loads[j] = point_loads[j] * pressure[j];
  fmm->evaluate(loads, dipoles, gap);
  const auto mine = my_range(N, comm);
  for (unsigned int i = mine.first; i < mine.second; ++i)
    for (const auto &[j, c] : near_rows[i])
      near[i] += c * pressure[j];
  Utilities::MPI::sum(near, comm, near);
  for (unsigned int i = 0; i < N; ++i)
    gap[i] += near[i];
}


void
TwoBodyContact::add_corrections(std::vector<double>       &gap,
                                const std::vector<double> &pressure) const
{
  const unsigned int N = cells_A.size();
  for (unsigned int j = 0; j < directions.size(); ++j)
    {
      double product = 0;
      for (unsigned int i = 0; i < N; ++i)
        product += area[i] * directions[j][i] * pressure[i];
      for (unsigned int i = 0; i < N; ++i)
        gap[i] += product * corrections[j][i];
    }
}


double
TwoBodyContact::learn(const std::vector<double> &pressure) const
{
  const unsigned int N   = cells_A.size();
  const auto         dot = [&](const std::vector<double> &a,
                       const std::vector<double> &b) {
    double sum = 0;
    for (unsigned int i = 0; i < N; ++i)
      sum += area[i] * a[i] * b[i];
    return sum;
  };
  std::vector<double> q    = pressure;
  const double        norm = std::sqrt(dot(q, q));
  for (unsigned int pass = 0; pass < 2; ++pass)
    for (const auto &direction : directions)
      {
        const double product = dot(direction, q);
        for (unsigned int i = 0; i < N; ++i)
          q[i] -= product * direction[i];
      }
  const double rest = std::sqrt(dot(q, q));
  if (rest <= tolerance * norm)
    return norm > 0 ? rest / norm : 0.;
  for (double &value : q)
    value /= rest;

  // The displacements of the two bodies under it, as accurate as its
  // share of the pressures asks for.
  const double accuracy =
    std::min(1e-4, std::max(1e-8, 0.1 * tolerance * norm / rest));
  std::vector<Tensor<1, 3>> t(N);
  for (unsigned int j = 0; j < N; ++j)
    t[j] = q[j] * n[j];
  const auto          w = relative_displacements(t, accuracy);
  std::vector<double> e(N);
  apply_half_space_compliance(e, q);
  for (unsigned int i = 0; i < N; ++i)
    e[i] = n[i] * w[i] - e[i];
  directions.push_back(std::move(q));
  corrections.push_back(std::move(e));
  return rest / norm;
}


TwoBodyContact::Solution
TwoBodyContact::solve_iteratively(const std::vector<double> &gap0) const
{
  Solution solution;
  if (last_pressure.empty())
    last_pressure.assign(cells_A.size(), 0.);
  for (unsigned int step = 1; step <= 100; ++step)
    {
      // The contact with C_k = C_0 + sum_j e_j (q_j, .).
      static_cast<HalfSpaceContact::Solution &>(solution) = solve_signorini(
        [&](std::vector<double> &y, const std::vector<double> &x) {
          apply_half_space_compliance(y, x);
          add_corrections(y, x);
        },
        diagonal,
        gap0,
        area,
        last_pressure,
        1e-2 * tolerance);
      AssertThrow(solution.converged, ExcMessage("No active set found."));
      solution.converged  = false;
      solution.iterations = step;
      last_pressure       = solution.pressure;
      if (learn(solution.pressure) <= tolerance)
        {
          solution.converged = true;
          return solution;
        }
    }
  return solution;
}


void
TwoBodyContact::apply_to_samples(std::vector<double>       &gap,
                                 std::vector<double>       &means,
                                 const std::vector<double> &samples) const
{
  const unsigned int        N = cells_A.size();
  std::vector<Tensor<1, 3>> moments;
  varying->integrate(samples, means, moments);
  std::vector<double> near(N);
  varying->near_field(samples, means, moments, near);
  for (double &value : near)
    value *= half_spaces;
  const auto mine = my_range(N, comm);
  for (unsigned int i = mine.first; i < mine.second; ++i)
    {
      for (const auto &[j, c] : uniform_rows[i])
        near[i] += c * means[j];
      if (!iterative)
        for (unsigned int j = 0; j < N; ++j)
          near[i] += (C_A(i, j) + C_B(i, j)) * means[j];
    }
  for (auto &moment : moments)
    moment *= half_spaces;
  if (iterative)
    {
      apply_half_space_compliance(gap, means, moments);
      add_corrections(gap, means);
    }
  else
    fmm->evaluate({}, moments, gap);
  Utilities::MPI::sum(near, comm, near);
  for (unsigned int i = 0; i < N; ++i)
    gap[i] += near[i];
}


void
TwoBodyContact::vary_pressures(const std::vector<double> &gap0,
                               Solution                  &solution) const
{
  // The unknowns are z = p^2 at the centres in contact, which may be slightly
  // negative where the edge passes close to a centre: a cell leaves the
  // contact, or enters it, when z changes sign by more than this part of its
  // change over the cell. Without it the two states may alternate, equally
  // good.
  constexpr double band_of_edge = 0.03;
  // A cell may leave this many times, then it stays out.
  constexpr unsigned int most_exits = 3;
  // Fewer tell nothing of the variation of the pressures.
  constexpr int fewest_cells = 9;

  const unsigned int  N = cells_A.size();
  std::vector<bool>   active(N);
  std::vector<double> z(N), dz(N), samples, trial, means, change(N), gap(N);
  double              scale = 0;
  for (unsigned int i = 0; i < N; ++i)
    {
      active[i] = solution.pressure[i] > 0;
      z[i]      = solution.pressure[i] * solution.pressure[i];
      scale     = std::max(scale, -gap0[i]);
    }
  if (std::count(active.begin(), active.end(), true) < fewest_cells)
    return;
  const double accuracy = (iterative ? 1e-2 * tolerance : 1e-8) * scale;

  std::vector<unsigned int> exits(N, 0), set;
  const auto                residual = [&](const std::vector<double> &at,
                            std::vector<double>       &result) {
    varying->evaluate(at, result);
    apply_to_samples(gap, means, result);
    double sum = 0;
    for (unsigned int i = 0; i < N; ++i)
      gap[i] += gap0[i];
    for (const unsigned int i : set)
      sum += gap[i] * gap[i];
    return std::sqrt(sum / set.size());
  };

  solution.converged = false;
  for (unsigned int step = 1; step <= 100 && !solution.converged; ++step)
    {
      set.clear();
      for (unsigned int i = 0; i < N; ++i)
        if (active[i])
          set.push_back(i);
      AssertThrow(!set.empty(),
                  ExcMessage("The contact has too few cells for pressures "
                             "that vary within them."));
      varying->set_contact(active);

      double error = residual(z, samples);
      for (unsigned int newton = 0; newton < 30 && error > accuracy; ++newton)
        {
          // In place of z, dz = 2 p dp, whose matrix is close to C.
          double largest = 0;
          for (const unsigned int i : set)
            largest = std::max(largest, z[i]);
          Vector<double> weight(N);
          for (const unsigned int i : set)
            weight(i) =
              2 * std::sqrt(std::max(z[i], 2.5e-3 * largest)) /
              (iterative ? diagonal[i] : C_A(i, i) + C_B(i, i));
          struct Operator
          {
            std::function<void(Vector<double> &, const Vector<double> &)>
              action;
            void
            vmult(Vector<double> &dst, const Vector<double> &src) const
            {
              action(dst, src);
            }
          } matrix, preconditioner;
          std::vector<double> change_of_means;
          matrix.action = [&](Vector<double> &dst, const Vector<double> &src) {
            for (unsigned int a = 0; a < set.size(); ++a)
              dz[set[a]] = src(a);
            varying->differentiate(z, dz, trial);
            apply_to_samples(change, change_of_means, trial);
            for (unsigned int a = 0; a < set.size(); ++a)
              dst(a) = change[set[a]];
          };
          preconditioner.action = [&](Vector<double>       &dst,
                                      const Vector<double> &src) {
            for (unsigned int a = 0; a < set.size(); ++a)
              dst(a) = src(a) * weight(set[a]);
          };
          Vector<double> rhs(set.size()), step_z(set.size());
          for (unsigned int a = 0; a < set.size(); ++a)
            rhs(a) = -gap[set[a]];
          std::fill(dz.begin(), dz.end(), 0.);
          SolverControl control(1000, 1e-3 * rhs.l2_norm());
          SolverGMRES<Vector<double>>::AdditionalData data;
          data.max_basis_size        = 100;
          data.right_preconditioning = true;
          SolverGMRES<Vector<double>>(control, data)
            .solve(matrix, step_z, rhs, preconditioner);

          const std::vector<double> from  = z;
          const double              last  = error;
          double                    share = 1;
          for (;; share /= 2)
            {
              for (unsigned int a = 0; a < set.size(); ++a)
                z[set[a]] = from[set[a]] + share * step_z(a);
              error = residual(z, samples);
              if (error < (1 - 1e-4 * share) * last || share < 0.02)
                break;
            }
          if (error >= last)
            {
              // No better: the parts of the cells change sign one by one.
              z     = from;
              error = residual(z, samples);
              break;
            }
        }
      AssertThrow(error < 1e-5 * scale,
                  ExcMessage("The pressures that vary within the cells were "
                             "not found: refine the contact, or keep them "
                             "constant where it is not smooth."));

      std::vector<bool> next    = active;
      bool              changed = false;
      for (const unsigned int i : set)
        if (z[i] < -band_of_edge * varying->around(z, i).second)
          {
            next[i] = false;
            changed = true;
            ++exits[i];
          }
      if (!changed)
        for (unsigned int i = 0; i < N; ++i)
          if (!active[i] && exits[i] < most_exits)
            {
              const auto [value, slope] = varying->around(z, i);
              if (value > band_of_edge * slope ||
                  (gap[i] < -10 * std::max(accuracy, 1e-7 * scale) &&
                   exits[i] == 0))
                {
                  next[i] = true;
                  changed = true;
                  z[i]    = std::max(0., value);
                }
            }
      if (changed)
        {
          active = next;
          for (unsigned int i = 0; i < N; ++i)
            if (!active[i])
              z[i] = 0;
          continue;
        }
      solution.iterations += 1;
      if (iterative && learn(means) > tolerance)
        continue;
      solution.converged = true;
    }

  solution.pressure        = means;
  solution.sample_pressure = samples;
  solution.gap             = gap;
  solution.centre_pressure.assign(N, 0.);
  solution.force         = 0;
  solution.contact_area  = 0;
  solution.peak_pressure = 0;
  solution.active_cells  = set.size();
  for (const unsigned int i : set)
    solution.centre_pressure[i] = std::sqrt(std::max(0., z[i]));
  for (unsigned int i = 0; i < N; ++i)
    {
      solution.force += area[i] * means[i];
      for (unsigned int s = 0; s < varying->n_parts(); ++s)
        if (const double p = samples[i * varying->n_parts() + s]; p > 0)
          {
            solution.contact_area += varying->part_area(i, s);
            solution.peak_pressure = std::max(solution.peak_pressure, p);
          }
    }
}


std::vector<TwoBodyContact::Sample>
TwoBodyContact::samples(const Solution &solution) const
{
  AssertThrow(varying != nullptr,
              ExcMessage("Only with pressures that vary within the cells."));
  const unsigned int N = cells_A.size(), parts = varying->n_parts();
  AssertThrow(solution.pressure.size() == N,
              ExcMessage("The solution is of another contact."));
  std::vector<Sample> result;
  for (unsigned int i = 0; i < N; ++i)
    for (unsigned int s = 0; s < parts; ++s)
      result.push_back({varying->point(i, s),
                        varying->part_area(i, s),
                        i,
                        solution.sample_pressure.empty() ?
                          solution.pressure[i] :
                          solution.sample_pressure[i * parts + s]});
  return result;
}


std::vector<Tensor<1, 3>>
TwoBodyContact::relative_displacements(
  const std::vector<Tensor<1, 3>> &tractions,
  const double                     accuracy) const
{
  std::vector<Tensor<1, 3>> t_A(kelvin_A.n_cells()), t_B(kelvin_B.n_cells());
  for (unsigned int j = 0; j < cells_A.size(); ++j)
    {
      t_A[cells_A[j]] = tractions[j];
      for (const auto &[m, w] : W[j])
        t_B[m] += w / kelvin_B.area(m) * tractions[j];
    }
  const auto u_A = kelvin_A.solve(
    t_A, std::vector<Tensor<1, 3>>(kelvin_A.n_cells()), accuracy);
  const auto u_B = kelvin_B.solve(
    t_B, std::vector<Tensor<1, 3>>(kelvin_B.n_cells()), accuracy);
  std::vector<Tensor<1, 3>> result(cells_A.size());
  for (unsigned int i = 0; i < cells_A.size(); ++i)
    {
      result[i] = u_A[cells_A[i]];
      for (const auto &[l, w] : P[i])
        result[i] += w / area[i] * u_B[l];
    }
  return result;
}


FullMatrix<double>
TwoBodyContact::relative_compliance() const
{
  AssertThrow(!kelvin_A.is_multipole() && !kelvin_B.is_multipole(),
              ExcMessage("The compliance needs bodies with matrices."));
  const unsigned int        N = cells_A.size(), M = cells_B.size();
  FullMatrix<double>        C(3 * N, 3 * N);
  std::vector<unsigned int> position(kelvin_B.n_cells(),
                                     numbers::invalid_unsigned_int);
  for (unsigned int l = 0; l < M; ++l)
    position[cells_B[l]] = l;
  const auto response_A = axis_responses(kelvin_A, cells_A);
  const auto response_B = axis_responses(kelvin_B, cells_B);
  const auto mine       = my_range(N, comm);
  for (unsigned int j = mine.first; j < mine.second; ++j)
    for (unsigned int b = 0; b < 3; ++b)
      {
        std::vector<Tensor<1, 3>> u(M);
        for (const auto &[m, w] : W[j])
          for (unsigned int l = 0; l < M; ++l)
            u[l] += w / kelvin_B.area(m) * response_B[b][position[m]][l];
        for (unsigned int i = 0; i < N; ++i)
          {
            Tensor<1, 3> v = response_A[b][j][i];
            for (const auto &[l, w] : P[i])
              v += w / area[i] * u[position[l]];
            for (unsigned int a = 0; a < 3; ++a)
              C(3 * i + a, 3 * j + b) = v[a];
          }
      }
  if (Utilities::MPI::n_mpi_processes(comm) > 1)
    Utilities::MPI::sum(C, comm, C);
  return C;
}


FullMatrix<double>
TwoBodyContact::half_space_matrix() const
{
  AssertThrow(iterative, ExcMessage("C_0 belongs to the iterations."));
  const unsigned int N = cells_A.size();
  FullMatrix<double> C(N, N);
  for (unsigned int i = 0; i < N; ++i)
    for (const auto &[j, c] : near_rows[i])
      C(i, j) = c;
  if (Utilities::MPI::n_mpi_processes(comm) > 1)
    Utilities::MPI::sum(C, comm, C);
  for (unsigned int i = 0; i < N; ++i)
    for (unsigned int j = 0; j < N; ++j)
      if (i != j)
        C(i, j) += point_loads[j] / kelvin_A.centre(cells_A[i])
                                      .distance(kelvin_A.centre(cells_A[j]));
  return C;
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
  if (varying != nullptr)
    {
      vary_pressures(gap0, solution);
      AssertThrow(solution.converged,
                  ExcMessage("The iterations of the contact did not "
                             "converge."));
    }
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


std::pair<TwoBodyContact::Fields, TwoBodyContact::Fields>
TwoBodyContact::fields(const Solution     &solution,
                       const Tensor<1, 3> &approach) const
{
  AssertThrow(solution.pressure.size() == cells_A.size(),
              ExcMessage("The solution is of another contact."));
  std::vector<Tensor<1, 3>> prescribed_A(kelvin_A.n_cells()),
    prescribed_B(kelvin_B.n_cells());
  for (unsigned int i = 0; i < prescribed_A.size(); ++i)
    if (kelvin_A.is_dirichlet(i))
      prescribed_A[i] = approach;
  for (unsigned int j = 0; j < cells_A.size(); ++j)
    {
      prescribed_A[cells_A[j]] = solution.pressure[j] * n[j];
      for (const auto &[m, w] : W[j])
        prescribed_B[m] -= solution.pressure[j] * w / kelvin_B.area(m) * n[j];
    }
  const auto complete = [](const KelvinCollocation         &kelvin,
                           const std::vector<Tensor<1, 3>> &prescribed) {
    const auto unknown = kelvin.solve(prescribed);
    Fields     result{prescribed, prescribed};
    for (unsigned int i = 0; i < prescribed.size(); ++i)
      (kelvin.is_dirichlet(i) ? result.traction : result.displacement)[i] =
        unknown[i];
    return result;
  };
  return {complete(kelvin_A, prescribed_A), complete(kelvin_B, prescribed_B)};
}


DeformedContact::DeformedContact(const TwoBodyContact::Body           &A,
                                 const TwoBodyContact::Body           &B,
                                 const double                          kappa,
                                 const double                          band,
                                 const TwoBodyContact::AdditionalData &data)
  : A(A)
  , B(B)
  , kappa(kappa)
  , band(band)
  , data(data)
{
  AssertThrow(A.deformed == nullptr && B.deformed == nullptr,
              ExcMessage("From the undeformed bodies."));
  contact = std::make_unique<TwoBodyContact>(A, B, kappa, band, data);
}


void
DeformedContact::update(const TwoBodyContact::Solution &solution,
                        const Tensor<1, 3>             &approach)
{
  const auto [on_A, on_B] = contact->fields(solution, approach);
  const auto degree_of    = [](const Mapping<2, 3> &mapping) {
    const auto *polynomial = dynamic_cast<const MappingQ<2, 3> *>(&mapping);
    AssertThrow(polynomial != nullptr,
                ExcMessage("The deformed surfaces need a MappingQ."));
    return polynomial->get_degree();
  };
  // The contact keeps nothing of the surfaces.
  const DeformedSurface surface_A(A.triangulation,
                                  degree_of(A.mapping),
                                  A.kelvin,
                                  on_A.displacement),
    surface_B(B.triangulation,
              degree_of(B.mapping),
              B.kelvin,
              on_B.displacement);
  contact = std::make_unique<TwoBodyContact>(
    TwoBodyContact::Body{A.triangulation, A.mapping, A.kelvin, &surface_A},
    TwoBodyContact::Body{B.triangulation, B.mapping, B.kelvin, &surface_B},
    kappa,
    band,
    data);
}


std::vector<double>
DeformedContact::pressures(const TwoBodyContact::Solution &solution) const
{
  std::vector<double> p(A.kelvin.n_cells(), 0.);
  for (unsigned int k = 0; k < solution.pressure.size(); ++k)
    p[contact->candidates()[k]] = solution.pressure[k];
  return p;
}


TwoBodyContact::Solution
DeformedContact::solve(const Tensor<1, 3>  &approach,
                       const unsigned int   steps,
                       const double         tolerance,
                       std::vector<double> *changes)
{
  auto solution = contact->solve(approach);
  auto last     = pressures(solution);
  if (changes != nullptr)
    changes->clear();
  for (unsigned int step = 0; step < steps; ++step)
    {
      update(solution, approach);
      solution        = contact->solve(approach);
      const auto next = pressures(solution);
      double     difference = 0, norm = 0;
      for (unsigned int i = 0; i < next.size(); ++i)
        {
          difference +=
            A.kelvin.area(i) * (next[i] - last[i]) * (next[i] - last[i]);
          norm += A.kelvin.area(i) * next[i] * next[i];
        }
      last                = next;
      const double change = norm > 0 ? std::sqrt(difference / norm) : 0.;
      if (changes != nullptr)
        changes->push_back(change);
      if (change < tolerance)
        break;
    }
  return solution;
}
