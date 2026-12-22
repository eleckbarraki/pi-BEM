#include "deformed_surface.h"

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/parallel.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/lapack_full_matrix.h>

#include <deal.II/numerics/rtree.h>

#include <algorithm>
#include <cmath>
#include <map>

DeformedSurface::DeformedSurface(
  const Triangulation<2, 3>       &reference,
  const unsigned int               mapping_degree,
  const KelvinCollocation         &kelvin,
  const std::vector<Tensor<1, 3>> &displacements)
  : reference(reference)
  , at_centres(displacements)
  , fe(2)
  , dof_handler(reference)
  , moved_mapping(mapping_degree)
{
  const unsigned int N = kelvin.n_cells();
  AssertThrow(displacements.size() == N && reference.n_active_cells() == N,
              ExcMessage("One displacement for each cell of the body."));
  dof_handler.distribute_dofs(fe);
  std::vector<Triangulation<2, 3>::active_cell_iterator> cells;
  std::vector<double>                                    diameters;
  std::vector<std::pair<BoundingBox<3>, unsigned int>>   boxes;
  double                                                 largest = 0;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      const unsigned int i = cell->active_cell_index();
      cells.push_back(cell);
      diameters.push_back(cell->diameter());
      largest = std::max(largest, diameters.back());
      nodes.emplace_back(fe.n_dofs_per_cell());
      cell->get_dof_indices(nodes.back());
      boxes.emplace_back(BoundingBox<3>({kelvin.centre(i), kelvin.centre(i)}),
                         i);
    }
  const auto tree = pack_rtree(boxes);

  // The fits of the cells of this process, at the nodes.
  const unsigned int n_nodes = fe.n_dofs_per_cell();
  const MPI_Comm     comm    = kelvin.communicator();
  const std::size_t  rank    = Utilities::MPI::this_mpi_process(comm),
                    ranks    = Utilities::MPI::n_mpi_processes(comm);
  const unsigned int first = N * rank / ranks, last = N * (rank + 1) / ranks;
  const MappingQ<2, 3>  undeformed(mapping_degree);
  std::vector<double>   fits(std::size_t(3 * n_nodes) * N, 0.);
  parallel::apply_to_subranges(
    first,
    last,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int j = begin; j < end; ++j)
        {
          const Tensor<1, 3> &normal = kelvin.normal(j);
          Tensor<1, 3>        axis;
          axis[std::abs(normal[0]) < 0.6 ? 0 : 1] = 1;
          Tensor<1, 3> e1 = cross_product_3d(normal, axis);
          e1 /= e1.norm();
          const Tensor<1, 3> e2       = cross_product_3d(normal, e1);
          const auto         monomials = [&](const Point<3> &x) {
            const Tensor<1, 3> d = x - kelvin.centre(j);
            const double       s = d * e1 / diameters[j],
                         t       = d * e2 / diameters[j];
            return std::array<double, 5>{{s, t, s * s, s * t, t * t}};
          };
          // On a uniform mesh of squares the twenty cells around j; farther
          // ones where they are too few.
          std::vector<unsigned int> around;
          for (double reach = 0.8; reach < 6 && around.size() < 12;
               reach *= 1.4)
            {
              around.clear();
              BoundingBox<3> box({kelvin.centre(j), kelvin.centre(j)});
              box.extend(reach * (diameters[j] + largest));
              std::vector<std::pair<BoundingBox<3>, unsigned int>> hits;
              tree.query(boost::geometry::index::intersects(box),
                         std::back_inserter(hits));
              for (const auto &hit : hits)
                {
                  const unsigned int k = hit.second;
                  if (k != j && kelvin.normal(k) * normal > 0.5 &&
                      kelvin.centre(k).distance(kelvin.centre(j)) <
                        reach * (diameters[j] + diameters[k]))
                    around.push_back(k);
                }
            }
          if (around.empty())
            {
              for (unsigned int v = 0; v < n_nodes; ++v)
                for (unsigned int c = 0; c < 3; ++c)
                  fits[3 * (std::size_t(j) * n_nodes + v) + c] =
                    at_centres[j][c];
              continue;
            }
          std::sort(around.begin(), around.end());
          LAPACKFullMatrix<double>  moments(5, 5);
          std::array<Vector<double>, 3> rhs;
          for (auto &r : rhs)
            r.reinit(5);
          for (const unsigned int k : around)
            {
              const auto   m = monomials(kelvin.centre(k));
              const double w = 1. / (m[2] + m[4]);
              for (unsigned int a = 0; a < 5; ++a)
                {
                  for (unsigned int b = 0; b < 5; ++b)
                    moments(a, b) += w * m[a] * m[b];
                  for (unsigned int c = 0; c < 3; ++c)
                    rhs[c](a) += w * m[a] * (at_centres[k][c] -
                                             at_centres[j][c]);
                }
            }
          // Where the cells do not tell a coefficient, as the second
          // derivative across a face one cell wide, it is zero.
          moments.compute_inverse_svd(1e-6);
          std::array<Vector<double>, 3> coefficients;
          for (unsigned int c = 0; c < 3; ++c)
            {
              coefficients[c].reinit(5);
              moments.vmult(coefficients[c], rhs[c]);
            }
          for (unsigned int v = 0; v < n_nodes; ++v)
            {
              const auto m = monomials(
                undeformed.transform_unit_to_real_cell(
                  cells[j], fe.get_unit_support_points()[v]));
              for (unsigned int c = 0; c < 3; ++c)
                {
                  double value = at_centres[j][c];
                  for (unsigned int a = 0; a < 5; ++a)
                    value += coefficients[c](a) * m[a];
                  fits[3 * (std::size_t(j) * n_nodes + v) + c] = value;
                }
            }
        }
    },
    16);
  Utilities::MPI::sum(fits, comm, fits);

  std::array<Vector<double>, 3> field;
  for (auto &component : field)
    component.reinit(dof_handler.n_dofs());
  std::vector<unsigned int> count(dof_handler.n_dofs(), 0);
  for (unsigned int j = 0; j < N; ++j)
    for (unsigned int v = 0; v < n_nodes; ++v)
      {
        ++count[nodes[j][v]];
        for (unsigned int c = 0; c < 3; ++c)
          field[c](nodes[j][v]) +=
            fits[3 * (std::size_t(j) * n_nodes + v) + c];
      }
  AffineConstraints<double> hanging;
  DoFTools::make_hanging_node_constraints(dof_handler, hanging);
  hanging.close();
  at_nodes.resize(dof_handler.n_dofs());
  for (unsigned int c = 0; c < 3; ++c)
    {
      for (unsigned int i = 0; i < count.size(); ++i)
        field[c](i) /= count[i];
      hanging.distribute(field[c]);
      for (unsigned int i = 0; i < count.size(); ++i)
        at_nodes[i][c] = field[c](i);
    }

  moved.copy_triangulation(reference);
  move(moved, moved_mapping);
}


Tensor<1, 3>
DeformedSurface::displacement(const unsigned int cell,
                              const Point<2>    &xi) const
{
  Tensor<1, 3> sum;
  for (unsigned int v = 0; v < nodes[cell].size(); ++v)
    sum += fe.shape_value(v, xi) * at_nodes[nodes[cell][v]];
  return sum;
}


void
DeformedSurface::move(Triangulation<2, 3> &mesh,
                      MappingQCache<2, 3> &mapping) const
{
  // The active cells of the undeformed mesh by level and index, which a copy
  // keeps when it is refined.
  std::map<std::pair<int, int>, unsigned int> number;
  for (const auto &cell : reference.active_cell_iterators())
    number[{cell->level(), cell->index()}] = cell->active_cell_index();

  const MappingQ<2, 3> undeformed(mapping.get_degree());
  const FE_Q<2, 3>     support(mapping.get_degree());
  const auto          &unit = support.get_unit_support_points();
  std::map<std::pair<int, int>, std::vector<Point<3>>> points;
  std::vector<Point<3>> vertices(mesh.get_vertices());
  for (const auto &cell : mesh.active_cell_iterators())
    {
      // Up to the cell of the undeformed mesh.
      std::vector<Point<2>>                 xi(unit);
      Triangulation<2, 3>::cell_iterator    parent = cell;
      auto hit = number.find({parent->level(), parent->index()});
      while (hit == number.end())
        {
          AssertThrow(parent->level() > 0,
                      ExcMessage("The mesh is no refinement of the "
                                 "undeformed one."));
          const auto   above = parent->parent();
          unsigned int child = 0;
          while (above->child(child) != parent)
            ++child;
          for (auto &x : xi)
            x = GeometryInfo<2>::child_to_cell_coordinates(
              x, child, above->refinement_case());
          parent = above;
          hit    = number.find({parent->level(), parent->index()});
        }
      auto &x = points[{cell->level(), cell->index()}];
      for (unsigned int v = 0; v < unit.size(); ++v)
        x.push_back(undeformed.transform_unit_to_real_cell(cell, unit[v]) +
                    displacement(hit->second, xi[v]));
      for (const unsigned int v : cell->vertex_indices())
        vertices[cell->vertex_index(v)] = x[v];
    }
  std::vector<bool> done(vertices.size(), false);
  for (const auto &cell : mesh.active_cell_iterators())
    for (const unsigned int v : cell->vertex_indices())
      if (!done[cell->vertex_index(v)])
        {
          done[cell->vertex_index(v)] = true;
          cell->vertex(v)             = vertices[cell->vertex_index(v)];
        }
  // The cells that are refined are not used; they get their corners.
  mapping.initialize(mesh,
                     [&](const Triangulation<2, 3>::cell_iterator &cell) {
                       const auto hit =
                         points.find({cell->level(), cell->index()});
                       if (hit != points.end() && cell->is_active())
                         return hit->second;
                       return std::vector<Point<3>>(unit.size(),
                                                    cell->vertex(0));
                     });
}
