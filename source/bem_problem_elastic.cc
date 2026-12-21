// Linear elastostatics of the deformable bodies by the collocation boundary
// element method of BEMProblem: Somigliana's identity with Kelvin's
// fundamental solution, with the finite element, the mapping and the
// quadrature rules of the scalar problem. The documentation is in
// bem_problem.h, with the declarations.

#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>

#include <deal.II/fe/mapping_q.h>

#include <algorithm>
#include <cmath>

#include "../include/bem_problem.h"
#include "../include/closest_point_on_cell.h"

namespace
{
  // Kelvin's fundamental solution at r = y - x, with n the normal at y out
  // of the body: U (displacement) and T (traction), without their constant
  // factors 1 / (16 pi mu (1 - nu)) and -1 / (8 pi (1 - nu)).
  template <int dim>
  void
  kelvin_kernels(const Tensor<1, dim> &R,
                 const Tensor<1, dim> &n,
                 const double          nu,
                 double (&U)[dim][dim],
                 double (&T)[dim][dim])
  {
    const double         r    = R.norm();
    const Tensor<1, dim> e    = R / r;
    const double         drdn = e * n;
    for (unsigned int a = 0; a < dim; ++a)
      for (unsigned int b = 0; b < dim; ++b)
        {
          const double delta = a == b ? 1. : 0.;
          U[a][b]            = ((3 - 4 * nu) * delta + e[a] * e[b]) / r;
          T[a][b]            = (drdn * ((1 - 2 * nu) * delta + 3 * e[a] * e[b]) -
                     (1 - 2 * nu) * (e[a] * n[b] - e[b] * n[a])) /
                    (r * r);
        }
  }
} // namespace


template <int dim>
void
BEMProblem<dim>::setup_elastic_problem(
  const std::set<types::material_id> &materials,
  const double                        young_modulus,
  const double                        poisson_ratio,
  const double                        edge_angle)
{
  AssertThrow(dim == 3,
              ExcMessage("The elastic problem is implemented in 3D only."));
  AssertThrow(young_modulus > 0 && poisson_ratio > -1 && poisson_ratio < 0.5,
              ExcMessage("Kelvin's solution needs E > 0, -1 < nu < 1/2."));
  AssertThrow(fe && fe->has_support_points(),
              ExcMessage("The elastic problem collocates at the support "
                         "points of the scalar finite element."));
  elastic_materials = materials;
  elastic_mu        = young_modulus / (2 * (1 + poisson_ratio));
  elastic_nu        = poisson_ratio;

  // The degrees of freedom and the geometry of the mesh as it is now.
  elastic_dh.reinit(comp_dom.tria);
  elastic_dh.distribute_dofs(*fe);
  elastic_mapping =
    std::make_unique<MappingQ<dim - 1, dim>>(std::max(1u, mapping_degree));
  const FiniteElement<dim - 1, dim> &fe       = elastic_dh.get_fe();
  const Mapping<dim - 1, dim>       &mapping  = *elastic_mapping;
  const DoFHandler<dim - 1, dim>    &dofs_of  = elastic_dh;

  const auto in_body = [&](const cell_it &cell) {
    return materials.empty() || materials.count(cell->material_id()) > 0;
  };

  // The normals out of the enclosed region: int n . (x - x0) = 3 |Omega| > 0.
  {
    FEValues<dim - 1, dim> values(mapping,
                                  fe,
                                  QGauss<dim - 1>(4),
                                  update_quadrature_points |
                                    update_normal_vectors | update_JxW_values);
    Point<dim> centroid;
    double     area = 0;
    for (const auto &cell : dofs_of.active_cell_iterators())
      if (in_body(cell))
        {
          values.reinit(cell);
          for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
            {
              centroid += values.JxW(q) * values.quadrature_point(q);
              area += values.JxW(q);
            }
        }
    AssertThrow(area > 0, ExcMessage("No cell of the elastic body."));
    centroid /= area;
    double flux = 0;
    for (const auto &cell : dofs_of.active_cell_iterators())
      if (in_body(cell))
        {
          values.reinit(cell);
          for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
            flux += values.JxW(q) * (values.normal_vector(q) *
                                     (values.quadrature_point(q) - centroid));
        }
    elastic_normal_sign = flux > 0 ? 1. : -1.;
  }

  // The cells of each degree of freedom, with their normals there.
  struct Incidence
  {
    unsigned int   cell;
    unsigned int   local;
    Tensor<1, dim> normal;
  };
  std::vector<std::vector<Incidence>> incidences(dofs_of.n_dofs());
  std::vector<Point<dim>>             points(dofs_of.n_dofs());
  {
    const Quadrature<dim - 1> support(fe.get_unit_support_points());
    FEValues<dim - 1, dim>    values(mapping,
                                  fe,
                                  support,
                                  update_quadrature_points |
                                    update_normal_vectors);
    std::vector<types::global_dof_index> dofs(fe.dofs_per_cell);
    for (const auto &cell : dofs_of.active_cell_iterators())
      if (in_body(cell))
        {
          values.reinit(cell);
          cell->get_dof_indices(dofs);
          for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
            {
              incidences[dofs[j]].push_back(
                {cell->active_cell_index(),
                 j,
                 elastic_normal_sign * values.normal_vector(j)});
              points[dofs[j]] = values.quadrature_point(j);
            }
        }
  }

  // One node for each group of cells of a degree of freedom whose normals
  // are within edge_angle of the first normal of the group.
  const double cos_edge = std::cos(edge_angle * numbers::PI / 180.);
  elastic_nodes.clear();
  elastic_cell_nodes.assign(comp_dom.tria.n_active_cells(), {});
  for (const auto &cell : dofs_of.active_cell_iterators())
    if (in_body(cell))
      elastic_cell_nodes[cell->active_cell_index()].assign(
        fe.dofs_per_cell, numbers::invalid_unsigned_int);
  std::vector<std::vector<unsigned int>> dof_nodes(dofs_of.n_dofs());
  for (types::global_dof_index d = 0; d < dofs_of.n_dofs(); ++d)
    {
      std::vector<Tensor<1, dim>> first_normals, sums;
      for (const Incidence &incidence : incidences[d])
        {
          unsigned int g = 0;
          while (g < first_normals.size() &&
                 first_normals[g] * incidence.normal < cos_edge)
            ++g;
          if (g == first_normals.size())
            {
              first_normals.push_back(incidence.normal);
              sums.push_back(Tensor<1, dim>());
              dof_nodes[d].push_back(elastic_nodes.size());
              ElasticNode node;
              node.dof   = d;
              node.point = points[d];
              node.first = elastic_nodes.size();
              elastic_nodes.push_back(node);
            }
          sums[g] += incidence.normal;
          elastic_cell_nodes[incidence.cell][incidence.local] =
            dof_nodes[d][g];
        }
      for (unsigned int g = 0; g < sums.size(); ++g)
        elastic_nodes[dof_nodes[d][g]].normal = sums[g] / sums[g].norm();
    }

  // The collocated node of each point: the first of the nodes of the
  // degrees of freedom at that point (one, unless the mesh has separate
  // vertices there), found by sorting the points.
  {
    std::vector<types::global_dof_index> sorted;
    for (types::global_dof_index d = 0; d < dofs_of.n_dofs(); ++d)
      if (!dof_nodes[d].empty())
        sorted.push_back(d);
    std::sort(sorted.begin(), sorted.end(), [&](const auto a, const auto b) {
      for (unsigned int c = 0; c < dim; ++c)
        if (points[a][c] != points[b][c])
          return points[a][c] < points[b][c];
      return a < b;
    });
    double size = 0;
    for (const auto d : sorted)
      size = std::max(size, points[d].norm());
    const double tolerance = 1e-10 * (1 + size);
    for (std::size_t k = 0; k < sorted.size();)
      {
        std::size_t end = k + 1;
        while (end < sorted.size() &&
               points[sorted[end]].distance(points[sorted[k]]) < tolerance)
          ++end;
        unsigned int first = numbers::invalid_unsigned_int;
        for (std::size_t m = k; m < end; ++m)
          first = std::min(first, dof_nodes[sorted[m]][0]);
        for (std::size_t m = k; m < end; ++m)
          for (const unsigned int n : dof_nodes[sorted[m]])
            elastic_nodes[n].first = first;
        k = end;
      }
  }

  // The hanging nodes interpolate the nodes of their edge; at an edge of
  // the body, the node of each master whose normal is the closest.
  AffineConstraints<double> hanging;
  DoFTools::make_hanging_node_constraints(dofs_of, hanging);
  hanging.close();
  unsigned int n_hanging = 0, n_split = 0;
  for (unsigned int n = 0; n < elastic_nodes.size(); ++n)
    {
      ElasticNode &node = elastic_nodes[n];
      if (node.first != n)
        ++n_split;
      if (!hanging.is_constrained(node.dof))
        continue;
      ++n_hanging;
      AssertThrow(node.first == n,
                  ExcMessage("A hanging node at an edge of the body."));
      for (const auto &[master, weight] :
           *hanging.get_constraint_entries(node.dof))
        {
          AssertThrow(!dof_nodes[master].empty(),
                      ExcMessage("A hanging node of the elastic body "
                                 "depends on a node outside it."));
          unsigned int best = dof_nodes[master][0];
          for (const unsigned int m : dof_nodes[master])
            if (elastic_nodes[m].normal * node.normal >
                elastic_nodes[best].normal * node.normal)
              best = m;
          node.constraints.emplace_back(best, weight);
        }
    }

  // The node of every vertex, the number of every cell of the body, and
  // the shape functions at the centre of a cell.
  elastic_vertex_node.assign(comp_dom.tria.n_vertices(),
                             numbers::invalid_unsigned_int);
  elastic_cell_index.assign(comp_dom.tria.n_active_cells(),
                            numbers::invalid_unsigned_int);
  {
    unsigned int                         n_cells = 0;
    std::vector<types::global_dof_index> dofs(fe.dofs_per_cell);
    for (const auto &cell : dofs_of.active_cell_iterators())
      if (in_body(cell))
        {
          elastic_cell_index[cell->active_cell_index()] = n_cells++;
          cell->get_dof_indices(dofs);
          for (const unsigned int v : cell->vertex_indices())
            {
              const auto   dof = cell->vertex_dof_index(v, 0);
              unsigned int j   = 0;
              while (dofs[j] != dof)
                ++j;
              elastic_vertex_node[cell->vertex_index(v)] =
                elastic_nodes[elastic_cell_nodes[cell->active_cell_index()][j]]
                  .first;
            }
        }
  }
  Point<dim - 1> centre;
  for (unsigned int c = 0; c < dim - 1; ++c)
    centre[c] = 0.5;
  elastic_centre_shapes.resize(fe.dofs_per_cell);
  for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
    elastic_centre_shapes[j] = fe.shape_value(j, centre);

  // The integrals of the shape functions times the normal.
  elastic_node_normal_integrals.assign(elastic_nodes.size(), Tensor<1, dim>());
  {
    FEValues<dim - 1, dim> values(mapping,
                                  fe,
                                  QGauss<dim - 1>(fe.degree + 2),
                                  update_values | update_normal_vectors |
                                    update_JxW_values);
    for (const auto &cell : dofs_of.active_cell_iterators())
      if (in_body(cell))
        {
          values.reinit(cell);
          const auto &cell_nodes =
            elastic_cell_nodes[cell->active_cell_index()];
          for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
            for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
              elastic_node_normal_integrals[cell_nodes[j]] +=
                values.shape_value(j, q) * values.JxW(q) *
                elastic_normal_sign * values.normal_vector(q);
        }
    for (unsigned int n = 0; n < elastic_nodes.size(); ++n)
      if (!elastic_nodes[n].constraints.empty())
        {
          for (const auto &[master, weight] : elastic_nodes[n].constraints)
            elastic_node_normal_integrals[master] +=
              weight * elastic_node_normal_integrals[n];
          elastic_node_normal_integrals[n] = Tensor<1, dim>();
        }
  }

  elastic_free_index.assign(elastic_nodes.size(),
                            numbers::invalid_unsigned_int);
  unsigned int n_free = 0;
  for (unsigned int n = 0; n < elastic_nodes.size(); ++n)
    if (elastic_nodes[n].constraints.empty())
      elastic_free_index[n] = n_free++;

  elastic_H.reinit(0, 0);
  elastic_G.reinit(0, 0);
  elastic_G_cells.reinit(0, 0);
  elastic_known.reinit(0, 0);
  elastic_dirichlet.clear();
  pcout << "Elastic problem: " << elastic_nodes.size() << " nodes, "
        << n_split << " of them doubled at edges, " << n_hanging
        << " hanging; " << 3 * n_free << " unknowns" << std::endl;
}


template <int dim>
void
BEMProblem<dim>::assemble_elastic_system()
{
  AssertThrow(dim == 3,
              ExcMessage("The elastic problem is implemented in 3D only."));
  AssertThrow(!elastic_nodes.empty(),
              ExcMessage("Call setup_elastic_problem() first."));
  Timer timer;

  const unsigned int N  = elastic_nodes.size();
  const double       nu = elastic_nu;
  const double       cu = 1. / (16 * numbers::PI * elastic_mu * (1 - nu));
  const double       ct = -1. / (8 * numbers::PI * (1 - nu));
  const FiniteElement<dim - 1, dim> &fe      = elastic_dh.get_fe();
  const Mapping<dim - 1, dim>       &mapping = *elastic_mapping;
  unsigned int                       n_cells = 0;
  for (const unsigned int c : elastic_cell_index)
    n_cells += c != numbers::invalid_unsigned_int;
  elastic_H.reinit(dim * N, dim * N);
  elastic_G.reinit(dim * N, dim * N);
  elastic_G_cells.reinit(dim * N, dim * n_cells);

  // The collocated rows: the first node of each point, if not hanging.
  std::vector<unsigned int> rows;
  for (unsigned int n = 0; n < N; ++n)
    if (elastic_nodes[n].first == n && elastic_nodes[n].constraints.empty())
      rows.push_back(n);

  const unsigned int     n_local = fe.dofs_per_cell;
  FEValues<dim - 1, dim> regular(mapping,
                                 fe,
                                 *quadrature,
                                 update_values | update_normal_vectors |
                                   update_quadrature_points |
                                   update_JxW_values);

  // Adds the integrals of the kernels times the shape functions with the
  // rule of values to h and g (local node j, components a and b, j * dim *
  // dim + a * dim + b); T is skipped for the local node skip, U or T
  // entirely as asked.
  const auto integrate = [&](const FEValues<dim - 1, dim> &values,
                             const Point<dim>             &x,
                             const unsigned int            skip,
                             const bool                    with_U,
                             const bool                    with_T,
                             std::vector<double>          &h,
                             std::vector<double>          &g) {
    double U[dim][dim], T[dim][dim];
    for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
      {
        const Tensor<1, dim> n = elastic_normal_sign * values.normal_vector(q);
        kelvin_kernels<dim>(values.quadrature_point(q) - x, n, nu, U, T);
        for (unsigned int j = 0; j < n_local; ++j)
          {
            const double w = values.shape_value(j, q) * values.JxW(q);
            for (unsigned int a = 0; a < dim; ++a)
              for (unsigned int b = 0; b < dim; ++b)
                {
                  const unsigned int k = (j * dim + a) * dim + b;
                  if (with_U)
                    g[k] += cu * U[a][b] * w;
                  if (with_T && j != skip)
                    h[k] += ct * T[a][b] * w;
                }
          }
      }
  };

  std::vector<types::global_dof_index> dofs(n_local);
  for (const auto &cell : elastic_dh.active_cell_iterators())
    {
      const std::vector<unsigned int> &cell_nodes =
        elastic_cell_nodes[cell->active_cell_index()];
      if (cell_nodes.empty())
        continue;
      regular.reinit(cell);

      const auto integrate_rows = [&](const std::size_t begin,
                                      const std::size_t end) {
        std::vector<double> h(n_local * dim * dim), g(n_local * dim * dim);
        for (std::size_t r = begin; r < end; ++r)
          {
            const unsigned int i = rows[r];
            const Point<dim>  &x = elastic_nodes[i].point;
            std::fill(h.begin(), h.end(), 0.);
            std::fill(g.begin(), g.end(), 0.);

            // Singular: the cell has a node at the collocation point.
            unsigned int singular = numbers::invalid_unsigned_int;
            for (unsigned int j = 0; j < n_local; ++j)
              if (elastic_nodes[cell_nodes[j]].first == i)
                singular = j;

            if (singular != numbers::invalid_unsigned_int)
              {
                Quadrature<dim - 1> rule;
                if constexpr (dim == 3)
                  rule = QSplit<2>(QDuffy(singular_quadrature_order, 1.0),
                                   fe.get_unit_support_points()[singular]);
                FEValues<dim - 1, dim> values(mapping,
                                              fe,
                                              rule,
                                              update_values |
                                                update_normal_vectors |
                                                update_quadrature_points |
                                                update_JxW_values);
                values.reinit(cell);
                integrate(values, x, singular, true, true, h, g);
              }
            else
              {
                // Quasi-singular as in the scalar assembly.
                bool           quasi_singular = false;
                double         distance_ratio = 0;
                Point<dim - 1> projection;
                const double   diameter = cell->diameter();
                if ((x - cell->center()).norm() <=
                    (quasi_singular_distance_ratio + 1.0) * diameter)
                  {
                    ClosestPointOnCell<dim> closest(cell, fe, mapping, x);
                    projection     = closest.get_closest_reference_point();
                    distance_ratio = closest.min_distance / diameter;
                    quasi_singular =
                      distance_ratio < quasi_singular_distance_ratio;
                  }
                if (quasi_singular)
                  // The rule of the double layer (1 / r^2) for T, of the
                  // single layer (1 / r) for U.
                  for (const unsigned int exponent : {2u, 1u})
                    {
                      const Quadrature<dim - 1> rule =
                        get_quasi_singular_quadrature(cell,
                                                      mapping,
                                                      x,
                                                      projection,
                                                      exponent,
                                                      0,
                                                      distance_ratio);
                      FEValues<dim - 1, dim> values(mapping,
                                                    fe,
                                                    rule,
                                                    update_values |
                                                      update_normal_vectors |
                                                      update_quadrature_points |
                                                      update_JxW_values);
                      values.reinit(cell);
                      integrate(values,
                                x,
                                numbers::invalid_unsigned_int,
                                exponent == 1,
                                exponent == 2,
                                h,
                                g);
                    }
                else
                  integrate(regular,
                            x,
                            numbers::invalid_unsigned_int,
                            true,
                            true,
                            h,
                            g);
              }

            const unsigned int c =
              elastic_cell_index[cell->active_cell_index()];
            for (unsigned int j = 0; j < n_local; ++j)
              for (unsigned int a = 0; a < dim; ++a)
                for (unsigned int b = 0; b < dim; ++b)
                  {
                    const unsigned int k = (j * dim + a) * dim + b;
                    elastic_H(dim * i + a, dim * cell_nodes[j] + b) += h[k];
                    elastic_G(dim * i + a, dim * cell_nodes[j] + b) += g[k];
                    // The shape functions sum to one.
                    elastic_G_cells(dim * i + a, dim * c + b) += g[k];
                  }
          }
      };
      parallel::apply_to_subranges(std::size_t(0),
                                   rows.size(),
                                   integrate_rows,
                                   16);
    }

  // A rigid translation gives no traction: the diagonal block of each row
  // is minus the sum of the other blocks, those of the nodes at other
  // points (the columns of the nodes at the point were not integrated).
  // Then the columns of the hanging nodes go to the nodes they
  // interpolate.
  const auto finish_rows = [&](const std::size_t begin, const std::size_t end) {
    for (std::size_t r = begin; r < end; ++r)
      {
        const unsigned int i = rows[r];
        for (unsigned int a = 0; a < dim; ++a)
          for (unsigned int b = 0; b < dim; ++b)
            {
              double sum = 0;
              for (unsigned int j = 0; j < N; ++j)
                if (elastic_nodes[j].first != i)
                  sum += elastic_H(dim * i + a, dim * j + b);
                else
                  elastic_H(dim * i + a, dim * j + b) = 0;
              elastic_H(dim * i + a, dim * i + b) = -sum;
            }
        for (unsigned int h = 0; h < N; ++h)
          for (const auto &[master, weight] : elastic_nodes[h].constraints)
            for (unsigned int a = 0; a < dim; ++a)
              for (unsigned int b = 0; b < dim; ++b)
                {
                  elastic_H(dim * i + a, dim * master + b) +=
                    weight * elastic_H(dim * i + a, dim * h + b);
                  elastic_G(dim * i + a, dim * master + b) +=
                    weight * elastic_G(dim * i + a, dim * h + b);
                }
        for (unsigned int h = 0; h < N; ++h)
          if (!elastic_nodes[h].constraints.empty())
            for (unsigned int a = 0; a < dim; ++a)
              for (unsigned int b = 0; b < dim; ++b)
                {
                  elastic_H(dim * i + a, dim * h + b) = 0;
                  elastic_G(dim * i + a, dim * h + b) = 0;
                }
      }
  };
  parallel::apply_to_subranges(std::size_t(0), rows.size(), finish_rows, 16);

  pcout << "Elastic matrices assembled: " << rows.size()
        << " collocation points, " << timer.wall_time() << " s" << std::endl;
}


template <int dim>
void
BEMProblem<dim>::factorize_elastic_system(const std::vector<bool> &dirichlet)
{
  const unsigned int N = elastic_nodes.size();
  AssertThrow(dirichlet.size() == N, ExcMessage("One flag per elastic node."));
  AssertThrow(elastic_H.m() == dim * N,
              ExcMessage("Assemble the elastic system before factorising."));
  elastic_dirichlet = dirichlet;

  std::vector<unsigned int> free_nodes;
  for (unsigned int n = 0; n < N; ++n)
    if (elastic_free_index[n] != numbers::invalid_unsigned_int)
      free_nodes.push_back(n);
  const unsigned int M = dim * free_nodes.size();
  elastic_system.reinit(M, M);
  elastic_known.reinit(M, M);

  for (const unsigned int i : free_nodes)
    {
      const unsigned int p = dim * elastic_free_index[i];
      const unsigned int f = elastic_nodes[i].first;
      if (f == i)
        // Collocation: H u - G t = 0.
        for (const unsigned int j : free_nodes)
          {
            const unsigned int q = dim * elastic_free_index[j];
            for (unsigned int a = 0; a < dim; ++a)
              for (unsigned int b = 0; b < dim; ++b)
                {
                  const double h = elastic_H(dim * i + a, dim * j + b);
                  const double g = elastic_G(dim * i + a, dim * j + b);
                  if (dirichlet[j])
                    {
                      elastic_system(p + a, q + b) = -g;
                      elastic_known(p + a, q + b)  = h;
                    }
                  else
                    {
                      elastic_system(p + a, q + b) = h;
                      elastic_known(p + a, q + b)  = -g;
                    }
                }
          }
      else
        {
          // Continuity with the collocated node of the point: of the
          // displacement, or of the traction if both displacements are
          // prescribed.
          const unsigned int pf = dim * elastic_free_index[f];
          for (unsigned int a = 0; a < dim; ++a)
            if (dirichlet[i] && dirichlet[f])
              {
                elastic_system(p + a, p + a) = 1;
                elastic_system(p + a, pf + a) = -1;
              }
            else
              for (const auto &[node, sign] :
                   {std::make_pair(i, 1.), std::make_pair(f, -1.)})
                {
                  const unsigned int column =
                    dim * elastic_free_index[node] + a;
                  if (dirichlet[node])
                    elastic_known(p + a, column) += sign;
                  else
                    elastic_system(p + a, column) += sign;
                }
        }
    }
  elastic_system.compute_lu_factorization();
}


template <int dim>
void
BEMProblem<dim>::solve_elastic_system(
  const std::vector<Tensor<1, dim>> &prescribed,
  std::vector<Tensor<1, dim>>       &displacement,
  std::vector<Tensor<1, dim>>       &traction,
  const std::vector<Tensor<1, dim>> &cell_traction) const
{
  const unsigned int N = elastic_nodes.size();
  AssertThrow(prescribed.size() == N, ExcMessage("One value per node."));
  AssertThrow(elastic_dirichlet.size() == N,
              ExcMessage("Factorise the elastic system before solving."));
  AssertThrow(cell_traction.empty() ||
                cell_traction.size() == elastic_cell_index.size(),
              ExcMessage("One cell traction per active cell."));
  const unsigned int M = elastic_known.m();
  Vector<double>     known(M), unknown(M);
  for (unsigned int n = 0; n < N; ++n)
    if (elastic_free_index[n] != numbers::invalid_unsigned_int)
      for (unsigned int b = 0; b < dim; ++b)
        known(dim * elastic_free_index[n] + b) = prescribed[n][b];
  elastic_known.vmult(unknown, known);
  unknown *= -1;
  // The traction uniform on cells, on the right of H u - G t = 0 on the
  // collocated rows.
  if (!cell_traction.empty())
    for (unsigned int i = 0; i < N; ++i)
      if (elastic_nodes[i].first == i &&
          elastic_free_index[i] != numbers::invalid_unsigned_int)
        for (unsigned int cell = 0; cell < cell_traction.size(); ++cell)
          {
            const unsigned int c = elastic_cell_index[cell];
            if (c == numbers::invalid_unsigned_int ||
                cell_traction[cell].norm() == 0)
              continue;
            for (unsigned int a = 0; a < dim; ++a)
              for (unsigned int b = 0; b < dim; ++b)
                unknown(dim * elastic_free_index[i] + a) +=
                  elastic_G_cells(dim * i + a, dim * c + b) *
                  cell_traction[cell][b];
          }
  elastic_system.solve(unknown);

  displacement.assign(N, Tensor<1, dim>());
  traction.assign(N, Tensor<1, dim>());
  for (unsigned int n = 0; n < N; ++n)
    if (elastic_free_index[n] != numbers::invalid_unsigned_int)
      for (unsigned int b = 0; b < dim; ++b)
        {
          const double value = unknown(dim * elastic_free_index[n] + b);
          (elastic_dirichlet[n] ? displacement : traction)[n][b] =
            prescribed[n][b];
          (elastic_dirichlet[n] ? traction : displacement)[n][b] = value;
        }
  for (unsigned int n = 0; n < N; ++n)
    for (const auto &[master, weight] : elastic_nodes[n].constraints)
      {
        displacement[n] += weight * displacement[master];
        traction[n] += weight * traction[master];
      }
}


template <int dim>
std::vector<std::vector<Tensor<1, dim>>>
BEMProblem<dim>::elastic_cell_responses(
  const std::vector<unsigned int>   &sources,
  const std::vector<Tensor<1, dim>> &directions,
  const std::vector<unsigned int>   &targets) const
{
  const unsigned int N = elastic_nodes.size();
  AssertThrow(sources.size() == directions.size(),
              ExcMessage("One direction per source."));
  AssertThrow(elastic_dirichlet.size() == N,
              ExcMessage("Factorise the elastic system before solving."));
  const unsigned int       M = elastic_known.m();
  LAPACKFullMatrix<double> rhs(M, sources.size());
  for (unsigned int s = 0; s < sources.size(); ++s)
    {
      const unsigned int c = elastic_cell_index[sources[s]];
      AssertThrow(c != numbers::invalid_unsigned_int,
                  ExcMessage("A source cell outside the elastic body."));
      for (unsigned int i = 0; i < N; ++i)
        if (elastic_nodes[i].first == i &&
            elastic_free_index[i] != numbers::invalid_unsigned_int)
          for (unsigned int a = 0; a < dim; ++a)
            {
              double value = 0;
              for (unsigned int b = 0; b < dim; ++b)
                value += elastic_G_cells(dim * i + a, dim * c + b) *
                         directions[s][b];
              rhs(dim * elastic_free_index[i] + a, s) = value;
            }
    }
  elastic_system.solve(rhs);

  std::vector<std::vector<Tensor<1, dim>>> result(
    sources.size(), std::vector<Tensor<1, dim>>(targets.size()));
  std::vector<Tensor<1, dim>> u(N);
  for (unsigned int s = 0; s < sources.size(); ++s)
    {
      // The other loads are zero: so is the displacement of the Dirichlet
      // nodes.
      for (unsigned int n = 0; n < N; ++n)
        {
          u[n] = Tensor<1, dim>();
          if (elastic_free_index[n] != numbers::invalid_unsigned_int &&
              !elastic_dirichlet[n])
            for (unsigned int b = 0; b < dim; ++b)
              u[n][b] = rhs(dim * elastic_free_index[n] + b, s);
        }
      for (unsigned int n = 0; n < N; ++n)
        for (const auto &[master, weight] : elastic_nodes[n].constraints)
          u[n] += weight * u[master];
      for (unsigned int k = 0; k < targets.size(); ++k)
        result[s][k] = elastic_cell_centre_value(u, targets[k]);
    }
  return result;
}


template <int dim>
std::vector<std::vector<Tensor<1, dim>>>
BEMProblem<dim>::elastic_node_responses(
  const std::vector<unsigned int>   &sources,
  const std::vector<Tensor<1, dim>> &directions,
  const std::vector<unsigned int>   &targets) const
{
  const unsigned int N = elastic_nodes.size();
  AssertThrow(sources.size() == directions.size(),
              ExcMessage("One direction per source."));
  AssertThrow(elastic_dirichlet.size() == N,
              ExcMessage("Factorise the elastic system before solving."));
  // A unit known traction at a source: the right-hand side is minus its
  // column of the matrix of the known values.
  const unsigned int       M = elastic_known.m();
  LAPACKFullMatrix<double> rhs(M, sources.size());
  for (unsigned int s = 0; s < sources.size(); ++s)
    {
      const unsigned int j = sources[s];
      AssertThrow(elastic_free_index[j] != numbers::invalid_unsigned_int &&
                    !elastic_dirichlet[j],
                  ExcMessage("A source node is hanging or Dirichlet."));
      const unsigned int q = dim * elastic_free_index[j];
      for (unsigned int row = 0; row < M; ++row)
        {
          double value = 0;
          for (unsigned int b = 0; b < dim; ++b)
            value -= elastic_known(row, q + b) * directions[s][b];
          rhs(row, s) = value;
        }
    }
  elastic_system.solve(rhs);

  std::vector<std::vector<Tensor<1, dim>>> result(
    sources.size(), std::vector<Tensor<1, dim>>(targets.size()));
  for (unsigned int s = 0; s < sources.size(); ++s)
    for (unsigned int k = 0; k < targets.size(); ++k)
      {
        // A hanging target interpolates its masters; the Dirichlet nodes
        // do not move.
        const unsigned int t = targets[k];
        const auto         value_of = [&](const unsigned int n) {
          Tensor<1, dim> u;
          if (!elastic_dirichlet[n])
            for (unsigned int b = 0; b < dim; ++b)
              u[b] = rhs(dim * elastic_free_index[n] + b, s);
          return u;
        };
        if (elastic_nodes[t].constraints.empty())
          result[s][k] = value_of(t);
        else
          for (const auto &[master, weight] : elastic_nodes[t].constraints)
            result[s][k] += weight * value_of(master);
      }
  return result;
}


template <int dim>
std::vector<double>
BEMProblem<dim>::elastic_node_areas(const Tensor<1, dim> &direction) const
{
  std::vector<double> areas(elastic_nodes.size());
  for (unsigned int n = 0; n < areas.size(); ++n)
    areas[n] = std::abs(elastic_node_normal_integrals[n] * direction);
  return areas;
}


template <int dim>
Tensor<1, dim>
BEMProblem<dim>::elastic_cell_centre_value(
  const std::vector<Tensor<1, dim>> &nodal,
  const unsigned int                 cell) const
{
  const auto &nodes = elastic_cell_nodes[cell];
  AssertThrow(!nodes.empty(), ExcMessage("A cell outside the elastic body."));
  Tensor<1, dim> value;
  for (unsigned int j = 0; j < nodes.size(); ++j)
    value += elastic_centre_shapes[j] * nodal[nodes[j]];
  return value;
}


template <int dim>
std::vector<Tensor<1, dim>>
BEMProblem<dim>::elastic_vertex_values(
  const std::vector<Tensor<1, dim>> &nodal) const
{
  std::vector<Tensor<1, dim>> values(elastic_vertex_node.size());
  for (unsigned int v = 0; v < values.size(); ++v)
    if (elastic_vertex_node[v] != numbers::invalid_unsigned_int)
      values[v] = nodal[elastic_vertex_node[v]];
  return values;
}


template <int dim>
Tensor<1, dim>
BEMProblem<dim>::elastic_cell_normal(const unsigned int cell) const
{
  const auto &nodes = elastic_cell_nodes[cell];
  AssertThrow(!nodes.empty(), ExcMessage("A cell outside the elastic body."));
  Tensor<1, dim> normal;
  for (const unsigned int n : nodes)
    normal += elastic_nodes[n].normal;
  return normal / normal.norm();
}


template void
BEMProblem<2>::setup_elastic_problem(const std::set<types::material_id> &,
                                     const double,
                                     const double,
                                     const double);
template void
BEMProblem<3>::setup_elastic_problem(const std::set<types::material_id> &,
                                     const double,
                                     const double,
                                     const double);
template void
BEMProblem<2>::assemble_elastic_system();
template void
BEMProblem<3>::assemble_elastic_system();
template void
BEMProblem<2>::factorize_elastic_system(const std::vector<bool> &);
template void
BEMProblem<3>::factorize_elastic_system(const std::vector<bool> &);
template void
BEMProblem<2>::solve_elastic_system(const std::vector<Tensor<1, 2>> &,
                                    std::vector<Tensor<1, 2>> &,
                                    std::vector<Tensor<1, 2>> &,
                                    const std::vector<Tensor<1, 2>> &) const;
template std::vector<std::vector<Tensor<1, 2>>>
BEMProblem<2>::elastic_cell_responses(const std::vector<unsigned int> &,
                                      const std::vector<Tensor<1, 2>> &,
                                      const std::vector<unsigned int> &) const;
template std::vector<std::vector<Tensor<1, 2>>>
BEMProblem<2>::elastic_node_responses(const std::vector<unsigned int> &,
                                      const std::vector<Tensor<1, 2>> &,
                                      const std::vector<unsigned int> &) const;
template std::vector<double>
BEMProblem<2>::elastic_node_areas(const Tensor<1, 2> &) const;
template Tensor<1, 2>
BEMProblem<2>::elastic_cell_centre_value(const std::vector<Tensor<1, 2>> &,
                                         const unsigned int) const;
template std::vector<Tensor<1, 2>>
BEMProblem<2>::elastic_vertex_values(const std::vector<Tensor<1, 2>> &) const;
template Tensor<1, 2>
BEMProblem<2>::elastic_cell_normal(const unsigned int) const;
template void
BEMProblem<3>::solve_elastic_system(const std::vector<Tensor<1, 3>> &,
                                    std::vector<Tensor<1, 3>> &,
                                    std::vector<Tensor<1, 3>> &,
                                    const std::vector<Tensor<1, 3>> &) const;
template std::vector<std::vector<Tensor<1, 3>>>
BEMProblem<3>::elastic_cell_responses(const std::vector<unsigned int> &,
                                      const std::vector<Tensor<1, 3>> &,
                                      const std::vector<unsigned int> &) const;
template std::vector<std::vector<Tensor<1, 3>>>
BEMProblem<3>::elastic_node_responses(const std::vector<unsigned int> &,
                                      const std::vector<Tensor<1, 3>> &,
                                      const std::vector<unsigned int> &) const;
template std::vector<double>
BEMProblem<3>::elastic_node_areas(const Tensor<1, 3> &) const;
template Tensor<1, 3>
BEMProblem<3>::elastic_cell_centre_value(const std::vector<Tensor<1, 3>> &,
                                         const unsigned int) const;
template std::vector<Tensor<1, 3>>
BEMProblem<3>::elastic_vertex_values(const std::vector<Tensor<1, 3>> &) const;
template Tensor<1, 3>
BEMProblem<3>::elastic_cell_normal(const unsigned int) const;
