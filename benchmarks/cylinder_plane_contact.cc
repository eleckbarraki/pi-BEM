// A reference for tests/two_body_cylinder_contact.cc that uses neither
// boundary elements nor Hertz: the plane section, a unit circle cut 0.95
// above its centre on a block 2.2 by 2, by finite elements of degree two in
// plane strain on each body. Same kinematics as TwoBodyContact: small
// displacements, the gap along the vertical, the normal of the block, the
// pressures per length of the circle and constant on its sides.
//
// The compliance of the sides near the contact comes from one solution for
// each on each body, dealt out to the processes; then an active set for the
// force 300 per unit length. It prints the peak pressure, the half width
// from the second moment and the L2 distance to Hertz, and writes the
// pressures by side, "x0 x1 p", to cylinder_plane_contact.txt.
//
// Given the pressures in the middle of the test (its last argument), it
// prints their L2 distance to the reference averaged on the same cells.
//
//   cylinder_plane_contact <side of the cells in the contact> [profiles]
//
// Ratios to Hertz with sides of 0.0025: peak 1.0099, half width 0.9869, L2
// distance 3.1 percent (1.0098, 0.9868 and 3.3 with 0.005). With the parabola
// x^2 / 2 for the gap instead of the circle, on the same bodies, 1.0065,
// 0.9934 and 1.7 percent: the rest is their finite size. The memory is about
// 1 GB for each process with 0.005 and 3.3 GB with 0.0025.

#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <vector>

using namespace dealii;

namespace
{
  const double gap = 0.05, load = 300.;

  // A side of the circle: its load on the degrees of freedom of a body
  // under a unit pressure.
  using Load = std::vector<std::pair<types::global_dof_index, double>>;

  struct Body
  {
    Body(const double young, const double poisson)
      : young(young)
      , poisson(poisson)
      , mapping(3)
      , fe(FE_Q<2>(2), 2)
      , dof_handler(tria)
    {}

    // Cells of this side up to the distance strip from the point of contact,
    // growing beyond.
    void
    refine(const Point<2> &contact, const double strip, const double side)
    {
      for (bool changed = true; changed;)
        {
          changed = false;
          for (const auto &cell : tria.active_cell_iterators())
            {
              const double size =
                std::min(0.1,
                         side + 0.2 * std::max(0.,
                                               cell->center().distance(
                                                 contact) -
                                                 strip));
              if (cell->diameter() / std::sqrt(2.) > 1.01 * size)
                {
                  cell->set_refine_flag();
                  changed = true;
                }
            }
          tria.execute_coarsening_and_refinement();
        }
    }

    // The stiffness in plane strain, factorised, held at the height held.
    void
    assemble(const double held)
    {
      for (const auto &cell : tria.active_cell_iterators())
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary() && std::abs(face->center()[1] - held) < 1e-8)
            face->set_boundary_id(1);
      dof_handler.distribute_dofs(fe);
      DoFTools::make_hanging_node_constraints(dof_handler, constraints);
      DoFTools::make_zero_boundary_constraints(dof_handler, 1, constraints);
      constraints.close();
      DynamicSparsityPattern dsp(dof_handler.n_dofs());
      DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
      sparsity.copy_from(dsp);
      matrix.reinit(sparsity);
      const double lambda =
                     young * poisson / ((1 + poisson) * (1 - 2 * poisson)),
                   mu = young / (2 * (1 + poisson));
      const QGauss<2>    rule(3);
      FEValues<2>        values(mapping,
                         fe,
                         rule,
                         update_gradients | update_JxW_values);
      const unsigned int n = fe.n_dofs_per_cell();
      FullMatrix<double> local(n, n);
      std::vector<types::global_dof_index> dofs(n);
      const FEValuesExtractors::Vector     u(0);
      for (const auto &cell : dof_handler.active_cell_iterators())
        {
          values.reinit(cell);
          local = 0;
          for (const unsigned int q : values.quadrature_point_indices())
            for (unsigned int i = 0; i < n; ++i)
              {
                const auto   e = values[u].symmetric_gradient(i, q);
                const double d = values[u].divergence(i, q);
                for (unsigned int j = 0; j < n; ++j)
                  local(i, j) +=
                    (2 * mu * (e * values[u].symmetric_gradient(j, q)) +
                     lambda * d * values[u].divergence(j, q)) *
                    values.JxW(q);
              }
          cell->get_dof_indices(dofs);
          constraints.distribute_local_to_global(local, dofs, matrix);
        }
      inverse.initialize(matrix);
    }

    // The products l_i . K^{-1} l_j of the loads, the columns of this process.
    void
    add_compliance(const std::vector<Load> &loads, FullMatrix<double> &C) const
    {
      const unsigned int rank  = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD),
                         ranks = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
      Vector<double> x(dof_handler.n_dofs());
      for (unsigned int j = rank; j < loads.size(); j += ranks)
        {
          x = 0;
          for (const auto &[dof, value] : loads[j])
            x(dof) += value;
          constraints.condense(x);
          inverse.solve(x);
          constraints.distribute(x);
          for (unsigned int i = 0; i < loads.size(); ++i)
            for (const auto &[dof, value] : loads[i])
              C(i, j) += value * x(dof);
        }
    }

    const double                 young, poisson;
    Triangulation<2>             tria;
    const MappingQ<2>            mapping;
    const FESystem<2>            fe;
    DoFHandler<2>                dof_handler;
    AffineConstraints<double>    constraints;
    SparsityPattern              sparsity;
    SparseMatrix<double>         matrix;
    mutable SparseDirectUMFPACK  inverse;
  };


  // The section of make_cylinder() in the test.
  void
  make_circle(Triangulation<2> &tria)
  {
    const double                r = std::sqrt(0.5), s = 0.35, sine = 0.3125;
    const double                cosine   = std::sqrt(1 - sine * sine);
    const std::vector<Point<2>> vertices = {{-r, -r},
                                            {r, -r},
                                            {-sine, cosine},
                                            {sine, cosine},
                                            {-s, -s},
                                            {s, -s},
                                            {-s, s},
                                            {s, s}};
    std::vector<CellData<2>>    cells(5);
    cells[0].vertices = {4, 5, 6, 7};
    cells[1].vertices = {0, 1, 4, 5};
    cells[2].vertices = {0, 4, 2, 6};
    cells[3].vertices = {5, 1, 7, 3};
    cells[4].vertices = {6, 7, 2, 3};
    GridTools::consistently_order_cells(cells);
    tria.create_triangulation(vertices, cells, SubCellData());
    GridTools::shift(Tensor<1, 2>({0., gap + 1}), tria);
    for (const auto &cell : tria.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary() && face->center()[1] < gap + 1.9)
          face->set_manifold_id(1);
    tria.set_manifold(1, SphericalManifold<2>(Point<2>(0., gap + 1)));
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  const bool   root = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;
  const double side = argc > 1 ? std::atof(argv[1]) : 0.005;

  Body A(7000., 0.3), B(70000., 0.45);
  const double modulus =
    1. / ((1 - A.poisson * A.poisson) / A.young +
          (1 - B.poisson * B.poisson) / B.young);
  const double p0 = std::sqrt(load * modulus / numbers::PI),
               a0 = 2 * load / (numbers::PI * p0);
  make_circle(A.tria);
  A.refine(Point<2>(0., gap), 1.2 * a0, side);
  A.assemble(gap + 1 + std::sqrt(1 - 0.3125 * 0.3125));
  GridGenerator::subdivided_hyper_rectangle(B.tria,
                                            {11, 10},
                                            Point<2>(-1.1, -2.),
                                            Point<2>(1.1, 0.));
  B.refine(Point<2>(), 1.2 * a0, side);
  B.assemble(-2.);

  // The faces of the block on top, by their right end.
  std::map<double, DoFHandler<2>::active_cell_iterator> top;
  for (const auto &cell : B.dof_handler.active_cell_iterators())
    for (const auto &face : cell->face_iterators())
      if (face->at_boundary() && std::abs(face->center()[1]) < 1e-10)
        top[std::max(face->vertex(0)[0], face->vertex(1)[0])] = cell;

  // The sides of the circle near the contact, by their left end, with their
  // loads on both bodies and the mean of the gap.
  struct Side
  {
    double x0, x1, length, h;
    Load   on_A, on_B;
  };
  std::vector<Side>                    sides;
  const QGauss<1>                      rule(6);
  FEFaceValues<2>                      values(A.mapping,
                         A.fe,
                         rule,
                         update_values | update_quadrature_points |
                           update_JxW_values);
  std::vector<types::global_dof_index> dofs(A.fe.n_dofs_per_cell());
  for (const auto &cell : A.dof_handler.active_cell_iterators())
    for (const unsigned int f : cell->face_indices())
      {
        const auto face = cell->face(f);
        if (!face->at_boundary() || face->center()[1] > gap + 0.5 ||
            std::abs(face->center()[0]) > 1.15 * a0)
          continue;
        Side s{std::min(face->vertex(0)[0], face->vertex(1)[0]),
               std::max(face->vertex(0)[0], face->vertex(1)[0]),
               0.,
               0.,
               {},
               {}};
        values.reinit(cell, f);
        cell->get_dof_indices(dofs);
        std::map<types::global_dof_index, double> on_A, on_B;
        for (const unsigned int q : values.quadrature_point_indices())
          {
            const Point<2> x = values.quadrature_point(q);
            const double   w = values.JxW(q);
            s.length += w;
            s.h += w * x[1];
            for (unsigned int i = 0; i < dofs.size(); ++i)
              if (A.fe.system_to_component_index(i).first == 1)
                on_A[dofs[i]] += w * values.shape_value_component(i, q, 1);
            const auto     below = top.lower_bound(x[0])->second;
            const Point<2> xi    = B.mapping.transform_real_to_unit_cell(
              below, Point<2>(x[0], 0.));
            std::vector<types::global_dof_index> dofs_B(dofs.size());
            below->get_dof_indices(dofs_B);
            for (unsigned int i = 0; i < dofs.size(); ++i)
              if (B.fe.system_to_component_index(i).first == 1)
                on_B[dofs_B[i]] += w * B.fe.shape_value_component(i, xi, 1);
          }
        s.h /= s.length;
        s.on_A.assign(on_A.begin(), on_A.end());
        s.on_B.assign(on_B.begin(), on_B.end());
        sides.push_back(s);
      }
  std::sort(sides.begin(), sides.end(), [](const Side &a, const Side &b) {
    return a.x0 < b.x0;
  });
  const unsigned int n = sides.size();

  // g = h - approach + C p, the opposite loads on the two bodies opening the
  // gap both.
  FullMatrix<double> C(n, n);
  {
    std::vector<Load> loads;
    for (const auto &s : sides)
      loads.push_back(s.on_A);
    A.add_compliance(loads, C);
    loads.clear();
    for (const auto &s : sides)
      loads.push_back(s.on_B);
    B.add_compliance(loads, C);
  }
  Utilities::MPI::sum(C, MPI_COMM_WORLD, C);
  for (unsigned int i = 0; i < n; ++i)
    for (unsigned int j = 0; j < n; ++j)
      C(i, j) /= sides[i].length;

  // The pressures and the approach for the force on the active sides.
  std::vector<bool> active(n);
  for (unsigned int i = 0; i < n; ++i)
    active[i] = std::abs(sides[i].x0 + sides[i].x1) < 2 * a0;
  std::vector<double> p;
  double              approach = 0;
  for (bool changed = true; changed;)
    {
      std::vector<unsigned int> index;
      for (unsigned int i = 0; i < n; ++i)
        if (active[i])
          index.push_back(i);
      const unsigned int m = index.size();
      FullMatrix<double> system(m + 1, m + 1);
      Vector<double>     rhs(m + 1), x(m + 1);
      for (unsigned int i = 0; i < m; ++i)
        {
          for (unsigned int j = 0; j < m; ++j)
            system(i, j) = C(index[i], index[j]);
          system(i, m) = -1;
          system(m, i) = sides[index[i]].length;
          rhs(i)       = -sides[index[i]].h;
        }
      rhs(m) = load;
      system.gauss_jordan();
      system.vmult(x, rhs);
      p.assign(n, 0.);
      for (unsigned int i = 0; i < m; ++i)
        p[index[i]] = x(i);
      approach = x(m);
      changed  = false;
      for (unsigned int i = 0; i < n; ++i)
        {
          double g = sides[i].h - approach;
          for (unsigned int j = 0; j < n; ++j)
            g += C(i, j) * p[j];
          const bool now = active[i] ? p[i] > 0 : g < 0;
          changed        = changed || now != active[i];
          active[i]      = now;
        }
    }
  AssertThrow(!active.front() && !active.back(),
              ExcMessage("The contact reaches the last sides."));

  if (!root)
    return 0;
  const auto hertz = [&](const double x) {
    return p0 * std::sqrt(std::max(0., 1 - x * x / (a0 * a0)));
  };
  double        peak = 0, moment = 0, error = 0, norm = 0, width = 0;
  std::ofstream out("cylinder_plane_contact.txt");
  out << std::setprecision(10);
  for (unsigned int i = 0; i < n; ++i)
    {
      const auto  &s = sides[i];
      const double x = 0.5 * (s.x0 + s.x1);
      peak           = std::max(peak, p[i]);
      moment += p[i] * s.length * x * x / load;
      error += s.length * std::pow(p[i] - hertz(x), 2);
      norm += s.length * std::pow(hertz(x), 2);
      if (active[i])
        width += 0.5 * (s.x1 - s.x0);
      out << s.x0 << ' ' << s.x1 << ' ' << p[i] << '\n';
    }
  std::cout << "cells " << A.tria.n_active_cells() << " and "
            << B.tria.n_active_cells() << ", " << n << " sides; approach "
            << approach - gap << "; Hertz ratios: peak " << peak / p0
            << ", half width from the moment " << 2 * std::sqrt(moment) / a0
            << ", from the sides in contact " << width / a0
            << "; L2 distance to Hertz " << std::sqrt(error / norm)
            << std::endl;

  // The profiles "x p ..." of the test, several cells at each |x|.
  for (int k = 2; k < argc; ++k)
    {
      std::map<double, std::pair<double, unsigned int>> strips;
      std::ifstream                                     in(argv[k]);
      double                                            x, q, h;
      while (in >> x >> q >> h)
        {
          auto &strip = strips[std::round(std::abs(x) * 1e5) * 1e-5];
          strip.first += q;
          ++strip.second;
        }
      // The strips lie side by side from x = 0 on.
      double left = 0, to_reference = 0, to_hertz = 0, inner = 0, all = 0;
      for (const auto &[centre, sum] : strips)
        {
          const double right = 2 * centre - left;
          if (right <= left || right > 1.1 * a0)
            break;
          double reference = 0, exact = 0;
          for (unsigned int i = 0; i < n; ++i)
            reference += p[i] * std::max(0.,
                                         std::min(right, sides[i].x1) -
                                           std::max(left, sides[i].x0));
          const unsigned int m = 200;
          for (unsigned int i = 0; i < m; ++i)
            exact += hertz(left + (i + 0.5) / m * (right - left)) / m;
          const double w = right - left, value = sum.first / sum.second;
          reference /= w;
          to_reference += w * std::pow(value - reference, 2);
          to_hertz += w * std::pow(value - exact, 2);
          if (right < 0.9 * a0)
            inner += w * std::pow(value - reference, 2);
          all += w * reference * reference;
          std::cout << "    " << centre << ": " << value / p0 << " reference "
                    << reference / p0 << " Hertz " << exact / p0 << '\n';
          left = right;
        }
      std::cout << argv[k] << ": L2 distance to the reference "
                << std::sqrt(to_reference / all) << " (within 0.9 a "
                << std::sqrt(inner / all) << "), to Hertz "
                << std::sqrt(to_hertz / all) << ", both averaged by cell"
                << std::endl;
    }
}
