// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by the pi-BEM authors.
//
// This file is part of the pi-BEM library.
//
// The pi-BEM is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License version 2.1 as published by the Free Software Foundation.
// The full text of the license can be found in the file LICENSE at
// the top level of the pi-BEM distribution.
//
// ---------------------------------------------------------------------

// Contact of two elastic spheres, each a KelvinCollocation body, against
// Hertz. Body A (above) carries the pressures p, constant on its cells; its
// cap is pushed down by the approach. Body B (below) has its cap held. With
// n the normal from B to A, the linearised gap at the centre of cell i of A
// is
//
//   g_i = h_i + n_i . u_A(x_i) - n_i . (Pi u_B)_i >= 0,  p_i >= 0, p_i g_i = 0.
//
// The meshes need not match. W_il is the area of cell i of A whose closest
// points lie on cell l of B: the load p_i W_il n_i goes to cell l with the
// opposite sign, which keeps the total force. (Pi u_B)_i is the mean over
// cell i of u_B, linear on each cell of B: sum_l P_il u_B,l / |A_i|, P_il
// being W_il plus the terms of the gradients. So the contact is the one-body
// problem with the compliance C = C_A + C_B,
//
//   (C_B)_ij = sum_lm (P_il / |A_i|) n_i . R_lm n_j (W_jm / |B_m|),
//
// R_lm the displacement of cell l of B under a unit traction on cell m.
// With u_B constant on its cells (P = W) the pressures make up its jumps:
// an error of some percent that refinement does not reduce. The same comes
// from too few points for W, which loads B unevenly.
//
// The gap h comes from the exact distance to the undeformed B, or from the
// screened field outside it, d_kappa divided by the boundary slope at the
// closest point, with the flux of the field computed on the mesh of B
// (screened_dirichlet_flux).
//
// Checks: B nearly rigid gives the one-body contact; two equal spheres on
// mirrored meshes are one sphere on a rigid plane at half the indentation;
// different spheres on meshes that do not match follow Hertz, also with the
// roles of A and B exchanged.
//
// The displacements under T are linear on the cells
// (KelvinCollocation::assemble), second order instead of first.
//
// On meshes that do not match, B must be at least as fine as A, or the
// pressures of the smaller cells of A oscillate on those of B. Here B takes
// one level more. Levels by hand: <levels of A> <levels of B>.

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>

#include "half_space_contact.h"
#include "kelvin_collocation.h"
#include "obstacle_distance.h"
#include "screened_dirichlet_flux.h"
#include "tests.h"

namespace
{
  // The gap of the undeformed bodies at which h is evaluated.
  const double reference = 0.005;
  // Every level refines at least the cells this close to the contact point,
  // so the whole contact is resolved alike.
  const double zone = 0.1;

  struct Material
  {
    double radius, young, poisson;
  };

  // A sphere refined about its contact point, the cap on the far side
  // Dirichlet.
  struct Body
  {
    // side +1: above, contact point at the bottom; -1: below.
    Body(const Material    &m,
         const double       side,
         const double       contact_height,
         const unsigned int levels,
         const double       tilt)
      : material(m)
      , centre(0, 0, contact_height + side * m.radius)
      , pole(0, 0, contact_height)
      , mapping(2)
    {
      GridGenerator::hyper_sphere(tria, Point<3>(), m.radius);
      if (tilt != 0)
        {
          GridTools::rotate(Tensor<1, 3>({1., 0., 0.}), tilt, tria);
          GridTools::rotate(Tensor<1, 3>({0., 0., 1.}), tilt, tria);
        }
      GridTools::shift(centre, tria);
      tria.set_all_manifold_ids(0);
      tria.set_manifold(0, SphericalManifold<2, 3>(centre));
      tria.refine_global(2);
      for (unsigned int level = 0; level < levels; ++level)
        {
          for (const auto &cell : tria.active_cell_iterators())
            if (cell->center().distance(pole) <
                std::max(0.35 * m.radius * std::pow(0.6, level), zone))
              cell->set_refine_flag();
          tria.execute_coarsening_and_refinement();
        }
      kelvin =
        std::make_unique<KelvinCollocation>(tria, mapping, m.young, m.poisson);
      std::vector<bool> cap(kelvin->n_cells());
      for (unsigned int i = 0; i < cap.size(); ++i)
        cap[i] = side * (kelvin->centre(i) - centre)[2] > 0.5 * m.radius;
      kelvin->assemble(true);
      kelvin->factorize(cap);
    }

    // The displacements of the cells under unit tractions along the axes:
    // [axis][source][target].
    std::array<std::vector<std::vector<Tensor<1, 3>>>, 3>
    axis_responses(const std::vector<unsigned int> &cells) const
    {
      std::array<std::vector<std::vector<Tensor<1, 3>>>, 3> result;
      for (unsigned int a = 0; a < 3; ++a)
        {
          Tensor<1, 3> axis;
          axis[a]   = 1;
          result[a] = kelvin->responses(
            cells, std::vector<Tensor<1, 3>>(cells.size(), axis), cells);
        }
      return result;
    }

    const Material                     material;
    const Point<3>                     centre, pole;
    Triangulation<2, 3>                tria;
    const MappingQ<2, 3>               mapping;
    std::unique_ptr<KelvinCollocation> kelvin;
  };


  struct Hertz
  {
    Hertz(const Material &a, const Material &b)
      : radius(1. / (1. / a.radius + 1. / b.radius))
      , modulus(1. / ((1 - a.poisson * a.poisson) / a.young +
                      (1 - b.poisson * b.poisson) / b.young))
    {}
    double
    force(const double indentation) const
    {
      return 4. / 3. * modulus * std::sqrt(radius) * std::pow(indentation, 1.5);
    }
    double
    contact_radius(const double force) const
    {
      return std::cbrt(3 * force * radius / (4 * modulus));
    }
    double
    peak(const double force) const
    {
      const double a = contact_radius(force);
      return 3 * force / (2 * numbers::PI * a * a);
    }
    const double radius, modulus;
  };


  struct Contact
  {
    Contact(const Body &A, const Body &B, const double largest_indentation)
      : A(A)
      , B(B)
      , hertz(A.material, B.material)
    {
      const double reach = 1.5 * std::sqrt(hertz.radius * largest_indentation);
      for (unsigned int i = 0; i < A.kelvin->n_cells(); ++i)
        if (A.kelvin->centre(i).distance(A.pole) < reach)
          {
            cells.push_back(i);
            points.push_back(A.kelvin->centre(i));
            areas.push_back(A.kelvin->area(i));
            const Tensor<1, 3> r = points.back() - B.centre;
            normals.push_back(r / r.norm());
            gap.push_back(r.norm() - B.material.radius);
          }
      const unsigned int n = cells.size();
      AssertThrow(n > 0, ExcMessage("No cell of A near the contact."));

      // C_A, and the same along z for the contact with a plane.
      compliance_A.reinit(n, n);
      compliance_z.reinit(n, n);
      const auto response = A.axis_responses(cells);
      for (unsigned int i = 0; i < n; ++i)
        for (unsigned int j = 0; j < n; ++j)
          {
            for (unsigned int a = 0; a < 3; ++a)
              compliance_A(i, j) +=
                normals[j][a] * (normals[i] * response[a][j][i]);
            compliance_z(i, j) = response[2][j][i][2];
          }

      transfer(reach);
      deallog << "  A " << A.kelvin->n_cells() << " cells, " << n
              << " candidates; B " << B.kelvin->n_cells() << " cells, "
              << cells_B.size() << " near the contact" << std::endl;

      // C_B, through the displacements of B under each pressure.
      const unsigned int m          = cells_B.size();
      const auto         response_B = B.axis_responses(cells_B);
      compliance_B.reinit(n, n);
      for (unsigned int j = 0; j < n; ++j)
        {
          std::vector<Tensor<1, 3>> u(m);
          for (unsigned int s = 0; s < m; ++s)
            if (W(j, s) != 0)
              {
                const double p = W(j, s) / B.kelvin->area(cells_B[s]);
                for (unsigned int l = 0; l < m; ++l)
                  for (unsigned int a = 0; a < 3; ++a)
                    u[l] += p * normals[j][a] * response_B[a][s][l];
              }
          for (unsigned int i = 0; i < n; ++i)
            for (unsigned int l = 0; l < m; ++l)
              compliance_B(i, j) += P(i, l) / areas[i] * (normals[i] * u[l]);
        }
    }

    // W and P, from 16 by 16 Gauss points of each candidate cell of A, each
    // taken to its closest point of B and to the cell of B that holds it.
    void
    transfer(const double reach)
    {
      const FE_DGQ<2, 3> fe(0);
      FEValues<2, 3>     values(A.mapping,
                            fe,
                            QGauss<2>(16),
                            update_quadrature_points | update_JxW_values);
      const auto stencils = B.kelvin->gradient_stencils();
      std::vector<unsigned int> index_B(B.kelvin->n_cells(),
                                        numbers::invalid_unsigned_int);
      std::vector<Triangulation<2, 3>::active_cell_iterator> iterators;
      unsigned int                                           index = 0;
      for (const auto &cell : B.tria.active_cell_iterators())
        {
          if (B.kelvin->centre(index).distance(B.pole) <
              1.3 * reach + cell->diameter())
            {
              index_B[index] = cells_B.size();
              cells_B.push_back(index);
              iterators.push_back(cell);
            }
          ++index;
        }
      W.reinit(cells.size(), cells_B.size());
      P.reinit(cells.size(), cells_B.size());
      unsigned int candidate = 0, i = 0;
      for (const auto &cell : A.tria.active_cell_iterators())
        {
          if (candidate < cells.size() && cells[candidate] == i)
            {
              values.reinit(cell);
              for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
                {
                  const Tensor<1, 3> r = values.quadrature_point(q) - B.centre;
                  const Point<3>     y =
                    B.centre + B.material.radius / r.norm() * r;
                  double       best  = std::numeric_limits<double>::max();
                  unsigned int owner = 0;
                  for (unsigned int l = 0; l < iterators.size(); ++l)
                    {
                      if (iterators[l]->center().distance(y) >
                          iterators[l]->diameter())
                        continue;
                      Point<2> reference;
                      try
                        {
                          reference =
                            B.mapping.transform_real_to_unit_cell(iterators[l],
                                                                  y);
                        }
                      catch (...)
                        {
                          continue;
                        }
                      for (unsigned int d = 0; d < 2; ++d)
                        reference[d] =
                          std::min(1., std::max(0., reference[d]));
                      const double miss =
                        y.distance(B.mapping.transform_unit_to_real_cell(
                          iterators[l], reference));
                      if (miss < best)
                        {
                          best  = miss;
                          owner = l;
                        }
                    }
                  AssertThrow(best < 1e-2 * cell->diameter(),
                              ExcMessage("A point of A finds no cell of B."));
                  W(candidate, owner) += values.JxW(q);
                  P(candidate, owner) += values.JxW(q);
                  const Tensor<1, 3> offset =
                    y - B.kelvin->centre(cells_B[owner]);
                  const auto &stencil = stencils[cells_B[owner]];
                  for (unsigned int k = 0; k < stencil.cells.size(); ++k)
                    {
                      const unsigned int l = index_B[stencil.cells[k]];
                      AssertThrow(l != numbers::invalid_unsigned_int,
                                  ExcMessage("Too few cells of B."));
                      const double w =
                        values.JxW(q) * (offset * stencil.weights[k]);
                      P(candidate, l) += w;
                      P(candidate, owner) -= w;
                    }
                }
              ++candidate;
            }
          ++i;
        }
    }

    HalfSpaceContact::Solution
    solve(const std::vector<double> &h,
          const double               indentation,
          const bool                 two_bodies = true) const
    {
      // A free body follows its cap rigidly, so the approach closes the gap
      // by its component along n.
      std::vector<double> gap0(h);
      for (unsigned int i = 0; i < gap0.size(); ++i)
        gap0[i] -= (reference + indentation) * normals[i][2];
      const auto solution = solve_signorini(
        [&](const unsigned int i, const unsigned int j) {
          return compliance_A(i, j) + (two_bodies ? compliance_B(i, j) : 0.);
        },
        gap0,
        areas,
        false);
      AssertThrow(solution.converged, ExcMessage("No active set found."));
      return solution;
    }

    // A alone on the rigid plane z = height, its cap pushed down by travel.
    HalfSpaceContact::Solution
    solve_on_plane(const double height, const double travel) const
    {
      std::vector<double> gap0;
      for (const auto &x : points)
        gap0.push_back(x[2] - height - travel);
      const auto solution = solve_signorini(
        [&](const unsigned int i, const unsigned int j) {
          return compliance_z(i, j);
        },
        gap0,
        areas,
        false);
      AssertThrow(solution.converged, ExcMessage("No active set found."));
      return solution;
    }

    void
    print(const std::string                &label,
          const HalfSpaceContact::Solution &s,
          const double                      indentation) const
    {
      const double a = std::sqrt(s.contact_area / numbers::PI);
      deallog << "  " << label << ": force " << s.force << " (Hertz ratio "
              << s.force / hertz.force(indentation) << "), radius " << a
              << " (ratio " << a / hertz.contact_radius(s.force)
              << "), peak pressure " << s.peak_pressure << " (ratio "
              << s.peak_pressure / hertz.peak(s.force)
              << "), L2 error of the pressure " << pressure_error(s) << ", "
              << s.active_cells << " cells" << std::endl;
    }

    // Against Hertz's pressure at the same force, relative.
    double
    pressure_error(const HalfSpaceContact::Solution &s) const
    {
      const double a = hertz.contact_radius(s.force), p0 = hertz.peak(s.force);
      double       error = 0, norm = 0;
      for (unsigned int i = 0; i < cells.size(); ++i)
        {
          const double x = std::hypot(points[i][0], points[i][1]) / a;
          const double p = p0 * std::sqrt(std::max(0., 1 - x * x));
          error += areas[i] * std::pow(s.pressure[i] - p, 2);
          norm += areas[i] * p * p;
        }
      return std::sqrt(error / norm);
    }

    const Body                &A, &B;
    const Hertz                hertz;
    std::vector<unsigned int>  cells, cells_B;
    std::vector<Point<3>>      points;
    std::vector<Tensor<1, 3>>  normals;
    std::vector<double>        areas, gap;
    FullMatrix<double>         compliance_A, compliance_B, compliance_z, W, P;
  };


  // The gap of the points outside B, whose directions from B are normals,
  // from the screened field outside B: d_kappa / a, a the boundary slope at
  // the closest point.
  std::vector<double>
  screened_gap(const Body                      &B,
               const std::vector<Point<3>>     &points,
               const std::vector<Tensor<1, 3>> &normals,
               const double                     kappa)
  {
    const FE_DGQ<2, 3> fe(1);
    DoFHandler<2, 3>   dof_handler(B.tria);
    dof_handler.distribute_dofs(fe);
    Vector<double> trace(dof_handler.n_dofs());
    trace = 1;
    const Vector<double> flux =
      screened_dirichlet_flux(B.mapping,
                              dof_handler,
                              Functions::ConstantFunction<3>(1.),
                              kappa,
                              true);
    ObstacleDistance::AdditionalData data;
    data.exterior = true;
    const ObstacleDistance distance(B.mapping,
                                    dof_handler,
                                    2,
                                    trace,
                                    flux,
                                    kappa,
                                    MPI_COMM_WORLD,
                                    data);
    const auto             values = distance.evaluate(points, true);
    std::vector<Point<3>>  feet;
    for (const auto &n : normals)
      feet.push_back(B.centre + B.material.radius * n);
    const auto          slopes = distance.boundary_slopes(feet);
    std::vector<double> gap;
    const double        exact       = 1 + 1 / (kappa * B.material.radius);
    double              slope_error = 0, normal_error = 0;
    for (unsigned int i = 0; i < points.size(); ++i)
      {
        gap.push_back(values[i].distance / slopes[i]);
        slope_error = std::max(slope_error, std::abs(slopes[i] / exact - 1));
        const Tensor<1, 3> &g = values[i].distance_gradient;
        normal_error =
          std::max(normal_error, (g / g.norm() - normals[i]).norm());
      }
    deallog << "  screened field of B: largest relative error of the slope "
            << slope_error << ", error of the normal " << normal_error
            << std::endl;
    return gap;
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  initlog();
  deallog << std::setprecision(4);
  const std::vector<double> indentations = {0.002, 0.004};
  const unsigned int        levels = argc > 1 ? std::atoi(argv[1]) : 5;
  const unsigned int        levels_B = argc > 2 ? std::atoi(argv[2]) : levels + 1;

  const Material soft{1., 1., 0.3}, other{1.5, 2., 0.2};

  deallog << "B nearly rigid (E = 1e8): against the one-body contact"
          << std::endl;
  {
    const Body    A(soft, 1, reference, levels, 0.);
    const Body    B({1., 1e8, 0.3}, -1, 0., levels, 0.2);
    const Contact contact(A, B, indentations.back());
    for (const double d : indentations)
      {
        const double two = contact.solve(contact.gap, d).force;
        const double one = contact.solve(contact.gap, d, false).force;
        deallog << "  indentation " << d << ": forces agree to 1e-6 "
                << (std::abs(two / one - 1) < 1e-6) << std::endl;
      }
  }

  deallog << "Equal spheres, mirrored meshes: against one sphere on a rigid "
          << "plane at half the indentation" << std::endl;
  {
    const Body    A(soft, 1, reference, levels, 0.);
    const Body    B(soft, -1, 0., levels, 0.);
    const Contact contact(A, B, indentations.back());
    for (const double d : indentations)
      {
        const auto two = contact.solve(contact.gap, d);
        contact.print("two bodies, indentation " + std::to_string(d), two, d);
        // The plane of symmetry, half way between the spheres.
        const auto one =
          contact.solve_on_plane(0.5 * reference, 0.5 * (reference + d));
        deallog << "  force over that on the plane " << two.force / one.force
                << std::endl;
      }
  }

  deallog << "Different spheres, meshes that do not match" << std::endl;
  std::vector<double> forces;
  for (const bool exchanged : {false, true})
    {
      const Body A(exchanged ? other : soft, 1, reference, levels, 0.);
      const Body B(exchanged ? soft : other, -1, 0., levels_B, 0.2);
      const Contact contact(A, B, indentations.back());
      deallog << (exchanged ? " pressures on the other sphere" :
                              " pressures on the first sphere")
              << std::endl;
      const auto screened =
        screened_gap(B, contact.points, contact.normals, 10.);
      double     error    = 0;
      for (unsigned int i = 0; i < screened.size(); ++i)
        error = std::max(error, std::abs(screened[i] - contact.gap[i]));
      deallog << "  largest error of the screened gap " << error << std::endl;
      for (const double d : indentations)
        {
          const auto exact = contact.solve(contact.gap, d);
          contact.print("exact gap, indentation " + std::to_string(d),
                        exact,
                        d);
          contact.print("screened gap, indentation " + std::to_string(d),
                        contact.solve(screened, d),
                        d);
          forces.push_back(exact.force);
        }
    }
  for (unsigned int k = 0; k < indentations.size(); ++k)
    deallog << "Force with the roles exchanged, indentation "
            << indentations[k] << ": ratio "
            << forces[k + indentations.size()] / forces[k] << std::endl;
}
