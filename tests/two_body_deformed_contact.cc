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

// Contact of two elastic spheres (TwoBodyContact, each a KelvinCollocation

// Contact with the gap of the deformed bodies (DeformedSurface,
// DeformedContact).
//
// Checks: a sphere under a linear displacement given at the centres of the
// cells becomes the ellipsoid, with hanging nodes and without cracks, and
// the screened field around it gives the distance from the exact one; a
// flat rigid block changes nothing, because there the gap is linear in the
// displacements; a rigid sphere gives the iterated linearisation of the
// exact distance to it, which knows nothing of the deformed surfaces; for
// two elastic spheres the steps contract, from the second on: the first two
// turn the directions of the pressures too.

#include "two_body_contact_common.h"

namespace
{
  const Tensor<1, 3> up({0., 0., 1.});


  // The sphere with the semi-axes 1 + stretch.
  void
  ellipsoid(const unsigned int refinements)
  {
    const Tensor<1, 3>  stretch({0.02, -0.05, 0.1});
    Triangulation<2, 3> tria;
    GridGenerator::hyper_sphere(tria);
    tria.set_all_manifold_ids(0);
    tria.set_manifold(0, SphericalManifold<2, 3>());
    tria.refine_global(refinements);
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->center()[2] < -0.8)
        cell->set_refine_flag();
    tria.execute_coarsening_and_refinement();
    const MappingQ<2, 3>    mapping(2);
    const KelvinCollocation kelvin(tria, mapping, 1., 0.3);
    const auto              exact = [&](const Point<3> &x) {
      return Tensor<1, 3>(
        {stretch[0] * x[0], stretch[1] * x[1], stretch[2] * x[2]});
    };
    std::vector<Tensor<1, 3>> u;
    for (unsigned int i = 0; i < kelvin.n_cells(); ++i)
      u.push_back(exact(kelvin.centre(i)));
    const DeformedSurface surface(tria, 2, kelvin, u);

    double error = 0;
    for (const auto &cell : tria.active_cell_iterators())
      for (const double a : {0., 0.3, 1.})
        for (const double b : {0., 0.6, 1.})
          {
            const Point<2> xi(a, b);
            error = std::max(
              error,
              (surface.displacement(cell->active_cell_index(), xi) -
               exact(mapping.transform_unit_to_real_cell(cell, xi)))
                .norm());
          }

    // Points at known distances along the normals of the ellipsoid.
    std::vector<Point<3>>     points;
    std::vector<Tensor<1, 3>> normals;
    std::vector<double>       distances;
    for (const double theta : {0.1, 1., 2., 3.})
      for (const double distance : {0.001, 0.01, 0.05})
        {
          const Point<3> s(std::sin(theta) * std::cos(0.7),
                           std::sin(theta) * std::sin(0.7),
                           std::cos(theta));
          Point<3>       x;
          Tensor<1, 3>   n;
          for (unsigned int d = 0; d < 3; ++d)
            {
              x[d] = (1 + stretch[d]) * s[d];
              n[d] = s[d] / (1 + stretch[d]);
            }
          n /= n.norm();
          points.push_back(x + distance * n);
          normals.push_back(n);
          distances.push_back(distance);
        }
    const ScreenedGap field(tria,
                            2,
                            40.,
                            points,
                            0.1,
                            MPI_COMM_WORLD,
                            ScreenedGap::AdditionalData(),
                            &surface);
    const auto        gaps = field.evaluate(points);
    double            gap = 0, normal = 0;
    for (unsigned int i = 0; i < points.size(); ++i)
      {
        gap    = std::max(gap, std::abs(gaps[i].distance - distances[i]));
        normal = std::max(normal, (gaps[i].normal - normals[i]).norm());
      }
    deallog << "  " << kelvin.n_cells() << " cells: largest error of the "
            << "displacements " << error << ", of the gap " << gap
            << ", of the normal " << normal << std::endl;
  }


  // The contact radius from the second moment of the pressures about the
  // axis, 2/5 a^2 for Hertz's.
  double
  moment_radius(const KelvinCollocation         &kelvin,
                const std::vector<unsigned int> &cells,
                const std::vector<double>       &pressure)
  {
    double moment = 0, force = 0;
    for (unsigned int k = 0; k < cells.size(); ++k)
      {
        const Point<3> &x = kelvin.centre(cells[k]);
        const double    p = pressure[k] * kelvin.area(cells[k]);
        moment += p * (x[0] * x[0] + x[1] * x[1]);
        force += p;
      }
    return std::sqrt(2.5 * moment / force);
  }


  void
  report(const std::string               &label,
         const KelvinCollocation         &kelvin,
         const std::vector<unsigned int> &cells,
         const std::vector<double>       &pressure,
         const Tensor<1, 3>              &force)
  {
    deallog << "  " << label << ": force " << force.norm() << ", radius "
            << moment_radius(kelvin, cells, pressure) << ", peak "
            << *std::max_element(pressure.begin(), pressure.end())
            << std::endl;
  }


  // The body pressed against the rigid sphere: the linearisation of the
  // exact distance, iterated. The pressures by cell of the last step.
  std::vector<double>
  exact_rigid_sphere(const Body                      &A,
                     const std::vector<unsigned int> &cells,
                     const Point<3>                  &centre,
                     const double                     radius,
                     const Tensor<1, 3>              &approach,
                     const unsigned int               steps)
  {
    const KelvinCollocation  &kelvin = *A.kelvin;
    const unsigned int        n      = cells.size();
    std::vector<Tensor<1, 3>> u(n);
    std::vector<double>       area, pressure(kelvin.n_cells(), 0.);
    for (const unsigned int i : cells)
      area.push_back(kelvin.area(i));
    for (unsigned int step = 0; step <= steps; ++step)
      {
        std::vector<Tensor<1, 3>> normal(n);
        std::vector<double>       gap0(n);
        for (unsigned int k = 0; k < n; ++k)
          {
            const Tensor<1, 3> d = kelvin.centre(cells[k]) + u[k] - centre;
            normal[k]            = d / d.norm();
            gap0[k] = d.norm() - radius + normal[k] * (approach - u[k]);
          }
        const auto response = kelvin.responses(cells, normal, cells);
        const auto solution = solve_signorini(
          [&](const unsigned int i, const unsigned int j) {
            return normal[i] * response[j][i];
          },
          gap0,
          area,
          false);
        Tensor<1, 3> force;
        for (unsigned int k = 0; k < n; ++k)
          {
            u[k] = approach;
            for (unsigned int j = 0; j < n; ++j)
              u[k] += solution.pressure[j] * response[j][k];
            force += solution.pressure[k] * area[k] * normal[k];
            pressure[cells[k]] = solution.pressure[k];
          }
        if (step == 0 || step == steps)
          report(step == 0 ? "exact distance, undeformed" :
                             "exact distance, deformed",
                 kelvin,
                 cells,
                 solution.pressure,
                 force);
      }
    return pressure;
  }


  void
  contact(const std::string &label,
          const Body        &A,
          const Body        &B,
          const double       reference,
          const double       indentation,
          const unsigned int steps,
          const double       rigid_radius = 0)
  {
    deallog << label << std::endl;
    const Tensor<1, 3> approach = -(reference + indentation) * up;
    DeformedContact    contact(A.view(),
                            B.view(),
                            40.,
                            reference + 1.2 * indentation,
                            TwoBodyContact::AdditionalData());
    const auto print = [&](const std::string              &name,
                           const TwoBodyContact::Solution &s) {
      report(name,
             *A.kelvin,
             contact.linearised().candidates(),
             s.pressure,
             s.resultant);
    };
    const auto cells = contact.linearised().candidates();
    print("undeformed", contact.linearised().solve(approach));
    std::vector<double> changes;
    const auto solution = contact.solve(approach, steps, 1e-10, &changes);
    print("deformed", solution);
    deallog << "  changes of the pressures by step";
    for (unsigned int i = 0; i < 2 && i < changes.size(); ++i)
      if (changes[i] < 1e-5)
        deallog << " below 1e-5";
      else
        deallog << ' ' << changes[i];
    deallog << "; from the third on, less than a third of the last: ";
    bool contracting = true;
    for (unsigned int i = 2; i < changes.size(); ++i)
      contracting &= changes[i] < std::max(changes[i - 1] / 3, 1e-5);
    deallog << contracting << std::endl;
    if (rigid_radius > 0)
      {
        const auto exact = exact_rigid_sphere(A,
                                              cells,
                                              B.pole - rigid_radius * up,
                                              rigid_radius,
                                              approach,
                                              8);
        const auto &last = contact.linearised().candidates();
        double      difference = 0;
        for (unsigned int k = 0; k < last.size(); ++k)
          difference = std::max(difference,
                                std::abs(solution.pressure[k] -
                                         exact[last[k]]));
        deallog << "  largest difference of a pressure from the exact "
                << "distance below 1e-4 of the peak: "
                << (difference < 1e-4 * solution.peak_pressure) << std::endl;
      }
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(4);
  const unsigned int levels = argc > 1 ? std::atoi(argv[1]) : 3;
  const unsigned int steps  = argc > 2 ? std::atoi(argv[2]) : 4;

  deallog << "Sphere to ellipsoid" << std::endl;
  for (const unsigned int refinements : {2, 3})
    ellipsoid(refinements);

  const double   reference = 0.01, indentation = 0.06;
  const Material soft{1., 1., 0.3};
  const Point<3> bottom;
  // The contact radius is near 0.2.
  const auto A =
    make_sphere(soft, Point<3>(0., 0., reference), up, levels, 0., 0.3);
  {
    Tensor<2, 3> rotation;
    rotation[0][0] = rotation[1][1] = std::cos(0.2);
    rotation[1][0]                  = std::sin(0.2);
    rotation[0][1]                  = -std::sin(0.2);
    rotation[2][2]                  = 1;
    const auto B = make_block(1e8, 0.3, rotation, levels + 1, 0.35);
    contact("Rigid block", *A, *B, reference, indentation, steps);
  }
  {
    const auto B =
      make_sphere({1., 1e8, 0.3}, bottom, -up, levels, 0.2, 0.35);
    contact("Rigid sphere", *A, *B, reference, indentation, steps, 1.);
  }
  {
    const auto B =
      make_sphere({1.5, 2., 0.2}, bottom, -up, levels + 1, 0.2, 0.35);
    contact("Elastic spheres", *A, *B, reference, indentation, steps);
  }
}
