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
// body) against Hertz. Body A (above) carries the pressures; its cap is
// pushed down by the approach. Body B (below) has its cap held.
//
// Checks: B nearly rigid gives the one-body contact; two equal spheres on
// mirrored meshes are one sphere on a rigid plane at half the indentation;
// different spheres on meshes that do not match follow Hertz, also with the
// roles of A and B exchanged. The gap comes from the closest point of the
// mesh of B, and once from the screened field outside it, with the flux
// computed on that mesh.
//
// On meshes that do not match, B must be at least as fine as A, or the
// pressures of the smaller cells of A oscillate on those of B. Here B takes
// one level more. Levels by hand: <levels of A> <levels of B>.

#include "two_body_contact_common.h"

namespace
{
  // The gap of the undeformed bodies at which h is evaluated.
  const double reference = 0.005;

  const Tensor<1, 3> up({0., 0., 1.});


  struct Contact
  {
    Contact(const Body &A,
            const Body &B,
            const double largest_indentation,
            const bool   screened)
      : A(A)
      , B(B)
      , hertz(A.material, B.material)
    {
      // The contact ends where the gap was half the indentation.
      contact = std::make_unique<TwoBodyContact>(
        A.view(),
        B.view(),
        screened ? 40. : 0.,
        reference + 1.2 * largest_indentation,
        TwoBodyContact::AdditionalData());
      for (const unsigned int i : contact->candidates())
        r.push_back(
          std::hypot(A.kelvin->centre(i)[0], A.kelvin->centre(i)[1]));
      deallog << "  A " << A.kelvin->n_cells() << " cells, " << r.size()
              << " candidates; B " << B.kelvin->n_cells() << " cells, "
              << contact->opposite_cells().size()
              << " in the contact, largest ratio of the cells "
              << contact->largest_cell_ratio() << std::endl;
    }

    TwoBodyContact::Solution
    solve(const double indentation) const
    {
      return contact->solve(-(reference + indentation) * up);
    }

    // The force with B rigid.
    double
    rigid_force(const double indentation) const
    {
      std::vector<double> gap0(contact->gaps());
      for (unsigned int i = 0; i < gap0.size(); ++i)
        gap0[i] -= (reference + indentation) * (up * contact->normals()[i]);
      return solve_signorini(
               [&](const unsigned int i, const unsigned int j) {
                 return contact->compliance_A()(i, j);
               },
               gap0,
               contact->areas(),
               false)
        .force;
    }

    // The force of A alone on the rigid plane z = height, its cap pushed
    // down by travel.
    double
    force_on_plane(const double height, const double travel) const
    {
      const auto &cells    = contact->candidates();
      const auto  response = A.kelvin->responses(
        cells, std::vector<Tensor<1, 3>>(cells.size(), up), cells);
      std::vector<double> gap0;
      for (const unsigned int i : cells)
        gap0.push_back(A.kelvin->centre(i)[2] - height - travel);
      return solve_signorini(
               [&](const unsigned int i, const unsigned int j) {
                 return response[j][i][2];
               },
               gap0,
               contact->areas(),
               false)
        .force;
    }

    // The largest errors of the gaps and of the normals, against the exact
    // spheres.
    std::pair<double, double>
    geometry_errors() const
    {
      const Point<3> centre = B.pole - B.material.radius * up;
      double         gap = 0, normal = 0;
      for (unsigned int i = 0; i < r.size(); ++i)
        {
          const Tensor<1, 3> d =
            A.kelvin->centre(contact->candidates()[i]) - centre;
          gap    = std::max(gap,
                         std::abs(contact->gaps()[i] -
                                  (d.norm() - B.material.radius)));
          normal =
            std::max(normal, (contact->normals()[i] - d / d.norm()).norm());
        }
      return {gap, normal};
    }

    const Body                     &A, &B;
    const Hertz                     hertz;
    std::unique_ptr<TwoBodyContact> contact;
    std::vector<double>             r;
  };
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(4);
  const std::vector<double> indentations = {0.002, 0.004};
  const unsigned int        levels       = argc > 1 ? std::atoi(argv[1]) : 5;
  const unsigned int levels_B = argc > 2 ? std::atoi(argv[2]) : levels + 1;

  const Material soft{1., 1., 0.3}, other{1.5, 2., 0.2};
  const Point<3> top(0., 0., reference), bottom;

  const auto sphere_A = make_sphere(soft, top, up, levels, 0.);

  // These compare compliance matrices, which large meshes do not have.
  const bool matrices = argc <= 1;
  if (matrices)
  {
    deallog << "B nearly rigid (E = 1e8): against the one-body contact"
            << std::endl;
    const auto    B = make_sphere({1., 1e8, 0.3}, bottom, -up, levels, 0.2);
    const Contact contact(*sphere_A, *B, indentations.back(), false);
    for (const double d : indentations)
      deallog << "  indentation " << d << ": forces agree to 1e-6 "
              << (std::abs(contact.solve(d).force / contact.rigid_force(d) -
                           1) < 1e-6)
              << std::endl;
  }

  if (matrices)
  {
    deallog << "Equal spheres, mirrored meshes: against one sphere on a rigid "
            << "plane at half the indentation" << std::endl;
    const auto    B = make_sphere(soft, bottom, -up, levels, 0.);
    const Contact contact(*sphere_A, *B, indentations.back(), false);
    for (const double d : indentations)
      {
        const auto two = contact.solve(d);
        print("two bodies", *contact.contact, two, contact.hertz, d, contact.r);
        // The plane of symmetry, half way between the spheres.
        deallog << "  force over that on the plane "
                << two.force / contact.force_on_plane(0.5 * reference,
                                                      0.5 * (reference + d))
                << std::endl;
      }
  }

  deallog << "Different spheres, meshes that do not match" << std::endl;
  std::vector<double> forces;
  for (const bool exchanged : {false, true})
    {
      deallog << " pressures on the " << (exchanged ? "other" : "first")
              << " sphere" << std::endl;
      const auto A =
        make_sphere(exchanged ? other : soft, top, up, levels, 0.);
      const auto B = make_sphere(
        exchanged ? soft : other, bottom, -up, levels_B, 0.2);
      for (const bool screened : {false, true})
        {
          if (screened && exchanged)
            continue;
          const Contact contact(*A, *B, indentations.back(), screened);
          const auto [gap, normal] = contact.geometry_errors();
          deallog << (screened ? "  screened field" : "  closest point")
                  << ": largest error of the gap " << gap
                  << ", of the normal " << normal << std::endl;
          for (const double d : indentations)
            {
              const auto solution = contact.solve(d);
              print(screened ? "screened field" : "closest point",
                    *contact.contact,
                    solution,
                    contact.hertz,
                    d,
                    contact.r);
              if (!screened)
                forces.push_back(solution.force);
            }
        }
    }
  for (unsigned int k = 0; k < indentations.size(); ++k)
    deallog << "Force with the roles exchanged, indentation "
            << indentations[k] << ": ratio "
            << forces[k + indentations.size()] / forces[k] << std::endl;
}
