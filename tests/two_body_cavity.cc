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

// A cavity in an unbounded elastic medium (KelvinCollocation, exterior), and
// a sphere pressed on its wall from inside (TwoBodyContact).
//
// Under a uniform pressure p a spherical cavity of radius R opens by
// p R / (4 mu), whatever Poisson's ratio. The contact of a sphere of radius
// R1 in one of radius R2 is that of Hertz with 1 / R = 1 / R1 - 1 / R2, as
// long as it is small. The distance to the wall is R2 less that from its
// centre; it comes from the closest point and from the screened field in the
// cavity.
//
// By hand: <levels of the sphere> <levels of the cavity>.

#include "two_body_contact_common.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(4);
  const unsigned int levels   = argc > 1 ? std::atoi(argv[1]) : 5;
  const unsigned int levels_B = argc > 2 ? std::atoi(argv[2]) : levels + 1;

  deallog << "Cavity under pressure" << std::endl;
  for (const unsigned int refinements : {2, 3})
    for (const bool multipole : {false, true})
      {
        Triangulation<2, 3> tria;
        GridGenerator::hyper_sphere(tria, Point<3>(), 1.5);
        tria.set_all_manifold_ids(0);
        tria.set_manifold(0, SphericalManifold<2, 3>());
        tria.refine_global(refinements);
        const MappingQ<2, 3> mapping(2);
        KelvinCollocation    medium(
          tria, mapping, 1., 0.3, MPI_COMM_WORLD, true);
        if (multipole)
          medium.assemble_multipole(true, KelvinCollocation::MultipoleData());
        else
          medium.assemble(true);
        medium.factorize(std::vector<bool>(medium.n_cells(), false));
        std::vector<Tensor<1, 3>> load;
        for (unsigned int i = 0; i < medium.n_cells(); ++i)
          load.push_back(-medium.normal(i));
        const auto   u     = medium.solve(load);
        const double exact = 1.5 * (1 + 0.3) / 2;
        double       error = 0;
        for (unsigned int i = 0; i < u.size(); ++i)
          error = std::max(error,
                           (u[i] + exact * medium.normal(i)).norm() / exact);
        deallog << "  " << u.size() << " cells, "
                << (multipole ? "multipole" : "matrices")
                << ": largest relative error of the displacements " << error
                << std::endl;
      }

  const double       reference = 0.005, indentation = 0.002, outer = 1.5;
  const Tensor<1, 3> up({0., 0., 1.});
  const Material     material{1., 1., 0.3};
  const auto         A = make_sphere(
    material, Point<3>(0., 0., reference), up, levels, 0., 0.13);
  Body cavity({-outer, 2., 0.2}, Point<3>());
  {
    const Point<3> centre(0., 0., outer);
    auto          &tria = cavity.tria;
    GridGenerator::hyper_sphere(tria, Point<3>(), outer);
    GridTools::rotate(Tensor<1, 3>({1., 0., 0.}), 0.2, tria);
    GridTools::rotate(Tensor<1, 3>({0., 0., 1.}), 0.2, tria);
    GridTools::shift(centre, tria);
    tria.set_all_manifold_ids(0);
    tria.set_manifold(0, SphericalManifold<2, 3>(centre));
    tria.refine_global(2);
    cavity.refine(levels_B, 0.35 * outer, 0.15);
    cavity.kelvin = std::make_unique<KelvinCollocation>(
      tria, cavity.mapping, 2., 0.2, MPI_COMM_WORLD, true);
    if (cavity.kelvin->n_cells() > 2000)
      cavity.kelvin->assemble_multipole(true,
                                        KelvinCollocation::MultipoleData());
    else
      cavity.kelvin->assemble(true);
    cavity.kelvin->factorize(
      std::vector<bool>(cavity.kelvin->n_cells(), false));
  }
  const Hertz hertz(A->material, cavity.material);
  deallog << "Sphere of radius 1 in a cavity of radius " << outer << ": "
          << A->kelvin->n_cells() << " and " << cavity.kelvin->n_cells()
          << " cells" << std::endl;
  for (const bool screened : {false, true})
    {
      const TwoBodyContact contact(A->view(),
                                   cavity.view(),
                                   screened ? 40. : 0.,
                                   reference + 1.2 * indentation,
                                   TwoBodyContact::AdditionalData());
      std::vector<double> r;
      double              gap = 0, normal = 0;
      for (unsigned int k = 0; k < contact.candidates().size(); ++k)
        {
          const Point<3> &x = A->kelvin->centre(contact.candidates()[k]);
          r.push_back(std::hypot(x[0], x[1]));
          const Tensor<1, 3> d = Point<3>(0., 0., outer) - x;
          gap = std::max(gap, std::abs(contact.gaps()[k] - outer + d.norm()));
          normal =
            std::max(normal, (contact.normals()[k] - d / d.norm()).norm());
        }
      const std::string label = screened ? "screened field" : "closest point";
      deallog << "  " << label << ": largest error of the gap over the "
              << "indentation " << gap / indentation << ", of the normal "
              << normal << std::endl;
      print(label,
            contact,
            contact.solve(-(reference + indentation) * up),
            hertz,
            indentation,
            r);
    }
}
