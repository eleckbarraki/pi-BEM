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

// Coulomb friction (FrictionalContact): two equal elastic spheres pressed
// together, then moved sideways, against Cattaneo and Mindlin.
//
// At the forces P and Q computed, with a the radius and p0 the peak of
// Hertz, the tangential traction is that of full sliding, mu p, less the
// same on the circle that sticks, of radius c = a (1 - Q / (mu P))^(1/3):
//
//   t = mu p0 [sqrt(1 - r^2 / a^2) - c / a sqrt(1 - r^2 / c^2)].
//
// Back from the largest force Q* to Q it is t(Q*) - 2 t((Q* - Q) / 2)
// (Mindlin and Deresiewicz), which checks the history; a long way gives full
// sliding, Q = mu P. The middle of the contact of equal spheres moves by
// half of the way of A, on A itself back by the other half. The bodies with their matrices and, with fewer cells,
// by the iterations of the multipole method.
//
// The error along the way falls with the cells, 0.099, 0.031, 0.019 of full
// sliding for the first way with 5, 6 and 7 levels. The traction across it,
// 1 to 4 percent, does not: Cattaneo and Mindlin leave out the slip across
// that Poisson's ratio gives.
//
// By hand: <levels of A> <levels of B>, without the second part if there is
// one more argument.

#include "frictional_contact.h"
#include "two_body_contact_common.h"

namespace
{
  const double       reference = 0.005, mu = 0.3;
  const Tensor<1, 3> up({0., 0., 1.}), side({1., 0., 0.});


  // The traction of Cattaneo and Mindlin over p0 mu at r / a.
  double
  mindlin(const double r, const double ratio)
  {
    const double c = std::cbrt(std::max(0., 1 - ratio));
    return std::sqrt(std::max(0., 1 - r * r)) -
           (r < c ? std::sqrt(c * c - r * r) : 0.);
  }


  void
  study(const Body                 &A,
        const Body                 &B,
        const Hertz                &hertz,
        const std::vector<double>  &ways,
        const bool                  iterative)
  {
    const double                   indentation = 0.004;
    TwoBodyContact::AdditionalData data;
    data.iterative = iterative;
    const TwoBodyContact contact(
      A.view(), B.view(), 40., reference + 1.2 * indentation, data);
    FrictionalContact friction(contact, mu);
    const auto       &cells = contact.candidates();
    deallog << (contact.is_iterative() ? "By iterations" : "With matrices") << ": A "
            << A.kelvin->n_cells() << " cells, B " << B.kelvin->n_cells()
            << ", " << cells.size() << " candidates" << std::endl;
    const Tensor<1, 3> down = -(reference + indentation) * up;
    const double       frictionless = contact.solve(down).force;
    double             turning      = 0;
    for (unsigned int k = 0; k < ways.size(); ++k)
      {
        const auto   s = friction.advance(down + ways[k] * side);
        const double P = s.resultant * up, Q = -(s.resultant * side);
        if (k == 0)
          {
            deallog << "  pressed: force over that without friction "
                    << P / frictionless << ", tangential force below 1e-3 of "
                    << "it " << (std::abs(Q) < 1e-3 * P) << std::endl;
            continue;
          }
        const bool back = ways[k] < ways[k - 1];
        if (!back)
          turning = Q;
        const double a = hertz.contact_radius(P), p0 = hertz.peak(P);
        double       error = 0, across = 0, norm = 0;
        for (unsigned int i = 0; i < cells.size(); ++i)
          {
            const Point<3> &x = A.kelvin->centre(cells[i]);
            const double    r = std::hypot(x[0] + 0.5 * ways[k], x[1]) / a;
            const double    t =
              mu * p0 *
              (back ? mindlin(r, turning / (mu * P)) -
                        2 * mindlin(r, 0.5 * (turning - Q) / (mu * P)) :
                         mindlin(r, Q / (mu * P)));
            const double all = mu * p0 * mindlin(r, 1.);
            // The way within the tangent plane, and across it.
            const Tensor<1, 3> &n = contact.normals()[i];
            Tensor<1, 3>        d = side - (side * n) * n;
            d /= d.norm();
            const double part = s.tangential[i] * d;
            error += contact.areas()[i] * std::pow(part + t, 2);
            across += contact.areas()[i] *
                      (s.tangential[i] - part * d).norm_square();
            norm += contact.areas()[i] * all * all;
          }
        const double c =
          a * std::cbrt(std::max(0.,
                                 1 - (back ? 0.5 * (turning - Q) : Q) /
                                       (mu * P)));
        deallog << "  way " << ways[k] << ": Q / (mu P) " << Q / (mu * P)
                << ", radius that sticks over a "
                << std::sqrt(s.stick_area / numbers::PI) / a << " (Mindlin "
                << c / a << "), L2 error of the traction over that of full "
                << "sliding " << std::sqrt(error / norm) << ", across the way "
                << std::sqrt(across / norm) << std::endl;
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
  const unsigned int levels   = argc > 1 ? std::atoi(argv[1]) : 6;
  const unsigned int levels_B = argc > 2 ? std::atoi(argv[2]) : levels + 1;

  const Material material{1., 1., 0.3};
  const Hertz    hertz(material, material);
  const Point<3> top(0., 0., reference), bottom;
  const auto     A = make_sphere(material, top, up, levels, 0.);
  const auto     B = make_sphere(material, bottom, -up, levels_B, 0.2);
  study(*A, *B, hertz, {0., 0.0005, 0.001, 0.0015, 0.001, 0., 0.005}, false);
  if (argc > 3)
    return 0;
  const auto C = make_sphere(material, top, up, levels - 1, 0.);
  const auto D = make_sphere(material, bottom, -up, levels, 0.2);
  for (const bool iterative : {false, true})
    study(*C, *D, hertz, {0., 0.001, 0.}, iterative);
}
