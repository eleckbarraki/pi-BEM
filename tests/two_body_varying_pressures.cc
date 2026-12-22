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

// Contact pressures that vary within the cells (PressureReconstruction,
// TwoBodyContact::AdditionalData::reconstruct_pressures).
//
// Checks: the square root of a polynomial of degree two comes back exactly
// from its values at the centres, with the edge of the contact across the
// cells, and the derivative is that of finite differences; for a sphere on a
// block and for two spheres the pressures against Hertz's over the whole
// cells, not at their centres alone, with those constant on the cells for
// comparison; the same pressures with matrices, by iterations and by the
// multipole method with the gap of the screened field; about the deformed
// bodies, with the field around them, the steps contract. The contact is
// small against the spheres, a / R = 0.02: Hertz's theory itself is off by
// some 1e-3 already at 0.06.
//
// Levels by hand: <levels of the sphere> <levels of the block>.

#include "two_body_contact_common.h"

namespace
{
  const Tensor<1, 3> up({0., 0., 1.});
  const double       zone = 0.028, gap = 0.01, indentation = 4e-4;


  void
  polynomial()
  {
    const auto block =
      make_block(1., 0.3, unit_symmetric_tensor<3>(), 3, 0.2);
    const auto  &kelvin = *block->kelvin;
    const double scale  = 0.2;
    const auto   exact  = [&](const Point<3> &x) {
      const double a = (x[0] - 0.021) / scale, b = (x[1] + 0.013) / scale;
      return 1 - a * a - 0.6 * a * b - 1.4 * b * b;
    };
    std::vector<unsigned int> cells;
    std::vector<double>       z, dz;
    std::vector<bool>         active;
    for (unsigned int i = 0; i < kelvin.n_cells(); ++i)
      if (kelvin.normal(i)[2] > 0.5 && kelvin.centre(i).norm() < 0.5)
        {
          const Point<3> &x = kelvin.centre(i);
          cells.push_back(i);
          z.push_back(exact(x));
          dz.push_back(1 + std::sin(20 * x[0]) * std::cos(15 * x[1]));
          active.push_back(z.back() > 0);
        }
    PressureReconstruction pressures(block->tria, kelvin, cells, 8);
    pressures.set_contact(active);
    std::vector<double> samples, forward, backward, derivative;
    pressures.evaluate(z, samples);
    double error = 0;
    for (unsigned int j = 0; j < cells.size(); ++j)
      for (unsigned int s = 0; s < pressures.n_parts(); ++s)
        error = std::max(
          error,
          std::abs(samples[j * pressures.n_parts() + s] -
                   std::sqrt(std::max(0., exact(pressures.point(j, s))))));
    deallog << "Square root of a polynomial, " << cells.size() << " cells, "
            << std::count(active.begin(), active.end(), true)
            << " centres in contact: exact to 1e-10 " << (error < 1e-10)
            << std::endl;

    const double step = 1e-6;
    auto         moved = z;
    for (unsigned int j = 0; j < z.size(); ++j)
      moved[j] = z[j] + step * dz[j];
    pressures.evaluate(moved, forward);
    for (unsigned int j = 0; j < z.size(); ++j)
      moved[j] = z[j] - step * dz[j];
    pressures.evaluate(moved, backward);
    pressures.differentiate(z, dz, derivative);
    // Where the derivative is not bounded.
    error = 0;
    for (unsigned int s = 0; s < samples.size(); ++s)
      if (samples[s] > 0.05)
        error = std::max(error,
                         std::abs((forward[s] - backward[s]) / (2 * step) -
                                  derivative[s]));
    deallog << "  derivative that of differences to 1e-5 " << (error < 1e-5)
            << std::endl;
  }


  struct Errors
  {
    double all, peak, area;
  };

  // Against Hertz's solution at the force, over the parts of the cells.
  Errors
  errors(const TwoBodyContact           &contact,
         const TwoBodyContact::Solution &s,
         const Hertz                    &hertz)
  {
    const double a = hertz.contact_radius(s.force), peak = hertz.peak(s.force);
    double       error = 0, norm = 0;
    for (const auto &x : contact.samples(s))
      {
        const double r = std::hypot(x.point[0], x.point[1]) / a,
                     p = peak * std::sqrt(std::max(0., 1 - r * r));
        error += x.area * std::pow(x.pressure - p, 2);
        norm += x.area * p * p;
      }
    return {std::sqrt(error / norm),
            std::abs(s.peak_pressure / peak - 1),
            std::abs(s.contact_area / (numbers::PI * a * a) - 1)};
  }

  double
  difference(const TwoBodyContact           &contact,
             const TwoBodyContact::Solution &a,
             const TwoBodyContact::Solution &b)
  {
    const auto x = contact.samples(a), y = contact.samples(b);
    double     sum = 0, norm = 0;
    for (unsigned int i = 0; i < x.size(); ++i)
      {
        sum += x[i].area * std::pow(x[i].pressure - y[i].pressure, 2);
        norm += y[i].area * y[i].pressure * y[i].pressure;
      }
    return std::sqrt(sum / norm);
  }


  void
  contact(const bool         two_spheres,
          const unsigned int levels_A,
          const unsigned int levels_B,
          const bool         by_hand)
  {
    const Material a{1., 1., 0.3},
      b{two_spheres ? 2. : std::numeric_limits<double>::infinity(), 1.5, 0.2};
    const Hertz    hertz(a, b);
    const auto     A =
      make_sphere(a, Point<3>(gap * up), up, levels_A, 0.3, zone);
    const auto B =
      two_spheres ? make_sphere(b, Point<3>(), -up, levels_B, 0.2, zone) :
                    make_block(b.young,
                               b.poisson,
                               unit_symmetric_tensor<3>(),
                               levels_B,
                               zone);
    const Tensor<1, 3>             approach = -(gap + indentation) * up;
    TwoBodyContact::AdditionalData data;
    const TwoBodyContact           constant(
      A->view(), B->view(), 0., gap + 2 * indentation, data);
    data.reconstruct_pressures = true;
    const TwoBodyContact varying(
      A->view(), B->view(), 0., gap + 2 * indentation, data);
    const auto s = varying.solve(approach), p = constant.solve(approach);
    const auto e = errors(varying, s, hertz), e_p = errors(varying, p, hertz);
    deallog << (two_spheres ? "Two spheres" : "Sphere on a block") << ", "
            << s.active_cells
            << " centres in contact, Hertz ratio of the force "
            << s.force / hertz.force(indentation) << std::endl;
    if (by_hand)
      deallog << "  errors of the pressures " << e.all << ", constant "
              << e_p.all << "; of the peak " << e.peak << ", constant "
              << e_p.peak << "; of the area " << e.area << ", constant "
              << e_p.area << std::endl;
    else
      deallog << "  errors against Hertz: pressures below 0.003 "
              << (e.all < 3e-3) << ", those constant on the cells above 0.05 "
              << (e_p.all > 0.05) << "; peak below 0.001 " << (e.peak < 1e-3)
              << ", area below 0.001 " << (e.area < 1e-3) << std::endl;
    double resultant = 0;
    for (const auto &x : varying.samples(s))
      resultant += x.area * x.pressure;
    deallog << "  force that of the samples to 1e-12 "
            << (std::abs(resultant / s.force - 1) < 1e-12) << std::endl;
    if (two_spheres || by_hand)
      return;
    const auto few = varying.solve(-(gap + 0.03 * indentation) * up);
    deallog << "  a contact of " << few.active_cells
            << " cells keeps them constant "
            << (few.converged && few.sample_pressure.empty()) << std::endl;

    data.iterative = true;
    const TwoBodyContact iterative(
      A->view(), B->view(), 0., gap + 2 * indentation, data);
    deallog << "  iterative: as with matrices to 1e-5 "
            << (difference(varying, iterative.solve(approach), s) < 1e-5)
            << std::endl;

    // The normals change with the steps, and with them the pressures.
    data.iterative = false;
    DeformedContact     deformed(A->view(),
                             B->view(),
                             40.,
                             gap + 2 * indentation,
                             data);
    std::vector<double> changes;
    deformed.solve(approach, 3, 1e-12, &changes);
    deallog << "  about the deformed bodies: changes of the last step below "
            << "1e-3 " << (changes.back() < 1e-3) << ", contracting "
            << (changes[2] < 0.5 * changes[1]) << std::endl;

    KelvinCollocation::MultipoleData multipole;
    const auto                       A_m =
      make_sphere(a, Point<3>(gap * up), up, levels_A, 0.3, zone, &multipole);
    const auto B_m = make_block(b.young,
                                b.poisson,
                                unit_symmetric_tensor<3>(),
                                levels_B,
                                zone,
                                &multipole);
    const TwoBodyContact fast(
      A_m->view(), B_m->view(), 40., gap + 2 * indentation, data);
    deallog << "  multipole, gap from the screened field: as with matrices to "
            << "1e-3 " << (difference(varying, fast.solve(approach), s) < 1e-3)
            << std::endl;
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 2);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(4);
  const bool by_hand = argc > 2;
  if (!by_hand)
    polynomial();
  const unsigned int levels_A = by_hand ? std::atoi(argv[1]) : 7,
                     levels_B = by_hand ? std::atoi(argv[2]) : 8;
  contact(false, levels_A, levels_B, by_hand);
  // A smaller contact, for the same cells.
  contact(true, levels_A + !by_hand, levels_B + !by_hand, by_hand);
}
