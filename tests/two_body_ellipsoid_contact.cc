// Contact of an elastic half ellipsoid on an elastic block (TwoBodyContact)
// against Hertz's elliptical contact.
//
// The setting is the three-dimensional counterpart of the Hertz problem of
// the third medium method (Wriggers, Schroeder and Schwarz, A finite element
// method for contact using a third medium, Comput. Mech. 52, 2013), with the
// data of Nguyen-Thanh, De Lorenzis and Wriggers, Isogeometric contact
// analysis using a third medium, WCCM XI, 2014, Fig. 1: a half disc of
// radius 1, E = 7000, nu = 0.3, at the distance 0.05 from a block 2 by 2, E =
// 7000, nu = 0.45. There the section is plane and the flat side carries a
// pressure, whose value is not given; here the flat side is held and moves
// towards the block.
// - The half ball of radius 1, that same section.
// - The half ellipsoid of semi-axes 1, 0.6 and, along the normal, 0.8: a
//   body that is no sphere, with an elliptical contact. Its axes are turned
//   with respect to the mesh of the block, and everything with respect to
//   the coordinates.
//
// With A = 1 / (2 R1) <= B = 1 / (2 R2) half the curvatures, a >= b the
// semi-axes of the contact, e its eccentricity, K and E the complete elliptic
// integrals of e, p0 the peak pressure and M the modulus of the pair,
//
//   A = p0 b (K - E) / (M e^2 a^2),  B = p0 b (a^2 / b^2 E - K) / (M e^2 a^2),
//   indentation = p0 b K / M,        force = 2 pi / 3 p0 a b
//
// (Johnson, Contact Mechanics, 1985, section 4.2). The computed semi-axes
// come from the second moments of the pressures, a^2 / 5 for Hertz's. They
// and the pressures are compared at the same force: at the same indentation
// the force differs also by the compliance of the finite bodies.
//
// Levels by hand: <levels of the upper body> <levels of the block>.

#include <deal.II/physics/transformations.h>

#include "two_body_contact_common.h"

namespace
{
  // Hertz's elliptical contact, for the radii of curvature R1 >= R2.
  struct EllipticalHertz
  {
    EllipticalHertz(const double R1, const double R2, const double modulus)
      : modulus(modulus)
    {
      // The eccentricity by bisection on the ratio of the curvatures, which
      // grows with it; a circle is the limit e = 0.
      const double ratio = R1 / R2;
      double       lower = 1e-4, upper = 1 - 1e-12;
      const auto   ratio_of = [&](const double e) {
        const double K = std::comp_ellint_1(e), E = std::comp_ellint_2(e);
        return (E / (1 - e * e) - K) / (K - E);
      };
      for (unsigned int i = 0; i < 100; ++i)
        {
          const double middle = 0.5 * (lower + upper);
          (ratio_of(middle) < ratio ? lower : upper) = middle;
        }
      e = lower;
      K = std::comp_ellint_1(e);
      // a^2 / indentation
      g = (K - std::comp_ellint_2(e)) / (K * e * e) * 2 * R1;
    }
    double
    force(const double indentation) const
    {
      return 2 * numbers::PI / 3 * modulus / K * std::sqrt(g) *
             std::pow(indentation, 1.5);
    }
    // The semi-axes and the peak pressure at a force.
    std::array<double, 3>
    at_force(const double P) const
    {
      const double indentation = std::pow(P / force(1.), 2. / 3.);
      const double a = std::sqrt(g * indentation), b = a * std::sqrt(1 - e * e);
      return {{a, b, 3 * P / (2 * numbers::PI * a * b)}};
    }
    const double modulus;
    double       e, K, g;
  };


  // Half of the ellipsoid of the given semi-axes, the last one along the
  // normal of the contact, in the axes of the columns of frame, with the
  // contact at pole. The flat side is held.
  std::unique_ptr<Body>
  make_half_ellipsoid(const Material              &material,
                      const std::array<double, 3> &semi_axes,
                      const Tensor<2, 3>          &frame,
                      const Point<3>              &pole,
                      const unsigned int           levels,
                      const double                 zone)
  {
    auto         body = std::make_unique<Body>(material, pole);
    auto        &tria = body->tria;
    Tensor<2, 3> L;
    Tensor<1, 3> up;
    for (unsigned int i = 0; i < 3; ++i)
      {
        up[i] = frame[i][2];
        for (unsigned int j = 0; j < 3; ++j)
          L[i][j] = frame[i][j] * semi_axes[j];
      }
    const Point<3> centre = pole + semi_axes[2] * up;

    // The half ball x > 0 of deal.II, its axis turned to -z.
    Triangulation<3> volume;
    GridGenerator::half_hyper_ball(volume);
    GridGenerator::extract_boundary_mesh(volume, tria);
    tria.reset_all_manifolds();
    tria.set_all_manifold_ids(numbers::flat_manifold_id);
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->center()[0] > 1e-8)
        cell->set_all_manifold_ids(0);
    GridTools::transform(
      [&](const Point<3> &x) {
        return centre + L * Tensor<1, 3>({x[1], x[2], -x[0]});
      },
      tria);
    tria.set_manifold(0, AffineManifold(L, centre, SphericalManifold<2, 3>()));
    tria.refine_global(2);
    body->refine(levels, 0.4, zone);
    body->assemble(up, 0.999 * semi_axes[2]);
    return body;
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(4);
  const double       reference = 0.05;
  const unsigned int levels_A  = argc > 1 ? std::atoi(argv[1]) : 4;
  const unsigned int levels_B  = argc > 2 ? std::atoi(argv[2]) : 6;
  const double       zone      = 0.1;

  const Tensor<1, 3> x_axis({1., 0., 0.}), y_axis({0., 1., 0.}),
    z_axis({0., 0., 1.});
  using namespace Physics::Transformations::Rotations;
  const Tensor<2, 3> rotation = Tensor<2, 3>(rotation_matrix_3d(y_axis, 0.3)) *
                                Tensor<2, 3>(rotation_matrix_3d(x_axis, 0.4));
  const Tensor<2, 3> frame =
    rotation * Tensor<2, 3>(rotation_matrix_3d(z_axis, 0.5));
  const Tensor<1, 3> up = rotation * z_axis;

  const auto block = make_block(7000., 0.45, rotation, levels_B, zone);
  const std::vector<double> indentations = {0.002, 0.004};

  for (const auto &semi_axes : std::vector<std::array<double, 3>>{
         {{1., 1., 1.}}, {{1., 0.6, 0.8}}})
    {
      const double          R1 = semi_axes[0] * semi_axes[0] / semi_axes[2],
                   R2 = semi_axes[1] * semi_axes[1] / semi_axes[2];
      const Material        material{std::sqrt(R1 * R2), 7000., 0.3};
      const Hertz           pair(material, block->material);
      const EllipticalHertz hertz(R1, R2, pair.modulus);
      const auto            upper = make_half_ellipsoid(material,
                                             semi_axes,
                                             frame,
                                             Point<3>(reference * up),
                                             levels_A,
                                             zone);
      deallog << "Semi-axes " << semi_axes[0] << ' ' << semi_axes[1] << ' '
              << semi_axes[2] << ": radii of curvature " << R1 << ' ' << R2
              << ", ratio of the axes of the contact "
              << std::sqrt(1 - hertz.e * hertz.e) << std::endl;
      const TwoBodyContact contact(upper->view(),
                                   block->view(),
                                   40.,
                                   reference + 1.2 * indentations.back(),
                                   TwoBodyContact::AdditionalData());
      deallog << "  " << upper->kelvin->n_cells() << " cells, "
              << contact.candidates().size() << " candidates; block "
              << block->kelvin->n_cells() << " cells, "
              << contact.opposite_cells().size()
              << " in the contact, largest ratio of the cells "
              << contact.largest_cell_ratio() << std::endl;

      // The candidates in the axes of the contact.
      const unsigned int    n = contact.candidates().size();
      std::vector<Point<2>> x(n);
      double                gap = 0, normal = 0;
      for (unsigned int i = 0; i < n; ++i)
        {
          const Tensor<1, 3> y =
            upper->kelvin->centre(contact.candidates()[i]) - Point<3>();
          for (unsigned int c = 0; c < 3; ++c)
            {
              x[i][0] += y[c] * frame[c][0];
              x[i][1] += y[c] * frame[c][1];
            }
          gap    = std::max(gap, std::abs(contact.gaps()[i] - y * up));
          normal = std::max(normal, (contact.normals()[i] - up).norm());
        }
      deallog << "  errors of the gap and of the normal below 1e-4: "
              << (gap < 1e-4) << ' ' << (normal < 1e-4) << std::endl;
      if (argc > 1)
        deallog << "  they are " << gap << ' ' << normal << std::endl;

      for (const double d : indentations)
        {
          const auto s = contact.solve(-(reference + d) * up);
          const auto [a, b, peak] = hertz.at_force(s.force);
          double moment_x = 0, moment_y = 0, error = 0, norm = 0;
          for (unsigned int i = 0; i < n; ++i)
            {
              const double load = s.pressure[i] * contact.areas()[i];
              moment_x += load * x[i][0] * x[i][0] / s.force;
              moment_y += load * x[i][1] * x[i][1] / s.force;
              const double p =
                peak * std::sqrt(std::max(0.,
                                          1 - std::pow(x[i][0] / a, 2) -
                                            std::pow(x[i][1] / b, 2)));
              error += contact.areas()[i] * std::pow(s.pressure[i] - p, 2);
              norm += contact.areas()[i] * p * p;
            }
          deallog << "  indentation " << d << ": force " << s.force
                  << " (Hertz ratio " << s.force / hertz.force(d)
                  << "), semi-axes " << std::sqrt(5 * moment_x) << ' '
                  << std::sqrt(5 * moment_y) << " (ratios "
                  << std::sqrt(5 * moment_x) / a << ' '
                  << std::sqrt(5 * moment_y) / b << "), peak pressure "
                  << s.peak_pressure << " (ratio " << s.peak_pressure / peak
                  << "), L2 error of the pressure " << std::sqrt(error / norm)
                  << ", " << s.active_cells << " cells" << std::endl;
        }
    }
}
