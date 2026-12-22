// The patch test of TwoBodyContact: two blocks of the same section, one on
// the other, nu = 0, the outer faces held. The pressure is uniform,
// approach / (1 / E_A + 1 / E_B) for unit heights, whatever the meshes of
// the two faces: matching, A coarser, A finer, B stiffer, B with distorted
// cells. The gap comes from the closest point, then from the screened field.
//
// The transfer cut along the cells of both meshes passes to the accuracy of
// the collocation. The gap of the field is off by the singular flux at the
// edges of B, by some 1e-5 here: less with kappa, 8e-4 of the pressure with
// 160, and with the levels. By hand: <cells per side of A> <of B> <gap> <kappa>
// <levels of the field at the edges>.

#include "two_body_contact_common.h"

namespace
{
  // The block of unit section and height above z, its contact face at pole.
  std::unique_ptr<Body>
  make_column(const double       young,
              const double       z,
              const double       pole,
              const unsigned int n,
              const double       distortion)
  {
    auto body = std::make_unique<Body>(
      Material{std::numeric_limits<double>::infinity(), young, 0.},
      Point<3>(0, 0, pole));
    Triangulation<3> volume;
    GridGenerator::subdivided_hyper_rectangle(volume,
                                              {n, n, n},
                                              Point<3>(-.5, -.5, z),
                                              Point<3>(.5, .5, z + 1));
    GridGenerator::extract_boundary_mesh(volume, body->tria);
    // Moves the vertices within the faces.
    const double pi = numbers::PI;
    GridTools::transform(
      [&](const Point<3> &x) {
        return Point<3>(
          x[0] + distortion * std::sin(2 * pi * x[0]) * std::cos(3 * x[1]),
          x[1] + distortion * std::sin(2 * pi * x[1]) * std::sin(4 * x[0]),
          x[2]);
      },
      body->tria);
    body->assemble(Tensor<1, 3>({0., 0., 1.}), 0.9999);
    return body;
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(3);
  struct Case
  {
    std::string  label;
    unsigned int n_A, n_B;
    double       young_B, distortion;
  };
  std::vector<Case> cases = {{"matching", 6, 6, 1., 0.},
                             {"A coarser", 5, 7, 1., 0.},
                             {"A finer", 7, 5, 1., 0.},
                             {"B stiffer", 5, 7, 3., 0.},
                             {"B distorted", 5, 7, 1., 0.05}};
#ifdef DEBUG
  // For the assertions; it takes minutes otherwise.
  cases = {{"few cells", 3, 4, 1., 0.}};
#endif
  if (argc > 2)
    cases = {{"by hand",
              static_cast<unsigned int>(std::atoi(argv[1])),
              static_cast<unsigned int>(std::atoi(argv[2])),
              1.,
              0.}};
  const double       gap      = argc > 3 ? std::atof(argv[3]) : 0.02;
  const double       kappa    = argc > 4 ? std::atof(argv[4]) : 40;
  const unsigned int levels   = argc > 5 ? std::atoi(argv[5]) : 3;
  const double       approach = 0.01;
  const Tensor<1, 3> up({0., 0., 1.});

  for (const auto &c : cases)
    {
      const auto   A = make_column(1., gap, gap, c.n_A, 0.);
      const auto   B = make_column(c.young_B, -1., 0., c.n_B, c.distortion);
      const double exact = approach / (1 + 1 / c.young_B);
      for (const bool screened : {false, true})
        {
          TwoBodyContact::AdditionalData data;
          data.field.edge_refinements = levels;
          const TwoBodyContact contact(A->view(),
                                       B->view(),
                                       screened ? kappa : 0.,
                                       gap + 0.03,
                                       data);
          const auto s     = contact.solve(-(gap + approach) * up);
          double     error = 0, gap_error = 0;
          for (unsigned int i = 0; i < s.pressure.size(); ++i)
            {
              error = std::max(error, std::abs(s.pressure[i] / exact - 1));
              gap_error =
                std::max(gap_error, std::abs(contact.gaps()[i] / gap - 1));
            }
          deallog << c.label << ", " << c.n_A << " and " << c.n_B
                  << " cells per side, "
                  << (screened ? "screened field" : "closest point") << ": "
                  << s.active_cells << " of " << s.pressure.size()
                  << " cells in contact";
          if (screened)
            deallog << ", errors of the pressure " << error << ", of the gap "
                    << gap_error << std::endl;
          else
            deallog << ", errors below 1e-4, of the pressure "
                    << (error < 1e-4) << ", of the force "
                    << (std::abs(s.force / exact - 1) < 1e-4) << std::endl;
          if (argc > 2 && screened)
            deallog << "  cells of the field " << contact.field()->n_cells()
                    << ", iterations " << contact.field()->flux_iterations()
                    << std::endl;
          if (argc > 2)
            deallog << "  " << error << " " << s.force / exact - 1
                    << std::endl;
        }
    }
}
