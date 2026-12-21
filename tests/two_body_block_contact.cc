// Contact of an elastic sphere on the face of an elastic block
// (TwoBodyContact), the geometry of a body that is no sphere, everything
// turned so that no direction of the contact is an axis. The gap and the
// normals come from the closest point of the mesh of the block and from the
// screened field outside it, whose flux jumps at the edges of the block.
//
// The faces have the gap in closed form, so it checks both. Hertz holds for
// a half-space, locally: at the same force the contact radius and the
// pressures are his, while the indentation includes the compliance of the
// finite bodies, of relative order (contact radius) / (size). The resultant
// is along the normal of the face. Levels by hand: <levels of the sphere>
// <levels of the block>; a block one level coarser leaves half again the
// error of the pressures.

#include <deal.II/physics/transformations.h>

#include "two_body_contact_common.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  initlog();
  deallog << std::setprecision(4);
  const double       reference = 0.005;
  const unsigned int levels_A  = argc > 1 ? std::atoi(argv[1]) : 5;
  const unsigned int levels_B  = argc > 2 ? std::atoi(argv[2]) : 6;

  // The outward normal of the face, the third axis rotated by the rotation
  // of the block.
  const Tensor<1, 3>   x_axis({1., 0., 0.}), y_axis({0., 1., 0.});
  const double         alpha = 0.4, beta = 0.3;
  const Tensor<2, 3>   rotation =
    Physics::Transformations::Rotations::rotation_matrix_3d(y_axis, beta) *
    Physics::Transformations::Rotations::rotation_matrix_3d(x_axis, alpha);
  const Tensor<1, 3> up = rotation * Tensor<1, 3>({0., 0., 1.});

  // The block [-1, 1]^2 x [-2, 0], its lower face held.
  Body block({std::numeric_limits<double>::infinity(), 2., 0.2}, Point<3>());
  {
    Triangulation<3> volume;
    GridGenerator::hyper_rectangle(volume, {-1., -1., -2.}, {1., 1., 0.});
    GridGenerator::extract_boundary_mesh(volume, block.tria);
    GridTools::transform(
      [&](const Point<3> &x) { return Point<3>(rotation * x); }, block.tria);
    block.tria.refine_global(2);
    block.refine(levels_B, 0.6, 0.1);
    block.assemble(up, 1.99);
  }
  const auto sphere =
    make_sphere({1., 1., 0.3}, Point<3>(reference * up), up, levels_A, 0.2);
  const Hertz hertz(sphere->material, block.material);

  for (const bool screened : {false, true})
    {
      const double                   largest = 0.004;
      const Distance                 distance(block, 10., screened);
      TwoBodyContact::AdditionalData data;
      data.screened_gap = screened;
      const TwoBodyContact contact(sphere->view(),
                                   block.view(),
                                   *distance.distance,
                                   reference + 1.2 * largest,
                                   data);
      if (!screened)
        deallog << "Sphere " << sphere->kelvin->n_cells() << " cells, "
                << contact.candidates().size() << " candidates; block "
                << block.kelvin->n_cells() << " cells, "
                << contact.opposite_cells().size()
                << " in the contact, largest ratio of the cells "
                << contact.largest_cell_ratio() << std::endl;
      std::vector<double> r;
      double              gap = 0, normal = 0;
      for (unsigned int i = 0; i < contact.candidates().size(); ++i)
        {
          const Tensor<1, 3> x =
            sphere->kelvin->centre(contact.candidates()[i]) - Point<3>();
          r.push_back((x - (x * up) * up).norm());
          gap    = std::max(gap, std::abs(contact.gaps()[i] - x * up));
          normal = std::max(normal, (contact.normals()[i] - up).norm());
        }
      const std::string label = screened ? "screened field" : "closest point";
      deallog << label << ": errors below 1e-4, of the gap " << (gap < 1e-4)
              << ", of the normal " << (normal < 1e-4) << std::endl;
      if (screened)
        deallog << "  they are " << gap << " and " << normal << std::endl;
      for (const double d : {0.002, largest})
        {
          const auto solution = contact.solve(-(reference + d) * up);
          print(label, contact, solution, hertz, d, r);
          deallog << "  resultant along the normal to 1e-3 "
                  << ((solution.resultant / solution.force - up).norm() < 1e-3)
                  << std::endl;
        }
    }
}
