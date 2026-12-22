// The Hertz problem of the third medium method (Wriggers, Schroeder and
// Schwarz, A finite element method for contact using a third medium, Comput.
// Mech. 52, 2013, section 4.2), with TwoBodyContact: a cylinder of radius 1,
// E = 7000, nu = 0.3, cut 0.95 above its axis, at the distance 0.05 from a
// block 2.2 wide and 2 high, E = 70000, nu = 0.45, held below. The force is
// 300 per unit length; Hertz's peak pressure for the line contact is
//
//   p0 = sqrt(F M / (pi R)) = 822,  M the modulus of the pair,
//
// and the paper finds 813.
//
// The paper has a plane strain section. Here the bodies are three-
// dimensional, the section extruded over a finite length with free ends, and
// the pressures are read in the middle, |y| < length / 8, where the force
// per length and the pressures are those of a plane state: a uniform
// extension along the axis changes nothing in the relation of the two. The
// flat side on top is held and moves down, instead of the pressure of the
// paper, until the force per length in the middle is 300. On finer cells the
// pressures do not go to Hertz's, but to those of the plane section by finite
// elements (benchmarks/cylinder_plane_contact.cc): a peak 1.0 percent and an
// L2 norm of the difference 3.1 percent off Hertz's, for two reasons of
// similar size: the contact is a quarter of the radius wide, where the circle
// leaves the parabola, and the bodies are no half-spaces. With cells of
// 0.0125 the L2 distance to that reference is 0.3 percent.
//
// With "ellipse" as the first argument, not part of the test: section 4.3
// of the paper, an ellipse of semi-axes 3.3 and 1.65 whose upper half moves
// down by up to 2.4 towards a block 10 by 5 at the distance 0.85, K = mu =
// 3000 in both: the displacement in the middle of the upper face of the
// block. No validation: the paper solves it with finite deformations and
// with a medium that carries load before the bodies touch.
//
// By hand: <cylinder or ellipse> <smallest cell> <length> <cells along
// it before refinement> <1 for the screened field, 0 for the closest points>
// <file for the pressures in the middle>.

#include <fstream>

#include "two_body_contact_common.h"

namespace
{
  const Tensor<1, 3> up({0., 0., 1.});

  // Refine to the size smallest across the line of contact x = 0, z =
  // height, up to the distance strip from it, growing outside. The cells
  // keep the aspect ratio of the coarse mesh along y.
  void
  refine_to_line(Triangulation<2, 3> &tria,
                 const double         height,
                 const double         strip,
                 const double         smallest,
                 const double         largest)
  {
    for (bool changed = true; changed;)
      {
        changed = false;
        for (const auto &cell : tria.active_cell_iterators())
          {
            const Point<3> x = cell->center();
            const double   d = std::hypot(x[0], x[2] - height);
            const double   size =
              std::min(largest, smallest + 0.8 * std::max(0., d - strip));
            // The larger side in the section.
            double across = 0;
            for (const unsigned int line : cell->line_indices())
              {
                const Tensor<1, 3> edge =
                  cell->line(line)->vertex(1) - cell->line(line)->vertex(0);
                across = std::max(across, std::hypot(edge[0], edge[2]));
              }
            if (across > 1.01 * size)
              {
                cell->set_refine_flag();
                changed = true;
              }
          }
        tria.execute_coarsening_and_refinement();
      }
  }


  // The body with the section of the unit circle, cut above the chord
  // between the angles -top and top from the vertical if flat, scaled by
  // the semi-axes, along y. The lowest line is at the height gap.
  std::unique_ptr<Body>
  make_cylinder(const Material &material,
                const double    semi_x,
                const double    semi_z,
                const double    top,
                const bool      flat,
                const double    gap,
                const double    length,
                const double    strip,
                const double    smallest,
                const unsigned int slices,
                const double    held_depth)
  {
    auto body  = std::make_unique<Body>(material, Point<3>(0., 0., gap));
    auto &tria = body->tria;

    const double                r = std::sqrt(0.5), s = 0.35;
    const std::vector<Point<2>> vertices = {{-r, -r},
                                            {r, -r},
                                            {-std::sin(top), std::cos(top)},
                                            {std::sin(top), std::cos(top)},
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
    // The surface is orientable for deal.II only if the cells agree on the
    // directions of their common sides.
    GridTools::consistently_order_cells(cells);
    Triangulation<2> section;
    section.create_triangulation(vertices, cells, SubCellData());
    Triangulation<3> volume;
    GridGenerator::extrude_triangulation(section, slices + 1, length, volume);
    GridGenerator::extract_boundary_mesh(volume, tria);

    // The curved side: neither the ends nor the flat top.
    tria.reset_all_manifolds();
    tria.set_all_manifold_ids(numbers::flat_manifold_id);
    for (const auto &cell : tria.active_cell_iterators())
      {
        const Point<3> x      = cell->center();
        const bool     end    = x[2] < 1e-8 || x[2] > length - 1e-8;
        const bool     on_top = x[1] > std::cos(top) - 1e-8;
        if (!end && !(flat && on_top))
          cell->set_all_manifold_ids(0);
      }
    Tensor<2, 3> L;
    L[0][0] = semi_x;
    L[1][1] = 1;
    L[2][2] = semi_z;
    const Point<3> centre(0., 0., gap + semi_z);
    GridTools::transform(
      [&](const Point<3> &x) {
        return centre + L * Tensor<1, 3>({x[0], x[2] - 0.5 * length, x[1]});
      },
      tria);
    tria.set_manifold(0,
                      AffineManifold(L,
                                     centre,
                                     CylindricalManifold<2, 3>(
                                       Tensor<1, 3>({0., 1., 0.}),
                                       Point<3>())));
    refine_to_line(tria, gap, strip, smallest, 0.35 * semi_z);
    body->assemble(up, held_depth);
    return body;
  }


  std::unique_ptr<Body>
  make_plate(const Material &material,
             const double    width,
             const double    height,
             const double    length,
             const double    strip,
             const double    smallest,
             const unsigned int slices)
  {
    auto             body = std::make_unique<Body>(material, Point<3>());
    Triangulation<3> volume;
    GridGenerator::subdivided_hyper_rectangle(volume,
                                              {3, slices, 1},
                                              {-width / 2,
                                               -length / 2,
                                               -height},
                                              {width / 2, length / 2, 0.});
    GridGenerator::extract_boundary_mesh(volume, body->tria);
    refine_to_line(body->tria, 0., strip, smallest, 0.3 * height);
    body->assemble(up, 0.9999 * height);
    return body;
  }


  // The candidate cells in the middle and their pressures.
  struct Middle
  {
    Middle(const Body &A, const TwoBodyContact &contact, const double length)
      : contact(contact)
      , width(length / 4)
    {
      for (unsigned int i = 0; i < contact.candidates().size(); ++i)
        {
          const Point<3> &x = A.kelvin->centre(contact.candidates()[i]);
          if (std::abs(x[1]) < 0.5 * width)
            {
              index.push_back(i);
              abscissa.push_back(x[0]);
            }
        }
    }
    double
    force(const TwoBodyContact::Solution &s) const
    {
      double sum = 0;
      for (const unsigned int i : index)
        sum += s.pressure[i] * contact.areas()[i] * (contact.normals()[i] * up);
      return sum / width;
    }

    const TwoBodyContact     &contact;
    const double              width;
    std::vector<unsigned int> index;
    std::vector<double>       abscissa;
  };


  void
  print_cells(const Body &A, const Body &B, const TwoBodyContact &contact)
  {
    deallog << "  cylinder " << A.kelvin->n_cells() << " cells, "
            << contact.candidates().size() << " candidates; block "
            << B.kelvin->n_cells() << " cells, "
            << contact.opposite_cells().size()
            << " in the contact, largest ratio of the cells "
            << contact.largest_cell_ratio() << std::endl;
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(4);
  const bool   ellipse  = argc > 1 && std::string(argv[1]) == "ellipse";
  const double smallest = argc > 2 ? std::atof(argv[2]) : 0.05;
  const double length   = argc > 3 ? std::atof(argv[3]) : 3.;
  // The coarse cells along y.
  const unsigned int slices = argc > 4 ? std::atoi(argv[4]) : 1;
  const bool   screened = argc <= 5 || std::atoi(argv[5]) > 0;
  const TwoBodyContact::AdditionalData data;

  if (ellipse)
    {
      // K = mu = 3000.
      const double   gap = 0.85;
      const Material material{6.6, 6750., 0.125};
      const auto     A = make_cylinder(material,
                                   3.3,
                                   1.65,
                                   numbers::PI / 4,
                                   false,
                                   gap,
                                   length,
                                   1.5,
                                   smallest,
                                   slices,
                                   1.6501);
      const auto     B =
        make_plate(material, 10., 5., length, 1.5, smallest, 2 * slices);
      const TwoBodyContact contact(
        A->view(), B->view(), screened ? 4. : 0., gap + 1.2, data);
      print_cells(*A, *B, contact);
      AssertThrow(!contact.compliance_B().empty(),
                  ExcMessage("The displacement of the block needs its "
                             "compliance: bodies of at most 2000 cells."));
      const Middle middle(*A, contact, length);
      for (const double u : {0.9, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8})
        {
          const auto s = contact.solve(-u * up);
          // The displacement of the block under the candidates closest to
          // the middle.
          double closest = 1e10, displacement = 0, peak = 0;
          for (const unsigned int i : middle.index)
            {
              const Point<3> &x = A->kelvin->centre(contact.candidates()[i]);
              const double    d = std::hypot(x[0], x[1]);
              peak              = std::max(peak, s.pressure[i]);
              if (d < closest)
                {
                  closest      = d;
                  displacement = 0;
                  for (unsigned int j = 0; j < s.pressure.size(); ++j)
                    displacement +=
                      contact.compliance_B()(i, j) * s.pressure[j];
                }
            }
          deallog << "  " << u << ": displacement of the block "
                  << displacement << ", force per length " << middle.force(s)
                  << ", peak pressure " << peak << std::endl;
        }
      return 0;
    }

  const double   gap = 0.05, load = 300.;
  const Material material_A{1., 7000., 0.3},
    material_B{std::numeric_limits<double>::infinity(), 70000., 0.45};
  const Hertz  pair(material_A, material_B);
  const double peak = std::sqrt(load * pair.modulus / numbers::PI);
  const double half = 2 * load / (numbers::PI * peak);
  deallog << "Hertz: peak pressure " << peak << ", half width " << half
          << std::endl;
  const auto A = make_cylinder(material_A,
                               1.,
                               1.,
                               std::asin(0.3125),
                               true,
                               gap,
                               length,
                               1.2 * half,
                               smallest,
                               slices,
                               1.9499);
  const auto B =
    make_plate(material_B, 2.2, 2., length, 1.2 * half, smallest, 2 * slices);
  const TwoBodyContact contact(
    A->view(), B->view(), screened ? 40. : 0., gap + 0.06, data);
  print_cells(*A, *B, contact);
  const Middle middle(*A, contact, length);

  // The approach for the force, by the secant method: the force is nearly
  // linear in it.
  double x0 = 0.05, x1 = 0.07;
  auto   s  = contact.solve(-(gap + x0) * up);
  double f0 = middle.force(s) - load;
  s         = contact.solve(-(gap + x1) * up);
  double f1 = middle.force(s) - load;
  for (unsigned int i = 0; i < 20 && std::abs(f1) > 1e-5 * load; ++i)
    {
      const double x2 = x1 - f1 * (x1 - x0) / (f1 - f0);
      x0              = x1;
      f0              = f1;
      x1              = x2;
      s               = contact.solve(-(gap + x1) * up);
      f1              = middle.force(s) - load;
    }

  double moment = 0, highest = 0, error = 0, norm = 0;
  std::ofstream profile;
  if (argc > 6)
    profile.open(argv[6]);
  for (unsigned int k = 0; k < middle.index.size(); ++k)
    {
      const unsigned int i = middle.index[k];
      const double       x = middle.abscissa[k], p = s.pressure[i];
      const double       hertz =
        peak * std::sqrt(std::max(0., 1 - x * x / (half * half)));
      highest = std::max(highest, p);
      moment += p * contact.areas()[i] * x * x / (load * middle.width);
      error += contact.areas()[i] * (p - hertz) * (p - hertz);
      norm += contact.areas()[i] * hertz * hertz;
      profile << x << ' ' << p << ' ' << hertz << '\n';
    }
  deallog << "  approach " << x1 << ", force per length in the middle "
          << middle.force(s) << ", over the whole length "
          << s.force / length << std::endl;
  deallog << "  peak pressure " << highest << " (Hertz ratio "
          << highest / peak << "), half width " << 2 * std::sqrt(moment)
          << " (ratio " << 2 * std::sqrt(moment) / half
          << "), L2 error of the pressure " << std::sqrt(error / norm)
          << std::endl;
}
