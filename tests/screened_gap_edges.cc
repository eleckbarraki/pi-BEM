// The gap from the screened field (ScreenedGap) for points whose closest
// point is on a sharp edge or at a corner, where the normal turns between
// those of the faces, and for points over a face close to its edge:
//
//   the edges of a skew block, of 60 and of 120 degrees,
//   the edge and the corner of a cube,
//   the rim of a cylinder, between a plane and a curved face,
//   the edge into an L-shaped body, that is never the closest point, and
//   points in that body, that have no gap.
//
// The errors of the gap are in parts of the cells of the field along the
// edges, by which they are set.

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>

#include "../tests/tests.h"
#include "screened_gap.h"

namespace
{
  struct Points
  {
    std::vector<Point<3>>     x;
    std::vector<double>       distances;
    std::vector<Tensor<1, 3>> normals;

    void
    add(const Point<3> &foot, const Tensor<1, 3> &normal)
    {
      for (const double s : {0.01, 0.03, 0.1})
        {
          x.push_back(foot + s * normal);
          distances.push_back(s);
          normals.push_back(normal);
        }
    }

    // Beyond an edge through a point, between the normals of its faces, and
    // at 0.01 from it over each of them.
    void
    add_edge(const Point<3>     &edge,
             const Tensor<1, 3> &n_1,
             const Tensor<1, 3> &n_2)
    {
      for (const double part : {0.1, 0.4, 0.5, 0.8})
        {
          const Tensor<1, 3> n = (1 - part) * n_1 + part * n_2;
          add(edge, n / n.norm());
        }
      const double c = n_1 * n_2, s = std::sqrt(1 - c * c);
      add(edge - 0.01 / s * (n_2 - c * n_1), n_1);
      add(edge - 0.01 / s * (n_1 - c * n_2), n_2);
    }
  };


  void
  check(const std::string         &name,
        const Triangulation<2, 3> &body,
        const Points              &points)
  {
    ScreenedGap::AdditionalData data;
    data.edge_refinements = 4;
    const ScreenedGap field(
      body, 2, 20., points.x, 0.12, MPI_COMM_WORLD, data);
    const auto gaps = field.evaluate(points.x);
    double     size = std::numeric_limits<double>::infinity();
    for (const auto &cell : body.active_cell_iterators())
      size = std::min(size, cell->diameter() / std::sqrt(2.) / 16);
    double gap = 0, normal = 0;
    for (unsigned int i = 0; i < gaps.size(); ++i)
      {
        gap = std::max(gap,
                       std::abs(gaps[i].distance - points.distances[i]) / size);
        // An error of the foot is one of the normal over the gap.
        normal = std::max(normal,
                          (gaps[i].normal - points.normals[i]).norm() *
                            points.distances[i] / size);
      }
    deallog << name << ": " << gaps.size()
            << " points, errors of the gap below 0.1 cells " << (gap < 0.1)
            << ", of the normal " << (normal < 0.2) << std::endl;
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();

  const Tensor<1, 3> up({0., 0., 1.}), right({1., 0., 0.}),
    back({0., 1., 0.});
  {
    Triangulation<3>    volume;
    Triangulation<2, 3> body;
    GridGenerator::hyper_cube(volume, -1., 1.);
    GridGenerator::extract_boundary_mesh(volume, body);
    body.refine_global(3);
    Points edge, corner;
    edge.add_edge(Point<3>(1., 0.137, 1.), up, right);
    check("cube, edge", body, edge);
    corner.add(Point<3>(1., 1., 1.), (up + right + back) / std::sqrt(3.));
    corner.add(Point<3>(1., 1., 1.), (2. * up + right + 2. * back) / 3.);
    check("cube, corner", body, corner);
  }
  {
    // Sheared along x by the height: 60 degrees at one edge above, 120 at
    // the other.
    Triangulation<3>    volume;
    Triangulation<2, 3> body;
    GridGenerator::hyper_cube(volume, -1., 1.);
    const double shear = 1. / std::sqrt(3.);
    GridTools::transform(
      [&](const Point<3> &x) {
        return Point<3>(x[0] + shear * x[2], x[1], x[2]);
      },
      volume);
    GridGenerator::extract_boundary_mesh(volume, body);
    body.refine_global(3);
    const Tensor<1, 3> side =
      (right - shear * up) / std::sqrt(1 + shear * shear);
    Points acute, obtuse;
    acute.add_edge(Point<3>(1. + shear, 0.137, 1.), up, side);
    check("skew block, 60 degrees", body, acute);
    obtuse.add_edge(Point<3>(-1. + shear, 0.137, 1.), up, -side);
    check("skew block, 120 degrees", body, obtuse);
  }
  {
    Triangulation<3>    volume;
    Triangulation<2, 3> body;
    GridGenerator::cylinder(volume, 1., 1.);
    GridGenerator::extract_boundary_mesh(volume, body);
    body.reset_all_manifolds();
    body.set_all_manifold_ids(numbers::flat_manifold_id);
    for (const auto &cell : body.active_cell_iterators())
      if (std::abs(cell->center()[0]) < 0.9)
        cell->set_all_manifold_ids(1);
    body.set_manifold(1, CylindricalManifold<2, 3>(0));
    body.refine_global(3);
    const Tensor<1, 3> out({0., std::cos(0.4), std::sin(0.4)});
    Points             rim;
    rim.add_edge(Point<3>(right + out), right, out);
    check("cylinder, rim", body, rim);
  }
  {
    // The cube without its part with x, z < 0: under its two faces, near to
    // the edge where they meet.
    Triangulation<3>    volume;
    Triangulation<2, 3> body;
    GridGenerator::subdivided_hyper_L(volume,
                                      {2, 2, 2},
                                      Point<3>(-1., -1., -1.),
                                      Point<3>(1., 1., 1.),
                                      {1, 2, 1});
    GridGenerator::extract_boundary_mesh(volume, body);
    body.refine_global(2);
    Points notch;
    for (const double from_edge : {0.12, 0.2, 0.4})
      {
        notch.add(Point<3>(-from_edge, 0.137, 0.), -up);
        notch.add(Point<3>(0., 0.137, -from_edge), -right);
      }
    check("L-shaped body, edge into it", body, notch);
    // In the body the field is zero but for the error of the integrals.
    std::vector<Point<3>> inside;
    for (const double x : {0.05, 0.1, 0.3})
      for (const double z : {0.01, 0.1, 0.3})
        inside.emplace_back(x, 0.137, z);
    const ScreenedGap field(body, 2, 20., inside, 0.12);
    unsigned int      none = 0;
    for (const auto &gap : field.evaluate(inside))
      none += gap.distance == std::numeric_limits<double>::infinity();
    deallog << "in the L-shaped body: no gap from " << none << " of "
            << inside.size() << " points" << std::endl;
  }
}
