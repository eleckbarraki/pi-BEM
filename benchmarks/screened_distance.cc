// The distance from the screened field (ScreenedGap) against the exact one
// and against the closest point of the mesh, with the parameters that decide
// its accuracy and its cost: kappa, the size of the cells, the levels of
// refinement along sharp edges, the Newton steps.
//
// The bodies are a unit sphere, a torus of radii 1 and 0.4, whose inner side
// has curvatures of both signs, and the block [-1, 1]^2 x [-2, 0]. The points
// lie at known distances from 0.001 to 0.1 along the normals; those of the
// block in three sets: over the upper face, far from the edges and up to a
// thousandth of its side from them, and beyond the edges, where the normal
// turns. Each line of the output, comma separated, has the largest errors of
//
//   the distance d = -log(phi) / kappa as it is,
//   the gap and the normal after the Newton steps,
//   the gap and the normal of the closest point,
//
// the times of the flux, of the evaluation and of the closest points, for
// the points of all sets together, and the errors of the gap and of the
// normal that nine points of ten do not exceed.
//
//   mpirun -np <n> screened_distance <study: kappa, mesh, edge or steps>

#include <deal.II/base/mpi.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/timer.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "screened_gap.h"

using namespace dealii;

namespace
{
  struct Set
  {
    std::string               name;
    std::vector<double>       distances;
    std::vector<Point<3>>     points;
    std::vector<Tensor<1, 3>> normals;
    void
    add(const Point<3> &foot, const Tensor<1, 3> &normal)
    {
      for (const double s : {0.001, 0.003, 0.01, 0.03, 0.1})
        {
          distances.push_back(s);
          points.push_back(foot + s * normal);
          normals.push_back(normal);
        }
    }
  };


  std::vector<Set>
  make_body(const std::string &body, Triangulation<2, 3> &tria)
  {
    std::vector<Set> sets;
    const auto       fraction = [](const unsigned int i, const double root) {
      return std::fmod((i + 0.5) * root, 1.);
    };
    const unsigned int n = 100;
    if (body == "sphere")
      {
        GridGenerator::hyper_sphere(tria);
        sets.push_back({"sphere", {}, {}, {}});
        for (unsigned int i = 0; i < n; ++i)
          {
            const double z   = 2 * fraction(i, 0.754877666) - 1,
                         phi = 2 * numbers::PI * fraction(i, 0.569840291),
                         r   = std::sqrt(1 - z * z);
            const Tensor<1, 3> x({r * std::cos(phi), r * std::sin(phi), z});
            sets.back().add(Point<3>(x), x);
          }
      }
    else if (body == "torus")
      {
        // About the second axis in deal.II.
        GridGenerator::torus(tria, 1., 0.4);
        sets.push_back({"torus", {}, {}, {}});
        for (unsigned int i = 0; i < n; ++i)
          {
            const double u = 2 * numbers::PI * fraction(i, 0.754877666),
                         v = 2 * numbers::PI * fraction(i, 0.569840291);
            const Tensor<1, 3> out({std::cos(u), 0., std::sin(u)}),
              axis({0., 1., 0.});
            const Tensor<1, 3> normal = std::cos(v) * out + std::sin(v) * axis;
            sets.back().add(Point<3>(out + 0.4 * normal), normal);
          }
      }
    else
      {
        Triangulation<3> volume;
        GridGenerator::hyper_rectangle(volume, {-1., -1., -2.}, {1., 1., 0.});
        GridGenerator::extract_boundary_mesh(volume, tria);
        const Tensor<1, 3> up({0., 0., 1.}), side({1., 0., 0.});
        sets.push_back({"face", {}, {}, {}});
        for (unsigned int i = 0; i < n; ++i)
          sets.back().add(Point<3>(1.2 * fraction(i, 0.754877666) - 0.6,
                                   1.2 * fraction(i, 0.569840291) - 0.6,
                                   0.),
                          up);
        sets.push_back({"face at the edge", {}, {}, {}});
        for (unsigned int i = 0; i < n; ++i)
          sets.back().add(
            Point<3>(1 - 0.002 * std::pow(50., fraction(i, 0.754877666)),
                     1.2 * fraction(i, 0.569840291) - 0.6,
                     0.),
            up);
        sets.push_back({"beyond the edge", {}, {}, {}});
        for (unsigned int i = 0; i < n; ++i)
          {
            const double angle =
              0.5 * numbers::PI * fraction(i, 0.754877666);
            sets.back().add(
              Point<3>(1., 1.2 * fraction(i, 0.569840291) - 0.6, 0.),
              std::cos(angle) * up + std::sin(angle) * side);
          }
      }
    return sets;
  }


  void
  run(const std::string &study,
      const std::string &body,
      const unsigned int refinements,
      const double       kappa,
      const unsigned int edge_refinements,
      const unsigned int steps)
  {
    Triangulation<2, 3>     tria;
    const auto              sets = make_body(body, tria);
    tria.refine_global(refinements);
    std::vector<Point<3>> points;
    for (const auto &set : sets)
      points.insert(points.end(), set.points.begin(), set.points.end());
    ScreenedGap::AdditionalData data;
    data.edge_refinements = edge_refinements;
    data.steps            = steps;
    const MPI_Comm    comm = MPI_COMM_WORLD;
    MPI_Barrier(comm);
    Timer             timer(comm);
    const ScreenedGap field(tria, 2, kappa, points, 0.12, comm, data);
    const double      flux_time = timer.wall_time();
    const auto        gaps      = field.evaluate(points);
    const double      time      = timer.wall_time() - flux_time;
    const auto        raw       = field.field().evaluate(points);

    // The closest point on the mesh of the body, each process a part.
    const MappingQ<2, 3> mapping(2);
    const FE_DGQ<2, 3>   fe(0);
    DoFHandler<2, 3>     dof_handler(tria);
    dof_handler.distribute_dofs(fe);
    Vector<double> none(dof_handler.n_dofs());
    MPI_Barrier(comm);
    timer.restart();
    const ObstacleDistance mesh(mapping, dof_handler, 2, none, none, kappa, comm, ObstacleDistance::AdditionalData());
    const unsigned int     n    = points.size(),
                       rank     = Utilities::MPI::this_mpi_process(comm),
                       ranks    = Utilities::MPI::n_mpi_processes(comm);
    std::vector<double> closest(4 * n, 0.);
    for (unsigned int i = n * rank / ranks; i < n * (rank + 1) / ranks; ++i)
      {
        const auto         c = mesh.closest_point(points[i]);
        const Tensor<1, 3> r = points[i] - c.point;
        closest[4 * i]       = c.distance;
        for (unsigned int d = 0; d < 3; ++d)
          closest[4 * i + 1 + d] = r[d] / c.distance;
      }
    Utilities::MPI::sum(closest, comm, closest);
    const double closest_time = timer.wall_time();

    // By distance: the points of a set come by fives.
    unsigned int first = 0;
    for (const auto &set : sets)
      {
        for (unsigned int j = 0; j < 5; ++j)
          {
            const double s         = set.distances[j];
            double       raw_error = 0, gap = 0, normal = 0, gap_closest = 0,
                   normal_closest = 0;
            std::vector<double> gap_errors, normal_errors;
            for (unsigned int k = j; k < set.points.size(); k += 5)
              {
                const unsigned int i = first + k;
                raw_error = std::max(raw_error, std::abs(raw[i].distance - s));
                gap_errors.push_back(std::abs(gaps[i].distance - s));
                normal_errors.push_back(
                  (gaps[i].normal - set.normals[k]).norm());
                gap_closest =
                  std::max(gap_closest, std::abs(closest[4 * i] - s));
                normal_closest =
                  std::max(normal_closest,
                           (Tensor<1, 3>({closest[4 * i + 1],
                                          closest[4 * i + 2],
                                          closest[4 * i + 3]}) -
                            set.normals[k])
                             .norm());
              }
            std::sort(gap_errors.begin(), gap_errors.end());
            std::sort(normal_errors.begin(), normal_errors.end());
            const unsigned int most = (9 * gap_errors.size() - 1) / 10;
            gap                     = gap_errors.back();
            normal                  = normal_errors.back();
            if (rank == 0)
              std::cout << study << ',' << set.name << ',' << s << ','
                        << tria.n_active_cells() << ',' << field.n_cells()
                        << ','
                        << tria.begin_active()->diameter() / std::sqrt(2.)
                        << ',' << kappa << ',' << edge_refinements << ','
                        << steps << ',' << raw_error << ',' << gap << ','
                        << normal << ',' << gap_closest << ','
                        << normal_closest << ',' << field.flux_iterations()
                        << ',' << flux_time << ',' << time << ','
                        << closest_time << ',' << n << ','
                        << gap_errors[most] << ',' << normal_errors[most]
                        << std::endl;
          }
        first += set.points.size();
      }
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  const std::string study = argc > 1 ? argv[1] : "kappa";
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << "study,points,distance,cells,field_cells,cell_size,kappa,"
                 "edge_levels,steps,distance_error,gap_error,normal_error,closest_gap_"
                 "error,closest_normal_error,iterations,flux_time,gap_time,"
                 "closest_time,n_points,most_gap_error,most_normal_error"
              << std::endl;
  if (study == "kappa")
    for (const std::string body : {"sphere", "torus", "block"})
      for (const double kappa : {2.5, 5., 10., 20., 40., 80., 160.})
        run(study, body, body == "torus" ? 3 : 4, kappa, 3, 32);
  else if (study == "mesh")
    for (const std::string body : {"sphere", "torus", "block"})
      for (const unsigned int less : {3, 2, 1, 0})
        run(study, body, (body == "torus" ? 4 : 5) - less, 20., 3, 32);
  else if (study == "edge")
    for (const unsigned int levels : {0, 1, 2, 3, 4, 5, 6, 7})
      run(study, "block", 4, 20., levels, 32);
  else
    for (const std::string body : {"sphere", "torus", "block"})
      for (const unsigned int steps : {1, 2, 4, 8, 16, 32})
        run(study, body, body == "torus" ? 3 : 4, 20., 3, steps);
}
