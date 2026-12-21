// Checks of the elastic problem of BEMProblem (setup_elastic_problem() and
// the functions after it) on fields whose solution is known, with the
// quadrature rules of a parameter file:
//
//   elastic_bem_check <parameter file> [global refinements] [local levels]
//
// The body is the surface of the block [-2, 2] x [-2, 2] x [-2, 0] (E = 1,
// nu = 0.3), refined globally (1 by default) and then <local levels> times
// (2 by default) about the centre of its top face, so that it has hanging
// nodes, as the block of the contact. The rules are those of the section
// BEMProblem<3> of the parameter file; the other sections are not read.
//
// 1. A rigid motion (a translation and a rotation) prescribed on every
//    node: the traction must vanish.
// 2. Uniaxial compression, sigma = -p e_z e_z: the bottom face clamped to
//    the exact displacement, the pressure p on the top face, the sides
//    free. The displacement of the other nodes and the traction of the
//    bottom must be the exact ones.
// 3. A general linear displacement u = A x, with the same faces: the
//    displacement on the bottom, the traction sigma n on the other faces.
// 4. The uniaxial compression with the pressure on the top face as a
//    traction uniform on each of its cells (the load of the contact).
// 5. The responses at the centres of cells to unit tractions on cells
//    against solves with each load.
// 6. The responses of nodes to unit nodal tractions (the compliance of the
//    contact) against solves with each load, and the nodal areas.
//
// The displacement is linear and the traction constant on each face, so
// the finite element holds them exactly: the errors are those of the
// integration only.

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/timer.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <iomanip>
#include <iostream>

#include "bem_problem.h"
#include "computational_domain.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  if (argc < 2)
    {
      std::cerr << "Usage: elastic_bem_check <parameter file> "
                   "[global refinements] [local levels]"
                << std::endl;
      return 1;
    }
  const unsigned int global = argc > 2 ? std::atoi(argv[2]) : 1;
  const unsigned int local  = argc > 3 ? std::atoi(argv[3]) : 2;
  const double       E = 1, nu = 0.3, mu = E / (2 * (1 + nu)),
               lambda = E * nu / ((1 + nu) * (1 - 2 * nu));

  ComputationalDomain<3> domain;
  BEMProblem<3>          problem(domain);
  {
    ParameterHandler prm;
    ParameterAcceptor::declare_all_parameters(prm);
    prm.parse_input(argv[1], "", true);
    ParameterAcceptor::parse_all_parameters(prm);
  }
  std::cout << "Rules: regular order " << problem.quadrature_order
            << ", singular order " << problem.singular_quadrature_order
            << ", quasi-singular " << problem.quasi_singular_quadrature_type
            << " of orders " << problem.quasi_singular_neumann_quadrature_order
            << " (T) and " << problem.quasi_singular_dirichlet_quadrature_order
            << " (U) below " << problem.quasi_singular_distance_ratio
            << " cell sizes" << std::endl;

  // The surface of the block, refined about the centre of its top face.
  {
    Triangulation<3> volume;
    GridGenerator::subdivided_hyper_rectangle(volume,
                                              {4, 4, 2},
                                              Point<3>(-2, -2, -2),
                                              Point<3>(2, 2, 0));
    GridGenerator::extract_boundary_mesh(volume, domain.tria);
  }
  domain.tria.refine_global(global);
  for (unsigned int level = 0; level < local; ++level)
    {
      const double radius = 0.8 * std::pow(0.5, level);
      for (const auto &cell : domain.tria.active_cell_iterators())
        if (cell->center()[2] > -1e-9 &&
            std::hypot(cell->center()[0], cell->center()[1]) < radius)
          cell->set_refine_flag();
      domain.tria.execute_coarsening_and_refinement();
    }
  std::cout << domain.tria.n_active_cells() << " cells" << std::endl;

  problem.fe = std::make_unique<FE_Q<2, 3>>(1);

  Timer timer;
  problem.setup_elastic_problem({}, E, nu);
  problem.assemble_elastic_system();
  const auto &nodes = problem.elastic_nodes;
  const auto  N     = nodes.size();

  const auto displacement_of = [&](const Tensor<2, 3> &A, const Point<3> &x) {
    return Tensor<1, 3>(A * x);
  };
  const auto stress_of = [&](const Tensor<2, 3> &A) {
    const Tensor<2, 3> strain = 0.5 * (A + transpose(A));
    return Tensor<2, 3>(lambda * trace(strain) * unit_symmetric_tensor<3>() +
                        2 * mu * strain);
  };

  // 1. Rigid motion, every node clamped.
  {
    problem.factorize_elastic_system(std::vector<bool>(N, true));
    const Tensor<1, 3> omega({0.3, -0.2, 0.5}), shift({0.1, 0.2, -0.3});
    std::vector<Tensor<1, 3>> prescribed(N), u, t;
    for (unsigned int n = 0; n < N; ++n)
      prescribed[n] = shift + cross_product_3d(omega, nodes[n].point);
    problem.solve_elastic_system(prescribed, u, t);
    double largest = 0;
    for (unsigned int n = 0; n < N; ++n)
      largest = std::max(largest, t[n].norm());
    std::cout << "1. Rigid motion: largest traction / (E |omega|) = "
              << largest / (E * omega.norm()) << std::endl;
  }

  // 2 and 3. The bottom face clamped to the exact displacement, the
  // traction of the exact stress on the others.
  std::vector<bool> bottom(N);
  for (unsigned int n = 0; n < N; ++n)
    bottom[n] = nodes[n].normal[2] < -0.9;
  problem.factorize_elastic_system(bottom);

  const auto check = [&](const std::string &name, const Tensor<2, 3> &A) {
    const Tensor<2, 3>        sigma = stress_of(A);
    std::vector<Tensor<1, 3>> prescribed(N), u, t;
    for (unsigned int n = 0; n < N; ++n)
      prescribed[n] = bottom[n] ? displacement_of(A, nodes[n].point) :
                                  Tensor<1, 3>(sigma * nodes[n].normal);
    problem.solve_elastic_system(prescribed, u, t);
    double u_error = 0, u_size = 0, t_error = 0, t_size = 0;
    for (unsigned int n = 0; n < N; ++n)
      {
        const Tensor<1, 3> exact_u = displacement_of(A, nodes[n].point);
        const Tensor<1, 3> exact_t = sigma * nodes[n].normal;
        u_size = std::max(u_size, exact_u.norm());
        t_size = std::max(t_size, exact_t.norm());
        if (!bottom[n])
          u_error = std::max(u_error, (u[n] - exact_u).norm());
        else
          t_error = std::max(t_error, (t[n] - exact_t).norm());
      }
    std::cout << name << ": largest error of the displacement "
              << u_error / u_size << ", of the traction of the bottom "
              << t_error / t_size << " (relative to the largest values)"
              << std::endl;
  };

  // Uniaxial compression by p = 1: u = (nu x, nu y, -z) p / E.
  {
    Tensor<2, 3> A;
    A[0][0] = nu / E;
    A[1][1] = nu / E;
    A[2][2] = -1 / E;
    check("2. Uniaxial compression", A);
  }
  {
    Tensor<2, 3> A;
    const double values[3][3] = {{0.2, -0.1, 0.3},
                                 {0.05, -0.4, 0.1},
                                 {-0.2, 0.15, 0.25}};
    for (unsigned int a = 0; a < 3; ++a)
      for (unsigned int b = 0; b < 3; ++b)
        A[a][b] = values[a][b];
    check("3. Linear displacement", A);
  }
  // 4. The uniaxial compression with the pressure of the top face given as
  //    a traction uniform on its cells, the nodal traction of the top zero.
  {
    std::vector<Tensor<1, 3>> prescribed(N), cell_traction(
                                               domain.tria.n_active_cells()),
      u, t;
    for (unsigned int n = 0; n < N; ++n)
      if (bottom[n])
        prescribed[n] = Tensor<1, 3>({nu * nodes[n].point[0] / E,
                                      nu * nodes[n].point[1] / E,
                                      -nodes[n].point[2] / E});
    for (const auto &cell : domain.tria.active_cell_iterators())
      if (cell->center()[2] > -1e-9)
        cell_traction[cell->active_cell_index()] = Tensor<1, 3>({0, 0, -1});
    problem.solve_elastic_system(prescribed, u, t, cell_traction);
    double u_error = 0;
    for (unsigned int n = 0; n < N; ++n)
      if (!bottom[n])
        u_error = std::max(u_error,
                           (u[n] - Tensor<1, 3>({nu * nodes[n].point[0] / E,
                                                 nu * nodes[n].point[1] / E,
                                                 -nodes[n].point[2] / E}))
                             .norm());
    std::cout << "4. Uniaxial compression by cell tractions: largest error "
                 "of the displacement "
              << u_error / (2 / E) << std::endl;
  }

  // 5. The responses at the centres of the top cells to unit tractions on
  //    some of them, against a solve with each load.
  {
    std::vector<unsigned int> top;
    for (const auto &cell : domain.tria.active_cell_iterators())
      if (cell->center()[2] > -1e-9 &&
          std::hypot(cell->center()[0], cell->center()[1]) < 0.5)
        top.push_back(cell->active_cell_index());
    const std::vector<unsigned int> sources(top.begin(),
                                            top.begin() +
                                              std::min<std::size_t>(5,
                                                                    top.size()));
    std::vector<Tensor<1, 3>> directions(sources.size());
    for (unsigned int s = 0; s < sources.size(); ++s)
      directions[s] = Tensor<1, 3>({0.1 * s, -0.2, -1.});
    const auto responses =
      problem.elastic_cell_responses(sources, directions, top);
    double difference = 0, size = 0;
    for (unsigned int s = 0; s < sources.size(); ++s)
      {
        std::vector<Tensor<1, 3>> prescribed(N), cell_traction(
                                                   domain.tria.n_active_cells()),
          u, t;
        cell_traction[sources[s]] = directions[s];
        problem.solve_elastic_system(prescribed, u, t, cell_traction);
        for (unsigned int k = 0; k < top.size(); ++k)
          {
            const Tensor<1, 3> direct =
              problem.elastic_cell_centre_value(u, top[k]);
            difference =
              std::max(difference, (direct - responses[s][k]).norm());
            size = std::max(size, direct.norm());
          }
      }
    std::cout << "5. Responses of " << sources.size() << " cells at "
              << top.size()
              << " cells against direct solves: largest difference "
              << difference / size << " (relative), largest response "
              << size << std::endl;
  }
  // 6. The responses of nodes to unit nodal tractions against direct
  //    solves, and the nodal areas of the top face (16 in all).
  {
    std::vector<unsigned int> top;
    double                    top_area = 0;
    const auto areas = problem.elastic_node_areas(Tensor<1, 3>({0, 0, 1}));
    for (unsigned int n = 0; n < N; ++n)
      if (nodes[n].normal[2] > 0.9)
        {
          top_area += areas[n];
          if (nodes[n].constraints.empty() &&
              std::hypot(nodes[n].point[0], nodes[n].point[1]) < 0.5)
            top.push_back(n);
        }
    const std::vector<unsigned int> sources(top.begin(),
                                            top.begin() +
                                              std::min<std::size_t>(5,
                                                                    top.size()));
    std::vector<Tensor<1, 3>> directions(sources.size());
    for (unsigned int s = 0; s < sources.size(); ++s)
      directions[s] = Tensor<1, 3>({0.1 * s, -0.2, -1.});
    const auto responses =
      problem.elastic_node_responses(sources, directions, top);
    double difference = 0, size = 0;
    for (unsigned int s = 0; s < sources.size(); ++s)
      {
        std::vector<Tensor<1, 3>> prescribed(N), u, t;
        prescribed[sources[s]] = directions[s];
        problem.solve_elastic_system(prescribed, u, t);
        for (unsigned int k = 0; k < top.size(); ++k)
          {
            difference =
              std::max(difference, (u[top[k]] - responses[s][k]).norm());
            size = std::max(size, u[top[k]].norm());
          }
      }
    std::cout << "6. Responses of " << sources.size() << " nodes at "
              << top.size()
              << " nodes against direct solves: largest difference "
              << difference / size << " (relative); area of the top face "
              << top_area << " (16)" << std::endl;
  }
  std::cout << "Time " << timer.wall_time() << " s" << std::endl;
}
