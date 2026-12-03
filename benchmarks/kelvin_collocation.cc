// Timings of KelvinCollocation on a sphere refined about a pole, as the body
// of the Kelvin contact is about its contact points:
//
//   kelvin_collocation <threads> <global refinements> <local levels>
//                      <candidates radius> [repetitions]
//
// The sphere of radius 1 (MappingQ of degree 2) is refined globally, then
// <local levels> times within shrinking distances of the south pole
// (0.3 * 0.6^level, as Contact refinement radius = 0.3). The candidates are
// the cells within <candidates radius> of the pole; the cap, Dirichlet, the
// cells above z = 0.5. Each phase is run <repetitions> times (3 by default)
// and its fastest time printed, with a checksum of the solution of a load
// for comparing two builds: identical for changes that only move data,
// equal to round-off for changes of the integration.

#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>

#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/lapack_full_matrix.h>

#include <dlfcn.h>

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

#include "kelvin_collocation.h"

namespace
{
  // As in main.cc: the threads of the BLAS that is loaded.
  void
  limit_blas_threads(const int n_threads)
  {
    using Setter = void (*)(int);
    for (const char *name : {"openblas_set_num_threads", "MKL_Set_Num_Threads"})
      if (const auto set = reinterpret_cast<Setter>(dlsym(RTLD_DEFAULT, name)))
        set(n_threads);
  }

  template <typename F>
  double
  fastest(const unsigned int repetitions, const F &f)
  {
    double best = std::numeric_limits<double>::max();
    for (unsigned int r = 0; r < repetitions; ++r)
      {
        Timer timer;
        f();
        best = std::min(best, timer.wall_time());
      }
    return best;
  }
} // namespace


int
main(int argc, char **argv)
{
  if (argc < 5)
    {
      std::cerr << "usage: kelvin_collocation <threads> <global refinements> "
                   "<local levels> <candidates radius> [repetitions]\n";
      return 1;
    }
  const unsigned int threads     = std::atoi(argv[1]);
  const unsigned int global      = std::atoi(argv[2]);
  const unsigned int levels      = std::atoi(argv[3]);
  const double       reach       = std::atof(argv[4]);
  const unsigned int repetitions = argc > 5 ? std::atoi(argv[5]) : 3;
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, threads);
  limit_blas_threads(threads);

  Triangulation<2, 3> tria;
  GridGenerator::hyper_sphere(tria, Point<3>(), 1.);
  tria.set_all_manifold_ids(0);
  tria.set_manifold(0, SphericalManifold<2, 3>(Point<3>()));
  tria.refine_global(global);
  const Point<3> pole(0, 0, -1);
  for (unsigned int level = 0; level < levels; ++level)
    {
      const double within = 0.3 * std::pow(0.6, level);
      for (const auto &cell : tria.active_cell_iterators())
        if (cell->center().distance(pole) < within)
          cell->set_refine_flag();
      tria.execute_coarsening_and_refinement();
    }
  const MappingQ<2, 3> mapping(2);

  Timer             timer;
  KelvinCollocation kelvin(tria, mapping, 1., 0.3);
  const double      construction = timer.wall_time();
  const unsigned int n           = kelvin.n_cells();

  std::vector<bool>         dirichlet(n);
  std::vector<unsigned int> candidates;
  std::vector<Tensor<1, 3>> normals;
  for (unsigned int i = 0; i < n; ++i)
    {
      dirichlet[i] = kelvin.centre(i)[2] > 0.5;
      if (kelvin.centre(i).distance(pole) < reach)
        {
          candidates.push_back(i);
          normals.push_back(kelvin.normal(i));
        }
    }

  const double assembly = fastest(repetitions, [&]() { kelvin.assemble(); });
  const double factorisation =
    fastest(repetitions, [&]() { kelvin.factorize(dirichlet); });
  // A bare LU of the same size, filled outside the timing: the rest of
  // factorize() is the copy.
  double lu = std::numeric_limits<double>::max();
  for (unsigned int r = 0; r < repetitions; ++r)
    {
      LAPACKFullMatrix<double>               matrix(3 * n, 3 * n);
      std::mt19937                           random(1);
      std::uniform_real_distribution<double> uniform(-1, 1);
      for (unsigned int j = 0; j < 3 * n; ++j)
        for (unsigned int i = 0; i < 3 * n; ++i)
          matrix(i, j) = uniform(random) + (i == j ? 3. * n : 0.);
      Timer timer;
      matrix.compute_lu_factorization();
      lu = std::min(lu, timer.wall_time());
    }
  std::vector<std::vector<Tensor<1, 3>>> response;
  const double                           responses = fastest(repetitions, [&]() {
    response = kelvin.responses(candidates, normals, candidates);
  });

  // A load: the cap moved along z, a unit pressure on the candidates.
  std::vector<Tensor<1, 3>> prescribed(n);
  for (unsigned int i = 0; i < n; ++i)
    if (dirichlet[i])
      prescribed[i][2] = 1e-3;
  for (unsigned int k = 0; k < candidates.size(); ++k)
    prescribed[candidates[k]] = -normals[k];
  const auto   solution = kelvin.solve(prescribed);
  double       checksum = 0, response_checksum = 0;
  for (const auto &u : solution)
    checksum += u.norm();
  for (const auto &column : response)
    for (const auto &u : column)
      response_checksum += u.norm();

  std::cout << std::setprecision(4) << n << " cells (" << 3 * n
            << " unknowns), " << candidates.size() << " candidates, "
            << threads << " threads\n"
            << "  construction  " << construction << " s\n"
            << "  assemble      " << assembly << " s\n"
            << "  factorize     " << factorisation << " s (bare LU " << lu
            << " s, copy about " << factorisation - lu << " s)\n"
            << "  responses     " << responses << " s\n"
            << std::setprecision(17) << "  checksum      " << checksum
            << "\n  responses sum " << response_checksum << std::endl;
}
