// Calibration of the order of the Duffy rules of SurfacePotentialEvaluator
// on one panel, against the ratio delta = distance / diameter of the point
// to the panel:
//
//   near_quadrature <threads> <kappa> flat|sphere [orders...]
//
// flat: a square panel of side 0.021 (diameter 0.03, the cells at the
// contact of the corner of the box); sphere: a cell of the sphere of
// radius 2 in 384 cells (diameter 0.53, the cavity), MappingQ of degree 2.
// Densities: trace 1, flux kappa (phi = 1 on the obstacle). The points lie
// at delta diameters from the panel along its normal, on both sides, over
// six positions of their foot (centre, generic, edge, near an edge,
// vertex, near a vertex). For each delta and order, the largest errors
// against order 128 of V q - D phi and of its gradient, and the smallest
// order from which both stay within the budgets of one panel:
// kappa 1e-13 for the potential (1e-12 on d_kappa, tenfold for the
// several panels near a point) and kappa 1e-10 for its gradient (1e-9 on
// grad d_kappa).

#include <deal.II/base/mpi.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "surface_potential_evaluator.h"

int
main(int argc, char **argv)
{
  if (argc < 4)
    {
      std::cerr << "usage: near_quadrature <threads> <kappa> flat|sphere "
                   "[orders...]\n";
      return 1;
    }
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, std::atoi(argv[1]));
  const double                     kappa = std::atof(argv[2]);
  const std::string                shape = argv[3];
  std::vector<unsigned int>        orders;
  for (int k = 4; k < argc; ++k)
    orders.push_back(std::atoi(argv[k]));
  if (orders.empty())
    orders = {8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80};
  const unsigned int reference_order = 128;

  Triangulation<2, 3> tria;
  if (shape == "flat")
    GridGenerator::hyper_cube(tria, 0., 0.03 / std::sqrt(2.));
  else
    {
      GridGenerator::hyper_sphere(tria, Point<3>(), 2.);
      tria.set_all_manifold_ids(0);
      tria.set_manifold(0, SphericalManifold<2, 3>(Point<3>()));
      tria.refine_global(3);
    }
  const MappingQ<2, 3> mapping(2);
  const FE_Q<2, 3>     fe(1);
  DoFHandler<2, 3>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  Vector<double> trace(dof_handler.n_dofs()), flux(dof_handler.n_dofs());
  trace = 1.;
  flux  = kappa;
  SurfacePotentialEvaluator::Densities densities;
  densities.trace_coefficients = &trace;
  densities.flux_coefficients  = &flux;

  const auto                      cell = dof_handler.begin_active();
  const std::vector<unsigned int> panel{0};
  const double                    diameter = cell->diameter();

  const std::vector<Point<2>> feet{{Point<2>(0.5, 0.5),
                                    Point<2>(0.37, 0.61),
                                    Point<2>(0.5, 0.),
                                    Point<2>(0.5, 0.02),
                                    Point<2>(0., 0.),
                                    Point<2>(0.02, 0.03)}};
  const std::vector<double>   deltas{
    1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3, 0.45};

  // The values of V q - D phi and of its gradient at the points, by order.
  const auto values = [&](const unsigned int order) {
    SurfacePotentialEvaluator evaluator(
      mapping, dof_handler, 2, densities, order, 0.5, 16, kappa);
    evaluator.set_gradients(true);
    std::vector<std::pair<double, Tensor<1, 3>>> result;
    for (const double delta : deltas)
      for (const Point<2> &foot : feet)
        for (const double side : {1., -1.})
          {
            const auto     g = evaluator.geometry(cell, foot);
            const Point<3> x = g.point + side * delta * diameter * g.normal;
            const auto     v = evaluator.evaluate(x, Tensor<1, 3>(), 0., panel);
            result.emplace_back(v.single_layer - v.double_layer,
                                v.single_layer_gradient -
                                  v.double_layer_gradient);
          }
    return result;
  };

  const auto         reference = values(reference_order);
  const unsigned int per_delta = 2 * feet.size();
  const double       budget    = kappa * 1e-13;
  const double       g_budget  = kappa * 1e-10;
  std::vector<std::vector<std::pair<double, double>>> errors;
  for (const unsigned int order : orders)
    {
      const auto v = values(order);
      errors.emplace_back();
      for (unsigned int d = 0; d < deltas.size(); ++d)
        {
          double e = 0, ge = 0;
          for (unsigned int k = d * per_delta; k < (d + 1) * per_delta; ++k)
            {
              e  = std::max(e, std::abs(v[k].first - reference[k].first));
              ge = std::max(ge, (v[k].second - reference[k].second).norm());
            }
          errors.back().emplace_back(e, ge);
        }
    }

  // The far rules, which the evaluator takes beyond half a diameter of
  // gap, against Duffy rules of the reference order everywhere.
  {
    const std::vector<double> far_deltas{0.8, 1.1, 1.5, 2, 3, 5, 11};
    SurfacePotentialEvaluator production(
      mapping, dof_handler, 2, densities, 24, 0.5, 16, kappa);
    SurfacePotentialEvaluator exact(
      mapping, dof_handler, 2, densities, reference_order, 1e9, 16, kappa);
    production.set_gradients(true);
    exact.set_gradients(true);
    std::cout << "# far rules against Duffy of order " << reference_order
              << " everywhere: delta, error of the potential (of the "
                 "gradient), largest over the feet and sides\n"
              << std::setprecision(2);
    for (const double delta : far_deltas)
      {
        double e = 0, ge = 0;
        for (const Point<2> &foot : feet)
          for (const double side : {1., -1.})
            {
              const auto     g = exact.geometry(cell, foot);
              const Point<3> x = g.point + side * delta * diameter * g.normal;
              const auto a = production.evaluate(x, Tensor<1, 3>(), 0., panel);
              const auto b = exact.evaluate(x, Tensor<1, 3>(), 0., panel);
              e  = std::max(e,
                           std::abs((a.single_layer - a.double_layer) -
                                    (b.single_layer - b.double_layer)));
              ge = std::max(ge,
                            ((a.single_layer_gradient -
                              a.double_layer_gradient) -
                             (b.single_layer_gradient -
                              b.double_layer_gradient))
                              .norm());
            }
        std::cout << "# far " << delta << ' ' << e << '(' << ge << ")\n";
      }
  }

  std::cout << "# " << shape << " panel of diameter " << diameter
            << ", kappa " << kappa << ", against order " << reference_order
            << "; budgets " << budget << " (potential), " << g_budget
            << " (gradient)\n# delta needed_order  then error of the "
               "potential (of the gradient) by order:";
  for (const unsigned int order : orders)
    std::cout << ' ' << order;
  std::cout << '\n' << std::setprecision(2);
  for (unsigned int d = 0; d < deltas.size(); ++d)
    {
      // The smallest order from which all higher ones are within budget.
      unsigned int needed = 0;
      for (int o = orders.size() - 1; o >= 0; --o)
        if (errors[o][d].first <= budget && errors[o][d].second <= g_budget)
          needed = orders[o];
        else
          break;
      std::cout << deltas[d] << ' ' << (needed ? std::to_string(needed) : ">")
                << ' ';
      for (unsigned int o = 0; o < orders.size(); ++o)
        std::cout << ' ' << errors[o][d].first << '(' << errors[o][d].second
                  << ')';
      std::cout << '\n';
    }
}
