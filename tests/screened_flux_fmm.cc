// screened_dirichlet_flux() with the fast multipole method against its dense
// matrix, outside of a sphere and of a block, both graded towards the
// contact: the flux, and with it the gap of ObstacleDistance at a few
// points, all by the multipole method against all without. On two processes.

#include <algorithm>

#include "screened_dirichlet_flux.h"
#include "two_body_contact_common.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 4);
  initlog();
  deallog << std::setprecision(3);
  const double                         kappa = 10.;
  const Tensor<1, 3>                   up({0., 0., 1.});
  const FE_DGQ<2, 3>                   fe(1);
  const Functions::ConstantFunction<3> one(1.);

  for (const bool block : {false, true})
    {
      const auto body =
        block ? make_block(2., 0.2, unit_symmetric_tensor<3>(), 2, 0.2) :
                make_sphere({1., 1., 0.3}, Point<3>(), -1. * up, 2, 0.4);
      DoFHandler<2, 3> dof_handler(body->tria);
      dof_handler.distribute_dofs(fe);
      LaplaceFMM::AdditionalData fmm;
      fmm.order = 12;
      unsigned int         dense_steps = 0, steps = 0;
      const Vector<double> exact = screened_dirichlet_flux(body->mapping,
                                                           dof_handler,
                                                           one,
                                                           kappa,
                                                           true,
                                                           4,
                                                           MPI_COMM_WORLD,
                                                           nullptr,
                                                           &dense_steps);
      Vector<double>       flux  = screened_dirichlet_flux(body->mapping,
                                                    dof_handler,
                                                    one,
                                                    kappa,
                                                    true,
                                                    4,
                                                    MPI_COMM_WORLD,
                                                    &fmm,
                                                    &steps);
      flux -= exact;
      const double error = flux.linfty_norm() / exact.linfty_norm();

      std::vector<Point<3>> points, feet;
      for (const double x : {0., 0.03, 0.11})
        {
          const double z = block ? 0. : std::sqrt(1 - x * x) - 1;
          feet.push_back({x, 0., z});
          points.push_back(feet.back() + 0.004 * up);
        }
      const Distance direct(*body, kappa, true), fast(*body, kappa, true, &fmm);
      const auto     a = direct.distance->evaluate(points, true),
                 b     = fast.distance->evaluate(points, true);
      const auto sa    = direct.distance->boundary_slopes(feet),
                 sb    = fast.distance->boundary_slopes(feet);
      double gap = 0, gradient = 0;
      for (unsigned int i = 0; i < points.size(); ++i)
        {
          gap      = std::max(gap,
                         std::abs(a[i].distance / sa[i] -
                                  b[i].distance / sb[i]) /
                           0.004);
          gradient = std::max(
            gradient,
            (a[i].distance_gradient - b[i].distance_gradient).norm());
        }
      deallog << (block ? "Block, " : "Sphere, ")
              << body->tria.n_active_cells()
              << " cells: with and without the multipole method the flux "
                 "agrees to 1e-6 "
              << (error < 1e-6) << ", the gap to 1e-6 " << (gap < 1e-6)
              << ", the gradient of the distance to 1e-5 " << (gradient < 1e-5)
              << ", iterations of the solver below 40 " << (steps < 40)
              << std::endl;
    }
}
