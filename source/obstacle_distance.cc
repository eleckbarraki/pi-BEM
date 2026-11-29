#include "../include/obstacle_distance.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_values.h>

#include <cmath>
#include <limits>

ObstacleDistance::ObstacleDistance(const Mapping<2, 3>    &mapping,
                                   const DoFHandler<2, 3> &dof_handler,
                                   const unsigned int      geometry_degree,
                                   const Vector<double>   &trace,
                                   const Vector<double>   &flux,
                                   const double            kappa,
                                   const MPI_Comm          comm,
                                   const unsigned int      duffy_order,
                                   const double            near_ratio)
  : trace(trace)
  , flux(flux)
  , kappa(kappa)
  , comm(comm)
{
  AssertThrow(kappa > 0,
              ExcMessage("The distance needs the screened kernel, kappa > 0."));
  AssertThrow(trace.size() == dof_handler.n_dofs() &&
                flux.size() == dof_handler.n_dofs(),
              ExcMessage("The trace and the flux must be coefficients on the "
                         "dof handler."));

  // int_Gamma n . x = 3 |Omega| for the normals out of the enclosed region:
  // its sign is the orientation of the mesh. Every process holds all cells.
  double position_flux = 0;
  {
    FEValues<2, 3> values(mapping,
                          dof_handler.get_fe(),
                          QGauss<2>(4),
                          update_normal_vectors | update_quadrature_points |
                            update_JxW_values);
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        values.reinit(cell);
        for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
          position_flux +=
            (values.normal_vector(q) * values.quadrature_point(q)) *
            values.JxW(q);
      }
  }
  sigma = position_flux > 0 ? 1. : -1.;

  SurfacePotentialEvaluator::Densities densities;
  densities.flux_coefficients  = &this->flux;
  densities.trace_coefficients = &this->trace;
  evaluator = std::make_unique<SurfacePotentialEvaluator>(mapping,
                                                          dof_handler,
                                                          geometry_degree,
                                                          densities,
                                                          duffy_order,
                                                          near_ratio,
                                                          16,
                                                          kappa);
}


std::vector<ObstacleDistance::Value>
ObstacleDistance::evaluate(const std::vector<Point<3>> &points) const
{
  const unsigned int  rank    = Utilities::MPI::this_mpi_process(comm);
  const unsigned int  n_ranks = Utilities::MPI::n_mpi_processes(comm);
  const unsigned int  n       = points.size();
  std::vector<double> potential(n, 0.);
  // The point is off the surface: the double layer is taken without the
  // subtraction of the trace at x (trace_at_x = 0), which is D phi (x) of
  // the screened kernel.
  for (unsigned int i = rank; i < n; i += n_ranks)
    {
      const auto values = evaluator->evaluate(points[i], Tensor<1, 3>(), 0.);
      potential[i]      = sigma * (values.single_layer - values.double_layer);
    }
  MPI_Allreduce(MPI_IN_PLACE, potential.data(), n, MPI_DOUBLE, MPI_SUM, comm);

  std::vector<Value> result(n);
  for (unsigned int i = 0; i < n; ++i)
    {
      result[i].potential = potential[i];
      result[i].distance  = potential[i] > 0 ?
                              -std::log(potential[i]) / kappa :
                              std::numeric_limits<double>::infinity();
    }
  return result;
}
